from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


NORM_PERCENTILE = 99.0
CLIP_PERCENTILE = 99.0


@dataclass
class ShiftConfig:
    data_path: Path
    output_dir: Optional[Path] = None
    data_key: Optional[str] = None
    mask_key: Optional[str] = "mask"
    dt: float = 0.25
    vent_range: Tuple[float, float] = (0.05, 0.35)
    perf_range: Tuple[float, float] = (0.75, 1.25)
    n_vent_basis: int = 1
    n_perf_basis: int = 1
    max_frames: Optional[int] = None
    max_seconds: Optional[float] = None
    svd_energy_top_percent: float = 100.0


def parse_range(text: str) -> Tuple[float, float]:
    vals = [float(v.strip()) for v in str(text).split(",")]
    if len(vals) != 2 or vals[0] < 0.0 or vals[1] <= vals[0]:
        raise argparse.ArgumentTypeError("range must be 'low,high' with 0 <= low < high")
    return vals[0], vals[1]


def clamp_range(frange: Tuple[float, float], dt: float) -> Tuple[Tuple[float, float], float, bool]:
    nyquist = 0.5 / float(dt)
    lo, hi = float(frange[0]), float(frange[1])
    hi_clamped = min(hi, nyquist * 0.999)
    if lo >= hi_clamped:
        raise ValueError(f"Invalid range {frange} for dt={dt}; Nyquist is {nyquist:.6g} Hz")
    return (lo, hi_clamped), nyquist, hi_clamped != hi


def resolve_frames(nt: int, dt: float, max_frames: Optional[int], max_seconds: Optional[float]) -> int:
    frames = int(nt)
    if max_seconds is not None:
        frames = min(frames, max(1, int(round(float(max_seconds) / float(dt)))))
    if max_frames is not None:
        frames = min(frames, max(1, int(max_frames)))
    return frames


def sanitize_dynamic_array(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 4 and arr.shape[-1] == 2:
        arr = arr[..., 0] + 1j * arr[..., 1]
    if arr.ndim != 3:
        raise RuntimeError("Input image must have shape [nx, ny, nt] or [nx, ny, nt, 2].")
    arr = np.nan_to_num(arr)
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    return np.nan_to_num(np.asarray(arr, dtype=np.float32))


def load_dynamic_npy(path: Path) -> np.ndarray:
    return sanitize_dynamic_array(np.load(path))


def _mat_public_keys(mat: Dict[str, object]) -> list[str]:
    return [key for key in mat.keys() if not key.startswith("__")]


def _mat_scalar(value: object, default: Optional[float] = None) -> Optional[float]:
    try:
        arr = np.asarray(value).squeeze()
        if arr.size == 1:
            return float(arr.reshape(-1)[0])
    except Exception:
        pass
    return default


def _mat_text(value: object, default: Optional[str] = None) -> Optional[str]:
    if value is None:
        return default
    try:
        arr = np.asarray(value).squeeze()
        if arr.size == 1:
            return str(arr.reshape(-1)[0])
    except Exception:
        pass
    return default


def _mat_vector(value: object) -> Optional[list[float]]:
    try:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if arr.size == 0:
        return None
    return arr.tolist()


def load_dynamic_mat(
    path: Path,
    data_key: Optional[str] = None,
    mask_key: Optional[str] = "mask",
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
    try:
        from scipy.io import loadmat
    except Exception as exc:
        raise RuntimeError("Reading .mat input requires scipy.") from exc

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = _mat_public_keys(mat)
    preferred = [
        "registered_image",
        "image",
        "phantom",
        "dynamic_image",
        "data",
        "img",
        "xyt",
        "LungPhantom_XYT",
    ]
    if data_key is None:
        data_key = next((key for key in preferred if key in mat), None)
    if data_key is None or data_key not in mat:
        raise KeyError(f"Could not find data key in {path}. Available keys: {keys}")

    mask = None
    if mask_key and mask_key in mat:
        mask = np.asarray(mat[mask_key]).astype(bool)

    meta = {
        "input_format": "mat",
        "available_keys": keys,
        "data_key": data_key,
        "mask_key": mask_key if mask is not None else None,
        "dt_from_file": _mat_scalar(mat.get("dt"), default=None),
    }
    for key in ("time_s", "respiration_frequency_hz", "heartbeat_frequency_hz"):
        values = _mat_vector(mat.get(key))
        if values is not None:
            meta[key] = values
    for key in ("scan_name",):
        value = _mat_text(mat.get(key))
        if value is not None:
            meta[key] = value
    bandwidth = _mat_scalar(mat.get("bandwidth_hz"), default=None)
    if bandwidth is not None:
        meta["bandwidth_hz"] = float(bandwidth)
    return sanitize_dynamic_array(np.asarray(mat[data_key])), mask, meta


def load_shift_input(
    path: Path,
    data_key: Optional[str] = None,
    mask_key: Optional[str] = "mask",
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
    path = Path(path)
    if path.suffix.lower() == ".mat":
        return load_dynamic_mat(path, data_key=data_key, mask_key=mask_key)
    return load_dynamic_npy(path), None, {"input_format": "npy", "data_key": None, "mask_key": None}


def robust_scale(data: np.ndarray, mask: np.ndarray, percentile: float = NORM_PERCENTILE) -> float:
    vals = np.abs(np.asarray(data, dtype=np.float32)[mask])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        vals = np.abs(data).ravel()
    scale = float(np.percentile(vals, percentile))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.max(vals) + 1e-8)
    return scale


def normalize_rows_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    x = x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-6)
    return x.astype(np.float32)


def smooth1d_np(x: np.ndarray, win: int = 15) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if win <= 1 or x.size < win:
        return x.astype(np.float32)
    if win % 2 == 0:
        win += 1
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    ker = np.ones((win,), dtype=np.float32) / float(win)
    return np.convolve(xp, ker, mode="valid").astype(np.float32)


def extrapolate_edge_trend_np(x: np.ndarray, edge: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    if x.ndim != 1:
        raise ValueError("x must have shape (nt,)")
    n = int(x.size)
    edge = max(0, min(int(edge), n // 2))
    if edge <= 0 or n < 4:
        return x.astype(np.float32)

    fit = min(edge, n - edge)
    if fit < 2:
        return x.astype(np.float32)

    left_x = np.arange(edge, edge + fit, dtype=np.float32)
    left_y = x[edge : edge + fit]
    if np.all(np.isfinite(left_y)):
        A = np.stack([left_x, np.ones_like(left_x)], axis=1)
        slope, intercept = np.linalg.lstsq(A, left_y, rcond=None)[0]
        x[:edge] = slope * np.arange(edge, dtype=np.float32) + intercept

    right_x = np.arange(n - edge - fit, n - edge, dtype=np.float32)
    right_y = x[n - edge - fit : n - edge]
    if np.all(np.isfinite(right_y)):
        A = np.stack([right_x, np.ones_like(right_x)], axis=1)
        slope, intercept = np.linalg.lstsq(A, right_y, rcond=None)[0]
        x[n - edge :] = slope * np.arange(n - edge, n, dtype=np.float32) + intercept

    return x.astype(np.float32)


def reflect_pad_rows_np(x: np.ndarray, pad: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("x must have shape (n_rows, nt)")
    pad = max(0, int(pad))
    if pad <= 0:
        return x.astype(np.float32)
    return np.pad(x, ((0, 0), (pad, pad)), mode="reflect").astype(np.float32)


def hilbert_imag_reflect_pad_np(x: np.ndarray, pad: int = 0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("x must have shape (n_rows, nt)")
    pad = max(0, int(pad))
    if pad > 0:
        x = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    spec = np.fft.fft(x, axis=1)
    freq = np.fft.fftfreq(x.shape[1], d=1.0)
    mult = (-1j * np.sign(freq)).astype(np.complex64)
    return np.fft.ifft(spec * mult[None, :], axis=1).real.astype(np.float32)


def bandpass_rows_from_spec(
    spec: np.ndarray,
    freq: np.ndarray,
    nt: int,
    frange: Tuple[float, float],
) -> np.ndarray:
    band = (freq >= float(frange[0])) & (freq <= float(frange[1]))
    return np.fft.irfft(spec * band[None, :], n=int(nt), axis=1).astype(np.float32)


def fallback_freqs(frange: Tuple[float, float], n: int, kind: str) -> np.ndarray:
    lo, hi = float(frange[0]), float(frange[1])
    if n <= 0:
        return np.zeros((0,), dtype=np.float32)
    if n == 1:
        target = 0.2 if kind == "vent" else 1.0
        return np.array([np.clip(target, lo + 1e-6, hi - 1e-6)], dtype=np.float32)
    return np.linspace(lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo), int(n), dtype=np.float32)


def basis_from_freqs(freqs: Sequence[float], dt: float, nt: int) -> np.ndarray:
    t = np.arange(nt, dtype=np.float32) * float(dt)
    rows = []
    for f in freqs:
        theta = 2.0 * np.pi * float(f) * t
        rows.append(np.cos(theta).astype(np.float32))
        rows.append(np.sin(theta).astype(np.float32))
    return normalize_rows_np(np.stack(rows, axis=0)).T.astype(np.float32)


def smooth_window_from_global_freq(dt: float, global_freq_hz: float) -> int:
    if not np.isfinite(global_freq_hz) or float(global_freq_hz) <= 1e-6:
        smooth_sec = 1.0
    else:
        smooth_sec = 1.0 / float(global_freq_hz)
    smooth_win = max(3, int(round(float(smooth_sec) / float(dt))))
    if smooth_win % 2 == 0:
        smooth_win += 1
    return int(smooth_win)


def smoothed_ifreq_and_phase_from_pair(
    a: np.ndarray,
    dt: float,
    frange: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 1:
        raise ValueError("basis pair column must have shape (nt,)")

    lo, hi = float(frange[0]), float(frange[1])
    nt = int(a.size)
    if nt <= 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    pre_w90 = hilbert_imag_reflect_pad_np(a[None, :], pad=0)[0]
    pre_z = a.astype(np.complex64) + 1j * pre_w90.astype(np.complex64)
    pre_phase = np.unwrap(np.angle(pre_z)).astype(np.float32)
    if pre_phase.size >= 2:
        pre_f = np.gradient(pre_phase, float(dt)).astype(np.float32) / (2.0 * np.pi)
    else:
        pre_f = np.zeros_like(pre_phase, dtype=np.float32)
    finite = pre_f[np.isfinite(pre_f)]
    global_freq_hz = float(np.nanmedian(np.abs(finite))) if finite.size else 0.5 * (lo + hi)
    global_freq_hz = float(np.clip(global_freq_hz, lo, hi))

    smooth_win = smooth_window_from_global_freq(dt, global_freq_hz)
    pad = max(4, smooth_win)
    a_pad = reflect_pad_rows_np(a[None, :], pad=pad)[0]
    w90_pad = hilbert_imag_reflect_pad_np(a[None, :], pad=pad)[0]
    z_pad = a_pad.astype(np.complex64) + 1j * w90_pad.astype(np.complex64)
    phase_pad = np.unwrap(np.angle(z_pad)).astype(np.float32)

    if phase_pad.size >= 2:
        f_pad = np.gradient(phase_pad, float(dt)).astype(np.float32) / (2.0 * np.pi)
    else:
        f_pad = np.zeros_like(phase_pad, dtype=np.float32)

    finite = f_pad[np.isfinite(f_pad)]
    fill = float(np.nanmedian(finite)) if finite.size else 0.5 * (lo + hi)
    if finite.size and fill < 0.0:
        phase_pad = -phase_pad
        f_pad = -f_pad
        finite = -finite
        fill = -fill

    f_pad = np.nan_to_num(f_pad, nan=fill, posinf=fill, neginf=fill).astype(np.float32)
    f_pad = smooth1d_np(f_pad, smooth_win)
    f_pad = np.clip(f_pad, lo + 1e-6, hi - 1e-6).astype(np.float32)

    if pad > 0:
        f = f_pad[pad:-pad]
    else:
        f = f_pad

    f = extrapolate_edge_trend_np(f, edge=pad)
    f = np.clip(f, lo + 1e-6, hi - 1e-6).astype(np.float32)
    phase = np.cumsum(
        np.concatenate(
            [np.zeros((1,), dtype=np.float32), 0.5 * (f[:-1] + f[1:]) * (2.0 * np.pi * float(dt))]
        )
    ).astype(np.float32)
    return f.astype(np.float32), (phase - phase[0]).astype(np.float32)


def top_right_vectors_from_cov(R: np.ndarray, n_use: int) -> np.ndarray:
    R = np.asarray(R, dtype=np.float32)
    n_use = min(int(n_use), int(R.shape[1]))
    if n_use <= 0:
        return np.zeros((0, R.shape[1]), dtype=np.float32)
    C = (R.T @ R).astype(np.float32)
    vals, vecs = np.linalg.eigh(C)
    idx = np.argsort(vals)[::-1][:n_use]
    return vecs[:, idx].T.astype(np.float32)


def select_energy_pixels(band_ts: np.ndarray, energy_top_percent: float) -> np.ndarray:
    band_ts = np.asarray(band_ts, dtype=np.float32)
    energy = np.sum(band_ts * band_ts, axis=1)
    positive = np.isfinite(energy) & (energy > 0.0)
    if not np.any(positive):
        return np.zeros((0,), dtype=np.int64)
    top = float(energy_top_percent)
    if top >= 100.0:
        return np.where(positive)[0]
    threshold = np.percentile(energy[positive], 100.0 - top)
    return np.where(positive & (energy >= threshold))[0]


def hilbert_phase_cos_sin_basis_from_band_ts(
    band_ts: np.ndarray,
    dt: float,
    frange: Tuple[float, float],
    n_pairs: int,
    kind: str,
    energy_top_percent: float = 100.0,
) -> np.ndarray:
    band_ts = np.asarray(band_ts, dtype=np.float32)
    if band_ts.ndim != 2:
        raise ValueError("band_ts must have shape (n_pix, nt)")

    _, nt = band_ts.shape
    n_pairs = int(n_pairs)
    if n_pairs < 1:
        return np.zeros((nt, 0), dtype=np.float32)

    band_ts = np.nan_to_num(band_ts, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    keep = select_energy_pixels(band_ts, energy_top_percent)
    if keep.size == 0:
        return basis_from_freqs(fallback_freqs(frange, n_pairs, kind), dt, nt)

    R = band_ts[keep].astype(np.float32)
    R = R - R.mean(axis=1, keepdims=True)

    try:
        Vh = top_right_vectors_from_cov(R, n_pairs)
    except np.linalg.LinAlgError:
        return basis_from_freqs(fallback_freqs(frange, n_pairs, kind), dt, nt)

    rows = []
    n_use = min(n_pairs, int(Vh.shape[0]))
    for i in range(n_use):
        w0 = np.asarray(Vh[i], dtype=np.float32)
        if w0.size != nt:
            continue
        max_idx = int(np.argmax(np.abs(w0)))
        if float(w0[max_idx]) < 0.0:
            w0 = -w0
        w0 = normalize_rows_np(w0[None, :])[0]
        _, phase_smooth = smoothed_ifreq_and_phase_from_pair(w0, dt, frange)
        rows.append(np.cos(phase_smooth).astype(np.float32))
        rows.append(np.sin(phase_smooth).astype(np.float32))

    if len(rows) < 2 * n_pairs:
        fb = basis_from_freqs(fallback_freqs(frange, n_pairs, kind), dt, nt).T
        while len(rows) < 2 * n_pairs:
            rows.append(fb[len(rows)])

    return normalize_rows_np(np.stack(rows[: 2 * n_pairs], axis=0)).T.astype(np.float32)


def solve_coefficients(basis: np.ndarray, centered: np.ndarray) -> np.ndarray:
    basis = np.asarray(basis, dtype=np.float32)
    centered = np.asarray(centered, dtype=np.float32)
    if basis.ndim != 2:
        raise ValueError("basis must have shape (nt, nbasis)")
    if centered.ndim != 2:
        raise ValueError("centered must have shape (n_pix, nt)")
    if basis.shape[1] == 0:
        return np.zeros((centered.shape[0], 0), dtype=np.float32)

    G = basis.T @ basis
    cond = np.linalg.cond(G)
    if not np.isfinite(cond) or float(cond) > 1e6:
        coeff_t, _, _, _ = np.linalg.lstsq(basis, centered.T, rcond=None)
        return coeff_t.T.astype(np.float32)

    P = np.linalg.solve(G, basis.T).astype(np.float32)
    return (centered @ P.T).astype(np.float32)


def make_groups(n_vent_pairs: int, n_perf_pairs: int) -> Dict[str, list[int]]:
    groups = {"vent": [], "perf": []}
    j = 0
    for _ in range(int(n_vent_pairs)):
        groups["vent"].extend([j, j + 1])
        j += 2
    for _ in range(int(n_perf_pairs)):
        groups["perf"].extend([j, j + 1])
        j += 2
    return groups


def harmonic_component_from_pairs(coeff_maps: np.ndarray, pair_indices: Sequence[int]) -> np.ndarray:
    coeff_maps = np.asarray(coeff_maps, dtype=np.float32)
    if len(pair_indices) == 0:
        return np.zeros(coeff_maps.shape[:2], dtype=np.float32)
    comp = np.zeros(coeff_maps.shape[:2], dtype=np.complex64)
    for i in range(0, len(pair_indices), 2):
        comp += coeff_maps[:, :, int(pair_indices[i])] - 1j * coeff_maps[:, :, int(pair_indices[i + 1])]
    return (math.sqrt(2.0) * np.abs(comp)).astype(np.float32)


def _safe_percentile(values: np.ndarray, percentile: float, default: float) -> float:
    vals = np.asarray(values, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float(default)
    out = float(np.percentile(vals, percentile))
    if not np.isfinite(out):
        return float(default)
    return out


def background_std(dc_map: np.ndarray) -> float:
    dc_map = np.asarray(dc_map, dtype=np.float32)
    nx, ny = dc_map.shape
    px = max(1, min(8, nx))
    py = max(1, min(8, ny))
    patch = dc_map[:px, ny - py : ny]
    vals = patch[np.isfinite(patch)]
    if vals.size == 0:
        return 0.0
    return float(np.nanstd(vals))


def fractional_ventilation_map(dc_map: np.ndarray, vent_component: np.ndarray) -> np.ndarray:
    dc_map = np.asarray(dc_map, dtype=np.float32)
    vent_component = np.asarray(vent_component, dtype=np.float32)
    bg = float(background_std(dc_map))
    eps = max(1e-8, 1e-8 * float(np.nanmax(np.abs(dc_map)) + 1.0))
    denom = dc_map + (vent_component / 2.0) - np.float32(bg)
    denom = np.maximum(denom, np.float32(eps))
    return np.divide(
        vent_component,
        denom,
        out=np.zeros_like(vent_component, dtype=np.float32),
        where=np.isfinite(denom),
    ).astype(np.float32)


def functional_maps_from_components(
    dc_map: np.ndarray,
    vent_component: np.ndarray,
    perf_component: np.ndarray,
    mask: np.ndarray,
    clip_percentile: float = CLIP_PERCENTILE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    vent_component = np.asarray(vent_component, dtype=np.float32).copy()
    perf_component = np.asarray(perf_component, dtype=np.float32).copy()

    vent_vals = vent_component[mask] if mask is not None and mask.shape == vent_component.shape else vent_component
    vent_vals = vent_vals[np.isfinite(vent_vals)]
    vent_clip = _safe_percentile(vent_vals, clip_percentile, default=float(np.nanmax(vent_component) + 1e-8))
    if np.isfinite(vent_clip) and vent_clip > 0.0:
        vent_component = np.minimum(vent_component, vent_clip)

    vent_map = fractional_ventilation_map(dc_map, vent_component)

    perf_vals = perf_component[mask] if mask is not None and mask.shape == perf_component.shape else perf_component
    perf_vals = perf_vals[np.isfinite(perf_vals)]
    perf_vals = perf_vals[perf_vals >= 0.0]
    perf_clip = _safe_percentile(perf_vals, clip_percentile, default=float(np.nanmax(perf_component) + 1e-8))
    if np.isfinite(perf_clip) and perf_clip > 0.0:
        perf_component = np.minimum(perf_component, perf_clip)
    perf_map = np.divide(
        perf_component,
        max(perf_clip, 1e-8),
        out=np.zeros_like(perf_component, dtype=np.float32),
        where=np.isfinite(perf_component),
    ).astype(np.float32)
    return vent_component.astype(np.float32), vent_map.astype(np.float32), np.clip(perf_map, 0.0, 1.0).astype(np.float32)


def summarize_wave_bank(
    wave_bank: np.ndarray,
    dt: float,
    frange: Optional[Tuple[float, float]] = None,
) -> Dict[str, np.ndarray]:
    wave_bank = np.asarray(wave_bank, dtype=np.float32)
    if wave_bank.ndim == 1:
        wave_bank = wave_bank[None, :]

    nb, nt = wave_bank.shape
    freq = np.fft.rfftfreq(nt, d=float(dt)).astype(np.float32)
    win = np.hanning(nt).astype(np.float32)[None, :]
    spec = np.fft.rfft(wave_bank * win, axis=1)
    power = (np.abs(spec).astype(np.float32) ** 2)

    global_band = freq > 0.0
    local_band = global_band if frange is None else global_band & (freq >= float(frange[0])) & (freq <= float(frange[1]))
    total_power = power[:, global_band].sum(axis=1) + 1e-12

    if global_band.any():
        p_global = power[:, global_band]
        f_global = freq[global_band]
        global_idx = np.argmax(p_global, axis=1)
        dom_global = f_global[global_idx]
        global_ratio = p_global[np.arange(nb), global_idx] / total_power
    else:
        dom_global = np.zeros((nb,), dtype=np.float32)
        global_ratio = np.zeros((nb,), dtype=np.float32)

    if local_band.any():
        p_local = power[:, local_band]
        f_local = freq[local_band]
        local_idx = np.argmax(p_local, axis=1)
        dom = f_local[local_idx].astype(np.float32)
        inband_ratio = p_local.sum(axis=1) / total_power
    else:
        dom = dom_global.astype(np.float32)
        inband_ratio = np.zeros((nb,), dtype=np.float32)

    return {
        "freq_hz": freq.astype(np.float32),
        "power": power.astype(np.float32),
        "dominant_freq_hz": dom.astype(np.float32),
        "dominant_global_freq_hz": dom_global.astype(np.float32),
        "dominant_power_ratio": global_ratio.astype(np.float32),
        "inband_power_ratio": inband_ratio.astype(np.float32),
    }


def basis_pairs_to_ifreq_np(basis: np.ndarray, dt: float, frange: Tuple[float, float]) -> np.ndarray:
    basis = np.asarray(basis, dtype=np.float32)
    nt, nb = basis.shape
    if nb < 2:
        return np.zeros((0, nt), dtype=np.float32)
    out = np.zeros((nb // 2, nt), dtype=np.float32)
    for k in range(nb // 2):
        f, _ = smoothed_ifreq_and_phase_from_pair(basis[:, 2 * k].astype(np.float32), dt, frange)
        out[k] = f
    return out.astype(np.float32)


def build_basis_summary(
    basis: np.ndarray,
    dt: float,
    vent_range: Tuple[float, float],
    perf_range: Tuple[float, float],
    n_vent_basis: int,
    n_perf_basis: int,
) -> Dict[str, object]:
    basis = np.asarray(basis, dtype=np.float32)
    nt, nb = basis.shape
    n_vent_cols = 2 * int(n_vent_basis)
    vent_basis = basis[:, :n_vent_cols]
    perf_basis = basis[:, n_vent_cols : n_vent_cols + 2 * int(n_perf_basis)]
    vent_ifreq = basis_pairs_to_ifreq_np(vent_basis, dt, vent_range) if vent_basis.size else np.zeros((0, nt), dtype=np.float32)
    perf_ifreq = basis_pairs_to_ifreq_np(perf_basis, dt, perf_range) if perf_basis.size else np.zeros((0, nt), dtype=np.float32)

    basis_names = []
    per_basis = []
    vent_dominant = []
    perf_dominant = []
    for idx in range(nb):
        group = "vent" if idx < n_vent_cols else "perf"
        local_pair_index = idx // 2 if group == "vent" else (idx - n_vent_cols) // 2
        role = "cos" if idx % 2 == 0 else "sin"
        band = vent_range if group == "vent" else perf_range
        stats = summarize_wave_bank(basis[:, idx][None, :], dt=dt, frange=band)
        basis_names.append(f"{group}_{local_pair_index + 1}_{role}")
        meta: Dict[str, object] = {
            "index": int(idx),
            "pair_index": int(local_pair_index),
            "group": group,
            "role": role,
            "dominant_freq_hz": float(stats["dominant_freq_hz"][0]),
            "dominant_global_freq_hz": float(stats["dominant_global_freq_hz"][0]),
            "dominant_power_ratio": float(stats["dominant_power_ratio"][0]),
            "inband_power_ratio": float(stats["inband_power_ratio"][0]),
        }
        if group == "vent" and local_pair_index < vent_ifreq.shape[0]:
            meta["mean_ifreq_hz"] = float(np.nanmean(vent_ifreq[local_pair_index]))
            if idx % 2 == 0:
                vent_dominant.append(float(meta["dominant_freq_hz"]))
        elif group == "perf" and local_pair_index < perf_ifreq.shape[0]:
            meta["mean_ifreq_hz"] = float(np.nanmean(perf_ifreq[local_pair_index]))
            if idx % 2 == 0:
                perf_dominant.append(float(meta["dominant_freq_hz"]))
        per_basis.append(meta)

    return {
        "method": "shift",
        "basis_mode": "SVD-Hilbert instantaneous-frequency cos/sin basis",
        "basis_names": basis_names,
        "per_basis": per_basis,
        "dt": float(dt),
        "vent_range": [float(v) for v in vent_range],
        "perf_range": [float(v) for v in perf_range],
        "n_vent_basis": int(n_vent_basis),
        "n_perf_basis": int(n_perf_basis),
        "vent_dominant_freqs_hz": vent_dominant,
        "perf_dominant_freqs_hz": perf_dominant,
        "vent_mean_ifreq_hz": [float(np.nanmean(row)) for row in vent_ifreq] if vent_ifreq.size else [],
        "perf_mean_ifreq_hz": [float(np.nanmean(row)) for row in perf_ifreq] if perf_ifreq.size else [],
        "vent_ifreq_hz": vent_ifreq.tolist(),
        "perf_ifreq_hz": perf_ifreq.tolist(),
        "phase_convention": "basis = cos(phi), sin(phi); phi integrates smoothed local instantaneous frequency from Hilbert phase",
    }


def get_functional_colormap(kind: str):
    kind = str(kind).lower()
    try:
        import cmasher as cmr
    except Exception:
        cmr = None
    if cmr is not None:
        if kind == "vent":
            return cmr.freeze
        if kind == "perf":
            return cmr.sunburst
    try:
        from matplotlib.colors import LinearSegmentedColormap
    except Exception:
        return "viridis"
    if kind == "vent":
        return LinearSegmentedColormap.from_list("shift_vent", ["#0b1021", "#1c3f76", "#2e74b6", "#80d9ff", "#f3fbff"])
    if kind == "perf":
        return LinearSegmentedColormap.from_list("shift_perf", ["#120c15", "#5a1e2b", "#b44322", "#f58a2a", "#ffe082"])
    return "viridis"


def save_summary_png(path: Path, panels: Dict[str, np.ndarray]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    names = list(panels.keys())
    cols = min(3, len(names))
    rows = int(math.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.0 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, name in zip(axes.ravel(), names):
        img = np.asarray(panels[name], dtype=np.float32)
        lname = name.lower()
        cmap = get_functional_colormap("vent" if "vent" in lname else "perf" if "perf" in lname else "viridis")
        vmax = 0.5 if "vent" in lname else None
        im = ax.imshow(img, cmap=cmap, vmin=0.0 if vmax is not None else None, vmax=vmax)
        ax.set_title(name)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_basis_gallery_png(path: Path, basis: np.ndarray, basis_meta: Dict[str, object], dt: float) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    basis = np.asarray(basis, dtype=np.float32)
    names = list(basis_meta["basis_names"])
    per_basis = list(basis_meta["per_basis"])
    nt, nb = basis.shape
    t = np.arange(nt, dtype=np.float32) * float(dt)
    cols = min(2, nb)
    rows = int(math.ceil(nb / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 2.9 * rows), squeeze=False)
    fig.suptitle("SHIFT temporal basis", fontsize=12)
    for ax in axes.ravel():
        ax.axis("off")
    for idx, (ax, name, meta) in enumerate(zip(axes.ravel(), names, per_basis)):
        group = str(meta["group"])
        color = "#1f77b4" if group == "vent" else "#d62728"
        ax.axis("on")
        ax.plot(t, basis[:, idx], color=color, linewidth=1.3)
        ax.axhline(0.0, color="0.8", linewidth=0.8)
        title = f"{name}: dom={float(meta['dominant_freq_hz']):.3f} Hz"
        if "mean_ifreq_hz" in meta:
            title += f", mean IF={float(meta['mean_ifreq_hz']):.3f} Hz"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("basis")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_basis_spectra_png(
    path: Path,
    basis: np.ndarray,
    basis_meta: Dict[str, object],
    dt: float,
    vent_range: Tuple[float, float],
    perf_range: Tuple[float, float],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    basis = np.asarray(basis, dtype=np.float32)
    names = list(basis_meta["basis_names"])
    per_basis = list(basis_meta["per_basis"])
    nb = basis.shape[1]
    stats = summarize_wave_bank(basis.T, dt=dt, frange=None)
    freq = stats["freq_hz"]
    power = stats["power"]
    cols = min(2, nb)
    rows = int(math.ceil(nb / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 2.9 * rows), squeeze=False)
    fig.suptitle("SHIFT basis spectra", fontsize=12)
    for ax in axes.ravel():
        ax.axis("off")
    for idx, (ax, name, meta) in enumerate(zip(axes.ravel(), names, per_basis)):
        p = power[idx]
        p = p / np.max(p) if np.max(p) > 0 else p
        group = str(meta["group"])
        color, band = ("#1f77b4", vent_range) if group == "vent" else ("#d62728", perf_range)
        ax.axis("on")
        ax.plot(freq, p, color=color, linewidth=1.2)
        ax.axvspan(band[0], band[1], color=color, alpha=0.12)
        ax.set_xlim(0.0, max(float(freq[-1]), 1e-6))
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"{name}: dom={float(meta['dominant_freq_hz']):.3f} Hz", fontsize=9)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("norm power")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_ifreq_curves_png(path: Path, vent_f: np.ndarray, perf_f: np.ndarray, dt: float) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    vent_f = np.asarray(vent_f, dtype=np.float32)
    perf_f = np.asarray(perf_f, dtype=np.float32)
    if vent_f.ndim == 2 and vent_f.size:
        nt = int(vent_f.shape[1])
    elif perf_f.ndim == 2 and perf_f.size:
        nt = int(perf_f.shape[1])
    else:
        return

    t = np.arange(nt, dtype=np.float32) * float(dt)
    nrows = int((vent_f.ndim == 2 and vent_f.shape[0] > 0) + (perf_f.ndim == 2 and perf_f.shape[0] > 0))
    fig, axes = plt.subplots(nrows, 1, figsize=(8.0, 3.0 * nrows), squeeze=False)
    ax_i = 0
    if vent_f.ndim == 2 and vent_f.shape[0] > 0:
        ax = axes[ax_i, 0]
        for k in range(vent_f.shape[0]):
            ax.plot(t, vent_f[k], linewidth=1.4, label=f"respiration {k + 1}")
        ax.set_title("respiration frequency estimated from SHIFT basis")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("frequency (Hz)")
        ax.legend(loc="best")
        ax_i += 1
    if perf_f.ndim == 2 and perf_f.shape[0] > 0:
        ax = axes[ax_i, 0]
        for k in range(perf_f.shape[0]):
            ax.plot(t, perf_f[k], linewidth=1.4, label=f"heartbeat {k + 1}")
        ax.set_title("heartbeat frequency estimated from SHIFT basis")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("frequency (Hz)")
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def finite_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(xa.size, ya.size)
    xa = xa[:n]
    ya = ya[:n]
    keep = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[keep]
    ya = ya[keep]
    if xa.size < 2 or float(np.std(xa)) <= 1e-12 or float(np.std(ya)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(xa, ya)[0, 1])


def plot_shift_result(
    result: Dict[str, object],
    *,
    dataset_label: Optional[str] = None,
    reference_labels: Tuple[str, str] = ("Reference respiration", "Reference cardiac"),
) -> object:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    reference_image = np.asarray(result["dc"], dtype=np.float32)
    mask = np.asarray(result["mask"], dtype=bool)
    vent_map = np.asarray(result["vent_map"], dtype=np.float32)
    perf_map = np.asarray(result["perf_map"], dtype=np.float32)
    basis_summary = dict(result["basis_summary"])
    input_meta = dict(result["input"])
    dt = float(result["dt"])

    resp_reference = np.asarray(input_meta.get("respiration_frequency_hz", []), dtype=np.float32)
    perf_reference = np.asarray(input_meta.get("heartbeat_frequency_hz", []), dtype=np.float32)
    vent_ifreq = np.asarray(basis_summary.get("vent_ifreq_hz", []), dtype=np.float32)
    perf_ifreq = np.asarray(basis_summary.get("perf_ifreq_hz", []), dtype=np.float32)
    if resp_reference.size == 0 or perf_reference.size == 0 or vent_ifreq.size == 0 or perf_ifreq.size == 0:
        raise ValueError("Plotting requires stored respiration/heartbeat references and SHIFT frequency curves.")

    vent_curve = np.nanmean(np.atleast_2d(vent_ifreq), axis=0).astype(np.float32)
    perf_curve = np.nanmean(np.atleast_2d(perf_ifreq), axis=0).astype(np.float32)
    nt = min(vent_curve.size, perf_curve.size, resp_reference.size, perf_reference.size)
    time_s = np.asarray(input_meta.get("time_s", []), dtype=np.float32).reshape(-1)
    if time_s.size < nt:
        time_s = np.arange(nt, dtype=np.float32) * float(dt)
    else:
        time_s = time_s[:nt]
    resp_reference = resp_reference.reshape(-1)[:nt]
    perf_reference = perf_reference.reshape(-1)[:nt]
    vent_curve = vent_curve[:nt]
    perf_curve = perf_curve[:nt]

    display_reference = np.flipud(np.asarray(reference_image, dtype=np.float32))
    display_mask = np.flipud(np.asarray(mask, dtype=bool))
    display_vent = np.flipud(np.asarray(vent_map, dtype=np.float32))
    display_perf = np.flipud(np.asarray(perf_map, dtype=np.float32))
    ref_values = display_reference[np.isfinite(display_reference)]
    ref_limits = tuple(np.percentile(ref_values, [1.0, 99.0])) if ref_values.size else (0.0, 1.0)
    vent_vmax = 0.4
    perf_vmax = 1.0
    resp_corr = finite_corrcoef(resp_reference, vent_curve)
    perf_corr = finite_corrcoef(perf_reference, perf_curve)

    if dataset_label is None:
        bandwidth = input_meta.get("bandwidth_hz")
        bandwidth_label = f"BW{int(float(bandwidth))}" if bandwidth is not None else ""
        dataset_label = f"SHIFT dataset\n{bandwidth_label}".rstrip() if bandwidth_label else "SHIFT dataset"

    def add_contour(ax: object, color: str, linewidth: float) -> None:
        if np.any(display_mask) and np.any(~display_mask):
            ax.contour(display_mask.astype(np.float32), levels=[0.5], colors=[color], linewidths=linewidth)

    with plt.style.context("default"), plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "savefig.transparent": False,
        }
    ):
        fig = plt.figure(figsize=(14.0, 7.2), facecolor="white")
        outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 0.78], hspace=0.20)
        top = outer[0].subgridspec(
            1,
            6,
            width_ratios=[1.0, 1.0, 0.045, 0.12, 1.0, 0.045],
            wspace=0.10,
        )
        bottom = outer[1].subgridspec(1, 2, width_ratios=[2.0, 3.0], wspace=0.10)

        ax_ref = fig.add_subplot(top[0, 0])
        ax_ref.imshow(display_reference, cmap="gray", origin="lower", vmin=ref_limits[0], vmax=ref_limits[1])
        add_contour(ax_ref, "#00f5d4", 1.1)
        ax_ref.set_title(dataset_label, fontsize=11)

        ax_vent = fig.add_subplot(top[0, 1])
        vent_image = ax_vent.imshow(
            display_vent, cmap=get_functional_colormap("vent"), origin="lower", vmin=0.0, vmax=vent_vmax
        )
        add_contour(ax_vent, "white", 0.95)
        ax_vent.set_title("SHIFT ventilation", fontsize=11)

        ax_perf = fig.add_subplot(top[0, 4])
        perf_image = ax_perf.imshow(
            display_perf, cmap=get_functional_colormap("perf"), origin="lower", vmin=0.0, vmax=perf_vmax
        )
        add_contour(ax_perf, "white", 0.95)
        ax_perf.set_title("SHIFT perfusion", fontsize=11)

        for ax, label in ((ax_ref, "a"), (ax_vent, "b"), (ax_perf, "c")):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(
                0.02,
                0.98,
                label,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=11,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.2},
            )

        vent_cax = fig.add_subplot(top[0, 2])
        vent_cbar = fig.colorbar(vent_image, cax=vent_cax)
        vent_cbar.set_label("Ventilation")
        perf_cax = fig.add_subplot(top[0, 5])
        perf_cbar = fig.colorbar(perf_image, cax=perf_cax)
        perf_cbar.set_label("Perfusion")

        curve_specs = (
            (
                fig.add_subplot(bottom[0, 0]),
                resp_reference,
                vent_curve,
                reference_labels[0],
                f"Respiration (corr = {resp_corr:.3f})",
                "d",
            ),
            (
                fig.add_subplot(bottom[0, 1]),
                perf_reference,
                perf_curve,
                reference_labels[1],
                f"Cardiac (corr = {perf_corr:.3f})",
                "e",
            ),
        )
        for ax, reference_curve, shift_curve, reference_label, title, panel in curve_specs:
            ax.plot(time_s, reference_curve, color="#111111", linewidth=2.0, label=reference_label)
            ax.plot(time_s, shift_curve, color="#009e73", linewidth=2.0, label="SHIFT basis")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")
            ax.grid(True, alpha=0.25, linewidth=0.8, color="#a8a8a8")
            ax.legend(frameon=False, fontsize=8, loc="upper right")
            ax.text(
                0.02,
                0.98,
                panel,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=11,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.2},
            )

    setattr(fig, "shift_summary", {"resp_corr": resp_corr, "perf_corr": perf_corr})
    return fig


def save_results_mat(
    path: Path,
    basis: np.ndarray,
    coeff_maps: np.ndarray,
    dc_map: np.ndarray,
    vent_map: np.ndarray,
    perf_map: np.ndarray,
    residual_rms: np.ndarray,
    basis_summary: Dict[str, object],
    dt: float,
) -> None:
    try:
        from scipy.io import savemat
    except Exception:
        return

    savemat(
        path,
        {
            "basis": np.asarray(basis, dtype=np.float32),
            "coeff_maps": np.asarray(coeff_maps, dtype=np.float32),
            "dc": np.asarray(dc_map, dtype=np.float32),
            "ventilation_map": np.asarray(vent_map, dtype=np.float32),
            "perfusion_map": np.asarray(perf_map, dtype=np.float32),
            "residual_rms": np.asarray(residual_rms, dtype=np.float32),
            "time_s": np.arange(basis.shape[0], dtype=np.float32) * float(dt),
            "respiration_frequency_hz": np.asarray(basis_summary["vent_ifreq_hz"], dtype=np.float32),
            "heartbeat_frequency_hz": np.asarray(basis_summary["perf_ifreq_hz"], dtype=np.float32),
            "basis_names": np.asarray(basis_summary["basis_names"], dtype=object),
            "dt": np.asarray(float(dt), dtype=np.float32),
        },
        do_compression=True,
    )


def run_shift(config: ShiftConfig) -> Dict[str, object]:
    t0 = time.time()
    output_dir = Path(config.output_dir) if config.output_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    if config.n_vent_basis < 1 or config.n_perf_basis < 1:
        raise ValueError("n_vent_basis and n_perf_basis must be >= 1")
    if not (0.0 < float(config.svd_energy_top_percent) <= 100.0):
        raise ValueError("svd_energy_top_percent must be in (0, 100]")

    vent_range, nyquist, vent_clamped = clamp_range(config.vent_range, config.dt)
    perf_range, _, perf_clamped = clamp_range(config.perf_range, config.dt)

    data, input_mask, input_meta = load_shift_input(config.data_path, config.data_key, config.mask_key)
    frames_used = resolve_frames(data.shape[2], config.dt, config.max_frames, config.max_seconds)
    data = data[:, :, :frames_used].astype(np.float32)
    nx, ny, nt = data.shape

    if input_mask is not None and input_mask.shape == (nx, ny) and np.any(input_mask):
        valid_pixels = input_mask.astype(bool)
    else:
        valid_pixels = np.ones((nx, ny), dtype=bool)
    scale = robust_scale(data, valid_pixels, NORM_PERCENTILE)
    data_norm = (data / scale).astype(np.float32)

    flat_norm = data_norm.reshape(nx * ny, nt)
    flat_raw = data.reshape(nx * ny, nt)
    baseline_norm = np.mean(flat_norm, axis=1).astype(np.float32)
    centered_norm = (flat_norm - baseline_norm[:, None]).astype(np.float32)

    centered_for_basis = centered_norm.copy()
    centered_for_basis[~valid_pixels.reshape(-1)] = 0.0
    spec = np.fft.rfft(centered_for_basis, axis=1).astype(np.complex64)
    freq = np.fft.rfftfreq(nt, d=float(config.dt)).astype(np.float32)
    vent_band_ts = bandpass_rows_from_spec(spec, freq, nt, vent_range)
    perf_band_ts = bandpass_rows_from_spec(spec, freq, nt, perf_range)

    vent_basis = hilbert_phase_cos_sin_basis_from_band_ts(
        vent_band_ts,
        config.dt,
        vent_range,
        config.n_vent_basis,
        "vent",
        config.svd_energy_top_percent,
    )
    perf_basis = hilbert_phase_cos_sin_basis_from_band_ts(
        perf_band_ts,
        config.dt,
        perf_range,
        config.n_perf_basis,
        "perf",
        config.svd_energy_top_percent,
    )
    basis = np.concatenate([vent_basis, perf_basis], axis=1).astype(np.float32)
    basis_summary = build_basis_summary(
        basis,
        config.dt,
        vent_range,
        perf_range,
        config.n_vent_basis,
        config.n_perf_basis,
    )

    coeff_norm = solve_coefficients(basis, centered_norm)
    coeff_maps = (coeff_norm * float(scale)).reshape(nx, ny, basis.shape[1]).astype(np.float32)

    baseline_raw = (baseline_norm * float(scale)).reshape(nx, ny).astype(np.float32)
    full_pred_norm = baseline_norm[:, None] + coeff_norm @ basis.T
    full_pred_raw = full_pred_norm * float(scale)
    residual_rms = np.sqrt(np.mean((full_pred_raw - flat_raw) ** 2, axis=1)).reshape(nx, ny).astype(np.float32)

    groups = make_groups(config.n_vent_basis, config.n_perf_basis)
    vent_component = harmonic_component_from_pairs(coeff_maps, groups["vent"])
    perf_component = harmonic_component_from_pairs(coeff_maps, groups["perf"])
    _, vent_map, perf_map = functional_maps_from_components(
        baseline_raw,
        vent_component,
        perf_component,
        valid_pixels,
        CLIP_PERCENTILE,
    )

    if output_dir is not None:
        np.save(output_dir / "shift_basis.npy", basis.astype(np.float32))
        np.save(output_dir / "shift_coeff_maps.npy", coeff_maps.astype(np.float32))
        np.save(output_dir / "shift_dc.npy", baseline_raw.astype(np.float32))
        np.save(output_dir / "shift_vent_map.npy", vent_map.astype(np.float32))
        np.save(output_dir / "shift_perf_map.npy", perf_map.astype(np.float32))
        np.save(output_dir / "shift_residual_rms.npy", residual_rms.astype(np.float32))
        np.save(output_dir / "shift_mask.npy", valid_pixels.astype(np.uint8))

        with open(output_dir / "shift_basis_summary.json", "w", encoding="utf-8") as f:
            json.dump(basis_summary, f, indent=2)

        save_summary_png(
            output_dir / "shift_summary_maps.png",
            {
                "SHIFT DC": baseline_raw,
                "SHIFT fractional ventilation": vent_map,
                "SHIFT normalized perfusion": perf_map,
                "SHIFT residual": residual_rms,
            },
        )
        save_basis_gallery_png(output_dir / "shift_basis_gallery.png", basis, basis_summary, config.dt)
        save_basis_spectra_png(output_dir / "shift_basis_spectra.png", basis, basis_summary, config.dt, vent_range, perf_range)
        save_ifreq_curves_png(
            output_dir / "shift_basis_ifreq_curves.png",
            np.asarray(basis_summary["vent_ifreq_hz"], dtype=np.float32),
            np.asarray(basis_summary["perf_ifreq_hz"], dtype=np.float32),
            config.dt,
        )
        save_ifreq_curves_png(
            output_dir / "shift_frequency_curves.png",
            np.asarray(basis_summary["vent_ifreq_hz"], dtype=np.float32),
            np.asarray(basis_summary["perf_ifreq_hz"], dtype=np.float32),
            config.dt,
        )
        save_results_mat(
            output_dir / "shift_results.mat",
            basis,
            coeff_maps,
            baseline_raw,
            vent_map,
            perf_map,
            residual_rms,
            basis_summary,
            config.dt,
        )

    elapsed = float(time.time() - t0)
    run_config = asdict(config)
    run_config["data_path"] = str(config.data_path)
    run_config["output_dir"] = str(output_dir) if output_dir is not None else None
    run_config["method"] = "shift"
    run_config["shape"] = [int(nx), int(ny), int(nt)]
    run_config["frames_used"] = int(frames_used)
    run_config["scale"] = float(scale)
    run_config["input"] = input_meta
    run_config["mask_used"] = bool(input_mask is not None and input_mask.shape == (nx, ny) and np.any(input_mask))
    run_config["nyquist_hz"] = float(nyquist)
    run_config["vent_range"] = [float(v) for v in vent_range]
    run_config["perf_range"] = [float(v) for v in perf_range]
    run_config["frequency_range_clamped"] = bool(vent_clamped or perf_clamped)
    run_config["elapsed_sec"] = elapsed
    run_config["basis_summary"] = basis_summary
    if output_dir is not None:
        with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)

    return {
        "basis": basis,
        "basis_summary": basis_summary,
        "coeff_maps": coeff_maps,
        "dc": baseline_raw,
        "vent_map": vent_map,
        "perf_map": perf_map,
        "residual_rms": residual_rms,
        "mask": valid_pixels,
        "dt": float(config.dt),
        "output_dir": output_dir,
        "shape": (nx, ny, nt),
        "input": input_meta,
        "run_config": run_config,
        "elapsed_sec": elapsed,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SHIFT: SVD-Hilbert Informed Functional Temporal Decomposition for Pulmonary "
            "Ventilation and Perfusion Assessment in Dynamic Lung MRI."
        )
    )
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional directory for exported arrays and plots.")
    parser.add_argument("--data-key", type=str, default=None, help="MAT key containing the dynamic image.")
    parser.add_argument("--mask-key", type=str, default="mask", help="MAT key containing a 2D mask.")
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--vent-range", type=parse_range, default=(0.05, 0.35))
    parser.add_argument("--perf-range", type=parse_range, default=(0.75, 1.25))
    parser.add_argument("--n-vent-basis", type=int, default=1)
    parser.add_argument("--n-perf-basis", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--svd-energy-top-percent", type=float, default=100.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_shift(
        ShiftConfig(
            data_path=args.data_path,
            output_dir=args.output_dir,
            data_key=args.data_key,
            mask_key=args.mask_key,
            dt=args.dt,
            vent_range=args.vent_range,
            perf_range=args.perf_range,
            n_vent_basis=args.n_vent_basis,
            n_perf_basis=args.n_perf_basis,
            max_frames=args.max_frames,
            max_seconds=args.max_seconds,
            svd_energy_top_percent=args.svd_energy_top_percent,
        )
    )
    summary = result["basis_summary"]
    print("SHIFT completed")
    print("Input:", args.data_path)
    print("Shape:", result["shape"])
    print("Basis:", list(summary["basis_names"]))
    print("Vent dominant Hz:", summary["vent_dominant_freqs_hz"])
    print("Perf dominant Hz:", summary["perf_dominant_freqs_hz"])
    if result["output_dir"] is None:
        print("No files written")
    else:
        print("Output:", result["output_dir"])
        print("Saved: SHIFT arrays, MAT results, and diagnostic plots")
    print("Elapsed: {:.2f}s".format(float(result["elapsed_sec"])))


if __name__ == "__main__":
    main()
