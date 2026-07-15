# SHIFT

SVD-Hilbert Informed Functional Temporal decomposition for pulmonary ventilation and perfusion assessment in dynamic lung MRI.

## Install

```bash
pip install -r requirements.txt
```

## Quick Start

Run the notebook demo from the repository root:

```bash
jupyter notebook demo.ipynb
```

Or run the CLI on a MAT file:

```bash
python shift.py --data-path data/invivo.mat --data-key registered_image --mask-key mask --dt 0.2052
```

## Repository Layout

- `shift.py`: core SHIFT pipeline, plotting utilities, and CLI entry point.
- `demo.ipynb`: notebook demo for the bundled in-vivo and phantom examples.
- `data/`: bundled demo inputs and a small manifest describing them.

## Bundled Demo Data

- `data/invivo.mat`: full-frame registered Volunteer 1 BW2000 case from the paper Figure 2 (`128 x 128 x 230`, no spatial or temporal crop).
- `data/phantom_varyfreq_clean.mat`: full-frame frequency-varying phantom (`150 x 150 x 240`, rotated 90 degrees clockwise and flipped horizontally, no spatial or temporal crop).

The repository keeps the demo data small enough for reproducible examples and strips local path metadata from the public-facing manifest and loader outputs.

## License

MIT. See `LICENSE`.
