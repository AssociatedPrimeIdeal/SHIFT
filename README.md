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

- `data/invivo.mat`: registered Volunteer 1 BW2000 case.
- `data/phantom_varyfreq_clean.mat`: frequency-varying phantom.

## License

MIT. See `LICENSE`.
