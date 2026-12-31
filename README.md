<div align="center">

# Fast Mesh Format Converter & Avatar Pipeline

**CPU-first SMPL/SMPL-X fitting & conversion pipeline powered by `smplfitter`**

*Fast geometry-based body-model conversion for constrained hardware (8 GB RAM, no GPU required).*

</div>

---

## Overview

`smplfitter-pipeline` is a lightweight, production-clean Python pipeline for converting 3D human body data into parametric body-model parameters.

It wraps [`isarandi/smplfitter`](https://github.com/isarandi/smplfitter) (Neural Localizer Fields, NeurIPS 2024) with a systems-focused interface:

- **Mesh / point cloud -> SMPL / SMPL-X / SMPL+H parameters** (`pose_rotvecs`, `shape_betas`, `trans`)
- **Direct SMPL <-> SMPL-X parameter conversion**
- **CPU-first batch processing** with memory-bounded chunking
- **Reproducible smoke tests** (synthetic samples, no licensed assets required)
- **Benchmark reports** (JSON + Markdown) with honest CPU timings

> This project focuses on practical pipeline engineering (CLI/API, reproducibility, memory limits, benchmarking) — not on inventing a new ML model.

## Why this project

Traditional body-model fitting pipelines can be slow, GPU-dependent, or hard to operate in constrained environments. `smplfitter` provides a fast geometric fitting approach (Kabsch-based orientation estimation + linear least-squares shape solve). This repo packages that capability into a clean, CPU-safe workflow for real engineering use.

---

## Features

| Capability | Details |
|---|---|
| **Vertex/point-cloud fitting** | Fit target body-model parameters from `(B, N, 3)` vertices (and optional joints) |
| **Model conversion** | Convert parametric SMPL <-> SMPL-X via vertex transfer + fitting |
| **CPU-first defaults** | `torch.device("cpu")`, small batches, configurable thread count |
| **Memory controls** | Chunked batching, optional vertex subsampling (default 1024) |
| **Reproducible smoke tests** | Deterministic synthetic NPZ samples (no SMPL assets needed) |
| **Benchmarking** | Wall-clock timing, fits/sec, RSS memory, mean/max/p95 vertex error, JSON/MD reports |
| **Clean interfaces** | Typed Python API + `argparse` CLI (`convert`, `benchmark`, `inspect`) |

---

## Project structure

```text
.
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   └── smplfitter_pipeline/
│       ├── __init__.py
│       ├── models.py        # Body model path resolution + safe loading
│       ├── converter.py     # Batch/chunked fitting & conversion engine
│       ├── benchmark.py     # Timing/memory/error metrics + report generation
│       ├── cli.py           # convert / benchmark / inspect commands
│       └── synthetic.py     # Deterministic synthetic data generator
├── scripts/
│   └── generate_synthetic_samples.py
└── tests/
    └── test_converter.py
```

---

## Requirements

### System (target/design profile)

- **CPU:** AMD Ryzen 7 5700U (8C/16T) or similar x64 CPU
- **RAM:** 8 GB (works with small batches; default batch size 1–8)
- **GPU:** Not required (no CUDA/ROCm/DirectML assumed)
- **Disk:** ~1 GB for env + code; extra space only if you export meshes/reports

### Software

- **Python:** 3.10+
- **OS:** Windows/Linux/macOS (developed for Windows/CPU-first use)

### Python dependencies (why they are needed)

| Package | Why it is needed |
|---|---|
| `numpy` | Array I/O, synthetic data generation, metric computation, NPZ handling |
| `torch` (CPU build is enough) | Tensor runtime used by `smplfitter` PyTorch backend and CPU inference/fit execution |
| `smplfitter[pytorch]` | Core algorithm: body models, fitting (`BodyFitter`), and conversion (`BodyConverter`) |
| `pytest` *(dev)* | Runs unit tests (fake models, no licensed assets required) |
| `psutil` *(optional)* | Best-effort process RSS memory reporting in benchmarks |
| `trimesh` *(optional)* | Optional mesh I/O workflows (not required by default CLI) |

Install the CPU-friendly set only; no heavy GUI/viewer dependencies are required.

---

## Dataset & model files (important)

### Do you need a dataset to run this repo?

- **No dataset is required for smoke tests.**  
  The included synthetic generator creates small deterministic NPZ inputs for pipeline validation and benchmark plumbing.
- **For real SMPL/SMPL-X fitting/conversion, you need official body model asset files** (licensed).  
  These are model parameter files (not a training dataset).

### Required model assets (for real runs)

You must download/register the official body models yourself:

- **SMPL:** https://smpl.is.tue.mpg.de/
- **SMPL-X:** https://smpl-x.is.tue.mpg.de/
- **SMPL+H / MANO:** https://mano.is.tue.mpg.de/ (needed for SMPL+H workflows)

For SMPL <-> SMPL-X conversion, also place the transfer setup files used by `smplfitter`:

- `smpl2smplx_deftrafo_setup.pkl`
- `smplx2smpl_deftrafo_setup.pkl`

### Expected directory layout

Place assets under a `body_models/` directory (or point to it via env var / CLI):

```text
body_models/
  smpl/
    basicmodel_f_lbs_10_207_0_v1.1.0.pkl
    basicmodel_m_lbs_10_207_0_v1.1.0.pkl
    basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
  smplx/
    SMPLX_FEMALE.npz
    SMPLX_MALE.npz
    SMPLX_NEUTRAL.npz
  smplh/                  # optional
    ...
  smpl2smplx_deftrafo_setup.pkl
  smplx2smpl_deftrafo_setup.pkl
```

### Environment variables

- `SMPLFITTER_BODY_MODELS` (**recommended**): path to the directory containing `smpl/`, `smplx/`, etc.
- `DATA_ROOT` (optional): if set, the pipeline also checks `$DATA_ROOT/body_models`

You can also pass `--model-root <path>` explicitly to CLI commands.

### License / usage note

SMPL/SMPL-X/SMPL+H assets are **licensed by their original providers** (typically research-use terms). Do **not** redistribute them in this repository.

---

## Installation

### 1) Clone the repository

```bash
git clone https://github.com/MyanmarDeveloperSpace/Fast-Mesh-Format-Converter-Avatar-Pipeline.git
cd Fast-Mesh-Format-Converter-Avatar-Pipeline
```

### 2) Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux/macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

Or install in editable/dev mode:

```bash
pip install -e .[dev]
```

> If PyTorch is not already installed, install a CPU build from the official PyTorch instructions for your platform, then install the rest of the requirements.

---

## How to run

### A) Start Web UI (local)

`ash
python -m smplfitter_pipeline.cli serve --host 127.0.0.1 --port 8000
`

Then open http://127.0.0.1:8000/ (it auto-opens by default). The Web UI supports:
- **image upload -> 3D preview** (subject-crop + depth-from-luminance point cloud using input image colors, CPU-friendly demo)
- synthetic sample generation
- NPZ inspection
- proxy benchmark (no SMPL assets)
- point-cloud preview (for ertices arrays)

> Note: The image upload feature is a **visual 3D preview** (depth-from-luminance point cloud), not a true photo-to-SMPL reconstruction. Real SMPL/SMPL-X fitting/conversion still requires licensed body model assets and is done via CLI commands after placing assets in ody_models/.

### B) Quick smoke test (no SMPL assets required)

Generate small synthetic samples:

```bash
python scripts/generate_synthetic_samples.py --out data/synth_fit.npz --task fit --samples 8 --vertices 6890 --joints 24
python scripts/generate_synthetic_samples.py --out data/synth_convert.npz --task convert --samples 8
```

Inspect a generated NPZ:

```bash
python -m smplfitter_pipeline.cli inspect --input data/synth_fit.npz
```

Run a proxy benchmark (validates pipeline/reporting only):

```bash
python -m smplfitter_pipeline.cli benchmark --task both --samples 33 --out-dir reports --name smoke_proxy
```

Outputs:
- `reports/smoke_proxy.json`
- `reports/smoke_proxy.md`

### C) Real fit: vertices/point cloud -> SMPL parameters (requires assets)

Input NPZ must contain `vertices` with shape `(B, N, 3)` (optional `joints` with shape `(B, J, 3)`).

```bash
python -m smplfitter_pipeline.cli convert \
  --mode vertices \
  --model smpl \
  --gender neutral \
  --model-root body_models \
  --input data/my_vertices.npz \
  --out-dir outputs \
  --name smpl_fit \
  --batch-size 4 \
  --num-iter 2 \
  --vertex-subset 1024 \
  --num-threads 8 \
  --device cpu
```

Output:
- `outputs/smpl_fit.npz` (`pose_rotvecs`, `shape_betas`, `trans`, `meta_json`)

Optional mesh export (off by default; can use more RAM/disk):

```bash
python -m smplfitter_pipeline.cli convert --mode vertices ... --export-mesh
```

### D) Real conversion: SMPL -> SMPL-X (requires assets)

Input NPZ must contain `pose_rotvecs`, `shape_betas`, `trans`.

```bash
python -m smplfitter_pipeline.cli convert \
  --mode params \
  --src-model smpl \
  --dst-model smplx \
  --src-gender neutral \
  --dst-gender neutral \
  --model-root body_models \
  --input data/smpl_params.npz \
  --out-dir outputs \
  --name smpl_to_smplx \
  --batch-size 8 \
  --num-iter 2 \
  --num-threads 8
```

For SMPL-X -> SMPL, swap `--src-model` and `--dst-model`.

### E) Real benchmark (requires assets)

```bash
python -m smplfitter_pipeline.cli benchmark \
  --real \
  --task fit \
  --model smpl \
  --gender neutral \
  --model-root body_models \
  --samples 33 \
  --batch-size 4 \
  --num-iter 2 \
  --vertex-subset 1024 \
  --num-threads 8 \
  --out-dir reports \
  --name cpu_real_fit
```

The benchmark report includes:
- total ms / ms per sample / fits per second
- peak RSS memory (best-effort)
- mean/max/p95 vertex error when ground-truth vertices are provided

---

## Python API (quick example)

```python
from smplfitter_pipeline import SMPLFitterConverter, ConversionConfig

cfg = ConversionConfig(
    device="cpu",          # CPU-first default
    batch_size=4,          # safe for 8 GB RAM
    num_iter=2,
    vertex_subset_size=1024,
    num_threads=8,
)

converter = SMPLFitterConverter(cfg)
converter.load_target_model("smpl", gender="neutral", model_root="body_models")

# vertices: numpy array with shape (B, N, 3)
result = converter.fit_vertices(vertices)
print(result.pose_rotvecs.shape, result.shape_betas.shape, result.trans.shape)
print(result.meta)
```

---

## Performance notes (honest)

- `smplfitter` README (GPU reference, RTX 3090): reports very high throughput (e.g., 33 meshes in ~28.4 ms in a cited setup).
- Legacy optimization baselines cited by the paper/project are far slower (minutes-scale for small batches).
- **This pipeline is CPU-first by design.** On an AMD Ryzen 7 5700U (8 GB RAM), expect slower-than-GPU timings, but practical small-batch throughput when using:
  - `--vertex-subset 256-1024`
  - `--num-iter 1-3`
  - `--batch-size 1-8`
  - `--num-threads` tuned to your machine

Always trust the measured local report over paper GPU numbers.

---

## Limitations

- **No GPU assumption:** CUDA/ROCm/DirectML are not required or assumed.
- **Licensed assets not included:** SMPL/SMPL-X/SMPL+H model files must be downloaded separately.
- **Correspondence required:** fitting expects vertices/joints in model-compatible correspondence (not unordered raw scans).
- **Approximation error:** conversion is fitting-based; exactness depends on pose/shape/iterations.
- **No clothing/hair dynamics:** SMPL-family parameters cannot represent non-rigid garment/hair details.
- **Scale/registration sensitivity:** inconsistent units or coordinate frames can cause translation/scale drift.

---

## Development

Run tests (no SMPL assets required; uses fake models):

```bash
python -m pytest -q
```

Compile check:

```bash
python -m py_compile src/smplfitter_pipeline/*.py scripts/generate_synthetic_samples.py
```

---

## Acknowledgements

- [`isarandi/smplfitter`](https://github.com/isarandi/smplfitter) for the core fast fitting/conversion implementation
- SMPL / SMPL-X / SMPL+H model authors and maintainers for the body model assets (licensed separately)

## License

This repository's code is released under the **MIT License** (see `pyproject.toml` metadata).  
Body model assets (SMPL/SMPL-X/SMPL+H) remain under their respective official licenses.





