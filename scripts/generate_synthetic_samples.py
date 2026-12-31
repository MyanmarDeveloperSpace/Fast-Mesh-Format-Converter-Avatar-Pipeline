#!/usr/bin/env python
"""Generate small synthetic samples for smplfitter-pipeline smoke tests.

Examples:
  python scripts/generate_synthetic_samples.py --out data/synth_fit.npz --task fit --samples 8
  python scripts/generate_synthetic_samples.py --out data/synth_convert.npz --task convert --samples 8
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running without installing the package.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smplfitter_pipeline.synthetic import main


if __name__ == "__main__":
    raise SystemExit(main())
