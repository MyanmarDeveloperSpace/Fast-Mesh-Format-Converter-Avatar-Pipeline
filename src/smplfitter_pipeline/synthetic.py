from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_synthetic_fit_task(
    *,
    num_samples: int = 8,
    num_vertices: int = 6890,
    num_joints: int = 24,
    num_betas: int = 10,
    noise_std: float = 0.01,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generate a small synthetic vertex-fitting task.

    This does NOT create a valid SMPL mesh; it creates deterministic random point clouds
    with the right shapes for pipeline smoke tests and CPU benchmarking plumbing.
    For real validation, use actual SMPL/SMPL-X assets and `--real` benchmark mode.
    """
    if num_samples <= 0 or num_vertices <= 0 or num_joints <= 0:
        raise ValueError("num_samples, num_vertices, num_joints must be positive")
    rng = _rng(seed)
    # Simple "body-like" blob: centered ellipsoid + noise.
    base = rng.normal(0.0, 1.0, size=(num_vertices, 3)).astype(np.float32)
    base *= np.array([0.35, 0.9, 0.2], dtype=np.float32)  # rough human proportions
    vertices = np.stack([base + rng.normal(0, noise_std, size=base.shape).astype(np.float32) for _ in range(num_samples)], axis=0)
    joints = rng.normal(0.0, 0.4, size=(num_samples, num_joints, 3)).astype(np.float32)
    joints[:, :, 1] *= 1.2
    # Provide fake "gt" params for interface completeness.
    pose_rotvecs = rng.normal(0.0, 0.05, size=(num_samples, num_joints * 3)).astype(np.float32)
    shape_betas = rng.normal(0.0, 0.5, size=(num_samples, num_betas)).astype(np.float32)
    trans = rng.normal(0.0, 0.02, size=(num_samples, 3)).astype(np.float32)
    return {
        "vertices": vertices,
        "joints": joints,
        "pose_rotvecs": pose_rotvecs,
        "shape_betas": shape_betas,
        "trans": trans,
    }


def generate_synthetic_conversion_task(
    *,
    num_samples: int = 8,
    num_betas: int = 10,
    src_joints: int = 24,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generate deterministic synthetic SMPL-like parameter inputs for conversion plumbing tests."""
    rng = _rng(seed)
    pose_rotvecs = rng.normal(0.0, 0.2, size=(num_samples, src_joints * 3)).astype(np.float32)
    shape_betas = rng.normal(0.0, 1.0, size=(num_samples, num_betas)).astype(np.float32)
    trans = rng.normal(0.0, 0.05, size=(num_samples, 3)).astype(np.float32)
    return {"pose_rotvecs": pose_rotvecs, "shape_betas": shape_betas, "trans": trans}


def save_npz(path: str | Path, **arrays: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate small synthetic samples for smplfitter-pipeline smoke tests")
    parser.add_argument("--out", required=True, help="Output .npz path")
    parser.add_argument("--task", choices=["fit", "convert"], default="fit")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--vertices", type=int, default=6890)
    parser.add_argument("--joints", type=int, default=24)
    parser.add_argument("--num-betas", type=int, default=10)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.task == "fit":
        data = generate_synthetic_fit_task(
            num_samples=args.samples,
            num_vertices=args.vertices,
            num_joints=args.joints,
            num_betas=args.num_betas,
            noise_std=args.noise_std,
            seed=args.seed,
        )
    else:
        data = generate_synthetic_conversion_task(num_samples=args.samples, num_betas=args.num_betas, src_joints=args.joints, seed=args.seed)
    path = save_npz(args.out, **data)
    print(f"Wrote synthetic {args.task} sample: {path}")
    for k, v in data.items():
        print(f"  {k}: {v.shape} {v.dtype}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
