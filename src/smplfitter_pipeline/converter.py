from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Optional, Sequence

import numpy as np
import torch

from .models import load_body_model, _require_smplfitter

try:
    from smplfitter.pt import BodyConverter, BodyFitter
except Exception:  # pragma: no cover
    BodyConverter = None  # type: ignore[assignment]
    BodyFitter = None  # type: ignore[assignment]


ModelName = Literal["smpl", "smplx", "smplh", "smplh16"]


def _default_num_joints(model_name: str) -> int:
    # SMPL/SMPL+H use 24 joints in smplfitter; SMPL-X uses 55 in the default config.
    return 55 if model_name.lower() == "smplx" else 24


@dataclass(slots=True)
class ConversionConfig:
    """Configuration for CPU-friendly fitting/conversion.

    Defaults are chosen for 8 GB RAM / Ryzen 7 5700U:
    - CPU device
    - small batch size
    - limited iteration count
    - optional vertex subsampling for speed
    """

    device: str = "cpu"
    num_betas: int = 10
    batch_size: int = 8
    num_iter: int = 2
    beta_regularizer: float = 1.0
    beta_regularizer2: float = 0.0
    final_adjust_rots: bool = True
    vertex_subset_size: Optional[int] = 1024  # None means use all vertices
    vertex_subset_seed: int = 0
    num_threads: Optional[int] = None  # applied to torch
    dtype: str = "float32"
    requested_keys: tuple[str, ...] = ("pose_rotvecs", "shape_betas", "trans")


@dataclass(slots=True)
class ConversionResult:
    """In-memory result for one batch."""

    pose_rotvecs: np.ndarray
    shape_betas: np.ndarray
    trans: np.ndarray
    num_vertices: int
    num_joints: int
    model_name: str
    gender: str
    timing_ms: float
    meta: dict[str, Any] = field(default_factory=dict)

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {
            "pose_rotvecs": self.pose_rotvecs,
            "shape_betas": self.shape_betas,
            "trans": self.trans,
        }


def set_cpu_threads(num_threads: Optional[int]) -> None:
    """Set conservative CPU thread counts for stable small-batch performance."""
    if num_threads is None:
        return
    n = max(1, int(num_threads))
    torch.set_num_threads(n)
    # interop threads can only be set before some kernels initialize; ignore failures.
    try:
        torch.set_num_interop_threads(min(n, 4))
    except RuntimeError:
        pass
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))


def _as_torch_dtype(name: str) -> torch.dtype:
    mapping = {"float32": torch.float32, "float64": torch.float64, "float16": torch.float16}
    if name not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}. Choose from {sorted(mapping)}")
    return mapping[name]


def _select_vertex_subset(
    num_vertices: int,
    subset_size: Optional[int],
    seed: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if subset_size is None or subset_size >= num_vertices:
        return None
    if subset_size <= 0:
        raise ValueError("vertex_subset_size must be positive or None")
    rng = np.random.default_rng(seed)
    # Deterministic random subset; for production you can replace with a curated template subset.
    idx = np.sort(rng.choice(num_vertices, size=subset_size, replace=False).astype(np.int64))
    return torch.from_numpy(idx).to(device=device)


def _chunked(items: Sequence[Any], batch_size: int) -> Iterator[Sequence[Any]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _to_tensor_batch(
    arrays: Sequence[np.ndarray],
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    if not arrays:
        raise ValueError(f"No {name} provided")
    try:
        batch = np.stack([np.asarray(a, dtype=np.float32) for a in arrays], axis=0)
    except Exception as e:
        shapes = [np.asarray(a).shape for a in arrays]
        raise ValueError(f"{name} must have consistent shapes for batching; got shapes {shapes[:5]}") from e
    t = torch.from_numpy(batch).to(device=device, dtype=dtype)
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} contains NaN/Inf values")
    return t


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_npz(path: str | Path, result: ConversionResult) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_npz_dict()
    payload["meta_json"] = np.asarray(json.dumps({"model_name": result.model_name, "gender": result.gender, **result.meta}))
    np.savez_compressed(out, **payload)
    return out


def maybe_export_obj(vertices: np.ndarray, faces: np.ndarray, path: str | Path) -> Path:
    """Write a minimal OBJ (vertices + triangular faces). No materials/textures."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (V,3), got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must be (F,3), got {faces.shape}")
    with out.open("w", encoding="utf-8") as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        # OBJ is 1-based
        for tri in faces:
            f.write(f"f {int(tri[0])+1} {int(tri[1])+1} {int(tri[2])+1}\n")
    return out


class SMPLFitterConverter:
    """High-level CPU-first converter around smplfitter's PyTorch backend.

    This class owns model/fitter/converter instances and exposes batch-safe methods.
    It avoids loading real proprietary body assets in tests by allowing injected
    model/fitter objects.
    """

    def __init__(
        self,
        config: Optional[ConversionConfig] = None,
        *,
        body_model: Any = None,
        fitter: Any = None,
        converter: Any = None,
    ) -> None:
        self.config = config or ConversionConfig()
        set_cpu_threads(self.config.num_threads)
        self.device = torch.device(self.config.device)
        self.dtype = _as_torch_dtype(self.config.dtype)
        self.body_model = body_model
        self.fitter = fitter
        self.converter = converter
        self._vertex_subset: Optional[torch.Tensor] = None

    def _ensure_runtime(self) -> None:
        _require_smplfitter()
        if BodyFitter is None or BodyConverter is None:
            raise ImportError("smplfitter.pt BodyFitter/BodyConverter unavailable")

    def load_target_model(
        self,
        model_name: ModelName,
        gender: str = "neutral",
        model_root: Optional[str | Path] = None,
        num_betas: Optional[int] = None,
    ) -> Any:
        """Load the target body model and construct a fitter.

        If `vertex_subset_size` is configured, the model is loaded with a deterministic
        vertex subset (smplfitter-native) for CPU speed/memory. Input vertices can then be
        passed either as the full mesh (will be indexed) or already-subset vertices.
        """
        self._ensure_runtime()
        nbetas = self.config.num_betas if num_betas is None else int(num_betas)

        subset_indices = None
        if self.config.vertex_subset_size is not None:
            # We need the full vertex count to build a deterministic subset. Load metadata by
            # resolving file and using known counts as fallback; safest is to load full model
            # only when necessary. Use a conservative heuristic based on model name.
            full_count = 10475 if model_name.lower() in ("smplx", "smplxlh") else 6890
            subset_indices = _select_vertex_subset(
                num_vertices=full_count,
                subset_size=self.config.vertex_subset_size,
                seed=self.config.vertex_subset_seed,
                device=self.device,
            )

        model = load_body_model(
            model_name=model_name,
            gender=gender,
            num_betas=nbetas,
            model_root=model_root,
            device=self.device,
            vertex_subset=subset_indices.detach().cpu().numpy() if subset_indices is not None else None,
        )
        self.body_model = model
        self.fitter = BodyFitter(model, enable_kid=False).to(self.device)
        # Try to script for a small CPU win; fall back silently (scripting can fail on some builds).
        try:
            self.fitter = torch.jit.script(self.fitter)
        except Exception:
            pass
        # Keep subset indices for indexing full-mesh inputs.
        self._vertex_subset = subset_indices
        return model

    def load_converter(
        self,
        src_model_name: ModelName,
        dst_model_name: ModelName,
        src_gender: str = "neutral",
        dst_gender: str = "neutral",
        model_root: Optional[str | Path] = None,
        num_betas: Optional[int] = None,
    ) -> Any:
        """Load source/destination models and a smplfitter BodyConverter."""
        self._ensure_runtime()
        nbetas = self.config.num_betas if num_betas is None else int(num_betas)
        src = load_body_model(src_model_name, src_gender, nbetas, model_root, self.device)
        dst = load_body_model(dst_model_name, dst_gender, nbetas, model_root, self.device)
        conv = BodyConverter(src, dst).to(self.device)
        try:
            conv = torch.jit.script(conv)
        except Exception:
            pass
        self.converter = conv
        self.body_model = dst
        return conv

    @property
    def vertex_subset(self) -> Optional[torch.Tensor]:
        return self._vertex_subset

    def _prepare_vertices(self, vertices: torch.Tensor) -> torch.Tensor:
        if vertices.ndim != 3 or vertices.shape[-1] != 3:
            raise ValueError(f"vertices must have shape (B, N, 3), got {tuple(vertices.shape)}")
        if self._vertex_subset is not None:
            subset_n = int(self._vertex_subset.numel())
            # If input already matches the model's (possibly subset) vertex count, accept as-is.
            model_n = int(getattr(self.body_model, "num_vertices", subset_n))
            if vertices.shape[1] == model_n:
                return vertices
            # If caller passed a full mesh, index it down to the configured subset.
            max_idx = int(self._vertex_subset.max().item())
            if vertices.shape[1] > max_idx:
                vertices = vertices.index_select(1, self._vertex_subset)
            else:
                raise ValueError(
                    f"Vertex count {vertices.shape[1]} is incompatible with model vertices ({model_n}) "
                    f"or configured subset (size {subset_n}, max index {max_idx})."
                )
        return vertices

    @torch.inference_mode()
    def fit_vertices(
        self,
        vertices: Sequence[np.ndarray] | np.ndarray,
        joints: Optional[Sequence[np.ndarray] | np.ndarray] = None,
        vertex_weights: Optional[np.ndarray] = None,
        joint_weights: Optional[np.ndarray] = None,
    ) -> ConversionResult:
        """Fit target model parameters to nonparametric vertices/point clouds.

        Args:
            vertices: (B,N,3) array or sequence of (N,3) arrays.
            joints: Optional (B,J,3) or sequence of (J,3). If omitted, smplfitter regresses joints.
        """
        if self.fitter is None or self.body_model is None:
            raise RuntimeError("Target model/fitter not loaded. Call load_target_model() first.")

        if isinstance(vertices, np.ndarray) and vertices.ndim == 3:
            batches = [vertices]
        elif isinstance(vertices, np.ndarray) and vertices.ndim == 2:
            batches = [vertices[None, ...]]
        else:
            # sequence path: chunk into memory-bounded batches
            seq = list(vertices)
            batches = None
            seq_list = seq

        results_pose = []
        results_betas = []
        results_trans = []
        total_ms = 0.0
        total_n = 0

        def run_batch(vb_np: np.ndarray, jb_np: Optional[np.ndarray]) -> None:
            nonlocal total_ms, total_n
            vb = torch.from_numpy(np.asarray(vb_np, dtype=np.float32)).to(self.device, dtype=self.dtype)
            vb = self._prepare_vertices(vb)
            jb = None
            if jb_np is not None:
                jb = torch.from_numpy(np.asarray(jb_np, dtype=np.float32)).to(self.device, dtype=self.dtype)
            vw = None
            jw = None
            if vertex_weights is not None:
                vw = torch.from_numpy(np.asarray(vertex_weights, dtype=np.float32)).to(self.device, dtype=self.dtype)
            if joint_weights is not None:
                jw = torch.from_numpy(np.asarray(joint_weights, dtype=np.float32)).to(self.device, dtype=self.dtype)

            t0 = time.perf_counter()
            fit = self.fitter.fit(
                target_vertices=vb,
                target_joints=jb,
                vertex_weights=vw,
                joint_weights=jw,
                num_iter=int(self.config.num_iter),
                beta_regularizer=float(self.config.beta_regularizer),
                beta_regularizer2=float(self.config.beta_regularizer2),
                final_adjust_rots=bool(self.config.final_adjust_rots),
                requested_keys=list(self.config.requested_keys),
            )
            # synchronize not needed on CPU; keep timing honest
            total_ms += (time.perf_counter() - t0) * 1000.0
            results_pose.append(fit["pose_rotvecs"].detach().cpu().numpy())
            results_betas.append(fit["shape_betas"].detach().cpu().numpy())
            results_trans.append(fit["trans"].detach().cpu().numpy())
            total_n += vb.shape[0]

        if isinstance(vertices, np.ndarray):
            vb_np = np.asarray(vertices, dtype=np.float32)
            if vb_np.ndim == 2:
                vb_np = vb_np[None, ...]
            jb_np = None
            if joints is not None:
                jb_np = np.asarray(joints, dtype=np.float32)
                if jb_np.ndim == 2:
                    jb_np = jb_np[None, ...]
            # Chunk large arrays to keep peak memory bounded.
            for i in range(0, vb_np.shape[0], self.config.batch_size):
                run_batch(vb_np[i : i + self.config.batch_size], None if jb_np is None else jb_np[i : i + self.config.batch_size])
        else:
            # Sequence input: materialize only one batch at a time.
            if joints is not None:
                joints_list = list(joints)
                if len(joints_list) != len(seq_list):
                    raise ValueError("vertices and joints sequences must have same length")
            else:
                joints_list = None
            for start in range(0, len(seq_list), self.config.batch_size):
                vb = np.stack([np.asarray(v, dtype=np.float32) for v in seq_list[start : start + self.config.batch_size]], axis=0)
                jb = None
                if joints_list is not None:
                    jb = np.stack([np.asarray(j, dtype=np.float32) for j in joints_list[start : start + self.config.batch_size]], axis=0)
                run_batch(vb, jb)

        pose = np.concatenate(results_pose, axis=0) if results_pose else np.empty((0, 0), dtype=np.float32)
        betas = np.concatenate(results_betas, axis=0) if results_betas else np.empty((0, 0), dtype=np.float32)
        trans = np.concatenate(results_trans, axis=0) if results_trans else np.empty((0, 3), dtype=np.float32)
        model_name = getattr(self.body_model, "model_name", "unknown")
        gender = getattr(self.body_model, "gender", "unknown")
        return ConversionResult(
            pose_rotvecs=pose,
            shape_betas=betas,
            trans=trans,
            num_vertices=int(getattr(self.body_model, "num_vertices", pose.shape[-1] // 3)),
            num_joints=int(getattr(self.body_model, "num_joints", _default_num_joints(str(model_name)))),
            model_name=str(model_name),
            gender=str(gender),
            timing_ms=total_ms,
            meta={
                "num_samples": total_n,
                "batch_size": self.config.batch_size,
                "num_iter": self.config.num_iter,
                "device": str(self.device),
                "vertex_subset_size": self.config.vertex_subset_size,
                "ms_per_sample": (total_ms / total_n) if total_n else None,
            },
        )

    @torch.inference_mode()
    def convert_params(
        self,
        pose_rotvecs: np.ndarray,
        shape_betas: np.ndarray,
        trans: np.ndarray,
        *,
        source_model_name: Optional[ModelName] = None,
        target_model_name: Optional[ModelName] = None,
        source_gender: str = "neutral",
        target_gender: str = "neutral",
        model_root: Optional[str | Path] = None,
        num_betas: Optional[int] = None,
        known_output_pose_rotvecs: Optional[np.ndarray] = None,
        known_output_shape_betas: Optional[np.ndarray] = None,
    ) -> ConversionResult:
        """Direct parametric conversion (e.g., SMPL -> SMPL-X) via vertex transfer + fitting."""
        if self.converter is None:
            if source_model_name is None or target_model_name is None:
                raise RuntimeError(
                    "No converter loaded. Either call load_converter() first or pass "
                    "source_model_name and target_model_name."
                )
            self.load_converter(
                source_model_name, target_model_name,
                src_gender=source_gender, dst_gender=target_gender,
                model_root=model_root, num_betas=num_betas,
            )
        assert self.converter is not None

        pose = np.asarray(pose_rotvecs, dtype=np.float32)
        betas = np.asarray(shape_betas, dtype=np.float32)
        tr = np.asarray(trans, dtype=np.float32)
        if pose.ndim == 1:
            pose = pose[None, :]
        if betas.ndim == 1:
            betas = betas[None, :]
        if tr.ndim == 1:
            tr = tr[None, :]
        n = pose.shape[0]
        if betas.shape[0] != n or tr.shape[0] != n:
            raise ValueError("pose_rotvecs, shape_betas, trans must have matching batch size")

        out_pose, out_betas, out_trans = [], [], []
        total_ms = 0.0
        for i in range(0, n, self.config.batch_size):
            p = torch.from_numpy(pose[i : i + self.config.batch_size]).to(self.device, dtype=self.dtype)
            b = torch.from_numpy(betas[i : i + self.config.batch_size]).to(self.device, dtype=self.dtype)
            t = torch.from_numpy(tr[i : i + self.config.batch_size]).to(self.device, dtype=self.dtype)
            kwargs: dict[str, Any] = {
                "pose_rotvecs": p,
                "shape_betas": b,
                "trans": t,
                "num_iter": int(self.config.num_iter),
            }
            if known_output_pose_rotvecs is not None:
                kwargs["known_output_pose_rotvecs"] = torch.from_numpy(
                    np.asarray(known_output_pose_rotvecs[i : i + self.config.batch_size], dtype=np.float32)
                ).to(self.device, dtype=self.dtype)
            if known_output_shape_betas is not None:
                kwargs["known_output_shape_betas"] = torch.from_numpy(
                    np.asarray(known_output_shape_betas[i : i + self.config.batch_size], dtype=np.float32)
                ).to(self.device, dtype=self.dtype)
            t0 = time.perf_counter()
            out = self.converter.convert(**kwargs)
            total_ms += (time.perf_counter() - t0) * 1000.0
            out_pose.append(out["pose_rotvecs"].detach().cpu().numpy())
            out_betas.append(out["shape_betas"].detach().cpu().numpy())
            out_trans.append(out["trans"].detach().cpu().numpy())

        dst = getattr(self.converter, "body_model_out", self.body_model)
        model_name = getattr(dst, "model_name", target_model_name or "unknown")
        gender = getattr(dst, "gender", target_gender)
        return ConversionResult(
            pose_rotvecs=np.concatenate(out_pose, axis=0),
            shape_betas=np.concatenate(out_betas, axis=0),
            trans=np.concatenate(out_trans, axis=0),
            num_vertices=int(getattr(dst, "num_vertices", -1)),
            num_joints=int(getattr(dst, "num_joints", -1)),
            model_name=str(model_name),
            gender=str(gender),
            timing_ms=total_ms,
            meta={
                "num_samples": n,
                "batch_size": self.config.batch_size,
                "num_iter": self.config.num_iter,
                "device": str(self.device),
                "mode": "parametric_convert",
                "ms_per_sample": (total_ms / n) if n else None,
            },
        )

    @torch.inference_mode()
    def forward_vertices(
        self,
        pose_rotvecs: np.ndarray,
        shape_betas: np.ndarray,
        trans: np.ndarray,
    ) -> np.ndarray:
        """Run the loaded body model forward pass (for validation / export)."""
        if self.body_model is None:
            raise RuntimeError("No body model loaded")
        p = torch.from_numpy(np.asarray(pose_rotvecs, dtype=np.float32)).to(self.device, dtype=self.dtype)
        b = torch.from_numpy(np.asarray(shape_betas, dtype=np.float32)).to(self.device, dtype=self.dtype)
        t = torch.from_numpy(np.asarray(trans, dtype=np.float32)).to(self.device, dtype=self.dtype)
        if p.ndim == 1:
            p = p[None, :]
        if b.ndim == 1:
            b = b[None, :]
        if t.ndim == 1:
            t = t[None, :]
        out = self.body_model(pose_rotvecs=p, shape_betas=b, trans=t)
        return out["vertices"].detach().cpu().numpy()
