from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

# smplfitter has backends; we use the PyTorch backend for CPU-first execution.
try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from smplfitter.pt import BodyModel
    import smplfitter.common as _smplfitter_common
except Exception as exc:  # pragma: no cover - exercised in environments without deps
    BodyModel = None  # type: ignore[assignment]
    _smplfitter_common = None  # type: ignore[assignment]
    _SMPLFITTER_IMPORT_ERROR = exc
else:
    _SMPLFITTER_IMPORT_ERROR = None


DEFAULT_MODEL_ROOT = Path("body_models")
ENV_MODEL_DIR = "SMPLFITTER_BODY_MODELS"
ENV_DATA_ROOT = "DATA_ROOT"


def _require_torch() -> None:
    if _TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "PyTorch is required for smplfitter-pipeline. Install a CPU build with: pip install torch"
        ) from _TORCH_IMPORT_ERROR


def _require_smplfitter() -> None:
    _require_torch()
    if _SMPLFITTER_IMPORT_ERROR is not None:
        raise ImportError(
            "smplfitter (PyTorch backend) is required for model loading/conversion. "
            "Install with: pip install \"smplfitter[pytorch]\". "
            f"Original import error: {_SMPLFITTER_IMPORT_ERROR}"
        ) from _SMPLFITTER_IMPORT_ERROR


def default_search_roots() -> list[Path]:
    """Return candidate roots where body model files may live."""
    roots: list[Path] = []
    env = os.environ.get(ENV_MODEL_DIR)
    if env:
        roots.append(Path(env).expanduser())
    data_root = os.environ.get(ENV_DATA_ROOT)
    if data_root:
        roots.append(Path(data_root).expanduser() / "body_models")
    roots.append(Path.cwd() / "body_models")
    # smplfitter's own user-data default (Linux/macOS); keep as a hint on Windows too.
    home = Path.home()
    roots.append(home / ".local" / "share" / "smplfitter" / "body_models")
    roots.append(home / "AppData" / "Local" / "smplfitter" / "body_models")
    # de-duplicate while preserving order
    seen: set[str] = set()
    uniq: list[Path] = []
    for r in roots:
        key = str(r).lower()
        if key not in seen:
            uniq.append(r)
            seen.add(key)
    return uniq


def resolve_body_model_path(
    model_name: str,
    gender: str = "neutral",
    model_root: Optional[str | Path] = None,
    num_betas: int = 10,
) -> Path:
    """Resolve the expected model file path and validate it exists.

    The actual filename conventions follow smplfitter (e.g. SMPL uses .pkl, SMPL-X .npz).
    This function gives a clear, actionable error when assets are missing.
    """
    _require_smplfitter()
    assert _smplfitter_common is not None

    roots = [Path(model_root).expanduser()] if model_root else default_search_roots()
    tried: list[Path] = []
    for root in roots:
        try:
            path = Path(_smplfitter_common.get_model_path(str(root), model_name, gender))
        except Exception:
            # Fall back to a best-effort expected location for error reporting.
            path = Path(root) / model_name.lower()
        tried.append(path)
        if path.is_file():
            return path

    tried_str = "\n".join(f"  - {p}" for p in tried)
    raise FileNotFoundError(
        "Body model file not found. smplfitter needs licensed SMPL/SMPL-X/SMPL+H assets.\n"
        f"Requested model={model_name!r} gender={gender!r} num_betas={num_betas}.\n"
        "Tried:\n"
        f"{tried_str}\n\n"
        "Fix:\n"
        f"  1) Download/register models (see smplfitter README) and place them under a body_models/ dir.\n"
        f"  2) Or set {ENV_MODEL_DIR} to the directory containing model folders (smpl/, smplx/, smplh/...).\n"
        "  3) Or pass --model-root / model_root explicitly.\n"
        "Note: SMPL/SMPL-X assets are licensed for research use; do not redistribute them."
    )


def load_body_model(
    model_name: str,
    gender: str = "neutral",
    num_betas: int = 10,
    model_root: Optional[str | Path] = None,
    device: str | Any = "cpu",
    vertex_subset: Any = None,
    vertex_subset_size: Optional[int] = None,
) -> Any:
    """Load a smplfitter PyTorch BodyModel on CPU by default.

    Args:
        model_name: 'smpl', 'smplx', 'smplh', 'smplh16', etc.
        gender: 'neutral', 'male', 'female'.
        num_betas: Number of shape coefficients.
        model_root: Optional root containing model files (the dir that contains smpl/, smplx/, ...).
        device: Torch device; defaults to CPU for the target hardware.
        vertex_subset: Optional explicit vertex indices for smplfitter's model.
        vertex_subset_size: Optional random subset size (smplfitter-native).

    Returns:
        Instantiated smplfitter.pt.BodyModel.
    """
    _require_smplfitter()
    assert BodyModel is not None
    assert torch is not None

    dev = torch.device(device)
    if dev.type != "cpu":
        # Allow explicit override, but fail loudly when unavailable.
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available. This project is designed for CPU-first "
                "execution on Ryzen 7 5700U; use --device cpu (default)."
            )

    # Validate path up front for a clean error before smplfitter's internal asserts.
    resolved = resolve_body_model_path(model_name, gender, model_root=model_root, num_betas=num_betas)
    if model_root is not None:
        root = Path(model_root).expanduser()
    else:
        # resolved is <root>/<model_name>/<file>; smplfitter expects model_root=<root>
        root = resolved.parent.parent
    kwargs: dict[str, Any] = {
        "model_root": str(root),
        "model_name": model_name,
        "gender": gender,
        "num_betas": num_betas,
    }
    if vertex_subset is not None:
        kwargs["vertex_subset"] = vertex_subset
    if vertex_subset_size is not None:
        kwargs["vertex_subset_size"] = vertex_subset_size
    model = BodyModel(**kwargs)
    return model.to(dev)
