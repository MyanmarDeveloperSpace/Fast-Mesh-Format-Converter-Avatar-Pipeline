"""CPU-first Fast Mesh Format Converter & Avatar Pipeline based on smplfitter."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "resolve_body_model_path",
    "load_body_model",
    "ConversionConfig",
    "ConversionResult",
    "SMPLFitterConverter",
]

__version__ = "0.1.0"


def __getattr__(name: str):
    if name in {"resolve_body_model_path", "load_body_model"}:
        from .models import resolve_body_model_path, load_body_model

        return {"resolve_body_model_path": resolve_body_model_path, "load_body_model": load_body_model}[name]
    if name in {"ConversionConfig", "ConversionResult", "SMPLFitterConverter"}:
        from .converter import ConversionConfig, ConversionResult, SMPLFitterConverter

        return {
            "ConversionConfig": ConversionConfig,
            "ConversionResult": ConversionResult,
            "SMPLFitterConverter": SMPLFitterConverter,
        }[name]
    raise AttributeError(name)
