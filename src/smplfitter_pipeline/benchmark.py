from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

try:
    import psutil
except Exception:  # optional
    psutil = None  # type: ignore[assignment]


@dataclass(slots=True)
class BenchmarkMetrics:
    name: str
    num_samples: int
    batch_size: int
    num_iter: int
    device: str
    total_ms: float
    ms_per_sample: float
    fits_per_sec: float
    peak_rss_mb: Optional[float]
    mean_vertex_error_m: Optional[float] = None
    max_vertex_error_m: Optional[float] = None
    p95_vertex_error_m: Optional[float] = None
    notes: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_peak_rss_mb() -> Optional[float]:
    """Best-effort current process RSS in MB (not true peak, but useful)."""
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    # Windows fallback via resource not available; use psutil-less best effort.
    try:
        import resource  # type: ignore

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # On Linux ru_maxrss is KB; on macOS bytes. Heuristic:
        if platform.system() == "Darwin":
            return rss / (1024 * 1024)
        return rss / 1024
    except Exception:
        return None


def compute_vertex_errors(
    pred_vertices: np.ndarray,
    gt_vertices: np.ndarray,
) -> dict[str, float]:
    """Compute mean/max/p95 per-vertex Euclidean error in meters."""
    pred = np.asarray(pred_vertices, dtype=np.float64)
    gt = np.asarray(gt_vertices, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    if pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError(f"Expected (B,V,3), got {pred.shape}")
    errs = np.linalg.norm(pred - gt, axis=-1)  # (B,V)
    per_sample_mean = errs.mean(axis=1)
    return {
        "mean_vertex_error_m": float(per_sample_mean.mean()),
        "max_vertex_error_m": float(errs.max()),
        "p95_vertex_error_m": float(np.percentile(per_sample_mean, 95)),
    }


def time_callable(fn: Callable[[], Any], warmup: int = 0, repeats: int = 1) -> dict[str, float]:
    """Time a callable; returns total/best/mean ms over repeats (excluding warmup)."""
    for _ in range(max(0, warmup)):
        fn()
    times: list[float] = []
    result = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "total_ms": float(sum(times)),
        "mean_ms": float(sum(times) / len(times)),
        "best_ms": float(min(times)),
        "repeats": float(len(times)),
        "_last_result": result,  # type: ignore[dict-item]
    }


def benchmark_fit(
    *,
    name: str,
    fit_fn: Callable[[], Any],
    num_samples: int,
    batch_size: int,
    num_iter: int,
    device: str,
    pred_vertices: Optional[np.ndarray] = None,
    gt_vertices: Optional[np.ndarray] = None,
    warmup: int = 0,
    repeats: int = 1,
    notes: Optional[str] = None,
) -> BenchmarkMetrics:
    """Run a benchmark and collect timing/memory/accuracy metrics."""
    rss_before = get_peak_rss_mb()
    timed = time_callable(fit_fn, warmup=warmup, repeats=repeats)
    rss_after = get_peak_rss_mb()
    total_ms = float(timed["mean_ms"])  # report mean over repeats
    ms_per_sample = total_ms / max(1, num_samples)
    fits_per_sec = 1000.0 / ms_per_sample if ms_per_sample > 0 else float("inf")
    peak_rss = None
    if rss_before is not None and rss_after is not None:
        peak_rss = max(rss_before, rss_after)
    elif rss_after is not None:
        peak_rss = rss_after

    err = {}
    if pred_vertices is not None and gt_vertices is not None:
        err = compute_vertex_errors(pred_vertices, gt_vertices)

    return BenchmarkMetrics(
        name=name,
        num_samples=num_samples,
        batch_size=batch_size,
        num_iter=num_iter,
        device=device,
        total_ms=total_ms,
        ms_per_sample=ms_per_sample,
        fits_per_sec=fits_per_sec,
        peak_rss_mb=peak_rss,
        mean_vertex_error_m=err.get("mean_vertex_error_m"),
        max_vertex_error_m=err.get("max_vertex_error_m"),
        p95_vertex_error_m=err.get("p95_vertex_error_m"),
        notes=notes,
    )


def metrics_to_markdown(
    metrics: list[BenchmarkMetrics],
    *,
    baseline: Optional[dict[str, Any]] = None,
) -> str:
    """Render a Markdown report. Baseline is optional reference timing metadata."""
    lines: list[str] = []
    lines.append("# smplfitter-pipeline Benchmark Report")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines.append(f"- Platform: `{platform.platform()}`")
    lines.append(f"- Python: `{platform.python_version()}`")
    lines.append(f"- Processor: `{platform.processor() or 'unknown'}`")
    lines.append(f"- CPU count: `{os.cpu_count()}`")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    header = (
        "| name | samples | batch | iters | device | total ms | ms/sample | fits/sec | peak RSS (MB) | mean V2V (mm) | max V2V (mm) |"
    )
    sep = "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"
    lines.extend([header, sep])
    for m in metrics:
        mean_mm = "" if m.mean_vertex_error_m is None else f"{m.mean_vertex_error_m * 1000:.3f}"
        max_mm = "" if m.max_vertex_error_m is None else f"{m.max_vertex_error_m * 1000:.3f}"
        rss = "" if m.peak_rss_mb is None else f"{m.peak_rss_mb:.1f}"
        lines.append(
            f"| {m.name} | {m.num_samples} | {m.batch_size} | {m.num_iter} | {m.device} | "
            f"{m.total_ms:.2f} | {m.ms_per_sample:.3f} | {m.fits_per_sec:.2f} | {rss} | {mean_mm} | {max_mm} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Timings are wall-clock measurements from this run (CPU-first). They are NOT directly comparable to paper GPU numbers."
    )
    lines.append(
        "- Paper reference (isarandi/smplfitter, NVIDIA RTX 3090, batch 4096): 33 meshes in ~28.4 ms total (~0.86 ms/mesh, ~9481 fits/sec reported for that setup). "
        "Legacy optimization baseline cited by paper: ~33 minutes for 33 meshes. Actual CPU results depend on model, vertex count, iterations, and this machine's thermal/RAM limits."
    )
    if baseline:
        lines.append(f"- Configured baseline/reference: `{json.dumps(baseline, sort_keys=True)}`")
    for m in metrics:
        if m.notes:
            lines.append(f"- {m.name}: {m.notes}")
    lines.append("")
    return "\n".join(lines)


def save_report(
    metrics: list[BenchmarkMetrics],
    out_dir: str | Path,
    *,
    baseline: Optional[dict[str, Any]] = None,
    prefix: str = "benchmark",
) -> dict[str, Path]:
    """Write JSON and Markdown reports."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{prefix}.json"
    md_path = out / f"{prefix}.md"
    payload = {
        "metrics": [m.to_dict() for m in metrics],
        "baseline": baseline,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(metrics_to_markdown(metrics, baseline=baseline), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
