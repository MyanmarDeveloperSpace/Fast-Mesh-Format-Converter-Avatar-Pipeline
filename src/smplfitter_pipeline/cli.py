from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def _add_common_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="smpl", choices=["smpl", "smplx", "smplh", "smplh16"], help="Body model name")
    p.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"], help="Body model gender")
    p.add_argument("--model-root", default=None, help="Directory containing body_models (overrides env/default search)")
    p.add_argument("--num-betas", type=int, default=10, help="Number of shape coefficients")
    p.add_argument("--device", default="cpu", help="Torch device (default: cpu; CUDA not assumed)")
    p.add_argument("--num-threads", type=int, default=None, help="Torch/BLAS CPU thread count (recommended: 4-8 on 5700U)")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for CPU/RAM safety")
    p.add_argument("--num-iter", type=int, default=2, help="Fitting iterations (1-3 typical for CPU)")
    p.add_argument("--vertex-subset", type=int, default=1024, help="Vertex subset size for speed (0 = all)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic seed for subset/synthetic generation")


def _config_from_args(args: argparse.Namespace):
    from .converter import ConversionConfig

    subset = None if args.vertex_subset == 0 else int(args.vertex_subset)
    return ConversionConfig(
        device=args.device,
        num_betas=args.num_betas,
        batch_size=args.batch_size,
        num_iter=args.num_iter,
        vertex_subset_size=subset,
        vertex_subset_seed=args.seed,
        num_threads=args.num_threads,
    )


def _load_npz_inputs(path: Path):
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def cmd_convert(args: argparse.Namespace) -> int:
    import numpy as np
    from .converter import SMPLFitterConverter, maybe_export_obj, save_npz

    cfg = _config_from_args(args)
    conv = SMPLFitterConverter(cfg)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "vertices":
        conv.load_target_model(args.model, gender=args.gender, model_root=args.model_root, num_betas=args.num_betas)
        inputs = _load_npz_inputs(Path(args.input))
        if "vertices" not in inputs:
            raise SystemExit("Input NPZ must contain 'vertices' (B,N,3) for vertices mode")
        vertices = inputs["vertices"]
        joints = inputs.get("joints")
        result = conv.fit_vertices(vertices, joints=joints)
        npz_path = save_npz(out_dir / f"{args.name}.npz", result)
        print(f"Wrote parameters: {npz_path}")
        print(json.dumps(result.meta, indent=2))

        if args.export_mesh:
            # Export reconstructed meshes in small chunks to bound memory.
            pose = result.pose_rotvecs
            betas = result.shape_betas
            trans = result.trans
            faces = np.asarray(getattr(conv.body_model, "faces", None))
            if faces is None or getattr(faces, "size", 0) == 0:
                print("No faces available on model; skipping OBJ export.")
            else:
                for i in range(pose.shape[0]):
                    verts = conv.forward_vertices(pose[i : i + 1], betas[i : i + 1], trans[i : i + 1])[0]
                    obj_path = maybe_export_obj(verts, np.asarray(faces, dtype=np.int64), out_dir / f"{args.name}_{i:04d}.obj")
                    print(f"Wrote mesh: {obj_path}")
        return 0

    if args.mode == "params":
        if not args.src_model or not args.dst_model:
            raise SystemExit("--src-model and --dst-model are required for params mode")
        conv.load_converter(
            args.src_model, args.dst_model,
            src_gender=args.src_gender, dst_gender=args.dst_gender,
            model_root=args.model_root, num_betas=args.num_betas,
        )
        inputs = _load_npz_inputs(Path(args.input))
        for k in ("pose_rotvecs", "shape_betas", "trans"):
            if k not in inputs:
                raise SystemExit(f"Input NPZ must contain '{k}' for params mode")
        result = conv.convert_params(
            inputs["pose_rotvecs"], inputs["shape_betas"], inputs["trans"],
            source_model_name=args.src_model, target_model_name=args.dst_model,
            source_gender=args.src_gender, target_gender=args.dst_gender,
            model_root=args.model_root, num_betas=args.num_betas,
        )
        npz_path = save_npz(out_dir / f"{args.name}.npz", result)
        print(f"Wrote converted parameters: {npz_path}")
        print(json.dumps(result.meta, indent=2))
        return 0

    raise SystemExit(f"Unknown mode: {args.mode}")


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Benchmark using synthetic data by default (safe on 8GB RAM, no licensed assets required)."""
    from .benchmark import benchmark_fit, save_report
    from .synthetic import generate_synthetic_fit_task, generate_synthetic_conversion_task  # lazy import

    cfg = _config_from_args(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = []

    if args.task in ("fit", "both"):
        task = generate_synthetic_fit_task(
            num_samples=args.samples,
            num_vertices=args.synthetic_vertices,
            num_joints=args.synthetic_joints,
            num_betas=args.num_betas,
            noise_std=args.noise_std,
            seed=args.seed,
        )

        def run_fit_proxy():
            # Synthetic "fit" proxy: lightweight batched mean op.
            v = task["vertices"]
            bsz = cfg.batch_size
            for i in range(0, len(v), bsz):
                chunk = v[i : i + bsz]
                _ = chunk.mean(axis=1)

        if args.real:
            from .converter import SMPLFitterConverter

            conv = SMPLFitterConverter(cfg)
            conv.load_target_model(args.model, gender=args.gender, model_root=args.model_root, num_betas=args.num_betas)

            def run_fit_real():
                conv.fit_vertices(task["vertices"])

            run = run_fit_real
            name = f"real-fit-{args.model}"
            notes = "Real smplfitter fit on synthetic/randomized vertices (or loaded model space)."
        else:
            run = run_fit_proxy
            name = "synthetic-proxy-fit"
            notes = "Proxy benchmark (no SMPL assets). Use --real with body models for actual smplfitter timings."

        m = benchmark_fit(
            name=name,
            fit_fn=run,
            num_samples=args.samples,
            batch_size=cfg.batch_size,
            num_iter=cfg.num_iter,
            device=cfg.device,
            warmup=args.warmup,
            repeats=args.repeats,
            notes=notes,
        )
        metrics.append(m)

    if args.task in ("convert", "both"):
        task = generate_synthetic_conversion_task(num_samples=args.samples, num_betas=args.num_betas, seed=args.seed)

        def run_convert_proxy():
            p = task["pose_rotvecs"]
            b = task["shape_betas"]
            t = task["trans"]
            for i in range(0, len(p), cfg.batch_size):
                _ = (p[i : i + cfg.batch_size], b[i : i + cfg.batch_size], t[i : i + cfg.batch_size])

        if args.real:
            if not args.src_model or not args.dst_model:
                raise SystemExit("--src-model and --dst-model required for --real convert benchmark")
            from .converter import SMPLFitterConverter

            conv = SMPLFitterConverter(cfg)
            conv.load_converter(args.src_model, args.dst_model, args.src_gender, args.dst_gender, args.model_root, args.num_betas)

            def run_convert_real():
                conv.convert_params(task["pose_rotvecs"], task["shape_betas"], task["trans"])

            run = run_convert_real
            name = f"real-convert-{args.src_model}-to-{args.dst_model}"
            notes = "Real smplfitter parametric conversion."
        else:
            run = run_convert_proxy
            name = "synthetic-proxy-convert"
            notes = "Proxy benchmark (no SMPL assets). Use --real with --src-model/--dst-model for actual timings."

        m = benchmark_fit(
            name=name,
            fit_fn=run,
            num_samples=args.samples,
            batch_size=cfg.batch_size,
            num_iter=cfg.num_iter,
            device=cfg.device,
            warmup=args.warmup,
            repeats=args.repeats,
            notes=notes,
        )
        metrics.append(m)

    baseline = {
        "paper_gpu_reference": "RTX 3090, batch 4096: 33 meshes in ~28.4 ms (smplfitter README)",
        "legacy_reference": "33 minutes for 33 meshes (paper-cited legacy optimization baseline)",
        "note": "Local CPU timings are expected to be slower; report measured values honestly.",
    }
    paths = save_report(metrics, out_dir, baseline=baseline, prefix=args.name)
    for k, v in paths.items():
        print(f"Wrote {k} report: {v}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.input)
    data = _load_npz_inputs(path)
    print(f"File: {path}")
    print(f"Keys: {list(data.keys())}")
    for k, v in data.items():
        if hasattr(v, "shape"):
            print(f"  - {k}: shape={v.shape} dtype={v.dtype}")
        else:
            print(f"  - {k}: {type(v)}")
    if "meta_json" in data:
        try:
            meta = json.loads(str(data["meta_json"].tolist()))
            print("Metadata:")
            print(json.dumps(meta, indent=2))
        except Exception:
            pass
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .webui import serve

    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smplfitter-pipeline", description="CPU-first SMPL/SMPL-X conversion and benchmarking pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert vertices or parametric inputs to SMPL/SMPL-X parameters")
    p_conv.add_argument("--mode", choices=["vertices", "params"], required=True)
    p_conv.add_argument("--input", required=True, help="Input .npz file")
    p_conv.add_argument("--out-dir", required=True, help="Output directory")
    p_conv.add_argument("--name", default="result", help="Output base name")
    p_conv.add_argument("--export-mesh", action="store_true", help="Also export reconstructed OBJ meshes (can be slow/large)")
    p_conv.add_argument("--src-model", default=None, choices=["smpl", "smplx", "smplh", "smplh16"])
    p_conv.add_argument("--dst-model", default=None, choices=["smpl", "smplx", "smplh", "smplh16"])
    p_conv.add_argument("--src-gender", default="neutral", choices=["neutral", "male", "female"])
    p_conv.add_argument("--dst-gender", default="neutral", choices=["neutral", "male", "female"])
    _add_common_model_args(p_conv)
    p_conv.set_defaults(func=cmd_convert)

    p_bench = sub.add_parser("benchmark", help="Run CPU benchmark and write JSON/Markdown report")
    p_bench.add_argument("--task", choices=["fit", "convert", "both"], default="both")
    p_bench.add_argument("--samples", type=int, default=33, help="Number of synthetic samples (default 33 to mirror paper batch example)")
    p_bench.add_argument("--synthetic-vertices", type=int, default=6890)
    p_bench.add_argument("--synthetic-joints", type=int, default=24)
    p_bench.add_argument("--noise-std", type=float, default=0.01)
    p_bench.add_argument("--warmup", type=int, default=0)
    p_bench.add_argument("--repeats", type=int, default=1)
    p_bench.add_argument("--real", action="store_true", help="Use real smplfitter models (requires body model assets)")
    p_bench.add_argument("--src-model", default=None, choices=["smpl", "smplx", "smplh", "smplh16"])
    p_bench.add_argument("--dst-model", default=None, choices=["smpl", "smplx", "smplh", "smplh16"])
    p_bench.add_argument("--src-gender", default="neutral", choices=["neutral", "male", "female"])
    p_bench.add_argument("--dst-gender", default="neutral", choices=["neutral", "male", "female"])
    p_bench.add_argument("--out-dir", required=True)
    p_bench.add_argument("--name", default="benchmark")
    _add_common_model_args(p_bench)
    p_bench.set_defaults(func=cmd_benchmark)

    p_inspect = sub.add_parser("inspect", help="Inspect an NPZ parameter/vertex file")
    p_inspect.add_argument("--input", required=True)
    p_inspect.set_defaults(func=cmd_inspect)

    p_serve = sub.add_parser("serve", help="Start local Web UI for synthetic generation/inspection/benchmark preview")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
