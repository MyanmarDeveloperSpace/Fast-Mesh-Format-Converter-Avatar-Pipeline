from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from .benchmark import benchmark_fit, save_report
from .synthetic import generate_synthetic_conversion_task, generate_synthetic_fit_task, save_npz as save_synth_npz

ROOT = Path.cwd()


def _safe_resolve(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    else:
        p = p.resolve()
    return p


def _list_npz() -> list[dict[str, Any]]:
    items = []
    for base in [ROOT / "data", ROOT / "outputs", ROOT / "reports"]:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.npz")):
            try:
                items.append({"path": str(p.relative_to(ROOT)), "size_bytes": p.stat().st_size})
            except Exception:
                items.append({"path": str(p), "size_bytes": p.stat().st_size})
    return items


def _inspect_npz(path_str: str) -> dict[str, Any]:
    path = _safe_resolve(path_str)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    data = np.load(path, allow_pickle=False)
    out: dict[str, Any] = {"file": str(path), "keys": list(data.files), "arrays": {}}
    for k in data.files:
        v = data[k]
        if hasattr(v, "shape"):
            info: dict[str, Any] = {"shape": list(v.shape), "dtype": str(v.dtype)}
            if v.size < 20 and v.ndim <= 2:
                info["preview"] = v.tolist()
            out["arrays"][k] = info
        else:
            out["arrays"][k] = {"type": str(type(v))}
    if "meta_json" in data.files:
        try:
            out["meta"] = json.loads(str(data["meta_json"].tolist()))
        except Exception:
            pass
    return out


def _points_preview(path_str: str, key: str = "vertices", sample_index: int = 0, max_points: int = 4096) -> dict[str, Any]:
    path = _safe_resolve(path_str)
    data = np.load(path, allow_pickle=False)
    if key not in data.files:
        raise KeyError(f"Key '{key}' not found. Available: {list(data.files)}")
    arr = np.asarray(data[key])
    if arr.ndim == 3:
        if sample_index < 0 or sample_index >= arr.shape[0]:
            raise IndexError(f"sample_index {sample_index} out of range (0..{arr.shape[0]-1})")
        pts = arr[sample_index]
    elif arr.ndim == 2 and arr.shape[1] == 3:
        pts = arr
    else:
        raise ValueError(f"Key '{key}' is not point data with shape (N,3) or (B,N,3); got {arr.shape}")
    pts = np.asarray(pts, dtype=np.float32)
    n = pts.shape[0]
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
        pts = pts[idx]
    center = pts.mean(axis=0)
    pts = pts - center
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale > 0:
        pts = pts / scale
    return {
        "file": str(path),
        "key": key,
        "sample_index": sample_index,
        "num_points_total": int(n),
        "num_points_returned": int(pts.shape[0]),
        "points": pts.astype(np.float32).round(6).tolist(),
    }


def _image_to_pointcloud(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a lightweight 3D point cloud from uploaded image pixels.

    This is a CPU-friendly preview/proxy (depth-from-luminance), not a true
    photo-to-SMPL reconstruction model.
    """
    name = str(payload.get("name", "image")).strip() or "image"
    width = int(payload.get("width", 0))
    height = int(payload.get("height", 0))
    pixels = payload.get("pixels")
    colors = payload.get("colors")  # optional flat RGB list [r,g,b,...]
    if width < 2 or height < 2 or width > 512 or height > 512:
        raise ValueError("width/height must be between 2 and 512")
    if not isinstance(pixels, list) or len(pixels) != width * height:
        raise ValueError("pixels must be a flat list of length width*height")

    arr = np.asarray(pixels, dtype=np.float32).reshape(height, width)
    # Normalize to [0,1]
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    rgb = None
    if isinstance(colors, list) and len(colors) == width * height * 3:
        rgb = np.asarray(colors, dtype=np.float32).reshape(height, width, 3)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)

    # Background removal / subject mask
    threshold = float(payload.get("threshold", 0.12))
    mask = np.ones_like(arr, dtype=bool)
    mode = str(payload.get("mode", "subject"))
    if mode == "subject":
        med = float(np.median(arr))
        # also consider edge background estimate from border pixels
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        bg = float(np.median(border))
        ref = bg if abs(bg - med) < 0.25 else med
        mask = np.abs(arr - ref) > threshold
        if mask.sum() < max(32, int(width * height * 0.005)):
            mask = np.ones_like(arr, dtype=bool)

    # Crop to bounding box to remove outer unneeded part
    ys_all, xs_all = np.where(mask)
    if len(xs_all) == 0:
        ys_all, xs_all = np.where(np.ones_like(arr, dtype=bool))
    y0, y1 = int(ys_all.min()), int(ys_all.max()) + 1
    x0, x1 = int(xs_all.min()), int(xs_all.max()) + 1
    arr_crop = arr[y0:y1, x0:x1]
    mask_crop = mask[y0:y1, x0:x1]
    rgb_crop = rgb[y0:y1, x0:x1] if rgb is not None else None
    ch, cw = arr_crop.shape

    ys, xs = np.where(mask_crop)
    z = arr_crop[ys, xs]
    # center and scale image coords using cropped dimensions
    x = (xs.astype(np.float32) / max(1, cw - 1) - 0.5) * 1.2
    y = (0.5 - ys.astype(np.float32) / max(1, ch - 1)) * 1.2
    depth_strength = float(payload.get("depth_strength", 0.35))
    depth = (z - 0.5) * depth_strength

    front = np.stack([x, y, depth], axis=1)
    back = np.stack([x, y, -depth * 0.35 - 0.05], axis=1)
    pts = np.concatenate([front, back], axis=0).astype(np.float32)

    if rgb_crop is not None:
        c = rgb_crop[ys, xs]
        cols = np.concatenate([c, c * 0.75], axis=0).astype(np.float32)
    else:
        gray = np.stack([z, z, z], axis=1)
        cols = np.concatenate([gray, gray * 0.75], axis=0).astype(np.float32)

    # deterministic downsample if huge
    max_points = int(payload.get("max_points", 12000))
    if pts.shape[0] > max_points:
        idx = np.linspace(0, pts.shape[0] - 1, max_points, dtype=np.int64)
        pts = pts[idx]
        cols = cols[idx]

    # normalize
    center = pts.mean(axis=0)
    pts = pts - center
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale > 0:
        pts = pts / scale

    out_dir = Path(payload.get("out_dir", "outputs/image_to_3d"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in Path(name).stem)[:40] or "image"
    out_path = out_dir / f"{stem}_pointcloud.npz"
    meta = {
        "source": "image_upload_proxy",
        "mode": mode,
        "note": "Lightweight depth-from-luminance point cloud preview. Not a true photo-to-SMPL reconstruction.",
        "width": width,
        "height": height,
        "crop_bbox": [x0, y0, x1, y1],
        "cropped_width": cw,
        "cropped_height": ch,
    }
    np.savez_compressed(out_path, vertices=pts[None, ...].astype(np.float32), colors=cols[None, ...].astype(np.float32), meta_json=np.asarray(json.dumps(meta)))

    # return preview points
    preview = pts
    preview_colors = cols
    if preview.shape[0] > 6000:
        idx = np.linspace(0, preview.shape[0] - 1, 6000, dtype=np.int64)
        preview = preview[idx]
        preview_colors = preview_colors[idx]
    return {
        "ok": True,
        "path": str(out_path),
        "meta": meta,
        "num_points_total": int(pts.shape[0]),
        "points": preview.astype(np.float32).round(6).tolist(),
        "colors": preview_colors.astype(np.float32).round(4).tolist(),
    }


def _run_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    task = payload.get("task", "both")
    samples = int(payload.get("samples", 16))
    batch_size = int(payload.get("batch_size", 8))
    num_iter = int(payload.get("num_iter", 2))
    device = str(payload.get("device", "cpu"))
    out_dir = Path(payload.get("out_dir", "reports"))
    name = str(payload.get("name", "webui_benchmark"))
    seed = int(payload.get("seed", 0))
    warmup = int(payload.get("warmup", 0))
    repeats = int(payload.get("repeats", 1))
    synthetic_vertices = int(payload.get("synthetic_vertices", 6890))
    synthetic_joints = int(payload.get("synthetic_joints", 24))
    num_betas = int(payload.get("num_betas", 10))

    metrics = []
    if task in ("fit", "both"):
        t = generate_synthetic_fit_task(num_samples=samples, num_vertices=synthetic_vertices, num_joints=synthetic_joints, num_betas=num_betas, seed=seed)
        def run_fit_proxy():
            v = t["vertices"]
            for i in range(0, len(v), batch_size):
                _ = v[i:i + batch_size].mean(axis=1)
        metrics.append(benchmark_fit(name="synthetic-proxy-fit", fit_fn=run_fit_proxy, num_samples=samples, batch_size=batch_size, num_iter=num_iter, device=device, warmup=warmup, repeats=repeats, notes="Proxy benchmark from Web UI (no SMPL assets)."))
    if task in ("convert", "both"):
        t = generate_synthetic_conversion_task(num_samples=samples, num_betas=num_betas, seed=seed)
        def run_convert_proxy():
            p = t["pose_rotvecs"]; b = t["shape_betas"]; tr = t["trans"]
            for i in range(0, len(p), batch_size):
                _ = (p[i:i + batch_size], b[i:i + batch_size], tr[i:i + batch_size])
        metrics.append(benchmark_fit(name="synthetic-proxy-convert", fit_fn=run_convert_proxy, num_samples=samples, batch_size=batch_size, num_iter=num_iter, device=device, warmup=warmup, repeats=repeats, notes="Proxy benchmark from Web UI (no SMPL assets)."))

    baseline = {
        "paper_gpu_reference": "RTX 3090, batch 4096: 33 meshes in ~28.4 ms (smplfitter README)",
        "legacy_reference": "33 minutes for 33 meshes (paper-cited legacy optimization baseline)",
        "note": "Local CPU timings are expected to be slower; report measured values honestly.",
    }
    paths = save_report(metrics, out_dir, baseline=baseline, prefix=name)
    md = Path(paths["markdown"]).read_text(encoding="utf-8")
    return {"ok": True, "paths": {k: str(v) for k, v in paths.items()}, "markdown": md, "metrics": [m.to_dict() for m in metrics]}


def _generate(payload: dict[str, Any]) -> dict[str, Any]:
    task = payload.get("task", "fit")
    samples = int(payload.get("samples", 8))
    vertices = int(payload.get("vertices", 6890))
    joints = int(payload.get("joints", 24))
    num_betas = int(payload.get("num_betas", 10))
    noise_std = float(payload.get("noise_std", 0.01))
    seed = int(payload.get("seed", 0))
    out = Path(payload.get("out", f"data/synth_{task}.npz"))
    out.parent.mkdir(parents=True, exist_ok=True)
    if task == "fit":
        data = generate_synthetic_fit_task(num_samples=samples, num_vertices=vertices, num_joints=joints, num_betas=num_betas, noise_std=noise_std, seed=seed)
    else:
        data = generate_synthetic_conversion_task(num_samples=samples, num_betas=num_betas, src_joints=joints, seed=seed)
    save_synth_npz(out, **data)
    return {"ok": True, "path": str(out), "keys": {k: [int(x) for x in v.shape] for k, v in data.items()}}


INDEX_HTML = r"""<!doctype html>
<html lang='en'>
<head>
  <meta charset='utf-8' />
  <meta name='viewport' content='width=device-width, initial-scale=1' />
  <title>smplfitter-pipeline Web UI</title>
  <style>
    :root { --bg:#0b1020; --card:#121a2f; --muted:#93a4c7; --text:#e8eefc; --accent:#6ea8fe; --border:#223055; }
    *{box-sizing:border-box} body{margin:0;font-family:Inter,ui-sans-serif,system-ui,Segoe UI,Arial;background:linear-gradient(180deg,#0b1020,#0e1630);color:var(--text)}
    .wrap{max-width:1380px;margin:0 auto;padding:24px} h1{margin:0 0 6px;font-size:28px}.sub{color:var(--muted);margin-bottom:20px}
    .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.card{background:rgba(18,26,47,.94);border:1px solid var(--border);border-radius:14px;padding:16px}
    .card h2{margin:0 0 12px;font-size:18px} label{display:block;font-size:12px;color:var(--muted);margin:8px 0 4px}
    input,select{width:100%;padding:10px 12px;border-radius:10px;border:1px solid #2a3a63;background:#0d1530;color:var(--text)}
    .row{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
    button{margin-top:12px;background:var(--accent);color:#081225;border:0;padding:10px 14px;border-radius:10px;font-weight:700;cursor:pointer}
    button.secondary{background:#33466f;color:#e8eefc}
    pre{white-space:pre-wrap;word-break:break-word;background:#0a1126;border:1px solid #223055;padding:12px;border-radius:10px;color:#d7e3ff;max-height:280px;overflow:auto}
    .full{grid-column:1/-1}.small{font-size:12px;color:var(--muted)} #viewer{width:100%;height:460px;border-radius:10px;border:1px solid #223055;background:#050914}
    #imgPreview{max-width:100%;max-height:220px;border-radius:10px;border:1px solid #223055;display:none;margin-top:10px}
    .btns{display:flex;gap:8px;flex-wrap:wrap}
    code{background:#0a1126;padding:2px 6px;border-radius:6px}
    @media (max-width:980px){.grid{grid-template-columns:1fr}.full{grid-column:auto}}
  </style>
</head>
<body>
  <div class='wrap'>
    <h1>smplfitter-pipeline</h1>
    <div class='sub'>Local Web UI for image-to-3D preview, synthetic generation, NPZ inspection, and proxy benchmarking. Real SMPL fitting/conversion requires licensed body model assets (CLI).</div>
    <div class='grid'>

      <div class='card full'>
        <h2>1) Image Upload -> 3D View (Preview)</h2>
        <div class='row'>
          <div>
            <label>Upload image (PNG/JPG)</label>
            <input id='img_file' type='file' accept='image/*' />
            <label>Mode</label>
            <select id='img_mode'><option value='subject'>Subject crop (remove outer background)</option><option value='luma'>Full image (no crop)</option></select>
            <label>Depth strength</label>
            <input id='img_depth' type='number' value='0.35' step='0.05' min='0.05' max='1.5' />
            <div class='btns'>
              <button onclick='generateFromImage()'>Generate 3D Preview</button>
              <button class='secondary' onclick='setView("front")'>Front</button>
              <button class='secondary' onclick='setView("side")'>Side</button>
              <button class='secondary' onclick='setView("top")'>Top</button>
              <button class='secondary' onclick='setView("iso")'>Reset</button>
            </div>
            <div class='small' style='margin-top:8px;'>Preview uses your uploaded image colors and crops to the detected subject area (simple background threshold). It is a lightweight 3D preview, not true photo-to-SMPL reconstruction.</div>
            <label style='margin-top:10px;'>Input image</label>
            <img id='imgPreview' alt='preview' />
            <pre id='img_box'>Upload an image and click Generate 3D Preview.</pre>
          </div>
          <div>
            <label>3D output (from input image)</label>
            <div id='viewer'></div>
            <pre id='viz_box'>3D preview will appear here.</pre>
          </div>
        </div>
      </div>

      <div class='card'>
        <h2>2) Generate Synthetic Sample</h2>
        <div class='row'>
          <div><label>Task</label><select id='gen_task'><option value='fit'>fit (vertices/joints)</option><option value='convert'>convert (params)</option></select></div>
          <div><label>Samples</label><input id='gen_samples' type='number' value='8' min='1' max='128' /></div>
          <div><label>Vertices</label><input id='gen_vertices' type='number' value='6890' /></div>
          <div><label>Joints</label><input id='gen_joints' type='number' value='24' /></div>
          <div><label>Betas</label><input id='gen_betas' type='number' value='10' /></div>
          <div><label>Seed</label><input id='gen_seed' type='number' value='0' /></div>
        </div>
        <label>Output path</label><input id='gen_out' value='data/synth_fit.npz' />
        <button onclick='generateSample()'>Generate</button>
        <pre id='gen_out_box'>Ready.</pre>
      </div>

      <div class='card'>
        <h2>3) Inspect NPZ</h2>
        <label>NPZ path</label><input id='inspect_path' value='data/synth_fit.npz' />
        <button onclick='inspectNp()'>Inspect</button>
        <button onclick='refreshFiles()' class='secondary' style='margin-left:8px;'>Refresh file list</button>
        <div class='small' style='margin-top:8px;'>Detected NPZ files:</div>
        <pre id='files_box'>Loading...</pre>
        <pre id='inspect_box'>Ready.</pre>
      </div>

      <div class='card'>
        <h2>4) Run Proxy Benchmark</h2>
        <div class='row'>
          <div><label>Task</label><select id='bench_task'><option value='both'>both</option><option value='fit'>fit</option><option value='convert'>convert</option></select></div>
          <div><label>Samples</label><input id='bench_samples' type='number' value='33' /></div>
          <div><label>Batch size</label><input id='bench_batch' type='number' value='8' /></div>
          <div><label>Num iter (meta)</label><input id='bench_iter' type='number' value='2' /></div>
          <div><label>Repeats</label><input id='bench_repeats' type='number' value='1' /></div>
          <div><label>Seed</label><input id='bench_seed' type='number' value='0' /></div>
        </div>
        <label>Report name</label><input id='bench_name' value='webui_benchmark' />
        <button onclick='runBenchmark()'>Run benchmark</button>
        <div class='small'>Safe proxy benchmark (no SMPL assets). Real benchmark: use CLI <code>--real</code>.</div>
        <pre id='bench_box'>Ready.</pre>
      </div>

      <div class='card'>
        <h2>5) Load NPZ Point Cloud</h2>
        <label>NPZ path</label><input id='viz_path' value='data/synth_fit.npz' />
        <div class='row'>
          <div><label>Array key</label><input id='viz_key' value='vertices' /></div>
          <div><label>Sample index</label><input id='viz_index' type='number' value='0' /></div>
        </div>
        <button onclick='loadPoints()'>Load preview</button>
        <div class='small'>Loads points from NPZ and displays in the 3D viewer above.</div>
      </div>

      <div class='card full'>
        <h2>Benchmark Report</h2>
        <pre id='report_box'>Run a benchmark to see the Markdown report here.</pre>
      </div>
    </div>
  </div>

  <script type='importmap'>{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js"}}</script>
  <script type='module'>
    import * as THREE from 'three';
    const viewer = document.getElementById('viewer');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050914);
    const camera = new THREE.PerspectiveCamera(50, viewer.clientWidth / viewer.clientHeight, 0.01, 100);
    camera.position.set(0.8, 0.5, 2.0);
    camera.lookAt(0,0,0);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(viewer.clientWidth, viewer.clientHeight);
    viewer.appendChild(renderer.domElement);
    scene.add(new THREE.AmbientLight(0xffffff, 1.1));
    const light = new THREE.DirectionalLight(0xffffff, 0.8); light.position.set(1,2,2); scene.add(light);
    scene.add(new THREE.AxesHelper(0.25));
    let pointsObj = null;
    let autoRotate = true;

    function setPoints(points, colors=null) {
      if (pointsObj) { scene.remove(pointsObj); pointsObj.geometry.dispose(); pointsObj.material.dispose(); }
      const geom = new THREE.BufferGeometry();
      const pos = new Float32Array(points.length * 3);
      for (let i=0;i<points.length;i++){ pos[i*3]=points[i][0]; pos[i*3+1]=points[i][1]; pos[i*3+2]=points[i][2]; }
      geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      if (colors && colors.length === points.length) {
        const col = new Float32Array(colors.length * 3);
        for (let i=0;i<colors.length;i++){ col[i*3]=colors[i][0]; col[i*3+1]=colors[i][1]; col[i*3+2]=colors[i][2]; }
        geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
      }
      geom.computeBoundingSphere();
      const mat = new THREE.PointsMaterial({ size: 0.012, vertexColors: !!(colors && colors.length===points.length), color: 0x7cc7ff });
      pointsObj = new THREE.Points(geom, mat);
      scene.add(pointsObj);
    }
    window.setPoints = setPoints;
    window.setView = (name) => {
      autoRotate = false;
      if (name === 'front') camera.position.set(0, 0, 2.2);
      if (name === 'side') camera.position.set(2.2, 0, 0);
      if (name === 'top') camera.position.set(0, 2.2, 0.01);
      if (name === 'iso') { camera.position.set(0.8, 0.5, 2.0); autoRotate = true; }
      camera.lookAt(0,0,0);
    };

    function animate(){ requestAnimationFrame(animate); if(pointsObj && autoRotate) pointsObj.rotation.y += 0.003; renderer.render(scene,camera); }
    animate();
    window.addEventListener('resize', () => { const w=viewer.clientWidth,h=viewer.clientHeight; camera.aspect=w/h; camera.updateProjectionMatrix(); renderer.setSize(w,h); });

    async function api(url, opts={}) {
      const res = await fetch(url, { headers: {'Content-Type': 'application/json'}, ...opts });
      const text = await res.text();
      let data; try { data = JSON.parse(text); } catch { data = {raw:text}; }
      if (!res.ok) throw new Error(data.error || text);
      return data;
    }

    async function imageToPixels(file, maxSize=160) {
      const img = await new Promise((resolve, reject) => {
        const url = URL.createObjectURL(file);
        const image = new Image();
        image.onload = () => { URL.revokeObjectURL(url); resolve(image); };
        image.onerror = (e) => { URL.revokeObjectURL(url); reject(e); };
        image.src = url;
      });
      const scale = Math.min(1, maxSize / Math.max(img.width, img.height));
      const w = Math.max(2, Math.round(img.width * scale));
      const h = Math.max(2, Math.round(img.height * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w; canvas.height = h;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, w, h);
      const imgData = ctx.getImageData(0,0,w,h).data;
      const pixels = [];
      const colors = [];
      for (let i=0;i<w*h;i++) {
        const r = imgData[i*4], g = imgData[i*4+1], b = imgData[i*4+2], a = imgData[i*4+3];
        const rr = a < 10 ? 255 : r;
        const gg = a < 10 ? 255 : g;
        const bb = a < 10 ? 255 : b;
        const lum = (0.299*rr + 0.587*gg + 0.114*bb);
        pixels.push(lum);
        colors.push(rr, gg, bb);
      }
      return {w,h,pixels,colors,dataUrl: canvas.toDataURL('image/png')};
    }

    window.generateFromImage = async () => {
      const fileInput = document.getElementById('img_file');
      const box = document.getElementById('img_box');
      if (!fileInput.files || !fileInput.files[0]) { box.textContent = 'Please choose an image file first.'; return; }
      box.textContent = 'Processing image...';
      try {
        const file = fileInput.files[0];
        const {w,h,pixels,colors,dataUrl} = await imageToPixels(file, 160);
        const prev = document.getElementById('imgPreview'); prev.src = dataUrl; prev.style.display='block';
        const payload = { name: file.name, width: w, height: h, pixels, colors, mode: document.getElementById('img_mode').value, max_points: 16000, depth_strength: Number(document.getElementById('img_depth').value || 0.35) };
        const d = await api('/api/image_to_3d', {method:'POST', body: JSON.stringify(payload)});
        setPoints(d.points, d.colors || null);
        document.getElementById('viz_box').textContent = JSON.stringify({path:d.path, num_points_total:d.num_points_total, preview_points:d.points.length, meta:d.meta}, null, 2);
        document.getElementById('inspect_path').value = d.path;
        document.getElementById('viz_path').value = d.path;
        box.textContent = 'Generated 3D preview from image. Saved: ' + d.path;
        refreshFiles();
      } catch (e) { box.textContent = 'Error: ' + e.message; }
    };

    window.refreshFiles = async () => {
      try { const d = await api('/api/files'); document.getElementById('files_box').textContent = JSON.stringify(d.files, null, 2); }
      catch (e) { document.getElementById('files_box').textContent = 'Error: ' + e.message; }
    };
    window.generateSample = async () => {
      const payload = { task: document.getElementById('gen_task').value, samples: Number(document.getElementById('gen_samples').value), vertices: Number(document.getElementById('gen_vertices').value), joints: Number(document.getElementById('gen_joints').value), num_betas: Number(document.getElementById('gen_betas').value), seed: Number(document.getElementById('gen_seed').value), out: document.getElementById('gen_out').value };
      const box = document.getElementById('gen_out_box'); box.textContent = 'Working...';
      try { const d = await api('/api/generate', {method:'POST', body: JSON.stringify(payload)}); box.textContent = JSON.stringify(d, null, 2); document.getElementById('inspect_path').value = d.path; document.getElementById('viz_path').value = d.path; refreshFiles(); }
      catch (e) { box.textContent = 'Error: ' + e.message; }
    };
    window.inspectNp = async () => {
      const box = document.getElementById('inspect_box'); box.textContent = 'Loading...';
      try { const d = await api('/api/inspect?path=' + encodeURIComponent(document.getElementById('inspect_path').value)); box.textContent = JSON.stringify(d, null, 2); }
      catch (e) { box.textContent = 'Error: ' + e.message; }
    };
    window.runBenchmark = async () => {
      const box = document.getElementById('bench_box'); box.textContent = 'Running benchmark...';
      try {
        const payload = { task: document.getElementById('bench_task').value, samples: Number(document.getElementById('bench_samples').value), batch_size: Number(document.getElementById('bench_batch').value), num_iter: Number(document.getElementById('bench_iter').value), repeats: Number(document.getElementById('bench_repeats').value), seed: Number(document.getElementById('bench_seed').value), name: document.getElementById('bench_name').value };
        const d = await api('/api/benchmark', {method:'POST', body: JSON.stringify(payload)});
        box.textContent = JSON.stringify({paths: d.paths, metrics: d.metrics}, null, 2);
        document.getElementById('report_box').textContent = d.markdown;
      } catch (e) { box.textContent = 'Error: ' + e.message; }
    };
    window.loadPoints = async () => {
      const box = document.getElementById('viz_box'); box.textContent = 'Loading points...';
      try {
        const path = encodeURIComponent(document.getElementById('viz_path').value);
        const key = encodeURIComponent(document.getElementById('viz_key').value);
        const idx = encodeURIComponent(document.getElementById('viz_index').value);
        const d = await api(`/api/points?path=${path}&key=${key}&sample_index=${idx}&max_points=4096`);
        setPoints(d.points);
        box.textContent = JSON.stringify({file:d.file,key:d.key,sample_index:d.sample_index,num_points_total:d.num_points_total,num_points_returned:d.num_points_returned}, null, 2);
      } catch (e) { box.textContent = 'Error: ' + e.message; }
    };
    refreshFiles();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode('utf-8')
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get('Content-Length', '0'))
        raw = self.rfile.read(length) if length else b'{}'
        return json.loads(raw.decode('utf-8') or '{}')

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == '/':
                return self._send_html(INDEX_HTML)
            if parsed.path == '/api/health':
                return self._send_json(200, {'ok': True})
            if parsed.path == '/api/files':
                return self._send_json(200, {'ok': True, 'files': _list_npz()})
            if parsed.path == '/api/inspect':
                qs = parse_qs(parsed.query)
                path = qs.get('path', [''])[0]
                return self._send_json(200, {'ok': True, **_inspect_npz(path)})
            if parsed.path == '/api/points':
                qs = parse_qs(parsed.query)
                path = qs.get('path', [''])[0]
                key = qs.get('key', ['vertices'])[0]
                sample_index = int(qs.get('sample_index', ['0'])[0])
                max_points = int(qs.get('max_points', ['4096'])[0])
                return self._send_json(200, {'ok': True, **_points_preview(path, key=key, sample_index=sample_index, max_points=max_points)})
            self._send_json(404, {'ok': False, 'error': 'Not found'})
        except Exception as e:
            self._send_json(400, {'ok': False, 'error': str(e)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
            if parsed.path == '/api/generate':
                return self._send_json(200, _generate(payload))
            if parsed.path == '/api/benchmark':
                return self._send_json(200, _run_benchmark(payload))
            if parsed.path == '/api/image_to_3d':
                return self._send_json(200, _image_to_pointcloud(payload))
            self._send_json(404, {'ok': False, 'error': 'Not found'})
        except Exception as e:
            self._send_json(400, {'ok': False, 'error': str(e)})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        print('[webui] ' + (format % args))


def serve(host: str = '127.0.0.1', port: int = 8000, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    url = f'http://{host}:{port}/'
    print(f'smplfitter-pipeline web UI running at {url}')
    print('Press Ctrl+C to stop.')
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()






