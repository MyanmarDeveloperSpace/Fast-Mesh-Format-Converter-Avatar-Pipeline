from __future__ import annotations

import numpy as np
import pytest
import torch

from smplfitter_pipeline.benchmark import benchmark_fit, compute_vertex_errors, metrics_to_markdown
from smplfitter_pipeline.converter import ConversionConfig, SMPLFitterConverter
from smplfitter_pipeline.models import resolve_body_model_path


class FakeBodyModel:
    """Tiny fake body model with the minimal interface used by the converter."""

    model_name = "smpl"
    gender = "neutral"
    num_vertices = 10
    num_joints = 4
    num_betas = 10
    faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int64)

    def __init__(self):
        # deterministic linear blend: vertices are a function of params (enough for shape tests)
        rng = np.random.default_rng(0)
        self._basis = torch.from_numpy(rng.normal(0, 0.1, size=(self.num_vertices, 3, self.num_joints * 3)).astype(np.float32))
        self._shape = torch.from_numpy(rng.normal(0, 0.1, size=(self.num_vertices, 3, self.num_betas)).astype(np.float32))
        self._bias = torch.zeros(self.num_vertices, 3, dtype=torch.float32)

    def to(self, device):
        return self

    def __call__(self, pose_rotvecs, shape_betas, trans):
        # pose_rotvecs: (B, J*3), shape_betas: (B, BETA), trans: (B,3)
        b = pose_rotvecs.shape[0]
        v = self._bias.unsqueeze(0).expand(b, -1, -1).clone()
        v = v + torch.einsum("vcp, bp -> bvc", self._basis.to(pose_rotvecs.device), pose_rotvecs)
        v = v + torch.einsum("vcs, bs -> bvc", self._shape.to(shape_betas.device), shape_betas)
        v = v + trans.unsqueeze(1)
        return {"vertices": v}


class FakeFitter:
    """Fake fitter that returns deterministic params and validates batching contract."""

    def __init__(self, model: FakeBodyModel):
        self.model = model
        self.calls = []

    def fit(self, target_vertices, target_joints=None, **kwargs):
        self.calls.append({
            "batch": int(target_vertices.shape[0]),
            "num_vertices": int(target_vertices.shape[1]),
            "has_joints": target_joints is not None,
            "num_iter": kwargs.get("num_iter"),
            "requested_keys": tuple(kwargs.get("requested_keys", [])),
        })
        b = target_vertices.shape[0]
        device = target_vertices.device
        pose = torch.zeros((b, self.model.num_joints * 3), device=device, dtype=target_vertices.dtype)
        betas = torch.zeros((b, self.model.num_betas), device=device, dtype=target_vertices.dtype)
        trans = target_vertices.mean(dim=1)
        return {"pose_rotvecs": pose, "shape_betas": betas, "trans": trans}


class FakeConverter:
    body_model_out = FakeBodyModel()

    def __init__(self):
        self.calls = 0

    def convert(self, pose_rotvecs, shape_betas, trans, **kwargs):
        self.calls += 1
        # Identity-like conversion with a deterministic translation offset.
        return {
            "pose_rotvecs": pose_rotvecs.clone(),
            "shape_betas": shape_betas.clone(),
            "trans": trans + 0.01,
        }


def test_fit_vertices_batches_and_shapes():
    model = FakeBodyModel()
    fitter = FakeFitter(model)
    cfg = ConversionConfig(batch_size=2, num_iter=2, vertex_subset_size=None, device="cpu")
    conv = SMPLFitterConverter(cfg, body_model=model, fitter=fitter)

    verts = np.random.default_rng(0).normal(size=(5, 10, 3)).astype(np.float32)
    res = conv.fit_vertices(verts)

    assert res.pose_rotvecs.shape == (5, 12)
    assert res.shape_betas.shape == (5, 10)
    assert res.trans.shape == (5, 3)
    assert res.meta["num_samples"] == 5
    # 5 samples with batch_size 2 => 3 fitter calls
    assert [c["batch"] for c in fitter.calls] == [2, 2, 1]
    assert all(c["num_iter"] == 2 for c in fitter.calls)


def test_convert_params_batches():
    cfg = ConversionConfig(batch_size=3, num_iter=1, vertex_subset_size=None, device="cpu")
    conv = SMPLFitterConverter(cfg, converter=FakeConverter())

    pose = np.zeros((7, 72), dtype=np.float32)
    betas = np.zeros((7, 10), dtype=np.float32)
    trans = np.zeros((7, 3), dtype=np.float32)
    res = conv.convert_params(pose, betas, trans)

    assert res.pose_rotvecs.shape == (7, 72)
    assert res.shape_betas.shape == (7, 10)
    assert res.trans.shape == (7, 3)
    assert np.allclose(res.trans, 0.01)
    assert res.meta["num_samples"] == 7


def test_compute_vertex_errors():
    pred = np.zeros((2, 4, 3), dtype=np.float32)
    gt = np.zeros((2, 4, 3), dtype=np.float32)
    gt[0, 0] = np.array([1.0, 0.0, 0.0])
    err = compute_vertex_errors(pred, gt)
    assert err["mean_vertex_error_m"] > 0
    assert np.isclose(err["max_vertex_error_m"], 1.0)


def test_benchmark_report_schema():
    metrics = []
    metrics.append(
        benchmark_fit(
            name="fake",
            fit_fn=lambda: sum(range(1000)),
            num_samples=10,
            batch_size=2,
            num_iter=1,
            device="cpu",
            repeats=1,
            notes="unit-test",
        )
    )
    md = metrics_to_markdown(metrics, baseline={"note": "x"})
    assert "smplfitter-pipeline Benchmark Report" in md
    assert "| fake | 10 | 2 | 1 | cpu |" in md
    d = metrics[0].to_dict()
    for key in ["name", "num_samples", "batch_size", "total_ms", "ms_per_sample", "fits_per_sec"]:
        assert key in d


def test_resolve_body_model_path_missing_message(tmp_path):
    # Use an empty model root; should raise a helpful error.
    try:
        resolve_body_model_path("smpl", "neutral", model_root=tmp_path)
    except FileNotFoundError as e:
        msg = str(e)
        assert "SMPLFITTER_BODY_MODELS" in msg
        assert "model_root" in msg.lower() or "place them" in msg.lower()
    except ImportError as e:
        # Environment without smplfitter installed: the API should fail with a clear message.
        assert "smplfitter" in str(e).lower()
    else:
        raise AssertionError("Expected missing-model or missing-dependency error")


def test_conversion_config_defaults_cpu():
    cfg = ConversionConfig()
    assert cfg.device == "cpu"
    assert cfg.batch_size <= 8
