import numpy as np
import torch
from PIL import Image
from zero_image.generation.reconstruction import reconstruct_image, ReconstructionConfig
from zero_image.generation.refinement import refine_image, RefinementConfig
from zero_image.api.pipeline import ZeroImageAPI
from zero_image.engine.errors import EngineError


def test_reconstruction_small_runs():
    rng = np.random.default_rng(0)
    target = Image.fromarray((rng.random((32, 32, 3)) * 255).astype(np.uint8))
    cfg = ReconstructionConfig(steps=8, n_initial=24, n_max=40, seed=1, log_every=100)
    res = reconstruct_image(target, cfg)
    assert res.image.size == (32, 32)
    assert res.metrics["n_splats"] >= 24
    assert res.metrics["steps_completed"] == 8


def test_refinement_small_runs():
    rng = np.random.default_rng(1)
    coarse = Image.fromarray((rng.random((16, 16, 3)) * 255).astype(np.uint8))
    cfg = RefinementConfig(width=32, height=32, steps=8, n_initial=40, n_max=80, seed=0, log_every=100)
    res = refine_image(coarse, cfg)
    assert res.image.size == (32, 32)
    assert res.metrics["n_splats"] >= 40


def test_api_reports_missing_model_without_fallback(tmp_path):
    api = ZeroImageAPI(output_dir=tmp_path / "out", experiment_dir=tmp_path / "missing")
    st = api.get_engine_status()
    assert st["available"] is False
    assert st["missing_dependencies"]
    res = api.generate_image({"prompt": "a castle", "quality": "draft"}, wait=True, timeout=20)
    assert res["status"] == "failed"
    assert "not available" in (res.get("error") or "")
