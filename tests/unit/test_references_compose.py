"""Tests for references (LLM-supplied + provenance), analysis, fusion, composition, evaluation."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from zero_image.compose import fusion as F
from zero_image.compose.render import render_composition
from zero_image.compose.scene import CompositionError, apply_operations, new_composition
from zero_image.evaluation import evaluate_composition, evaluate_reconstruction, evaluate_reference
from zero_image.references.analyze import analyze_image
from zero_image.references.store import ReferenceError, ReferenceStore


def _synthetic_refs(tmp_path):
    """Create small synthetic images (sky, ocean, boat on light background, texture)."""
    h, w = 64, 96
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / 63.0
    sky = np.stack([0.15 + 0.7 * y, 0.25 + 0.4 * y, 0.65 - 0.3 * y], -1)
    ocean = np.stack([0.05 + 0.05 * np.sin(x * 25 + y * 9), 0.18 + 0.06 * np.sin(x * 21 + y * 7), 0.32 + 0.08 * y], -1)
    boat = np.ones((h, w, 3), np.float32) * 0.88
    im = Image.fromarray((boat * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.polygon([(20, 40), (70, 40), (62, 52), (28, 52)], fill=(110, 60, 30))
    d.polygon([(44, 12), (44, 38), (66, 38)], fill=(200, 190, 170))
    boat = np.asarray(im, np.float32) / 255.0
    paths = {}
    for name, arr in (("sky", sky), ("ocean", ocean), ("boat", boat)):
        p = tmp_path / f"{name}.png"
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(p)
        paths[name] = p
    return paths


def test_reference_store_add_reference_provenance(tmp_path):
    paths = _synthetic_refs(tmp_path)
    store = ReferenceStore(tmp_path / "out")
    rec = store.add_reference(path=str(paths["boat"]), role="subject", title="toy boat", author="tester",
                              source="unit-test", license="CC0", license_url="https://example.org/cc0",
                              landing_url="https://example.org/page", tags=["boat", "toy"])
    assert rec.ref_id.startswith("ref_") and rec.width == 96 and rec.height == 64
    assert rec.role == "subject" and rec.author == "tester" and rec.license == "CC0"
    assert rec.sha256 and rec.downloaded_at and rec.bytes > 0
    # idempotent by content hash
    rec2 = store.add_reference(path=str(paths["boat"]), role="other")
    assert rec2.ref_id == rec.ref_id
    assert len(store.list()) == 1
    assert store.get(rec.ref_id).title == "toy boat"
    with pytest.raises(ReferenceError):
        store.add_reference()
    with pytest.raises(ReferenceError):
        store.add_reference(path=str(tmp_path / "missing.png"))
    with pytest.raises(ReferenceError):
        store.get("ref_doesnotexist")


def test_analyze_image_outputs(tmp_path):
    paths = _synthetic_refs(tmp_path)
    a = analyze_image(paths["boat"], save_mask_path=tmp_path / "mask.png")
    assert a["width"] == 96 and a["height"] == 64
    assert a["mask"]["method"] in ("grabcut", "saliency")
    assert 0.0 < a["mask"]["coverage"] <= 1.0
    assert len(a["dominant_colors"]) == 5 and sum(c["share"] for c in a["dominant_colors"]) == pytest.approx(1.0, abs=0.02)
    for k in ("horizon", "lighting", "texture", "depth_hint", "perspective", "stats"):
        assert k in a
    assert (tmp_path / "mask.png").exists()
    a2 = analyze_image(paths["sky"])
    assert a2["lighting"]["top_bottom_luminance"][1] >= a2["lighting"]["top_bottom_luminance"][0]


def test_fusion_primitives():
    h, w = 32, 40
    a = np.zeros((h, w, 3), np.float32) + 0.2
    b = np.zeros((h, w, 3), np.float32) + 0.8
    m = np.zeros((h, w), np.float32); m[8:24, 10:30] = 1.0
    out = F.alpha_composite(a, b, m, "normal", 1.0)
    assert out[16, 20, 0] == pytest.approx(0.8, abs=0.01) and out[0, 0, 0] == pytest.approx(0.2, abs=0.01)
    for mode in ("multiply", "screen", "add", "overlay", "soft-light"):
        assert F.alpha_composite(a, b, m, mode).shape == (h, w, 3)
    # multiband blend: inside the mask the overlay dominates low frequencies
    mb = F.laplacian_pyramid_blend(a, b, m)
    assert mb.shape == (h, w, 3) and mb[16, 20, 0] > 0.6 and mb[0, 0, 0] < 0.35
    # colour transfer moves the mean toward the reference
    src = np.random.default_rng(0).uniform(0.2, 0.4, (24, 24, 3)).astype(np.float32)
    ref = np.random.default_rng(1).uniform(0.6, 0.8, (24, 24, 3)).astype(np.float32)
    ct = F.color_transfer(src, ref, 1.0)
    assert ct.mean() > src.mean() + 0.2
    # poisson blend on an interior mask
    bg = np.full((48, 48, 3), 0.3, np.float32)
    ov = np.zeros((48, 48, 3), np.float32)
    ov[..., 0] = np.linspace(0.0, 1.0, 48)[None, :]
    ov[..., 1] = 0.5
    ov[..., 2] = 0.5
    mask = np.zeros((48, 48), np.uint8); mask[12:36, 12:36] = 255
    res, used = F.poisson_blend(bg, ov, mask, (24, 24))
    # Poisson editing keeps the overlay's gradients while matching the background at the boundary
    assert used is True and res.shape == bg.shape
    assert res[24, 34, 0] > res[24, 14, 0] + 0.02
    # procedural layers
    g = F.gradient_rgb(w, h, {"type": "linear", "colors": [[0, 0, 0], [1, 1, 1]]})
    assert g[0, 0].mean() < g[-1, 0].mean()
    assert F.haze(a, [1, 0.5, 0.2], 0.5).shape == (h, w, 3)
    assert F.additive_glow(a, [0.5, 0.5], [0.3, 0.3], [1, 1, 1], 0.5)[16, 20].mean() > a[16, 20].mean()
    assert F.soft_shadow(a, [0.5, 0.5], [0.3, 0.3], 0.5)[16, 20].mean() < a[16, 20].mean()
    wt = F.water_band(a, horizon_y=0.5, sun_x=0.5, glitter=0.8)
    assert not np.allclose(wt[24:], a[24:]) and wt[24:, :, 2].mean() > wt[24:, :, 0].mean()
    assert F.vignette(np.ones((h, w, 3), np.float32), 0.5)[0, 0].mean() < 1.0
    assert F.grain(a, 0.05, 3).shape == (h, w, 3)
    rl, ra = F.reflection_layer(b, m, w, h, horizon_y=0.5, center_x=0.5, opacity=0.5)
    assert rl.shape == (h, w, 3) and ra.max() > 0


def test_composition_validate_ops_and_render(tmp_path):
    paths = _synthetic_refs(tmp_path)
    store = ReferenceStore(tmp_path / "out")
    ids = {k: store.add_reference(path=str(p), role=k, author="t", license="CC0").ref_id for k, p in paths.items()}
    comp = {"name": "unit", "width": 128, "height": 72,
            "background": {"type": "linear", "p0": [0.5, 0], "p1": [0.5, 1], "colors": [[0.1, 0.1, 0.3], [0.9, 0.5, 0.2]]},
            "layers": [{"id": "sky", "asset_id": ids["sky"], "mask": "none", "position": [0.5, 0.4], "scale": 1.1, "z": 0}],
            "procedural": []}
    c = new_composition(comp, asset_ids=set(store.records))
    assert c["composition_id"].startswith("comp_") and len(c["history"]) == 1
    c2 = apply_operations(c, [
        {"op": "add_layer", "layer": {"id": "ocean", "asset_id": ids["ocean"], "mask": "none", "crop": [0, 0.3, 1, 1],
                                      "position": [0.5, 0.78], "scale": 1.05, "z": 1, "blend": "multiband"}},
        {"op": "add_layer", "layer": {"id": "boat", "asset_id": ids["boat"], "mask": "auto", "position": [0.5, 0.55],
                                      "scale": 0.5, "z": 2}},
        {"op": "add_procedural", "step": {"type": "reflection", "layer": "boat", "horizon_y": 0.62, "opacity": 0.4}},
        {"op": "add_procedural", "step": {"type": "vignette", "amount": 0.2}},
        {"op": "set_layer", "id": "boat", "changes": {"adjust": {"exposure": -0.1}, "rotation": 0.0}},
        {"op": "reorder_layers", "order": ["sky", "ocean", "boat"]},
        {"op": "set_name", "name": "unit2"},
    ], asset_ids=set(store.records))
    assert len(c2["layers"]) == 3 and c2["name"] == "unit2" and len(c2["procedural"]) == 2
    assert len(c2["history"]) == 1 + 7
    assert c2["layers"][2]["adjust"]["exposure"] == pytest.approx(-0.1)
    img, diag = render_composition(c2, store)
    assert img.size == (128, 72)
    assert diag["layers"][2]["id"] == "boat" and diag["layers"][2]["coverage"] > 0.01
    assert diag["std_luminance"] > 0.02 and "colorfulness" in diag
    with pytest.raises(CompositionError):
        new_composition({"layers": [{"id": "x", "asset_id": "ref_missing"}]}, asset_ids=set(store.records))
    with pytest.raises(CompositionError):
        apply_operations(c, [{"op": "remove_layer", "id": "nope"}], asset_ids=set(store.records))
    with pytest.raises(CompositionError):
        new_composition({"layers": [{"id": "x", "asset_id": ids["sky"], "blend": "nope"}]}, asset_ids=set(store.records))


def test_evaluation_functions():
    ref = {"ref_id": "ref_1", "role": "subject", "width": 1024, "height": 683, "license": "by 2.0", "author": "a", "source": "s", "url": "u"}
    an = {"texture": {"sharpness_laplacian_var": 400.0, "edge_density": 0.08}, "mask": {"coverage": 0.3},
          "dominant_colors": [{"rgb": [1, 2, 3], "share": 1.0}]}
    a = evaluate_reference(ref, an)
    assert a["license_known"] and a["resolution_score"] > 0.8 and a["detail_ok"]
    b = evaluate_composition({"std_luminance": 0.2, "edge_density": 0.05, "colorfulness": 0.15, "mean_saturation": 0.2,
                              "fraction_covered_by_layers": 1.2, "layers": [{"id": "x"}]})
    assert b["heuristic_score"] == 1.0
    c = evaluate_reconstruction({"psnr": 30.0, "ssim": 0.9, "l1": 0.02, "n_splats": 900, "steps_completed": 80})
    assert c["psnr_db"] == 30.0 and "FIDELITY" in c["note"].upper()
