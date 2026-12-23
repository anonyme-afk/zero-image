"""Tests for the 2D canvas DSL and the gradient-descent blob painter."""

import numpy as np
import pytest
from PIL import Image

from zero_image.paint.blobs import BlobPaintConfig, compare_sheet, default_snapshot_steps, filmstrip, paint_target
from zero_image.paint.canvas import CanvasError, execute_canvas_program, render_canvas, validate_canvas


def _canvas(w=64, h=64, layers=None, bg=None):
    return {"name": "t", "width": w, "height": h,
            "background": bg or {"type": "linear", "p0": [0, 0], "p1": [0, 1], "colors": [[0, 0, 0], [1, 1, 1]]},
            "layers": layers or []}


# ------------------------------------------------------------------ canvas
def test_canvas_backgrounds_and_orientation():
    img, d = render_canvas(_canvas(32, 32))
    a = np.asarray(img, dtype=np.float32) / 255.0
    assert img.size == (32, 32) and d["layers"] == 0
    # linear gradient top (dark) -> bottom (bright)
    assert a[0].mean() < 0.15 and a[-1].mean() > 0.85
    img2, _ = render_canvas(_canvas(32, 32, bg={"type": "solid", "color": [255, 0, 0]}))
    a2 = np.asarray(img2)
    assert a2[..., 0].min() > 250 and a2[..., 1].max() == 0
    img3, _ = render_canvas(_canvas(32, 32, bg={"type": "radial", "center": [0.5, 0.5], "radii": [0.6, 0.6],
                                                  "colors": [[1, 1, 1], [0, 0, 0]]}))
    a3 = np.asarray(img3, dtype=np.float32) / 255.0
    assert a3[16, 16].mean() > a3[0, 0].mean()


def test_canvas_layers_change_pixels_in_the_right_place():
    base, _ = render_canvas(_canvas(64, 64))
    b = np.asarray(base, dtype=np.float32) / 255.0
    img, _ = render_canvas(_canvas(64, 64, layers=[
        {"type": "ellipse", "center": [0.5, 0.5], "radii": [0.2, 0.2], "color": [1, 0, 0], "feather": 0.02},
    ]))
    a = np.asarray(img, dtype=np.float32) / 255.0
    assert a[32, 32, 0] > 0.9 and a[32, 32, 1] < 0.1
    assert np.allclose(a[2, 2], b[2, 2], atol=0.02)  # corner untouched

    for layer in (
        {"type": "rect", "center": [0.5, 0.5], "size": [0.5, 0.5], "color": [0, 1, 0]},
        {"type": "polygon", "points": [[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]], "color": [0, 0, 1]},
        {"type": "line", "points": [[0.1, 0.5], [0.9, 0.5]], "width": 0.08, "color": [1, 1, 0]},
        {"type": "noise", "scale": 8.0, "amount": 0.2, "seed": 2.0},
        {"type": "vignette", "amount": 0.5},
        {"type": "grain", "amount": 0.05, "seed": 1},
    ):
        im, _ = render_canvas(_canvas(64, 64, layers=[layer]))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        assert not np.allclose(arr, b, atol=0.01), layer["type"]


def test_canvas_blend_modes():
    for mode in ("normal", "add", "multiply", "screen"):
        img, _ = render_canvas(_canvas(32, 32, layers=[
            {"type": "ellipse", "center": [0.5, 0.5], "radii": [0.3, 0.3], "color": [0.5, 0.5, 0.5],
             "blend": mode, "opacity": 0.8}]))
        assert img.size == (32, 32)
    with pytest.raises(CanvasError):
        render_canvas(_canvas(32, 32, layers=[{"type": "ellipse", "blend": "nope"}]))


def test_canvas_validation_errors():
    with pytest.raises(CanvasError):
        validate_canvas({"width": 8, "height": 64})
    with pytest.raises(CanvasError):
        validate_canvas({"width": 64, "height": 64, "layers": [{"type": "spaceship"}]})
    with pytest.raises(CanvasError):
        render_canvas(_canvas(32, 32, layers=[{"type": "polygon", "points": [[0, 0], [1, 1]], "color": [1, 0, 0]}]))
    with pytest.raises(CanvasError):
        render_canvas(_canvas(32, 32, layers=[{"type": "ellipse", "color": [1, 0]}]))


def test_canvas_program_sandbox():
    code = ("cols = [[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]]\n"
            "canvas = {'width': 48, 'height': 48, 'background': {'type': 'linear', 'colors': cols},\n"
            "          'layers': [{'type': 'ellipse', 'center': [0.5, 0.5], 'radii': [0.2, 0.2],\n"
            "                       'color': [1, 1, 1]} for _ in range(1)]}\nprint('ok')\n")
    data, printed = execute_canvas_program(code)
    img, diag = render_canvas(data)
    assert img.size == (48, 48) and printed == ["ok"] and diag["layers"] == 1
    with pytest.raises(CanvasError):
        execute_canvas_program("import os\ncanvas = {}")
    with pytest.raises(CanvasError):
        execute_canvas_program("scene = {'width': 64}")


# ------------------------------------------------------------------ blob painter
def test_blob_painter_learns_target_from_noise():
    img, _ = render_canvas(_canvas(48, 48, layers=[
        {"type": "ellipse", "center": [0.5, 0.5], "radii": [0.28, 0.28], "color": [0.9, 0.2, 0.1], "feather": 0.1},
    ]))
    cfg = BlobPaintConfig(steps=14, n_initial=30, n_max=60, seed=1, snapshot_steps=[0, 7, 14], snapshot_max_side=32)
    res = paint_target(img, cfg)
    assert res.image.size == (48, 48)
    m = res.metrics
    assert m["steps_completed"] == 14 and m["n_splats"] >= 30
    assert m["loss_last"] <= m["loss_first"]
    assert np.isfinite(m["psnr"]) and m["psnr"] > 5.0
    assert [s["step"] for s in res.snapshots] == [0, 7, 14]
    # step 0 (noise) differs from the target; the final painting is closer
    out = np.asarray(res.image, dtype=np.float32) / 255.0
    tgt = np.asarray(img, dtype=np.float32) / 255.0
    snap0 = res.snapshots[0]["image"].astype(np.float32) / 255.0
    small = np.asarray(img.resize((snap0.shape[1], snap0.shape[0]), Image.LANCZOS), dtype=np.float32) / 255.0
    assert np.abs(out - tgt).mean() < np.abs(snap0 - small).mean()
    assert len(res.history) == 14


def test_blob_filmstrip_and_compare_sheet():
    img, _ = render_canvas(_canvas(32, 32))
    res = paint_target(img, BlobPaintConfig(steps=8, n_initial=20, n_max=20, seed=2,
                                            snapshot_steps=[0, 4, 8], snapshot_max_side=24))
    sheet = filmstrip(res.snapshots, cols=3)
    assert sheet is not None and sheet.width > 3 * 24
    cmp_img = compare_sheet(img, res.image)
    assert cmp_img.size[0] == 32 * 2 + 12
    assert default_snapshot_steps(100)[0] == 0 and default_snapshot_steps(100)[-1] == 100
