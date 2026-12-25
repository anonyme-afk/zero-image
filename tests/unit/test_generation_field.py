"""Tests for the v0.6 text-to-image path: continuous-field 2D renderer, prompt compiler, generation API."""

import numpy as np
import pytest
from PIL import Image

from zero_image.api.generation_api import GenerationAPI, GenerationError, field_reference
from zero_image.paint.procedural import render_paint, run_paint_program
from zero_image.paint.prompt_compile import compile_prompt, parse_prompt
from zero_image.visual.field2d import FieldError, render_field, validate_field_scene


def _scene():
    return {
        "width": 96, "height": 64,
        "background": {"type": "asset_sky", "horizon": 0.62, "sun": [0.6, 0.58], "sun_radius": 0.05, "clouds": 0.4},
        "materials": {"body": {"albedo": [0.8, 0.6, 0.48], "roughness": 0.45, "height": 0.05, "bevel": 0.9,
                               "noise": 0.1, "noise_scale": 12},
                      "metal": {"albedo": [0.9, 0.7, 0.3], "roughness": 0.15, "metallic": 1.0, "height": 0.03}},
        "shapes": [{"type": "ellipse", "cx": 0.4, "cy": 0.5, "rx": 0.18, "ry": 0.22, "material": "body"},
                   {"type": "box", "cx": 0.65, "cy": 0.55, "w": 0.2, "h": 0.2, "round": 0.2, "material": "metal"}],
        "lights": [{"type": "directional", "direction": [-0.5, -0.45, -0.7], "color": [1.0, 0.88, 0.72], "intensity": 3.2},
                   {"type": "point", "position": [0.2, 0.3], "height": 0.3, "color": [0.6, 0.7, 1.0], "intensity": 1.0}],
        "post": {"exposure": 1.0, "contrast": 1.05, "saturation": 1.05, "bloom": 0.2, "vignette": 0.25,
                 "grain": 0.01, "dof": 0.2},
    }


def test_field_render_produces_lit_image():
    img, diag = render_field(_scene(), quality="draft")
    assert isinstance(img, Image.Image) and img.size == (96, 64)
    a = np.asarray(img, np.float32) / 255.0
    assert 0.05 < diag["mean_luminance"] < 0.95
    assert diag["std_luminance"] > 0.02
    # the sky at the top differs from the lit shapes in the middle
    assert abs(float(a[4, 48].mean()) - float(a[34, 38].mean())) > 0.03
    for k in ("ascii_preview", "edge_density", "colorfulness", "render_seconds", "aa"):
        assert k in diag


def test_field_scene_validation_rejects_bad_input():
    sc = _scene()
    sc["shapes"][0]["material"] = "missing"
    with pytest.raises(FieldError):
        validate_field_scene(sc)
    sc2 = _scene()
    sc2["shapes"] = [{"type": "trapezoid"}]
    with pytest.raises(FieldError):
        validate_field_scene(sc2)
    with pytest.raises(FieldError):
        validate_field_scene("not a dict")  # type: ignore[arg-type]


def test_prompt_compiler_is_deterministic_and_keyword_driven():
    f = parse_prompt("a fishing boat at sunset on rough sea with mountains")
    assert f["time"] == "sunset" and f.get("boat") and f.get("water") and f.get("mountains")
    a = compile_prompt("a futuristic city at night", width=128, height=96, seed=1)
    b = compile_prompt("a futuristic city at night", width=128, height=96, seed=1)
    assert a == b and a["_compiler"]["path"] == "heuristic"
    assert any(s["type"] == "box" for s in a["shapes"])
    assert any(l["type"] == "directional" for l in a["lights"])


def test_generation_api_scene_program_refine_export(tmp_path):
    api = GenerationAPI(output_dir=tmp_path)
    # 1) heuristic path
    r1 = api.generate_image("a dog in a forest", width=96, height=64, quality="draft")
    assert r1["quality_path"] == "heuristic" and r1["width"] == 96
    assert (tmp_path / "generations" / r1["generation_id"] / "v000.png").exists()
    # 2) explicit scene
    r2 = api.generate_image("a lit ellipse", width=96, height=64, quality="draft", scene=_scene())
    assert r2["quality_path"] == "llm-scene" and r2["diagnostics"]["shapes"] == 2
    # 3) sandboxed program
    prog = ('scene = {"width": 96, "height": 64, "background": {"type": "solid", "color": [0.1, 0.2, 0.3]},'
            ' "materials": {"m": {"albedo": [0.8, 0.2, 0.2], "height": 0.05, "bevel": 0.9}},'
            ' "shapes": [{"type": "ellipse", "cx": 0.5, "cy": 0.5, "rx": 0.2, "ry": 0.25, "material": "m"}],'
            ' "lights": [{"type": "directional", "direction": [-0.5, -0.5, -0.7], "color": [1, 1, 1], "intensity": 3}]}')
    r3 = api.generate_image("a red ellipse", width=96, height=64, quality="draft", program=prog)
    assert r3["quality_path"] == "llm-program" and r3["generation_id"].startswith("gen_")
    # 4) refine keeps history and increments revision
    r4 = api.refine_image(r3["generation_id"], scene=_scene(), quality="draft")
    assert r4["revision"] == 1 and len(r4["history"]) == 2
    assert (tmp_path / "generations" / r3["generation_id"] / "v001.png").exists()
    # 5) list / get / export
    assert api.list_generations()["count"] == 3
    assert api.get_generation(r3["generation_id"])["revision"] == 1
    ex = api.export_generation(r3["generation_id"], "jpg")
    assert ex["status"] == "exported" and ex["path"].endswith(".jpg")
    with pytest.raises(GenerationError):
        api.generate_image("")
    with pytest.raises(GenerationError):
        api.generate_image("x", quality="ultra")
    with pytest.raises(GenerationError):
        api.refine_image("gen_missing", scene=_scene())


def test_generation_program_sandbox_blocks_imports(tmp_path):
    api = GenerationAPI(output_dir=tmp_path)
    with pytest.raises(GenerationError):
        api.generate_image("x", program="import os\nscene = {}")
    with pytest.raises(GenerationError):
        api.generate_image("x", program="scene = {'width': 64, 'height': 64, 'shapes': [{'type': 'nope'}]}")
    # 6) field reference is self-describing
    ref = field_reference()
    assert "shapes" in ref and "materials" in ref and "example" in ref


def test_procedural_paint_engine_still_works(tmp_path):
    code = ('sky(hour=19.0)\nsun(0.58, 0.60, 0.05)\n'
            'peaks(y=0.60, amp=0.16, seed=3, color=[0.16, 0.13, 0.22], count=4)\n'
            'water(y=0.70, seed=4, glitter_x=0.58)\nvignette(0.28)\ngrain(0.01, seed=3)\n')
    spec, _ = run_paint_program(code, width=96, height=64)
    img, diag = render_paint(spec, quality="draft")
    assert img.size == (96, 64) and diag["ops"] >= 5


def test_portrait_anatomy_and_generation(tmp_path):
    from zero_image.paint.anatomy import head_scene
    sc = head_scene(width=128, height=160, hairstyle="long", gender="female", skin="olive", hair="black",
                    eyes="brown", lighting="studio", seed=2)
    types = {s["type"] for s in sc["shapes"]}
    assert {"ellipse", "capsule", "polygon", "box"} <= types
    assert len(sc["shapes"]) >= 120  # detailed face: eyes, lids, brows, nose, lips, hair strands ...
    assert any(m.get("emission_strength", 0) > 0 for m in sc["materials"].values())  # catchlights
    assert any(l["type"] == "ambient" for l in sc["lights"])
    img, diag = render_field(sc, quality="draft")
    assert img.size == (128, 160) and diag["mean_luminance"] > 0.05
    api = GenerationAPI(output_dir=tmp_path)
    r = api.generate_image("a detailed portrait", width=96, height=128, quality="draft",
                           portrait={"hairstyle": "short", "gender": "male", "beard": True, "lighting": "dramatic"})
    assert r["quality_path"] == "llm-portrait" and r["diagnostics"]["shapes"] >= 120
    r2 = api.refine_image(r["generation_id"], portrait={"hairstyle": "bun", "gender": "female"}, quality="draft")
    assert r2["revision"] == 1
    with pytest.raises(GenerationError):
        api.generate_image("x", portrait={"nope": 1})


def test_camera_pass_and_fibers():
    from zero_image.visual.photo import apply_camera_pass, fiber_layer, aces_filmic
    import numpy as np
    # ACES: monotone, 0->0, high values compress below 1
    x = np.linspace(0.0, 4.0, 20, dtype=np.float32).reshape(1, 20, 1).repeat(3, axis=2)
    y = aces_filmic(x)
    assert y.min() >= 0.0 and y.max() <= 1.0
    assert np.all(np.diff(y[0, :, 0]) >= 0)
    # camera pass: chromatic aberration + grain change pixels, output stays in [0,1]
    rng = np.random.default_rng(0)
    lin = rng.uniform(0.02, 0.6, (64, 64, 3)).astype(np.float32)
    out = apply_camera_pass(lin, cfg={"grain": 0.02}, seed=3)
    assert out.shape == (64, 64, 3) and out.min() >= 0.0 and out.max() <= 1.0
    assert not np.allclose(out, apply_camera_pass(lin, cfg={"grain": 0.0, "chromatic_aberration": 0.0,
                                                           "micro_contrast": 0.0, "flare": 0.0,
                                                           "vignette": 0.0, "fill": 0.0}, seed=3))
    # fibers: directional strokes inside the mask only, alpha 0 outside
    h = w = 48
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 1] = 1.0  # all strands flow down
    mask = np.zeros((h, w), np.float32)
    mask[8:40, 8:40] = 1.0
    rgb, alpha = fiber_layer(h, w, flow, mask, np.random.default_rng(5), density=1.5, length=12, sheen=0.5)
    assert alpha[8:40, 8:40].max() > 0.2
    assert alpha[:4, :].max() == 0.0 and alpha[:, :4].max() == 0.0
    assert rgb[8:40, 8:40].max() > 0.0
    # field scene with fibers + camera renders and gains texture
    sc = {"name": "fiber test", "width": 96, "height": 96,
          "background": {"type": "solid", "color": [0.2, 0.2, 0.25]},
          "materials": {"fur": {"albedo": [0.7, 0.5, 0.3], "height": 0.05, "bevel": 0.9,
                                "fiber": 1.5, "fiber_length": 12, "fiber_flow": "down"}},
          "shapes": [{"type": "ellipse", "cx": 0.5, "cy": 0.5, "rx": 0.3, "ry": 0.3, "material": "fur"}],
          "lights": [{"type": "directional", "direction": [-0.4, -0.5, -0.75], "intensity": 2.5},
                     {"type": "ambient", "color": [0.6, 0.6, 0.7], "intensity": 0.6}],
          "post": {"camera": True, "grain": 0.0, "vignette": 0.0},
          "render": {"aa": 1}}
    img, diag = render_field(sc, quality="draft")
    assert img.size == (96, 96) and diag["mean_luminance"] > 0.05
    sc["materials"]["fur"]["fiber"] = 0.0
    img2, _ = render_field(sc, quality="draft")
    import numpy as np
    a = np.asarray(img, np.float32); b = np.asarray(img2, np.float32)
    assert np.abs(np.diff(a, axis=0)).mean() > np.abs(np.diff(b, axis=0)).mean()  # fibers add local texture


def test_quilting_texture_and_material_tex():
    from zero_image.visual.quilting import procedural_tile, quilt, texture_for, TEXTURE_KINDS
    import numpy as np
    for kind in ("wood", "marble", "fabric", "stone"):
        t = procedural_tile(kind, 64, 0)
        assert t.shape == (64, 64, 3) and t.min() >= 0 and t.max() <= 1
    tile = procedural_tile("wood", 64, 0)
    q = quilt(tile, 96, 96, patch=24, overlap=8, rng=np.random.default_rng(1))
    assert q.shape == (96, 96, 3) and q.min() >= 0 and q.max() <= 1
    # quilting preserves texture energy (no flat seams)
    assert abs(float(np.abs(np.diff(q, axis=1)).mean()) - float(np.abs(np.diff(tile, axis=1)).mean())) < 0.03
    tex = texture_for("stone", 128, 0)
    assert tex.shape == (128, 128, 3)
    # material tex key modulates albedo inside the shape only
    base = {"name": "t", "width": 64, "height": 64, "background": {"type": "solid", "color": [0.2, 0.2, 0.22]},
            "materials": {"m": {"albedo": [0.7, 0.55, 0.4], "height": 0.05, "bevel": 0.9}},
            "shapes": [{"type": "box", "cx": 0.5, "cy": 0.5, "w": 0.6, "h": 0.8, "round": 0.2, "material": "m"}],
            "lights": [{"type": "directional", "direction": [-0.4, -0.5, -0.75], "intensity": 2.5},
                       {"type": "ambient", "color": [0.6, 0.6, 0.7], "intensity": 0.6}],
            "post": {"grain": 0.0, "vignette": 0.0}, "render": {"aa": 1}}
    img_a, _ = render_field(base, quality="draft")
    base["materials"]["m"].update({"tex": "wood", "tex_scale": 1.5, "tex_strength": 1.0})
    img_b, _ = render_field(base, quality="draft")
    a = np.asarray(img_a, np.float32); b = np.asarray(img_b, np.float32)
    assert np.abs(np.diff(b, axis=1)).mean() > np.abs(np.diff(a, axis=1)).mean() * 1.3


def test_field_library_sandbox_fl():
    from zero_image.visual.field2d import run_field_program
    code = '''
scene = fl.compose("sunset boat", 96, 96, bg=fl.sky_sunset(),
    parts=[fl.mountains(), fl.sea(horizon=0.60, sunset=True), fl.boat()],
    lights=fl.light_sunset(), post=fl.camera_post())
'''
    sc, _ = run_field_program(code)
    assert len(sc["shapes"]) >= 15 and sc["post"]["camera"]
    img, d = render_field(sc, quality="draft")
    assert img.size == (96, 96) and d["mean_luminance"] > 0.05
    from zero_image.visual import field_library as fl
    for sky in (fl.sky_night, fl.sky_storm, fl.sky_day, fl.sky_sunset, fl.sky_underwater):
        assert sky()["type"] in ("asset_sky", "linear", "radial", "solid")
    for lg in (fl.light_day, fl.light_night, fl.light_storm, fl.light_sunset):
        assert lg() and lg()[0]["type"] in ("directional", "point", "ambient")
    for builder in (fl.mountains, fl.forest, fl.city_night, fl.castle, fl.sports_car, fl.spaceship,
                    fl.library_interior, fl.underwater_reef, fl.anime_bust, fl.dog_bust):
        out = builder()
        assert out["shapes"] and out["materials"]


def test_bump_sss_dof_bleed():
    import numpy as np
    from zero_image.visual.photo import apply_camera_pass
    def scene(mat_extra, post=None, shapes=None):
        m = {"albedo": [0.7, 0.55, 0.4], "roughness": 0.45, "height": 0.05, "bevel": 0.9}
        m.update(mat_extra)
        return {"name": "p", "width": 96, "height": 96,
                "background": {"type": "linear", "colors": [[0.15, 0.17, 0.22], [0.35, 0.33, 0.30]], "p0": [0.5, 0], "p1": [0.5, 1]},
                "materials": {"m": m},
                "shapes": shapes or [{"type": "box", "cx": 0.5, "cy": 0.5, "w": 0.8, "h": 0.8, "round": 0.15, "material": "m"}],
                "lights": [{"type": "directional", "direction": [-0.5, -0.5, -0.7], "color": [1, 0.95, 0.88], "intensity": 2.6},
                           {"type": "ambient", "color": [0.6, 0.64, 0.75], "intensity": 0.65}],
                "post": post or {"grain": 0.0, "vignette": 0.0, "bloom": 0.0}, "render": {"aa": 1}}
    def grad(img):
        g = np.asarray(img.convert("L"), np.float32) / 255.0
        gy, gx = np.gradient(g)
        return float(np.sqrt(gx * gx + gy * gy).mean())
    a, _ = render_field(scene({"tex": "wood", "tex_scale": 1.5, "tex_strength": 0.8, "bump": 0.0}), quality="draft")
    b, _ = render_field(scene({"tex": "wood", "tex_scale": 1.5, "tex_strength": 0.8, "bump": 2.5}), quality="draft")
    assert grad(b) > grad(a) * 1.2  # bump adds relief
    circ = [{"type": "ellipse", "cx": 0.5, "cy": 0.5, "rx": 0.34, "ry": 0.34, "material": "m"}]
    a, _ = render_field(scene({"albedo": [0.8, 0.6, 0.48], "roughness": 0.5, "sss": 0.0}, shapes=circ), quality="draft")
    b, _ = render_field(scene({"albedo": [0.8, 0.6, 0.48], "roughness": 0.5, "sss": 0.7}, shapes=circ), quality="draft")
    assert np.asarray(b, np.float32).mean() > np.asarray(a, np.float32).mean()
    # camera pass: DOF needs depth, bleed lifts dark areas
    rng = np.random.default_rng(0)
    lin = rng.uniform(0.05, 0.4, (48, 48, 3)).astype(np.float32)
    depth = np.tile(np.linspace(0, 1, 48, dtype=np.float32)[None, :], (48, 1))
    sharp = apply_camera_pass(lin, cfg={"dof": 0.0, "bleed": 0.0, "grain": 0.0, "fill": 0.0, "micro_contrast": 0.0,
                                        "chromatic_aberration": 0.0, "flare": 0.0, "vignette": 0.0}, seed=0, depth=depth)
    blurred = apply_camera_pass(lin, cfg={"dof": 2.0, "focus": 0.0, "bleed": 0.0, "grain": 0.0, "fill": 0.0,
                                          "micro_contrast": 0.0, "chromatic_aberration": 0.0, "flare": 0.0,
                                          "vignette": 0.0}, seed=0, depth=depth)
    assert np.abs(np.diff(blurred, axis=1)).mean() < np.abs(np.diff(sharp, axis=1)).mean()
    dark = np.full((32, 32, 3), 0.02, np.float32); dark[14:18, 14:18] = 1.0
    cfg0 = {"bleed": 0.0, "dof": 0.0, "grain": 0.0, "fill": 0.0, "micro_contrast": 0.0, "chromatic_aberration": 0.0,
            "flare": 0.0, "vignette": 0.0}
    o0 = apply_camera_pass(dark, cfg=cfg0, seed=0)
    o1 = apply_camera_pass(dark, cfg={**cfg0, "bleed": 0.3}, seed=0)
    assert o1.mean() > o0.mean()
