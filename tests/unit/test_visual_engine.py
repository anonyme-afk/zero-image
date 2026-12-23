"""Unit tests for the visual construction engine: mesh generators, scene DSL, renderer, sandbox."""

import numpy as np
import pytest

from zero_image.visual.mathutil import fbm2, look_at, model_matrix, normalize, transform_normals
from zero_image.visual.meshgen import GENERATORS, box, extrude, heightfield, lathe, loft, plane, sphere, torus, tube
from zero_image.visual.program import SceneProgramError, execute_program, run_program_sandboxed
from zero_image.visual.renderer import build_geometry, render_scene, wave_height
from zero_image.visual.scene import SceneError, apply_operations, new_scene, validate_scene


# ------------------------------------------------------------------ math
def test_look_at_is_orthonormal():
    r, u, f = look_at([0, 0, -5], [0, 0, 0], [0, 1, 0])
    M = np.stack([r, u, f])
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-5)
    assert np.allclose(f, [0, 0, 1], atol=1e-6)


def test_model_matrix_and_normals():
    M = model_matrix([1, 2, 3], [0, 90, 0], [2, 1, 1])
    n = transform_normals(np.array([[1.0, 0.0, 0.0]]), M)
    assert n.shape == (1, 3) and np.allclose(np.linalg.norm(n), 1.0, atol=1e-5)
    # 90 deg about Y maps +X to -Z
    assert np.allclose(n[0], [0, 0, -1], atol=1e-5)


def test_noise_range():
    x = np.linspace(0, 5, 40)
    X, Y = np.meshgrid(x, x)
    n = fbm2(X, Y, 4, 1.0)
    assert n.min() >= 0.0 and n.max() <= 1.0


# --------------------------------------------------------------- meshes
@pytest.mark.parametrize("name,kwargs,min_tris", [
    ("box", {"size": [1, 2, 3]}, 12),
    ("sphere", {"radius": 1.0, "segments": 16, "rings": 10}, 100),
    ("cylinder", {"radius": 0.5, "height": 2.0, "segments": 12}, 20),
    ("cone", {"radius": 0.5, "height": 1.0, "segments": 12}, 20),
    ("torus", {"major_radius": 1.0, "minor_radius": 0.25, "segments": 16, "rings": 8}, 200),
    ("plane", {"width": 4, "depth": 3, "nx": 2, "nz": 2}, 8),
    ("disc", {"radius": 1.0, "segments": 16}, 12),
    ("lathe", {"profile": [[0.2, 0], [0.3, 0.5], [0.2, 1.0]], "segments": 12}, 40),
    ("tube", {"points": [[0, 0, 0], [0, 1, 0], [0, 2, 0.5]], "radius": 0.1, "segments": 6}, 20),
    ("extrude", {"polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "depth": 0.2}, 12),
    ("heightfield", {"width": 2, "depth": 2, "nx": 4, "nz": 4}, 32),
])
def test_generators_produce_valid_meshes(name, kwargs, min_tris):
    m = GENERATORS[name](**kwargs)
    assert m.vertices.ndim == 2 and m.vertices.shape[1] == 3
    assert len(m.faces) >= min_tris
    assert len(m.normals) == len(m.vertices)
    assert len(m.uvs) == len(m.vertices)
    assert np.isfinite(m.vertices).all()
    assert int(m.faces.max()) < len(m.vertices)


def test_loft_and_sphere_normals_unit():
    ring = lambda r, y: [[r * np.cos(a), y, r * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
    m = loft([ring(1.0, 0.0), ring(0.6, 1.0)], closed=True, cap_start=True, cap_end=True)
    assert len(m.faces) > 30
    assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-4)
    s = sphere(1.0, 16, 10)
    assert np.allclose(np.linalg.norm(s.normals, axis=1), 1.0, atol=1e-4)
    assert np.allclose(s.normals, s.vertices, atol=1e-5)


def test_extrude_concave_polygon_triangulates():
    # L-shape (concave)
    poly = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]
    m = extrude(poly, 0.5)
    assert len(m.faces) >= 16


def test_heightfield_custom_heights():
    h = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    m = heightfield(width=2, depth=2, nx=2, nz=2, heights=h)
    assert float(m.vertices[:, 1].max()) == 1.0
    # normal at the bump should tilt
    up = m.normals[np.argmax(m.vertices[:, 1])]
    assert up[1] > 0.3


# ---------------------------------------------------------------- scenes
def _min_scene():
    return {"name": "t", "objects": [{"id": "b", "type": "box", "params": {"size": [1, 1, 1]},
                                       "material": "default"}]}


def test_validate_scene_defaults_and_ids():
    sc = new_scene(_min_scene())
    assert sc["scene_id"].startswith("scene_") and len(sc["scene_id"]) == 16
    assert sc["camera"]["fov"] == 45.0
    assert sc["water"]["enabled"] is False
    assert sc["materials"]["default"]["albedo"] == [0.7, 0.7, 0.7]
    assert sc["render"]["width"] == 768


def test_validate_scene_rejects_bad_input():
    with pytest.raises(SceneError):
        validate_scene({"objects": [{"id": "x", "type": "nope"}]})
    with pytest.raises(SceneError):
        validate_scene({"objects": [{"id": "x", "type": "box", "material": "missing"}]})
    with pytest.raises(SceneError):
        validate_scene({"objects": [{"id": "x", "type": "box"}, {"id": "x", "type": "box"}]})
    with pytest.raises(SceneError):
        validate_scene({"camera": {"fov": 400}})
    with pytest.raises(SceneError):
        validate_scene({"materials": {"m": {"roughness": 5.0}}})
    with pytest.raises(SceneError):
        validate_scene({"render": {"width": 5000, "height": 100}})


def test_apply_operations_roundtrip():
    sc = new_scene(_min_scene())
    out = apply_operations(sc, [
        {"op": "add_object", "object": {"id": "s", "type": "sphere", "params": {"radius": 0.5}}},
        {"op": "set_material", "name": "gold", "props": {"albedo": [1.0, 0.8, 0.2], "metallic": 1.0, "roughness": 0.2}},
        {"op": "set_object", "id": "b", "changes": {"position": [1, 2, 3], "material": "gold"}},
        {"op": "set_camera", "props": {"fov": 60}},
        {"op": "set_lighting", "environment": {"ambient": 0.5, "sky": {"cloud_cover": 0.8}}},
        {"op": "set_water", "props": {"enabled": True, "wave_height": 0.4}},
        {"op": "set_post", "props": {"bloom": 0.5}},
        {"op": "set_render", "props": {"width": 320, "height": 180}},
        {"op": "remove_object", "id": "s"},
    ])
    assert out["scene_id"] == sc["scene_id"]
    assert len(out["objects"]) == 1 and out["objects"][0]["position"] == [1.0, 2.0, 3.0]
    assert out["materials"]["gold"]["metallic"] == 1.0
    assert out["camera"]["fov"] == 60.0
    assert out["environment"]["ambient"] == 0.5 and out["environment"]["sky"]["cloud_cover"] == 0.8
    assert out["water"]["enabled"] is True
    assert out["post"]["bloom"] == 0.5
    assert out["render"]["width"] == 320
    with pytest.raises(SceneError):
        apply_operations(sc, [{"op": "remove_object", "id": "missing"}])
    with pytest.raises(SceneError):
        apply_operations(sc, [{"op": "explode"}])


# --------------------------------------------------------------- renderer
def test_wave_height_bounded_and_time_varying():
    w = {"wave_height": 0.3, "wave_length": 5.0, "wave_speed": 0.6, "seed": 1.0}
    x = np.linspace(-10, 10, 50)
    X, Z = np.meshgrid(x, x)
    h0 = wave_height(X, Z, 0.0, w)
    h1 = wave_height(X, Z, 0.7, w)
    assert np.abs(h0).max() <= 0.3 * 2.05
    assert not np.allclose(h0, h1)


def test_render_smoke_geometry_and_water():
    scene = new_scene({
        "name": "render smoke",
        "camera": {"position": [0, 1.6, -4.5], "target": [0, 0.5, 0], "fov": 45},
        "environment": {"sky": {"zenith": [0.1, 0.25, 0.6], "horizon": [0.85, 0.55, 0.35]}, "ambient": 0.4},
        "lights": [{"type": "directional", "direction": [0.5, -0.45, 0.6], "color": [1.0, 0.72, 0.45], "intensity": 3.0}],
        "materials": {"g": {"albedo": [0.35, 0.42, 0.25], "roughness": 0.9, "texture": "terrain"},
                      "r": {"albedo": [0.7, 0.15, 0.1], "roughness": 0.45, "texture": "wood"}},
        "objects": [
            {"id": "ground", "type": "plane", "params": {"width": 20, "depth": 20}, "material": "g"},
            {"id": "ball", "type": "sphere", "params": {"radius": 0.8, "segments": 16, "rings": 10},
             "position": [0, 0.8, 0], "material": "r"},
        ],
        "render": {"width": 96, "height": 72},
    })
    res = render_scene(scene, shadow_size=128)
    assert res.image.size == (96, 72)
    arr = np.asarray(res.image, dtype=np.float32) / 255.0
    assert arr.shape == (72, 96, 3) and arr.std() > 0.02
    d = res.diagnostics
    ids = {o["id"]: o for o in d["objects"]}
    # ground is in the lower part of the frame, sky in the upper part
    assert ids["ground"]["bbox"][1] > 10
    assert ids["ball"]["visible_pixels"] > 30
    assert d["background_fraction"] > 0.05
    assert "resolution" in d and d["resolution"] == [96, 72]

    # water pass
    scene2 = validate_scene({**scene, "water": {"enabled": True, "level": 0.0, "size": [40, 40],
                                                "resolution": [24, 24], "wave_height": 0.2}})
    res2 = render_scene(scene2, shadow_size=128)
    assert res2.diagnostics["water_fraction"] > 0.05


def test_render_handles_triangle_crossing_near_plane():
    # Big ground plane extends behind the camera: clipping must not corrupt the depth buffer.
    scene = new_scene({
        "camera": {"position": [0, 1.5, 0], "target": [0, 0.5, 1], "fov": 60},
        "objects": [{"id": "ground", "type": "plane", "params": {"width": 30, "depth": 30}}],
        "render": {"width": 64, "height": 64},
    })
    bs = build_geometry(scene)
    from zero_image.visual.renderer import rasterize_gbuffer
    gb = rasterize_gbuffer(bs, scene["camera"], 64, 64, skip_water=True)
    m = gb["obj"] == 1
    assert m.any()
    assert float(gb["depth"][m].min()) >= scene["camera"]["near"]
    assert float(gb["depth"][m].mean()) > 1.0


# ---------------------------------------------------------------- sandbox
def test_program_executes_and_returns_scene():
    code = "ring = lambda r, y: [[r*math.cos(i*math.pi/3), y, r*math.sin(i*math.pi/3)] for i in range(6)]\n" \
           "scene = {'name': 'p', 'objects': [{'id': 'a', 'type': 'loft', 'params': {'sections': [ring(1,0), ring(0.5,1)]}}]}\n" \
           "print('built', len(scene['objects']))\n"
    scene, printed = execute_program(code)
    assert scene["name"] == "p" and len(scene["objects"]) == 1
    assert printed == ["built 1"]


@pytest.mark.parametrize("code,fragment", [
    ("import os\nscene = {}", "not allowed"),
    ("from os import system\nscene = {}", "not allowed"),
    ("scene = {'a': ().__class__}", "not allowed"),
    ("scene = {'a': open('x')}", "not allowed"),
    ("scene = {'a': eval('1')}", "not allowed"),
    ("scene = {'a': math.__dict__}", "not allowed"),
    ("scene = {'a': getattr(math, 'sin')}", "not allowed"),
    ("x = 1", "variable named 'scene'"),
    ("scene = {'a': float('inf')}", "non-finite"),
    ("scene = {'a': object()}", "not allowed"),
    ("scene = {1: 2}", "keys must be strings"),
    ("scene = 5", "must be a dict"),
    ("def f(:", "syntax error"),
])
def test_program_rejects_unsafe_or_invalid(code, fragment):
    with pytest.raises(SceneProgramError) as exc:
        execute_program(code)
    assert fragment in str(exc.value)


def test_program_sandbox_subprocess_and_timeout():
    scene, _ = run_program_sandboxed("scene = {'name': 'sub', 'objects': []}")
    assert scene["name"] == "sub"
    with pytest.raises(SceneProgramError) as exc:
        run_program_sandboxed("while True:\n    pass\nscene = {}", timeout=1.5)
    assert "timed out" in str(exc.value)
