import asyncio
import json
import os
import sys
from pathlib import Path

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_TOOLS = {
    "get_engine_status", "get_scene_dsl_reference", "build_scene", "run_scene_program", "get_scene",
    "list_scenes", "delete_scene", "modify_scene", "add_geometry", "set_material", "set_lighting",
    "set_camera", "render_scene", "inspect_render", "refine_render", "export_image", "list_renders",
    "get_generation_status", "cancel_generation", "get_canvas_reference", "paint_canvas", "paint_blobs",
    "generate_blobs", "list_paintings", "get_painting", "add_reference", "search_references", "list_references",
    "get_reference", "analyze_reference", "create_composition", "get_composition", "list_compositions",
    "modify_composition", "render_composition", "evaluate_composition",
}

SIMPLE_SCENE = {
    "name": "mcp e2e box",
    "camera": {"position": [0, 1.6, -4.5], "target": [0, 0.5, 0], "fov": 45},
    "environment": {"sky": {"zenith": [0.1, 0.25, 0.6], "horizon": [0.85, 0.55, 0.35]}, "ambient": 0.4},
    "lights": [{"type": "directional", "direction": [0.5, -0.45, 0.6], "color": [1.0, 0.72, 0.45], "intensity": 3.0}],
    "materials": {"ground": {"albedo": [0.35, 0.42, 0.25], "roughness": 0.9, "texture": "terrain"},
                  "red": {"albedo": [0.7, 0.15, 0.1], "roughness": 0.45, "texture": "wood"}},
    "objects": [
        {"id": "ground", "type": "plane", "params": {"width": 20, "depth": 20}, "material": "ground"},
        {"id": "box", "type": "box", "params": {"size": [1.0, 1.0, 1.0]}, "position": [0, 0.5, 0], "material": "red"},
    ],
    "render": {"width": 128, "height": 96},
}

SCENE_PROGRAM = '''
sections = []
for i in range(6):
    y = i * 0.25
    r = 0.6 - 0.06 * i
    sections.append([[r * math.cos(2 * math.pi * k / 10), y, r * math.sin(2 * math.pi * k / 10)] for k in range(10)])
scene = {
    "name": "program cone",
    "camera": {"position": [0, 1.4, -3.2], "target": [0, 0.5, 0], "fov": 45},
    "environment": {"sky": {"zenith": [0.1, 0.2, 0.5], "horizon": [0.8, 0.6, 0.4]}},
    "materials": {"m": {"albedo": [0.8, 0.4, 0.1], "roughness": 0.6, "texture": "wood"}},
    "objects": [{"id": "cone", "type": "loft", "params": {"sections": sections}, "material": "m"}],
    "render": {"width": 96, "height": 72},
}
'''


def _server_params(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(tmp_path / "out")
    return StdioServerParameters(command=sys.executable,
                                 args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                 env=env, cwd=str(ROOT))


def _texts(res):
    return [c.text for c in res.content if getattr(c, "type", None) == "text"]


def _images(res):
    return [c for c in res.content if getattr(c, "type", None) == "image"]


def test_mcp_discovery_status_and_dsl_reference(tmp_path):
    async def run():
        async with Client(_server_params(tmp_path)) as client:
            tools = await client.list_tools()
            names = {t.name for t in tools.tools}
            assert REQUIRED_TOOLS <= names
            res = await client.call_tool("get_engine_status", {})
            st = json.loads(_texts(res)[0])
            assert st["engine"].startswith("ZERO-IMAGE")
            assert st["available"] is True
            assert "render_scene" in st["capabilities"]
            ref = await client.call_tool("get_scene_dsl_reference", {})
            dsl = json.loads(_texts(ref)[0])
            gens = dsl["object"]["generators"]
            for g in ("loft", "lathe", "tube", "extrude", "heightfield", "mesh"):
                assert g in gens
            assert "run_scene_program" in dsl["scene_programs"]["tool"]
    asyncio.run(run())


def test_mcp_build_render_modify_inspect_export(tmp_path):
    async def run():
        async with Client(_server_params(tmp_path)) as client:
            b = await client.call_tool("build_scene", {"scene": SIMPLE_SCENE})
            built = json.loads(_texts(b)[0])
            assert built["status"] == "created"
            sid = built["scene_id"]

            r = await client.call_tool("render_scene", {"scene_id": sid, "quality": "draft"})
            imgs = _images(r)
            assert len(imgs) == 1 and imgs[0].mime_type == "image/png" and len(imgs[0].data) > 500
            payload = json.loads(_texts(r)[0])
            assert payload["status"] == "rendered"
            assert payload["diagnostics"]["water_fraction"] == 0.0
            ids = {o["id"]: o for o in payload["diagnostics"]["objects"]}
            assert ids["box"]["visible_pixels"] > 50
            rid = payload["render_id"]

            m = await client.call_tool("modify_scene", {"scene_id": sid, "operations": [
                {"op": "set_lighting", "environment": {"ambient": 0.6, "sky": {"cloud_cover": 0.7}}},
                {"op": "set_camera", "props": {"position": [0.5, 1.8, -4.0], "target": [0, 0.5, 0]}},
                {"op": "add_object", "object": {"id": "ball", "type": "sphere", "params": {"radius": 0.4},
                                                 "position": [1.2, 0.4, 0.3], "material": "red"}},
            ]})
            mod = json.loads(_texts(m)[0])
            assert mod["status"] == "modified" and mod["objects"] == 3

            r2 = await client.call_tool("render_scene", {"scene_id": sid, "width": 160, "height": 120, "quality": "draft"})
            p2 = json.loads(_texts(r2)[0])
            assert len(_images(r2)) == 1
            ids2 = {o["id"]: o for o in p2["diagnostics"]["objects"]}
            assert "ball" in ids2

            ins = await client.call_tool("inspect_render", {"render_id": p2["render_id"]})
            assert len(_images(ins)) == 1
            meta = json.loads(_texts(ins)[0])
            assert meta["exists"] is True and meta["width"] == 160

            lst = await client.call_tool("list_renders", {"scene_id": sid})
            lj = json.loads(_texts(lst)[0])
            assert lj["count"] >= 2

            rf = await client.call_tool("refine_render", {"render_id": p2["render_id"], "quality": "high"})
            rj = json.loads(_texts(rf)[0])
            assert rj["status"] == "refined" and rj["mode"] == "supersample"
            assert rj["refinement"]["supersample_factor"] == 2
            assert len(_images(rf)) == 1

            exp = await client.call_tool("export_image", {"render_id": rid, "output_format": "jpeg"})
            ej = json.loads(_texts(exp)[0])
            assert ej["status"] == "exported" and ej["format"] == "jpeg"
            assert Path(ej["path"]).exists()

            g = await client.call_tool("get_generation_status", {"job_id": rid})
            gj = json.loads(_texts(g)[0])
            assert gj["status"] == "completed"
    asyncio.run(run())


def test_mcp_run_scene_program_and_sandbox(tmp_path):
    async def run():
        async with Client(_server_params(tmp_path)) as client:
            r = await client.call_tool("run_scene_program", {"code": SCENE_PROGRAM, "render": True, "quality": "draft"})
            imgs = _images(r)
            assert len(imgs) == 1
            payload = json.loads(_texts(r)[0])
            assert payload["status"] == "created"
            assert payload["objects"] == 1
            assert payload["diagnostics"]["scene_stats"]["triangles"] > 50
            assert payload["path"] and Path(payload["path"]).exists()

            bad = await client.call_tool("run_scene_program", {"code": "import os\nscene = {}"})
            err = json.loads(_texts(bad)[0])
            assert err["status"] == "error" and "not allowed" in err["error"]
    asyncio.run(run())


def test_mcp_canvas_and_blob_painter(tmp_path):
    canvas_code = '''
canvas = {"name": "mcp canvas", "width": 48, "height": 48,
          "background": {"type": "linear", "p0": [0, 0], "p1": [0, 1],
                         "colors": [[0.05, 0.05, 0.1], [0.9, 0.5, 0.2]]},
          "layers": [{"type": "ellipse", "center": [0.5, 0.55], "radii": [0.25, 0.25],
                      "color": [0.85, 0.15, 0.1], "feather": 0.1}]}
'''

    async def run():
        async with Client(_server_params(tmp_path)) as client:
            ref = json.loads(_texts(await client.call_tool("get_canvas_reference", {}))[0])
            assert "ellipse" in ref["layers"] and ref["program_variable"] == "canvas"

            pc = await client.call_tool("paint_canvas", {"code": canvas_code})
            assert len(_images(pc)) == 1
            tgt = json.loads(_texts(pc)[0])
            assert tgt["status"] == "created" and tgt["width"] == 48 and Path(tgt["path"]).exists()

            gb = await client.call_tool("generate_blobs", {"code": canvas_code, "steps": 10, "n_initial": 20,
                                                             "n_max": 30, "seed": 3})
            imgs = _images(gb)
            payload = json.loads(_texts(gb)[0])
            assert payload["status"] == "painted"
            assert len(imgs) == 3  # blob painting + filmstrip + target
            m = payload["metrics"]
            assert m["steps_completed"] == 10 and m["n_splats"] >= 20 and m["psnr"] > 3.0
            assert payload["filmstrip"] and Path(payload["filmstrip"]).exists()
            assert payload["compare"] and Path(payload["compare"]).exists()

            lst = json.loads(_texts(await client.call_tool("list_paintings", {}))[0])
            assert lst["count"] >= 1 and lst["paintings"][0]["painting_id"] == payload["painting_id"]
            gp = await client.call_tool("get_painting", {"painting_id": payload["painting_id"]})
            assert len(_images(gp)) == 1

            bad = await client.call_tool("paint_canvas", {"code": "import os\ncanvas = {}"})
            err = json.loads(_texts(bad)[0])
            assert err["status"] == "error"
    asyncio.run(run())


def test_mcp_reference_composition_pipeline(tmp_path):
    import numpy as np
    from PIL import Image

    async def run():
        # synthetic reference image (no third-party photo needed for the test)
        y, x = np.mgrid[0:48, 0:64].astype(np.float32) / 63.0
        arr = np.stack([0.2 + 0.6 * y, 0.3 + 0.4 * x, 0.7 - 0.3 * y], -1)
        ref_path = tmp_path / "ref.png"
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(ref_path)

        async with Client(_server_params(tmp_path)) as client:
            r = json.loads(_texts(await client.call_tool("add_reference", {
                "path": str(ref_path), "role": "sky", "title": "synthetic", "author": "test",
                "source": "unit", "license": "CC0"}))[0])
            assert r["status"] == "registered" and r["ref_id"].startswith("ref_") and r["license"] == "CC0"
            rid = r["ref_id"]

            an = await client.call_tool("analyze_reference", {"ref_id": rid})
            assert len(_images(an)) == 1  # mask PNG
            aj = json.loads(_texts(an)[0])
            assert aj["status"] == "analyzed" and "dominant_colors" in aj["analysis"]

            comp = {"name": "e2e comp", "width": 96, "height": 64,
                    "background": {"type": "linear", "colors": [[0.05, 0.05, 0.15], [0.9, 0.5, 0.2]]},
                    "layers": [{"id": "sky", "asset_id": rid, "mask": "none", "position": [0.5, 0.5], "scale": 1.0}],
                    "procedural": [{"type": "vignette", "amount": 0.2}]}
            cj = json.loads(_texts(await client.call_tool("create_composition", {"composition": comp}))[0])
            assert cj["status"] == "created" and cj["composition_id"].startswith("comp_")
            cid = cj["composition_id"]

            rr = await client.call_tool("render_composition", {"composition_id": cid})
            assert len(_images(rr)) == 1
            rj = json.loads(_texts(rr)[0])
            assert rj["status"] == "rendered" and rj["target_id"].startswith("target_")
            assert rj["diagnostics"]["layers"][0]["coverage"] > 0.5
            tid = rj["target_id"]

            ev = json.loads(_texts(await client.call_tool("evaluate_composition", {"target_id": tid}))[0])
            assert "B_composition_quality" in ev and ev["B_composition_quality"]["has_layers"] is True

            mj = json.loads(_texts(await client.call_tool("modify_composition", {"composition_id": cid, "operations": [
                {"op": "add_procedural", "step": {"type": "grain", "amount": 0.02, "seed": 1}},
                {"op": "set_layer", "id": "sky", "changes": {"adjust": {"exposure": -0.2}}}]}))[0])
            assert mj["status"] == "modified" and mj["history_length"] == 3

            pc = await client.call_tool("paint_blobs", {"source_id": tid, "quality": "fast"})
            pj = json.loads(_texts(pc)[0])
            assert pj["status"] == "painted" and len(_images(pc)) == 2  # painting + filmstrip
            assert pj["metrics"]["steps_completed"] == 80 and pj["metrics"]["n_splats"] >= 200
    asyncio.run(run())
