"""End-to-end acceptance test driven through the real MCP server (stdio), as an external LLM client would.

Workflow (identical to the requirement's iterative creation loop):
  1. get_engine_status / get_scene_dsl_reference      -> discover the engine
  2. run_scene_program(code, render=True)               -> LLM-written scene program -> persistent scene + PNG
  3. inspect_render                                     -> PNG + diagnostics
  4. modify_scene (water, lighting, post) + render_scene-> improved render
  5. export_image                                       -> final PNG/JPEG files
  6. writes outputs/acceptance/fishing_boat/report.json + comparison sheet

Usage:  python scripts/run_boat_acceptance.py [--width 768] [--height 432]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "examples" / "scene_programs" / "fishing_boat_sunset.py"
OUT_DIR = ROOT / "outputs" / "acceptance" / "fishing_boat"


def _texts(res):
    return [c.text for c in res.content if getattr(c, "type", None) == "text"]


def _images(res):
    return [c for c in res.content if getattr(c, "type", None) == "image"]


async def main(width: int, height: int) -> int:
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(OUT_DIR / "engine_state")
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                   env=env, cwd=str(ROOT))
    code = PROGRAM.read_text(encoding="utf-8")
    report: dict = {"program": str(PROGRAM.relative_to(ROOT)), "width": width, "height": height, "steps": []}

    async with Client(params) as client:
        t0 = time.time()
        tools = await client.list_tools()
        report["tools"] = sorted(t.name for t in tools.tools)
        st = json.loads(_texts(await client.call_tool("get_engine_status", {}))[0])
        report["engine"] = {"engine": st["engine"], "version": st["version"], "capabilities": st["capabilities"]}

        # 1. LLM-written scene program -> scene + first render
        t = time.time()
        res = await client.call_tool("run_scene_program", {"code": code, "render": True, "width": width,
                                                            "height": height, "quality": "standard"})
        imgs = _images(res)
        first = json.loads(_texts(res)[0])
        if not imgs:
            print("FAILED first render:", first)
            return 1
        first_png = OUT_DIR / "01_first_render.png"
        first_png.write_bytes(__import__("base64").b64decode(imgs[0].data))
        sid = first["scene_id"]
        report["steps"].append({"step": "run_scene_program", "seconds": round(time.time() - t, 2),
                                "scene_id": sid, "render_id": first["render_id"], "objects": first["objects"],
                                "diagnostics": first["diagnostics"], "image": str(first_png.relative_to(ROOT))})
        print(f"[1] scene {sid} rendered {first['render_id']} in {time.time() - t:.1f}s -> {first_png.name}")

        # 2. inspect
        ins = await client.call_tool("inspect_render", {"render_id": first["render_id"]})
        meta = json.loads(_texts(ins)[0])
        report["inspect"] = {"exists": meta["exists"], "width": meta["width"], "height": meta["height"],
                             "mean_luminance": meta["diagnostics"]["mean_luminance"],
                             "warnings": meta["diagnostics"]["warnings"][:6]}
        print(f"[2] inspect: exists={meta['exists']} {meta['width']}x{meta['height']} lum={meta['diagnostics']['mean_luminance']}")

        # 3. critique -> modifications (water, light, grade) and re-render
        ops = [
            {"op": "set_water", "props": {"wave_height": 0.31, "wave_length": 5.6, "foam": 0.72, "reflection": 0.62}},
            {"op": "set_lighting", "environment": {"exposure": 1.06, "ambient": 0.5}},
            {"op": "set_post", "props": {"contrast": 1.12, "saturation": 1.06, "bloom": 0.3}},
        ]
        mod = json.loads(_texts(await client.call_tool("modify_scene", {"scene_id": sid, "operations": ops}))[0])
        t = time.time()
        r2 = await client.call_tool("render_scene", {"scene_id": sid, "width": width, "height": height, "quality": "standard"})
        imgs2 = _images(r2)
        p2 = json.loads(_texts(r2)[0])
        second_png = OUT_DIR / "02_refined_render.png"
        second_png.write_bytes(__import__("base64").b64decode(imgs2[0].data))
        report["steps"].append({"step": "modify_scene + render_scene", "seconds": round(time.time() - t, 2),
                                "operations": ops, "render_id": p2["render_id"], "diagnostics": p2["diagnostics"],
                                "image": str(second_png.relative_to(ROOT))})
        print(f"[3] modified ({mod['status']}) + re-rendered {p2['render_id']} in {time.time() - t:.1f}s -> {second_png.name}")

        # 4. refine (supersampled anti-aliasing) then export
        t = time.time()
        rf = await client.call_tool("refine_render", {"render_id": p2["render_id"], "quality": "high"})
        rimg = _images(rf)
        rj = json.loads(_texts(rf)[0])
        final_png = OUT_DIR / "03_refined_aa.png"
        if rimg:
            final_png.write_bytes(__import__("base64").b64decode(rimg[0].data))
        report["steps"].append({"step": "refine_render (supersample high)", "seconds": round(time.time() - t, 2),
                                "render_id": rj.get("render_id"), "refinement": rj.get("refinement"),
                                "image": str(final_png.relative_to(ROOT))})
        print(f"[4] refined {rj.get('render_id')} in {time.time() - t:.1f}s metrics={rj.get('refinement')}")

        exp = json.loads(_texts(await client.call_tool("export_image", {"render_id": p2["render_id"], "output_format": "jpeg"}))[0])
        report["export"] = exp
        exp2 = json.loads(_texts(await client.call_tool("export_image", {"render_id": rj["render_id"], "output_format": "jpeg"}))[0])
        report["export_refined"] = exp2
        lst = json.loads(_texts(await client.call_tool("list_renders", {"scene_id": sid}))[0])
        report["renders_in_session"] = lst["count"]
        report["total_seconds"] = round(time.time() - t0, 2)

    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[4] exported {exp['path']} | total {report['total_seconds']}s")

    # comparison sheet
    try:
        from PIL import Image, ImageDraw
        a = Image.open(first_png).convert("RGB")
        b = Image.open(second_png).convert("RGB")
        c = Image.open(final_png).convert("RGB") if final_png.exists() else b
        sheet = Image.new("RGB", (a.width * 3 + 24, a.height + 30), (18, 18, 22))
        sheet.paste(a, (0, 30)); sheet.paste(b, (a.width + 12, 30)); sheet.paste(c, (a.width * 2 + 24, 30))
        d = ImageDraw.Draw(sheet)
        d.text((8, 8), "ZERO-IMAGE acceptance - fishing boat at sunset: first render | after modify_scene | refine_render (SSAA)", fill=(230, 230, 230))
        sheet.save(OUT_DIR / "comparison_sheet.png")
        print("comparison sheet saved")
    except Exception as exc:  # noqa: BLE001
        print("comparison sheet skipped:", exc)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=432)
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main(args.width, args.height)))
