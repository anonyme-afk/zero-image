"""Final generation tests driven through the real MCP server (stdio), as an external LLM client would.

Test 1: an apple  (examples/scene_programs/apple.py)      -> outputs/final_tests/apple/
Test 2: a readable sentence (examples/scene_programs/quote_text.py) -> outputs/final_tests/text/

For each test: run_scene_program(render=true) -> inspect_render -> refine_render(quality="high",
2x supersampling) -> export_image.  Writes 01_render.png, 02_refined_aa.png, report.json.

Usage: python scripts/run_generation_tests.py [--only apple|text]
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs" / "final_tests"

TESTS = [
    {"name": "apple", "program": ROOT / "examples" / "scene_programs" / "apple.py", "width": 768, "height": 768},
    {"name": "text", "program": ROOT / "examples" / "scene_programs" / "quote_text.py", "width": 1280, "height": 640},
]


def _texts(res):
    return [c.text for c in res.content if getattr(c, "type", None) == "text"]


def _images(res):
    return [c for c in res.content if getattr(c, "type", None) == "image"]


async def run_test(client, spec: dict) -> dict:
    out_dir = OUT_ROOT / spec["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    code = spec["program"].read_text(encoding="utf-8")
    report: dict = {"name": spec["name"], "program": str(spec["program"].relative_to(ROOT)),
                    "width": spec["width"], "height": spec["height"], "steps": []}

    t = time.time()
    res = await client.call_tool("run_scene_program", {"code": code, "render": True, "width": spec["width"],
                                                        "height": spec["height"], "quality": "standard"})
    imgs = _images(res)
    payload = json.loads(_texts(res)[0])
    if not imgs:
        report["error"] = payload
        return report
    (out_dir / "01_render.png").write_bytes(base64.b64decode(imgs[0].data))
    report["steps"].append({"step": "run_scene_program", "seconds": round(time.time() - t, 2),
                            "scene_id": payload["scene_id"], "render_id": payload["render_id"],
                            "objects": payload.get("objects"), "diagnostics": payload.get("diagnostics")})
    print(f"[{spec['name']}] run_scene_program -> scene {payload['scene_id']} render {payload['render_id']} "
          f"in {time.time() - t:.1f}s | lum {payload['diagnostics']['mean_luminance']} | "
          f"clip {payload['diagnostics']['clipped_highlights_fraction']}")

    ins = await client.call_tool("inspect_render", {"render_id": payload["render_id"]})
    meta = json.loads(_texts(ins)[0])
    report["inspect"] = {"exists": meta["exists"], "width": meta["width"], "height": meta["height"],
                         "warnings": meta["diagnostics"]["warnings"]}
    print(f"[{spec['name']}] inspect_render -> exists={meta['exists']} {meta['width']}x{meta['height']} "
          f"warnings={len(meta['diagnostics']['warnings'])}")

    t = time.time()
    rf = await client.call_tool("refine_render", {"render_id": payload["render_id"], "quality": "high"})
    rims = _images(rf)
    rj = json.loads(_texts(rf)[0])
    if rims:
        (out_dir / "02_refined_aa.png").write_bytes(base64.b64decode(rims[0].data))
    report["steps"].append({"step": "refine_render (supersample high)", "seconds": round(time.time() - t, 2),
                            "render_id": rj.get("render_id"), "refinement": rj.get("refinement")})
    print(f"[{spec['name']}] refine_render -> {rj.get('render_id')} in {time.time() - t:.1f}s | {rj.get('refinement')}")

    exp = json.loads(_texts(await client.call_tool("export_image", {"render_id": rj["render_id"], "output_format": "jpeg"}))[0])
    report["export"] = exp
    lst = json.loads(_texts(await client.call_tool("list_renders", {"scene_id": payload["scene_id"]}))[0])
    report["renders_in_session"] = lst["count"]
    (out_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[{spec['name']}] exported {exp['path']}")
    return report


async def main(only: str | None) -> int:
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(OUT_ROOT / "engine_state")
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                   env=env, cwd=str(ROOT))
    reports = []
    async with Client(params) as client:
        tools = await client.list_tools()
        print("MCP tools:", len(tools.tools))
        for spec in TESTS:
            if only and spec["name"] != only:
                continue
            reports.append(await run_test(client, spec))
    (OUT_ROOT / "summary.json").write_text(json.dumps({"tests": reports}, indent=1), encoding="utf-8")
    ok = all("error" not in r for r in reports)
    print("ALL FINAL TESTS OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, choices=[None, "apple", "text"])
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main(args.only)))
