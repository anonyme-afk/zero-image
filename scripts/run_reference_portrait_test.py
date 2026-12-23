"""Retrieval-guided synthesis test — portrait experiment (one main portrait reference) through MCP.

The LLM supplies one CC-licensed portrait photo (with provenance); ZERO-IMAGE analyses it (GrabCut
foreground mask), places it in a layered composition over a studio gradient with colour harmonisation
and vignette, renders the raster target, then the Gaussian blob painter learns it (fast + balanced).

Outputs: outputs/reference_tests/portrait/{01_target.png, 02_blob_fast.png, 03_blob_balanced.png,
filmstrips, report.json}
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reference_tests" / "portrait"

REFERENCE = {"role": "portrait", "url": "https://live.staticflickr.com/7013/6563509303_a33afd6830_b.jpg",
             "title": "Smiling portrait", "author": "Capture The Uncapturable", "source": "openverse:flickr",
             "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
             "landing_url": "https://www.flickr.com/photos/44612398@N04/6563509303", "query": "portrait face woman"}


def _texts(res):
    return [c.text for c in res.content if getattr(c, "type", None) == "text"]


def _images(res):
    return [c for c in res.content if getattr(c, "type", None) == "image"]


def _save(img, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(img.data))


async def main() -> int:
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(OUT / "engine_state")
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                   env=env, cwd=str(ROOT))
    report: dict = {"experiment": "retrieval_guided_portrait", "references": [], "steps": {}}
    async with Client(params) as client:
        ref = json.loads(_texts(await client.call_tool("add_reference", REFERENCE))[0])
        report["references"].append({k: ref.get(k) for k in ("ref_id", "role", "title", "author", "source", "license",
                                                              "license_url", "landing_url", "url", "width", "height", "sha256", "downloaded_at")})
        print(f"[ref] {ref['ref_id']} {ref['width']}x{ref['height']} | {ref['title']} | {ref['author']} | {ref['license']}")
        t = time.time()
        an = json.loads(_texts(await client.call_tool("analyze_reference", {"ref_id": ref["ref_id"]}))[0])
        analysis = an["analysis"]
        print(f"[analyze] {time.time() - t:.2f}s mask={analysis['mask']['method']} cov={analysis['mask']['coverage']} bbox={analysis['mask']['bbox_normalized']}")

        comp = {
            "name": "portrait (reference synthesis)",
            "width": 320, "height": 400,
            "background": {"type": "radial", "center": [0.5, 0.36], "radii": [0.95, 0.95], "colors": [[0.36, 0.38, 0.44], [0.09, 0.09, 0.12]]},
            "layers": [
                {"id": "portrait", "asset_id": ref["ref_id"], "role": "portrait", "mask": "none",
                 "crop": [0.22, 0.02, 0.86, 0.99], "position": [0.50, 0.50], "scale": 0.80, "z": 1,
                 "blend": "normal", "feather": 0.02,
                 "adjust": {"exposure": 0.02, "contrast": 1.05, "saturation": 1.02, "temperature": 0.04}},
            ],
            "procedural": [
                {"type": "glow", "center": [0.5, 0.22], "radii": [0.35, 0.30], "color": [0.65, 0.72, 0.95], "strength": 0.10},
                {"type": "vignette", "amount": 0.30, "inner": 0.5, "outer": 1.08},
                {"type": "grain", "amount": 0.010, "seed": 5},
                {"type": "grade", "contrast": 1.05, "saturation": 1.06},
            ],
        }
        t = time.time()
        created = json.loads(_texts(await client.call_tool("create_composition", {"composition": comp}))[0])
        cid = created["composition_id"]
        rr = await client.call_tool("render_composition", {"composition_id": cid})
        tj = json.loads(_texts(rr)[0]); timgs = _images(rr)
        _save(timgs[0], OUT / "01_target.png")
        report["steps"]["render_composition"] = {"seconds": round(time.time() - t, 2), "composition_id": cid,
                                                 "target_id": tj["target_id"], "diagnostics": tj["diagnostics"]}
        print(f"[render_composition] {time.time() - t:.2f}s -> {tj['target_id']} | lum {tj['diagnostics']['mean_luminance']} edge {tj['diagnostics']['edge_density']} col {tj['diagnostics']['colorfulness']}")
        for l in tj["diagnostics"]["layers"]:
            print("   layer", l["id"], l["mask"], l["blend_used"], "cov", l["coverage"], "bbox", l["bbox"])
        ev = json.loads(_texts(await client.call_tool("evaluate_composition", {"target_id": tj["target_id"]}))[0])
        report["steps"]["evaluate_composition"] = ev

        paints = {}
        for quality, fname in (("fast", "02_blob_fast.png"), ("balanced", "03_blob_balanced.png")):
            t = time.time()
            pr = await client.call_tool("paint_blobs", {"source_id": tj["target_id"], "quality": quality})
            pj = json.loads(_texts(pr)[0]); pimgs = _images(pr)
            _save(pimgs[0], OUT / fname)
            if len(pimgs) > 1:
                _save(pimgs[1], OUT / fname.replace(".png", "_filmstrip.png"))
            paints[quality] = {"seconds": round(time.time() - t, 2), "metrics": pj["metrics"], "painting_id": pj["painting_id"]}
            m = pj["metrics"]
            print(f"[paint_blobs:{quality}] {time.time() - t:.1f}s | blobs {m['n_splats']} steps {m['steps_completed']} | PSNR {m['psnr']} SSIM {m['ssim']} | {m['width']}x{m['height']}")
        report["steps"]["paint_blobs"] = paints

        from zero_image.evaluation import evaluate_reference, evaluate_reconstruction
        report["evaluation"] = {
            "A_reference_quality": [evaluate_reference(report["references"][0], analysis)],
            "B_composition_quality": ev["B_composition_quality"],
            "C_gaussian_reconstruction_quality": {q: evaluate_reconstruction(p["metrics"]) for q, p in paints.items()},
            "warning": "A, B and C are independent; high PSNR/SSIM only means the blobs reproduced the target.",
        }
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("report:", OUT / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
