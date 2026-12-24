"""Retrieval-guided synthesis test — a populated house block (pâté de maisons peuplé), through the real MCP server.

The LLM (here: this script, acting on references the LLM found with its own search) supplies CC-licensed
reference photographs with provenance via add_reference (base64 bytes + original URL for provenance); ZERO-IMAGE
analyses them, builds a layered composition (row of houses + two crowd layers at different scales), fuses it into
a raster target (masks, transforms, colour harmonisation, procedural haze/vignette/grain), evaluates it, then the
gradient-descent Gaussian blob painter learns the target (fast + balanced presets).

Outputs: outputs/reference_tests/house_block/{01_target.png, 02_blob_fast.png, 03_blob_balanced.png, filmstrips,
report.json}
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
OUT = ROOT / "outputs" / "reference_tests" / "house_block"
CACHE = ROOT / "_preview" / "cand" / "references"

# References found by the LLM with its own search (Flickr, CC BY 2.0) + provenance.
REFERENCES = [
    {"role": "houses", "file": "ref_015654f994.jpg", "url": "https://live.staticflickr.com/3304/3496476276_18c39306b8_b.jpg",
     "title": "Glenwood Green Acres, Philadelphia", "author": "Tony Fischer Photography", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/22714323@N06/3496476276", "query": "row of houses street"},
    {"role": "people", "file": "ref_011ab4102d.jpg", "url": "https://live.staticflickr.com/7180/13834145594_679ce56eab_b.jpg",
     "title": "Street Market People-12", "author": "larry.nutt", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/123119224@N04/13834145594", "query": "street market people"},
    {"role": "people", "file": "ref_3cb65eacef.jpg", "url": "https://live.staticflickr.com/7305/13830622275_3ac059a95e_b.jpg",
     "title": "Street Market People-10", "author": "larry.nutt", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/123119224@N04/13830622275", "query": "street market people"},
]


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
    report: dict = {"experiment": "retrieval_guided_populated_house_block", "references": [], "steps": {}}
    async with Client(params) as client:
        # 1. register references supplied by the LLM (base64 bytes + original URL + provenance)
        refs: dict[str, dict] = {}
        for r in REFERENCES:
            b64 = base64.b64encode((CACHE / r["file"]).read_bytes()).decode("ascii")
            args = {k: v for k, v in r.items() if k != "file"}
            args["data_base64"] = b64
            res = json.loads(_texts(await client.call_tool("add_reference", args))[0])
            # two references share the "people" role -> key by role+index for the analyses step
            key = r["role"] if r["role"] not in refs else f"{r['role']}_{r['file'][4:8]}"
            refs[key] = res
            report["references"].append({k: res.get(k) for k in ("ref_id", "role", "title", "author", "source",
                                                                  "license", "license_url", "landing_url", "url",
                                                                  "width", "height", "sha256", "downloaded_at")})
            print(f"[ref] {key:12s} {res['ref_id']} {res['width']}x{res['height']} | {res['title'][:40]} | {res['author'][:24]} | {res['license']}")

        # 2. analyse references
        analyses = {}
        for key, rec in refs.items():
            t = time.time()
            a = json.loads(_texts(await client.call_tool("analyze_reference", {"ref_id": rec["ref_id"]}))[0])
            analyses[key] = a["analysis"]
            print(f"[analyze] {key:12s} {time.time() - t:.2f}s mask={a['analysis']['mask']['method']} cov={a['analysis']['mask']['coverage']} horizon={a['analysis']['horizon']['y']}")

        # 3. layered composition (LLM's visual plan: row of houses + a distant crowd and a nearer crowd)
        comp = {
            "name": "populated house block (reference synthesis)",
            "width": 384, "height": 256,
            "background": {"type": "solid", "color": [0.40, 0.50, 0.60]},
            "layers": [
                {"id": "houses", "asset_id": refs["houses"]["ref_id"], "role": "houses", "mask": "none",
                 "position": [0.50, 0.50], "scale": 1.02, "z": 0,
                 "adjust": {"exposure": -0.04, "contrast": 1.05, "saturation": 1.05}},
                {"id": "crowd_far", "asset_id": refs["people_3cb6"]["ref_id"], "role": "people", "mask": "auto",
                 "crop": [0.10, 0.18, 0.95, 0.46], "position": [0.62, 0.80], "scale": 0.62, "z": 1, "feather": 0.008,
                 "adjust": {"exposure": -0.12, "contrast": 1.04, "saturation": 0.95, "temperature": 0.05}},
                {"id": "crowd", "asset_id": refs["people"]["ref_id"], "role": "people", "mask": "auto",
                 "crop": [0.0, 0.06, 1.0, 0.86], "position": [0.50, 0.95], "scale": 0.95, "z": 2, "feather": 0.010,
                 "adjust": {"exposure": -0.10, "contrast": 1.04, "saturation": 1.0, "temperature": 0.05}},
            ],
            "procedural": [
                {"type": "haze", "color": [0.95, 0.90, 0.82], "strength": 0.08, "top": 0.0, "bottom": 0.30},
                {"type": "vignette", "amount": 0.20, "inner": 0.50, "outer": 1.08},
                {"type": "grain", "amount": 0.008, "seed": 7},
                {"type": "grade", "contrast": 1.04, "saturation": 1.06, "temperature": 0.02},
            ],
        }
        t = time.time()
        created = json.loads(_texts(await client.call_tool("create_composition", {"composition": comp}))[0])
        cid = created["composition_id"]
        print(f"[compose] {cid} layers={created['layers']} procedural={created['procedural']}")
        rr = await client.call_tool("render_composition", {"composition_id": cid})
        target_json = json.loads(_texts(rr)[0]); timgs = _images(rr)
        _save(timgs[0], OUT / "01_target.png")
        report["steps"]["render_composition"] = {"seconds": round(time.time() - t, 2), "composition_id": cid,
                                                 "target_id": target_json["target_id"], "diagnostics": target_json["diagnostics"]}
        print(f"[render_composition] {time.time() - t:.2f}s -> {target_json['target_id']} | lum {target_json['diagnostics']['mean_luminance']} std {target_json['diagnostics']['std_luminance']} edge {target_json['diagnostics']['edge_density']} col {target_json['diagnostics']['colorfulness']}")
        for l in target_json["diagnostics"]["layers"]:
            print("   layer", l["id"], l["mask"], l["blend_used"], "cov", l["coverage"], "bbox", l["bbox"])

        # 4. stage-B evaluation
        ev = json.loads(_texts(await client.call_tool("evaluate_composition", {"target_id": target_json["target_id"]}))[0])
        report["steps"]["evaluate_composition"] = ev

        # 5. Gaussian blob painting (fast then balanced)
        paints = {}
        for quality, fname in (("fast", "02_blob_fast.png"), ("balanced", "03_blob_balanced.png")):
            t = time.time()
            pr = await client.call_tool("paint_blobs", {"source_id": target_json["target_id"], "quality": quality})
            pj = json.loads(_texts(pr)[0]); pimgs = _images(pr)
            _save(pimgs[0], OUT / fname)
            if len(pimgs) > 1:
                _save(pimgs[1], OUT / fname.replace(".png", "_filmstrip.png"))
            paints[quality] = {"seconds": round(time.time() - t, 2), "metrics": pj["metrics"], "painting_id": pj["painting_id"]}
            m = pj["metrics"]
            print(f"[paint_blobs:{quality}] {time.time() - t:.1f}s | blobs {m['n_splats']} steps {m['steps_completed']} | PSNR {m['psnr']} SSIM {m['ssim']} | {m['width']}x{m['height']}")
        report["steps"]["paint_blobs"] = paints

        # 6. separate A/B/C evaluation
        from zero_image.evaluation import evaluate_reference, evaluate_reconstruction
        A = [evaluate_reference(r, None) for r in report["references"]]
        report["evaluation"] = {
            "A_reference_quality": A,
            "B_composition_quality": ev["B_composition_quality"],
            "C_gaussian_reconstruction_quality": {q: evaluate_reconstruction(p["metrics"]) for q, p in paints.items()},
            "warning": "A, B and C are independent; high PSNR/SSIM only means the blobs reproduced the target.",
        }
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("report:", OUT / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
