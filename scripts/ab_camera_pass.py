"""A/B measurement of the photographic camera pass (post.camera) on LLM-authored scenes.

Renders the same field scene twice (camera off / camera on) and reports measured
image statistics.  No quality scores — only measurable differences.

Run: PYTHONPATH=src python scripts/ab_camera_pass.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from zero_image.visual import field_library as fl  # noqa: E402
from zero_image.visual.field2d import render_field  # noqa: E402


def stats(img) -> dict:
    a = np.asarray(img.convert("RGB"), np.float32) / 255.0
    g = a.mean(2)
    hist, _ = np.histogram(g, bins=10, range=(0, 1))
    return {"mean": round(float(g.mean()), 4), "std": round(float(g.std()), 4),
            "edge": round(float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) / 2, 4),
            "p05": round(float(np.percentile(g, 5)), 4), "p95": round(float(np.percentile(g, 95)), 4),
            "hist": [round(float(x), 1) for x in (hist / g.size * 100)],
            "local_color_var": round(float(a.std(axis=(0, 1)).mean()), 4)}


SCENES = {
    "boat_sunset": lambda w, h, cam: fl.compose(
        "boat at sunset", w, h, bg=fl.sky_sunset(),
        parts=[fl.mountains(base=0.58, amp=0.16, layers=2), fl.sea(horizon=0.58, sunset=True),
               fl.boat(cx=0.46, cy=0.66, scale=1.5)],
        lights=fl.light_sunset(), post=(fl.camera_post() if cam else {"grain": 0.012, "vignette": 0.25})),
    "castle": lambda w, h, cam: fl.compose(
        "storm castle", w, h, bg=fl.sky_storm(),
        parts=[fl.mountains(base=0.70, amp=0.30, layers=3), fl.castle(cx=0.5, base=0.70, scale=1.05)],
        lights=fl.light_storm(), post=(fl.camera_post() if cam else {"grain": 0.012, "vignette": 0.25})),
}


def main() -> None:
    w = h = 256
    (ROOT / "outputs" / "ab_camera").mkdir(parents=True, exist_ok=True)
    out = {}
    for name, build in SCENES.items():
        off_img, _ = render_field(build(w, h, False), quality="draft")
        on_img, _ = render_field(build(w, h, True), quality="draft")
        out[name] = {"camera_off": stats(off_img), "camera_on": stats(on_img)}
        off_img.save(ROOT / "outputs" / "ab_camera" / f"{name}_off.png")
        on_img.save(ROOT / "outputs" / "ab_camera" / f"{name}_on.png")
    path = ROOT / "outputs" / "ab_camera" / "ab_camera_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
