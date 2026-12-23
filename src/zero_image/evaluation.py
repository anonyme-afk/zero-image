"""Separate evaluation of the three stages (never conflate them).

A. reference quality   — resolution, sharpness, texture richness, licence/provenance completeness, mask;
B. composition quality — dynamic range, colourfulness, edge density, coverage, luminance balance;
C. Gaussian reconstruction quality — PSNR / SSIM / blob count (FIDELITY ONLY, not semantic quality).
"""

from __future__ import annotations

import math
from typing import Any


def evaluate_reference(record: dict[str, Any], analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    w, h = int(record.get("width", 0)), int(record.get("height", 0))
    short = max(1, min(w, h))
    res_score = max(0.0, min(1.0, math.log2(short / 64.0) / math.log2(1024 / 64.0)))
    out: dict[str, Any] = {
        "ref_id": record.get("ref_id"), "role": record.get("role"), "resolution": [w, h],
        "resolution_score": round(res_score, 3),
        "license": record.get("license"), "license_known": bool(record.get("license") and record.get("license") != "unknown"),
        "author": record.get("author"), "source": record.get("source"), "url": record.get("url"),
    }
    if analysis:
        tex = analysis.get("texture", {})
        sharp = float(tex.get("sharpness_laplacian_var", 0.0))
        edge = float(tex.get("edge_density", 0.0))
        out["sharpness_score"] = round(min(1.0, math.log1p(sharp) / math.log1p(2000.0)), 3)
        out["edge_density"] = edge
        out["texture_score"] = round(min(1.0, edge / 0.15), 3)
        out["mask_coverage"] = analysis.get("mask", {}).get("coverage")
        out["dominant_colors"] = analysis.get("dominant_colors", [])[:3]
        out["detail_ok"] = bool(short >= 256 and edge >= 0.02)
    return out


def evaluate_composition(diag: dict[str, Any]) -> dict[str, Any]:
    std = float(diag.get("std_luminance", 0.0))
    edge = float(diag.get("edge_density", 0.0))
    col = float(diag.get("colorfulness", 0.0))
    sat = float(diag.get("mean_saturation", 0.0))
    cov = float(diag.get("fraction_covered_by_layers", 0.0))
    out = {
        "dynamic_range_proxy": round(std, 4), "edge_density": round(edge, 4),
        "colorfulness": round(col, 4), "mean_saturation": round(sat, 4),
        "layer_coverage_sum": cov, "layers": len(diag.get("layers", [])),
        "contrast_ok": bool(std >= 0.12), "detail_ok": bool(edge >= 0.03),
        "colour_ok": bool(col >= 0.08), "has_layers": bool(len(diag.get("layers", [])) >= 1),
    }
    checks = [out["contrast_ok"], out["detail_ok"], out["colour_ok"], out["has_layers"]]
    out["heuristic_score"] = round(sum(1 for c in checks if c) / len(checks), 3)
    out["note"] = "heuristic composition metrics only; visual inspection is still required"
    return out


def evaluate_reconstruction(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "psnr_db": metrics.get("psnr"), "ssim": metrics.get("ssim"), "l1": metrics.get("l1"),
        "blobs": metrics.get("n_splats"), "steps": metrics.get("steps_completed"),
        "loss_first": metrics.get("loss_first"), "loss_last": metrics.get("loss_last"),
        "elapsed_seconds": metrics.get("elapsed_seconds"),
        "note": "PSNR/SSIM measure FIDELITY to the target only — they say nothing about whether the "
                "composition/target is semantically correct or photorealistic",
    }


def combined_report(references: list[dict[str, Any]], composition: dict[str, Any] | None,
                    reconstruction: dict[str, Any] | None) -> dict[str, Any]:
    return {"A_reference_quality": references, "B_composition_quality": composition,
            "C_gaussian_reconstruction_quality": reconstruction,
            "warning": "A, B and C are independent; a high-fidelity reproduction of a poor composition is still a poor image"}
