"""Composition scene: persistent, editable layered document + patch operations + history.

A composition is a JSON document:

    {
      "composition_id": "comp_<10hex>", "name": "...", "width": 320, "height": 180,
      "background": {"type": "linear"|"radial"|"solid", "colors": [...], ...},
      "layers": [
        {"id": "sky", "asset_id": "ref_...", "role": "sky", "mask": "none",
         "crop": [x0,y0,x1,y1] (normalized, optional), "position": [0.5, 0.5], "scale": 1.0,
         "rotation": 0.0, "flip_x": false, "opacity": 1.0, "blend": "normal",
         "seamless": false, "feather": 0.0,
         "adjust": {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0, "temperature": 0.0},
         "z": 0}
      ],
      "procedural": [ {"type": "water", ...}, {"type": "haze", ...}, {"type": "glow", ...},
                      {"type": "reflection", "layer": "boat", ...}, {"type": "vignette", ...}, ... ],
      "history": [ {"t": ..., "op": "..."} ]
    }

``mask``: "auto" (GrabCut foreground mask of the asset), "none" (full rectangle) or
{"type": "rect", "box": [x0, y0, x1, y1]} in asset-normalised coordinates.
"""

from __future__ import annotations

import copy
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

MAX_SIDE = 1024
_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
BLENDS = ("normal", "multiply", "screen", "add", "overlay", "soft-light", "multiband", "seamless")
DEFAULT_ADJUST = {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0, "temperature": 0.0}


class CompositionError(ValueError):
    """Raised when a composition is invalid."""


def _num(v, name: str) -> float:
    try:
        return float(v)
    except Exception as exc:  # noqa: BLE001
        raise CompositionError(f"{name} must be a number") from exc


def _pair(v, name: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise CompositionError(f"{name} must be [x,y]")
    return [float(v[0]), float(v[1])]


def validate_layer(layer: dict[str, Any], seen: set[str]) -> dict[str, Any]:
    if not isinstance(layer, dict):
        raise CompositionError("layer must be an object")
    lid = str(layer.get("id") or f"layer_{len(seen)}")
    if not _ID_RE.match(lid):
        raise CompositionError(f"invalid layer id {lid!r}")
    if lid in seen:
        raise CompositionError(f"duplicate layer id {lid!r}")
    seen.add(lid)
    asset_id = layer.get("asset_id")
    if not asset_id or not isinstance(asset_id, str):
        raise CompositionError(f"layer {lid}: asset_id (reference id) is required")
    out = {
        "id": lid, "asset_id": asset_id, "role": str(layer.get("role", "general"))[:40],
        "mask": layer.get("mask", "auto"),
        "crop": None, "position": _pair(layer.get("position", [0.5, 0.5]), f"layer {lid}.position"),
        "scale": _num(layer.get("scale", 1.0), f"layer {lid}.scale"),
        "rotation": _num(layer.get("rotation", 0.0), f"layer {lid}.rotation"),
        "flip_x": bool(layer.get("flip_x", False)),
        "opacity": float(min(1.0, max(0.0, _num(layer.get("opacity", 1.0), f"layer {lid}.opacity")))),
        "blend": str(layer.get("blend", "normal")).lower(),
        "feather": float(min(0.5, max(0.0, _num(layer.get("feather", 0.0), f"layer {lid}.feather")))),
        "z": _num(layer.get("z", 0.0), f"layer {lid}.z"),
        "adjust": {**DEFAULT_ADJUST, **{k: _num(v, f"layer {lid}.adjust.{k}") for k, v in (layer.get("adjust") or {}).items()}},
    }
    if out["blend"] not in BLENDS:
        raise CompositionError(f"layer {lid}: blend must be one of {BLENDS}")
    if out["scale"] <= 0.005 or out["scale"] > 20:
        raise CompositionError(f"layer {lid}: scale must be in (0.005, 20]")
    crop = layer.get("crop")
    if crop is not None:
        if not isinstance(crop, (list, tuple)) or len(crop) != 4:
            raise CompositionError(f"layer {lid}: crop must be [x0,y0,x1,y1] normalized")
        c = [float(v) for v in crop]
        if not (0 <= c[0] < c[2] <= 1 and 0 <= c[1] < c[3] <= 1):
            raise CompositionError(f"layer {lid}: crop must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1")
        out["crop"] = c
    m = out["mask"]
    if isinstance(m, str):
        if m not in ("auto", "none"):
            raise CompositionError(f"layer {lid}: mask string must be 'auto' or 'none'")
    elif isinstance(m, dict):
        box = m.get("box")
        if m.get("type") != "rect" or not isinstance(box, (list, tuple)) or len(box) != 4:
            raise CompositionError(f"layer {lid}: mask dict must be {{'type':'rect','box':[x0,y0,x1,y1]}}")
        b = [float(v) for v in box]
        if not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
            raise CompositionError(f"layer {lid}: mask box must satisfy 0<=x0<x1<=1, 0<=y0<y1<=1")
        out["mask"] = {"type": "rect", "box": b}
    else:
        raise CompositionError(f"layer {lid}: mask must be 'auto', 'none' or a rect object")
    return out


def validate_procedural(step: dict[str, Any], layer_ids: set[str]) -> dict[str, Any]:
    if not isinstance(step, dict):
        raise CompositionError("procedural step must be an object")
    typ = str(step.get("type", "")).lower()
    if typ not in ("water", "haze", "glow", "shadow", "reflection", "vignette", "grain", "grade"):
        raise CompositionError(f"unknown procedural type {typ!r} (water, haze, glow, shadow, reflection, vignette, grain, grade)")
    out = copy.deepcopy(step)
    out["type"] = typ
    if typ == "reflection" and out.get("layer") not in layer_ids:
        raise CompositionError(f"procedural reflection refers to unknown layer {out.get('layer')!r}")
    return out


def validate_composition(data: dict[str, Any], asset_ids: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise CompositionError("composition must be a dict")
    W = int(data.get("width", 320)); H = int(data.get("height", 180))
    if not (32 <= W <= MAX_SIDE and 32 <= H <= MAX_SIDE):
        raise CompositionError(f"composition size must be in [32,{MAX_SIDE}]")
    seen: set[str] = set()
    layers = [validate_layer(l, seen) for l in (data.get("layers") or [])]
    if len(layers) > 60:
        raise CompositionError("at most 60 layers")
    if asset_ids is not None:
        for l in layers:
            if l["asset_id"] not in asset_ids:
                raise CompositionError(f"layer {l['id']}: unknown reference {l['asset_id']!r}")
    proc = [validate_procedural(p, seen) for p in (data.get("procedural") or [])]
    bg = data.get("background") or {"type": "solid", "color": [0.06, 0.06, 0.08]}
    if not isinstance(bg, dict):
        raise CompositionError("background must be an object")
    return {"name": str(data.get("name", "composition"))[:120], "width": W, "height": H,
            "background": bg, "layers": layers, "procedural": proc}


def new_composition(data: dict[str, Any], asset_ids: set[str] | None = None) -> dict[str, Any]:
    c = validate_composition(data, asset_ids)
    c["composition_id"] = "comp_" + secrets.token_hex(5)
    c["created_at"] = time.time()
    c["updated_at"] = c["created_at"]
    c["history"] = [{"t": c["created_at"], "op": "create", "detail": f"{len(c['layers'])} layers"}]
    return c


def apply_operations(comp: dict[str, Any], operations: list[dict[str, Any]], asset_ids: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(operations, list):
        raise CompositionError("operations must be a list")
    s = copy.deepcopy(comp)
    for i, op in enumerate(operations):
        if not isinstance(op, dict):
            raise CompositionError(f"operation {i} must be an object")
        kind = op.get("op")
        try:
            if kind == "add_layer":
                s.setdefault("layers", []).append(copy.deepcopy(op["layer"]))
            elif kind == "remove_layer":
                before = len(s.get("layers", []))
                s["layers"] = [l for l in s.get("layers", []) if l.get("id") != op["id"]]
                if len(s["layers"]) == before:
                    raise CompositionError(f"layer {op['id']!r} not found")
            elif kind == "set_layer":
                tgt = next((l for l in s.get("layers", []) if l.get("id") == op["id"]), None)
                if tgt is None:
                    raise CompositionError(f"layer {op['id']!r} not found")
                changes = op.get("changes") or {}
                for k, v in changes.items():
                    if k == "adjust" and isinstance(v, dict):
                        tgt["adjust"] = {**tgt.get("adjust", {}), **v}
                    else:
                        tgt[k] = copy.deepcopy(v)
            elif kind == "reorder_layers":
                order = list(op.get("order") or [])
                by_id = {l.get("id"): l for l in s.get("layers", [])}
                if sorted(order) != sorted(by_id):
                    raise CompositionError("reorder_layers.order must list every layer id exactly once")
                s["layers"] = [by_id[i] for i in order]
            elif kind == "set_background":
                s["background"] = copy.deepcopy(op["background"])
            elif kind == "add_procedural":
                s.setdefault("procedural", []).append(copy.deepcopy(op["step"]))
            elif kind == "set_procedural":
                idx = int(op["index"])
                if not (0 <= idx < len(s.get("procedural", []))):
                    raise CompositionError("set_procedural index out of range")
                s["procedural"][idx] = copy.deepcopy(op["step"])
            elif kind == "remove_procedural":
                idx = int(op["index"])
                if not (0 <= idx < len(s.get("procedural", []))):
                    raise CompositionError("remove_procedural index out of range")
                s["procedural"].pop(idx)
            elif kind == "set_canvas":
                if "width" in op: s["width"] = int(op["width"])
                if "height" in op: s["height"] = int(op["height"])
            elif kind == "set_name":
                s["name"] = str(op["name"])[:120]
            else:
                raise CompositionError(f"unknown operation {kind!r}")
        except KeyError as exc:
            raise CompositionError(f"operation {i} ({kind}) missing field {exc}") from exc
        s.setdefault("history", []).append({"t": time.time(), "op": str(kind), "detail": json.dumps(op, default=str)[:300]})
    v = validate_composition(s, asset_ids)
    v["composition_id"] = comp.get("composition_id")
    v["created_at"] = comp.get("created_at")
    v["updated_at"] = time.time()
    v["history"] = s.get("history", [])
    return v


class CompositionStore:
    def __init__(self, output_dir: str | Path):
        self.root = Path(output_dir) / "compositions"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        for p in self.root.glob("comp_*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("composition_id"):
                    self._cache[d["composition_id"]] = d
            except Exception:  # noqa: BLE001
                continue

    def _path(self, cid: str) -> Path:
        if not isinstance(cid, str) or not re.match(r"^comp_[0-9a-f]{10}$", cid):
            raise CompositionError(f"invalid composition id {cid!r}")
        return self.root / f"{cid}.json"

    def save(self, comp: dict[str, Any]) -> None:
        cid = comp["composition_id"]
        with self._lock:
            self._cache[cid] = copy.deepcopy(comp)
            p = self._path(cid)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(comp, indent=1), encoding="utf-8")
            tmp.replace(p)

    def get(self, cid: str) -> dict[str, Any]:
        with self._lock:
            if cid in self._cache:
                return copy.deepcopy(self._cache[cid])
        p = self._path(cid)
        if not p.exists():
            raise CompositionError(f"unknown composition id {cid!r}")
        d = json.loads(p.read_text(encoding="utf-8"))
        with self._lock:
            self._cache[cid] = d
        return copy.deepcopy(d)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"composition_id": c["composition_id"], "name": c.get("name", ""), "width": c.get("width"),
                     "height": c.get("height"), "layers": len(c.get("layers", [])),
                     "updated": c.get("updated_at", c.get("created_at", 0))} for c in self._cache.values()]
