"""Asset store: generated images live under a configured root with an id → metadata index.

Only ids present in the index can be resolved; arbitrary filesystem paths are never
served through asset ids.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from zero_image.engine.errors import AssetNotFoundError, PathSecurityError

_ID_RE = re.compile(r"^[a-z]+_[0-9]{10,16}_[0-9a-f]{8}$")
_EXT = {"png": "png", "jpeg": "jpg", "webp": "webp"}


class AssetStore:
    def __init__(self, root: str | Path = "outputs"):
        self.root = Path(root).resolve()
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self._lock = threading.Lock()
        self._index: dict[str, dict[str, Any]] = {}
        if self.index_path.exists():
            try:
                self._index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self._index = {}

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._index, indent=1), encoding="utf-8")
        tmp.replace(self.index_path)

    @staticmethod
    def new_id(kind: str = "gen") -> str:
        return f"{kind}_{int(time.time() * 1000)}_{secrets.token_hex(4)}"

    def save_image(self, image: Image.Image, fmt: str, metadata: dict[str, Any], *, kind: str = "gen") -> dict[str, Any]:
        fmt = fmt.lower()
        if fmt == "jpg":
            fmt = "jpeg"
        if fmt not in _EXT:
            raise ValueError(f"unsupported format {fmt!r}")
        asset_id = self.new_id(kind)
        rel = f"images/{asset_id}.{_EXT[fmt]}"
        path = (self.root / rel).resolve()
        if self.root not in path.parents:
            raise PathSecurityError("asset path escapes the store root")
        if fmt == "jpeg":
            image.convert("RGB").save(path, format="JPEG", quality=93)
        elif fmt == "webp":
            image.save(path, format="WEBP", quality=93)
        else:
            image.save(path, format="PNG")
        record = {
            "id": asset_id,
            "path": str(path),
            "relative_path": rel,
            "uri": f"zero-image://assets/{asset_id}",
            "width": int(image.width),
            "height": int(image.height),
            "format": fmt,
            "mime": f"image/{'jpeg' if fmt == 'jpeg' else fmt}",
            "bytes": path.stat().st_size,
            "created_at": time.time(),
            "metadata": metadata,
        }
        with self._lock:
            self._index[asset_id] = record
            self._save()
        return record

    def get(self, asset_id: str) -> dict[str, Any]:
        if not isinstance(asset_id, str) or not _ID_RE.match(asset_id):
            raise AssetNotFoundError(f"invalid asset id {asset_id!r}")
        with self._lock:
            rec = self._index.get(asset_id)
        if rec is None:
            raise AssetNotFoundError(f"unknown asset id {asset_id!r}")
        return rec

    def resolve(self, asset_id: str) -> Path:
        rec = self.get(asset_id)
        path = Path(rec["path"]).resolve()
        if self.root not in path.parents:
            raise PathSecurityError("asset path escapes the store root")
        if not path.exists():
            raise AssetNotFoundError(f"asset file missing for {asset_id!r}")
        return path

    def load_image(self, asset_id: str) -> Image.Image:
        return Image.open(self.resolve(asset_id)).convert("RGB")

    def list(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._index.values(), key=lambda r: -r.get("created_at", 0))
        return items[offset: offset + max(0, limit)]
