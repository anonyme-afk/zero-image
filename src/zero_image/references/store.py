"""Reference acquisition: search, download and provenance for visual references.

Sources
-------
There is NO web search here: the connected LLM finds references with its own tools and hands
them to ZERO-IMAGE through ``add_reference`` (a URL to download, a local file path, or base64
image bytes) together with the provenance it found (author, source, licence, landing page).
``search_local`` is only a convenience to pick files from a local folder.

Every reference is stored under ``<output_dir>/references/`` with a complete provenance record
(original URL, landing page, author, source/provider, licence, download date, dimensions,
sha256, role, query).  Nothing is ever published to the repository automatically: downloaded
third-party photographs stay in the local (git-ignored) output folder.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

USER_AGENT = "ZeroImageResearch/0.5 (reference acquisition; contact: local user)"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024


class ReferenceError(ValueError):
    """Raised for reference acquisition / provenance problems."""


@dataclass
class ReferenceRecord:
    ref_id: str
    role: str
    query: str
    title: str
    url: str
    landing_url: str
    author: str
    source: str
    license: str
    license_url: str
    provider: str
    downloaded_at: str
    width: int
    height: int
    bytes: int
    sha256: str
    path: str
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https sources
        data = resp.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ReferenceError("download exceeds 25 MB limit")
    return data


def _http_json(url: str, timeout: float = 30.0, retries: int = 2) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw = _http_get(url, timeout=timeout)
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(obj, dict) and obj.get("error"):
                err = obj["error"]
                code = err.get("code") if isinstance(err, dict) else str(err)
                if "too busy" in str(code) and attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise ReferenceError(f"API error: {code}")
            return obj
        except ReferenceError:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    raise ReferenceError(f"network error: {last}")


# --------------------------------------------------------------------------- optional fallback search
class OpenverseSource:
    """Optional fallback for LLMs without web search (Openverse API, CC-licensed images)."""
    name = "openverse"

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        url = ("https://api.openverse.org/v1/images/?" + urllib.parse.urlencode({
            "q": query, "page_size": max(1, min(20, int(limit) * 2)), "license_type": "commercial", "mature": "false"}))
        data = _http_json(url, timeout=30, retries=2)
        out = []
        for r in data.get("results", [])[: int(limit)]:
            lic = str(r.get("license", "") or "")
            ver = str(r.get("license_version", "") or "")
            out.append({
                "title": str(r.get("title") or "untitled")[:160], "url": r.get("url") or "",
                "landing_url": r.get("foreign_landing_url") or r.get("detail_url") or "",
                "author": str(r.get("creator") or "unknown")[:120], "source": "openverse",
                "provider": str(r.get("provider") or r.get("source") or "openverse"),
                "license": (lic + (" " + ver if ver else "")).strip() or "unknown",
                "license_url": r.get("license_url") or "", "tags": [t.get("name", "") for t in (r.get("tags") or [])][:12],
                "extra": {"openverse_id": r.get("id")}})
        return out


class WikimediaCommonsSource:
    """Optional fallback (Wikimedia Commons API; retries on the 'too busy' search error)."""
    name = "wikimedia"
    API = "https://commons.wikimedia.org/w/api.php"

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query,
                  "gsrnamespace": "6", "gsrlimit": str(max(1, min(20, int(limit)))),
                  "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiurlwidth": "1280"}
        data = _http_json(self.API + "?" + urllib.parse.urlencode(params), timeout=30, retries=3)
        pages = (data.get("query") or {}).get("pages") or {}
        out = []
        for p in pages.values():
            ii = (p.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata") or {}
            def g(key: str) -> str:
                v = meta.get(key, {})
                return str(v.get("value", "")) if isinstance(v, dict) else str(v)
            out.append({
                "title": str(p.get("title", "")).replace("File:", "")[:160],
                "url": ii.get("url") or "", "landing_url": ii.get("descriptionurl") or "",
                "author": (g("Artist") or "unknown")[:200], "source": "wikimedia", "provider": "Wikimedia Commons",
                "license": g("LicenseShortName") or "unknown", "license_url": g("LicenseUrl") or "",
                "tags": [], "extra": {"description": g("ImageDescription")[:300]}})
        return out[: int(limit)]


# --------------------------------------------------------------------------- store
class ReferenceStore:
    def __init__(self, output_dir: str | Path):
        self.root = Path(output_dir) / "references"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.records: dict[str, ReferenceRecord] = {}
        if self.index_path.exists():
            try:
                raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                for rid, rec in raw.items():
                    self.records[rid] = ReferenceRecord(**rec)
            except Exception:  # noqa: BLE001
                self.records = {}

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: asdict(v) for k, v in self.records.items()}, indent=1), encoding="utf-8")
        tmp.replace(self.index_path)

    def list(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in sorted(self.records.values(), key=lambda r: r.downloaded_at, reverse=True)]

    def get(self, ref_id: str) -> ReferenceRecord:
        rec = self.records.get(ref_id)
        if rec is None:
            raise ReferenceError(f"unknown reference id {ref_id!r}")
        return rec

    def add_reference(self, *, url: str | None = None, path: str | None = None, data_base64: str | None = None,
                      role: str = "general", query: str = "", title: str = "", author: str = "unknown",
                      source: str = "llm-supplied", license: str = "unknown", license_url: str = "",
                      landing_url: str = "", tags: list[str] | None = None, extra: dict[str, Any] | None = None,
                      timeout: float = 45.0) -> ReferenceRecord:
        """Register a reference supplied by the connected LLM (the LLM performs web search itself).

        Provide exactly one of: ``url`` (downloaded here), ``path`` (local file) or ``data_base64``
        (base64 image bytes).  Provenance fields (author, source, license, license_url, landing_url)
        are recorded verbatim; pass what the LLM found on the source page.
        """
        extra = dict(extra or {})
        if path:
            p = Path(path)
            if not p.exists():
                raise ReferenceError(f"file not found: {p}")
            return self._store_bytes(p.read_bytes(), p.suffix.lower() or ".png", role=role, query=query,
                                     title=title or p.stem, url=p.resolve().as_uri(), landing_url=landing_url,
                                     author=author, source=source, provider=source, license=license,
                                     license_url=license_url, tags=list(tags or []), extra=extra)
        if data_base64:
            import base64
            try:
                raw = base64.b64decode(data_base64.split(",")[-1], validate=False)
            except Exception as exc:  # noqa: BLE001
                raise ReferenceError(f"invalid base64 image data: {exc}") from exc
            return self._store_bytes(raw, ".png", role=role, query=query, title=title or "llm-supplied image",
                                     url=url or "", landing_url=landing_url, author=author, source=source,
                                     provider=source, license=license, license_url=license_url,
                                     tags=list(tags or []), extra=extra)
        if url:
            try:
                data = _http_get(url, timeout=timeout)
            except Exception as exc:  # noqa: BLE001
                raise ReferenceError(f"cannot download reference url {url!r}: {exc}") from exc
            return self._store_bytes(data, ".jpg", role=role, query=query, title=title or url.rsplit("/", 1)[-1][:80],
                                     url=url, landing_url=landing_url, author=author, source=source,
                                     provider=source, license=license, license_url=license_url,
                                     tags=list(tags or []), extra=extra)
        raise ReferenceError("add_reference needs one of: url, path, data_base64")

    def search_candidates(self, query: str, *, source: str = "openverse", limit: int = 5) -> list[dict[str, Any]]:
        """Optional fallback search (only for LLMs without their own web search)."""
        src = source.lower()
        if src == "openverse":
            return OpenverseSource().search(query, limit)
        if src == "wikimedia":
            return WikimediaCommonsSource().search(query, limit)
        raise ReferenceError(f"unknown search source {source!r} (openverse, wikimedia)")

    def search_and_download(self, query: str, *, role: str = "general", limit: int = 3, source: str = "openverse") -> list[dict[str, Any]]:
        """Optional fallback: search + download + provenance (for LLMs without web search)."""
        out, errors = [], []
        for c in self.search_candidates(query, source=source, limit=max(limit * 2, limit)):
            if len(out) >= limit:
                break
            try:
                rec = self.download_candidate(c, role=role, query=query)
                out.append(asdict(rec))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{c.get('title', '?')}: {exc}")
        if not out and errors:
            raise ReferenceError("no reference could be downloaded: " + " | ".join(errors[:3]))
        return out

    def download_candidate(self, candidate: dict[str, Any], *, role: str, query: str = "") -> ReferenceRecord:
        url = candidate.get("url")
        if not url:
            raise ReferenceError("candidate has no URL")
        data = _http_get(url, timeout=45)
        return self._store_bytes(data, ".jpg", role=role, query=query, title=candidate.get("title", "untitled"),
                                 url=url, landing_url=candidate.get("landing_url", ""),
                                 author=candidate.get("author", "unknown"), source=candidate.get("source", "openverse"),
                                 provider=candidate.get("provider", ""), license=candidate.get("license", "unknown"),
                                 license_url=candidate.get("license_url", ""), tags=list(candidate.get("tags") or []),
                                 extra=dict(candidate.get("extra") or {}))

    def _store_bytes(self, data: bytes, ext: str, *, role: str, query: str, title: str, url: str,
                     landing_url: str, author: str, source: str, provider: str, license: str,
                     license_url: str, tags: list[str], extra: dict[str, Any]) -> ReferenceRecord:
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
            fmt = (img.format or "PNG").upper()
            width, height = img.size
        except Exception as exc:  # noqa: BLE001
            raise ReferenceError(f"downloaded data is not a valid image: {exc}") from exc
        ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}
        ext = ext_map.get(fmt, ext if ext in IMAGE_EXTS else ".png")
        sha = hashlib.sha256(data).hexdigest()
        for rec in self.records.values():
            if rec.sha256 == sha:
                return rec  # already have this exact image
        ref_id = "ref_" + sha[:10]
        path = self.root / f"{ref_id}{ext}"
        path.write_bytes(data)
        rec = ReferenceRecord(
            ref_id=ref_id, role=role, query=query, title=title[:160], url=url, landing_url=landing_url,
            author=author[:200], source=source, license=license or "unknown", license_url=license_url,
            provider=provider, downloaded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            width=int(width), height=int(height), bytes=len(data), sha256=sha, path=str(path.resolve()),
            tags=tags[:12], extra=extra)
        self.records[ref_id] = rec
        self._save()
        return rec

    def search_and_download(self, query: str, *, role: str = "general", limit: int = 3, source: str = "openverse",
                            local_dir: str | Path | None = None, min_side: int = 0) -> list[dict[str, Any]]:
        """Search a source and download up to ``limit`` usable references (with provenance)."""
        cands = self.search_candidates(query, source=source, limit=max(limit * 2, limit), local_dir=local_dir)
        out: list[dict[str, Any]] = []
        errors: list[str] = []
        for c in cands:
            if len(out) >= limit:
                break
            w, h = int(c.get("width") or 0), int(c.get("height") or 0)
            if min_side and w and h and min(w, h) < min_side:
                continue
            try:
                rec = self.download(c, role=role, query=query)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{c.get('title', '?')}: {exc}")
                continue
            if min_side and min(rec.width, rec.height) < min_side:
                continue
            out.append(asdict(rec))
        if not out and errors:
            raise ReferenceError("no reference could be downloaded: " + " | ".join(errors[:3]))
        return out
