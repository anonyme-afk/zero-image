# ADR-008 — Retrieval-guided visual synthesis (LLM-supplied references → fusion → blob painting)

* Status: **Accepted** (extends ADR-007; the blob painter stays unchanged as the final renderer)
* Date: 2026-12

## Context

The blob painter learns whatever target it is given; the weakness of the text→canvas path is the
quality of the procedural 2D canvas (stylised shapes). The new directive asks for real visual
information: the LLM searches for reference photographs (fishing boat, ocean, sunset, wood
textures, portrait…), ZERO-IMAGE analyses them, transforms and fuses them into a coherent original
raster target, adds procedural completion, then the Gaussian blob painter learns that target.
Evaluation must keep reference quality (A), composition quality (B) and Gaussian fidelity (C)
separate. The user clarified that **the LLM performs the web search itself**; ZERO-IMAGE should
not depend on its own search APIs (an optional fallback is tolerated) and everything except the
search should be fast (seconds).

## Decision

1. **Reference intake = LLM-supplied** (`references/store.py`): `add_reference(url|path|data_base64,
   role, author, source, license, license_url, landing_url, tags)` downloads/registers the image and
   stores full provenance (URL, author, source, licence, date, dimensions, sha256, role).  An
   optional `search_references` fallback (Openverse / Wikimedia Commons) exists for LLMs without web
   search.  Downloaded third-party photos stay in the local git-ignored output folder.
2. **Classical-CV analysis** (`references/analyze.py`): GrabCut foreground mask (+ saliency
   fallback), dominant colours (k-means), luminance/contrast/saturation, edge density, sharpness,
   texture energy, entropy, horizon estimate, lighting-direction hint, heuristic depth hint, Hough
   line count.  No pretrained generative model; depth is explicitly heuristic.
3. **Editable layered composition** (`compose/scene.py`): persistent `comp_<id>` document with
   layers (asset, mask, crop, position, scale, rotation, flip, opacity, blend, feather, colour
   adjust, z), procedural steps (water, haze, glow, shadow, reflection, vignette, grain, grade) and
   full history; patch operations without rebuilding.
4. **Fusion & harmonisation** (`compose/fusion.py`, `compose/render.py`): alpha compositing with
   blend modes, multiband Laplacian-pyramid blending (Burt & Adelson 1983), Poisson seamless cloning
   (Pérez, Gangnet & Blake 2003 via `cv2.seamlessClone`), Reinhard Lab colour transfer, exposure/
   contrast/saturation/temperature adjustments, procedural completion (haze, glow, shadows,
   reflections, water band, vignette, grain).
5. **Raster target** rendered to `target_<id>.png` and fed unchanged to the existing gradient-descent
   Gaussian blob painter (`paint_blobs`, `generate_blobs`).
6. **Speed presets** for the painter: `fast` (128 px, 80 steps, 200→900 blobs, ≈7–13 s CPU),
   `balanced` (140 steps, 250→1500, ≈18–50 s), `high` (176 px, 240 steps, 300→3200, ≈1.5–2 min).
7. **Separate evaluation** (`evaluation.py`): A reference metrics, B composition heuristics,
   C Gaussian fidelity (PSNR/SSIM explicitly marked as fidelity only).
8. **MCP**: 11 new tools (add_reference, search_references, list_references, get_reference,
   analyze_reference, create_composition, get_composition, list_compositions, modify_composition,
   render_composition, evaluate_composition) → 36 tools total.

## Consequences

* Targets now contain real photographic information (masked boat, ocean, sunset sky, wood texture,
  portrait) instead of only procedural shapes; the final image is still the blob painting.
* Measured end-to-end (MCP, real CC BY 2.0 references): boat composition render 1.0 s, fast paint
  13.4 s (PSNR 21.6 / SSIM 0.61), balanced 47.5 s (PSNR 27.0 / SSIM 0.88); portrait render 0.6 s,
  fast 16.8 s (PSNR 22.2 / SSIM 0.72), balanced 51.5 s (PSNR 30.4 / SSIM 0.94).
* Limits: GrabCut masks are imperfect; 2D fusion cannot invent unseen geometry; B metrics are
  heuristics; CPU blob fidelity is budget-bound.
