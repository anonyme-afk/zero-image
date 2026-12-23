# Retrieval-guided visual synthesis (v0.5.0)

**References provide real visual information → ZERO-IMAGE analyses, composes and fuses them into a
raster target → the gradient-descent Gaussian blob painter learns that target.**

The connected LLM is the creative brain: **it performs the web search itself** (any model with
browsing/search tools) and hands references to ZERO-IMAGE with their provenance.  For LLMs without
web search, an optional fallback tool `search_references` (Openverse / Wikimedia Commons) exists.
No external image-generation model is involved.

```
LLM (own web search)
   │ add_reference(url | path | data_base64, role, author, source, license, license_url, landing_url)
   ▼
ReferenceStore  (provenance: URL, author, source, licence, date, dimensions, sha256, role)
   │ analyze_reference
   ▼
analyze.py  (GrabCut mask, dominant colours, lighting hint, texture/edges, horizon, depth hint)
   │ create_composition / modify_composition   (persistent layered document + history)
   ▼
compose/scene.py  (layers: asset, mask, crop, position, scale, rotation, flip, opacity, blend,
                   feather, adjust{exposure,contrast,saturation,temperature}, z; procedural steps)
   │ render_composition
   ▼
compose/render.py + fusion.py  → RASTER TARGET (target_<id>.png)
   · alpha compositing with blend modes (normal/multiply/screen/add/overlay/soft-light)
   · multiband (Laplacian pyramid) blending — Burt & Adelson 1983
   · Poisson seamless cloning — Pérez, Gangnet & Blake 2003 (cv2.seamlessClone NORMAL_CLONE)
   · Reinhard colour transfer in Lab
   · procedural completion: haze, additive glow, soft shadows, reflection layer, water band,
     vignette, grain, grade
   │ paint_blobs / generate_blobs (quality: fast | balanced | high)
   ▼
Gaussian blob painter (unchanged): random blobs → differentiable rasteriser → L1+SSIM → sparse Adam
→ coarse-to-fine → crops → error-driven densification → blob painting + filmstrip + metrics
   │ evaluate_composition
   ▼
Separate evaluation: A references · B composition · C Gaussian fidelity (PSNR/SSIM only!)
```

## Reference acquisition (`references/store.py`)

* **Primary path — LLM-supplied**: `add_reference(url=… | path=… | data_base64=…, role, author,
  source, license, license_url, landing_url, tags)`.  The engine downloads/registers the image and
  stores a complete provenance record in `<output_dir>/references/index.json`.
* **Optional fallback**: `search_references(query, role, limit, source="openverse"|"wikimedia")`.
* Deduplication by SHA-256; downloaded third-party photographs stay in the local (git-ignored)
  output folder and are **never** committed to the repository.

## Analysis (`references/analyze.py`) — classical CV, no generative model

GrabCut foreground mask (centre rectangle, saliency fallback), dominant colours (k-means), luminance
/ contrast / saturation stats, Canny edge density, Laplacian sharpness, high-frequency energy,
entropy, horizon estimate (strongest row luminance gradient), lighting-direction hint (bright
centroid), heuristic depth hint (vertical prior + luminance — *not* a learned depth model), Hough
line count (vanishing point not estimated).  Analysis runs at ≤256 px (≈1 s per reference).

## Composition document (`compose/scene.py`)

Persistent `comp_<10hex>` JSON: `name, width, height, background (solid|linear|radial|asset),
layers[…], procedural[…], history[…]`.  Each layer is independently editable:
`asset_id` (reference), `mask` (`"auto"` GrabCut | `"none"` | `{"type":"rect","box":[…]}`),
`crop` (normalised asset crop), `position` (canvas-normalised centre), `scale` (× canvas width),
`rotation`, `flip_x`, `opacity`, `blend` (`normal|multiply|screen|add|overlay|soft-light|multiband|
seamless`), `feather`, `adjust{exposure, contrast, saturation, temperature}`, `z`.
Patch operations: `add_layer, remove_layer, set_layer, reorder_layers, set_background,
add_procedural, set_procedural, remove_procedural, set_canvas, set_name`.  Every operation is
appended to `history`.

Procedural steps: `water` (horizon, sun_x, glitter, ripple, foam), `haze`, `glow`, `shadow`,
`reflection` (mirrors a named layer below a horizon with fade/blur/tint), `vignette`, `grain`,
`grade`.

## Target rendering (`compose/render.py`)

Per layer: load asset → crop → flip → mask → resize (`scale × canvas width`, aspect kept) →
rotate (expand) → colour adjust → feather → paste at position → blend.  `multiband` uses the
Laplacian-pyramid blend; `seamless` uses Poisson cloning (fallback to normal if the mask touches
the border).  Procedural steps run in order after the layers.  Output: PNG + diagnostics (per-layer
mask kind, blend used, coverage, bbox, mean luminance; global luminance std, edge density,
saturation, colourfulness, covered fraction).

## Evaluation (`evaluation.py`) — three separate stages

| Stage | Metrics | What it does **not** prove |
|---|---|---|
| A — reference quality | resolution score, sharpness (Laplacian), edge/texture score, licence known, mask coverage | relevance to the prompt (LLM judgement) |
| B — composition quality | luminance std, edge density, colourfulness, layer coverage, heuristics | semantic correctness / photorealism |
| C — Gaussian reconstruction | PSNR, SSIM, L1, blob count, steps, loss first→last | anything about the target's quality |

> High PSNR/SSIM only means the blobs reproduced the target.  A high-fidelity reproduction of a
> poor composition is still a poor image.

## Speed presets (`paint_blobs(quality=…)`)

| Preset | Max side | Steps | Blobs | Measured CPU time |
|---|---|---|---|---|
| `fast` | 128 px | 80 | 200 → 900 | ≈7–13 s |
| `balanced` | 128 px | 140 | 250 → 1 500 | ≈18–50 s |
| `high` | 176 px | 240 | 300 → 3 200 | ≈1.5–2 min |

Composition rendering takes 0.2–1 s; reference analysis ≈1 s (image search itself is the LLM's
job and is not counted).

## Experiments (MCP stdio, real CC BY 2.0 photos)

Scripts: `scripts/run_reference_boat_test.py`, `scripts/run_reference_portrait_test.py`.
Reports (with full attribution): `docs/benchmarks/reference_test_{boat,portrait}_report.json`.

### Fishing boat at sunset — 4 references (boat, ocean, sunset sky, wood planks)

* References (CC BY 2.0, Openverse/Flickr): *Fishing Boat – 'Sea Quest'* © Dave Hamster;
  *casablanca-Ocean waves and fishing boys* © ustung; *Sunset, sky clouds.* © wwward0;
  *Wood Planks texture* © Mary Vican.
* Composition 384×216, 4 layers (sky full, ocean multiband crop below horizon, boat GrabCut mask
  2.7 % coverage, wood-plank pier foreground) + haze, sunset glow, boat reflection, vignette,
  grain, grade.  Render **1.01 s**.  B: std 0.178, edge 0.0525, colourfulness 0.188, heuristic 1.0.
* Blob painting: **fast** 13.4 s → 900 blobs, PSNR 21.59 / SSIM 0.608 (128×72);
  **balanced** 47.5 s → 1 500 blobs, PSNR 26.97 / SSIM 0.877.

### Portrait — 1 reference (smiling portrait, black & white)

* Reference: *Smiling portrait* © Capture The Uncapturable (CC BY 2.0).
* Composition 320×400: soft-edged photo medallion (52 % coverage) over a studio radial gradient,
  glow, vignette, grain, grade.  Render **0.61 s**.  B: std 0.230, edge 0.0384, colourfulness 0.038
  (source is monochrome → `colour_ok=false`, heuristic 0.75).
* Blob painting: **fast** 16.8 s → 900 blobs, PSNR 22.16 / SSIM 0.717 (102×128);
  **balanced** 51.5 s → 1 500 blobs, PSNR 30.37 / SSIM 0.939.

Artefacts (local, git-ignored): `outputs/reference_tests/{boat,portrait}/01_target.png`,
`02_blob_fast.png`, `03_blob_balanced.png`, filmstrips, `report.json`.

## Honest limits

* Classical CV masks (GrabCut) are imperfect on complex photos (the boat mask covers 2.7 % of the
  canvas; the first portrait attempt kept only part of the face → switched to a soft-edged
  medallion with the whole photo).
* No learned depth, no view morphing, no texture remapping from 3D geometry; fusion methods work in
  2D.  Missing geometry is not invented: procedural layers add water, haze, glow, reflections,
  shadows, grain only.
* The composition quality depends on the LLM's layout choices and the available references;
  B metrics are heuristics and visual inspection is still required.
* Blob fidelity (C) is bounded by the CPU budget (fast/balanced at 128 px).
