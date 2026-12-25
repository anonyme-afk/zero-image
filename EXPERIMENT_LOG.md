# EXPERIMENT LOG

Chronological record of engineering experiments. Numbers are measured on the dev machine
(Pentium Silver N6000, 4 cores, 8 GB RAM, CPU-only, PyTorch 2.16.0+cpu) unless noted.

## 2026-12 — Environment probe
- `nvidia-smi` absent; `torch.cuda.is_available() == False`.
- CPU throughput: 512² matmul 6.5 ms; conv 3→16 @256² 233 ms.
- MCP SDK 2.4.0: FastMCP renamed to `MCPServer` (`mcp.server.mcpserver`).
- Reference repo `sirioberati/gradient-descent-for-a-face`: `license: null` → no code reuse.

## 2026-12 — Engine rebuild mandate: hardware audit & architecture decision
- Upstream cloned at research/upstream/gradient-descent-for-a-face @ ccabd0b863f5bec6edac05ef5138ea285cc0c90f.
  train_v2/train.py studied (rasteriser buckets, sparse Adam, 4-stage coarse-to-fine, densification,
  snapshots). Licence: none → clean-room re-implementation only.
- Hardware: 2 physical cores / 4 threads (Pentium N6000), SSE4.2 only (no AVX), 8.4 GB RAM
  (~1.0 GB available), no CUDA, 7.6 GB free disk.
- Benchmarks (4 threads, fp32): 512^3 matmul 16.5 ms (16.2 GFLOPS), 1024^3 98.3 ms (21.8 GFLOPS),
  bf16 512^3 1128 ms (emulated, unusable), SDPA b8h4 seq64 4.9 ms / seq256 66.4 ms,
  Conv2d 32→32 3×3 @64² b8 2631 ms (unfold+matmul 230 ms → 11× faster), b1 333 ms.
- Our rasteriser (clean-room): 64² N=512 fwd 124 ms / fwd+bwd 174 ms; 64² N=2048 205/434 ms;
  64² N=8192 793/1903 ms; 256² N=512 733/1441 ms; 256² N=2048 3354/6203 ms; 512² N=2048 timeout.
  → refinement must be crop-based at high resolution.
- Decision: Gaussian-Latent Diffusion (ADR-005), pixel DiT-64 as fallback.

## 2026-12 — Engine rebuild implementation & training
- Rasteriser gradients validated by finite differences; Mode A reconstruction 256x256: 160 steps,
  600→2500 splats, PSNR 18.29, SSIM 0.566, 110 s.
- v1 procedural engine moved to research/legacy_procedural/ (not imported).
- COCO val2017 subset ingested: 5000 images 64x64, 25014 captions; manifest saved.
- AE v1 (ViT patch encoder, global attention) failed: val PSNR stuck ~12 (collapsed to mean).
  Root cause found: batch tiling bug in render_splats_batch (tile index divided twice → items
  rendered shifted out of their tile) + patch-local scale units wrong + splats all anchored at
  patch centre. Fixed with local patch splat codec (patch-relative scales, 2x2 anchors).
- AE v2: patch codec stage L1 0.256→~0.09 (SSIM 0.75-0.81); global fine-tune at step 800:
  val PSNR 18.67, val SSIM 0.563 (checkpoint experiments/ae/ae.pt, step 800).
- Latent stats saved; diffusion training launched (text encoder + latent DiT, 1100 steps, b16).
- Diffusion run: 450 steps b8 lr3e-4, MSE 1.31→0.095, 412 s; checkpoint diffusion.pt step 450.
- MCP SDK 2.4: tools returning Image need `structured_output=False` (otherwise pydantic tries to
  serialise Image into structured content). Fixed; live stdio test: 9 tools listed, generate_image
  returns text JSON + image/png content block (82 KB b64), engine status available, list works.
- Generation test (draft, 256²): 1.1-1.4 s. Fast 512²: 66 s (refinement 64 s, 1430 splats).
- Required 10 prompts generated at 256² fast: all succeeded; outputs are coarse abstract raster
  textures, near-identical global statistics across prompts → text conditioning weak after 450
  diffusion steps (diagnosed: sampled latents vary, but denoiser barely learned the manifold;
  conditioning cosine similarity 0.974 between different prompts). Reported honestly in
  docs/benchmarks/BENCHMARKS.md.
- Full test suite: 25 passed (unit + integration + e2e).

## 2026-12 — v0.3: model-agnostic visual construction engine (primary path)

- Requirement clarified: ZERO-IMAGE must not be another text-to-image model; any external LLM
  reasons about the request and programs the scene through MCP; ZERO-IMAGE builds geometry,
  materials, lighting, water, sky and renders real raster pixels. No SVG, no external API.
- New package `src/zero_image/visual/` (mathutil, meshgen, scene, renderer, program) and
  `src/zero_image/api/scene_api.py`; MCP server rewritten (19 tools, official SDK v2,
  `structured_output=False` for image content). ADR-006 accepted; ADR-005 stack preserved.
- Renderer smoke test: fixed Fresnel broadcasting (f0 (N,3) vs cos (N,)), fixed `time` shadowing
  in SceneAPI, and fixed **near-plane clipping** — the first version clipped screen coordinates
  linearly (perspective-incorrect), producing garbage triangles at depth ≈ 0.25 that covered the
  top of the frame. Rewrote clipping in camera space (Sutherland–Hodgman, interpolating
  world position/normal/uv) then projecting. G-buffer now correct (ground below horizon, objects
  in place).
- Sandbox `run_scene_program`: AST whitelist (no Import/With/Class/dunder/private attrs), safe
  builtins + math, isolated subprocess (code on stdin, JSON on stdout) with hard timeout.
  Verified: valid loft program runs in ~0.55 s; import/open/eval/getattr/`().__class__` rejected
  in <10 ms; `while True` killed at timeout; nan/non-string keys rejected.
- Fishing boat acceptance scene written as a scene program (`examples/scene_programs/
  fishing_boat_sunset.py`): lofted hull (18 sections), deck, gunwales, keel, stem post, 16
  stanchions + 2 handrails, wheelhouse + windows/door/roof rack/exhaust/antenna/lamp, mast, band,
  boom, 4 rigging lines, crates, barrels, winch, net pile, life ring, fenders, 3 fishing rods with
  lines; 13 materials; 3 lights; sunset sky; displaced ocean 120×120 with planar reflection, foam,
  glints; ACES/bloom/grade. 61 objects, 33 780 triangles.
- Iterations measured: v1 sun off-screen (projected x = −1188) and mast cut at top → recomputed
  camera/sun (sun px 539,116; mast top y 22). Back-lit boat was too dark → added cool sky fill
  (0.9) + ambient 0.55, raised hull/cabin albedo. Sky gradient was uniformly orange → sharpened
  zenith→horizon smoothstep (0→0.34) and tuned zenith [0.14,0.20,0.50], horizon [1.0,0.42,0.16],
  cloud cover 0.5. Wave amplitude H=0.52 gave ±1.06 m (flooding deck) → H=0.27 (±0.55 m).
  Cabin front face is at z=−0.725 (camera at −z) → front window moved to z=−0.750.
  Per-object mean sRGB after tuning: hull (78,47,101) cool-lit, deck (201,90,14) warm,
  cabin pale lavender, water (deep blue + sunset reflection), sky cream/orange/purple.
- `refine_render`: Gaussian-splat refinement of a sharp 320×180 render degraded it (fast: PSNR
  11.58, std 0.239→0.058; balanced 70 steps/3000 splats: PSNR 14.53, std 0.123) → replaced default
  with supersampled re-render (2×/3× + Lanczos): 320×180 → PSNR 26.6, std preserved 0.234,
  edges 0.0722→0.0509, 13 s; 768×432 `high` → 1536×864, 50.5 s, PSNR 30.01, edges 0.0488→0.0322.
  Splat mode kept as `mode="splat"` (experimental).
- MCP stdio acceptance (`scripts/run_boat_acceptance.py`): run_scene_program(render) 12.8 s →
  inspect → modify_scene(water/lighting/post)+render 12.6 s → refine_render(high) 51.0 s →
  export JPEG ×2; total 76.7 s, 3 renders. First render diagnostics: mean lum 0.494, std 0.236,
  edge 0.0955, water 47.6 %, clipped 7.3 %; modified: mean 0.504, std 0.244, edge 0.0975.
  Outputs: outputs/acceptance/fishing_boat/{01_first_render,02_refined_render,03_refined_aa,
  comparison_sheet}.png + report.json.
- Tests: new tests/unit/test_visual_engine.py (38 tests: math, generators, DSL validation,
  patch ops, wave function, render smoke + water, near-plane clipping, sandbox) and rewritten
  tests/e2e/test_mcp_server.py (discovery/status/DSL reference; build→render→modify→inspect→
  refine→export→status; run_scene_program + sandbox rejection). Full suite: 65 passed.
- Docs updated: README, docs/architecture/VISUAL_ENGINE.md, ADR-006, benchmarks §7, ROADMAP,
  TASKS, CHANGELOG; version 0.3.0.

## 2026-12 — v0.3: generalisation, second MCP client, palette fixes

- Generalisation scene written as a scene program (`examples/scene_programs/castle_on_hill.py`):
  heightfield hill (56×56, analytic gaussian hill + ridge + bumps), stone keep, 4 curtain walls,
  48 merlons, 4 cylindrical towers with conical roofs and bands, gate arch/door/lamp, 12 emissive
  keep windows, flag pole + banner, 16 trees (trunk + cone crown), 10 rocks, reflective lake,
  cloudy dusk sky. 126 objects, 30 340 triangles.
- First castle render was monochromatic orange-brown (mean saturation 0.485; terrain (146,90,45),
  keep (198,120,47), water (167,96,60), sky (202,110,41)): key light and sky too saturated.
  Rebalanced: key [1.0,0.74,0.52]@2.9, cool fill [0.55,0.68,1.0]@1.15, ambient 0.46, zenith
  [0.16,0.22,0.44], horizon [0.82,0.54,0.40], cloud colors desaturated, grass/stone/roof albedos
  separated. Result: terrain (124,114,73) olive, wall_s (222,177,120) sunlit stone, keep_roof
  (152,77,62) brick, tower (130,93,83), water (113,85,79), sky (192,137,107); saturation 0.25.
- Framing bug: tower roofs clipped at the top edge (apex projected above the frame) → camera moved
  to [22,15,−30] target [0,7.6,0] fov 46 (apex now at y=52 of 360). Render 640×360 in 15.1 s;
  768×432 in 15.8 s → `assets/examples/castle_on_hill_sunset.png`.
- Second independent MCP client implemented without the SDK (`scripts/minimal_mcp_client.py`):
  newline-delimited JSON-RPC 2.0 over stdio (initialize → notifications/initialized → tools/list
  → tools/call). Verified: 19 tools listed, get_engine_status ok, build_scene ok, render_scene
  returns content types ['text','image'] with image/png b64 (41 216 chars), diagnostics ok.
  Added as `tests/e2e/test_minimal_jsonrpc_client.py`. e2e: 4 passed in 53.5 s.
- Acceptance artefacts copied to tracked paths: `assets/examples/fishing_boat_*.png`,
  `assets/examples/castle_on_hill_sunset.png`, `docs/benchmarks/fishing_boat_acceptance_report.json`.


## 2026-12 — v0.3.1: final generation tests (apple, readable sentence) through MCP

- Added generic procedural texture `mottle` (fBm brightness variation + warm hue streaks) to the
  renderer and DSL reference; raised supersampling buffer cap in `refine_render` from 1536 to 3072 px.
- Test #1 — apple (`examples/scene_programs/apple.py`): custom parametric apple mesh (30×56 grid,
  profile tables with bottom/top dimples and 5-lobe modulation), tapered curved stem tube, custom
  leaf mesh (14 segments) + midrib tube, wooden table plane, 4-light studio rig. Iterations:
  first render had 46 % clipped pixels on the apple (key 3.2, points 11/3) → lowered to 2.15/6.5/1.6,
  albedo (0.62,0.09,0.06), ambient 0.40, stronger mottle: apple mean sRGB (213,64,23), clip 15 %,
  leaf (98,201,53), stem (114,60,31), table (131,52,11), sky dark (52,26,13); luminance p5/50/95
  = 0.12/0.34/0.68. Final via MCP: run_scene_program(render, 768×768) 9.7 s, refine_render(high)
  2× SSAA (1536×1536 → 768×768) 39.2 s, PSNR vs original 36.74 dB, edge density 0.0248→0.0124.
  Refined image: apple region (241,84,33), leaf (81,174,40), table (151,68,17), clip 4.1 %.
- Test #2 — readable sentence (`examples/scene_programs/quote_text.py`): "UNE IMAGE / VAUT MILLE
  MOTS" drawn with a hand-built stick typeface (12 glyphs as polylines, each stroke = one flat quad
  with square caps → 258 triangles, 2 mesh objects, emissive amber/paper materials on a dark sky).
  Bug found by ASCII inspection: camera at −Z looks along +Z where screen-right is −X, so the whole
  sentence rendered mirrored ("EGAMI ENU") → camera moved to z=+9.1 looking toward −Z; glyphs then
  verified readable one by one via block-mean ASCII (UNE IMAGE / VAUT MILLE MOTS). Tuning: stroke
  0.082→0.070, gap 0.225, bloom 0.42→0.22 (threshold 0.78), emission 1.25/1.15. Final via MCP:
  render 1280×640 in 7.5 s, refine_render(high) 2× SSAA (2560×1280 → 1280×640) 47.8 s, PSNR 33.14 dB,
  edge density 0.0227→0.0170; text rows 186–449, line1 9631 px, line2 13039 px, warnings 0.
- New script `scripts/run_generation_tests.py` (MCP stdio: run_scene_program → inspect_render →
  refine_render(high) → export_image) → outputs/final_tests/{apple,text}/ (01_render.png,
  02_refined_aa.png, report.json) + summary. Tracked copies: assets/examples/final_test_apple*.png,
  final_test_quote_text*.png, docs/benchmarks/final_generation_tests_report.json.


## 2026-12 — v0.4: gradient-descent blob painter as primary path (LLM instructions -> blobs, no photo)

- Requirement: ZERO-IMAGE must be built on the `gradient-descent-for-a-face` method (tens of
  thousands of Gaussian colour blobs from noise, gradient descent) instead of 3D rendering, with
  the LLM's instructions as input (no photo) and the blob painting as output.
- Upstream repo checked: clone at research/upstream/gradient-descent-for-a-face is complete and
  at the latest commit (ccabd0b, fetch -> origin/HEAD unchanged). Licence: still none
  (`license: null`) -> studied only, no code copied; clean-room implementation continues.
- New `src/zero_image/paint/`:
  * `canvas.py`: sandboxed 2D canvas DSL (backgrounds solid/linear/radial; layers ellipse, rect,
    polygon, line, noise fBm, vignette, grain; opacity, feather, blend normal/add/multiply/screen,
    rotation; 2x supersampled masks; validation of layer types up front).
  * `blobs.py`: BlobPaintConfig/Result, paint_target() wrapping generation.reconstruction,
    default_snapshot_steps, filmstrip(), compare_sheet().
  * `generation/reconstruction.py`: added snapshot_steps/snapshot_max_side + snapshots in result
    (low-res previews: step 0 noise -> final).
  * `visual/program.py`: sandbox generalised with `variable` (default "scene"; "canvas" for
    canvas programs).
- SceneAPI: run_canvas_program, paint_blobs, generate_blobs, list_paintings, get_painting,
  get_canvas_reference; stores targets/ and paintings/ (+index.json, filmstrip, compare).
- MCP server: 6 new tools (get_canvas_reference, paint_canvas, paint_blobs, generate_blobs,
  list_paintings, get_painting) -> 25 tools total; paint_blobs returns JSON + painting + filmstrip.
- Timing/quality measured: 96x96, 60 steps, 120 blobs -> 2.8 s, PSNR 17.2, SSIM 0.58;
  128x128, 200 steps, 300->2500 blobs -> 35.6 s, PSNR 47.89, SSIM 0.996;
  apple canvas 160x160, 240 steps, 300->3000 blobs -> 101.6 s, PSNR 30.24, SSIM 0.855,
  loss 0.382->0.044; sunset canvas 192x128, 220 steps, 300->2800 blobs -> 87.4 s, PSNR 28.07,
  SSIM 0.887, loss 0.279->0.020. Both via MCP `generate_blobs` returning 3 image blocks.
- Bug fixed: compare_sheet returns an Image, not a path (Path.resolve AttributeError).
- Tests: tests/unit/test_paint.py (7 tests: backgrounds/orientation, layers, blends, validation,
  sandbox, blob learning from noise, filmstrip/compare) + e2e
  test_mcp_canvas_and_blob_painter. Full suite: see final count below.
- Artefacts: assets/examples/blob_apple_*.png, blob_sunset_*.png,
  docs/benchmarks/blob_painting_*_report.json; scripts/run_blob_paint_tests.py.


## 2026-12 — v0.4.1: human face test (LLM canvas -> blob painting via MCP)

- Canvas program `examples/canvas_programs/portrait_face.py` (176x220, 57 layers): radial studio
  background, shoulders/clothing, neck + neck shadow, hair back mass (top + sides), ears, cranium +
  jaw ellipses, side shadows / forehead light / cheek light + blush / jaw + chin shadows, nose
  (bridge highlight, side shadows, tip, nostrils, philtrum), eyes (socket shadow, sclera, iris,
  pupil, catchlight, upper/lower lids, eyebrows), mouth (upper/lower lip, mouth line, lip
  highlight, chin shadow), hair highlights, vignette + grain.
- Bug found by ASCII zoom: for line/polygon layers `feather` is a blur radius as a fraction of the
  small side (0.25 -> 44 px), so brows/lids/mouth line were blurred away. Fixed by using
  feather ~0.009-0.012 for crisp strokes (hair highlights 0.03).
- Target diagnostics: 57 layers, mean luminance 0.286, std 0.199, mean saturation 0.095.
- Blob painting via MCP `generate_blobs`: 176x220, 240 steps, 300 -> 3 200 blobs, 116.0 s,
  PSNR 29.46 dB, SSIM 0.894, loss 0.273 -> 0.030, MAD vs target 4.61/255, 3 image blocks returned
  (painting, filmstrip, target). Filmstrip: step 0 (300 blobs, noise) -> 1 -> 12 -> 36 -> 72 ->
  120 (1 594) -> 168 (2 341) -> 204 (~3 088) -> 240 (3 200).
- Artefacts: assets/examples/blob_face_{target,painting,filmstrip}.png,
  docs/benchmarks/blob_painting_face_report.json; test added to scripts/run_blob_paint_tests.py.


## 2026-12 — v0.5: retrieval-guided synthesis (references -> fusion -> blobs)

- Requirement: retrieval-guided visual synthesis — LLM finds reference photographs, ZERO-IMAGE
  analyses them, builds an editable layered composition, fuses (Poisson, Laplacian pyramids, colour
  transfer, procedural completion) into a raster target, then the Gaussian blob painter learns it;
  separate A/B/C evaluation; fast presets (seconds), image search not counted.
- User clarified: the LLM performs the web search itself. Reference intake is LLM-supplied
  (`add_reference(url|path|base64, provenance)`); optional fallback `search_references`
  (Openverse/Wikimedia) kept for LLMs without search. Upstream photos never committed (outputs/).
- New modules: references/store.py (provenance, dedupe by sha256), references/analyze.py (GrabCut
  mask + saliency fallback, k-means colours, lighting hint, edges/sharpness/texture/entropy,
  horizon, heuristic depth hint, Hough count), compose/scene.py (layered composition + history +
  ops), compose/fusion.py (alpha blends, Laplacian-pyramid multiband [Burt & Adelson 1983],
  Poisson seamless clone [Perez et al. 2003], Reinhard Lab colour transfer, procedural water/haze/
  glow/shadow/reflection/vignette/grain), compose/render.py, evaluation.py (A/B/C separate).
- Bug fixed: Laplacian pyramid levels indexed finest/coarsest in reverse (broadcast error).
- API + MCP: 11 new tools -> 36 total; paint_blobs/generate_blobs quality presets fast/balanced/high.
- Speed measured: analysis 1.1-1.9 s (reduced from 4-10 s by 256 px + 3 GrabCut iters);
  composition render 0.6-1.0 s; blob fast 7.7-16.8 s; balanced 17.9-51.5 s.
- Real references (Openverse/Flickr CC BY 2.0): boat 'Sea Quest' (Dave Hamster), ocean waves
  (ustung), sunset sky (wwward0), wood planks (Mary Vican), smiling portrait (Capture The
  Uncapturable). Boat composition 384x216, 4 layers + 6 procedural steps: B std 0.178, edge
  0.0525, colourfulness 0.188; C fast 13.35 s PSNR 21.59/SSIM 0.608, balanced 47.47 s PSNR 26.97/
  SSIM 0.877. Portrait 320x400 medallion (first GrabCut attempt kept only part of the face ->
  soft-edged full-photo medallion): B std 0.230, colourfulness 0.038 (B&W source); C fast 16.81 s
  PSNR 22.16/SSIM 0.717, balanced 51.51 s PSNR 30.37/SSIM 0.939.
- Tests: tests/unit/test_references_compose.py (5 tests), MCP e2e test_mcp_reference_composition_
  pipeline (fast preset), raw JSON-RPC client updated to 36 tools. All pass.
- Docs: docs/architecture/RETRIEVAL_SYNTHESIS.md, ADR-008, benchmarks §9, README, CHANGELOG 0.5.0.


## 2026-12 — v0.5.1: two requested images through the real MCP server

- User request: generate an image of "a dolphin in a house" and of "a populated house block
  (pâté de maisons peuplé)" with the implemented retrieval-guided pipeline.
- References found by the LLM (Openverse/Flickr, cached locally), handed to the engine via MCP
  `add_reference` with `data_base64` + original URL + provenance (the direct URL download path
  blocked on this host — urllib timed out while curl worked — so the LLM passed the bytes it had
  already fetched, keeping the URL for provenance):
  - Dolphin Encounter (Just Taken Pics, CC BY 2.0) — subject.
  - Modern living room interior | Design Loft (Foto Miki Digital, PDM 1.0) — interior.
  - Glenwood Green Acres, Philadelphia (Tony Fischer Photography, CC BY 2.0) — row of houses.
  - Street Market People-12 / -10 (larry.nutt, CC BY 2.0) — two crowd layers.
- Dolphin in a living room (384x288): 2 layers (room full-canvas; dolphin crop [0.06,0.24,0.97,1.0],
  flip_x, mask auto GrabCut, scale 0.72 at [0.48,0.68]) + procedural shadow, floor reflection,
  vignette, grain, grade. Render 0.58 s; B: std 0.219, edge 0.044, colourfulness 0.122,
  heuristic_score 1.0, dolphin coverage 0.214. C: fast 7.4 s PSNR 20.98/SSIM 0.655 (128x96),
  balanced 13.8 s PSNR 27.09/SSIM 0.896, high 129.1 s PSNR 27.67/SSIM 0.902 (176x132, 3200 blobs).
- Populated house block (384x256): 3 layers (houses; crowd_far crop 0.10-0.95 x 0.18-0.46, scale
  0.62, mask auto; crowd crop full x 0.06-0.86, scale 0.95, mask auto, saliency fallback) +
  procedural haze, vignette, grain, grade. Render 0.58 s; B: std 0.265, edge 0.112,
  colourfulness 0.191, heuristic_score 1.0, coverages 0.051 / 0.174. C: fast 6.0 s PSNR 17.47/
  SSIM 0.480 (128x85), balanced 14.1 s PSNR 21.52/SSIM 0.758, high 95.3 s PSNR 21.67/SSIM 0.755
  (176x117, 3200 blobs).
- Honest limits: the dolphin is a photographed cetacean cut out (GrabCut) and pasted on a living
  room floor with a soft contact shadow and a faint floor reflection — not a physically simulated
  scene; the crowd layers are street-market photos with imperfect automatic masks (soft edges,
  partial silhouettes). Validation was via metrics and ASCII luminance maps (no direct human
  visual inspection by the agent); the blob painter reproduces the raster target, not the
  semantic content.
- Scripts: scripts/run_reference_dolphin_test.py, scripts/run_reference_block_test.py (real MCP
  stdio, 3 speeds each); reports outputs/reference_tests/{dolphin_house,house_block}/report.json.


## 2026-12 — v0.6.0: text-to-image core — continuous-field 2D renderer, generate_image, detailed face

- User direction: return to ONE objective — TEXT IN, ORIGINAL IMAGE OUT; no reference photos, no web
  image search, no compositing; CPU only; no training, no pretrained image model; the connected LLM
  writes the visual program.  Feedback: earlier 2D polygon painting looked like SVG; a 3D Blender-like
  engine is not wanted either — "2D but photorealistic" is the target.
- New default path: `zero_image.visual.field2d` — 2D *continuous fields*: 2D signed-distance shapes
  (ellipse/box/capsule/polygon/plane) → rounded bevel height profile → normals (SDF gradient) →
  directional/point/ambient lighting (Lambert + GGX, rim), key-light cast-shadow march, ambient
  occlusion from the profile, procedural micro-noise, metallic/rough environment reflection, DOF
  layers, bloom, soft-shoulder tone-map, sRGB→linear colour pipeline, grain.  Optional extras:
  `visual/sdf.py` (implicit-3D sphere tracer, kept experimental, not default) and
  `paint/procedural.py` + `paint/library.py` (sandboxed 2D colour paint programs, ~30 procedural
  systems: sky/sun/moon/stars/clouds/fog/rain/snow, ridges/peaks/water/ground/grass/rocks,
  trees/forest, city/house/castle, figure/bust/quadruped/bird/fish, boat/car/spaceship, flower, planet,
  fire, smoke, reflection).  `paint/prompt_compile.py`: deterministic keyword→scene fallback.
- `GenerationAPI` + 6 MCP tools (42 total): generate_image(prompt, width, height, quality, seed,
  scene=None, program=None, portrait=None), refine_image, get_generation, list_generations,
  export_generation, get_visual_program_guide.  Persistent `gen_<id>` with revision history.
- Face detail: `paint/anatomy.py:head_scene()` builds ~180 lit shapes (skull, brow ridge, sockets,
  eyeballs+iris+pupil+2 catchlights, lids, lashes, 16 eyebrow strands, nose bridge/tip/alae/nostrils,
  philtrum, lips + highlight + corners, cheekbones, blush, jaw, chin, nasolabial folds, ears, neck,
  collar, shoulders, hair masses + 46 strands + fringe, curly/bun/long/short/bald, beard, glasses,
  age lines, 4 lighting moods).  Exposed as generate_image(portrait={...}).
- Perf work: per-shape windowed SDF + shading, SDF-gradient normals, 3-octave noise, single key-light
  shadow pass, sRGB→linear fix (image was washed out), shadow bias against self-shadowing.
  Portrait 384x480 draft: 17 s → 2.4-3.7 s.  Sky scene 640x400 standard: 17.4 s → 2.45 s.
- Tests: tests/unit/test_generation_field.py (7 tests: field render, validation, prompt compiler,
  generation API scene/program/refine/export, sandbox blocks imports, procedural paint, portrait
  anatomy); e2e MCP suite re-run green (42 tools now: test_minimal_jsonrpc_client updated).
- Honest limits: the result is a *shaded 2D relief illustration*, not a photograph; anatomy is a
  construction system with ~180 shapes, no skin micro-geometry beyond noise, no true global
  illumination, no learned prior.  Quality depends on the LLM-authored scene/program.


## 2026-12 — v0.6.1: photographic camera pass + procedural fur fibers

- User: renders still look like "3D Blender / SVG", not natural photographs; asked for research into how
  to reach GPT-Image-level photorealism (training-free).
- Research note `docs/research/photorealism_path.md`: why the renders read CG (linear tonemap, no camera
  optics, isotropic fbm micro-texture, no indirect light) and the chosen classical techniques:
  ACES filmic tonemap, sensor pipeline (CA, flare, cos^4 vignette, grain), Kajiya-Kay-style anisotropic
  strands, shadow fill as cheap GI, fiber quilting as future texture generator.
- Implemented `zero_image.visual.photo.apply_camera_pass` gated by `post.camera` in the field renderer:
  ACES tonemap, shadow fill, local micro-contrast, radial chromatic aberration, lens flare, optical
  vignette, luminance+chroma sensor grain.
- Implemented `photo.fiber_layer` + material keys `fiber*`: vectorised strands (flow field, per-strand
  shade, sheen aligned with the key light, inherits shaded base luminance), composited inside each
  shape's coverage only. Cat portrait: 110 shapes, 640x640 standard 58.7 s via the MCP server,
  edge density 0.0278 -> 0.0578, mean luminance 0.606.
- Test: `test_camera_pass_and_fibers` passes; unit suite `test_generation_field.py` 8 passed.
- Honest limits: the camera pass changes the *finish* (contrast, optics, grain) and the fiber layer adds
  real strand texture on fur materials, but geometry is still 2D shaded relief: no learned prior, no
  true GI, no semantic detail beyond what the scene author writes. A/B metrics: cat scene luminance
  histogram before/after camera pass (std 0.129 -> 0.12 with fill 0.22, retuned to fill 0.10/mc 0.55).


## 2026-12 — v0.6.1 (suite): Efros-Freeman quilting of procedural tiles + material `tex`

- Implemented `zero_image.visual.quilting`: `procedural_tile(kind, size, seed)` for wood, marble, fabric,
  ripple, stone, bark, sand, cloud, leaf, water (value-noise fbm, analytic rings/weaves/ripples, Voronoi
  cells); `quilt(tile, out_h, out_w, patch, overlap)` implements Efros & Freeman 2001 (candidate patches
  scored by SSD over the overlap, minimum-error boundary via DP, mask paste); `texture_for` lru-caches.
- Wired into the field renderer: material keys `tex`, `tex_scale`, `tex_strength`, `tex_seed` modulate
  albedo by the quilted texture normalised by its mean (keeps hue). Test scene: wood side local contrast
  0.0326 vs plain 0.0062 (5.2x). Quilt seam energy 0.0176 vs tile 0.0179 (no visible seams).
- Bug fixed: quilt output buffer undersized at the right/bottom edge (n_x*step+patch).
- Tests: test_quilting_texture_and_material_tex; test_generation_field.py 9 passed.
- Still missing vs objective: benchmark with LLM-authored scenes for all 10 prompts (only the heuristic
  floor and the cat/portrait references exist), and global illumination.


## 2026-12 — v0.6.1 (suite 2): field_library building blocks + LLM-authored 10-prompt benchmark

- `zero_image.visual.field_library`: pure-dict builders for field scenes (mountains, sea, boat, forest,
  city_night, castle, sports_car, spaceship, library_interior, underwater_reef, anime_bust, dog_bust,
  skies/lights/camera_post, compose). Injected into the scene-program sandbox namespace as `fl`
  (in `program.execute_program`). Moved to `visual/` because importing `zero_image.paint` pulls torch
  and made the sandbox program time out (36 s import).
- Bug fixed: `city_night` produced >220 shapes (limit) at count=20 -> window grid thinned, count 14, 119 shapes.
- `scripts/run_generation_benchmark_llm.py`: all 10 acceptance prompts succeed with LLM-authored programs:
  portrait 187 shapes / 6.7 s; dog in forest 89 / 28.9 s; boat sunset 23 / 19.8 s; city night 119 / 4.4 s;
  sports car 11 / 4.1 s; library 76 / 3.8 s; castle 19 / 7.5 s; anime 18 / 3.3 s; spaceship 7 / 3.8 s;
  underwater 38 / 8.0 s (draft 384x384). Edge density 0.085-0.221 vs heuristic floor 0.029-0.035.
- Honest: structurally identifiable, still shaded 2D relief with photographic finish, not photographs.
- Tests: test_field_library_sandbox_fl; test_generation_field.py 10 passed.

- Multi-scale fur: two fiber passes per shape (undercoat: full fiber_length, density*0.55; guard hairs: 0.45*length, density*1.1, thinner) — tests 10 passed.


## 2026-12 — v0.6.1 (suite 3): tuning pass from the benchmark

- Portrait: `anatomy.py` post now enables the camera pass (exposure 1.22, fill 0.14, optical vignette 0.30,
  grain 0.016): edge density 0.0295 -> 0.172, mean luminance 0.176 -> 0.190.
- Interior: exposure 1.45 + point lamp 2.6 / directional 1.6: mean luminance 0.145 -> 0.230.
- sports_car 11 -> 23 shapes (spoiler, skirt, roof highlight, 8 spokes, contact shadow); spaceship
  7 -> 32 shapes (5 cockpit lights, 4 panel lines, wing strut, planet terminator, 14 stars).
- Re-ran the LLM benchmark: 10/10 ok, 5.0-17.6 s draft 384x384; docs/benchmarks updated.


## 2026-12 — v0.6.1 (suite 4): camera pass A/B + e2e MCP suite

- `scripts/ab_camera_pass.py`: camera off/on on boat_sunset and castle (draft 256x256). Measured:
  p05 shadow floor 0.0235 -> 0.0379 (castle, +61 %), p95 0.587 -> 0.597; mean +0.02; global edge density
  0.058 -> 0.043 / 0.108 -> 0.096 (fill + ACES toe smooth large gradients; local grain not captured by
  the coarse metric). Report: docs/benchmarks/ab_camera_pass_v061.md.
- e2e MCP suite `tests/e2e/test_minimal_jsonrpc_client.py` re-run: 1 passed (41 s) with all v0.6.1 changes.


## 2026-12 — v0.6.1 (suite 5): richer anime_bust / dog_bust builders

- anime_bust 18 -> 35 shapes (eyebrows, blush, 5 fringe strands, 6 side locks, hair highlight, neck shadow).
- dog_bust 17 -> 31 shapes (6 whiskers, brows, cheek fur strokes, tongue, collar, tag).
- Tests test_generation_field.py 10 passed.

- boat builder enriched (6 -> 16 shapes: stripe, portholes, rods, flag, wake). Tests 10 passed.

- Full unit validation after all v0.6.1 changes: test_generation_field + test_visual_engine + test_paint = 55 passed (74 s); e2e MCP 1 passed.


## 2026-12 — v0.6.2: physics-leaning realism layers

- Web research (Chaos photorealism intro; CG World guide; Deep Image Prior CVPR 2018) -> honest conclusion:
  no training-free method produces arbitrary photographs at diffusion-model level; the viable path is
  physics-leaning shading + LLM-authored detail. Note updated in docs/research/photorealism_path.md.
- Implemented bump mapping from quilted textures (normal tilt by luminance gradient): gradient 0.0256 ->
  0.0406 on a wood probe.
- Implemented subsurface wrap (`sss`): warm terminator scatter; mean 0.367 -> 0.383, p95 0.597 -> 0.642.
- Implemented scene z-buffer + camera DOF (`camera.dof`, `camera.focus`) and light bleed (`camera.bleed`):
  background gradient 0.040 -> 0.0285 with DOF; dark-room mean 0.0103 -> 0.0146 with bleed.
- Bug fixed during work: sss_extra broadcasting (3,) * (H,W) -> (H,W,3).
- Tests: test_bump_sss_dof_bleed; test_generation_field.py 11 passed.
