# ZERO-IMAGE — Benchmarks & Evaluation

All numbers below were measured on the development machine. Nothing is estimated unless
labelled as an estimate.

## 1. Hardware (measured)

| Item | Value |
|---|---|
| CPU | Intel Pentium Silver N6000, 2 physical cores / 4 threads, 1.10 GHz, SSE4.2 only (no AVX) |
| RAM | 8.4 GB (≈1 GB free during experiments) |
| GPU | Intel UHD integrated, no CUDA |
| Disk | 256 GB NVMe, 7.6 GB free |
| Software | Python 3.14.10, PyTorch 2.16.0+cpu |

## 2. Micro-benchmarks (4 threads, fp32)

| Operation | Time | Notes |
|---|---|---|
| 512³ matmul | 16.5 ms | 16.2 GFLOPS |
| 1024³ matmul | 98.3 ms | 21.8 GFLOPS |
| bf16 512³ matmul | 1128 ms | emulated → unusable |
| SDPA self-attention b8·h4·seq64·d32 | 4.9 ms | |
| SDPA self-attention b8·h4·seq256·d32 | 66.4 ms | |
| Conv2d 32→32 3×3 64×64 b8 | 2631 ms | → CNN excluded |
| Conv2d same via unfold+matmul b8 | 230 ms | 11× faster |

### Differentiable Gaussian rasteriser (our implementation)

| Render | Splats | Points evaluated | forward | forward+backward |
|---|---|---|---|---|
| 64×64 | 512 | 0.32 M | 124 ms | 174 ms |
| 64×64 | 2048 | 1.28 M | 205 ms | 434 ms |
| 64×64 | 8192 | 5.14 M | 793 ms | 1903 ms |
| 256×256 | 512 | 4.07 M | 733 ms | 1441 ms |
| 256×256 | 2048 | 16.49 M | 3354 ms | 6203 ms |

(These were measured with the coarse buckets; finer buckets were adopted afterwards.)

## 3. Mode A — reference-guided reconstruction

Target: NASA public-domain portrait (`jsc2025e078605_alt`), 256×256, random initialisation
600 primitives → 2 500 primitives, 160 steps, sparse Adam, coarse→crop schedule.

| Metric | Value |
|---|---|
| Steps | 160 |
| Final primitives | 2 500 |
| PSNR vs target | **18.29 dB** |
| SSIM vs target | **0.566** |
| L1 | 0.079 |
| Wall time | 109.7 s (0.69 s/step) |

Rasteriser gradients were verified by finite differences (max relative error < 4 % on
well-conditioned parameters).

## 4. Training runs (from random initialisation)

### Gaussian-splat autoencoder (COCO val2017 subset, 5 000 images, 64×64)

- Model: patch splat codec (8×8 patch → 32-d latent → 4 splats) + global decode; 0.031 M params.
- Stage 1: local patch codec; Stage 2: global fine-tune through the full rasteriser.
- Checkpointed every 200 steps, resumable, validation grids saved.

| Step | Mode | Train L1 | Validation PSNR | Validation SSIM |
|---|---|---|---|---|
| 200 | patch | ~0.10 | 16.21 dB | 0.427 |
| 400 | patch | ~0.09 | 16.17 dB | 0.430 |
| 600 | patch | ~0.10 | 16.15 dB | 0.431 |
| 800 | global fine-tune | 0.081 | **18.67 dB** | **0.563** |

Training was stopped at checkpoint 800 (CPU budget). Checkpoint: `experiments/ae/ae.pt`.

### Latent diffusion (text encoder + latent DiT)

- Model: text encoder 0.48 M params + latent DiT 1.73 M params; latent 64 tokens × 32 dims.
- 450 steps, batch 8, lr 3e-4, cosine DDPM schedule, classifier-free dropout 0.1, EMA.
- Training MSE loss: 1.31 → 0.095 (last batches); 412 s wall time (0.92 s/step).
- Checkpoint: `experiments/ae/diffusion.pt` (step 450), tokenizer: `experiments/ae/tokenizer.json`.
- Sampling (DDIM 30 steps, guidance 1.5): 1.0–1.4 s; decode + rasterise: 20–35 ms.

**Measured diagnostic (important):** sampled latents vary with seed and prompt
(mean |Δz| ≈ 2.0 between prompts, ≈ 2.2 between seeds; latent std ≈ 1.7), but the 450-step
denoiser has not learned the data manifold: samples are close to noise and the text
conditioning is weak (cosine similarity between the conditioning vectors of two different
prompts ≈ 0.974). The text-to-image model is therefore **undertrained**: it produces
coarse, varied raster textures but does **not** yet follow prompt semantics.

## 5. Text-to-image generation — required prompt set

Images: `assets/examples/required_prompts_sheet.png` (2×5 comparison sheet), individual
assets under `outputs/required_prompts/images/`. Settings: 256×256, quality `fast`, seed 0,
DDIM 30, guidance 1.5. (One 512×512 `fast` generation was also measured: 66 s total, 64 s
refinement, 1 430 splats, PSNR 26.67 / SSIM 0.961 vs the upscaled coarse image.)

**Qualitative evaluation (honest):**

| Criterion | Finding |
|---|---|
| Raster images produced | yes — PNG 256×256, 8-bit RGB, varied colour content |
| Composition follows the prompt | **no / very weak** — the 10 outputs are nearly identical in global statistics (mean RGB ≈ (122,111,89), std ≈ 50.3, pairwise mean abs diff ≈ 1–2/255) |
| Recognisable objects | **no** — coarse abstract textures; faces, dogs, castles, etc. are not recognisable |
| Convincing textures | no — low edge density (0.002–0.004), smooth splat gradients |
| Coherent lighting | not applicable at this stage |
| Fine details | none beyond splat refinement sharpening of the coarse image |
| Still resembles a vector illustration | no — it is a learned raster/splat field, but it is abstract |

**Conclusion:** software implementation ✅, training infrastructure ✅, small-scale training ✅,
end-to-end text→raster generation ✅, semantic prompt adherence / photorealistic quality ❌
(undertrained model: 450 diffusion steps on 5 000 images at 64×64, CPU-only).

| # | Prompt | Status | Time | Splats | Refinement fidelity |
|---|---|---|---|---|---|
| 01_portrait | A photorealistic human portrait of a woman with natu | succeeded | 24.88 s | 1430 | PSNR vs upscale 26.21 / SSIM 0.9431 |
| 02_dog | A realistic dog standing in a green natural environm | succeeded | 33.67 s | 1430 | PSNR vs upscale 26.23 / SSIM 0.943 |
| 03_mountain | A cinematic mountain landscape at sunset with a lake | succeeded | 41.17 s | 1430 | PSNR vs upscale 26.19 / SSIM 0.9425 |
| 04_castle | A detailed medieval castle on a hill under a stormy  | succeeded | 45.59 s | 1430 | PSNR vs upscale 26.36 / SSIM 0.9434 |
| 05_city | A realistic futuristic city at night with neon light | succeeded | 54.85 s | 1430 | PSNR vs upscale 26.26 / SSIM 0.9435 |
| 06_watch | A product photograph of a metallic wristwatch on a d | succeeded | 50.56 s | 1430 | PSNR vs upscale 26.2 / SSIM 0.9427 |
| 07_spaceship | A detailed science-fiction spaceship flying near a p | succeeded | 49.93 s | 1430 | PSNR vs upscale 26.28 / SSIM 0.9429 |
| 08_forest_rain | A realistic forest during rainfall, mist and wet lea | succeeded | 43.3 s | 1430 | PSNR vs upscale 26.2 / SSIM 0.9424 |
| 09_anime | An anime character portrait with colorful hair and b | succeeded | 33.31 s | 1430 | PSNR vs upscale 26.13 / SSIM 0.9418 |
| 10_interior | A complex interior architectural scene, a grand libr | succeeded | 25.02 s | 1430 | PSNR vs upscale 26.13 / SSIM 0.9421 |

## 6. Honest interpretation

- The engine is a real, end-to-end learned text-to-image system (no reference image at
  inference, no pretrained weights, no external API).
- On this CPU-only machine, with 5 000 training images at 64×64 and ~1 000–1 500 training
  steps, the learned model only captures coarse colour/layout statistics. Refinement sharpens
  and textures the coarse image but cannot invent missing semantics.
- Photorealism is **not** achieved and is not claimed. See
  `docs/research/ARCHITECTURE_DECISION.md` §5 (Q6, Q8) for the compute/data needed.

---

## 7. v0.3 — Visual construction engine (primary path)

Measured on the same machine (Pentium Silver N6000, 2 cores / 4 threads, 8 GB RAM, CPU only,
Python 3.14.10, numpy + Pillow). All renders go through the real MCP server (stdio client).

### 7.1 Renderer timings

| Scene | Resolution | Objects | Triangles | Shadow map | Render time |
|---|---|---|---|---|---|
| smoke: plane + sphere + box | 480×270 | 3 | 1 230 | 512 | 1.1 s (first run 2.3 s incl. warm-up) |
| fishing boat + ocean (120×120 water grid) | 640×360 | 61 | 33 780 | 768 | 8.6–12.4 s |
| fishing boat + ocean | 768×432 | 61 | 33 780 | 768 | 11.5–12.2 s |
| `refine_render(high)` = 2× SSAA → Lanczos | 768×432 → 1536×864 | 61 | 33 780 | 1536 | 50.5 s |

Stage breakdown at 768×432 (33 780 triangles): build geometry 0.10 s, G-buffer 5.21 s,
shadow map 0.63 s, surface shading 0.90 s, reflection pass (384×216) 1.39 s, water shading 0.84 s,
post-processing 1.24 s, diagnostics 0.24 s. The water grid (28 800 triangles) dominates the
G-buffer pass.

### 7.2 Acceptance loop — fishing boat at sunset (MCP, stdio)

Script: `scripts/run_boat_acceptance.py`; report: `outputs/acceptance/fishing_boat/report.json`.

| Step (MCP tool) | Time | Result |
|---|---|---|
| `run_scene_program` (LLM-written 200-line scene program, `render=true`, 768×432) | 12.8 s | scene `scene_9c7894cf23`, render `render_c931349125`, 61 objects, 33 780 triangles |
| `inspect_render` | < 0.1 s | PNG + diagnostics (mean luminance 0.494, 6+ visibility warnings for back-side / submerged parts) |
| `modify_scene` (water, exposure/ambient, grade) + `render_scene` | 12.6 s | render `render_7a4e578b56` |
| `refine_render` (`quality="high"`, 2× supersampling) | 51.0 s | `refined_8a74915146`, PSNR vs original 30.01 dB, edge density 0.0488 → 0.0322 (anti-aliased) |
| `export_image` (JPEG, both renders) | < 0.1 s | files written |
| **Total** | **76.7 s** | 3 renders stored |

Diagnostics of the first render: mean luminance 0.494, std 0.236, edge density 0.0955, mean
saturation 0.463, clipped highlights 7.3 % (sun disc + sky), background (sky) 40.9 %, water 47.6 %.
After modification: mean luminance 0.504, std 0.244, edge density 0.0975, water 47.7 %.

Scene content: lofted hull from 18 cross-sections (with transom and bow caps), deck, gunwales,
keel, stem post, 16 railing stanchions + 2 handrails, wheelhouse with 3 windows, door, roof rack,
exhaust, antenna and lamp, mast + band + boom + 4 rigging lines, 3 crates, 2 barrels, winch drum,
net pile, life ring, 3 fenders, 3 fishing rods with lines into the water; 13 materials (wood,
planks, painted cabin, glass, metal, rope, fabric, buoy, emissive lamp); 3 lights (warm sunset
key with shadows, cool sky fill, cabin point light); procedural sunset sky with sun disc and
clouds; displaced ocean (120×120, 5 wave trains) with planar reflection, Fresnel, foam and sun
glints; ACES + bloom + grade.

### 7.3 Sandbox tests

| Program | Result |
|---|---|
| valid loft-building program with `print` | executed in ~0.55 s (subprocess), scene returned, printed output captured |
| `import os`, `from os import system`, `open(...)`, `eval(...)`, `getattr(...)`, `().__class__`, `math.__dict__`, `object()` | rejected by AST checks in < 0.01 s |
| `while True: pass` | killed at timeout (3.0 s in the test) |
| `float('nan')`, non-string keys, missing `scene` | rejected with explicit message |

### 7.4 Honest interpretation

* The engine now produces structured, lit, material-shaded 3D raster images from LLM-authored
  scenes through MCP, in ~12 s per 768×432 frame on a CPU-only machine.
* It is a rasteriser with approximations (no path tracing / global illumination, procedural
  textures, planar water reflection), so it reads as a stylised 3D render rather than a photograph.
  Photorealism is **not** claimed.
* Visual quality depends on the scene written by the connected LLM; the engine itself contains no
  boat-specific or subject-specific code.
* The preserved Gaussian-Latent Diffusion stack (§3–§6) remains undertrained and is not used by
  the default workflow.

### 7.5 Generalisation example — castle on a hill at dusk

`examples/scene_programs/castle_on_hill.py`: heightfield hill (56×56 samples, analytic Gaussian
hill + ridge + bumps), stone keep, 4 curtain walls, 48 merlons, 4 cylindrical towers with conical
roofs and bands, gate arch/door/lamp, 12 emissive keep windows, flag pole + banner, 16 trees
(trunk + cone crown), 10 rocks, reflective lake (96×96), cloudy dusk sky; 126 objects, 30 340
triangles. Render 640×360: 15.1 s; 768×432: 15.8 s. Diagnostics at 640×360: mean luminance 0.481,
std 0.138, edge density 0.0805, saturation 0.250, water fraction 21.2 %, sky 39.1 %.
Mean sRGB: terrain (124,114,73) olive, sunlit wall (222,177,120), keep (189,143,96), brick roof
(152,77,62), tower (130,93,83), water (113,85,79), sky (192,137,107). Example image:
`assets/examples/castle_on_hill_sunset.png`.

### 7.6 Second, independent MCP client

`scripts/minimal_mcp_client.py` speaks raw newline-delimited JSON-RPC 2.0 over stdio without the
MCP SDK: `initialize` -> `notifications/initialized` -> `tools/list` (25 tools) ->
`tools/call` `get_engine_status`, `build_scene`, `render_scene`. Result: content types
`['text', 'image']`, `image/png` block (41 216 base64 chars for a 160x120 render), diagnostics
mean luminance 0.5245. Also run as `tests/e2e/test_minimal_jsonrpc_client.py` (4 e2e tests pass).


### 7.7 Final generation tests (v0.3.1) — apple and readable sentence, through MCP

Script: `scripts/run_generation_tests.py` (official MCP SDK client over stdio); report:
`docs/benchmarks/final_generation_tests_report.json`.

| Test | Program | Base render | `refine_render(high)` 2× SSAA | PSNR vs original | Edge density |
|---|---|---|---|---|---|
| Apple | `examples/scene_programs/apple.py` (5 objects, 3 502 triangles) | 768×768 in 9.7 s | 1536×1536 → 768×768 in 39.2 s | 36.74 dB | 0.0248 → 0.0124 |
| Sentence | `examples/scene_programs/quote_text.py` (2 objects, 258 triangles) | 1280×640 in 7.5 s | 2560×1280 → 1280×640 in 47.8 s | 33.14 dB | 0.0227 → 0.0170 |

Apple diagnostics (base render): mean luminance 0.252, std 0.168, clipped 4.3 %, no warnings.
Per-material mean sRGB: apple (213,64,23) red-orange with mottle, leaf (98,201,53) green,
stem (114,60,31) brown, table (131,52,11), sky (52,26,13); apple luminance p5/50/95 = 0.12/0.34/0.68.
Refined image: apple (241,84,33), leaf (81,174,40), clip 4.1 %.

Sentence diagnostics: mean luminance 0.094, std 0.196, clipped 0.7 %, background 95.7 %, no warnings.
Line 1 "UNE IMAGE" 9 631 px (rows 148–237), line 2 "VAUT MILLE MOTS" 13 039 px (rows 271–359).
Readability was verified internally by block-mean ASCII of the rendered luminance (glyph by glyph),
which also caught a mirrored-render bug before the final run. Images:
`assets/examples/final_test_apple.png`, `assets/examples/final_test_quote_text.png`.


---

## 8. v0.4 — Gradient-descent blob painter (primary path: LLM instructions -> blobs, no photo)

Method: clean-room re-implementation of the `gradient-descent-for-a-face` loop (random Gaussian
blobs from noise, differentiable rasteriser, sparse Adam, coarse-to-fine, random crops,
error-driven densification). Input = 2D canvas program written by the LLM (no photo); output =
blob painting. Driven through the real MCP server (`scripts/run_blob_paint_tests.py`).

| Test (canvas program) | Target | Steps | Blobs | Time (CPU) | PSNR vs target | SSIM | Loss first -> last |
|---|---|---|---|---|---|---|---|
| `examples/canvas_programs/apple_2d.py` | 160x160 | 240 | 300 -> 3 000 | 101.6 s | 30.24 dB | 0.855 | 0.382 -> 0.044 |
| `examples/canvas_programs/sunset_mountains.py` | 192x128 | 220 | 300 -> 2 800 | 87.4 s | 28.07 dB | 0.887 | 0.279 -> 0.020 |
| `examples/canvas_programs/portrait_face.py` | 176x220 | 240 | 300 -> 3 200 | 116.0 s | 29.46 dB | 0.894 | 0.273 -> 0.030 |

* `generate_blobs` returned JSON + 3 image content blocks (blob painting, filmstrip, target).
* Filmstrips: step 0 (300 random blobs = noise), 1, 12, 36, 72, 120 (1 405 blobs), 168 (2 105),
  204 (2 805), 240 (3 000) for the apple.
* Earlier sanity run: 128x128, 200 steps, 300 -> 2 500 blobs, 35.6 s, PSNR 47.89, SSIM 0.996.
* Artefacts: `assets/examples/blob_apple_{target,painting,filmstrip}.png`,
  `assets/examples/blob_sunset_{target,painting,filmstrip}.png`,
  `assets/examples/blob_face_{target,painting,filmstrip}.png`,
  `docs/benchmarks/blob_painting_*_report.json`.
* Canvas rasterisation (2D layers, 14-17 layers, 160-192 px): < 0.1 s.
* CPU budget observed: ~0.4 s/step at 160 px with ~2 000 blobs. The upstream demo (50 400 blobs,
  3 540 steps, 1200 px) requires GPU-class hardware; the same code path scales with the
  `steps`, `n_initial`, `n_max` parameters.


---

## 9. v0.5 — Retrieval-guided visual synthesis (LLM-supplied references -> fusion -> blob painting)

Real CC BY 2.0 references found by the LLM (Openverse/Flickr), supplied via `add_reference` with
provenance; composition, target rendering, blob painting and evaluation driven through the real MCP
server (stdio). Reports with attribution: `docs/benchmarks/reference_test_boat_report.json`,
`docs/benchmarks/reference_test_portrait_report.json`. Images (local, git-ignored):
`outputs/reference_tests/{boat,portrait}/`.

### 9.1 Fishing boat at sunset — 4 references

References: *Fishing Boat - 'Sea Quest'* (Dave Hamster, CC BY 2.0); *casablanca-Ocean waves and
fishing boys* (ustung, CC BY 2.0); *Sunset, sky clouds.* (wwward0, CC BY 2.0); *Wood Planks texture*
(Mary Vican, CC BY 2.0).

| Stage | Measure | Value |
|---|---|---|
| A references | resolution / sharpness / texture scores (0-1) | boat 0.85 / 0.95 / 0.43; ocean 0.82 / 0.87 / 0.66; sky 0.85 / 0.86 / 0.69; wood 0.85 / 1.00 / 1.00; all licences known |
| B composition | 384x216, 4 layers (sky, ocean multiband, boat GrabCut 2.7 % coverage, wood pier 3.5 %), haze/glow/reflection/vignette/grain/grade | render 1.01 s; std luminance 0.178, edge density 0.0525, colourfulness 0.188, heuristic 1.0 |
| C fast | 128x72, 80 steps, 900 blobs | 13.35 s, PSNR 21.59 dB, SSIM 0.608 |
| C balanced | 128x72, 140 steps, 1 500 blobs | 47.47 s, PSNR 26.97 dB, SSIM 0.877 |

### 9.2 Portrait — 1 reference

Reference: *Smiling portrait* (Capture The Uncapturable, CC BY 2.0; monochrome photo).

| Stage | Measure | Value |
|---|---|---|
| A reference | resolution / sharpness / texture | 0.85 / 0.70 / 0.57; licence known |
| B composition | 320x400, soft-edged photo medallion (51.8 % coverage) over studio gradient + glow/vignette/grain/grade | render 0.61 s; std luminance 0.230, edge 0.0384, colourfulness 0.038 (monochrome source, colour_ok=false), heuristic 0.75 |
| C fast | 102x128, 80 steps, 900 blobs | 16.81 s, PSNR 22.16 dB, SSIM 0.717 |
| C balanced | 102x128, 140 steps, 1 500 blobs | 51.51 s, PSNR 30.37 dB, SSIM 0.939 |

### 9.3 Speed measurements (dev CPU)

| Operation | Time |
|---|---|
| reference analysis (256 px, GrabCut 3 iters) | 1.1-1.9 s |
| composition render (384x216, 4 layers + 6 procedural steps) | 0.9-1.0 s |
| blob painter fast (128 px, 80 steps, 900 blobs) | 7.7-16.8 s (depends on aspect) |
| blob painter balanced (128 px, 140 steps, 1 500 blobs) | 17.9-51.5 s |
| image search | performed by the LLM, not counted |

### 9.4 Honest interpretation

* Stage C is fidelity only: the blobs reproduce the target; it does not validate the composition.
* GrabCut masks are imperfect (the boat occupies only 2.7 % of the canvas; the first portrait
  attempt kept a partial face -> switched to a soft-edged medallion of the whole photo).
* B metrics are heuristics; the target and paintings still require visual inspection.
* No learned depth/view morphing; fusion is 2D and cannot invent unseen geometry.

## 10. v0.5.1 — Two requested images (dolphin in a house, populated house block)

Both were produced end-to-end through the real MCP server (stdio): `add_reference` (base64 bytes +
provenance) → `analyze_reference` → `create_composition` → `render_composition` →
`evaluate_composition` → `paint_blobs` (fast, balanced, high). Reports are in
`outputs/reference_tests/{dolphin_house,house_block}/report.json` (targets, paintings, filmstrips).

### 10.1 Dolphin in a living room (384x288)

| Stage | Measure | Value |
|---|---|---|
| A references | Dolphin Encounter (Just Taken Pics, CC BY 2.0); Modern living room interior (Foto Miki Digital, PDM 1.0) | analysis 0.5 s each; GrabCut mask coverage 0.33 / 0.14 |
| B composition | room full-canvas + dolphin (crop 0.06-0.97 × 0.24-1.0, flip_x, mask auto, scale 0.72, centre [0.48, 0.68]) + shadow / floor reflection / vignette / grain / grade | render 0.58 s; std luminance 0.219, edge 0.0439, colourfulness 0.122, heuristic 1.0, dolphin coverage 0.214 |
| C fast | 128x96, 80 steps, 900 blobs | 7.4 s, PSNR 20.98 dB, SSIM 0.655 |
| C balanced | 128x96, 140 steps, 1 500 blobs | 13.8 s, PSNR 27.09 dB, SSIM 0.896 |
| C high | 176x132, 240 steps, 3 200 blobs | 129.1 s, PSNR 27.67 dB, SSIM 0.902 |

### 10.2 Populated house block (384x256)

| Stage | Measure | Value |
|---|---|---|
| A references | Glenwood Green Acres, Philadelphia (Tony Fischer Photography, CC BY 2.0); Street Market People-12 / -10 (larry.nutt, CC BY 2.0) | analysis 0.5-1.2 s; mask methods grabcut/saliency, coverage 0.058 / 0.300 / 0.065 |
| B composition | houses full-canvas + crowd_far (crop 0.10-0.95 × 0.18-0.46, scale 0.62, mask auto) + crowd (crop 0.0-1.0 × 0.06-0.86, scale 0.95, mask auto) + haze / vignette / grain / grade | render 0.58 s; std luminance 0.265, edge 0.112, colourfulness 0.191, heuristic 1.0, coverages 0.051 / 0.174 |
| C fast | 128x85, 80 steps, 900 blobs | 6.0 s, PSNR 17.47 dB, SSIM 0.480 |
| C balanced | 128x85, 140 steps, 1 500 blobs | 14.1 s, PSNR 21.52 dB, SSIM 0.758 |
| C high | 176x117, 240 steps, 3 200 blobs | 95.3 s, PSNR 21.67 dB, SSIM 0.755 |

### 10.3 Honest interpretation

* The dolphin is a photographed animal cut out with GrabCut, pasted on a living-room floor with a
  soft contact shadow and a faint floor reflection; it is photo-composition, not a physically
  simulated 3D scene.
* The crowd layers come from street-market photographs; the automatic masks are approximate
  (soft edges, partial silhouettes), and the two layers are scaled copies of small groups.
* Validation used metrics and ASCII luminance maps only; the agent did not inspect the PNGs
  visually.
* Stage C remains fidelity to the raster target; it does not certify semantic correctness.
