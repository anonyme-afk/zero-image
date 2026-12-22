# ZERO-IMAGE — Architecture Decision (v2, after the engine rebuild mandate)

**Status:** Accepted — supersedes `ARCHITECTURE_RESEARCH.md` (v1, procedural backbone) for the
generation engine.
**Date:** 2026-12
**Scope:** How ZERO-IMAGE invents a raster image from a text prompt with no reference image,
on the development machine, without pretrained generators and without external services.

---

## 0. Executive summary

* The v1 engine (seeded procedural drawing) was audited and **rejected**: it produced vector
  illustrations, not learned raster generation. Its code is retired from the primary pipeline.
* The reference repository `sirioberati/gradient-descent-for-a-face`
  (commit `ccabd0b863f5bec6edac05ef5138ea285cc0c90f`, 2026-11-11, **no licence → clean-room only**)
  was cloned, studied and its methods re-implemented from scratch: differentiable 2D Gaussian
  rasteriser, sparse Adam, coarse-to-fine schedule, random-crop optimisation, error-driven
  densification, snapshots/resume.
* **Selected architecture: Gaussian-Latent Diffusion (GLD).**
  1. A **Gaussian-splat autoencoder** (patch-transformer encoder + structured splat decoder)
     is trained end-to-end through our differentiable rasteriser. It learns to represent real
     images as optimisable Gaussian primitives in a compact 8×8 latent grid.
  2. A **text-conditioned latent diffusion transformer** is trained from random initialisation
     on `(caption → latent grid)` pairs from a licensed image-text dataset, with a text encoder
     also trained from scratch.
  3. **Generation**: prompt → text encoder → DDIM sampling of a latent grid → splat decoder →
     **our differentiable rasteriser** renders the primitives → **splat refinement** (multi-scale
     Adam, densification, crop-based optimisation, detail objectives) produces the final
     high-resolution raster image.
* The pixel-space conditional DiT (candidate 4) is kept as a **drop-in fallback/ablation**
  because it feeds the same refinement stage through the same interface.
* Honest status: on this machine (CPU-only, 2 physical cores, ~1 GB free RAM) the neural
  stages can only be trained at small scale. The document states what that implies for
  achievable quality (section 7–8) instead of over-claiming.

---

## 1. Hardware audit (measured)

| Item | Measured value |
|---|---|
| CPU | Intel Pentium Silver N6000 (Jasper Lake, Tremont), family 6 model 156 |
| Cores / threads | **2 physical cores / 4 logical threads** (`/proc/cpuinfo`: `cpu cores: 2`, `siblings: 4`) |
| Clock | 1.10 GHz base (reported max 1114 MHz), no turbo observed |
| SIMD | SSE4.2 only — **no AVX, no AVX2, no AVX-512** (flags list checked) |
| Caches | L2 6 MB (reported), L3 4 MB |
| RAM | 8.4 GB total (2×4 GB LPDDR4X-4267), **~1.0 GB available** during the audit |
| GPU | Intel UHD Graphics (integrated), 1 GB shared, **no CUDA, no DirectML EP** |
| Storage | Samsung PM991a NVMe 256 GB, **7.6 GB free** (97 % used) |
| OS | Windows 11 Pro Education 10.0.26300 |
| Python / torch | CPython 3.14.10, PyTorch 2.16.0+cpu (MKL-DNN available), no CUDA, no MPS |
| ONNX Runtime | 1.32.0, providers: AzureExecutionProvider, CPUExecutionProvider only |

### 1.1 Measured compute (4 threads, fp32)

| Operation | Time | Throughput |
|---|---|---|
| 256³ matmul | 2.6 ms | 13.1 GFLOPS |
| 512³ matmul | 16.5 ms | 16.2 GFLOPS |
| 1024³ matmul | 98.3 ms | 21.8 GFLOPS |
| 512³ bfloat16 matmul | 1128 ms | 0.2 GFLOPS (emulated → **do not use bf16**) |
| Batched matmul (8,64,128)×(8,128,64) | 1.1 ms | — |
| SDPA self-attention, b8·h4·seq64·d32 | 4.9 ms fwd | — |
| SDPA self-attention, b8·h4·seq256·d32 | 66.4 ms fwd | quadratic cost |
| Conv2d 32→32, 3×3, 64×64, batch 8 | **2631 ms** | ≈ 0.09 GFLOPS |
| same, batch 1 | 333 ms | — |
| same via unfold+matmul, batch 8 | 230 ms | 11× faster than nn.Conv2d |

**Conclusions drawn from the measurements**

* PyTorch `Conv2d` is pathologically slow on this CPU (no AVX, oneDNN fallback). **CNN/UNet
  architectures are excluded**; the neural architectures must be built from linear layers,
  matmuls and attention over ≤64 tokens.
* `bfloat16` is emulated (500× slower). fp32 only.
* Matmul at 16–22 GFLOPS is the usable budget. A transformer over 64 tokens is affordable
  (ms per layer); 256 tokens is 13× more expensive per attention call.
* RAM is the tightest resource (~1 GB available): batch sizes, latent sizes and datasets must
  stay small; checkpoints must be written incrementally.

### 1.2 Measured differentiable Gaussian rasteriser (our clean-room implementation)

`src/zero_image/engine/rasterizer.py` — bucketed local-patch scatter (`index_add`), fp32:

| Render size | Splats N | points evaluated | forward | forward+backward |
|---|---|---|---|---|
| 64×64 | 512 | 0.32 M | 124 ms | 174 ms |
| 64×64 | 2048 | 1.28 M | 205 ms | 434 ms |
| 64×64 | 8192 | 5.14 M | 793 ms | 1903 ms |
| 256×256 | 512 | 4.07 M | 733 ms | 1441 ms |
| 256×256 | 2048 | 16.49 M | 3354 ms | 6203 ms |
| 512×512 | 2048 | — | > 30 s (timeout) | — |

**Conclusions**

* Training a splat decoder through the rasteriser at 64×64 with N≈256–512 splats costs
  ≈ 0.15–0.25 s per image → batch 16 ≈ 2.5–4 s/step.
* High-resolution (512×512) full-frame optimisation with thousands of splats is impossible on
  this CPU. The refinement stage **must** use random-crop optimisation (render only a
  96–192 px window; only splats overlapping the window are evaluated), exactly the mechanism
  studied in the reference repo. Then each step costs ≈ 0.2–1 s.

---

## 2. Upstream study (reference repository)

* URL: https://github.com/sirioberati/gradient-descent-for-a-face
* Commit: `ccabd0b863f5bec6edac05ef5138ea285cc0c90f` (2026-11-11), branch `main`, depth 1.
* **Licence: none declared** (`license: null`, no LICENSE file) → all rights reserved by
  default. No source code was copied, adapted or redistributed. Only the publicly described
  mathematical ideas were studied and re-implemented clean-room.
* Files studied: `train_v2/train.py` (13.9 KB), `BRIEF.md`, `README.md`, `requirements.txt`,
  `train_v2/meta.json` (result metadata: 7000 steps, 100k blobs target, PSNR reported in meta).

### 2.1 Techniques identified in `train_v2/train.py`

1. **Primitive parameterisation**: `pos∈[0,1]²`, `log_scale∈R²` (σ in units of render width),
   `rot∈[0,π)`, colour logits → sigmoid, amplitude logit → `AMP_MAX·sigmoid` (AMP_MAX=3).
   Parameter clamps: σ ∈ [log 0.00025, log 0.05], pos ∈ [-0.2, 1.2].
2. **Bucketed patch rasteriser**: splats bucketed by screen size (2→12 px, 5.3→32, 16→96,
   ≥16→192 patch); local offsets grid around each splat centre; weight
   `amp·exp(-½(A dx²+2B dx dy+C dy²))`; accumulation into `(h·w, 4)` via `index_add`
   (colour-weighted + weight); composition
   `cov = 1-exp(-Σw)`, `out = bg(1-cov) + (Σw·rgb/Σw)·cov`; chunking to bound memory.
3. **Loss**: L1 at low resolution; `0.8·L1 + 0.2·(1−SSIM)` for W ≥ 320 with an 11×11 Gaussian
   window (σ=1.5) per channel.
4. **Coarse-to-fine schedule** (7 000 steps): 160 px whole image (0–7 %), 320 px whole
   (7–17 %), 640 px random 288 px crops (17–36 %), 1200 px random 352 px crops (rest).
   Crop window biased (62 %) toward a face box for their portrait task.
5. **Sparse Adam**: per-blob step counter; only blobs in the current view are updated;
   per-parameter learning rates (pos 0.004 scaled by 160/W, scales/rot 0.02, colour/amp 0.03);
   lr decay in the second half (0.2^((f-0.5)/0.5)).
6. **Error-driven densification**: piecewise-linear target blob count (1 500 → 3 500 → 9 000 →
   30 % → 100 % of 100 000); new blobs sampled multinomially from `|error|^1.5` in the current
   view; initialised at the error pixel with the current image colour, σ=1.2/W, random rot,
   low amplitude (−1.4 logit).
7. **View selection**: only blobs whose 3σ radius intersects the crop window are rendered.
8. **Snapshots & resume**: 12-byte packed per-blob records appended to `snapshots.bin`;
   resume rebuilds the latest state; `meta.json` stores stage boundaries, PSNR, loss history.
9. **Metrics**: L1, pooled light/shape errors, region errors (eyes/skin), crop "detail" error.

### 2.2 What we adopt, adapt, reject

| Upstream mechanism | ZERO-IMAGE decision |
|---|---|
| Bucketed patch rasteriser, normalised accumulation | **Adopt** — clean-room re-implementation in `engine/rasterizer.py` |
| Parameterisation & clamps | **Adopt** (same maths, own code) |
| Sparse Adam with per-blob step counts | **Adopt** in `optimization/adam_optimizer.py` |
| Coarse-to-fine + random crops | **Adopt**, generalised (crop window sampled from error/saliency, aspect-aware) |
| Error-driven densification | **Adopt** for reconstruction & refinement |
| Snapshots / resume | **Adopt** as full checkpoints (params + Adam state + schedule + RNG) |
| Face-biased crop heuristic | **Reject** (task-specific); replaced by generic error-weighted crop sampling |
| Reconstruction as the product | **Reject** — reconstruction becomes **Mode A** (validation), text-to-image is **Mode B** |
| No semantic objective | **Solved** by the learned conditional model (section 4) |

---

## 3. Audit of the existing ZERO-IMAGE engine (v1)

| Component | What it was | Verdict |
|---|---|---|
| `procedural/*` (environment, vegetation, architecture, figures, animals, objects, effects, abstract, text_overlay, scene_synth) | Seeded parametric **vector drawing** with OpenCV/Pillow: polygons, ellipses, polylines, gradients | Produces flat vector illustrations; not learned; not raster-native; **retired from the primary pipeline** |
| `rendering/canvas.py`, `postfx.py`, `color.py`, `palette.py` | Float RGBA canvas, blend modes, colour grading | Vector-illustration plumbing; post-fx ideas may be reused only for final tone mapping; not generation |
| `optimization/` | empty | replaced by the real optimiser |
| `text/scene_compiler.py` | Prompt → SceneSpec | Kept only as an optional *prompt-understanding* helper (structured tags for conditioning); never draws pixels |
| Output format | PNG raster, but pixels came from vector primitives | Fails the "genuine raster generation" requirement |

**Why v1 looked like vector art:** every pixel was a closed-form vector shape with gradient
fill; there was no learned representation, no image-level objective, no optimisation from a
random state, no training. The rebuild removes it from the generation path.

---

## 4. Candidate architectures compared

All candidates must satisfy: text → new raster image, no reference image at inference, no
pretrained image generator, weights trained from random init, runs on the audited machine
(or its limits are stated), MCP-compatible.

### Candidate 1 — Direct text → Gaussian primitives (conditional hypernetwork)

* **How it works:** text encoder → structured decoder producing K splat parameter sets
  (e.g. 8×8 cells × 8 splats) → differentiable rasteriser → image; trained end-to-end with
  L1 + SSIM (+ optional adversarial term) against `(caption, image)` pairs.
* **How it invents:** one forward pass samples splat parameters conditioned on the text; the
  rasteriser paints them.
* **Pros:** single network; output *is* the engine's native representation; refinement is
  native; no autoencoder error; cheap sampling.
* **Cons:** one-shot regression to splat parameters collapses toward the conditional mean
  (blurry, averaged); multimodality/permutation of splats is hard; every training step pays
  the rasteriser cost (≈0.2–0.4 s per image at 64×64, N=512 on this CPU).
* **Compute estimate:** ~0.5–1 s/step (batch 8–16) → 3 000 steps ≈ 30–60 min CPU; quality
  ceiling low without a latent prior or adversarial training.
* **Verdict:** **Rejected as the final generator.** Its structured splat decoder is reused
  inside Candidate 3.

### Candidate 2 — Iterative differentiable-rendering training (optimisation-in-the-loop / deep image prior)

* **How it works:** a text-conditioned generator network `f_θ(z, text)` produces an image or
  splat field; at inference z is optimised by gradient descent through the differentiable
  rasteriser against a self-supervised objective. Optionally meta-learn the optimisation.
* **How it invents:** test-time optimisation from a random z.
* **Pros:** no dataset needed for the prior; test-time adaptation; natural fit to the
  differentiable renderer.
* **Cons:** without a strong learned prior, optimisation from random state yields textures,
  not semantics (a text-conditioned prior must be learned anyway); unrolling the optimiser in
  training (BPTT through hundreds of steps) is far beyond this CPU; inference takes minutes.
* **Compute estimate:** unrolled training ≥ 10–50× Candidate 1 per step; infeasible here.
* **Verdict:** **Rejected as the primary generator**; the optimisation loop is kept as the
  *refinement* stage of the selected architecture.

### Candidate 3 — Latent generative model over a learned Gaussian representation (SELECTED)

Pipeline (the one requested for serious investigation):

```
 (A) Representation learning (end-to-end through our rasteriser)
     image x ──► patch-transformer encoder ──► latent grid z ∈ R^{8×8×C}
     z ──► per-cell MLP splat decoder ──► K splat parameter sets ──► GaussianRasterizer ──► x̂
     loss = L1 + (1−SSIM) + latent regulariser

 (B) Text-conditioned latent generative model (from random init)
     caption ──► from-scratch text encoder ──► condition c
     (z_t, t, c) ──► latent DiT denoiser (64 tokens, adaLN/cross-attn) ──► ε̂   [DDPM training]
     sampling: DDIM 30–50 steps  →  z ~ p(z | c)

 (C) Decode & render
     z ──► splat decoder ──► K splats ──► our differentiable rasteriser (native res)

 (D) Refinement (our optimisation engine, from the reference methodology)
     densify/split splats → multi-scale Adam → random-crop optimisation at 256–512 px
     → edge/detail objectives → final raster image
```

* **How it invents:** the latent diffusion model samples a *new* latent grid conditioned on
  the text (random Gaussian noise → iterative denoising); the decoder turns it into splats;
  the rasteriser paints pixels; refinement sharpens and adds detail. No reference image.
* **Pros:** generative model operates in a compact 2 048-d space (64 tokens × 32) → a
  transformer denoiser is affordable on this CPU (≈0.2–0.4 s/step at batch 32); text
  conditioning is learned from scratch; the decoder's output is literally Gaussian primitives
  → native use of the differentiable rasteriser and of the reference optimisation stack;
  resolution-independent refinement.
* **Cons:** two-stage training (autoencoder then diffusion) with compounding error; the
  autoencoder bottleneck limits coarse detail; decoder training through the rasteriser is the
  dominant CPU cost (≈0.15–0.25 s per image at 48–64 px, N=256–512 → batch 16 ≈ 2.5–4 s/step);
  small dataset → limited semantic breadth.
* **Compute estimate (this machine):** autoencoder 5–10 k image-steps ≈ 30–70 min; latent
  diffusion 3–6 k steps ≈ 10–25 min; text encoder joint. Sampling + decode < 3 s; refinement
  30–180 s depending on quality tier.
* **Verdict:** **SELECTED.** It is the only candidate that (i) learns a genuine visual
  representation, (ii) trains a text-conditioned generative model from random init at a scale
  this CPU can actually complete, (iii) keeps the differentiable Gaussian rasteriser at the
  heart of both training and inference, (iv) fits the reference optimisation pipeline as the
  refinement stage.

### Candidate 4 — Pixel-space conditional diffusion transformer (DiT-64) + splat refinement

* **How it works:** patchify 64×64 image into 8×8 patches (64 tokens, dim 128, 4 layers),
  adaLN/cross-attention text conditioning, DDPM training from scratch; sample → 64×64 coarse
  image → initialise splats from pixels → Candidate 3's refinement stage.
* **Pros:** simplest neural pipeline (one model, no autoencoder); lowest risk of
  representation collapse; same transformer cost class as Candidate 3's stage B.
* **Cons:** the "learned representation" is raw pixel patches, not a learned Gaussian
  representation; the splat model only enters at refinement; does not directly satisfy the
  representation-learning objective.
* **Compute estimate:** similar to stage B alone (≈0.2–0.4 s/step) → 3–6 k steps ≈ 10–25 min;
  sampling 30–50 steps < 3 s; refinement identical to Candidate 3.
* **Verdict:** **kept as fallback / ablation.** If the autoencoder's reconstruction quality
  proves too weak after training, generation switches to Candidate 4 behind the same
  `TextToImageModel` interface; refinement and MCP are unchanged.

### Candidate 5 — From-scratch pixel diffusion / GAN / VAE at 256–512 px (reference point)

* **Why not:** convs are 11–30× too slow here; a 64→512 upsampling UNet at this CPU is hours
  per 1 000 steps; 512² GAN/VAE/diffusion from scratch is impossible at useful quality on
  this machine. It remains the *long-term* path on GPU hardware (see section 7).

### Comparative matrix

| Criterion | C1 direct splats | C2 opt-in-loop | **C3 GLD (selected)** | C4 pixel DiT-64 | C5 pixel diffusion 256+ |
|---|---|---|---|---|---|
| Trains on this CPU | yes (slow) | no | **yes** | yes | no |
| Text-conditioned generative model from scratch | yes | partial | **yes** | yes | yes |
| Learned visual representation | splat params | none | **latent grid + splat decoder** | pixel patches | pixels |
| Uses differentiable Gaussian rasteriser in training | yes | yes | **yes (decoder)** | no (inference only) | no |
| Uses reference optimisation pipeline | refinement | everything | **refinement** | refinement | refinement |
| Risk of mode collapse / blur | high | high | medium | medium | low (with compute) |
| Sampling cost | <1 s | minutes | **<3 s + refinement** | <3 s + refinement | minutes |
| Implementation complexity | medium | high | **high** | medium | high |
| Achievable quality here | low | n/a | **coarse-to-medium painterly** | coarse-to-medium | n/a |

---

## 5. The eight critical questions

### Q1 — How does the system invent an image when there is no reference target?
At inference there is **no target image and no reconstruction loss**. The image is invented
by *sampling*: the text encoder maps the prompt to a conditioning vector `c`; the latent
diffusion model starts from pure Gaussian noise `z_T ~ N(0, I)` and iteratively denoises it
(DDIM, 30–50 steps) into a latent grid `z_0 ~ p(z | c)`. The decoder maps `z_0` to Gaussian
primitive parameters; our rasteriser paints them into pixels. The refinement stage then
optimises the primitives against *objectives derived from the generated image itself*
(consistency across scales, edge/detail targets, texture prior) — not against a reference
photograph. Randomness (diffusion seed) makes every sample new.

### Q2 — Which neural architecture learns the relationship between text and visual content?
Two jointly trained-from-scratch components:
* **Text encoder**: word/subword tokeniser built from the training captions (with
  character-trigram hashing for out-of-vocabulary words) → embedding table → 1-layer
  transformer with self-attention → pooled conditioning vector `c` (and token sequence for
  cross-attention).
* **Latent diffusion transformer (DiT-style)**: 64 latent tokens (8×8 grid × C channels),
  d_model=128, 4 blocks, multi-head self-attention + adaLN-Zero conditioning (and
  cross-attention to text tokens), trained to predict the noise added to `z_t`.
  All weights random-initialised; no pretrained model anywhere.
The autoencoder (patch-transformer encoder + splat-decoder) learns the visual representation
that the text model generates into.

### Q3 — How will it learn from licensed image-text training data?
* **Dataset**: COCO 2017 validation split (5 000 images, 640 px, 5 captions/image; captions
  CC BY 4.0; images are Flickr photos under the CC licences recorded per image) as the
  primary small-scale dataset, with a provenance manifest (source URL, split, licence field,
  SHA-256) written at ingestion. Alternative clearly-licensed corpora (public-domain
  Wikimedia/Library of Congress/NASA photos, CC0 museum collections) can be added through the
  same manifest. No dataset is redistributed in this repository; only ingestion scripts and
  the manifest format.
* **Preprocessing**: centre-crop/resize to 64×64 (autoencoder) and 48×48, caption
  normalisation, tokenisation, fixed train/val split by image id.
* **Licence/provenance**: documented in `datasets/PROVENANCE.md`; the upstream repo's code is
  not used. A full-scale dataset for a strong model (≥ tens of millions of pairs, e.g. CC12M
  / Conceptual Captions with per-image licence filtering) is required for real quality (Q6).

### Q4 — How are Gaussian primitives generated from a text prompt?
`text → c → DDIM sample z_0 (8×8×C) → splat decoder MLP per cell → K primitives`:
for each of the 64 latent cells the decoder emits `M` splats (M=4–8): sub-cell position
offset (sigmoid-squashed), log-scale (2), rotation (1), colour logits (3), opacity logit (1).
K = 64·M = 256–512 splats for the coarse pass; the refinement stage then densifies to
thousands (splitting and error-guided insertion). Every parameter is differentiable and is
rendered by our rasteriser.

### Q5 — How does the renderer produce coherent photographs instead of abstract blobs?
Coherence comes from three layers, in order:
1. **The learned decoder** produces structured, spatially anchored splats (one cell ↔ one
   image region) whose colours/scales/opacities reconstruct training images — they are not
   free-floating random blobs.
2. **The rasteriser** composites thousands of overlapping anisotropic Gaussians with
   normalised alpha accumulation → smooth continuous-tone image (no vector outlines).
3. **Refinement** (the reference methodology) optimises the splats with L1 + SSIM against a
   multi-scale target derived from the generated image (progressive sharpening/detail
   targets), with error-driven densification; this adds edges, micro-texture and crisp
   structure, in the same way the reference repo reaches photo-level detail *when a detailed
   target exists*.
   **Honest limitation:** refinement cannot invent semantics that the coarse generator did
   not produce; it sharpens what exists. Photographic realism at the level of a large
   pretrained diffusion model is **not** achievable at this data/compute scale (Q6, Q8).

### Q6 — What training hardware and dataset scale are realistically required?
* **This machine (measured):** 2 cores / 4 threads, SSE4.2 only, 16–22 GFLOPS matmul, ~1 GB
  free RAM, no CUDA. Only matmul-based tiny models (≤ ~2 M params, ≤ 64 tokens) are
  trainable: the GLD stages above are feasible at small scale (thousands of steps, 5 k–20 k
  images) in tens of minutes to a few hours, producing **coarse 64×64-class semantic
  content** refined to 512×512 painterly rasters. It is enough to validate the full pipeline
  end-to-end and to show real (if limited) text-conditioned generation.
* **For genuine photorealistic text-to-image:** a latent diffusion model with a strong
  autoencoder (e.g. 4–16× downsampling, 50–100 M params decoder), a ~100–500 M param DiT and
  a text encoder trained from scratch needs roughly **10⁷–10⁸ image-text pairs** and
  **10²–10³ GPU-hours** (e.g. A100/H100 class; ≥ 24–80 GB VRAM, mixed precision). The same
  code paths (rasteriser, decoder interface, diffusion trainer, refinement) scale to that
  setting with larger widths/depths, bigger latents and a GPU device flag.
* **Middle ground (single consumer GPU, 8–12 GB):** 32×32 latent grid (1024 tokens), d=384,
  6–8 layers, 100 k–1 M pairs → recognisable but stylised results.

### Q7 — Can this architecture eventually support arbitrary visual categories?
Yes in principle: the generative model is category-agnostic — it learns whatever distribution
the training captions/images cover (landscapes, people, animals, objects, interiors,
illustrations…). Coverage is a function of dataset breadth and model capacity, not of any
hard-coded object list. The text encoder with subword hashing degrades gracefully on unseen
words; the scene compiler can optionally enrich prompts with structured tags. The
architecture has no per-category templates.

### Q8 — What are its most serious technical limitations?
1. **Compute/data ceiling here** → coarse semantics, blurry/ambiguous subjects, weak prompt
   adherence beyond frequent training concepts; refinement cannot add missing semantics.
2. **Autoencoder bottleneck** (64 tokens × 32 dims) → limited fine structure; compounding
   error from AE reconstruction + diffusion approximation.
3. **From-scratch text encoder on small data** → weak compositional understanding
   (relations, counts, rare attributes).
4. **CPU rasteriser cost** at high resolution → refinement must be crop-based and limited in
   steps; full-frame 512² with tens of thousands of splats is not reachable on this machine.
5. **No adversarial/perceptual loss at this scale** (too expensive) → smooth outputs.
6. **Dataset licensing** is per-image (Flickr CC variants) → redistribution of weights
   trained on it needs a licence review; datasets themselves are not redistributed.
7. **Evaluation** is necessarily qualitative + small-scale metrics; no claim of parity with
   large pretrained systems will be made.

---

## 6. Selected architecture and module mapping

```
prompt ─► text encoder (from scratch) ─► c
noise z_T ─► DDIM sampler over latent DiT ─► z_0 (8×8×C)
z_0 ─► splat decoder (trained through rasteriser) ─► K Gaussian primitives
Gaussian primitives ─► engine/rasterizer.py ─► coarse raster (e.g. 64×64 → upscaled frame)
coarse raster + primitives ─► optimization/ (SparseAdam, multi-scale, crops, densification)
                            ─► final raster PNG/JPEG/WebP
```

| Module | Role |
|---|---|
| `engine/rasterizer.py` | differentiable Gaussian rasteriser (done, measured) |
| `engine/gaussian_model.py` | primitive storage, random init, image init, clamps, checkpoints |
| `optimization/adam_optimizer.py` | sparse Adam (per-blob step counts, per-param lr, decay) |
| `optimization/losses.py` | L1, SSIM, MS-SSIM, gradient/edge losses |
| `optimization/multiscale.py` | coarse-to-fine schedules, random crop selection |
| `optimization/densification.py` | error-driven insertion/splitting |
| `generation/reconstruction.py` | **Mode A** reference-guided reconstruction |
| `training/representation.py` | patch-transformer encoder + splat decoder (AE) |
| `training/text_encoder.py` | tokeniser + from-scratch text encoder |
| `training/diffusion.py` | latent DiT denoiser + DDPM/DDIM |
| `training/trainer_ae.py`, `trainer_diffusion.py` | loops, checkpoints, resume, validation |
| `generation/text_to_image.py` | **Mode B** sampling → decode → rasterise → refine |
| `generation/refinement.py` | refinement objectives & pipeline (no reference image) |
| `api/`, `jobs/`, `assets/`, `mcp/` | product layer, MCP tools (interface preserved) |

Retired: `procedural/*`, `rendering/canvas.py`, `postfx.py`, `palette.py` (moved out of the
generation path; no SVG or vector template is used for generation).

---

## 7. Staged implementation & validation plan

1. **Stage 1 (no dataset needed):** rasteriser (done), GaussianModel, SparseAdam, losses,
   multi-scale + crop schedule, densification, checkpoints → **Mode A reconstruction** on a
   public-domain photo; verify PSNR/SSIM progression and visual result; unit tests.
2. **Stage 2:** dataset ingestion + provenance manifest (COCO val2017 subset), tokeniser,
   text encoder, AE (encoder/decoder through rasteriser) — micro-train, measure
   reconstruction PSNR/SSIM, latency.
3. **Stage 3:** latent diffusion training (DDPM → DDIM sampling), validation sample grids
   per checkpoint, latent statistics checks.
4. **Stage 4:** text-to-image pipeline: sample → decode → rasterise → refine; generate the 10
   mandated prompts + comparison sheet; honest evaluation report.
5. **Stage 5:** wire MCP tools to the new engine (`generate_image`, `edit_image`,
   `upscale_image`, status/list/cancel), tests, benchmarks, docs, release files.
6. **Fallback switch:** if AE reconstruction quality is insufficient after Stage 2, enable
   Candidate 4 (pixel DiT-64) behind the same interface; refinement/MCP unchanged.

## 8. Honest expected outcome on this hardware

| Stage | Status target |
|---|---|
| Software implementation | complete (rasteriser, optimiser, AE, diffusion, pipeline, MCP) |
| Training infrastructure | complete (datasets, provenance, checkpoints, resume, validation) |
| Model training | small-scale real run on this CPU, documented with metrics |
| Image generation validated | yes — real text-conditioned raster images produced end-to-end |
| Production / photorealistic quality | **not claimed** on this hardware (see Q6/Q8) |

---

## 9. ADR

See `docs/research/adr/ADR-005-gaussian-latent-diffusion.md`.
