# ZERO-IMAGE — Architecture Research

**Status:** Decided (see ADRs in `docs/research/adr/`)
**Date:** 2026-12
**Author:** ZERO-IMAGE engineering

This document records the research that led to the ZERO-IMAGE architecture. It is a working
engineering record, not a survey paper. Every number labelled "measured" was produced on the
development machine described below.

---

## 0. Constraints that drive every decision

### 0.1 Mission constraints (non-negotiable)

1. The generator must be our own: no external image-generation API, no hosted inference, no
   pretrained image-generation checkpoint (diffusion, GAN, VAE, autoregressive, etc.).
2. Generation must start from an initial state (random noise, random visual primitives,
   procedural parameters) and progressively construct the image.
3. Text → image must work with no reference image, across many visual categories.
4. The result must be usable through an MCP server by an assistant such as Claude Code.
5. Claims must match evidence: quality level must be reported honestly.

### 0.2 Measured development hardware

| Resource | Measured value |
|---|---|
| CPU | Intel Pentium Silver N6000 @ 1.10 GHz, 4 cores / 4 threads |
| GPU | Intel UHD Graphics (integrated), no CUDA, no `nvidia-smi` |
| RAM | 8.0 GB |
| Disk free | ~9.7 GB |
| Python | 3.14.10 (CPython), PyTorch 2.16.0+cpu installed |
| Measured CPU throughput | 512×512 fp32 matmul: 6.5 ms; 3→16 channel 3×3 conv @256²: 233 ms |

**Implication.** Any approach that requires GPU-hours (diffusion models, large GANs, large
transformers) cannot be *trained to usable quality* on this machine. A design that only exists
when trained on a cluster is not a deliverable here. The architecture must be one that produces
real images on CPU in seconds-to-minutes, while keeping a genuine from-scratch learning
component that can be trained (at small scale) on this hardware and scaled up later.

---

## 1. Reference studied: `sirioberati/gradient-descent-for-a-face`

* **What it does:** starts from N random coloured 2D Gaussian blobs and optimises their
  parameters (position, scale, rotation, colour, opacity) with Adam against L1 + (1−SSIM) to
  reconstruct a photograph. Coarse-to-fine resolution, error-driven densification
  (1.5k → ~50k blobs), close-up crops late in training.
* **Why it matters:** it demonstrates that a purely optimisation-driven, from-random
  representation can synthesise detailed imagery with no generative model at all.
* **Licence check:** the GitHub API reports `license: null` and the repository contains no
  `LICENSE` file. Under default copyright, **no code was copied or adapted**. Only the public
  idea (differentiable 2D Gaussian splat fitting with Adam and densification) was used, and our
  implementation is written from scratch.
* **Limitation for our goal:** it is *reconstruction* — it needs a target photograph. ZERO-IMAGE
  needs *generation* without a reference image. A target must be produced by something else.

**Key insight adopted:** the differentiable splat optimiser is an excellent *renderer/refiner*
and *progressive constructor*, but it needs a semantic objective. The open question is where
that objective comes from without a reference image.

---

## 2. Approaches investigated

### A. Differentiable 2D Gaussian Splatting (optimisation-based)

| | |
|---|---|
| **Idea** | N anisotropic Gaussian primitives, parameters optimised by gradient descent through a differentiable rasteriser. |
| **Strengths** | From-random initialisation; fast to implement; GPU or CPU; smooth, painterly, organic result; natural densification; fully interpretable. |
| **Weaknesses** | Needs a target/objective. Without one, optimising a generic image prior (TV, deep-image-prior, frequency priors) yields textures, not semantics. Reconstruction quality is capped by target. |
| **Hardware** | CPU-feasible with local-patch rasterisation (O(N·patch²), not O(N·H·W)). |
| **Complexity** | Medium (rasteriser + optimiser + schedule). |
| **Verdict** | **Adopt** as the progressive refinement engine. |

### B. Neural Cellular Automata (NCA)

| | |
|---|---|
| **Idea** | A small CNN applied repeatedly to a grid; a seed cell grows into a target pattern. |
| **Strengths** | Emergent self-organisation, tiny parameter count, CPU-trainable on small grids, interesting textures. |
| **Weaknesses** | Trained per-target (or per-class); a single NCA grows one attractor. General text-to-image would need one conditioned NCA per concept, or a large conditional model. Long rollouts are slow on CPU. |
| **Hardware** | Trainable on 32×32–64×64 for narrow concept sets. |
| **Complexity** | Medium. |
| **Verdict** | **Reject** for the main generator; its role (learned texture growth) is better served by a conditional refiner. Mentioned as future work. |

### C. Procedural generation (parametric graphics)

| | |
|---|---|
| **Idea** | Compose scenes from parametric generators: noise-based terrain/sky/clouds/water, recursive vegetation, parametric architecture, skeleton-driven figures/animals, vector objects, effects, typography. |
| **Strengths** | Instant, deterministic from a seed, full semantic control, handles every category (landscapes, architecture, cities, portraits, animals, products, posters, abstract…), works on CPU, no training data needed, zero external dependencies. |
| **Weaknesses** | Risk of looking like "templates" if generators are fixed pictures; needs strong art direction (palette, lighting, atmosphere, composition) to look good; photorealistic humans/animals are not achievable procedurally at this scope. |
| **Hardware** | CPU, < 2 s at 512×512 with NumPy/OpenCV. |
| **Complexity** | High (breadth of generators) but incremental and testable. |
| **Verdict** | **Adopt** as the semantic backbone: a general scene compiler + compositional procedural renderer, *not* a set of fixed templates. |

### D. Differentiable rendering / 3D (SDF ray marching, path tracing)

| | |
|---|---|
| **Idea** | Differentiable/physically based 3D rendering (Mitsuba-style) with optimisable geometry, materials, lights. |
| **Strengths** | Correct lighting, shadows, reflections; great for products, geometry, simple 3D scenes. |
| **Weaknesses** | Scene authoring from text is hard; Monte-Carlo path tracing is far too slow on 4 CPU cores; full differentiable renderer is a large project. |
| **Hardware** | Analytic SDF ray-marcher feasible at 256–384 px on CPU; path tracing not. |
| **Complexity** | Medium for SDF marcher, very high for a full differentiable renderer. |
| **Verdict** | **Adopt in reduced form:** an analytic SDF ray-marcher with Lambert + specular + soft shadow + AO + planar reflection, used for product/3D scenes. **Reject** Monte-Carlo path tracing. |

### E. Learning-based generation from random initialisation (from-scratch diffusion / GAN / VAE / autoregressive)

| | |
|---|---|
| **Idea** | Train a generative network from random weights on an image dataset. |
| **Strengths** | The only route to broad photorealistic quality at scale (given enough data/compute). |
| **Weaknesses** | *Measured hardware:* ~4 weak cores, no GPU. A small UNet diffusion at 64×64 costs seconds per step; even 100k steps would take weeks and would still produce blurry blobs without a large dataset and text encoder. Dataset licensing/provenance for a real training set is also unresolved. Training would be unfinished — the mission forbids claiming a model is trained when it is not. |
| **Hardware** | GPU (≥16–24 GB VRAM) and weeks for even toy results. |
| **Complexity** | Very high. |
| **Verdict** | **Reject as the primary generator for this environment.** Keep the training *infrastructure* so the learned component we do adopt (F) can be trained, resumed and scaled. |

### F. Small learned neural component trained from scratch (conditional residual refiner / restoration CNN)

| | |
|---|---|
| **Idea** | A compact residual CNN (≈30–60k params) that maps a degraded/low-quality draft to a clean target: anti-aliasing, de-banding, micro-contrast, grain coherence. Trained on synthetic pairs generated by our own procedural engine (clean provenance, no licence issues). |
| **Strengths** | Genuinely trainable on this CPU in minutes; measurable PSNR/SSIM improvement; no pretrained weights; reusable as "neural polish" and as the learned component of the upscaler; full training infrastructure (datasets, provenance manifest, resume, checkpoints, export). |
| **Weaknesses** | Narrow task; cannot add semantics. Must be optional and never hurt output if checkpoint missing. |
| **Hardware** | CPU, 64×64 patches, minutes for a few hundred steps. |
| **Complexity** | Medium. |
| **Verdict** | **Adopt** as the from-scratch learned prior, with honest small-scale training evidence. |

### G. Other directions (hybrid 2D/3D, text-to-scene compilation, evolutionary search, multi-resolution)

* **Text-to-scene compilation** — adopted: the prompt compiler produces a structured `SceneSpec`
  (objects, attributes, relations, environment, lighting, camera, style, palette, text, effects).
* **Hybrid 2D/3D** — adopted: procedural 2D layers + analytic 3D SDF renderer for product/3D.
* **Evolutionary search** — rejected for the main loop: gradient descent on splats is faster and
  more predictable; evolution adds cost without evidence of better quality here.
* **Multi-resolution / progressive construction** — adopted: coarse→fine splat schedule, and
  quality tiers that change actual work performed.

---

## 3. Comparative summary

| Approach | Quality potential (this HW) | Trainable here | From-random start | Complexity | Decision |
|---|---|---|---|---|---|
| 2D Gaussian splat optimisation | high (as refiner) | n/a | yes | medium | **Adopt** (refinement) |
| NCA | low–medium | small scale | yes | medium | Reject (main) |
| Procedural graphics | medium (broad, stylised) | n/a | yes (seeded params) | high | **Adopt** (backbone) |
| SDF 3D ray-marcher | medium (products/3D) | n/a | yes | medium | **Adopt** (3D subset) |
| From-scratch diffusion/GAN | very low (untrained here) | no | yes | very high | Reject (primary) |
| Tiny learned refiner CNN | low (restoration) | **yes** | yes | medium | **Adopt** (learned prior) |

*Benchmark note:* the numerical comparison of generation quality across categories is in
`docs/benchmarks/`. The key measured facts at decision time: procedural draft 512×512 ≈ 0.5–2 s;
splat refinement adds 3–30 s depending on quality tier; tiny refiner forward pass < 0.2 s at
512×512; diffusion at this hardware ≥ 10 s/step at 64×64 with untrained weights.

---

## 4. Selected architecture — "Compiled Scene → Progressive Differentiable Construction"

```
 prompt ──► Text-to-Scene Compiler ──► SceneSpec (objects, relations, light, style, palette…)
                                           │
                                           ▼
              Procedural Scene Synthesizer (seeded, compositional, art-directed)
              sky/terrain/water/clouds · architecture · figures · animals · objects
              vehicles · effects · typography · SDF 3D renderer for products
                                           │  draft image (initial state)
                                           ▼
              Differentiable Splat Optimizer  (PyTorch, Adam, multi-scale,
              error-driven densification, checkpoints)  ← progressive construction
                                           │
                                           ▼
              Learned Neural Polish (tiny residual CNN trained from scratch, optional)
                                           │
                                           ▼
              Post-processing & colour grade ──► PNG/JPEG/WebP + metadata
```

1. **Text-to-Scene Compiler** — deterministic, lexicon-driven parser (hundreds of object, colour,
   material, style, lighting, weather, camera, relation keywords) plus an optional LLM planner
   hook for richer scene graphs. Produces a typed `SceneSpec`.
2. **Procedural Scene Synthesizer** — turns `SceneSpec` into depth-ordered layers. Each object
   *kind* has a parametric generator driven by the scene palette, light direction, style and
   seed — so the same kind produces different instances every time. This is the semantic
   backbone.
3. **Differentiable Splat Optimizer** — converts the draft into thousands of anisotropic Gaussian
   primitives (initialised from the draft + seeded jitter), then progressively repaints it with
   gradient descent (Adam) on L1 + (1−SSIM) at multiple resolutions, densifying where error is
   highest. This is the "from primitives, progressively constructed" stage and adds a coherent,
   painterly finish.
4. **Learned Neural Polish** — a small residual CNN trained from random weights on synthetic
   (degraded → clean) pairs. Applied only if a trained checkpoint exists.
5. **Post-processing** — palette-consistent grading, bloom, vignette, grain, optional DOF.

### Why this architecture

* It is the only combination that delivers **real, diverse images on the available hardware**
  while satisfying every non-negotiable constraint.
* It is **honest**: procedural art direction is genuinely generative (seeded, parametric,
  non-templated), splat optimisation is genuinely optimisation-based from primitives, and the
  neural component is genuinely trained from scratch.
* It is **extensible**: generators are plug-ins; the compiler can take an LLM planner; the
  learned refiner can be scaled to a larger model/dataset without changing the pipeline.

### What is explicitly *not* claimed

* Not photorealistic for humans/animals: those are stylised illustrations.
* Not competitive with large pretrained diffusion systems.
* The learned component is a small refiner, not a general generative model.

---

## 5. Decision records

* `docs/research/adr/ADR-001-procedural-backbone.md`
* `docs/research/adr/ADR-002-splat-refinement.md`
* `docs/research/adr/ADR-003-learned-refiner.md`
* `docs/research/adr/ADR-004-mcp-server-and-jobs.md`
