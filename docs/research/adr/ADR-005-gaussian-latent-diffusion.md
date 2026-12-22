# ADR-005 — Gaussian-Latent Diffusion (GLD) as the ZERO-IMAGE generation engine

* **Status:** Accepted (supersedes ADR-001/ADR-002/ADR-003 for the generation path)
* **Date:** 2026-12
* **Context:** Mandatory engine rebuild. The v1 procedural/vector engine is rejected. The
  reference repository `sirioberati/gradient-descent-for-a-face` (commit ccabd0b8, no licence)
  provides the differentiable Gaussian rasterisation and optimisation methodology (clean-room
  re-implementation only). Hardware audit: 2 cores/4 threads Pentium N6000 (SSE4.2 only),
  16–22 GFLOPS fp32 matmul, ~1 GB free RAM, no CUDA; Conv2d is 11–30× slower than
  unfold+matmul and bf16 is emulated.
* **Decision:** Build the text-to-image engine as:
  1. a Gaussian-splat autoencoder trained end-to-end through our differentiable rasteriser
     (patch-transformer encoder → 8×8 latent grid → per-cell splat decoder → rasteriser);
  2. a from-scratch text encoder + latent diffusion transformer trained on (caption → latent)
     pairs;
  3. DDIM sampling → splat decoder → our rasteriser → reference-style splat refinement
     (sparse Adam, coarse-to-fine, random crops, error-driven densification, checkpoints).
  Pixel-space DiT-64 is kept as a drop-in fallback behind the same interface.
* **Consequences:** No SVG/vector generation in the primary path; the differentiable Gaussian
  rasteriser is used in training and inference; all neural weights are trained from random
  initialisation; quality on this CPU is honestly limited to coarse semantics refined into
  painterly rasters; full photorealism requires GPU-scale compute/data (documented in
  ARCHITECTURE_DECISION.md §5 Q6/Q8).
