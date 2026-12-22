# ADR-002 — Differentiable 2D Gaussian splat optimisation as progressive refiner

* **Status:** Accepted
* **Context:** Mission requires from-random-primitive progressive construction; reference repo
  shows 2D splat fitting works but needs a target.
* **Decision:** Implement (from scratch, PyTorch) a local-patch differentiable Gaussian splat
  rasteriser and an Adam optimiser with multi-scale schedule and error-driven densification.
  Initialise splats from the procedural draft + seeded jitter, optimise against the draft
  (L1 + 1−SSIM) to repaint it with coherent anisotropic strokes. No code copied from the
  reference repository (it has no licence).
* **Consequences:** Adds painterly coherence and a genuine optimisation stage; costs seconds
  per image on CPU; quality is bounded by the draft.
