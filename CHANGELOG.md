# Changelog

## 0.2.0 — Engine rebuild (Gaussian-Latent Diffusion)
- **Removed** the v1 procedural vector engine from the generation path (moved to `research/legacy_procedural/`).
- **Added** clean-room differentiable 2D Gaussian rasteriser (`engine/rasterizer.py`), Gaussian model,
  sparse Adam, SSIM/L1/gradient losses, coarse-to-fine schedules, random crops, error-driven densification.
- **Added** Mode A reference-guided reconstruction (`generation/reconstruction.py`).
- **Added** from-scratch Gaussian-splat autoencoder (patch splat codec + global decode), text encoder
  with hashed OOV words, latent diffusion transformer (adaLN-Zero), DDPM training and DDIM sampling.
- **Added** splat refinement stage (optimisation-based super-resolution, no reference image).
- **Added** training scripts, dataset provenance manifest (COCO val2017 subset), checkpoints/resume.
- **Rewritten** MCP server for the new engine (generate/edit/upscale/refine/reconstruct/status/cancel/list).
- **Changed** quality tiers: draft/fast/balanced/high/ultra control real refinement work.
- MCP server directory renamed `mcp/` → `zero_image_mcp/` so it does not shadow the `mcp` SDK.

## 0.1.0 — Initial research skeleton (superseded)
- Procedural vector illustration engine (rejected), scene compiler, research notes.
