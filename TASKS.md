# TASKS — current state

## Completed
Engine rebuild, training infrastructure, small-scale training runs, MCP integration, tests, docs,
benchmark report, release files. See ROADMAP.md and EXPERIMENT_LOG.md.

## Open (blocked by compute)
- Diffusion model is undertrained (450 steps): outputs are coarse abstract raster textures that do
  not follow prompt semantics. Next step: resume `scripts/train_diffusion.py --resume` with more
  steps on a GPU (`device="cuda"`), larger batch, and a bigger dataset.
- Semantic image editing requires an image-conditioned model (not implemented).

## Known constraints
CPU-only Pentium N6000 (SSE4.2, 2c/4t), ~1 GB free RAM, no CUDA; Conv2d unusable → matmul-only models.
