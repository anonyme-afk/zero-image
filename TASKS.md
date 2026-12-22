# TASKS

## Current working set
- Phase 1: GaussianModel, SparseAdam, losses, schedules, densification, Mode A reconstruction.

## Decisions locked
- Engine: Gaussian-Latent Diffusion (ADR-005). No vector/SVG generation in the primary path.
- Upstream reference: commit ccabd0b863f5bec6edac05ef5138ea285cc0c90f, no licence → clean-room.

## Blockers / constraints
- CPU-only: Pentium N6000 (SSE4.2, no AVX), 2 cores / 4 threads, ~16–22 GFLOPS matmul,
  ~1 GB free RAM, no CUDA. Conv2d unusable; bf16 emulated. Matmul-only tiny models only.
