# ZERO-IMAGE Roadmap (v2 — engine rebuild)

## Phase 0 — Research & hardware audit (done)
- [x] Hardware audit (CPU SSE4.2 only, 2c/4t, 8 GB RAM ~1 GB free, no CUDA, 7.6 GB disk)
- [x] Clone & study upstream reference (commit ccabd0b8, no licence → clean-room)
- [x] Audit v1 engine → rejected (vector illustrations, no learned representation)
- [x] Candidate architecture comparison (5 candidates), 8 critical questions answered
- [x] ADR-005: Gaussian-Latent Diffusion selected; pixel DiT-64 as fallback

## Phase 1 — Differentiable Gaussian engine (in progress)
- [x] Clean-room bucketed Gaussian rasteriser (PyTorch) — measured
- [ ] GaussianModel (params, random init, image init, clamps, checkpoints)
- [ ] Sparse Adam (per-blob step counts, per-param lr, decay)
- [ ] Losses (L1, SSIM, MS-SSIM, gradient/edge)
- [ ] Multi-scale + random-crop schedule, error-driven densification
- [ ] Mode A: reference-guided reconstruction validated on a public-domain photo

## Phase 2 — Learned representation
- [ ] Dataset ingestion + provenance manifest (licensed image-text corpus)
- [ ] Tokeniser + from-scratch text encoder
- [ ] Gaussian-splat autoencoder (patch transformer encoder + splat decoder) trained through rasteriser
- [ ] Measure reconstruction quality; fallback decision (pixel DiT-64) if insufficient

## Phase 3 — Text-conditioned latent diffusion
- [ ] Latent DiT denoiser (64 tokens, adaLN/cross-attn)
- [ ] DDPM training from random init, checkpoints/resume/validation
- [ ] DDIM sampler

## Phase 4 — Text-to-image pipeline
- [ ] Sampling → decode → rasterise → splat refinement (no reference image)
- [ ] edit_image (img2img + mask), upscale_image (splat SR), refine
- [ ] Required 10 test prompts + comparison sheet + honest evaluation

## Phase 5 — Product & MCP
- [ ] Job manager, asset store, API, CLI
- [ ] MCP server wired to the rebuilt engine (interface preserved)
- [ ] Tests, benchmarks, docs, GitHub release files
