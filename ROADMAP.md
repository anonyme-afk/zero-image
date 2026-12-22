# ZERO-IMAGE Roadmap — final state (v0.2.0)

## Done
- [x] Hardware audit; upstream study (commit ccabd0b8, no licence → clean-room)
- [x] v1 procedural engine retired from the generation path
- [x] Candidate architectures compared (5), 8 critical questions answered, ADR-005
- [x] Clean-room differentiable Gaussian rasteriser (bucketed patch scatter, crops, gradients verified)
- [x] GaussianModel, SparseAdam, L1/SSIM/gradient losses, coarse-to-fine schedule, densification
- [x] Mode A reconstruction validated (PSNR 18.29 / SSIM 0.566 at 256², 160 steps)
- [x] Dataset ingestion + provenance manifest (COCO val2017 subset, 5 000 images, 25 014 captions)
- [x] Tokenizer (word + trigram hash OOV), text encoder, Gaussian-splat autoencoder, latent DiT, DDPM/DDIM
- [x] AE trained 800 steps (val PSNR 18.67 / SSIM 0.563); diffusion trained 450 steps (MSE 1.31→0.095)
- [x] Text-to-image pipeline: sample → decode → rasterise → splat refinement
- [x] edit (photometric), upscale (splat SR), refine, reconstruct
- [x] Job manager, asset store, API, MCP server (9 tools) — live stdio test passed
- [x] 25 tests pass; benchmarks + honest evaluation; examples; release files; CI; Docker

## Remaining / next (requires GPU-scale compute)
- [ ] Train the latent diffusion model to convergence (10⁴–10⁵ steps, larger model/data) → prompt adherence
- [ ] Larger autoencoder / latent grid (16×16, wider decoder) for finer reconstructions
- [ ] Image-conditioned generative editing (img2img) and semantic object edits
- [ ] Larger licensed dataset (CC12M / CC3M with licence filtering) and licence review of weights
