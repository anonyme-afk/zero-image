# Development

## Layout
- `src/zero_image/engine/` — differentiable rasteriser, Gaussian model, config, errors
- `src/zero_image/optimization/` — sparse Adam, losses, multi-scale schedule, densification
- `src/zero_image/generation/` — text-to-image pipeline, refinement, reconstruction
- `src/zero_image/training/` — dataset/provenance, tokenizer, models, trainers
- `src/zero_image/{assets,jobs,api}/` — store, job manager, high-level API
- `src/zero_image/mcp_server.py` — MCP tools (official SDK v2 `MCPServer`)
- `research/legacy_procedural/` — retired v1 vector engine (not imported anywhere)

## Invariants
1. No external image generation API and no pretrained image-generation weights.
2. No SVG/vector/template fallback in generation; missing models → explicit error.
3. Every neural weight is trained from random initialisation by scripts in this repo.
4. Unsupported parameters raise `ConfigError` (never silently ignored).
5. No code copied from the upstream reference repository (no licence).

## Debugging images
`python scripts/inspect_image.py path.png` prints an ASCII luminance map, colour-region map and
statistics. Use `scripts/hw_bench.py` to re-measure the machine.

## Tests
- `tests/unit` — rasteriser gradients (finite differences), optimiser, config, store, jobs, edits
- `tests/integration` — models forward/backward, DDIM, small reconstruction/refinement, API status
- `tests/e2e` — MCP stdio server discovery and status via the official MCP client
