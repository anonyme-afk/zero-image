# Installation

## Requirements
- Python ≥ 3.11 (tested on 3.14.10)
- numpy ≥ 1.26, pillow ≥ 10, `mcp>=2.0,<3` (MCP server), pytest + psutil (dev)
- Optional / experimental (Gaussian-Latent Diffusion stack only): torch ≥ 2.3, opencv-python
- No GPU is needed for the visual construction engine (software renderer in numpy).
- Disk: a few MB for the engine; ~1.1 GB only if you download COCO for the experimental stack.

## Steps
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[mcp,dev]"
```

## Verify
```bash
pytest tests/unit tests/integration -q     # includes tests/unit/test_visual_engine.py
pytest tests/e2e -q                        # spawns the MCP server over stdio
python scripts/run_boat_acceptance.py      # full MCP acceptance loop (~77 s on dev CPU)
```
Outputs land in `outputs/acceptance/fishing_boat/` (`01_first_render.png`,
`02_refined_render.png`, `03_refined_aa.png`, `comparison_sheet.png`, `report.json`).

## MCP configuration (any MCP-compatible host)

Copy one of the snippets in `zero_image_mcp/configuration/` into your host's MCP config and fix
the paths:

```json
{
  "mcpServers": {
    "zero-image": {
      "command": "python",
      "args": ["-m", "zero_image.mcp_server"],
      "env": { "ZERO_IMAGE_OUTPUT_DIR": "/abs/path/ZERO-IMAGE/outputs" }
    }
  }
}
```

- `ZERO_IMAGE_OUTPUT_DIR` → where scenes (`scenes/scene_<id>.json`) and renders
  (`renders/render_<id>.png` + `index.json`) are stored. Defaults to `./outputs`.
- `ZERO_IMAGE_MODEL_DIR` / `ZERO_IMAGE_ALLOWED_INPUT_DIRS` are only used by the preserved
  experimental diffusion tools (`ZeroImageAPI`), not by the visual construction engine.

Or run the stdio server directly:
```bash
zero-image-mcp
# or
python zero_image_mcp/server/zero_image_mcp.py
```

## Optional: experimental Gaussian-Latent Diffusion stack

```bash
python scripts/prepare_coco.py --root datasets/coco
python scripts/train_ae.py --steps 1600 --batch 12 --out experiments/ae
python scripts/train_diffusion.py --steps 1800 --batch 16 --out experiments/ae
python scripts/generate.py "a red fox in a snowy forest" --quality draft --out outputs
```
This stack is not required by the visual engine and is documented honestly as undertrained
(see `docs/benchmarks/BENCHMARKS.md` §3–§6).
