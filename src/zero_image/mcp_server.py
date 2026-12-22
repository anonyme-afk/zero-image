"""ZERO-IMAGE MCP server (official Python MCP SDK v2, ``MCPServer``, stdio transport).

Tools: generate_image, edit_image, upscale_image, refine_image, reconstruct_image,
get_generation_status, cancel_generation, list_generated_images, get_engine_status.

Generation is delegated to the rebuilt Gaussian-Latent Diffusion engine.  If the trained
model is unavailable, tools return an explicit error/status — there is no template or
external-API fallback.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.utilities.types import Image as MCPImage

from zero_image import __version__
from zero_image.api.pipeline import ZeroImageAPI

_api: ZeroImageAPI | None = None
_api_lock = threading.Lock()


def get_api() -> ZeroImageAPI:
    global _api
    with _api_lock:
        if _api is None:
            _api = ZeroImageAPI()
        return _api


mcp = MCPServer(
    name="zero-image",
    version=__version__,
    instructions=(
        "ZERO-IMAGE is an independent text-to-image engine (Gaussian-Latent Diffusion: splat autoencoder, "
        "from-scratch latent diffusion transformer, differentiable Gaussian rasteriser, splat refinement). "
        "Use generate_image with a natural-language prompt. Generation can take from seconds to a few minutes "
        "on CPU: pass wait=false to get a job_id and poll get_generation_status, or keep wait=true. "
        "All outputs are saved as raster images and returned both as image content and as an asset path/URI."
    ),
)


def _job_payload(job: dict[str, Any]) -> list[Any]:
    """Format a job dict as MCP content: JSON summary + image block when an asset exists."""
    status = job.get("status")
    if status == "succeeded" and job.get("result") and job["result"].get("asset"):
        asset = job["result"]["asset"]
        summary = {
            "status": "succeeded",
            "job_id": job["job_id"],
            "asset_id": asset["id"],
            "uri": asset["uri"],
            "path": asset["path"],
            "width": asset["width"],
            "height": asset["height"],
            "format": asset["format"],
            "metadata": asset.get("metadata", {}),
        }
        return [json.dumps(summary, indent=1, default=str), MCPImage(path=asset["path"])]
    if status in ("queued", "running"):
        return [json.dumps({"status": status, "job_id": job["job_id"], "progress": job.get("progress", {})}, default=str)]
    return [json.dumps({"status": status, "job_id": job.get("job_id"), "error": job.get("error"),
                        "progress": job.get("progress", {})}, default=str)]


async def _run_blocking(fn, *args, **kwargs) -> Any:
    return await asyncio.to_thread(fn, *args, **kwargs)


# --------------------------------------------------------------------------- tools
@mcp.tool(structured_output=False)
async def generate_image(
    prompt: str,
    width: int = 512,
    height: int = 512,
    quality: str = "balanced",
    seed: int = 0,
    output_format: str = "png",
    style: str | None = None,
    aspect_ratio: str | None = None,
    ddim_steps: int = 30,
    guidance: float = 1.5,
    wait: bool = True,
) -> list[Any]:
    """Generate a new raster image from a natural-language prompt (no reference image).

    quality: draft | fast | balanced | high | ultra (controls splat refinement work).
    style: optional style guidance appended to the prompt conditioning (e.g. "anime", "watercolor").
    aspect_ratio: e.g. "16:9" (used when width/height are left at defaults).
    Set wait=false to return a job_id immediately; then poll get_generation_status.
    """
    params: dict[str, Any] = {
        "prompt": prompt, "width": width, "height": height, "quality": quality, "seed": seed,
        "output_format": output_format, "ddim_steps": ddim_steps, "guidance": guidance,
    }
    if style:
        params["style"] = style
    if aspect_ratio:
        params["aspect_ratio"] = aspect_ratio
    api = get_api()
    if not wait:
        return _job_payload(await _run_blocking(api.generate_image, params, wait=False))
    # generous timeout for CPU refinement; if exceeded, return the running job id
    job = await _run_blocking(api.generate_image, params, wait=True, timeout=900)
    return _job_payload(job)


@mcp.tool(structured_output=False)
async def edit_image(
    input_image: str,
    instructions: str,
    mask: str | None = None,
    output_format: str = "png",
) -> list[Any]:
    """Edit an image with photometric instructions (darker/night, warmer, cooler, black and white,
    sepia, vibrant, pastel, contrast, blur, sharpen, invert).  Optional mask limits the edit to a region.
    input_image / mask: asset id, data URL, or path inside the allowed input directories.
    Semantic object edits (add/remove/replace) are not supported by the current model and return an error.
    """
    params: dict[str, Any] = {"input_image": input_image, "instructions": instructions, "output_format": output_format}
    if mask:
        params["mask"] = mask
    api = get_api()
    job = await _run_blocking(api.edit_image, params, wait=True, timeout=300)
    return _job_payload(job)


@mcp.tool(structured_output=False)
async def upscale_image(
    input_image: str,
    scale: float = 2.0,
    quality: str = "balanced",
    output_format: str = "png",
) -> list[Any]:
    """Upscale an image (1.25x–4x). quality != draft runs splat-optimisation super-resolution
    through the differentiable Gaussian rasteriser; draft is a plain Lanczos resize."""
    params: dict[str, Any] = {"input_image": input_image, "scale": scale, "quality": quality, "output_format": output_format}
    api = get_api()
    job = await _run_blocking(api.upscale_image, params, wait=True, timeout=900)
    return _job_payload(job)


@mcp.tool(structured_output=False)
async def refine_image(
    input_image: str,
    quality: str = "balanced",
    output_format: str = "png",
) -> list[Any]:
    """Refine an image with the splat refinement optimiser (detail enhancement, no reference image)."""
    params: dict[str, Any] = {"input_image": input_image, "quality": quality, "output_format": output_format}
    api = get_api()
    job = await _run_blocking(api.refine_image, params, wait=True, timeout=900)
    return _job_payload(job)


@mcp.tool(structured_output=False)
async def reconstruct_image(
    input_image: str,
    steps: int = 300,
    n_initial: int = 800,
    n_max: int = 4000,
    seed: int = 7,
    output_format: str = "png",
) -> list[Any]:
    """Mode A: reconstruct a supplied image from random Gaussian primitives via gradient descent
    through the differentiable rasteriser (validates the optimiser; not text-to-image)."""
    params = {"input_image": input_image, "steps": steps, "n_initial": n_initial, "n_max": n_max,
              "seed": seed, "output_format": output_format}
    api = get_api()
    job = await _run_blocking(api.reconstruct_image, params, wait=True, timeout=900)
    return _job_payload(job)


@mcp.tool(structured_output=False)
async def get_generation_status(job_id: str) -> str:
    """Return the status, progress and result of a generation job."""
    api = get_api()
    return json.dumps(await _run_blocking(api.get_generation_status, job_id), default=str)


@mcp.tool(structured_output=False)
async def cancel_generation(job_id: str) -> str:
    """Request cancellation of a queued or running generation job."""
    api = get_api()
    return json.dumps(await _run_blocking(api.cancel_generation, job_id), default=str)


@mcp.tool(structured_output=False)
async def list_generated_images(limit: int = 20, offset: int = 0) -> str:
    """List generated image assets and their metadata (newest first)."""
    api = get_api()
    return json.dumps(await _run_blocking(api.list_generated_images, limit, offset), default=str)


@mcp.tool(structured_output=False)
async def get_engine_status() -> str:
    """Engine availability, model checkpoint status, capabilities, hardware, memory and active jobs."""
    api = get_api()
    return json.dumps(await _run_blocking(api.get_engine_status), default=str)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
