"""ZERO-IMAGE — a model-agnostic visual construction and 3D rendering engine with an MCP server.

The connected LLM is the creative brain: it designs the image and writes a scene (JSON DSL or a
sandboxed Python scene program) through MCP.  ZERO-IMAGE is the visual engine: it builds meshes
from parametric generators (loft, lathe, tube, extrude, heightfield, ...), applies PBR-ish
materials and procedural textures, sets up directional/point lights, procedural sky and clouds,
displaced ocean water with reflections and foam, rasterises a z-buffered G-buffer in numpy and
renders real raster pixels (no SVG, no external image API, no pretrained image generator).

Earlier Gaussian-Latent Diffusion experiments (differentiable Gaussian rasteriser, splat
autoencoder, latent diffusion, splat refinement) are preserved in the repository as optional /
experimental components.
"""

__version__ = "0.3.0"

from zero_image.engine.errors import (  # noqa: F401
    ZeroImageError, ConfigError, EngineError, JobCancelledError, JobNotFoundError,
    AssetNotFoundError, PathSecurityError,
)
