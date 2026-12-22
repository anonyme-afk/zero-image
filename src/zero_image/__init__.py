"""ZERO-IMAGE — an independent, from-scratch text-to-image engine and MCP server.

The engine is a Gaussian-Latent Diffusion system: a Gaussian-splat autoencoder trained
through our own differentiable Gaussian rasteriser, a from-scratch text encoder and latent
diffusion transformer, and a splat-refinement optimiser.  No external image generation
service and no pretrained image-generation weights are used.
"""

__version__ = "0.2.0"

from zero_image.engine.errors import (  # noqa: F401
    ZeroImageError, ConfigError, EngineError, JobCancelledError, JobNotFoundError,
    AssetNotFoundError, PathSecurityError,
)
