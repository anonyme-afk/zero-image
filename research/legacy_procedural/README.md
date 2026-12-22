# Retired v1 engine (procedural vector illustrations)

This directory contains the original ZERO-IMAGE v1 engine: a seeded procedural **vector
drawing** library (polygons, ellipses, gradients, OpenCV/Pillow rasterisation).  It was
audited and **rejected** as an image generation engine: it produced vector illustrations with
no learned representation, no optimisation from a random state and no training.

It is kept here for the historical record only.  It is **not imported by the package** and
is not connected to the MCP server or the generation pipeline.  The active engine is the
differentiable Gaussian-Latent Diffusion system in `src/zero_image/`.
