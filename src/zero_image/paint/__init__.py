"""ZERO-IMAGE blob painter: 2D LLM canvas programs + gradient-descent Gaussian blob painting."""
from zero_image.paint.canvas import CanvasError, execute_canvas_program, render_canvas, validate_canvas
from zero_image.paint.blobs import BlobPaintConfig, BlobPaintResult, paint_target

__all__ = ["CanvasError", "execute_canvas_program", "render_canvas", "validate_canvas",
           "BlobPaintConfig", "BlobPaintResult", "paint_target"]
