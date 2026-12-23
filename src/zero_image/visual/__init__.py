"""ZERO-IMAGE visual construction engine: scene DSL, parametric geometry, software 3D renderer."""
from zero_image.visual.scene import SceneStore, SceneError, new_scene, validate_scene, apply_operations
from zero_image.visual.renderer import render_scene, RenderResult

__all__ = ["SceneStore", "SceneError", "new_scene", "validate_scene", "apply_operations", "render_scene", "RenderResult"]
