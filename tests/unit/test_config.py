import pytest
from zero_image.engine.config import GenerationConfig, normalize_quality, normalize_format, resolve_dimensions
from zero_image.engine.errors import ConfigError


def test_valid_config():
    c = GenerationConfig.from_dict({"prompt": "a red fox in a forest", "width": 256, "height": 256, "quality": "fast", "seed": 3})
    assert c.width == 256 and c.quality == "fast" and c.seed == 3


def test_aspect_ratio():
    c = GenerationConfig.from_dict({"prompt": "mountain landscape", "aspect_ratio": "16:9"})
    assert c.width == 512 and c.height == 288


def test_invalid_inputs():
    with pytest.raises(ConfigError):
        GenerationConfig.from_dict({"prompt": ""})
    with pytest.raises(ConfigError):
        GenerationConfig.from_dict({"prompt": "x", "width": 5000})
    with pytest.raises(ConfigError):
        GenerationConfig.from_dict({"prompt": "x", "quality": "extreme"})
    with pytest.raises(ConfigError):
        GenerationConfig.from_dict({"prompt": "x", "negative_prompt": "blurry"})
    with pytest.raises(ConfigError):
        GenerationConfig.from_dict({"prompt": "x", "unknown_param": 1})


def test_style_guidance_appended():
    c = GenerationConfig.from_dict({"prompt": "a castle", "style": "watercolor"})
    assert "watercolor" in c.effective_prompt()


def test_quality_and_format_aliases():
    assert normalize_quality("medium") == "balanced"
    assert normalize_format("jpg") == "jpeg"
