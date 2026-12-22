"""Structured scene representation produced by the text-to-scene compiler."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from zero_image.rendering.color import RGB, rgb_to_hex


@dataclass
class SceneObject:
    kind: str
    attributes: list[str] = field(default_factory=list)
    color_name: str | None = None
    color: RGB | None = None
    position: tuple[float, float] | None = None
    scale: float = 1.0
    depth: float = 0.5
    rotation: float = 0.0
    count: int = 1
    relation: str | None = None
    anchor: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def has(self, *names: str) -> bool:
        s = set(self.attributes)
        return any(n in s for n in names)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.color is not None:
            d["color_hex"] = rgb_to_hex(self.color)
        return d


@dataclass
class TextOverlay:
    text: str
    position: str = "center"  # center | top | bottom | top_left | bottom_left
    style: str = "title"  # title | subtitle | caption
    size: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneSpec:
    prompt: str
    scene_type: str = "generic"
    objects: list[SceneObject] = field(default_factory=list)
    environment: str = "plain"
    time_of_day: str = "day"
    weather: str = "clear"
    lighting: str = "natural"
    style: str = "photorealistic"
    mood: str = "neutral"
    camera: str = "medium"
    accents: list[RGB] = field(default_factory=list)
    text_overlays: list[TextOverlay] = field(default_factory=list)
    effects: list[str] = field(default_factory=list)
    scene_keywords: list[str] = field(default_factory=list)
    negative_prompt: str | None = None
    seed: int = 0
    width: int = 512
    height: int = 512
    detail: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def aspect(self) -> float:
        return self.width / max(1, self.height)

    @property
    def hero(self) -> SceneObject | None:
        return self.objects[0] if self.objects else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "scene_type": self.scene_type,
            "environment": self.environment,
            "time_of_day": self.time_of_day,
            "weather": self.weather,
            "lighting": self.lighting,
            "style": self.style,
            "mood": self.mood,
            "camera": self.camera,
            "effects": self.effects,
            "scene_keywords": self.scene_keywords,
            "accents": [rgb_to_hex(c) for c in self.accents],
            "objects": [o.to_dict() for o in self.objects],
            "text_overlays": [t.to_dict() for t in self.text_overlays],
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
        }
