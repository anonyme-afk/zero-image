"""Art-directed palettes derived from time of day, weather, style and mood."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from zero_image.rendering.color import RGB, mix, saturate, shade, adjust_hsv, clamp01, luminance


@dataclass
class Palette:
    name: str
    sky_top: RGB
    sky_mid: RGB
    sky_horizon: RGB
    sun: RGB
    sun_glow: RGB
    cloud_light: RGB
    cloud_dark: RGB
    mountain_far: RGB
    mountain_mid: RGB
    mountain_near: RGB
    ground_top: RGB
    ground_bottom: RGB
    water: RGB
    water_deep: RGB
    water_highlight: RGB
    fog: RGB
    light: RGB
    ambient: RGB
    shadow: RGB
    accent: RGB
    accent2: RGB
    darkness: float  # 0 = bright day, 1 = deep night
    warmth: float  # -1 cool .. +1 warm
    saturation: float  # 1 = neutral

    def tinted(self, c: RGB, light_mix: float = 0.12) -> RGB:
        """Blend a base colour toward the scene key light for coherence."""
        return mix(c, self.light, light_mix)


def _base_palettes() -> dict[str, Palette]:
    return {
        "day": Palette(
            name="day",
            sky_top=(0.16, 0.40, 0.82), sky_mid=(0.38, 0.64, 0.94), sky_horizon=(0.80, 0.90, 0.98),
            sun=(1.0, 0.97, 0.86), sun_glow=(1.0, 0.92, 0.72),
            cloud_light=(0.98, 0.98, 1.0), cloud_dark=(0.62, 0.70, 0.84),
            mountain_far=(0.55, 0.66, 0.82), mountain_mid=(0.36, 0.48, 0.66), mountain_near=(0.22, 0.34, 0.46),
            ground_top=(0.36, 0.58, 0.30), ground_bottom=(0.14, 0.30, 0.14),
            water=(0.20, 0.48, 0.68), water_deep=(0.06, 0.22, 0.42), water_highlight=(0.85, 0.95, 1.0),
            fog=(0.78, 0.86, 0.95), light=(1.0, 0.96, 0.86), ambient=(0.55, 0.68, 0.88),
            shadow=(0.16, 0.22, 0.38), accent=(0.95, 0.55, 0.20), accent2=(0.20, 0.70, 0.85),
            darkness=0.0, warmth=0.2, saturation=1.05,
        ),
        "golden_hour": Palette(
            name="golden_hour",
            sky_top=(0.22, 0.26, 0.55), sky_mid=(0.78, 0.42, 0.46), sky_horizon=(1.0, 0.76, 0.42),
            sun=(1.0, 0.80, 0.46), sun_glow=(1.0, 0.62, 0.28),
            cloud_light=(1.0, 0.78, 0.55), cloud_dark=(0.48, 0.30, 0.46),
            mountain_far=(0.62, 0.44, 0.56), mountain_mid=(0.42, 0.28, 0.42), mountain_near=(0.24, 0.16, 0.28),
            ground_top=(0.52, 0.38, 0.22), ground_bottom=(0.18, 0.13, 0.12),
            water=(0.48, 0.32, 0.42), water_deep=(0.12, 0.10, 0.24), water_highlight=(1.0, 0.80, 0.50),
            fog=(0.92, 0.66, 0.50), light=(1.0, 0.74, 0.44), ambient=(0.60, 0.44, 0.58),
            shadow=(0.24, 0.14, 0.30), accent=(1.0, 0.60, 0.25), accent2=(0.85, 0.35, 0.55),
            darkness=0.25, warmth=0.85, saturation=1.15,
        ),
        "sunset": Palette(
            name="sunset",
            sky_top=(0.18, 0.14, 0.42), sky_mid=(0.78, 0.32, 0.44), sky_horizon=(1.0, 0.60, 0.30),
            sun=(1.0, 0.72, 0.38), sun_glow=(1.0, 0.48, 0.24),
            cloud_light=(1.0, 0.62, 0.48), cloud_dark=(0.36, 0.20, 0.42),
            mountain_far=(0.56, 0.34, 0.52), mountain_mid=(0.36, 0.22, 0.40), mountain_near=(0.20, 0.12, 0.26),
            ground_top=(0.44, 0.28, 0.24), ground_bottom=(0.14, 0.10, 0.14),
            water=(0.42, 0.24, 0.40), water_deep=(0.10, 0.08, 0.22), water_highlight=(1.0, 0.66, 0.40),
            fog=(0.88, 0.52, 0.46), light=(1.0, 0.60, 0.38), ambient=(0.52, 0.34, 0.58),
            shadow=(0.20, 0.10, 0.28), accent=(1.0, 0.50, 0.20), accent2=(0.95, 0.30, 0.55),
            darkness=0.4, warmth=0.8, saturation=1.2,
        ),
        "dawn": Palette(
            name="dawn",
            sky_top=(0.32, 0.42, 0.72), sky_mid=(0.72, 0.62, 0.80), sky_horizon=(1.0, 0.82, 0.72),
            sun=(1.0, 0.88, 0.74), sun_glow=(1.0, 0.72, 0.58),
            cloud_light=(1.0, 0.86, 0.82), cloud_dark=(0.56, 0.50, 0.72),
            mountain_far=(0.62, 0.60, 0.80), mountain_mid=(0.42, 0.42, 0.64), mountain_near=(0.24, 0.26, 0.44),
            ground_top=(0.40, 0.50, 0.40), ground_bottom=(0.16, 0.22, 0.22),
            water=(0.44, 0.52, 0.72), water_deep=(0.14, 0.18, 0.38), water_highlight=(1.0, 0.90, 0.82),
            fog=(0.88, 0.82, 0.90), light=(1.0, 0.84, 0.74), ambient=(0.58, 0.58, 0.82),
            shadow=(0.22, 0.22, 0.40), accent=(1.0, 0.64, 0.56), accent2=(0.62, 0.52, 0.88),
            darkness=0.2, warmth=0.45, saturation=1.0,
        ),
        "night": Palette(
            name="night",
            sky_top=(0.015, 0.025, 0.09), sky_mid=(0.04, 0.07, 0.20), sky_horizon=(0.09, 0.14, 0.32),
            sun=(0.82, 0.88, 1.0), sun_glow=(0.50, 0.62, 0.92),
            cloud_light=(0.36, 0.44, 0.66), cloud_dark=(0.08, 0.10, 0.22),
            mountain_far=(0.14, 0.18, 0.34), mountain_mid=(0.09, 0.12, 0.26), mountain_near=(0.04, 0.06, 0.14),
            ground_top=(0.08, 0.13, 0.16), ground_bottom=(0.02, 0.04, 0.07),
            water=(0.06, 0.12, 0.26), water_deep=(0.01, 0.03, 0.10), water_highlight=(0.70, 0.80, 1.0),
            fog=(0.12, 0.17, 0.32), light=(0.66, 0.76, 1.0), ambient=(0.16, 0.22, 0.42),
            shadow=(0.02, 0.03, 0.08), accent=(1.0, 0.72, 0.32), accent2=(0.35, 0.75, 0.95),
            darkness=0.9, warmth=-0.4, saturation=0.95,
        ),
        "overcast": Palette(
            name="overcast",
            sky_top=(0.42, 0.46, 0.52), sky_mid=(0.58, 0.62, 0.68), sky_horizon=(0.76, 0.79, 0.83),
            sun=(0.92, 0.93, 0.95), sun_glow=(0.80, 0.83, 0.88),
            cloud_light=(0.82, 0.84, 0.88), cloud_dark=(0.42, 0.46, 0.54),
            mountain_far=(0.56, 0.60, 0.68), mountain_mid=(0.40, 0.44, 0.52), mountain_near=(0.26, 0.30, 0.36),
            ground_top=(0.36, 0.44, 0.34), ground_bottom=(0.16, 0.20, 0.18),
            water=(0.34, 0.42, 0.50), water_deep=(0.14, 0.20, 0.28), water_highlight=(0.86, 0.90, 0.94),
            fog=(0.72, 0.76, 0.82), light=(0.88, 0.90, 0.94), ambient=(0.54, 0.58, 0.64),
            shadow=(0.18, 0.22, 0.28), accent=(0.72, 0.48, 0.30), accent2=(0.42, 0.58, 0.66),
            darkness=0.3, warmth=-0.15, saturation=0.75,
        ),
        "thunderstorm": Palette(
            name="thunderstorm",
            sky_top=(0.07, 0.07, 0.14), sky_mid=(0.14, 0.14, 0.26), sky_horizon=(0.24, 0.24, 0.38),
            sun=(0.72, 0.74, 0.92), sun_glow=(0.48, 0.50, 0.78),
            cloud_light=(0.40, 0.42, 0.56), cloud_dark=(0.08, 0.08, 0.16),
            mountain_far=(0.20, 0.22, 0.34), mountain_mid=(0.13, 0.15, 0.24), mountain_near=(0.07, 0.08, 0.14),
            ground_top=(0.12, 0.15, 0.16), ground_bottom=(0.04, 0.05, 0.07),
            water=(0.08, 0.11, 0.20), water_deep=(0.02, 0.03, 0.08), water_highlight=(0.70, 0.76, 0.95),
            fog=(0.20, 0.22, 0.34), light=(0.70, 0.74, 0.94), ambient=(0.20, 0.22, 0.36),
            shadow=(0.03, 0.04, 0.09), accent=(0.95, 0.85, 0.55), accent2=(0.55, 0.70, 1.0),
            darkness=0.78, warmth=-0.3, saturation=0.85,
        ),
        "neon": Palette(
            name="neon",
            sky_top=(0.03, 0.02, 0.10), sky_mid=(0.10, 0.04, 0.24), sky_horizon=(0.30, 0.08, 0.36),
            sun=(1.0, 0.35, 0.80), sun_glow=(0.70, 0.25, 0.95),
            cloud_light=(0.60, 0.30, 0.80), cloud_dark=(0.10, 0.06, 0.24),
            mountain_far=(0.24, 0.10, 0.40), mountain_mid=(0.14, 0.06, 0.28), mountain_near=(0.05, 0.03, 0.14),
            ground_top=(0.08, 0.06, 0.18), ground_bottom=(0.02, 0.02, 0.08),
            water=(0.10, 0.06, 0.26), water_deep=(0.02, 0.02, 0.10), water_highlight=(0.35, 0.95, 1.0),
            fog=(0.20, 0.10, 0.36), light=(0.95, 0.45, 0.95), ambient=(0.22, 0.16, 0.48),
            shadow=(0.02, 0.02, 0.08), accent=(1.0, 0.20, 0.75), accent2=(0.15, 0.90, 1.0),
            darkness=0.85, warmth=0.1, saturation=1.45,
        ),
        "space": Palette(
            name="space",
            sky_top=(0.01, 0.01, 0.04), sky_mid=(0.03, 0.03, 0.10), sky_horizon=(0.06, 0.04, 0.16),
            sun=(0.95, 0.95, 1.0), sun_glow=(0.55, 0.45, 0.95),
            cloud_light=(0.60, 0.40, 0.90), cloud_dark=(0.12, 0.06, 0.30),
            mountain_far=(0.20, 0.14, 0.36), mountain_mid=(0.12, 0.08, 0.26), mountain_near=(0.05, 0.03, 0.14),
            ground_top=(0.10, 0.08, 0.16), ground_bottom=(0.02, 0.02, 0.06),
            water=(0.08, 0.06, 0.20), water_deep=(0.02, 0.01, 0.08), water_highlight=(0.70, 0.60, 1.0),
            fog=(0.14, 0.10, 0.30), light=(0.80, 0.78, 1.0), ambient=(0.18, 0.16, 0.36),
            shadow=(0.01, 0.01, 0.05), accent=(0.95, 0.35, 0.75), accent2=(0.30, 0.80, 1.0),
            darkness=0.95, warmth=-0.1, saturation=1.2,
        ),
        "studio": Palette(
            name="studio",
            sky_top=(0.10, 0.10, 0.12), sky_mid=(0.20, 0.20, 0.23), sky_horizon=(0.32, 0.32, 0.36),
            sun=(1.0, 0.98, 0.94), sun_glow=(0.90, 0.86, 0.80),
            cloud_light=(0.90, 0.90, 0.92), cloud_dark=(0.30, 0.30, 0.34),
            mountain_far=(0.30, 0.30, 0.34), mountain_mid=(0.24, 0.24, 0.28), mountain_near=(0.16, 0.16, 0.20),
            ground_top=(0.28, 0.28, 0.32), ground_bottom=(0.10, 0.10, 0.13),
            water=(0.20, 0.20, 0.24), water_deep=(0.08, 0.08, 0.12), water_highlight=(0.95, 0.95, 0.98),
            fog=(0.24, 0.24, 0.28), light=(1.0, 0.97, 0.92), ambient=(0.44, 0.44, 0.50),
            shadow=(0.06, 0.06, 0.09), accent=(0.95, 0.65, 0.25), accent2=(0.30, 0.70, 0.90),
            darkness=0.55, warmth=0.1, saturation=0.9,
        ),
    }


def build_palette(
    *,
    time_of_day: str = "day",
    weather: str = "clear",
    style: str = "photorealistic",
    mood: str = "neutral",
    scene_type: str = "generic",
    accents: Iterable[RGB] | None = None,
) -> Palette:
    """Compose a palette from base presets + modifiers."""
    bases = _base_palettes()
    key = time_of_day if time_of_day in bases else "day"
    if scene_type == "product":
        key = "studio"
    if scene_type in ("space", "scifi") and time_of_day in ("night", "space"):
        key = "space"
    if style in ("cyberpunk", "synthwave", "neon") and time_of_day in ("night", "dusk", "sunset"):
        key = "neon"
    p = replace(bases[key])

    # --- weather -----------------------------------------------------------
    if weather in ("rain", "storm", "thunderstorm"):
        p.saturation *= 0.82
        p.darkness = clamp01(p.darkness + 0.18)
        p.sky_top = mix(p.sky_top, (0.06, 0.07, 0.13), 0.35)
        p.sky_mid = mix(p.sky_mid, (0.14, 0.15, 0.24), 0.3)
        p.sky_horizon = mix(p.sky_horizon, (0.24, 0.26, 0.36), 0.25)
        p.water_highlight = mix(p.water_highlight, (0.75, 0.82, 0.98), 0.4)
    elif weather in ("snow", "blizzard"):
        p.sky_top = mix(p.sky_top, (0.62, 0.70, 0.82), 0.45)
        p.sky_mid = mix(p.sky_mid, (0.74, 0.80, 0.88), 0.45)
        p.sky_horizon = mix(p.sky_horizon, (0.88, 0.91, 0.95), 0.45)
        p.ground_top = mix(p.ground_top, (0.88, 0.91, 0.96), 0.75)
        p.ground_bottom = mix(p.ground_bottom, (0.70, 0.76, 0.86), 0.7)
        p.saturation *= 0.8
        p.darkness = max(0.0, p.darkness - 0.15)
    elif weather == "fog":
        p.fog = mix(p.fog, p.sky_horizon, 0.4)
        p.saturation *= 0.8
    elif weather == "clouds":
        p.saturation *= 0.95

    # --- mood --------------------------------------------------------------
    m = (mood or "").lower()
    if any(k in m for k in ("dramatic", "epic", "intense", "ominous")):
        p.darkness = clamp01(p.darkness + 0.08)
        p.saturation *= 1.08
    if any(k in m for k in ("serene", "calm", "peaceful", "dreamy")):
        p.saturation *= 0.92
        p.darkness = max(0.0, p.darkness - 0.05)
    if any(k in m for k in ("dark", "gloomy", "melancholy", "mysterious")):
        p.darkness = clamp01(p.darkness + 0.12)
        p.saturation *= 0.9
    if any(k in m for k in ("vibrant", "colorful", "vivid", "joyful")):
        p.saturation *= 1.18

    # --- style -------------------------------------------------------------
    st = (style or "").lower()
    if st == "anime":
        p.saturation *= 1.25
        p.darkness = max(0.0, p.darkness - 0.08)
        p.sky_top = adjust_hsv(p.sky_top, 0.0, 0.15, 0.05)
        p.sky_mid = adjust_hsv(p.sky_mid, 0.0, 0.15, 0.08)
    elif st == "watercolor":
        p.saturation *= 0.72
        for f in ("sky_top", "sky_mid", "sky_horizon", "mountain_far", "mountain_mid", "mountain_near",
                  "ground_top", "ground_bottom", "water", "water_deep", "cloud_light", "cloud_dark"):
            setattr(p, f, mix(getattr(p, f), (0.96, 0.94, 0.88), 0.22))
    elif st == "oil_painting":
        p.saturation *= 1.1
        p.warmth += 0.15
    elif st == "noir":
        p.saturation = 0.05
    elif st == "pastel":
        p.saturation *= 0.7
        for f in ("sky_top", "sky_mid", "sky_horizon", "mountain_far", "mountain_mid", "mountain_near",
                  "ground_top", "ground_bottom", "water", "water_deep"):
            setattr(p, f, mix(getattr(p, f), (0.95, 0.90, 0.95), 0.25))
        p.darkness = max(0.0, p.darkness - 0.15)
    elif st in ("cyberpunk", "synthwave", "neon"):
        p.saturation *= 1.2
    elif st == "minimalist":
        p.saturation *= 0.8
    elif st == "pixel_art":
        p.saturation *= 1.15
    elif st == "fantasy":
        p.saturation *= 1.12

    # --- accents from prompt ------------------------------------------------
    if accents:
        acc = [c for c in accents if c is not None]
        if acc:
            p.accent = acc[0]
            p.accent2 = acc[1] if len(acc) > 1 else adjust_hsv(acc[0], 0.45, 0.0, 0.05)

    # keep sky/horizon coherent
    if luminance(p.sky_top) < luminance(p.sky_horizon):
        pass  # expected: darker zenith
    return p
