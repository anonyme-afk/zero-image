"""Scene synthesizer: SceneSpec → layered procedural image.

Decides composition (horizon, light position), draws the environment, places every object
according to its spatial relation, merges accessories onto figures, applies effects and
typography.  Returns a float32 Canvas ready for the splat optimiser and neural polish.
"""

from __future__ import annotations

import numpy as np

from zero_image.engine.rng import make_rng
from zero_image.procedural import abstract as absart
from zero_image.procedural import architecture as arch
from zero_image.procedural import effects as fx
from zero_image.procedural import environment as env
from zero_image.procedural import figures, objects, vegetation
from zero_image.procedural.animals import draw_animal
from zero_image.procedural.text_overlay import draw_text_overlays
from zero_image.procedural.util import RenderContext, glow, soft_shadow
from zero_image.rendering.canvas import Canvas
from zero_image.rendering.color import RGB, mix, shade
from zero_image.rendering.palette import build_palette
from zero_image.text.scene_spec import SceneObject, SceneSpec

VEGETATION = {"tree", "pine", "palm", "cactus", "flower", "mushroom", "bush", "rock"}
ARCHITECTURE = {"castle", "house", "tower", "lighthouse", "windmill", "temple", "pagoda", "church", "bridge",
                "pyramid", "skyscraper", "ruins", "statue", "fountain", "gate", "wall"}
ANIMALS = {"cat", "dog", "fox", "wolf", "lion", "tiger", "bear", "panda", "rabbit", "deer", "horse", "cow", "sheep",
           "elephant", "giraffe", "monkey", "mouse", "squirrel", "hedgehog", "raccoon", "owl", "eagle", "bird",
           "penguin", "swan", "duck", "parrot", "flamingo", "peacock", "hummingbird", "butterfly", "bee", "fish",
           "shark", "whale", "dolphin", "octopus", "turtle", "snake", "frog", "dragon", "dinosaur", "spider", "crab",
           "jellyfish", "phoenix", "griffin", "scorpion", "snail"}
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle", "boat", "ship", "airplane", "train", "rocket", "balloon", "kite"}
FOOD = {"cake", "pizza", "burger", "fruit", "sushi", "bread"}
PROPS = {"bottle", "mug", "vase", "book", "lamp", "candle", "clock", "camera", "phone", "laptop", "headphones",
         "sneaker", "hat", "sword", "chest", "key", "umbrella", "chair", "table", "guitar", "tent", "campfire",
         "crystal", "crystalball", "portal", "planet", "map"}

# typical drawn height (fraction of canvas height) for a hero object of each kind
HERO_HEIGHT = {
    "castle": 0.46, "house": 0.30, "tower": 0.42, "lighthouse": 0.46, "windmill": 0.36, "temple": 0.34,
    "pagoda": 0.42, "church": 0.36, "bridge": 0.22, "pyramid": 0.42, "skyscraper": 0.55, "ruins": 0.32,
    "statue": 0.34, "fountain": 0.22, "gate": 0.30, "wall": 0.2,
    "tree": 0.42, "pine": 0.42, "palm": 0.44, "cactus": 0.24, "flower": 0.14, "mushroom": 0.14, "bush": 0.12,
    "rock": 0.14,
    "cat": 0.22, "dog": 0.26, "fox": 0.26, "wolf": 0.28, "lion": 0.30, "tiger": 0.30, "bear": 0.34, "panda": 0.32,
    "rabbit": 0.16, "deer": 0.32, "horse": 0.34, "cow": 0.30, "sheep": 0.24, "elephant": 0.36, "giraffe": 0.46,
    "monkey": 0.22, "mouse": 0.10, "squirrel": 0.14, "hedgehog": 0.12, "raccoon": 0.18, "owl": 0.18, "eagle": 0.20,
    "bird": 0.12, "penguin": 0.24, "swan": 0.22, "duck": 0.14, "parrot": 0.16, "flamingo": 0.28, "peacock": 0.26,
    "hummingbird": 0.08, "butterfly": 0.07, "bee": 0.05, "fish": 0.14, "shark": 0.20, "whale": 0.26, "dolphin": 0.20,
    "octopus": 0.22, "turtle": 0.14, "snake": 0.18, "frog": 0.10, "dragon": 0.36, "dinosaur": 0.32, "spider": 0.10,
    "crab": 0.12, "jellyfish": 0.20, "phoenix": 0.36, "griffin": 0.34, "scorpion": 0.10, "snail": 0.08,
    "car": 0.20, "truck": 0.26, "bus": 0.24, "motorcycle": 0.18, "bicycle": 0.18, "boat": 0.16, "ship": 0.28,
    "airplane": 0.24, "train": 0.26, "rocket": 0.42, "balloon": 0.36, "kite": 0.24,
    "bottle": 0.42, "mug": 0.30, "vase": 0.36, "book": 0.22, "lamp": 0.36, "candle": 0.28, "clock": 0.32,
    "camera": 0.26, "phone": 0.36, "laptop": 0.26, "headphones": 0.30, "sneaker": 0.22, "hat": 0.22,
    "sword": 0.42, "chest": 0.26, "key": 0.22, "umbrella": 0.36, "chair": 0.30, "table": 0.24, "guitar": 0.42,
    "tent": 0.28, "campfire": 0.18, "crystal": 0.32, "crystalball": 0.32, "portal": 0.42, "planet": 0.44,
    "map": 0.22,
    "cake": 0.26, "pizza": 0.16, "burger": 0.22, "fruit": 0.20, "sushi": 0.18, "bread": 0.18,
    "person": 0.64,
}

SMALL_ANIMALS = {"mouse", "squirrel", "hedgehog", "rabbit", "bird", "hummingbird", "butterfly", "bee", "frog", "snail", "crab"}
FLYING = {"butterfly", "bee", "hummingbird", "dragon", "phoenix", "griffin", "airplane", "rocket", "balloon", "kite", "ufo"}


# ------------------------------------------------------------------------ palette
def _palette_for(spec: SceneSpec):
    st, env_name = spec.scene_type, spec.environment
    time_of_day = spec.time_of_day
    if env_name == "space" and time_of_day == "day":
        time_of_day = "night"
    if st == "scifi" and env_name == "space":
        time_of_day = "space" if time_of_day == "day" else time_of_day
    pal = build_palette(
        time_of_day=time_of_day, weather=spec.weather, style=spec.style, mood=spec.mood,
        scene_type=st, accents=spec.accents,
    )
    if env_name == "space":
        from zero_image.rendering.palette import _base_palettes

        pal = _base_palettes()["space"]
        if spec.accents:
            pal.accent = spec.accents[0]
            pal.accent2 = spec.accents[1] if len(spec.accents) > 1 else pal.accent2
    if st == "product" or env_name == "studio":
        from zero_image.rendering.palette import _base_palettes

        pal = _base_palettes()["studio"]
        if spec.accents:
            pal.accent = spec.accents[0]
            if len(spec.accents) > 1:
                pal.accent2 = spec.accents[1]
    return pal


# ------------------------------------------------------------------------ helpers
def _place_person_accessories(hero: SceneObject, others: list[SceneObject]) -> list[SceneObject]:
    """Merge wearable/holdable objects into a person hero."""
    if hero.kind != "person":
        return others
    remaining = []
    for o in others:
        if o.relation in ("above", "inside", "beside", "left_of", "right_of", "front_of") and o.kind in PROPS | VEGETATION:
            pass
        if o.kind == "hat":
            if "wearing_hat" not in hero.attributes:
                hero.attributes.append("wearing_hat")
            continue
        if o.kind == "sword":
            hero.extra.setdefault("holding", "sword")
            continue
        if o.kind == "lamp" and o.extra.get("subtype") == "lantern":
            hero.extra.setdefault("holding", "lantern")
            continue
        if o.kind in ("book", "umbrella", "crystalball"):
            hero.extra.setdefault("holding", o.kind)
            continue
        if o.kind == "flower" and o.relation in ("beside", "inside", None):
            # a single flower can be held; many flowers stay in the scene
            if o.count == 1 and "flower" not in str(hero.extra.get("holding", "")):
                hero.extra.setdefault("holding", "flower")
                continue
        remaining.append(o)
    return remaining


def _draw_object(ctx: RenderContext, obj: SceneObject, x: float, y: float, h: float, rng) -> None:
    kind = obj.kind
    if kind == "person":
        figures.draw_person(ctx, obj, x, y, h, rng, bust=False)
    elif kind in VEGETATION:
        fn = {
            "tree": vegetation.draw_tree, "pine": vegetation.draw_pine, "palm": vegetation.draw_palm,
            "cactus": vegetation.draw_cactus, "flower": vegetation.draw_flower, "mushroom": vegetation.draw_mushroom,
            "bush": vegetation.draw_bush, "rock": vegetation.draw_rock,
        }[kind]
        fn(ctx, obj, x, y, h, rng)
    elif kind in ARCHITECTURE:
        fn = {
            "castle": arch.draw_castle, "house": arch.draw_house, "tower": arch.draw_tower,
            "lighthouse": arch.draw_lighthouse, "windmill": arch.draw_windmill, "temple": arch.draw_temple,
            "pagoda": arch.draw_pagoda, "church": arch.draw_church, "bridge": arch.draw_bridge,
            "pyramid": arch.draw_pyramid, "skyscraper": arch.draw_skyscraper, "ruins": arch.draw_ruins,
            "statue": arch.draw_statue, "fountain": arch.draw_fountain, "gate": arch.draw_gate, "wall": arch.draw_wall,
        }[kind]
        fn(ctx, obj, x, y, h, rng)
    elif kind in ANIMALS:
        draw_animal(ctx, obj, x, y, h, rng)
    elif kind in VEHICLES:
        objects.draw_vehicle(ctx, obj, x, y, h, rng)
    elif kind in FOOD:
        objects.draw_food(ctx, obj, x, y, h, rng)
    elif kind in PROPS:
        objects.draw_prop(ctx, obj, x, y, h, rng)
    else:
        objects.draw_generic(ctx, obj, x, y, h, rng)


def _hero_anchor(ctx: RenderContext, hero: SceneObject | None) -> dict:
    """Default anchor {x, y, h} for the hero, by scene type."""
    st = ctx.spec.scene_type
    a = {"x": 0.5, "y": 0.86, "h": 0.32}
    if hero is not None:
        a["h"] = HERO_HEIGHT.get(hero.kind, 0.30) * (hero.scale if hero.scale else 1.0)
    if st == "landscape":
        a.update(x=0.5, y=0.88)
        if hero is not None and hero.kind in ("tree", "pine", "palm"):
            a["h"] = 0.46 * hero.scale
            a["y"] = 0.86
        if hero is not None and hero.kind in ("house", "castle", "tower", "windmill", "lighthouse"):
            a["y"] = 0.80
    elif st == "architecture":
        a.update(x=0.5, y=0.84)
    elif st == "animal":
        a.update(x=0.48, y=0.84)
        if hero is not None and hero.kind in SMALL_ANIMALS:
            a["y"] = 0.86
    elif st == "character":
        a.update(x=0.5, y=0.93, h=0.70 * (hero.scale if hero else 1.0))
    elif st == "vehicle":
        if hero is not None and hero.kind in ("ship", "boat"):
            a.update(x=0.5, y=0.80, h=HERO_HEIGHT.get(hero.kind, 0.2) * hero.scale)
        elif hero is not None and hero.kind in ("airplane", "rocket", "balloon", "kite"):
            a.update(x=0.5, y=0.58, h=HERO_HEIGHT.get(hero.kind, 0.3) * hero.scale)
        else:
            a.update(x=0.5, y=0.86, h=0.22 * (hero.scale if hero else 1.0))
    elif st == "fantasy":
        a.update(x=0.46, y=0.86)
        if hero is not None and hero.kind in ("dragon", "phoenix", "griffin"):
            a.update(x=0.42, y=0.50, h=0.40 * hero.scale)
    elif st == "scifi":
        a.update(x=0.48, y=0.80)
        if hero is not None and hero.kind in ("rocket", "planet", "portal"):
            a.update(x=0.52, y=0.62, h=HERO_HEIGHT.get(hero.kind, 0.4) * hero.scale)
    elif st == "still_life":
        a.update(x=0.5, y=0.74)
    elif st == "product":
        a.update(x=0.5, y=0.74, h=0.44 * (hero.scale if hero else 1.0))
    elif st == "generic":
        a.update(x=0.5, y=0.82)
    if hero is not None:
        comp = hero.extra.get("composition")
        if comp == "left":
            a["x"] = 0.32
        elif comp == "right":
            a["x"] = 0.68
        elif comp == "center":
            a["x"] = 0.5
    return a


def _relation_offset(rel: str | None, anchor: dict) -> tuple[float, float, float]:
    """Return (dx, dy, scale) for a related object relative to its anchor."""
    if rel == "left_of":
        return -0.24, 0.0, 0.82
    if rel == "right_of":
        return 0.24, 0.0, 0.82
    if rel == "behind":
        return 0.05, -0.03, 0.6
    if rel == "front_of":
        return -0.06, 0.02, 1.12
    if rel == "above":
        return 0.0, -anchor["h"] * 0.9, 0.55
    if rel == "below":
        return 0.0, anchor["h"] * 0.35, 0.6
    if rel == "beside":
        return 0.26, 0.0, 0.8
    if rel == "background":
        return 0.0, -0.05, 0.45
    if rel == "foreground":
        return 0.0, 0.04, 1.15
    if rel == "inside":
        return 0.0, 0.0, 0.0  # handled by caller
    return 0.0, 0.0, 0.8


# ---------------------------------------------------------------------- environments
def _draw_sky_and_celestial(ctx: RenderContext) -> None:
    spec, pal = ctx.spec, ctx.palette
    env.draw_sky(ctx)
    hz = ctx.horizon
    night = pal.darkness > 0.55
    if spec.environment == "space":
        return
    if night:
        env.draw_moon(ctx, ctx.light_pos[0], ctx.light_pos[1], radius=0.045 if spec.time_of_day == "night" else 0.03)
    else:
        sun_y = ctx.light_pos[1]
        env.draw_sun(ctx, ctx.light_pos[0], sun_y, radius=0.055 if spec.time_of_day in ("sunset", "golden_hour") else 0.045,
                     glow_radius=0.55 if spec.time_of_day in ("sunset", "golden_hour") else 0.42,
                     rays=spec.lighting == "volumetric")
    # clouds
    cov = {"clear": 0.28, "clouds": 0.55, "rain": 0.72, "thunderstorm": 0.86, "snow": 0.6, "fog": 0.45}.get(spec.weather, 0.3)
    if spec.time_of_day in ("sunset", "golden_hour", "dawn"):
        cov = max(cov, 0.42)
    if spec.weather in ("thunderstorm", "rain"):
        env.draw_clouds(ctx, hz, coverage=cov, stormy=True, layers=2)
    else:
        env.draw_clouds(ctx, hz, coverage=cov, stormy=False, layers=2)


def _draw_landscape_env(ctx: RenderContext, for_background: bool = False) -> None:
    spec = ctx.spec
    e = spec.environment
    hz = ctx.horizon
    if e == "space":
        env.draw_space(ctx)
        return
    if e == "abstract":
        absart.render_abstract(ctx)
        return
    if e == "cave":
        env.draw_cave(ctx)
        return
    if e == "underwater":
        env.draw_underwater(ctx)
        return
    if e == "interior":
        env.draw_interior(ctx)
        return
    if e == "studio":
        env.draw_studio_backdrop(ctx)
        return
    if e == "plain":
        env.draw_plain_backdrop(ctx)
        return
    _draw_sky_and_celestial(ctx)
    if e == "mountains":
        env.draw_mountains(ctx, hz, layers=3 if not for_background else 2, snow=0.55)
        env.draw_ground(ctx, hz, kind="hills")
    elif e == "hills":
        env.draw_hills(ctx, hz, layers=3)
        env.draw_ground(ctx, hz, kind="meadow")
    elif e == "ocean":
        env.draw_water(ctx, hz, reflection=0.75)
    elif e == "beach":
        env.draw_beach(ctx, hz)
    elif e == "lake":
        env.draw_mountains(ctx, hz, layers=2, snow=0.5)
        env.draw_hills(ctx, hz, layers=1)
        env.draw_water(ctx, hz, reflection=0.7)
    elif e == "river":
        env.draw_mountains(ctx, hz, layers=2, snow=0.4)
        env.draw_hills(ctx, hz, layers=2)
        env.draw_ground(ctx, hz, kind="meadow")
        # river band from horizon to bottom
        pts = [(0.5 - 0.03, hz + 0.01), (0.5 + 0.03, hz + 0.01), (0.78, 1.02), (0.25, 1.02)]
        from zero_image.procedural.util import mask_gradient, poly_mask

        m = poly_mask(ctx.canvas, pts, feather=2.5)
        mask_gradient(ctx.canvas, m, mix(ctx.palette.water, ctx.palette.sky_horizon, 0.4), ctx.palette.water_deep, 0.9)
    elif e == "waterfall":
        env.draw_mountains(ctx, hz, layers=2, snow=0.3)
        env.draw_ridge_layer(ctx, hz + 0.02, 0.22, mix(ctx.palette.mountain_mid, ctx.palette.ground_top, 0.4), ctx.palette.ground_bottom,
                             snow=0.0, cells=5, octaves=5, salt=31, sharpness=0.8)
        # waterfall strip
        for k in range(3):
            x0 = 0.46 + k * 0.03
            m = env._region_mask(ctx.canvas, hz - 0.18, hz + 0.2) if hasattr(env, "_region_mask") else None
            pts = [(x0, hz - 0.16), (x0 + 0.035, hz - 0.16), (x0 + 0.05, hz + 0.12), (x0 - 0.015, hz + 0.12)]
            from zero_image.procedural.util import poly_mask

            mm = poly_mask(ctx.canvas, pts, feather=2.0)
            ctx.canvas.paint_mask(mm, mix(ctx.palette.water_highlight, (1, 1, 1), 0.4), 0.55 - k * 0.1, "screen")
        env.draw_water(ctx, hz + 0.1, reflection=0.3)
        # foam
        from zero_image.procedural.util import soft_shadow

        soft_shadow(ctx.canvas, 0.5, hz + 0.12, 0.16, 0.035, 0.4, (0.95, 0.97, 1.0))
    elif e == "forest":
        env.draw_mountains(ctx, hz, layers=1, snow=0.3)
        env.draw_forest_background(ctx, hz, layers=3)
        env.draw_ground(ctx, hz, kind="forest")
    elif e == "desert":
        env.draw_ridge_layer(ctx, hz, 0.18, mix(ctx.palette.ground_top, ctx.palette.sun, 0.4), ctx.palette.ground_bottom, None,
                             snow=0.0, cells=3, octaves=4, salt=41)
        env.draw_ground(ctx, hz, kind="desert")
    elif e == "meadow":
        env.draw_hills(ctx, hz, layers=2)
        env.draw_ground(ctx, hz, kind="meadow")
    elif e == "snow":
        env.draw_mountains(ctx, hz, layers=3, snow=0.9)
        env.draw_ground(ctx, hz, kind="snow")
    elif e == "canyon":
        env.draw_ridge_layer(ctx, hz, 0.34, mix(ctx.palette.ground_top, ctx.palette.sun, 0.35), ctx.palette.ground_bottom, ctx.palette.sun,
                             snow=0.0, cells=4, octaves=5, salt=51, sharpness=0.85)
        env.draw_ridge_layer(ctx, hz, 0.24, mix(ctx.palette.mountain_mid, ctx.palette.accent, 0.25), ctx.palette.ground_bottom, ctx.palette.sun,
                             snow=0.0, cells=5, octaves=5, salt=52, sharpness=0.9)
        env.draw_ground(ctx, hz, kind="rock", top_color=mix(ctx.palette.ground_top, ctx.palette.accent, 0.25),
                        bottom_color=mix(ctx.palette.ground_bottom, ctx.palette.shadow, 0.3))
    elif e == "island":
        env.draw_water(ctx, hz, reflection=0.7)
        # island silhouette
        env.draw_ridge_layer(ctx, hz, 0.07, mix(ctx.palette.ground_top, ctx.palette.fog, 0.2), ctx.palette.ground_bottom,
                             snow=0.0, cells=3, octaves=4, salt=61)
    else:
        env.draw_hills(ctx, hz, layers=2)
        env.draw_ground(ctx, hz, kind="hills")


def _draw_city_env(ctx: RenderContext) -> None:
    spec, pal = ctx.spec, ctx.palette
    hz = ctx.horizon
    _draw_sky_and_celestial(ctx)
    neon = spec.style in ("cyberpunk", "synthwave", "neon") or spec.lighting == "neon"
    env.draw_skyline(ctx, hz, layers=3, neon=neon)
    # street / ground
    wet = spec.weather in ("rain", "thunderstorm")
    ground_top = mix(pal.ground_top, pal.mountain_near, 0.5)
    ground_bot = mix(pal.ground_bottom, pal.shadow, 0.4)
    ctx.canvas.gradient([ground_top, ground_bot], "vertical", bounds=(0.0, hz, 1.0, 1.0))
    # perspective street markings / reflections
    if wet:
        rng = ctx.sub_rng("wet")
        for _ in range(30):
            x = rng.uniform(0.05, 0.95)
            y = rng.uniform(hz + 0.02, 0.98)
            col = rng.choice(np.array([pal.accent, pal.accent2, (1.0, 0.8, 0.4)], dtype=np.float32))
            col = tuple(float(c) for c in col)
            ctx.canvas.line(x, y, x + rng.uniform(-0.01, 0.01), y + rng.uniform(0.03, 0.09), col, rng.uniform(0.006, 0.018), opacity=rng.uniform(0.15, 0.4), mode="screen")
    if spec.lighting == "neon" or neon:
        # street glow reflections at horizon
        glow(ctx.canvas, 0.5, hz, 0.7, pal.accent, 0.25, "screen", power=2.0)


def _draw_portrait_background(ctx: RenderContext) -> None:
    spec = ctx.spec
    e = spec.environment
    if e in ("city",):
        _draw_city_env(ctx)
        ctx.canvas.blur(ctx.canvas.h * 0.012)
    elif e == "space":
        env.draw_space(ctx)
    elif e == "interior":
        env.draw_interior(ctx)
    elif e in ("forest", "meadow", "hills", "mountains", "snow", "beach", "lake", "ocean", "desert"):
        _draw_landscape_env(ctx)
        ctx.canvas.blur(ctx.canvas.h * 0.008)
    else:
        env.draw_plain_backdrop(ctx, portrait=True)


# ------------------------------------------------------------------------ scene types
def _compose_landscape(ctx: RenderContext) -> None:
    _draw_landscape_env(ctx)
    objs = ctx.spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    _place_and_draw(ctx, objs, anchor)


def _compose_architecture(ctx: RenderContext) -> None:
    spec = ctx.spec
    hz = ctx.horizon
    _draw_sky_and_celestial(ctx)
    if spec.environment in ("hills", "meadow", "forest", "mountains", "snow"):
        if spec.environment == "mountains":
            env.draw_mountains(ctx, hz, layers=2, snow=0.55)
        elif spec.environment == "forest":
            env.draw_forest_background(ctx, hz, layers=2)
        else:
            env.draw_hills(ctx, hz, layers=2)
        env.draw_ground(ctx, hz, kind="meadow" if spec.environment != "snow" else "snow")
    elif spec.environment in ("ocean", "beach", "lake", "island"):
        env.draw_water(ctx, hz, reflection=0.7)
    elif spec.environment == "desert":
        env.draw_ground(ctx, hz, kind="desert")
    elif spec.environment == "space":
        env.draw_space(ctx)
    else:
        env.draw_ground(ctx, hz, kind="hills")
    objs = ctx.spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    _place_and_draw(ctx, objs, anchor)


def _compose_city(ctx: RenderContext) -> None:
    _draw_city_env(ctx)
    objs = ctx.spec.objects
    if objs:
        anchor = _hero_anchor(ctx, objs[0])
        anchor["y"] = 0.88
        _place_and_draw(ctx, objs, anchor)


def _compose_character(ctx: RenderContext) -> None:
    spec = ctx.spec
    e = spec.environment
    if e in ("plain", "studio", "abstract"):
        env.draw_plain_backdrop(ctx)
        # ground plane
        hz = ctx.horizon
        ctx.canvas.gradient([mix(ctx.palette.ground_top, ctx.palette.fog, 0.35), mix(ctx.palette.ground_bottom, ctx.palette.shadow, 0.3)],
                            "vertical", bounds=(0.0, hz, 1.0, 1.0))
    elif e == "city":
        _draw_city_env(ctx)
    elif e == "interior":
        env.draw_interior(ctx)
    elif e == "space":
        env.draw_space(ctx)
    elif e == "cave":
        env.draw_cave(ctx)
    else:
        _draw_landscape_env(ctx)
    objs = list(spec.objects)
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    if hero is not None:
        others = _place_person_accessories(hero, objs[1:])
        _place_and_draw(ctx, [hero] + others, anchor)
    else:
        _place_and_draw(ctx, objs, anchor)


def _compose_animal(ctx: RenderContext) -> None:
    spec = ctx.spec
    e = spec.environment
    if e in ("underwater",):
        env.draw_underwater(ctx)
    elif e == "plain":
        env.draw_plain_backdrop(ctx)
        ctx.canvas.gradient([mix(ctx.palette.ground_top, ctx.palette.fog, 0.3), ctx.palette.ground_bottom], "vertical", bounds=(0.0, ctx.horizon, 1.0, 1.0))
    else:
        _draw_landscape_env(ctx)
    objs = spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    if hero is not None and hero.kind in FLYING and e not in ("underwater",):
        anchor["y"] = 0.45
    if hero is not None and hero.kind in ("fish", "shark", "whale", "dolphin", "octopus", "turtle", "jellyfish", "crab") and e == "underwater":
        anchor["y"] = 0.55
    _place_and_draw(ctx, objs, anchor)


def _compose_vehicle(ctx: RenderContext) -> None:
    spec = ctx.spec
    hero = spec.objects[0] if spec.objects else None
    kind = hero.kind if hero else "car"
    e = spec.environment
    if kind in ("ship", "boat"):
        if e in ("ocean", "lake", "beach", "island"):
            _draw_landscape_env(ctx)
        else:
            ctx.horizon = 0.56
            _draw_sky_and_celestial(ctx)
            env.draw_mountains(ctx, ctx.horizon, layers=2, snow=0.4)
            env.draw_water(ctx, ctx.horizon, reflection=0.7)
    elif kind in ("airplane", "rocket", "balloon", "kite"):
        if e == "space":
            env.draw_space(ctx)
        else:
            ctx.horizon = 0.7
            _draw_sky_and_celestial(ctx)
            if e in ("mountains", "hills", "meadow", "forest"):
                env.draw_hills(ctx, ctx.horizon, layers=2)
                env.draw_ground(ctx, ctx.horizon, kind="meadow")
    else:
        if e in ("city",):
            _draw_city_env(ctx)
        elif e in ("ocean", "beach", "lake", "island"):
            _draw_landscape_env(ctx)
            from zero_image.procedural import environment as E

            # coastal road strip
            pts = [(-0.05, 0.92), (1.05, 0.86), (1.05, 1.02), (-0.05, 1.02)]
            from zero_image.procedural.util import poly_mask

            m = poly_mask(ctx.canvas, pts, feather=2.0)
            ctx.canvas.paint_mask(m, mix((0.25, 0.25, 0.28), ctx.palette.shadow, 0.3), 0.9)
        elif e in ("plain", "studio"):
            ctx.horizon = 0.66
            _draw_sky_and_celestial(ctx)
            env.draw_hills(ctx, ctx.horizon, layers=1)
            env.draw_ground(ctx, ctx.horizon, kind="hills")
            env.draw_road(ctx, ctx.horizon)
        else:
            _draw_landscape_env(ctx)
            env.draw_road(ctx, ctx.horizon)
    objs = spec.objects
    anchor = _hero_anchor(ctx, hero)
    _place_and_draw(ctx, objs, anchor)


def _compose_product(ctx: RenderContext) -> None:
    cv, pal = ctx.canvas, ctx.palette
    env.draw_studio_backdrop(ctx)
    hz = ctx.horizon
    # pedestal
    cx, top_y, rx, ry = 0.5, hz + 0.035, 0.22, 0.05
    cv.ellipse(cx, top_y + 0.01, rx, ry, mix(pal.ground_top, pal.shadow, 0.25), 0.98)
    cv.rounded_rect(cx - rx, top_y, cx + rx, top_y + 0.1, 0.02, mix(pal.ground_top, pal.shadow, 0.1), 0.97)
    cv.ellipse(cx, top_y, rx, ry, mix(pal.sky_horizon, pal.light, 0.2), 0.98)
    cv.ellipse(cx, top_y, rx * 0.92, ry * 0.85, mix(pal.sky_mid, pal.light, 0.25), 0.6)
    glow(cv, cx, top_y, 0.3, pal.light, 0.25, "screen")
    objs = spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    anchor["y"] = top_y + 0.005
    if hero is not None:
        # reflection below object
        rng = ctx.sub_rng("prod_reflect")
        before = cv.clone()
        _draw_object(ctx, hero, anchor["x"], anchor["y"], anchor["h"], rng)
        # simple mirrored sheen under the object
        soft_shadow(cv, anchor["x"], anchor["y"] + 0.01, anchor["h"] * 0.35, 0.025, 0.4, pal.shadow)
        if len(objs) > 1:
            _place_and_draw(ctx, objs[1:], anchor)
    if "bokeh" in spec.effects or "embers" in spec.effects:
        pass


def _compose_still_life(ctx: RenderContext) -> None:
    cv, pal = ctx.canvas, ctx.palette
    spec = ctx.spec
    env.draw_plain_backdrop(ctx)
    hz = ctx.horizon
    # table top
    top = mix(pal.ground_top, (0.45, 0.3, 0.2), 0.55)
    bot = mix(top, pal.shadow, 0.45)
    cv.gradient([mix(top, pal.light, 0.2), top, bot], "vertical", bounds=(0.0, hz, 1.0, 1.0))
    cv.rect(0.0, hz - 0.006, 1.0, hz + 0.004, mix(top, pal.light, 0.4), 0.6)
    glow(cv, 0.5, hz, 0.5, pal.light, 0.18, "screen")
    objs = spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    anchor["y"] = hz + 0.03
    _place_and_draw(ctx, objs, anchor)


def _compose_fantasy(ctx: RenderContext) -> None:
    spec = ctx.spec
    ctx.horizon = 0.64
    _draw_sky_and_celestial(ctx)
    if spec.environment in ("space",):
        env.draw_space(ctx)
    else:
        env.draw_mountains(ctx, ctx.horizon, layers=3, snow=0.5)
        env.draw_ground(ctx, ctx.horizon, kind="hills")
    objs = spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    if hero is not None and hero.kind in ("dragon", "phoenix", "griffin"):
        # castle/other objects go in the distance below the flying creature
        anchor["y"] = 0.46
        anchor["x"] = 0.38
    _place_and_draw(ctx, objs, anchor)


def _compose_scifi(ctx: RenderContext) -> None:
    spec = ctx.spec
    e = spec.environment
    if e == "space":
        env.draw_space(ctx)
    elif e == "city":
        _draw_city_env(ctx)
    else:
        ctx.horizon = 0.68
        if spec.time_of_day == "day":
            ctx.palette.darkness = max(ctx.palette.darkness, 0.55)
        _draw_sky_and_celestial(ctx)
        env.draw_mountains(ctx, ctx.horizon, layers=2, snow=0.2)
        env.draw_ground(ctx, ctx.horizon, kind="rock")
    objs = spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    if hero is not None and hero.kind in ("rocket", "portal", "planet"):
        anchor["y"] = 0.72 if hero.kind != "planet" else 0.5
        if hero.kind == "planet":
            anchor["h"] = 0.5
    _place_and_draw(ctx, objs, anchor)


def _compose_interior(ctx: RenderContext) -> None:
    env.draw_interior(ctx)
    objs = ctx.spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    anchor["y"] = 0.9
    _place_and_draw(ctx, objs, anchor)


def _compose_poster(ctx: RenderContext) -> None:
    spec, pal = ctx.spec, ctx.palette
    prompt = spec.prompt.lower()
    # choose an art background
    if spec.objects:
        hero = spec.objects[0]
        if hero.kind in ARCHITECTURE | VEHICLES | VEGETATION | ANIMALS or hero.kind == "person":
            # scenic poster
            if hero.kind == "person":
                ctx.horizon = 0.72
                _draw_sky_and_celestial(ctx)
                env.draw_mountains(ctx, ctx.horizon, layers=2, snow=0.3)
                env.draw_ground(ctx, ctx.horizon, kind="hills")
                anchor = _hero_anchor(ctx, hero)
                anchor["y"] = 0.86
                anchor["h"] = 0.5
                _place_and_draw(ctx, spec.objects, anchor)
            else:
                _compose_landscape(ctx) if spec.environment not in ("plain", "studio") else _compose_generic(ctx)
        else:
            absart.render_abstract(ctx)
    elif any(k in prompt for k in ("geometric", "shape", "abstract", "pattern", "minimal")):
        absart._geometric(ctx) if "geometric" in prompt or "shape" in prompt else absart._gradient_art(ctx)
    else:
        _draw_landscape_env(ctx)
    # vignette-friendly gradient at centre for text
    from zero_image.procedural.util import radial_mask

    if not spec.objects:
        m = radial_mask(ctx.canvas, 0.5, 0.5, 0.55, 0.35, power=2.0)
        ctx.canvas.paint_mask((1 - m).astype(np.float32) * 0.35, pal.shadow, 0.5, "normal")


def _compose_generic(ctx: RenderContext) -> None:
    spec = ctx.spec
    e = spec.environment
    if e in ("plain", "studio"):
        env.draw_plain_backdrop(ctx)
        hz = ctx.horizon
        ctx.canvas.gradient([mix(ctx.palette.ground_top, ctx.palette.fog, 0.35), mix(ctx.palette.ground_bottom, ctx.palette.shadow, 0.3)],
                            "vertical", bounds=(0.0, hz, 1.0, 1.0))
    elif e == "abstract":
        absart.render_abstract(ctx)
        return
    else:
        _draw_landscape_env(ctx)
    objs = spec.objects
    hero = objs[0] if objs else None
    anchor = _hero_anchor(ctx, hero)
    _place_and_draw(ctx, objs, anchor)


# --------------------------------------------------------------- placement + drawing
def _place_and_draw(ctx: RenderContext, objs: list[SceneObject], anchor: dict) -> None:
    """Compute placements for all objects and draw them far → near."""
    if not objs:
        return
    rng = ctx.rng
    placements = []
    hero = objs[0]
    # hero
    placements.append((anchor["x"], anchor["y"], anchor["h"], hero, 0.55 if hero.depth is None else hero.depth))
    prev = anchor
    for i, o in enumerate(objs[1:], start=1):
        base_h = HERO_HEIGHT.get(o.kind, 0.26) * (o.scale if o.scale else 1.0)
        rel = o.relation
        if rel == "inside":
            # e.g. flower in a field / planet in space: place beside/near the anchor
            rel = "beside"
        dx, dy, sc = _relation_offset(rel, prev)
        if rel is None:
            # default spread: alternate sides
            side = 1 if i % 2 == 1 else -1
            dx = side * (0.2 + 0.06 * (i // 2))
            dy = 0.02 * (i % 2)
            sc = 0.78
        x = float(np.clip(prev["x"] + dx, 0.08, 0.92))
        # keep ground contact for ground objects; allow floating for flying kinds
        if o.kind in FLYING or o.kind == "planet":
            y = prev["y"] + dy
        elif rel in ("above",) and prev["y"] < 0.6:
            y = prev["y"] + dy
        else:
            y = anchor["y"] + dy * 0.3 + (0.0 if sc <= 1 else 0.02)
        h = max(0.04, base_h * (0.7 + 0.3 * sc))
        depth = o.depth if o.depth is not None else (0.55 if rel not in ("behind", "background") else 0.3)
        placements.append((x, y, h, o, depth))
        prev = {"x": x, "y": y, "h": h}

    # draw far (low depth) → near
    placements.sort(key=lambda p: p[4])
    for x, y, h, o, depth in placements:
        # atmospheric fade for distant objects
        if depth < 0.35 and ctx.spec.scene_type not in ("product", "portrait", "still_life"):
            o_rng = ctx.sub_rng("obj", id(o) % 100000)
            _draw_with_depth_fade(ctx, o, x, y, h, o_rng, depth)
        else:
            o_rng = ctx.sub_rng("obj", o.kind, o.color_name or "", round(x, 3), round(h, 3))
            # multiple copies for count > 1
            n = max(1, min(12, int(o.count or 1)))
            if n == 1:
                _draw_object(ctx, o, x, y, h, o_rng)
            else:
                spread = min(0.72, 0.12 * n + h * 0.5)
                for k in range(n):
                    t = (k - (n - 1) / 2)
                    ox = float(np.clip(x + t * spread / max(1, n - 1) if n > 1 else x, 0.04, 0.96))
                    oh = h * (1.0 - 0.06 * abs(t))
                    oy = y + (0.012 * abs(t) if o.kind not in FLYING else -0.03 * abs(t))
                    _draw_object(ctx, o, ox, oy, oh, o_rng)


def _draw_with_depth_fade(ctx: RenderContext, obj: SceneObject, x: float, y: float, h: float, rng, depth: float) -> None:
    """Draw object onto a temporary transparent layer, fade it toward the fog and composite."""
    layer = Canvas(ctx.canvas.w, ctx.canvas.h, transparent=True)
    sub = RenderContext(layer, ctx.palette, ctx.spec, rng, ctx.detail, ctx.horizon, ctx.style, ctx.quality,
                        ctx.light_pos, dict(ctx.state))
    _draw_object(sub, obj, x, y, h, rng)
    # fade toward fog colour by depth (aerial perspective)
    k = 1.0 - depth  # 0 near → 1 far
    layer.rgb = layer.rgb * (1 - k * 0.55) + np.asarray(ctx.palette.fog, dtype=np.float32)[None, None, :] * (k * 0.55)
    layer.alpha = layer.alpha * (1.0 - k * 0.25)
    ctx.canvas.composite(layer, 1.0, "normal")


# ------------------------------------------------------------------------ main entry
def synthesize_scene(spec: SceneSpec, *, quality: str = "balanced", detail: float = 1.0, supersample: int = 1) -> Canvas:
    """Render a SceneSpec into a float32 Canvas of size (width*ss, height*ss)."""
    ss = max(1, int(supersample))
    W, H = spec.width * ss, spec.height * ss
    canvas = Canvas(W, H)
    palette = _palette_for(spec)
    rng = make_rng(spec.seed)
    st = spec.scene_type

    # horizon + light position
    cam = spec.camera
    if st == "landscape":
        hz = {"aerial": 0.36, "wide": 0.54}.get(cam, 0.60)
    elif st == "architecture":
        hz = 0.70
    elif st == "city":
        hz = 0.70
    elif st == "animal":
        hz = 0.64
    elif st == "character":
        hz = 0.80
    elif st == "vehicle":
        hz = 0.66
    elif st == "fantasy":
        hz = 0.64
    elif st == "scifi":
        hz = 0.66
    elif st == "still_life":
        hz = 0.70
    elif st == "product":
        hz = 0.68
    elif st == "generic":
        hz = 0.66
    elif st == "poster":
        hz = 0.66
    else:
        hz = 0.62
    if spec.environment == "underwater":
        hz = 0.86
    if cam == "aerial":
        hz = min(hz, 0.4)

    # light position
    night = palette.darkness > 0.55
    if st == "product":
        lx, ly = 0.68, 0.22
    elif night:
        lx, ly = 0.72, 0.18
    elif spec.time_of_day in ("sunset", "golden_hour", "dawn"):
        lx, ly = (0.62 if spec.seed % 2 == 0 else 0.36), max(0.12, hz - 0.16)
    else:
        lx, ly = (0.74 if spec.seed % 2 == 0 else 0.26), 0.18

    ctx = RenderContext(canvas=canvas, palette=palette, spec=spec, rng=rng, detail=detail, horizon=hz,
                        style=spec.style, quality=quality, light_pos=(lx, ly))

    if st == "abstract" or spec.environment == "abstract":
        absart.render_abstract(ctx)
    elif st == "poster":
        _compose_poster(ctx)
    elif st == "portrait":
        _draw_portrait_background(ctx)
        objs = list(spec.objects)
        hero = objs[0] if objs else None
        if hero is not None and hero.kind == "person":
            others = _place_person_accessories(hero, objs[1:])
            bust_h = 0.42 * (hero.scale if hero.scale else 1.0)
            prng = ctx.sub_rng("portrait", hero.extra.get("subtype", ""))
            figures.draw_person(ctx, hero, 0.5, 0.44, bust_h, prng, bust=True)
            # soft rim glow behind the head
            glow(canvas, 0.5, 0.42, 0.35, palette.sun_glow, 0.16, "screen")
        else:
            anchor = _hero_anchor(ctx, hero)
            _place_and_draw(ctx, objs, anchor)
    elif st == "landscape":
        _compose_landscape(ctx)
    elif st == "architecture":
        _compose_architecture(ctx)
    elif st == "city":
        _compose_city(ctx)
    elif st == "character":
        _compose_character(ctx)
    elif st == "animal":
        _compose_animal(ctx)
    elif st == "vehicle":
        _compose_vehicle(ctx)
    elif st == "product":
        _compose_product(ctx)
    elif st == "still_life":
        _compose_still_life(ctx)
    elif st == "fantasy":
        _compose_fantasy(ctx)
    elif st == "scifi":
        _compose_scifi(ctx)
    elif st == "interior":
        _compose_interior(ctx)
    else:
        _compose_generic(ctx)

    # post-scene atmosphere effects
    fx.apply_effects(ctx)

    # typography (posters / captions)
    if spec.text_overlays:
        draw_text_overlays(ctx)

    # atmospheric depth haze for landscapes (cheap aerial perspective over whole frame)
    if st in ("landscape", "architecture", "city", "fantasy") and spec.environment not in ("space", "cave", "underwater", "interior"):
        from zero_image.procedural.util import radial_mask

        m = radial_mask(canvas, 0.5, hz, 0.8, 0.22, power=2.0)
        canvas.paint_mask((m * 0.35).astype(np.float32), palette.fog, 0.35, "screen")

    return canvas
