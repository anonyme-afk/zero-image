"""Text-to-scene compiler: natural-language prompt → structured SceneSpec.

Deterministic, lexicon-driven parser.  It extracts objects (with subtype, colour, material,
size, state, count), spatial relations, environment, time of day, weather, lighting, style,
mood, camera, effects and typographic overlays.  An optional LLM planner hook can refine the
result (see ``llm_planner``), but the deterministic compiler always produces a valid spec.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Iterable

from zero_image.rendering.color import NAMED_COLORS, RGB
from zero_image.text import lexicons as L
from zero_image.text.scene_spec import SceneObject, SceneSpec, TextOverlay


# --------------------------------------------------------------------------- matcher
class LexiconMatcher:
    """Finds non-overlapping lexicon terms in lower-cased text (longest term first)."""

    def __init__(self, mapping: dict[str, Iterable[str]]):
        pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for key, terms in mapping.items():
            for term in terms:
                t = term.lower()
                if t not in seen:
                    seen.add(t)
                    pairs.append((t, key))
        pairs.sort(key=lambda p: -len(p[0]))
        self._pairs = pairs
        self._compiled = [
            (re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])"), k, t) for t, k in pairs
        ]

    def find(self, text: str) -> list[tuple[int, int, str, str]]:
        used: list[tuple[int, int]] = []
        hits: list[tuple[int, int, str, str]] = []
        for rx, key, term in self._compiled:
            for m in rx.finditer(text):
                s, e = m.start(), m.end()
                if any(not (e <= us or s >= ue) for us, ue in used):
                    continue
                used.append((s, e))
                hits.append((s, e, key, term))
        hits.sort(key=lambda h: h[0])
        return hits


def _build_matchers():
    colors = {k: [k] for k in NAMED_COLORS}
    return {
        "style": LexiconMatcher(L.STYLE_LEXICON),
        "time": LexiconMatcher(L.TIME_LEXICON),
        "weather": LexiconMatcher(L.WEATHER_LEXICON),
        "lighting": LexiconMatcher(L.LIGHTING_LEXICON),
        "mood": LexiconMatcher(L.MOOD_LEXICON),
        "camera": LexiconMatcher(L.CAMERA_LEXICON),
        "effect": LexiconMatcher(L.EFFECT_LEXICON),
        "environment": LexiconMatcher(L.ENVIRONMENT_LEXICON),
        "objects": LexiconMatcher(L.OBJECT_LEXICON),
        "colors": LexiconMatcher(colors),
        "materials": LexiconMatcher(L.MATERIAL_TERMS),
        "states": LexiconMatcher(L.STATE_TERMS),
    }


_M = _build_matchers()
_SIZE_RX = re.compile(r"(?<![a-z])(" + "|".join(sorted(L.SIZE_TERMS, key=len, reverse=True)) + r")(?![a-z])")

_ABSTRACT_RX = re.compile(
    r"(?<![a-z])(abstract|pattern|geometric|geometric shapes|generative art|fractal|fractals|swirls|"
    r"color field|colour field|shapes|lines and shapes|op art|mandala|kaleidoscope|"
    r"fluid art|marble texture|gradient art|minimal geometry|composition)(?![a-z])"
)
_ABSTRACT_EXCLUDE = re.compile(r"(?<![a-z])(character|figure|person|woman|man|cat|dog|portrait|landscape|castle|house)(?![a-z])")

_PRODUCT_KINDS = {
    "bottle", "mug", "vase", "book", "lamp", "candle", "clock", "camera", "phone", "laptop",
    "headphones", "sneaker", "hat", "chest", "key", "umbrella", "guitar", "crystalball", "map",
    "crystal", "sword", "crown", "balloon",
}
_ARCH_KINDS = {
    "castle", "house", "tower", "lighthouse", "windmill", "temple", "pagoda", "church", "bridge",
    "pyramid", "skyscraper", "ruins", "statue", "fountain", "gate", "wall",
}
_VEHICLE_KINDS = {"car", "truck", "bus", "motorcycle", "bicycle", "boat", "ship", "airplane", "train", "balloon", "kite"}
_FOOD_KINDS = {"cake", "pizza", "burger", "fruit", "sushi", "bread", "mug"}
_ANIMAL_KINDS = {
    "cat", "dog", "fox", "wolf", "lion", "tiger", "bear", "panda", "rabbit", "deer", "horse", "cow",
    "sheep", "elephant", "giraffe", "monkey", "mouse", "squirrel", "hedgehog", "raccoon", "owl",
    "eagle", "bird", "penguin", "swan", "duck", "parrot", "flamingo", "peacock", "hummingbird",
    "butterfly", "bee", "fish", "shark", "whale", "dolphin", "octopus", "turtle", "snake", "frog",
    "dinosaur", "spider", "crab", "jellyfish", "scorpion", "snail",
}
_FANTASY_KINDS = {"dragon", "phoenix", "griffin"}
_PLANT_KINDS = {"tree", "pine", "palm", "cactus", "flower", "mushroom", "bush", "rock"}
_SCIFI_KINDS = {"rocket", "ufo", "planet", "portal", "crystal_formation"}
_LANDSCAPE_ENVS = {"mountains", "hills", "ocean", "beach", "lake", "river", "waterfall", "forest", "desert", "meadow", "snow", "canyon", "island", "cave", "underwater"}

_FOREGROUND_OBJECTS = {"tree", "pine", "palm", "flower", "bush", "rock", "cactus", "mushroom", "statue", "fountain", "lamp"}
_DISTANT_OBJECTS = {"castle", "tower", "house", "lighthouse", "windmill", "temple", "pagoda", "church", "pyramid", "skyscraper", "ruins", "bridge", "boat", "ship"}

_DEFAULT_COLOR_FOR_KIND: dict[str, str] = {
    "tree": "green", "pine": "dark green", "palm": "green", "cactus": "green", "flower": "pink",
    "mushroom": "red", "bush": "green", "rock": "grey", "crystal": "cyan",
    "castle": "light grey", "house": "beige", "tower": "grey", "lighthouse": "white",
    "windmill": "beige", "temple": "ivory", "pagoda": "red", "church": "ivory", "bridge": "grey",
    "pyramid": "sand", "skyscraper": "light blue", "ruins": "grey", "statue": "ivory",
    "fountain": "light blue", "gate": "grey", "wall": "grey",
    "car": "red", "truck": "blue", "bus": "yellow", "motorcycle": "black", "bicycle": "black",
    "boat": "brown", "ship": "brown", "airplane": "white", "train": "red", "rocket": "white",
    "balloon": "red", "kite": "red",
    "bottle": "green", "mug": "white", "vase": "white", "book": "brown", "lamp": "gold",
    "candle": "cream", "clock": "gold", "camera": "black", "phone": "black", "laptop": "silver",
    "headphones": "black", "sneaker": "white", "hat": "brown", "sword": "silver", "chest": "brown",
    "key": "gold", "umbrella": "red", "chair": "brown", "table": "brown", "guitar": "brown",
    "tent": "orange", "campfire": "orange", "crystalball": "cyan", "map": "beige",
    "cake": "pink", "pizza": "orange", "burger": "brown", "fruit": "red", "sushi": "white",
    "bread": "tan", "portal": "purple", "ufo": "silver", "planet": "blue",
    "cat": "orange", "dog": "brown", "fox": "orange", "wolf": "grey", "lion": "gold",
    "tiger": "orange", "bear": "brown", "panda": "white", "rabbit": "white", "deer": "brown",
    "horse": "brown", "cow": "white", "sheep": "cream", "elephant": "grey", "giraffe": "gold",
    "monkey": "brown", "mouse": "grey", "squirrel": "brown", "hedgehog": "brown", "raccoon": "grey",
    "owl": "brown", "eagle": "brown", "bird": "blue", "penguin": "black", "swan": "white",
    "duck": "yellow", "parrot": "green", "flamingo": "pink", "peacock": "blue",
    "hummingbird": "green", "butterfly": "orange", "bee": "yellow", "fish": "orange",
    "shark": "grey", "whale": "blue", "dolphin": "blue", "octopus": "purple", "turtle": "green",
    "snake": "green", "frog": "green", "dinosaur": "green", "spider": "black", "crab": "red",
    "jellyfish": "pink", "phoenix": "orange", "griffin": "gold", "dragon": "red",
    "scorpion": "brown", "snail": "tan",
}


def normalize_style(style: str | None) -> str | None:
    if not style:
        return None
    s = style.strip().lower().replace("-", " ").replace("_", " ")
    if not s:
        return None
    for key, terms in L.STYLE_LEXICON.items():
        if s == key.replace("_", " ") or s in terms:
            return key
    for key, terms in L.STYLE_LEXICON.items():
        for t in terms:
            if t in s or s in t:
                return key
    return None


def _first_hit(hits: list[tuple[int, int, str, str]]) -> str | None:
    return hits[0][2] if hits else None


def _words_before(text: str, pos: int, n: int = 5) -> list[str]:
    prefix = text[:pos]
    return re.findall(r"[a-z0-9'\-]+", prefix)[-n:]


def _count_from_prefix(text: str, pos: int) -> int:
    words = _words_before(text, pos, 3)
    for idx in range(len(words) - 1, -1, -1):
        w = words[idx]
        if w in L.COUNT_WORDS:
            c = L.COUNT_WORDS[w]
            if w in ("a", "an"):
                # only counts if it directly introduces the noun phrase
                return 1 if idx >= len(words) - 2 else 1
            return max(1, min(12, c))
    return 1


def _extract_text_overlays(prompt: str, style: str, scene_type: str) -> list[TextOverlay]:
    out: list[TextOverlay] = []
    seen: set[str] = set()
    for rx in (re.compile(r'"([^"\n]{1,90})"'), re.compile(r"“([^”\n]{1,90})”"), re.compile(r"(?<![a-z])'([^'\n]{2,90})'")):
        for m in rx.finditer(prompt):
            t = m.group(1).strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(TextOverlay(text=t, position="center", style="title"))
    cmd = re.compile(
        r"(?:with\s+the\s+)?(?:text|words|title|titled|reading|caption|saying|that\s+says|inscribed)\s*[:\-]?\s*"
        r"[\"']?([A-Za-z0-9][A-Za-z0-9 !?&.,'\-]{0,60})[\"']?",
        re.IGNORECASE,
    )
    for m in cmd.finditer(prompt):
        t = m.group(1).strip(" .,;:\"'")
        if t and t.lower() not in seen and len(t) <= 60:
            # stop at a conjunction/preposition that likely belongs to the next clause
            t = re.split(r"\s+(?:on|in|at|with|over|under|above|below|near|against)\s+", t, maxsplit=1)[0].strip()
            if t:
                seen.add(t.lower())
                out.append(TextOverlay(text=t, position="center", style="title"))
    if style == "poster" and not out:
        # derive a typographic title from the most salient content words
        words = re.findall(r"[A-Za-z]+", prompt.lower())
        stop = {
            "a", "an", "the", "of", "in", "on", "at", "with", "and", "or", "for", "to", "by", "from",
            "poster", "graphic", "design", "style", "art", "background", "minimalist", "minimal",
            "modern", "vintage", "retro", "vector", "illustration", "cover", "album", "movie", "book",
            "this", "that", "is", "are", "very", "high", "quality", "detailed",
        }
        content = [w for w in words if w not in stop][:3]
        title = " ".join(w.capitalize() for w in content) if content else "ZERO IMAGE"
        out.append(TextOverlay(text=title.upper(), position="center", style="title"))
        if len(words) >= 4:
            out.append(TextOverlay(text=" ".join(w.capitalize() for w in content[:2]), position="bottom", style="subtitle"))
    return out


def _attribute_objects(prompt: str, hits: list[tuple[int, int, str, str]], objects: list[SceneObject]) -> None:
    color_hits = _M["colors"].find(prompt)
    mat_hits = _M["materials"].find(prompt)
    state_hits = _M["states"].find(prompt)
    prev_end = 0
    for i, (s, e, kind, term) in enumerate(hits):
        obj = objects[i]
        seg_start = prev_end
        seg = prompt[seg_start:s]
        # --- colour: last colour name in the left window (or shortly after the noun)
        cand = [h for h in color_hits if seg_start <= h[0] < s]
        if not cand:
            cand = [h for h in color_hits if e <= h[0] <= e + 12]
        if not cand:
            # colour word inside the matched term, e.g. "red fox", "polar bear"
            term_words = term.split()
            for tw in term_words:
                if tw in NAMED_COLORS:
                    cand = [(0, 0, tw, tw)]
                    break
            if term == "polar bear":
                cand = [(0, 0, "white", "white")]
        if cand:
            cname = cand[-1][2]
            obj.color_name = cname
            obj.color = NAMED_COLORS[cname]
        # --- materials
        for ms, me, mkey, _ in mat_hits:
            if seg_start <= ms < s and mkey not in obj.attributes:
                obj.attributes.append(mkey)
        # --- states (in the left segment only when it has no relation phrase,
        #     otherwise the state describes the previous object, e.g. "fox sitting on a rock")
        has_rel = _find_relation(seg) is not None if i > 0 else False
        for ss, se, skey, _ in state_hits:
            if not has_rel and seg_start <= ss < s and skey not in obj.attributes:
                obj.attributes.append(skey)
            elif e <= ss <= e + 15 and skey not in obj.attributes:
                obj.attributes.append(skey)
        # --- size
        sizes = [float(L.SIZE_TERMS[m.group(1)]) for m in _SIZE_RX.finditer(seg)]
        if sizes:
            obj.scale = max(sizes)
        # --- count
        obj.count = _count_from_prefix(prompt, s)
        # --- subtype / defaults
        if kind == "person":
            sub = L.PERSON_SUBTYPES.get(term)
            if sub:
                obj.extra["subtype"] = sub[0]
                for a in sub[1]:
                    if a not in obj.attributes:
                        obj.attributes.append(a)
            else:
                obj.extra.setdefault("subtype", "person")
        elif term != kind:
            obj.extra["subtype"] = term
        prev_end = e

    # global clothing/holding phrases (attach to first person)
    person = next((o for o in objects if o.kind == "person"), None)
    if person is not None:
        m = re.search(
            r"\bwearing\s+(?:a|an|the)?\s*((?:[a-z\-]+\s+){0,2})(dress|gown|robe|cloak|cape|hat|armor|armour|suit|coat|jacket|shirt|hoodie|kimono|uniform|scarf|mask|helmet|glasses|sunglasses|boots|shoes|crown|tiara|wings|veil|tunic|tuxedo)\b",
            prompt,
        )
        if m:
            pre = m.group(1).split()
            cloth = m.group(2)
            person.attributes.append("wearing_" + cloth)
            for w in pre:
                if w in NAMED_COLORS and person.color_name is None:
                    person.extra["clothing_color"] = w
                if w in L.MATERIAL_TERMS:
                    person.attributes.append("cloth_" + w)
        m = re.search(r"\b(?:holding|carrying|wielding)\s+(?:a|an|the)?\s*([a-z\-]+(?:\s+[a-z\-]+)?)", prompt)
        if m:
            person.extra["holding"] = m.group(1)
        m = re.search(r"\b(?:with)\s+(?:a|an|the)?\s*(sword|staff|wand|shield|book|lantern|lamp|camera|guitar|umbrella|flower|bouquet|cat|dog|bird|baby|backpack|basket|balloon)\b", prompt)
        if m and "holding" not in person.extra:
            person.extra["holding"] = m.group(1)
        if re.search(r"\b(?:long|flowing)\s+hair\b", prompt):
            person.attributes.append("long_hair")
        if re.search(r"\b(?:short)\s+hair\b", prompt):
            person.attributes.append("short_hair")
        for hc in ("blonde", "blond", "brown hair", "black hair", "red hair", "white hair", "silver hair", "blue hair", "pink hair", "purple hair", "green hair"):
            if hc in prompt:
                person.extra["hair_color"] = hc.replace(" hair", "")

    # default colours
    for obj in objects:
        if obj.color is None and obj.kind in _DEFAULT_COLOR_FOR_KIND:
            obj.color_name = _DEFAULT_COLOR_FOR_KIND[obj.kind]
            obj.color = NAMED_COLORS[obj.color_name]
        if obj.kind == "person" and obj.color is None:
            # colour adjectives on a person usually refer to clothes/hair, not skin
            obj.color = NAMED_COLORS.get("skin")


_REL_RX: list[tuple[str, re.Pattern[str]]] = [
    (rel, re.compile(r"(?<![a-z])(?:" + "|".join(re.escape(ph) for ph in sorted(phrases, key=len, reverse=True)) + r")(?![a-z])"))
    for rel, phrases in L.RELATION_PATTERNS
]


def _find_relation(seg: str) -> str | None:
    """Return the relation whose phrase appears nearest the end of the segment."""
    best: tuple[int, str] | None = None
    for rel, rx in _REL_RX:
        for m in rx.finditer(seg):
            if best is None or m.end() > best[0]:
                best = (m.end(), rel)
    return best[1] if best else None


def _assign_relations(prompt: str, hits: list[tuple[int, int, str, str]], objects: list[SceneObject]) -> None:
    prev_end = 0
    for i, (s, e, kind, term) in enumerate(hits):
        obj = objects[i]
        seg = prompt[prev_end:s]
        if i > 0:
            rel = _find_relation(seg)
            if rel is not None:
                obj.relation = rel
                obj.anchor = objects[i - 1].kind
            if obj.relation is None:
                after = prompt[e:e + 24]
                if re.search(r"^(?:\s+\w+){0,2}\s+on\s+(?:it|top of it)", after):
                    obj.relation = "above"
                    obj.anchor = objects[i - 1].kind
                elif re.search(r"^(?:\s+\w+){0,2}\s+(?:next to|beside|near) it", after):
                    obj.relation = "beside"
                    obj.anchor = objects[i - 1].kind
        else:
            # global composition cues for the hero
            for phrase, cue in L.COMPOSITION_PHRASES:
                if phrase in prompt:
                    if cue in ("left", "right"):
                        obj.extra["composition"] = cue
                    elif cue in ("background", "foreground"):
                        obj.anchor = cue
                    break
        # depth hints
        if obj.anchor == "background" or obj.relation == "background":
            obj.depth = 0.22
        elif obj.anchor == "foreground" or obj.relation == "foreground":
            obj.depth = 0.92
        elif obj.relation in ("behind",):
            obj.depth = 0.3
        elif obj.relation in ("front_of", "below", "above", "inside"):
            obj.depth = 0.75
        elif i > 0:
            obj.depth = min(0.85, 0.45 + 0.12 * i)
        else:
            obj.depth = 0.55
        prev_end = e


def _detect_scene_type(prompt: str, style: str, camera: str, environment: str | None,
                       objects: list[SceneObject], overlays: list[TextOverlay]) -> str:
    hero = objects[0].kind if objects else None
    if style == "poster" or (overlays and any(o.style == "title" for o in overlays)):
        return "poster"
    if _ABSTRACT_RX.search(prompt) and not _ABSTRACT_EXCLUDE.search(prompt):
        return "abstract"
    if hero == "person":
        if camera in ("portrait", "closeup", "macro") or re.search(r"\b(portrait|selfie|headshot|bust)\b", prompt):
            return "portrait"
        return "character"
    if hero in _ANIMAL_KINDS:
        return "animal"
    if hero in _PRODUCT_KINDS and (environment in (None, "studio", "plain") or "product" in prompt):
        if hero in ("crystal",) and environment not in (None, "studio", "plain"):
            pass
        else:
            return "product"
    if hero in _ARCH_KINDS:
        return "architecture"
    if hero in _VEHICLE_KINDS:
        return "vehicle"
    if environment == "space" or hero in _SCIFI_KINDS or style == "scifi":
        return "scifi"
    if hero in _FANTASY_KINDS or (style == "fantasy" and hero not in (None, "person")):
        return "fantasy"
    if environment == "city":
        return "city"
    if environment == "interior":
        return "interior"
    if environment in _LANDSCAPE_ENVS:
        return "landscape"
    if hero in _FOOD_KINDS:
        return "still_life"
    if hero in _PLANT_KINDS:
        return "landscape" if environment in _LANDSCAPE_ENVS else "still_life"
    if hero is None:
        if environment in (None, "plain", "studio"):
            return "abstract" if style in ("minimalist", "poster") else "still_life"
        return "landscape"
    return "generic"


def _default_environment(scene_type: str, objects: list[SceneObject], environment: str | None) -> str:
    if environment:
        return environment
    hero = objects[0].kind if objects else None
    if scene_type == "landscape":
        if hero in ("tree", "pine", "flower", "bush", "mushroom", "cactus"):
            return "meadow"
        return "mountains"
    if scene_type == "animal":
        if hero in ("fish", "shark", "whale", "dolphin", "octopus", "turtle", "jellyfish", "crab"):
            return "underwater"
        if hero in ("camel",):
            return "desert"
        if hero in ("penguin",):
            return "snow"
        return "meadow"
    if scene_type == "architecture":
        return "hills"
    if scene_type == "city":
        return "city"
    if scene_type == "character":
        return "plain"
    if scene_type == "product":
        return "studio"
    if scene_type == "scifi":
        return "space"
    if scene_type == "fantasy":
        return "mountains"
    if scene_type == "vehicle":
        return "hills"
    if scene_type == "interior":
        return "interior"
    if scene_type == "abstract":
        return "abstract"
    return "plain"


def compile_prompt(
    prompt: str,
    *,
    style: str | None = None,
    negative_prompt: str | None = None,
    seed: int = 0,
    width: int = 512,
    height: int = 512,
    detail: float = 1.0,
) -> SceneSpec:
    """Compile a natural-language prompt into a SceneSpec."""
    original = prompt.strip()
    text = original.lower()

    # ---- style ------------------------------------------------------------
    prompt_style_hits = _M["style"].find(text)
    prompt_style = None
    if prompt_style_hits:
        # earliest explicit style mention wins ("photorealistic ..." beats "futuristic ...")
        prompt_style = prompt_style_hits[0][2]
    ov_style = normalize_style(style)
    final_style = ov_style or prompt_style or "photorealistic"

    # ---- time / weather / lighting / mood / camera -------------------------
    time_hits = _M["time"].find(text)
    time_of_day = _first_hit(time_hits) or "day"
    weather_hits = _M["weather"].find(text)
    weather = _first_hit(weather_hits) or "clear"
    if weather == "clear" and time_of_day == "overcast":
        weather = "clouds"
        time_of_day = "overcast"
    lighting_hits = _M["lighting"].find(text)
    lighting = _first_hit(lighting_hits)
    mood_hits = _M["mood"].find(text)
    mood = _first_hit(mood_hits) or "neutral"
    camera_hits = _M["camera"].find(text)
    camera = _first_hit(camera_hits) or "medium"
    effect_hits = _M["effect"].find(text)
    effects = []
    for _, _, k, _ in effect_hits:
        if k not in effects:
            effects.append(k)
    env_hits = _M["environment"].find(text)
    environment = _first_hit(env_hits)

    # ---- objects ----------------------------------------------------------
    obj_hits = _M["objects"].find(text)
    # drop low-confidence/ambiguous hits
    _all_obj_terms = {t for terms in L.OBJECT_LEXICON.values() for t in terms}
    filtered = []
    for h in obj_hits:
        s, e, kind, term = h
        if kind == "planet" and term not in ("planet", "planets", "gas giant", "ringed planet", "moon", "moons"):
            continue
        if kind == "person" and term == "figure" and "action figure" in text:
            continue
        # "orange cat": colour adjective, not the fruit
        if term in NAMED_COLORS and kind in ("fruit", "flower"):
            nxt = re.match(r"\s+([a-z\-]+)", text[e:])
            if nxt and nxt.group(1) in _all_obj_terms:
                continue
        filtered.append(h)
    # merge duplicate mentions of the same kind when they refer to the same object phrase
    deduped: list[tuple[int, int, str, str]] = []
    for h in filtered:
        if deduped and h[2] == deduped[-1][2] and h[0] - deduped[-1][1] <= 6:
            continue
        deduped.append(h)
    objects: list[SceneObject] = []
    for s, e, kind, term in deduped[:8]:
        objects.append(SceneObject(kind=kind))
    _attribute_objects(text, deduped, objects)
    _assign_relations(text, deduped, objects)

    # remove "person" when a fantasy creature / robot is the hero and no human words exist
    if objects and objects[0].kind == "person" and objects[0].extra.get("subtype") in ("robot", "ghost", "skeleton"):
        pass

    # ---- text overlays ----------------------------------------------------
    overlays = _extract_text_overlays(original, final_style, "generic")

    # ---- scene type & environment ------------------------------------------
    scene_type = _detect_scene_type(text, final_style, camera, environment, objects, overlays)
    environment = _default_environment(scene_type, objects, environment)

    # ---- derived defaults ---------------------------------------------------
    if scene_type in ("portrait", "product", "still_life") and not time_hits:
        if scene_type == "portrait":
            time_of_day = "day"
        elif scene_type == "product":
            time_of_day = "studio" if "studio" in environment else "day"
    if lighting is None:
        if weather == "thunderstorm":
            lighting = "dramatic"
        elif time_of_day in ("sunset", "golden_hour", "dawn"):
            lighting = "golden"
        elif time_of_day == "night":
            lighting = "moonlight"
        elif scene_type == "product":
            lighting = "studio"
        else:
            lighting = "natural"
    # derived effects
    if weather in ("rain", "thunderstorm") and "rain" not in effects:
        effects.append("rain")
    if weather == "thunderstorm" and "lightning" not in effects:
        effects.append("lightning")
    if weather == "snow" and "snow" not in effects:
        effects.append("snow")
    if weather == "fog" and "fog" not in effects:
        effects.append("fog")
    if time_of_day == "night" and weather in ("clear", "clouds") and "stars" not in effects and scene_type != "interior":
        effects.append("stars")
    if lighting in ("volumetric",) and "lightrays" not in effects:
        effects.append("lightrays")
    if lighting == "neon" and "neon" not in effects:
        effects.append("neon")
    if scene_type == "portrait" and "bokeh" not in effects:
        effects.append("bokeh")
    if scene_type == "abstract":
        environment = "abstract"

    # ---- palette accents -----------------------------------------------------
    accents: list[RGB] = []
    for o in objects:
        if o.color is not None and o.kind != "person":
            accents.append(o.color)
    for cname in ("neon pink", "neon blue", "neon green", "gold", "purple", "cyan", "pink"):
        if cname in text and NAMED_COLORS[cname] not in accents:
            accents.append(NAMED_COLORS[cname])
    if not accents:
        accents = [NAMED_COLORS[h[2]] for h in _M["colors"].find(text)][:3]
    accents = accents[:3]

    # ---- scene keywords (residual content words) -------------------------------
    stop = {
        "a", "an", "the", "of", "in", "on", "at", "with", "and", "or", "for", "to", "by", "from", "into",
        "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "very", "as",
        "its", "it", "their", "his", "her", "over", "under", "above", "below", "near", "next", "beside",
        "style", "art", "image", "picture", "scene", "view", "shot", "high", "quality", "detailed",
    }
    keywords = [w for w in re.findall(r"[a-z]{3,}", text) if w not in stop]
    keywords = list(dict.fromkeys(keywords))[:24]

    spec = SceneSpec(
        prompt=original,
        scene_type=scene_type,
        objects=objects,
        environment=environment,
        time_of_day=time_of_day,
        weather=weather,
        lighting=lighting,
        style=final_style,
        mood=mood,
        camera=camera,
        accents=accents,
        text_overlays=overlays if scene_type == "poster" or overlays else [],
        effects=effects,
        scene_keywords=keywords,
        negative_prompt=negative_prompt,
        seed=seed,
        width=width,
        height=height,
        detail=detail,
    )
    if negative_prompt:
        _apply_negative(spec, negative_prompt.lower())
    return spec


def _apply_negative(spec: SceneSpec, neg: str) -> None:
    """Remove effects/styles that the user explicitly excluded."""
    for eff, terms in L.EFFECT_LEXICON.items():
        if eff in spec.effects and any(t in neg for t in terms):
            spec.effects.remove(eff)
    if any(t in neg for t in ("no text", "textless", "without text", "no words")):
        spec.text_overlays = []
    if any(t in neg for t in ("no people", "no person", "without people", "no humans")):
        spec.objects = [o for o in spec.objects if o.kind != "person"]
        spec.extra["no_people"] = True
    for st, terms in L.STYLE_LEXICON.items():
        if spec.style == st and any(t in neg for t in terms):
            spec.style = "photorealistic"
    spec.extra["negative_applied"] = True
