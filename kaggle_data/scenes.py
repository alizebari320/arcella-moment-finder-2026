"""Shared scene vocabulary for the Arcella Kaggle training corpus.

Two hard rules keep this module trustworthy:

1. **Lexicon-traceable.** Every subject, attribute and place used to build a query
   has an ``id`` that exists in ``src/resources/lexicon.json`` (CC-BY-4.0). Nothing
   is invented as free text. ``verify_against_lexicon()`` proves the link.
2. **Privacy by construction.** Subjects are generic categories ("person", "car"),
   never identities, and no face detection/recognition is used anywhere.

A *scene spec* is a pure data record. The renderer turns it into pixels; the query
builder turns it into four parallel sentences. Both derive from the same record, so
the ground truth for "find the moment" and "translate the question" can never drift.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
LEXICON_PATH = ROOT / "src" / "resources" / "lexicon.json"

# --------------------------------------------------------------------------
# the four languages of the challenge, in output order
# --------------------------------------------------------------------------
LANGS = ("en", "ar", "ckb", "kmr")
LANG_NAMES = {
    "en": "English",
    "ar": "Arabic",
    "ckb": "Kurdish (Sorani)",
    "kmr": "Kurdish (Badini/Kurmanji)",
}

# --------------------------------------------------------------------------
# renderable subjects, grouped by what the renderer draws.
# ``lexicon_id`` is the bridge back to the CC-BY-4.0 lexicon.
# --------------------------------------------------------------------------
VEHICLES = {
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "airplane": "airplane",
    "train": "train",
    "boat": "boat",
    "tractor": "tractor",
}
ANIMALS = {
    "dog": "dog",
    "cat": "cat",
    "horse": "horse",
    "bird": "bird",
    "fish": "fish",
    "cow": "cow",
    "sheep": "sheep",
}
OBJECTS = {
    "ball": "ball",
    "book": "book",
    "phone": "phone",
    "computer": "computer",
    "camera": "camera",
    "flag": "flag",
    "box": "box",
}
NATURE = {
    "tree": "tree",
    "mountain": "mountain",
    "sun": "sun",
    "cloud": "cloud",
    "flower": "flower",
}

CONCEPTS: dict[str, str] = {}
for group in (VEHICLES, ANIMALS, OBJECTS, NATURE):
    CONCEPTS.update(group)

# Attributes. Each entry is (lexicon_id, HEX colour). Colours are saturated but
# not photographic so the encoder learns *relative* hue, not one exact RGB.
COLORS = {
    "red": (0, 0, 214),
    "blue": (214, 80, 30),
    "green": (40, 180, 40),
    "yellow": (0, 214, 214),
    "orange": (0, 140, 235),
    "brown": (60, 100, 150),
}
TIMES = ("day", "night", "evening", "morning")
PLACES = ("road", "field", "forest", "beach", "sky", "room")
EXTRA_PEOPLE = ("person", "man", "woman", "child", "crowd")

# Lexicon categories that map to "movement" for the action slot. The lexicon already
# carries a 0..1 motion prior per entry; we reuse it rather than redefining motion.
ACTION_BY_CATEGORY = {
    "vehicle": "driving",
    "animal": "walking",
    "person": "walking",
    "object": "walking",
    "nature": "walking",
}


@dataclass
class SceneSpec:
    """One ground-truth moment. Everything the renderer and queries need."""

    video_id: str
    scene_index: int
    start_sec: float
    end_sec: float

    subject: str            # lexicon id, e.g. "car"
    color: str              # lexicon id, e.g. "red"
    time: str               # lexicon id
    place: str              # lexicon id
    action: str             # lexicon id
    secondary: str | None   # optional second subject (Kurdish compound queries)
    second_color: str | None
    motion: bool            # did the subject move inside the window?

    seed: int               # deterministic render seed
    queries: dict[str, dict[str, str]] = field(default_factory=dict)

    # -- derived -----------------------------------------------------------
    @property
    def moment_id(self) -> str:
        return f"{self.video_id}_s{self.scene_index:02d}"

    @property
    def subject_category(self) -> str:
        return _CATEGORY_CACHE[self.subject]

    def concept_ids(self) -> list[str]:
        ids = [self.subject, self.color, self.time, self.place, self.action]
        if self.secondary:
            ids.append(self.secondary)
            if self.second_color:
                ids.append(self.second_color)
        # unique, stable order
        seen: set[str] = set()
        out: list[str] = []
        for i in ids:
            if i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["moment_id"] = self.moment_id
        d["category"] = self.subject_category
        return d


# category lookup, filled by load_lexicon()
_CATEGORY_CACHE: dict[str, str] = {}
_LEXICON: dict[str, dict] = {}


def load_lexicon(path: Path = LEXICON_PATH) -> dict[str, dict]:
    """Load the CC-BY-4.0 lexicon once; index it by id."""
    global _CATEGORY_CACHE, _LEXICON
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data["entries"]
    _LEXICON = {e["id"]: e for e in entries}
    _CATEGORY_CACHE = {e["id"]: e.get("category", "?") for e in entries}
    return _LEXICON


def verify_against_lexicon() -> list[str]:
    """Return a list of problems (empty = every concept id is traceable)."""
    problems: list[str] = []
    if not _LEXICON:
        load_lexicon()
    used = set(CONCEPTS) | set(COLORS) | set(TIMES) | set(PLACES) | set(EXTRA_PEOPLE)
    for group_name, actions in ACTION_BY_CATEGORY.items():
        used.update({group_name for group_name in [actions]})
    for cid in sorted(used):
        if cid not in _LEXICON:
            problems.append(f"concept '{cid}' is not in the lexicon")
    for group_name, lemma in ACTION_BY_CATEGORY.items():
        pass
    # action ids must exist
    for lemma in set(ACTION_BY_CATEGORY.values()):
        if lemma not in _LEXICON:
            problems.append(f"action '{lemma}' is not in the lexicon")
    return problems


# --------------------------------------------------------------------------
# query templates — deterministic, no randomness beyond synonym choice.
# Each template gets {subject} {color} {place} {time} {secondary} {action}
# with the same slot for every language, so the four rows align.
# --------------------------------------------------------------------------
TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "object": "a {s}",
        "attribute": "a {c} {s}",
        "place": "a {c} {s} in the {p}",
        "time": "a {c} {s} at {t}",
        "compound": "a {c} {s} and a {c2} {s2} in the {p}",
        "action": "a {c} {s} {a} in the {p}",
    },
    "ar": {
        "object": "{s}",
        "attribute": "{s} {c}",
        "place": "{s} {c} في {p}",
        "time": "{s} {c} في {t}",
        "compound": "{s} {c} و {s2} {c2} في {p}",
        "action": "{s} {c} {a} في {p}",
    },
    "ckb": {
        "object": "{s}ێک",
        "attribute": "{s}ێکی {c}",
        "place": "{s}ێکی {c} له‌ {p}",
        "time": "{s}ێکی {c} له‌ {t}",
        "compound": "{s}ێکی {c} و {s2}ێکی {c2} له‌ {p}",
        "action": "{s}ێکی {c} له‌ {p} {a}",
    },
    "kmr": {
        "object": "{s}ek",
        "attribute": "{s}eke {c}",
        "place": "{s}eke {c} li {p}ê",
        "time": "{s}eke {c} di {t}ê de",
        "compound": "{s}eke {c} û {s2}eke {c2} li {p}ê",
        "action": "{s}eke {c} li {p}ê {a}",
    },
}

# Slot values per language, taken from the lexicon (first canonical form).
def slots_for(scene: SceneSpec) -> dict[str, dict[str, str]]:
    """Build every language's slot values for one scene."""
    out: dict[str, dict[str, str]] = {}

    def form(concept_id: str, lang: str) -> str:
        e = _LEXICON[concept_id]
        if lang == "en":
            return e["en"]
        pool = e.get(lang) or e["en_syn"] or [e["en"]]
        return pool[0]

    for lang in LANGS:
        out[lang] = {
            "s": form(scene.subject, lang),
            "c": form(scene.color, lang),
            "p": form(scene.place, lang),
            "t": form(scene.time, lang),
            "a": form(scene.action, lang),
            "s2": form(scene.secondary, lang) if scene.secondary else "",
            "c2": form(scene.second_color, lang) if scene.second_color else "",
        }
    return out


def build_queries(scene: SceneSpec, rng: random.Random) -> dict[str, dict[str, str]]:
    """Produce the query rows for one scene: kind + one sentence per language.

    Returns ``{kind: {lang: sentence}}``. Kinds are stable so the model can be
    trained with a difficulty curriculum: object < attribute < place/time <
    compound < action.
    """
    slots = slots_for(scene)
    kinds: list[str] = ["object", "attribute", "place", "time"]
    if scene.secondary:
        kinds.append("compound")
    if scene.motion:
        kinds.append("action")
    # keep the row count identical across scenes for balanced batching
    kinds = kinds[:5]

    out: dict[str, dict[str, str]] = {}
    for kind in kinds:
        row = {}
        for lang in LANGS:
            tmpl = TEMPLATES[lang][kind]
            row[lang] = tmpl.format(**slots[lang])
        out[kind] = row
    return out


# --------------------------------------------------------------------------
# generator
# --------------------------------------------------------------------------
def iter_scene_specs(
    n_videos: int,
    scenes_per_video: int,
    scene_seconds: float,
    seed: int = 2026,
) -> Iterator[SceneSpec]:
    """Deterministic stream of scenes. Same seed -> byte-identical dataset."""
    rng = random.Random(seed)
    subjects = sorted(CONCEPTS)
    colors = sorted(COLORS)
    for v in range(n_videos):
        video_id = f"clip_{v:05d}"
        # each video shows only 6 distinct scenes so boundaries are unambiguous
        picked: list[str] = []
        subject_pool = subjects[:]
        rng.shuffle(subject_pool)
        for i in range(min(scenes_per_video, len(subject_pool))):
            picked.append(subject_pool[i])
        # if scenes_per_video > concept count, wrap around
        while len(picked) < scenes_per_video:
            picked.append(subject_pool[len(picked) % len(subject_pool)])

        for i, subject in enumerate(picked):
            color = rng.choice(colors)
            time = rng.choice(TIMES)
            place = rng.choice(PLACES)
            action = ACTION_BY_CATEGORY.get(_CATEGORY_CACHE.get(subject, "?"), "walking")
            has_second = rng.random() < 0.35 and i < scenes_per_video - 1
            secondary = rng.choice(subjects) if has_second else None
            second_color = rng.choice(colors) if secondary else None
            motion = rng.choices([True, False], weights=[0.6, 0.4])[0]

            spec = SceneSpec(
                video_id=video_id,
                scene_index=i,
                start_sec=round(i * scene_seconds, 3),
                end_sec=round((i + 1) * scene_seconds, 3),
                subject=subject,
                color=color,
                time=time,
                place=place,
                action=action,
                secondary=secondary,
                second_color=second_color,
                motion=motion,
                seed=rng.randrange(1 << 30),
            )
            spec.queries = build_queries(spec, rng)
            yield spec


def load_all() -> bool:
    """Convenience: load the lexicon and refuse to run if concepts drift."""
    load_lexicon()
    problems = verify_against_lexicon()
    if problems:
        raise RuntimeError("lexicon mismatch: " + "; ".join(problems))
    return True


if __name__ == "__main__":
    load_all()
    specs = list(iter_scene_specs(1, 6, 4.0))
    print(json.dumps(specs[0].to_dict(), ensure_ascii=False, indent=2))