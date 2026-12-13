"""Multilingual query bridge for Sorani, Badini, Kurmanji, Arabic, and English.

The competition asks for natural-language queries in Kurdish (Sorani + Badini),
Arabic and English. Multilingual SigLIP2 and bge-m3 cover English and Arabic well,
but Kurdish is under-represented in both. This module closes that gap with a small,
hand-curated, CC-BY-4.0 vocabulary of *scene, object and action* terms.

Pipeline for one query:

    raw text
      -> Unicode normalisation (Arabic-script variants unified)
      -> script / language detection
      -> longest-phrase greedy match against the lexicon
      -> QueryPlan(canonical English, expansions, concept ids, motion prior)

The canonical English string is what the visual tower sees, so a Sorani query such
as ``پیاوێک لەسەر ئۆتۆمبێل`` becomes ``man car`` for SigLIP2 while the original
text is still sent to bge-m3 (which handles the multilingual side directly).

Privacy: the vocabulary contains only generic scene terms ("person", "crowd").
There are no names, no identity attributes and no biometric vocabulary anywhere.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

RESOURCE_DIR = Path(__file__).resolve().parents[1] / "resources"
LEXICON_PATH = RESOURCE_DIR / "lexicon.json"

BADINI = "kmr-x-badini"
LANGS = ("en", "ar", "ckb", "kmr", BADINI)
LANG_NAMES = {
    "en": "English",
    "ar": "Arabic",
    "ckb": "Kurdish (Sorani)",
    "kmr": "Kurdish (Kurmanji)",
    BADINI: "Kurdish (Badini)",
}

# Project-authored regional additions to the CC-BY-4.0 scene vocabulary.
_BADINI = {
    "car": ("ئۆتۆمبێل", "ترۆمبێل", "ئەرەبە", "erebe"),
    "door": ("دەرگەه", "دەری", "dergeh"),
    "road": ("ڕێ", "جادە", "rê"),
    "white": ("سپی", "spî"),
    "red": ("سۆر", "sor"),
    "green": ("کەسک", "کەسکە", "kesk"),
    "house": ("مال", "خانی", "mal"),
    "mountain": ("چیا", "çiya"),
    "water": ("ئاڤ", "av"),
    "person": ("کەس", "کەسەک"),
    "man": ("زەلام", "زلام", "پیاڤ"),
    "shirt": ("کراس", "تی شێرت"),
}
_STOP_PHRASES = {
    "en": ("stop", "stops", "stopped", "stopping", "came to a stop", "comes to a stop", "pulled up", "pulls up", "halted"),
    "ar": ("توقف", "توقفت", "يتوقف", "تتوقف", "وقفت", "توقفَت"),
    "ckb": ("وەستا", "وەستاوە", "دەوەستێت", "ڕاوەستا", "ڕادەوەستێت"),
    "kmr": ("rawesta", "diweste", "radiweste", "sekinî", "disekine"),
    BADINI: ("راوەستا", "ڕاوەستا", "د راوەستیت", "راوەستیا", "rawesta", "radiweste"),
}
_NEGATIONS = {"not", "never", "without", "doesn", "didn", "won", "no", "لم", "لن", "لا", "بێ", "نه", "ne", "na", "بەبێ"}
_CLOTHING_WORDS = {
    "en": "a an the any in wearing wears wore worn t tee",
    "ar": "هذا هذه ذلك الذي التي يرتدي ترتدي مرتدي لابس لابسة",
    "ckb": "ئەم ئەو بە پۆشیوە لەبەر لەبەرە",
    "kmr": "ev ew bi ku li ber kirî kiriye",
    BADINI: "ئەم ئەو کو ب ل بەر کری bi ku li ber kirî kiriye",
}
_EN_RELATION = re.compile(r"\b(?:in front of|on top of|next to|behind|under|above|below|between|before|after)\b")
_EN_SPOKEN_PHRASE = re.compile(
    r"(?:when|where)\s+(?:did|does|do)\s+.+?\s+(?:say|mention|utter)\b\s*(?P<phrase>.*)",
    re.IGNORECASE,
)
_BADINI_WHEN = r"(?:کەنگ[یێ]|ل(?:ە)?\s+چ\s+(?:دەمێ|کاتێ|چرکەیێ)(?:\s+دا)?)"
_BADINI_APPEARS = r"(?:دیار\s+د(?:ە)?ب[یێ]ت|دێ\s+دیار\s+ب[یێ]ت|دەر\s*دکەڤیت|دەرکەفت|دهێتە دیتن|دکەڤیتە بەر چاڤان)"
_EN_TIME = r"(?:when|where|(?:at )?what (?:time|timestamp|point))"
_APPEARANCE = {
    "en": (
        r"(?:please\s+)?(?:(?:tell me|show me)\s+)?"
        rf"(?:{_EN_TIME}\s+(?:(?:did|does|will|can|is|was)\s+)?"
        r"(?:(?:for the )?first time\s+)?"
        r"(?P<subject>.+?)\s+(?:first\s+)?(?:appear(?:s|ed)?|show(?:s|ed)? up|comes? into view"
        r"|enter(?:s|ed)? the (?:shot|frame|scene)|(?:becomes? )?visible)"
        rf"|(?:is there|do you see|where (?:is|are)|{_EN_TIME} (?:can|do) (?:i|we|you) see|show me|find)\s+(?P<subject_first>.+?))"
        r"(?:\s+(?:first|for the first time|in (?:the|this) (?:video|footage)|on[- ]screen))*"
    ),
    "ar": (r"(?:(?:متى|إمتى|امتى|في أي وقت|في أي دقيقة)\s+(?:يظهر|تظهر|ظهر|ظهرت|يبان)"
           r"|(?:أين|اين)(?:\s+(?:يظهر|تظهر|ظهر|ظهرت|يبان))?)\s+"
           r"(?P<subject>.+?)(?:\s+(?:لأول مرة|أول مرة|في الفيديو))?"),
    "ckb": (
        r"(?:کەی|کەنگێ|لە چ کاتێکدا)\s+(?:(?:یەکەم\s+جار|جارێکی\s+یەکەم)\s+)?"
        r"(?P<subject>.+?)(?:\s+(?:یەکەم\s+جار|جارێکی\s+یەکەم))?\s+"
        r"(?:دەردەکەوێت?|دەرئەکەوێت?|دەرکەوت|دەبینرێت|دیار دەبێت)"
    ),
    "kmr": (
        r"(?:kengê|kengî|kengi)\s+(?:(?:yekem car|cara yekem|ji bo yekem car)\s+)?"
        r"(?P<subject>.+?)(?:\s+(?:yekem car|cara yekem))?\s+"
        r"(?:xuya dibe|derdikeve holê|tê dîtin|diyar dibe)"
    ),
    BADINI: (
        rf"(?:{_BADINI_WHEN}\s+(?P<subject>.+?)|(?P<subject_first>.+?)\s+{_BADINI_WHEN})"
        rf"\s+{_BADINI_APPEARS}"
    ),
}

# Arabic-script folding. Applied to BOTH query and lexicon so the two always meet.
_AR_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ی",
        "ي": "ی",
        "ئ": "",
        "ؤ": "و",
        "ة": "ه",
        "ك": "ک",
        "ڕ": "ر",
        "ڵ": "ل",
        "ڤ": "ف",
        "ۆ": "و",
        "ێ": "ی",
        "ە": "ه",
        "ۀ": "ه",
        "ہ": "ه",
    }
)
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_SCRIPT = re.compile(r"[A-Za-zÀ-ÿĀ-ſ]")
_TOKEN_SPLIT = re.compile(r"\W+", re.UNICODE)

_STOPWORDS = {
    "en": {
        "a", "an", "the", "of", "in", "on", "at", "to", "with", "and", "or", "is", "are",
        "was", "were", "be", "been", "someone", "somebody", "who", "that", "this", "there",
        "where", "when", "shows", "show", "showing", "scene", "clip", "video", "moment",
        "some", "any", "it", "its", "as", "by", "for", "from", "into", "over", "near",
    },
    "ar": {
        "في", "على", "من", "الى", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي",
        "كان", "كانت", "هناك", "حيث", "مشهد", "فيديو", "لحظة", "يظهر", "تظهر", "ثم", "او", "أو",
    },
    "ckb": {
        "لە", "لەسەر", "بەسەر", "بۆ", "بە", "و", "لەگەڵ", "ناو", "سەر", "ژێر", "کە", "ئەم", "ئەو",
        "یەک", "دەکات", "دەکەن", "دەکرێت", "دەبینرێت", "دیمەن", "ڤیدیۆ", "ساتی", "لەو", "لەم", "هەر",
    },
    "kmr": {
        "li", "ser", "di", "bi", "û", "u", "ji", "bo", "ku", "ev", "ew", "yek", "dike",
        "dibe", "tê", "dihat", "dîtin", "dîmen", "vîdyo", "kêlî", "her", "wê", "wî",
    },
}

# Light morphology so inflected queries still hit the lexicon.
_CKB_SUFFIXES = ("ەکانی", "ەکان", "ەکەی", "ەکە", "ێکی", "ێک", "یک", "یکی", "مان", "تان", "یان", "ەوە", "یش", "دا", "نا", "ە", "ی", "ان")
_BADINI_ARABIC_SUFFIXES = ("ەکان", "ەکێ", "ەکا", "ەک", "ێن", "ێ", "ا")
_KMR_PREFIXES = ("di", "bi", "dê", "ne")
_KMR_SUFFIXES = ("iyê", "ên", "ekî", "eke", "ek", "ê", "e", "in", "an", "î", "a")
_EN_SUFFIXES = ("ing", "ed", "es", "s")


def _stem_variants(token: str, lang: str) -> list[str]:
    """Cheap, deterministic affix stripping (no learned stemmer, no licence baggage)."""
    out: list[str] = []
    if lang == "ckb" or (lang == BADINI and detect_script(token) == "arabic"):
        endings = _BADINI_ARABIC_SUFFIXES + _CKB_SUFFIXES if lang == BADINI else _CKB_SUFFIXES
        for ending in endings:
            suf = normalize_text(ending)
            if token.endswith(suf) and len(token) - len(suf) >= 2:
                out.append(token[: -len(suf)])
    elif lang in ("kmr", BADINI):
        for pre in _KMR_PREFIXES:
            if token.startswith(pre) and len(token) - len(pre) >= 3:
                stem = token[len(pre) :]
                out.extend([stem, stem + "în", stem + "in", stem + "n"])
        for suf in _KMR_SUFFIXES:
            if token.endswith(suf) and len(token) - len(suf) >= 3:
                stem = token[: -len(suf)]
                out.extend([stem, stem + "în", stem + "in", stem + "n"])
    elif lang == "en":
        for suf in _EN_SUFFIXES:
            if token.endswith(suf) and len(token) - len(suf) >= 2:
                out.append(token[: -len(suf)])
        if token.endswith("ing") and len(token) >= 6:
            out.append(token[:-3] + "e")
        if token.endswith("ed") and len(token) >= 5:
            out.append(token[:-2] + "e")
    elif lang == "ar" and token.startswith("ال") and len(token) >= 5:
        out.append(token[2:])
    seen: set[str] = set()
    return [v for v in out if not (v in seen or seen.add(v))]

# Words that signal a language even when the lexicon has no hit.
_LANG_MARKERS = {
    "ckb": {"لە", "بۆ", "دەکات", "دەکەم", "ئەم", "ئەو", "هەیە", "بوو", "دەبێت", "لەگەڵ", "شەقام", "چیا"},
    "ar": {"في", "على", "الذي", "التي", "هذا", "هذه", "كان", "هناك", "مع", "إلى", "الى", "ثم"},
    "kmr": {"li", "ser", "di", "bi", "û", "ji", "ku", "ev", "ew", "dike", "dibe", "mirov", "cade"},
    "en": {"the", "a", "an", "of", "and", "with", "shows", "someone", "walking", "running"},
    BADINI: {"کەنگی", "بەرامبەر", "دەرگەهێ", "راوەستیا"},
}


def normalize_text(text: str) -> str:
    """Unicode-fold a query so Arabic/Kurdish spelling variants collide."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_AR_FOLD)
    text = text.replace("\u200c", " ").replace("\u200d", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def ascii_fold(text: str) -> str:
    """Fold Latin diacritics (ç/ê/î/ş/û) so unaccented typing still matches."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(normalize_text(text)) if t]


def detect_script(text: str) -> str:
    arabic = len(_ARABIC_SCRIPT.findall(text))
    latin = len(_LATIN_SCRIPT.findall(text))
    if arabic > latin:
        return "arabic"
    if latin > 0:
        return "latin"
    return "unknown"


@dataclass
class Match:
    concept_id: str
    term: str
    lang: str
    weight: float


@dataclass
class QueryPlan:
    """Everything the search engine needs to know about one natural-language query."""

    text: str
    normalized: str
    lang: str
    lang_confidence: float
    canonical_en: str
    expansions: list[str] = field(default_factory=list)
    concept_ids: list[str] = field(default_factory=list)
    motion_hint: float = 0.0
    matches: list[Match] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    action: str = ""
    appearance_subject: str = ""
    appearance_clothing: tuple[str, str] | None = None
    spoken_phrase: str | None = None

    @property
    def visual_text(self) -> str:
        """Keep English relations intact; bridge known terms in other languages."""
        if self.appearance_clothing:
            person, color = self.appearance_clothing
            return f"a {person} wearing a {color} shirt"
        if self.appearance_subject and (self.lang == "en" or not self.canonical_en):
            return self.appearance_subject
        if not self.canonical_en or (self.lang == "en" and (
            _EN_RELATION.search(self.normalized) or _NEGATIONS.intersection(tokenize(self.normalized))
        )):
            return self.normalized or self.text
        extra = [
            tok
            for tok in self.unmatched
            if _LATIN_SCRIPT.search(tok) or _ARABIC_SCRIPT.search(tok)
        ]
        return " ".join([self.canonical_en, *extra]).strip()[:200]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "lang": self.lang,
            "lang_name": LANG_NAMES.get(self.lang, self.lang),
            "lang_confidence": round(self.lang_confidence, 3),
            "canonical_en": self.canonical_en,
            "visual_text": self.visual_text,
            "expansions": self.expansions,
            "concept_ids": self.concept_ids,
            "motion_hint": round(self.motion_hint, 3),
            "action": self.action,
            "matches": [m.term for m in self.matches],
            "unmatched": self.unmatched,
        }


class LexiconBridge:
    """Loads the CC-BY-4.0 lexicon and turns any supported query into a QueryPlan."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or LEXICON_PATH)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.version = payload.get("version", "0")
        self.license = payload.get("license", "CC-BY-4.0")
        self.attribution = payload.get("attribution", "")
        self.entries: dict[str, dict] = {e["id"]: e for e in payload["entries"]}
        # lang -> normalized phrase -> (concept_id, weight)
        self._index: dict[str, dict[str, tuple[str, float]]] = {lang: {} for lang in LANGS}
        self._single: dict[str, dict[str, tuple[str, float]]] = {lang: {} for lang in LANGS}
        self._max_ngram = 1
        self._build_index()

    # -- index ------------------------------------------------------------
    def _build_index(self) -> None:
        for entry in self.entries.values():
            phrases: list[tuple[str, str]] = []
            for phrase in [entry["en"], *entry.get("en_syn", [])]:
                phrases.append(("en", phrase))
            for lang in ("ar", "ckb", "kmr"):
                for phrase in entry.get(lang, []):
                    phrases.append((lang, phrase))
            phrases.extend((BADINI, phrase) for phrase in _BADINI.get(entry["id"], ()))
            for lang, phrase in phrases:
                norm = normalize_text(phrase)
                if not norm:
                    continue
                priority = lang != "en" or norm == normalize_text(entry["en"])
                if priority or norm not in self._index[lang]:
                    self._index[lang][norm] = (entry["id"], 1.0)
                if len(norm.split()) == 1:
                    self._single[lang][norm] = self._index[lang][norm]
                if lang in ("en", "kmr", BADINI):
                    folded = normalize_text(ascii_fold(phrase))
                    if folded and folded != norm:
                        # lower weight so an exact diacritic match always wins
                        self._index[lang].setdefault(folded, (entry["id"], 0.9))
                        if len(folded.split()) == 1:
                            self._single[lang].setdefault(folded, (entry["id"], 0.9))
                self._max_ngram = max(self._max_ngram, len(norm.split()))

    # -- helpers ----------------------------------------------------------
    def entry(self, concept_id: str) -> dict | None:
        return self.entries.get(concept_id)

    def concept_phrases(self, max_synonyms: int = 3) -> list[tuple[str, str]]:
        """(phrase, concept_id) pairs used to tag clips at index time."""
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for cid, entry in self.entries.items():
            phrases = [entry["en"], *entry.get("en_syn", [])[:max_synonyms]]
            for phrase in phrases:
                key = normalize_text(phrase)
                if key and key not in seen:
                    seen.add(key)
                    out.append((phrase, cid))
        return out

    def fingerprint(self) -> str:
        blob = self.path.read_bytes()
        return hashlib.sha1(blob).hexdigest()[:12]

    # -- detection --------------------------------------------------------
    def _detect_language(self, text: str, tokens: list[str], matches: list[Match]) -> tuple[str, float]:
        script = detect_script(text)
        if script == "arabic":
            candidates = ("ckb", "ar", BADINI)
        elif script == "latin":
            candidates = ("en", "kmr")
        else:
            candidates = ("en",)

        scores = {lang: 0.0 for lang in candidates}
        for match in matches:
            if match.lang in scores:
                scores[match.lang] += 1.0 + 0.25 * len(match.term.split())
        for lang in candidates:
            markers = {normalize_text(term) for term in _LANG_MARKERS.get(lang, ())}
            scores[lang] += 0.5 * sum(1 for token in tokens if token in markers)

        # Arabic definite article / common particles are a strong signal.
        if script == "arabic":
            if any(t.startswith("ال") and len(t) > 3 for t in tokens):
                scores["ar"] += 0.6
            if any(ch in "ێۆڕڵ" for ch in text):
                scores["ckb"] += 0.3

        best = max(scores, key=scores.get) if scores else "en"
        total = sum(scores.values())
        confidence = (scores[best] / total) if total > 0 else 0.0
        if total == 0:
            best = "ckb" if script == "arabic" else "en"
        return best, confidence

    # -- main API ---------------------------------------------------------
    def analyze(self, query: str, lang: str | None = None) -> QueryPlan:
        """Parse a question in any of the five supported languages."""
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        if lang:
            lang = lang.lower()
            if lang not in LANGS:
                raise ValueError(f"unsupported language {lang!r}; expected one of {LANGS}")
        norm = normalize_text(query)
        subject = ""
        question = " ".join(query.split()).rstrip("?؟.! ")
        for candidate in (lang,) if lang else LANGS:
            appearance = re.fullmatch(_APPEARANCE[candidate], question, re.IGNORECASE)
            if appearance:
                subject = appearance["subject"] or appearance.groupdict().get("subject_first", "")
                lang = candidate
                break
        tokens = tokenize(subject or norm)
        # Correct a repeated final letter only when the resulting word is a
        # known English scene term. Preserve unknown modifiers and relations.
        corrections = {}
        if lang == "en" or (lang is None and detect_script(query) == "latin"):
            for token in tokens:
                shortened = re.sub(r"(.)\1+$", r"\1", token)
                if token not in self._single["en"] and shortened in self._single["en"]:
                    corrections[token] = shortened
            tokens = [corrections.get(token, token) for token in tokens]
            if subject and corrections:
                subject = re.sub(r"\w+", lambda m: corrections.get(m[0].lower(), m[0]), subject)
        # Explicit selection wins on shared vocabulary. Badini can also use
        # the existing Northern Kurdish lexicon for terms in the Latin script.
        preferred = (lang, "kmr") if lang == BADINI else (lang,)
        language_order = tuple(dict.fromkeys(code for code in (*preferred, *LANGS) if code in LANGS))
        # keep stopwords for language detection, drop them for matching
        stop = set()
        for lang_stop in _STOPWORDS.values():
            stop.update(normalize_text(word) for word in lang_stop)
        content = [t for t in tokens if t not in stop] or tokens

        matches: list[Match] = []
        used: set[int] = set()
        i = 0
        while i < len(content):
            matched_here = False
            # 1) longest exact phrase match (multi-word first, then single word)
            for n in range(min(self._max_ngram, len(content) - i), 0, -1):
                phrase = " ".join(content[i : i + n])
                for candidate_lang in language_order:
                    hit = self._index[candidate_lang].get(phrase)
                    if hit is None:
                        continue
                    cid, weight = hit
                    matches.append(Match(cid, phrase, candidate_lang, weight))
                    used.update(range(i, i + n))
                    i += n
                    matched_here = True
                    break
                if matched_here:
                    break
            # 2) affix-tolerant single-token fallback (پیاوێک -> پیاو, dimeşe -> meşe)
            if not matched_here:
                token = content[i]
                for candidate_lang in language_order:
                    for variant in _stem_variants(token, candidate_lang):
                        hit = self._single[candidate_lang].get(variant)
                        if hit is None:
                            continue
                        cid, weight = hit
                        matches.append(Match(cid, token, candidate_lang, weight * 0.85))
                        used.add(i)
                        matched_here = True
                        break
                    if matched_here:
                        break
                i += 1

        unmatched = [content[j] for j in range(len(content)) if j not in used]
        detected, confidence = (lang, 1.0) if lang else self._detect_language(query, tokens, matches)
        spoken = _EN_SPOKEN_PHRASE.fullmatch(question) if detected == "en" else None

        # canonical English, de-duplicated, order preserved
        canonical: list[str] = []
        expansions: list[str] = []
        concept_ids: list[str] = []
        for m in matches:
            entry = self.entries[m.concept_id]
            if m.concept_id not in concept_ids:
                concept_ids.append(m.concept_id)
                canonical.append(entry["en"])
                for syn in entry.get("en_syn", [])[:3]:
                    if syn not in expansions:
                        expansions.append(syn)
        motion = max((self.entries[c].get("motion", 0.0) for c in concept_ids), default=0.0)
        action_terms = _STOP_PHRASES[detected]
        padded = " " + " ".join(tokens) + " "
        negated = bool(set(tokens).intersection(_NEGATIONS))
        stop_action = not subject and not negated and any(
            " " + " ".join(tokenize(term)) + " " in padded for term in action_terms
        )
        # Apply color verification only when the shirt is the subject's distinguishing attribute.
        clothing = None
        if subject and not negated and len(concept_ids) == 3 and "shirt" in concept_ids:
            person = next((c for c in concept_ids if c in {"man", "woman", "person", "child"}), None)
            color = next((c for c in concept_ids if self.entries[c]["category"] == "color"), None)
            matched_words = Counter(word for match in matches for word in tokenize(match.term))
            extra_words = Counter(tokens) - matched_words
            if person and color and not extra_words.keys() - set(tokenize(_CLOTHING_WORDS[detected])):
                clothing = (person, color)

        return QueryPlan(
            text=query,
            normalized=norm,
            lang=detected,
            lang_confidence=confidence,
            canonical_en=" ".join(canonical),
            expansions=expansions,
            concept_ids=concept_ids,
            motion_hint=float(motion),
            matches=matches,
            unmatched=unmatched,
            action="stop" if stop_action else "",
            appearance_subject=subject,
            appearance_clothing=clothing,
            spoken_phrase=spoken["phrase"] if spoken else None,
        )

    def translate(self, query: str, target: str = "en") -> str:
        """Best-effort lexicon translation; returns the canonical string."""
        plan = self.analyze(query)
        if target == "en":
            return plan.canonical_en or plan.normalized
        entry_ids = plan.concept_ids
        words: list[str] = []
        for cid in entry_ids:
            entry = self.entries[cid]
            options = entry.get(target, [])
            if options:
                words.append(options[0])
        return " ".join(words) or plan.text


_DEFAULT: LexiconBridge | None = None


def default_bridge() -> LexiconBridge:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LexiconBridge()
    return _DEFAULT
