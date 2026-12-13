"""Find frame-anchored visual moments and independent timed-text matches on CPU."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..config import Config
from ..language.answers import build_answer
from ..language.lexicon import QueryPlan, default_bridge, normalize_text, tokenize
from ..recognition.grounding import grounding_detector, grounding_phrase
from ..recognition.subject_view import (
    MODEL_DIR, MODEL_FILE, FrameMatch, Subject, _coordinates, _follow_box, _source_sample,
    subject_detector, subject_for_query,
)
from ..storage.indexer import IndexReader
from ..util import get_logger, l2_normalize

log = get_logger("finder")
FrameScorer = Callable[[np.ndarray], np.ndarray]


@dataclass
class Moment:
    video_id: int
    video_name: str
    path: str
    start: float
    end: float
    score: float
    preview: float | None = None
    visual_score: float = 0.0
    speech_score: float = 0.0
    tag_score: float = 0.0
    motion_score: float = 0.0
    speech_text: str = ""
    timed_text_source: str = ""
    literal_text_match: bool = False
    action_evidence: str = ""
    concept_tags: list[str] = field(default_factory=list)
    clip_ids: list[int] = field(default_factory=list)
    first_matching_sec: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "video_name": self.video_name,
            "path": self.path,
            "start_sec": round(self.start, 3),
            "end_sec": round(self.end, 3),
            "preview_sec": round(self.preview if self.preview is not None else (self.start + self.end) / 2, 3),
            "first_matching_sec": round(self.first_matching_sec, 3) if self.first_matching_sec is not None else None,
            "duration_sec": round(self.duration, 3),
            "score": round(float(self.score), 4),
            "scores": {
                "visual": round(float(self.visual_score), 4),
                "speech": round(float(self.speech_score), 4),
                "tags": round(float(self.tag_score), 4),
                "motion": round(float(self.motion_score), 4),
            },
            "speech_text": self.speech_text,
            "timed_text_source": self.timed_text_source,
            "literal_text_match": self.literal_text_match,
            "action_evidence": self.action_evidence,
            "concept_tags": self.concept_tags,
            "clip_ids": self.clip_ids,
        }


def _minmax(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def _iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


class MomentFinder:
    def __init__(
        self,
        index: IndexReader,
        vision_encoder,
        text_encoder=None,
        cfg: Config | None = None,
        bridge=None,
    ) -> None:
        self.index = index
        self.vision = vision_encoder
        self.text = text_encoder
        self.cfg = cfg or Config.load()
        self.bridge = bridge or default_bridge()
        self.top_k = int(self.cfg.get("search.top_k", 5))
        self.candidates = int(self.cfg.get("search.candidates", 96))
        self.action_rerank = bool(self.cfg.get("search.action_rerank", True))
        self.frame_scan_limit = int(self.cfg.get("search.frame_scan_limit", 100_000))
        self.weights = dict(self.cfg.get("search.weights", {}) or {})
        self.fusion = str(self.cfg.get("search.fusion", "hybrid"))
        self.frame_ratio = float(self.cfg.get("search.frame_threshold_ratio", 0.58))
        self.min_span = float(self.cfg.get("search.min_span_seconds", 2.0))
        self.max_span = float(self.cfg.get("search.max_span_seconds", 24.0))
        self.dedupe_iou = float(self.cfg.get("search.dedupe_iou", 0.55))
        self.window = float(index.window)
        self.fps = float(index.fps)
        self._shirt_embeddings: dict[tuple[str, str], np.ndarray] = {}
        self._appearance_backgrounds: np.ndarray | None = None
        self.subject_model = self.cfg.path("project.models_dir") / MODEL_DIR
        self._object_refinements = {}

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int | None = None, lang: str | None = None) -> dict:
        t0 = time.perf_counter()
        plan = self.bridge.analyze(query, lang=lang)
        target = subject_for_query(plan, self.bridge) if plan.spoken_phrase is None else None
        if target is not None and getattr(self.index, "has_objects", False):
            indexed = self._indexed_appearance(plan, target, int(top_k or self.top_k))
            if indexed is not None:
                indexed["timings_ms"] = {"plan": round((time.perf_counter() - t0) * 1000, 2),
                                         "visual_encode": 0., "text_encode": 0., "retrieval_fusion": 0.}
                return indexed
        planned = time.perf_counter()
        visual_text = plan.visual_text
        if target is not None and not target.shirt:
            noun_phrase = f"{target.color} {target.noun}" if target.color else target.noun
            article = "an" if noun_phrase[0] in "aeiou" else "a"
            visual_text = f"{article} {noun_phrase}"
        q_vis = self.vision.encode_text([visual_text])[0]
        frame_scorer = self._appearance_scorer(plan, q_vis, visual_text) if plan.appearance_subject else None
        t1 = time.perf_counter()
        q_txt = None
        if frame_scorer is None and self.index.n_speech and self.index.faiss_speech is not None:
            text_query = plan.spoken_phrase if plan.spoken_phrase is not None else plan.text
            if tokenize(text_query):
                if self.index.meta.get("text_index_space") == "siglip2":
                    q_txt = q_vis if text_query == visual_text else self.vision.encode_text([text_query])[0]
                elif self.text is not None:
                    q_txt = self.text.encode_query(normalize_text(text_query) or text_query)
        t2 = time.perf_counter()
        output_limit = int(top_k or self.top_k)
        # A response limit of one must not prevent verification of other moments.
        retrieval_limit = max(output_limit, self.top_k) if target is not None else output_limit
        result = self._search_impl(plan, q_vis, q_txt, top_k=retrieval_limit, frame_scorer=frame_scorer)
        t3 = time.perf_counter()
        # A completed scan already checked adjacent samples for this subject.
        # Keep the source fallback for older/partial indexes and opt-in refinement.
        if (target is not None and plan.appearance_subject
                and (self.cfg.get("search.object_refine", False) or not self.index.covers_subject(target))
                and (self.subject_model / MODEL_FILE).is_file()):
            checked: set[tuple[str, float]] = set()
            verified = self._verify_appearance(target, result["results"], checked, limit=8)
            if verified is None:
                # The detector can confirm a subject that the embedding filter missed.
                fallback = self._search_impl(plan, q_vis, None, top_k=retrieval_limit)
                verified = self._verify_appearance(target, fallback["results"], checked, limit=12)
                if verified is None:
                    verified = self._verify_appearance(target, fallback["results"], set(), limit=4, refine=True)
                if verified is not None:
                    result = fallback
            if verified is not None:
                index, match = verified
                timestamp = round(match.timestamp, 3)
                hit = result["results"][index]
                if timestamp < hit["start_sec"]:
                    # Align replay with an earlier verified sighting outside the ranked span.
                    hit["start_sec"] = timestamp
                    hit["end_sec"] = min(hit["end_sec"], round(timestamp + self.window, 3))
                    hit["duration_sec"] = round(hit["end_sec"] - timestamp, 3)
                hit["preview_sec"] = timestamp
                hit["first_matching_sec"] = timestamp
                if index >= output_limit:
                    index = output_limit - 1
                    result["results"][index] = hit
                result["answer"] = build_answer(plan, result["results"], (index, timestamp))
                result["answer"]["detector"] = match.detector
                result["subject_box"] = match.box
        elif target is None and (phrase := grounding_phrase(plan)):
            self._ground_appearance(plan, phrase, result)
        result["results"] = result["results"][:output_limit]
        result["timings_ms"] = {
            "plan": round((planned - t0) * 1000.0, 2),
            "visual_encode": round((t1 - planned) * 1000.0, 2),
            "text_encode": round((t2 - t1) * 1000.0, 2),
            "retrieval_fusion": round((t3 - t2) * 1000.0, 2),
            "verification": round((time.perf_counter() - t3) * 1000.0, 2),
        }
        return result

    def _ground_appearance(self, plan: QueryPlan, phrase: str, result: dict) -> None:
        """Localize an object in two nearby source frames before exposing a timecode."""
        hits = result["results"]
        try:
            from ..recognition.grounding import MODEL_FILE as GROUNDING_FILE

            if not hits or not (self.cfg.models_dir / GROUNDING_FILE).is_file():
                return
            detector = grounding_detector(self.cfg.models_dir)
            if detector is None:
                return
            selected = sorted(enumerate(hits[:2]), key=lambda pair: pair[1]["preview_sec"])
            for index, hit in selected:
                path = Path(hit["path"])
                first = _source_sample(path, hit["preview_sec"])
                if first is None:
                    continue
                candidates = detector.detect(first[1], phrase)
                if not candidates:
                    continue
                second = _source_sample(path, first[0] + .25)
                if second is None or second[0] - first[0] > .45:
                    continue
                later = detector.detect(second[1], phrase)
                box = next((box for _, box in candidates if _follow_box(box, later, .5) is not None), None)
                if box is None:
                    continue
                timestamp = round(first[0], 3)
                hit.update(preview_sec=timestamp, first_matching_sec=timestamp)
                result["answer"] = build_answer(plan, hits, (index, timestamp))
                result["answer"].update(detector="grounding-dino-tiny", search_scope="ranked_source_frames")
                result["subject_box"] = _coordinates(box)
                return
        except (OSError, RuntimeError, ValueError) as exc:
            log.warning("Optional object fallback failed: %s", exc)

    def _indexed_appearance(self, plan: QueryPlan, target: Subject, limit: int) -> dict | None:
        observations = self.index.object_appearances(target, limit)
        if not observations:
            return None
        hits = []
        matches = []
        refine_object = bool(self.cfg.get("search.object_refine", False))
        for row in observations:
            match = FrameMatch(row["t"], row["box"], "yolox-small")
            key = (row["video_id"], target, row["t"])
            if refine_object and key not in self._object_refinements:
                try:
                    match = subject_detector(self.subject_model).refine_observation(
                        Path(row["path"]), match, target, row["fps"])
                except (OSError, RuntimeError) as exc:
                    log.debug("Could not refine stored observation: %s", exc)
                if len(self._object_refinements) >= 256:
                    self._object_refinements.pop(next(iter(self._object_refinements)))
                self._object_refinements[key] = match
            if refine_object:
                match = self._object_refinements[key]
            matches.append(match)
            timestamp = round(match.timestamp, 3)
            hits.append(Moment(
                video_id=row["video_id"], video_name=row["video_name"], path=row["path"],
                start=timestamp, end=min(row["duration"], timestamp + self.window), score=row["score"],
                preview=timestamp, first_matching_sec=timestamp,
                concept_tags=list(plan.concept_ids),
            ).to_dict())
        answer = build_answer(plan, hits, (0, round(matches[0].timestamp, 3)))
        answer.update(detector=matches[0].detector, search_scope="chronological_object_index",
                      sample_period_sec=round(1 / observations[0]["fps"], 3))
        return {"query": plan.text, "plan": plan.to_dict(), "answer": answer, "results": hits,
                "subject_box": matches[0].box}

    def _verify_appearance(
        self, target: Subject, hits: list[dict], checked: set[tuple[str, float]], *, limit: int, refine: bool = False,
    ) -> tuple[int, FrameMatch] | None:
        if not hits:
            return None
        try:
            detector = subject_detector(self.subject_model)
        except Exception as exc:
            log.warning("Could not load the subject detector: %s", exc)
            return None
        if refine and detector.refiner is None:
            return None
        probes = []
        for i, hit in enumerate(hits):
            first, peak = hit["first_matching_sec"], hit["preview_sec"]
            if first is None:
                continue
            start, end = hit["start_sec"], hit["end_sec"]
            _, times = self.index.frames_for_video(hit["video_id"], start - .0005, end)
            times = [round(t, 3) for t in times if round(t, 3) < end]
            if not times:
                continue
            # Try each span's earliest sample and peak before spending more checks
            # on visually similar frames from a single span.
            order = dict.fromkeys((times[0], first, peak, *times))
            sampled = set(times)
            probes.append([(i, t) for t in order if t in sampled])
        for batch in zip_longest(*probes):
            for probe in batch:
                if probe is None:
                    continue
                i, timestamp = probe
                hit = hits[i]
                path = hit["path"]
                key = (path, timestamp)
                if key in checked:
                    continue
                if len(checked) >= limit:
                    return None
                checked.add(key)
                match = (detector.match_at(Path(path), timestamp, target, refine=True) if refine
                         else detector.match_at(Path(path), timestamp, target))
                if match is not None and round(match.timestamp, 3) < hit["end_sec"]:
                    earlier = sorted({t for span in probes for j, t in span
                                      if hits[j]["video_id"] == hit["video_id"] and t < match.timestamp
                                      and (path, t) not in checked})
                    return i, detector.earlier_match(Path(path), match, target, self.fps, earlier)
        return None

    def search_vector(self, q_vis: np.ndarray, query: str = "", top_k: int | None = None) -> dict:
        """Retrieval-only entry point used by the oracle metric test."""
        plan = self.bridge.analyze(query) if query else QueryPlan(
            text="", normalized="", lang="en", lang_confidence=0.0, canonical_en=""
        )
        q_txt = None
        if self.text is not None and self.index.faiss_speech is not None and self.index.n_speech > 0 and query:
            q_txt = self.text.encode_query(query)
        return self._search_impl(plan, l2_normalize(np.asarray(q_vis, dtype=np.float32)), q_txt, top_k=top_k)

    # ------------------------------------------------------------------
    # core
    # ------------------------------------------------------------------
    def _appearance_scorer(self, plan: QueryPlan, q_vis: np.ndarray, visual_text: str) -> FrameScorer:
        if plan.appearance_clothing:
            queries = self._shirt_queries(*plan.appearance_clothing)
            return lambda frames: self._shirt_scores(frames, queries)

        if self._appearance_backgrounds is None:
            self._appearance_backgrounds = self.vision.encode_text([
                "an empty scene", "a blank screen", "a plain background",
            ])
        photo_prompt = self.vision.encode_text([f"a photo of {visual_text}"])[0]
        queries = np.vstack(((q_vis + photo_prompt) / 2, self._appearance_backgrounds))
        return lambda frames: self._appearance_scores(frames, queries)

    @staticmethod
    def _appearance_scores(frames: np.ndarray, queries: np.ndarray) -> np.ndarray:
        scores = np.einsum("ij,kj->ik", frames, queries)
        subject = scores[:, 0]
        background = scores[:, 1:].max(axis=1)
        # Cosine similarity before ranking: weak candidates must stay weak even
        # when every frame in the library is unrelated to the question.
        supported = (subject >= 0.085) & (subject >= background - 0.015)
        return np.where(supported, subject, -np.inf)

    def _shirt_queries(self, person: str, color: str) -> np.ndarray:
        key = (person, color)
        if key not in self._shirt_embeddings:
            colors = [color, *(cid for cid, entry in self.bridge.entries.items()
                               if cid != color and entry["category"] == "color")]
            phrases = [phrase for candidate in colors for phrase in (
                f"a {person} wearing a {candidate} shirt",
                f"a person in a {candidate} T-shirt",
                f"a {candidate} shirt worn by a person",
            )]
            backgrounds = [f"a {candidate} background" for candidate in colors]
            vectors = self.vision.encode_text([*phrases, *backgrounds, "a person", "an empty scene"])
            shirt_vectors = vectors[:len(phrases)].reshape(len(colors), 3, -1).mean(axis=1)
            self._shirt_embeddings[key] = np.concatenate((shirt_vectors, vectors[len(phrases):]))
        return self._shirt_embeddings[key]

    @staticmethod
    def _shirt_scores(frames: np.ndarray, queries: np.ndarray) -> np.ndarray:
        scores = np.einsum("ij,kj->ik", frames, queries)
        shirts, backgrounds = np.split(scores[:, :-2], 2, axis=1)
        person, empty = scores[:, -2:].T
        requested = shirts[:, 0]
        # Color evidence that is better explained by the background counts less.
        contextual = shirts - np.maximum(backgrounds - shirts, 0.0)
        margin = contextual[:, 0] - contextual[:, 1:].max(axis=1)
        # Small tolerances allow for context in a real frame while rejecting an empty
        # scene or a vivid background that resembles the requested color.
        supported = ((requested >= 0.055) & (margin >= 0.002)
                     & (person >= empty - 0.006) & (requested >= empty - 0.014)
                     & (requested >= backgrounds[:, 0] - 0.010))
        return np.where(supported, contextual[:, 0] + 0.5 * margin, -np.inf)

    def _search_impl(
        self, plan: QueryPlan, q_vis: np.ndarray, q_txt, top_k: int | None,
        frame_scorer: FrameScorer | None = None,
    ) -> dict:
        top_k = int(top_k or self.top_k)
        k = max(self.candidates, top_k * 4)

        vis_scores: dict[int, float] = {}
        vis_rank: dict[int, int] = {}
        if frame_scorer is not None and 0 < self.index.n_frames <= self.frame_scan_limit:
            frame_scores = np.empty(self.index.n_frames, dtype=np.float32)
            for start, block in self.index.frame_blocks():
                frame_scores[start:start + len(block)] = frame_scorer(block)
            peaks = self.index.clip_best_frame_scores(frame_scores)
            order = np.argsort(-peaks, kind="stable")[:k]
            vis_scores = {int(cid): float(peaks[cid]) for cid in order if np.isfinite(peaks[cid])}
            vis_rank = {cid: rank for rank, cid in enumerate(vis_scores)}
        elif plan.spoken_phrase is None and self.index.faiss_clips is not None and self.index.n_clips > 0:
            scores, ids = self.index.faiss_clips.search(np.ascontiguousarray(q_vis[None, :]), min(k, self.index.n_clips))
            for rank, (score, cid) in enumerate(zip(scores[0], ids[0])):
                if cid < 0:
                    continue
                vis_scores[int(cid)] = float(score)
                vis_rank[int(cid)] = rank
            if 0 < self.index.n_frames <= self.frame_scan_limit:
                peaks = self.index.clip_frame_scores(q_vis)
                count = min(k, len(peaks))
                best = np.argpartition(-peaks, count - 1)[:count]
                extra = [int(cid) for cid in best if cid not in vis_scores and np.isfinite(peaks[cid])]
                if extra:
                    vectors = self.index.clip_vectors(extra)
                    vis_scores.update(zip(extra, np.einsum("ij,j->i", vectors, q_vis).tolist()))
                for cid, score in vis_scores.items():
                    if np.isfinite(peaks[cid]):
                        vis_scores[cid] = 0.55 * score + 0.45 * float(peaks[cid])
                vis_rank = {cid: rank for rank, cid in enumerate(sorted(vis_scores, key=vis_scores.get, reverse=True))}

        candidate_ids = sorted(vis_scores)
        clips = {c["id"]: c for c in self.index.clips_by_ids(candidate_ids)}
        candidate_ids = [cid for cid in candidate_ids if cid in clips]

        # ---- concept / tag channel ---------------------------------------
        tag_weights = self._concept_weights(plan, q_vis)
        tag_scores: dict[int, float] = {}
        tag_scale = max(1e-6, sum(tag_weights.values()) / 2.0)
        for cid in candidate_ids:
            tags = clips[cid]["tags"]
            if not tags or not tag_weights:
                tag_scores[cid] = 0.0
                continue
            total = sum(tag_weights.get(t, 0.0) for t in dict.fromkeys(tags))
            tag_scores[cid] = min(1.0, total / tag_scale)

        # ---- normalise + fuse --------------------------------------------
        vis_n = _minmax({cid: vis_scores[cid] for cid in candidate_ids if cid in vis_scores})
        mot_raw = {cid: float(clips[cid]["motion"]) for cid in candidate_ids}
        mot_n = _minmax(mot_raw)

        w = self.weights
        wv, wt, wm = (
            float(w.get("visual", 1.0)),
            float(w.get("tags", 0.35)),
            float(w.get("motion", 0.1)),
        )
        wsum = max(1e-6, wv + wt + wm)
        motion_hint = float(getattr(plan, "motion_hint", 0.0) or 0.0)

        rrf_n = _minmax({cid: 1.0 / (60.0 + rank) for cid, rank in vis_rank.items()})

        fused: dict[int, float] = {}
        for cid in candidate_ids:
            base = (
                wv * vis_n.get(cid, 0.0)
                + wt * tag_scores.get(cid, 0.0)
                + wm * mot_n.get(cid, 0.0) * (0.3 + 0.7 * motion_hint)
            ) / wsum
            if self.fusion == "zscore":
                score = base
            elif self.fusion == "rrf":
                score = 0.5 * base + 0.5 * rrf_n.get(cid, 0.0)
            else:  # hybrid
                score = 0.72 * base + 0.28 * rrf_n.get(cid, 0.0)
            fused[cid] = float(score)

        ordered = sorted((vis_scores if frame_scorer is not None else fused).items(),
                         key=lambda kv: kv[1], reverse=True)
        events = {}
        if self.action_rerank and plan.action == "stop":
            for cid, _ in ordered[:64]:
                clip = clips[cid]
                center = (clip["start"] + clip["end"]) / 2
                nearby = self.index.stop_events(clip["video_id"], clip["start"], clip["end"])
                if nearby:
                    event = max(nearby, key=lambda item: item[2] - abs(item[1] - center) * 0.03)
                    events[cid] = event
                    fused[cid] += 0.55 * event[2]
            ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)

        # ---- spans --------------------------------------------------------
        moments = self._build_spans(
            ordered=ordered,
            clips=clips,
            q_vis=q_vis,
            vis_n=vis_n,
            tag_scores=tag_scores,
            mot_n=mot_n,
            events=events,
            limit=k if frame_scorer is not None else max(40, top_k * 8),
            frame_scorer=frame_scorer,
        )
        text_moments = self._text_moments(plan, q_txt, k)
        moments.extend(text_moments)
        moments.sort(key=lambda moment: moment.score, reverse=True)
        moments = self._dedupe(moments)[:top_k]
        hits = [moment.to_dict() for moment in moments]
        return {
            "query": plan.text,
            "plan": plan.to_dict(),
            "answer": build_answer(plan, hits),
            "results": hits,
            "candidates": len(candidate_ids),
            "text_candidates": len(text_moments),
        }

    def _text_moments(self, plan: QueryPlan, query: np.ndarray | None, limit: int) -> list[Moment]:
        if query is None or not self.index.n_speech or self.index.faiss_speech is None:
            return []
        scores, ids = self.index.faiss_speech.search(query[None, :], min(limit, self.index.n_speech))
        raw = {int(sid): float(score) for sid, score in zip(ids[0], scores[0]) if sid >= 0}
        if not raw:
            return []
        spoken = plan.spoken_phrase is not None
        query_tokens = tokenize(plan.spoken_phrase if spoken else plan.text)
        phrase = " " + " ".join(query_tokens) + " "
        best = max(raw.values())
        weight = float(self.weights.get("speech", 0.9))
        moments = []
        for row in self.index.speech_by_ids(raw):
            start = max(0.0, row["start"])
            end = min(row["end"], row["duration"], start + self.max_span)
            if end <= start:
                continue
            # Keep semantic matches available for cross-language search, but exact
            # phrases can outrank visually similar scenes without shared captions.
            literal = bool(query_tokens and (spoken or len(query_tokens) >= 2)
                           and phrase in (" " + " ".join(tokenize(row["text"])) + " "))
            if spoken and (row["source"] != "speech" or not literal):
                continue
            similarity = max(0.0, 1.0 - (best - raw[row["id"]]) / 0.15)
            score = weight * (0.65 * similarity + 0.50 * literal)
            moments.append(Moment(
                video_id=row["video_id"], video_name=row["video_name"], path=row["path"],
                start=start, end=end, score=score, speech_score=similarity,
                speech_text=row["text"], timed_text_source=row["source"], literal_text_match=literal,
                clip_ids=[row["clip_id"]] if row["clip_id"] is not None else [],
            ))
        return moments

    # ------------------------------------------------------------------
    def _concept_weights(self, plan: QueryPlan, q_vis: np.ndarray) -> dict[str, float]:
        concepts = self.index.concepts
        weights: dict[str, float] = {}
        if concepts is not None and len(self.index.concept_ids):
            sims = np.asarray(concepts, dtype=np.float32) @ q_vis
            ids = self.index.concept_ids
            per_concept: dict[str, float] = {}
            for cid, sim in zip(ids, sims):
                if sim > per_concept.get(cid, -1.0):
                    per_concept[cid] = float(sim)
            if per_concept:
                top = sorted(per_concept.items(), key=lambda kv: kv[1], reverse=True)[:8]
                lo = min(s for _, s in top)
                hi = max(s for _, s in top)
                for cid, sim in top:
                    norm = 1.0 if hi - lo < 1e-9 else (sim - lo) / (hi - lo)
                    weights[cid] = 0.8 * float(norm)
        for cid in plan.concept_ids:
            weights[cid] = max(weights.get(cid, 0.0), 1.0)
        return weights

    def _build_spans(
        self,
        ordered: Sequence[tuple[int, float]],
        clips: dict[int, dict],
        q_vis: np.ndarray,
        vis_n: dict[int, float],
        tag_scores: dict[int, float],
        mot_n: dict[int, float],
        events: dict[int, tuple[float, float, float]],
        limit: int,
        frame_scorer: FrameScorer | None,
    ) -> list[Moment]:
        moments: list[Moment] = []

        for peak_id, peak_score in ordered[:limit]:
            peak = clips[peak_id]
            event = events.get(peak_id)
            first_matching_sec = None
            if event:
                start, end, _ = event
                preview = end - 1.0 / self.fps
            else:
                start, end, preview, first_matching_sec = self._refine_span(
                    peak["video_id"], peak["start"], peak["end"], q_vis, frame_scorer,
                )
                span = max(self.min_span, min(self.max_span, end - start))
                start = max(0.0, (start + end - span) / 2.0)
                end = start + span
            end = min(end, peak["duration"])
            start = min(start, end)
            if first_matching_sec is not None and first_matching_sec >= end:
                first_matching_sec = None
            if frame_scorer is not None and first_matching_sec is None:
                continue

            moments.append(
                Moment(
                    video_id=int(peak["video_id"]),
                    video_name=peak["video_name"],
                    path=peak["path"],
                    start=round(float(start), 3),
                    end=round(float(end), 3),
                    score=float(peak_score),
                    preview=max(start, min(preview, end)),
                    visual_score=float(vis_n.get(peak_id, 0.0)),
                    tag_score=float(tag_scores.get(peak_id, 0.0)),
                    motion_score=float(mot_n.get(peak_id, 0.0)),
                    action_evidence="motion_then_still" if event else "",
                    concept_tags=list(dict.fromkeys(peak["tags"]))[:6],
                    clip_ids=[peak_id],
                    first_matching_sec=first_matching_sec,
                )
            )
        return moments

    def _refine_span(
        self, video_id: int, start: float, end: float, q_vis: np.ndarray,
        frame_scorer: FrameScorer | None = None,
    ) -> tuple[float, float, float, float | None]:
        """Anchor to a matching frame inside the clip, then extend until the evidence changes."""
        pad = self.window
        lo = max(0.0, start - pad)
        hi = end + pad
        embs, times = self.index.frames_for_video(video_id, lo, hi)
        ts = np.asarray(times)
        anchors = np.flatnonzero((ts >= start - 0.0005) & (ts < end - 0.0005))
        if not len(anchors):
            return start, end, (start + end) / 2, None

        sims = frame_scorer(embs) if frame_scorer is not None else np.einsum("ij,j->i", embs, q_vis)
        peak = anchors[np.argmax(sims[anchors])]
        if frame_scorer is not None:
            supporting = np.isfinite(sims)
            if not supporting[peak]:
                return start, end, (start + end) / 2, None
        else:
            base = min(float(sims[peak]), float(np.percentile(sims, 25)))
            threshold = sims[peak] - max(0.015, (1.0 - self.frame_ratio) * (sims[peak] - base))
            supporting = sims >= threshold
        adjacent = np.einsum("ij,ij->i", embs[:-1], embs[1:])
        period = 1.0 / self.fps
        linked = (adjacent >= 0.80) & (np.diff(ts) <= 1.8 * period)
        left = right = peak
        while left > 0 and linked[left - 1] and supporting[left - 1]:
            left -= 1
        while right + 1 < len(ts) and linked[right] and supporting[right + 1]:
            right += 1
        preview = float(ts[peak])
        new_start, new_end = float(ts[left]), float(ts[right]) + period
        # If the run is long, keep its strongest frame inside the returned interval.
        if new_end - new_start > self.max_span:
            new_start = max(new_start, min(preview - self.max_span / 2, new_end - self.max_span))
            new_end = new_start + self.max_span
        first_in_span = float(ts[np.searchsorted(ts, new_start)])
        return new_start, new_end, preview, first_in_span

    def _dedupe(self, moments: list[Moment]) -> list[Moment]:
        kept: list[Moment] = []
        for m in moments:
            if any(
                k.video_id == m.video_id and _iou((k.start, k.end), (m.start, m.end)) > self.dedupe_iou
                for k in kept
            ):
                continue
            kept.append(m)
        return kept
