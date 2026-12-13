"""Optional Grounding DINO source-frame checks for concrete object phrases."""

import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tokenizers import Tokenizer

from ..language.lexicon import QueryPlan, tokenize
from .vision_encoder import _session_options

MODEL_FILE = Path("grounding-dino-tiny/onnx/model_uint8.onnx")
TOKENIZER = Path("grounding-dino-tiny/tokenizer.json")
# Ground nouns that are missing from the fixed detector without treating
# arbitrary activities, names or relationships as object labels.
_OBJECT = re.compile(
    r"(?:(?:a|an|the) )?(?:(?:small|large|striped|folded|open|closed|round|square) ){0,2}"
    r"(?:umbrella|parasol|parking meter|street lamp|traffic cone|traffic light|bench|stroller|"
    r"suitcase|backpack|scooter|shopping cart|wheelchair|fountain|fire hydrant|bottle|handbag)"
)


def grounding_phrase(plan: QueryPlan) -> str | None:
    if not plan.appearance_subject or plan.action or plan.spoken_phrase is not None or plan.appearance_clothing:
        return None
    if plan.lang != "en" and plan.unmatched:
        return None
    phrase = " ".join(tokenize(plan.appearance_subject if plan.lang == "en" else plan.canonical_en))
    return phrase if _OBJECT.fullmatch(phrase) else None


class GroundingDetector:
    def __init__(self, models: Path) -> None:
        import onnxruntime as ort

        self.tokenizer = Tokenizer.from_file(str(models / TOKENIZER))
        self.session = ort.InferenceSession(str(models / MODEL_FILE), sess_options=_session_options(intra_threads=4),
                                            providers=["CPUExecutionProvider"])
        self.mean = np.float32([.485, .456, .406])
        self.std = np.float32([.229, .224, .225])
        self.pixel_mask = np.ones((1, 800, 800), dtype=np.int64)

    @lru_cache(maxsize=32)
    def _prompt(self, phrase: str) -> tuple[dict, list[int]]:
        encoded = self.tokenizer.encode(phrase + ".")
        columns = [index for index, (start, end) in enumerate(encoded.offsets)
                   if end > start and start < len(phrase) and phrase[start:end] not in {"a", "an", "the"}]
        return {"input_ids": np.array([encoded.ids], dtype=np.int64),
                "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
                "attention_mask": np.array([encoded.attention_mask], dtype=np.int64)}, columns

    def detect(self, frame: np.ndarray, phrase: str) -> list[tuple[float, np.ndarray]]:
        rgb = cv2.cvtColor(cv2.resize(frame, (800, 800), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        values = (rgb.astype(np.float32) / 255 - self.mean) / self.std
        prompt, columns = self._prompt(phrase)
        if not columns:
            return []
        logits, boxes = self.session.run(["logits", "pred_boxes"], {
            **prompt, "pixel_mask": self.pixel_mask,
            "pixel_values": np.ascontiguousarray(values.transpose(2, 0, 1)[None]),
        })
        # A single high word score cannot certify a multiword description.
        scores = 1 / (1 + np.exp(-np.clip(logits[0][:, columns], -30, 30)))
        candidates = []
        for index in np.argsort(-scores.min(axis=1))[:6]:
            score = float(scores[index].min())
            if score < .24 or scores[index].max() < .32:
                continue
            center, radius = boxes[0, index, :2], boxes[0, index, 2:] / 2
            box = np.clip(np.r_[center - radius, center + radius], 0., 1.)
            if .00015 < np.prod(box[2:] - box[:2]) < .85:
                candidates.append((float(scores[index].mean()), box))
        return candidates


@lru_cache(maxsize=1)
def grounding_detector(models: Path) -> GroundingDetector | None:
    if (models / MODEL_FILE).is_file() and (models / TOKENIZER).is_file():
        return GroundingDetector(models)
    return None
