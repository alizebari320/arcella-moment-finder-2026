"""Run the RT-DETRv2 R18 COCO export on CPU for difficult source frames."""

from pathlib import Path

import cv2
import numpy as np

from .vision_encoder import _session_options

MODEL_PATH = Path("rtdetr-v2-r18/onnx/model_uint8.onnx")
INPUT_SIZE = 416


class RTDETR:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), sess_options=_session_options(intra_threads=4),
                                            providers=["CPUExecutionProvider"])

    def detect(self, frame: np.ndarray, target: int) -> list[tuple[float, np.ndarray]]:
        # The ONNX export expects stretched RGB, rescaled to [0, 1]. Its COCO
        # label order matches YOLOX, and it predicts normalized center/size boxes.
        resized = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        logits, boxes = self.session.run(["logits", "pred_boxes"], {"pixel_values": pixels})
        logits, boxes = logits[0], boxes[0]
        scores = 1 / (1 + np.exp(-np.clip(logits[:, target], -80, 80)))
        selected = (logits.argmax(axis=1) == target) & (scores >= .65)
        centers, radii = boxes[selected, :2], boxes[selected, 2:] / 2
        corners = np.clip(np.concatenate((centers - radii, centers + radii), axis=1), 0., 1.)
        return list(zip(scores[selected].tolist(), corners))
