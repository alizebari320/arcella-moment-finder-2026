from unittest import TestCase

import numpy as np

from src.language.answers import build_answer
from src.language.lexicon import BADINI, LexiconBridge
from src.search.moment_finder import MomentFinder


class BadiniAppearanceTest(TestCase):
    def test_appearance_questions_use_first_matching_frame(self):
        bridge = LexiconBridge()
        hit = {
            "first_matching_sec": 8.0,
            "preview_sec": 10.0,
            "timed_text_source": "",
            "action_evidence": "",
        }
        questions = (
            ("کەنگی زەلامێ کو کراسەکێ شین ل بەر کری دیار دبیت؟", "زەلامێ کو کراسەکێ شین ل بەر کری"),
            ("کەنگی زەلامێ کو کراسەکێ شین ل بەر کری دیار دبێت؟", "زەلامێ کو کراسەکێ شین ل بەر کری"),
            ("لە چ دەمێ دا زەلامێ کراس شین دیار دبیت؟", "زەلامێ کراس شین"),
            ("زەلامێ کراس شین ل چ دەمێ دیار دبیت؟", "زەلامێ کراس شین"),
            ("ل چ چرکەیێ زەلامێ کراس شین دیار دبیت؟", "زەلامێ کراس شین"),
            ("کەنگی پیاڤێ ب کراسێ شین دێ دیار بیت؟", "پیاڤێ ب کراسێ شین"),
        )
        for query, subject in questions:
            for lang in (None, BADINI):
                with self.subTest(query=query, lang=lang):
                    plan = bridge.analyze(query, lang=lang)
                    self.assertEqual(plan.lang, BADINI)
                    self.assertEqual(plan.appearance_subject, subject)
                    self.assertEqual(plan.visual_text, "a man wearing a blue shirt")
                    self.assertIsNone(build_answer(plan, [hit])["timestamp_sec"])
                    answer = build_answer(plan, [hit], (0, hit["first_matching_sec"]))
                    self.assertEqual(answer["kind"], "appearance")
                    self.assertEqual(answer["timestamp_sec"], 8.0)

    def test_missing_yellow_shirt_names_the_subject_without_a_timestamp(self):
        question = "کەنگی پیاڤێ ب کراسێ زەرد دێ دیار بیت؟"
        plan = LexiconBridge().analyze(question)
        self.assertEqual(plan.appearance_clothing, ("man", "yellow"))
        answer = build_answer(plan, [])
        self.assertEqual(answer["lang"], BADINI)
        self.assertIn("پیاڤێ ب کراسێ زەرد", answer["text"])
        self.assertIsNone(answer["timestamp_sec"])
        self.assertIsNone(answer["result_index"])

    def test_color_of_the_background_is_not_shirt_evidence(self):
        # Similarities to yellow shirt, blue shirt, yellow background, blue
        # background, person, and empty scene, in that order.
        similarities = np.array([
            [0.092, 0.090, 0.103, 0.091, 0.101, 0.093],  # Blue shirt, yellow wall.
            [0.073, 0.042, 0.118, 0.048, 0.057, 0.076],  # Yellow wall alone.
            [0.105, 0.064, 0.108, 0.058, 0.101, 0.091],  # Yellow shirt.
        ], dtype=np.float32)
        scores = MomentFinder._shirt_scores(similarities, np.eye(6, dtype=np.float32))
        self.assertEqual(np.isfinite(scores).tolist(), [False, False, True])
