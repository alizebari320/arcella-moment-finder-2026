import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.language.answers import build_answer
from src.language.lexicon import BADINI, default_bridge
from src.recognition.subject_view import FrameMatch, Subject, SubjectDetector, _color_support, subject_for_query
from src.search.moment_finder import MomentFinder


class SubjectViewTest(unittest.TestCase):
    def setUp(self):
        self.bridge = default_bridge()

    def subject(self, query, lang="en"):
        return subject_for_query(self.bridge.analyze(query, lang), self.bridge)

    def test_blue_shirt_keeps_its_color_in_five_languages(self):
        questions = {
            "en": "When does the man in the blue shirt appear?",
            "ar": "متى يظهر الرجل الذي يرتدي قميص أزرق؟",
            "ckb": "کەی پیاوەکە بە کراسی شین دەردەکەوێت؟",
            BADINI: "کەنگی پیاڤێ ب کراسێ شین دێ دیار بیت؟",
            "kmr": "Kengê zilam bi kirasê şîn xuya dibe?",
        }
        for lang, question in questions.items():
            with self.subTest(lang=lang):
                self.assertEqual(self.subject(question, lang), Subject("man", "blue", shirt=True))

    def test_concrete_queries_keep_the_requested_object(self):
        self.assertEqual(self.subject("a soccer ball"), Subject("ball"))
        self.assertEqual(self.subject("When does the white car appear?"), Subject("car", "white"))
        self.assertEqual(self.subject("Where is the elephant?"), Subject("elephant"))
        self.assertEqual(self.subject("When does the yellow shirt appear?"), Subject("person", "yellow", shirt=True))
        self.assertEqual(self.subject("أين السيارة؟", "ar"), Subject("car"))
        self.assertEqual(self.subject("کەنگی کەسەک دێ دیار بیت؟", BADINI), Subject("person"))
        self.assertEqual(self.subject("What time does a car first enter the frame?"), Subject("car"))

    def test_red_car_questions_keep_the_color_constraint(self):
        questions = (
            "Where does a red car appear?",
            "At what point do you see a red car?",
            "When can you see the red car?",
            "Tell me when a red car appears.",
            "Please find a red car",
            "Is there any red car in this video?",
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(self.subject(question), Subject("car", "red"))
        self.assertEqual(self.subject("أين تظهر السيارة الحمراء؟", "ar"), Subject("car", "red"))

    def test_first_appearance_word_order_and_repeated_letter_typo(self):
        questions = (
            ("where for the first time a green carr appears", "en"),
            ("Where does a green car appear for the first time?", "en"),
            ("When does a green car first appear?", "en"),
            ("کەی ئۆتۆمبێلە سەوزەکە یەکەم جار دەردەکەوێت؟", "ckb"),
            ("Kengê otomobîla kesk cara yekem xuya dibe?", "kmr"),
            ("Kengê cara yekem otomobîla kesk xuya dibe?", "kmr"),
        )
        for query, lang in questions:
            with self.subTest(query=query, lang=lang):
                self.assertEqual(self.subject(query, lang), Subject("car", "green"))
        self.assertIsNone(self.subject("When does a car near a green tree appear?"))

    def test_fast_object_labels_and_grounding_constraints(self):
        from src.recognition.grounding import grounding_phrase

        self.assertEqual(self.subject("When does a parking meter appear?"), Subject("parking meter"))
        self.assertEqual(self.subject("متى تظهر مظلة؟", "ar"), Subject("umbrella"))
        self.assertEqual(self.subject("Kengê sîwan xuya dibe?", "kmr"), Subject("umbrella"))
        phrase = grounding_phrase(self.bridge.analyze("When does a striped umbrella appear?"))
        self.assertEqual(phrase, "a striped umbrella")
        for q in ("When does a car near a bench appear?", "When does a street lamp turn on?"):
            self.assertIsNone(grounding_phrase(self.bridge.analyze(q)))

    def test_relations_unknown_modifiers_and_identities_do_not_get_a_partial_box(self):
        for query in ("When does a car in front of a tree appear?", "When does the striped car appear?",
                      "When does a woman near a blue shirt appear?", "When does James appear?",
                      "a close-up of a face", "a dog and a cat"):
            with self.subTest(query=query):
                self.assertIsNone(self.subject(query))

    def test_shirt_color_requires_torso_evidence_distinct_from_the_background(self):
        frame = np.full((100, 100, 3), (0, 255, 255), dtype=np.uint8)
        person = np.array([.35, .1, .65, .9])
        self.assertEqual(_color_support(frame, person, Subject("man", "yellow", shirt=True)), 0.)
        frame[26:54, 40:60] = (255, 0, 0)
        self.assertGreater(_color_support(frame, person, Subject("man", "blue", shirt=True)), .9)
        self.assertEqual(_color_support(frame, person, Subject("man", "yellow", shirt=True)), 0.)

    def test_verified_answer_can_skip_a_higher_ranked_false_match(self):
        index = Mock(window=6, fps=1)
        index.frames_for_video.side_effect = [(None, [1., 2.]), (None, [6., 7., 8.])]
        finder = MomentFinder(index, None)
        hits = [dict(video_id=1, path="first.mp4", first_matching_sec=1., preview_sec=2., start_sec=1., end_sec=3.),
                dict(video_id=2, path="second.mp4", first_matching_sec=6., preview_sec=8., start_sec=6., end_sec=9.)]
        sampled = FrameMatch(7., [.1, .2, .4, .6])
        earlier = FrameMatch(6.5, [.15, .2, .45, .6])
        with patch("src.search.moment_finder.subject_detector") as detector:
            detector.return_value.match_at.side_effect = (
                lambda path, timestamp, target: sampled if path == Path("second.mp4") and timestamp == 7. else None
            )
            detector.return_value.earlier_match.return_value = earlier
            verified = finder._verify_appearance(Subject("car"), hits, set(), limit=8)
        self.assertEqual(verified, (1, earlier))
        answer = build_answer(self.bridge.analyze("When does a car appear?"), hits, (1, earlier.timestamp))
        self.assertEqual(answer["evidence"], "source_frame")
        self.assertEqual(answer["result_index"], 1)
        self.assertEqual(answer["timestamp_sec"], 6.5)

    def test_earlier_match_checks_the_prefix_and_refines_between_samples(self):
        box = [.10, .25, .35, .80]
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        detector = SubjectDetector.__new__(SubjectDetector)
        detector.locate = Mock(side_effect=[None, box])
        detector._candidates = Mock(side_effect=[[(.8, np.array(box))], []])
        prefix = ([(t, frame)] for t in (0., 1., 2.))
        refinement = ([(t, frame)] for t in (.75, .875, 1.))
        with patch("src.recognition.subject_view.iter_frame_batches", side_effect=[prefix, refinement]):
            match = detector.earlier_match(Path("sample.mp4"), FrameMatch(37., box), Subject("car"), 1.)
        self.assertEqual(match, FrameMatch(.875, box))

    def test_person_answers_describe_only_verified_attributes(self):
        person = self.bridge.analyze("When does a child appear?")
        answer = build_answer(person, [{}], (0, 4.))
        self.assertIn("A person is visible", answer["text"])
        self.assertNotIn("child", answer["text"])
        shirt = self.bridge.analyze("When does a man in a blue shirt appear?")
        answer = build_answer(shirt, [{}], (0, 4.))
        self.assertIn("requested shirt color", answer["text"])
        self.assertNotIn("man", answer["text"])

    def test_ranked_visual_candidates_and_scene_stops_do_not_prove_an_answer(self):
        visual = {"preview_sec": 16., "timed_text_source": "", "first_matching_sec": 16.}
        mixed = {**visual, "preview_sec": 7., "action_evidence": "motion_then_still"}
        for question in ("a purple dinosaur", "Where does a red car appear?",
                         "Where does the red car stop by the gate?"):
            with self.subTest(question=question):
                plan = self.bridge.analyze(question)
                self.assertIsNone(build_answer(plan, [visual, mixed])["timestamp_sec"])

    def test_bare_badini_object_phrase_keeps_ranked_candidates_without_detector_scan(self):
        query = "ئۆتۆمبێلەکا سۆر"
        plan = self.bridge.analyze(query, BADINI)
        self.assertEqual(plan.concept_ids, ["car", "red"])
        self.assertEqual(plan.appearance_subject, "")
        index = Mock(window=6., fps=1., has_objects=False, n_speech=0, faiss_speech=None)
        vision = Mock()
        vision.encode_text.return_value = np.array([[1., 0.]], dtype=np.float32)
        finder = MomentFinder(index, vision, bridge=self.bridge)
        hit = {"video_id": 1, "video_name": "demo.mp4", "path": "demo.mp4",
               "start_sec": 2., "end_sec": 8., "preview_sec": 4.,
               "timed_text_source": "", "literal_text_match": False}
        with patch.object(finder, "_search_impl", return_value={
            "results": [hit], "answer": build_answer(plan, [hit]), "timings_ms": {},
        }) as search, patch.object(finder, "_verify_appearance") as verify:
            result = finder.search(query, lang=BADINI, top_k=5)
        self.assertIsNone(result["answer"]["timestamp_sec"])
        self.assertEqual(result["results"], [hit])
        self.assertIsNone(search.call_args.kwargs["frame_scorer"])
        verify.assert_not_called()

    def test_complete_scan_skips_slow_absence_check_but_incomplete_scan_keeps_fallback(self):
        from src.config import Config

        query = "When does an elephant appear?"
        plan = self.bridge.analyze(query, lang="en")
        index = Mock(window=6., fps=1., has_objects=True, n_speech=0, faiss_speech=None)
        index.covers_subject.return_value = True
        index.object_appearances.return_value = []
        vision = Mock()
        vision.encode_text.return_value = np.array([[1., 0.]], dtype=np.float32)
        finder = MomentFinder(index, vision, cfg=Config.load(), bridge=self.bridge)
        hit = {"video_id": 1, "video_name": "sample.mp4", "path": "sample.mp4",
               "start_sec": 12., "end_sec": 18., "preview_sec": 15.,
               "timed_text_source": "", "literal_text_match": False}
        def search_result():
            return {"results": [dict(hit)], "answer": build_answer(plan, [hit]), "timings_ms": {}}

        with patch.object(finder, "_search_impl", side_effect=lambda *args, **kwargs: search_result()) as search, \
                patch.object(finder, "_verify_appearance") as verify, \
                patch("src.search.moment_finder.subject_detector") as detector, \
                patch.object(Path, "is_file", return_value=True):
            result = finder.search(query, lang="en", top_k=5)
            verify.assert_not_called()
            index.covers_subject.return_value = False
            verify.return_value = (0, FrameMatch(15., [.1, .2, .3, .4]))
            recovered = finder.search(query, lang="en", top_k=5)
            self.assertEqual(recovered["answer"]["timestamp_sec"], 15.)
            verify.assert_called_once()
            detector.assert_not_called()
        self.assertIsNone(result["answer"]["timestamp_sec"])
        self.assertEqual(result["results"], [hit])
        self.assertIsNotNone(search.call_args.kwargs["frame_scorer"])

    def test_timed_text_answer_requires_literal_evidence_and_respects_intent(self):
        similar = {"timed_text_source": "speech", "start_sec": 2., "literal_text_match": False}
        literal = {"timed_text_source": "caption", "start_sec": 7., "literal_text_match": True}
        plan = self.bridge.analyze("red car")
        self.assertIsNone(build_answer(plan, [similar])["timestamp_sec"])
        result = build_answer(plan, [similar, literal])
        self.assertEqual((result["kind"], result["result_index"], result["timestamp_sec"]), ("caption", 1, 7.))
        for question in ("Where does a red car appear?", "When does somebody say red car?"):
            plan = self.bridge.analyze(question)
            self.assertIsNone(build_answer(plan, [literal])["timestamp_sec"])

    def test_tracking_stays_on_the_same_box_and_stops_at_a_cut(self):
        initial = np.array([.15, .2, .4, .7])
        other = np.array([.65, .2, .95, .7])
        texture = np.random.default_rng(42).integers(40, 220, (50, 50, 1), dtype=np.uint8)
        frames = []
        for i in range(10):
            scene = np.zeros((100, 200, 3), dtype=np.uint8)
            scene[20:70, 30 + 2*i:80 + 2*i] = texture
            frames.append(scene)
        frames.append(np.full_like(scene, 255))
        detector = SubjectDetector.__new__(SubjectDetector)
        detector.detections = Mock(return_value=[(2, .95, other), (2, .22, initial + [.06, 0, .06, 0])])
        with patch("src.recognition.subject_view.iter_frame_batches", return_value=(
                [(i / 12, frame)] for i, frame in enumerate(frames))):
            track = detector.track(Path("sample.mp4"), 0., Subject("car", "green"), initial)
        self.assertTrue(track["done"])
        self.assertIsNone(track["frames"][-1][1])
        self.assertEqual(len(track["frames"]), len(frames))
        for i, (_, box) in enumerate(track["frames"][:-1]):
            np.testing.assert_allclose(box, initial + [i * .01, 0, i * .01, 0], atol=.015)
        self.assertEqual(detector.detections.call_count, 1)

    def test_continuation_does_not_start_on_an_unrelated_box(self):
        anchor = (.05, .10, .35, .6)
        other = np.array([.55, .20, .90, .70])
        scene = np.zeros((24, 32, 3), dtype=np.uint8)
        detector = SubjectDetector.__new__(SubjectDetector)
        detector.detections = Mock(return_value=[(0, .95, other)])
        with patch("src.recognition.subject_view.iter_frame_batches", return_value=(
                [(2 + i / 8, scene)] for i in range(8))):
            track = detector.track(Path("sample.mp4"), 2., Subject("person"), anchor)
        self.assertTrue(track["done"])
        self.assertEqual(track["frames"][0], (2., list(anchor)))
        self.assertTrue(all(box is None for _, box in track["frames"][1:]))

    def test_box_disappears_when_only_another_car_remains(self):
        rng = np.random.default_rng(14)
        background = np.full((100, 200, 3), 55, dtype=np.uint8)
        background[20:60, 130:170] = rng.integers(40, 220, (40, 40, 1), dtype=np.uint8)
        visible = background.copy()
        visible[20:60, 25:65] = rng.integers(70, 210, (40, 40, 1), dtype=np.uint8)
        anchor = (.125, .2, .325, .6)
        detector = SubjectDetector.__new__(SubjectDetector)
        detector.detections = Mock(return_value=[(2, .95, np.array([.65, .2, .85, .6]))])
        with patch("src.recognition.subject_view.iter_frame_batches", return_value=(
                [(i / 12, frame)] for i, frame in enumerate([visible] * 7 + [background] * 14))):
            track = detector.track(Path("sample.mp4"), 0., Subject("car"), anchor)
        self.assertTrue(track["done"])
        self.assertTrue(all(box is not None for _, box in track["frames"][:7]))
        self.assertTrue(all(box is None for _, box in track["frames"][7:]))
