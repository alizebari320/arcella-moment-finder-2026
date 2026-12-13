import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.config import Config
from src.language.lexicon import default_bridge
from src.recognition.object_colors import foreground_colors
from src.recognition.subject_view import FrameMatch, Subject
from src.search.moment_finder import MomentFinder
from src.storage.indexer import IndexReader, SCHEMA, compact_index
from src.storage.objects import VERSION, index_objects


class ObjectEvidenceTest(unittest.TestCase):
    def test_coverage_requires_all_samples_and_requested_attributes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'meta.json').write_text(json.dumps({
                'dim_vis': 2, 'dim_txt': 2, 'window_seconds': 6., 'stride_seconds': 3., 'fps': 1.,
            }))
            with sqlite3.connect(root / 'index.sqlite') as db:
                db.executescript(SCHEMA)
                for video in (1, 2):
                    db.execute('INSERT INTO videos (id,path,name,duration,fps) VALUES (?,?,?,?,?)',
                               (video, f'{video}.mp4', f'{video}.mp4', 12.2, 25.))
                db.execute('INSERT INTO object_scans VALUES (1,?,1,13,?)', (VERSION, 'yolox-small'))
                for count, version, expected in ((None, VERSION, False), (12, VERSION, False),
                                                 (13, VERSION - 1, False), (13, VERSION, True)):
                    if count is not None:
                        db.execute('INSERT OR REPLACE INTO object_scans VALUES (2,?,1,?,?)',
                                   (version, count, 'yolox-small'))
                    db.commit()
                    index = IndexReader(root)
                    try:
                        self.assertEqual(index.covers_subject(Subject('car', 'green')), expected)
                        self.assertEqual(index.covers_subject(Subject('person', 'blue', shirt=True)), expected)
                        self.assertEqual(index.covers_subject(Subject('umbrella')), expected)
                        self.assertFalse(index.covers_subject(Subject('umbrella', 'red')))
                    finally:
                        index.close()

    def test_foreground_panels_and_background_color(self):
        # Neutral car in a green scene must not inherit the background color.
        frame = np.full((120, 200, 3), (25, 130, 25), np.uint8)
        frame[30:90, 40:160] = (180, 180, 180)
        box = np.array([.2, .25, .8, .75])
        self.assertNotIn("green", foreground_colors(frame, box))
        # A small green detail on an otherwise neutral vehicle is not its color.
        frame[65:85, 110:125] = (30, 170, 30)
        self.assertNotIn("green", foreground_colors(frame, box))
        # A contiguous green panel on a white vehicle counts as visible color.
        frame[65:90, 110:155] = (30, 170, 30)
        colors = foreground_colors(frame, box)
        self.assertIn("green", colors)
        self.assertEqual(colors, foreground_colors(frame, box))
        frame[65:85, 110:155] = (180, 180, 180)
        frame[70:73, 120:124] = (30, 170, 30)
        self.assertNotIn("green", foreground_colors(frame, box))

    def test_color_requires_repeated_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "models/yolox-small/yolox_s.onnx"
            model.parent.mkdir(parents=True)
            model.touch()
            cfg = Config.load(root=root)
            frame = np.zeros((24, 32, 3), np.uint8)
            box = np.array([.1, .1, .8, .8])
            db = sqlite3.connect(":memory:")
            with patch("src.storage.objects.SubjectDetector") as detector, \
                    patch("src.storage.objects.iter_frame_batches", return_value=(
                        [(t, frame)] for t in (0., 1., 2.))), \
                    patch("src.storage.objects.foreground_colors", side_effect=[{"green": .2}, {}, {"green": .3}]):
                detector.return_value.detections.return_value = [(2, .9, box)]
                index_objects(db, 1, Path("sample.mp4"), cfg)
            rows = db.execute("SELECT confirmed, colors FROM objects ORDER BY t").fetchall()
            self.assertEqual([r[0] for r in rows], [1, 1, 0])
            self.assertTrue(all("green" not in json.loads(row[1]) for row in rows if row[0]))
            db.close()

    def test_earliest_observation_is_independent_of_scene_ranking_and_survives_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "index"
            source.mkdir()
            with sqlite3.connect(source / "index.sqlite") as db:
                db.executescript(SCHEMA)
                for video_id in (1, 2):
                    db.execute("INSERT INTO videos (id,path,name,duration,fps) VALUES (?,?,?,?,?)",
                               (video_id, f"sample{video_id}.mp4", f"sample{video_id}.mp4", 3600., 25.))
                    db.execute("INSERT INTO object_scans VALUES (?,?,?,?,?)", (video_id, VERSION, 1., 3600, "yolox-small"))
                for video, t, color, fraction, confirmed in ((1, 4., "green", .3, 0), (1, 30., "green", .3, 1),
                                                   (1, 2., "green", .1, 1), (1, 1., "red", .3, 1),
                                                   (1, 900., "green", .3, 1), (2, 10., "green", .3, 1)):
                    db.execute("INSERT INTO objects (video_id,t,class_id,score,box,colors,shirt_colors,confirmed) "
                               "VALUES (?,?,?,?,?,?,?,?)", (video, t, 2, .9, '[0.1,0.1,0.8,0.8]',
                                                            json.dumps({color: fraction}), '{}', confirmed))
            meta = {"dim_vis": 2, "dim_txt": 2, "window_seconds": 6., "stride_seconds": 3., "fps": 1.,
                    "counts": {"videos": 2, "frames": 0, "clips": 0, "speech": 0}}
            (source / "meta.json").write_text(json.dumps(meta))
            for name in ("frames.f32", "clips_vis.f32", "speech_emb.f32"):
                np.zeros((1, 2), np.float32).tofile(source / name)
            index = IndexReader(source)
            self.assertEqual([r["t"] for r in index.object_appearances(Subject("car", "green"))], [10., 30.])
            destination = root / "remaining"
            cfg = Config.load(root=root)
            compact_index(source, destination, [1], cfg)
            index.close()
            remaining = IndexReader(destination)
            observations = remaining.object_appearances(Subject("car", "green"))
            self.assertEqual([(r["video_id"], r["t"]) for r in observations], [(1, 30.)])
            finder = MomentFinder(remaining, None, cfg=cfg)
            # The latency-default path uses the stored adjacent-sample evidence directly.
            with patch("src.search.moment_finder.subject_detector") as detector:
                result = finder.search("where for the first time a green carr appears", top_k=1)
                detector.assert_not_called()
            self.assertEqual(result["answer"]["timestamp_sec"], 30.)
            self.assertEqual(result["answer"]["search_scope"], "chronological_object_index")
            self.assertEqual(result["results"][0]["preview_sec"], 30.)
            self.assertIn("car appears around", finder.search("car", lang="en")["answer"]["text"])
            remaining.close()

    def test_optional_source_refinement_is_cached_and_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text("search:\n  object_refine: true\n")
            cfg = Config.load(root=root)
            index = type("ObjectIndex", (), {})()
            index.window = 6.
            index.fps = 1.
            index.object_appearances = lambda subject, limit: [{
                "video_id": 1, "video_name": "sample.webm", "path": str(root / "sample.webm"),
                "duration": 60., "fps": 1., "t": 12., "box": [.1, .2, .5, .8], "score": .9,
            }]
            finder = MomentFinder(index, None, cfg=cfg)
            plan = default_bridge().analyze("When does a green car appear?", lang="en")
            refined = FrameMatch(11.75, [.1, .2, .5, .8], "yolox-small")
            with patch("src.search.moment_finder.subject_detector") as detector:
                detector.return_value.refine_observation.return_value = refined
                first = finder._indexed_appearance(plan, Subject("car", "green"), 1)
                second = finder._indexed_appearance(plan, Subject("car", "green"), 1)
            self.assertEqual(first["answer"]["timestamp_sec"], 11.75)
            self.assertEqual(second["answer"]["timestamp_sec"], 11.75)
            detector.return_value.refine_observation.assert_called_once()
