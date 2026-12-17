"""Time and retrieval tests. The hybrid index tests use NumPy and stub embeddings."""

import importlib.util
import unittest

from egolens.core.time_utils import explicit_constraints, recording_seconds


class TimeTests(unittest.TestCase):
    def test_recording_clock(self):
        self.assertEqual(recording_seconds("01020315"), 3723.5)
        self.assertEqual(recording_seconds("01020310", fps=20), 3723.5)
        for stamp in ["24600000", "13006000", "12000030", "not-a-clock"]:
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                recording_seconds(stamp)

    def test_explicit_day_and_time(self):
        self.assertEqual(
            explicit_constraints("第三段，第 2 天 10:00:02", "DAY4"),
            {"days": [2], "interval": [36002, 36003]},
        )
        self.assertEqual(
            explicit_constraints("10:00", "DAY4"), {"days": [4], "interval": [36000, 36060]}
        )
        self.assertEqual(explicit_constraints("屏幕亮了吗", "DAY1"), {"days": [], "interval": None})


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Install NumPy to test hybrid retrieval")
class RetrievalTests(unittest.TestCase):
    def setUp(self):
        from egolens.core.hybrid_retrieval import HybridClipIndex

        base = dict(
            date="DAY1",
            start_time="10000000",
            end_time="10003000",
            video_path="fixture.mp4",
            duration=30,
        )
        entries = [
            dict(base, clip_id="a", text="A bright window"),
            dict(base, clip_id="b", text="A yellow screwdriver"),
            dict(base, clip_id="c", text="A yellow screwdriver", date="DAY2"),
        ]
        self.index = HybridClipIndex(entries, lambda texts: [[1.0, 0.0] for _ in texts])

    def test_bilingual_match_and_cutoff(self):
        rows, _ = self.index.search("黄色螺丝刀", "DAY1", "10001000")
        self.assertEqual([e["clip_id"] for e in rows], ["b", "a"])
        self.assertTrue(all(e["duration"] == 10 for e in rows))

    def test_explicit_window_limits_visual_read(self):
        rows, _ = self.index.search(
            "黄色螺丝刀", "DAY2", "13000000", hard_scope={"days": [1], "interval": [36005, 36012]}
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all((e["window_start"], e["duration"]) == (5, 12) for e in rows))

    def test_no_history_before_first_frame(self):
        self.assertEqual(self.index.search("电脑", "DAY1", "09595900")[0], [])
