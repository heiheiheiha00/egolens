"""Exercise the real SQLite store with local fixtures and no model or API."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from egolens.core.episodic_memory import EpisodicMemory


class MemoryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.video = root / "source.mp4"
        self.video.write_bytes(b"test fixture for signature only")
        self.memory = EpisodicMemory(root / "session.sqlite")
        self.addCleanup(self.memory.close)
        self.entity = {"id": "computer-1"}
        self.state = {"object": "laptop", "schema_version": 2, "entity_ref": self.entity}
        self.save(0, {"screen": "off", "location": "desk"})
        self.first = {f["property"]: f for f in self.memory.overview("test", [1])["facts"]}

    def save(self, version, fields, revisions=None):
        obs = {
            "clip_id": "demo",
            "date": "DAY1",
            "clip_start": "10000000",
            "source_path": str(self.video),
            "entity_ref": self.entity,
            "window": [0, 8],
            "evidence_id": "E1",
            "observation": str(fields),
        }
        claims = [
            {
                "entity_id": self.entity["id"],
                "property": key,
                "value": value,
                "text": str(value),
                "evidence_ids": ["E1"],
            }
            for key, value in fields.items()
        ]
        answer = {"answer": "observed", "claims": claims, "claim_revisions": revisions or []}
        return self.memory.commit(
            "test", version, self.state, "screen?", {"observations": [obs], "answer": answer}
        )

    def recall(self, session="test", stamp="11000000", scope=None):
        return self.memory.recall(
            session, "laptop", scope or {}, "DAY1", stamp, entity_ref=self.entity
        )

    def test_isolation_and_matching_identity(self):
        self.assertEqual(len(self.recall()), 1)
        self.assertEqual(self.recall("another"), [])
        self.assertEqual(
            self.memory.recall(
                "test", "laptop", {}, "DAY1", "11000000", entity_ref={"id": "computer-2"}
            ),
            [],
        )
        self.assertEqual(
            len(self.memory.recall("test", "电脑", {}, "DAY1", "11000000", entity_ref=self.entity)),
            1,
        )

    def test_correct_only_the_supported_property(self):
        old = self.first["screen"]["claim_id"]
        self.save(1, {"screen": "on"}, [{"claim_id": old, "evidence_ids": ["E1"]}])
        active = self.memory.overview("test", [1, 2])["facts"]
        self.assertCountEqual(
            [(f["property"], f["value"]) for f in active], [("location", "desk"), ("screen", "on")]
        )
        self.assertEqual(self.memory.load("test")[2][0]["withdrawn_claims"], [old])
        self.assertTrue(
            all(c["claim_id"] != old for obs in self.recall() for c in obs["memory_claims"])
        )
        self.assertTrue(
            any(c["value"] == "on" for obs in self.recall() for c in obs["memory_claims"])
        )

    def test_same_frames_retain_distinct_sources_after_correction(self):
        old = self.first["screen"]["claim_id"]
        self.save(1, {"screen": "on"}, [{"claim_id": old, "evidence_ids": ["E1"]}])
        rows = self.recall()
        self.assertEqual(len({row["stable_id"] for row in rows}), 2)
        self.assertEqual([c["value"] for row in rows for c in row["memory_claims"]], ["on", "desk"])
        for row in rows:
            for claim in row["memory_claims"]:
                source = next(
                    f
                    for f in self.memory.overview("test", [1, 2])["facts"]
                    if f["claim_id"] == claim["claim_id"]
                )
                self.assertIn(row["stable_id"], source["source_ids"])

    def test_limit_is_respected(self):
        self.assertEqual(self.memory.recall("test", "laptop", {}, "DAY1", "11000000", limit=0), [])
        self.save(1, {"status": "closed"})
        rows = self.memory.recall("test", "laptop", {}, "DAY1", "11000000", limit=1)
        self.assertEqual([c["value"] for c in rows[0]["memory_claims"]], ["closed"])
        self.assertEqual(len(rows), 1)

    def test_no_revision_without_new_evidence(self):
        old = self.first["screen"]["claim_id"]
        self.save(1, {}, [{"claim_id": old, "evidence_ids": ["missing"]}])
        self.assertIn(old, [f["claim_id"] for f in self.memory.overview("test", [1, 2])["facts"]])

    def test_exclude_future_and_partial_windows(self):
        self.assertEqual(self.recall(stamp="10000700"), [])
        self.assertEqual(len(self.recall(stamp="10000800")), 1)
        self.assertEqual(self.recall(scope={"days": [2]}), [])
        self.assertEqual(self.recall(scope={"interval": [36002, 36009]}), [])

    def test_do_not_reuse_changed_or_missing_media(self):
        self.video.write_bytes(b"new content")
        self.assertEqual(self.recall(), [])
        self.video.unlink()
        self.assertEqual(self.recall(), [])

    def test_stale_writer_does_not_change_history(self):
        with self.assertRaises(RuntimeError):
            self.save(0, {"screen": "on"})
        self.assertEqual(self.memory.load("test")[0], 1)
        self.assertEqual(self.save(1, {"screen": "on"}), 2)

    def test_failed_write_rolls_back_all_tables(self):
        self.video.unlink()
        with self.assertRaises(FileNotFoundError):
            self.save(1, {"screen": "on"})
        version, _, turns = self.memory.load("test")
        self.assertEqual((version, len(turns)), (1, 1))
