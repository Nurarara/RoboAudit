"""Check the distributed viewer against the committed audit, without downloads."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


class ViewerSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (WEB / "data.js").read_text(encoding="utf-8").strip()
        cls.data = json.loads(source.removeprefix("window.ROBOAUDIT = ").removesuffix(";"))

    def test_queue_matches_audit(self):
        audit = json.loads((ROOT / "results/audit.json").read_text())
        self.assertEqual(self.data["summary"], audit["summary"])
        rows = self.data["queue"]
        self.assertEqual(len(rows), len(audit["episodes"]))
        for row, original in zip(rows, audit["episodes"]):
            self.assertTrue({"rank", "key", "frames", "issues", "score", "evidence"} <= row.keys())
            self.assertEqual(row, {key: original[key] for key in row})

    def test_clips_and_comparisons(self):
        details = self.data["detail"]
        rows = self.data["queue"]
        self.assertEqual(set(details), {r["key"] for r in rows[:24]})
        thumbs, pairs = [], []
        for row in rows[:24]:
            item = details[row["key"]]
            if item.get("clip"):
                self.assertGreater((WEB / item["clip"]).stat().st_size, 0)
                thumbs.append(item["thumbnail"])
            for issue in row["issues"]:
                if issue["code"] != "frozen_video":
                    continue
                pair = item["comparison"]
                pairs.append(pair["row"])
                a, b = pair["indices"]
                fps = self.data["summary"]["datasets"][row["dataset"]]["fps"]
                start = issue["start_s"]
                self.assertTrue(start <= item["t"][a] < item["t"][b] < start + issue["frames"] / fps)
        self.assertEqual(sorted(thumbs), list(range(23)))
        self.assertEqual(sorted(pairs), [0, 1, 2])
        for sheet in ("comparisons.webp", "previews.webp"):
            self.assertEqual((WEB / sheet).read_bytes()[8:12], b"WEBP")

    def test_benchmark(self):
        evaluation = json.loads((ROOT / "results/evaluation.json").read_text())
        for key in ("pooled", "pooled_families", "pooled_clean_flagged", "auc_mean", "protocol"):
            self.assertEqual(self.data["evaluation"][key], evaluation[key])
