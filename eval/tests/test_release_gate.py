"""发布验收使用真实冻结基线，覆盖整集、缺失判分和阈值边界。"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.run_eval import comparison_errors, enforce_gate, gate_errors, read_baseline


class ReleaseGate(unittest.TestCase):
    def setUp(self):
        baseline_file = Path(__file__).resolve().parents[1] / "baselines/baseline_v22.json"
        self.base = read_baseline(baseline_file)
        self.metrics = copy.deepcopy(self.base["metrics"])
        self.run_meta = dict(self.base, executed_size=48, judged_cases=48, mode="full")

    def test_existing_frozen_baseline_and_thresholds(self):
        self.metrics["avg_tokens_in"] *= 1.1
        self.metrics["faithfulness"] -= 2
        self.assertEqual(gate_errors(self.metrics, self.base, self.run_meta), [])
        self.metrics["faithfulness"] -= 0.1
        self.assertTrue(gate_errors(self.metrics, self.base, self.run_meta))

    def test_required_fields_for_both_comparison_and_gate(self):
        for key in ("dataset_sha256", "model", "judge_version", "judge_provider", "judge_model"):
            for value in (None, "different"):
                with self.subTest(key=key, value=value):
                    run = dict(self.run_meta, **{key: value})
                    self.assertTrue(comparison_errors(self.base, run))
                    self.assertTrue(gate_errors(self.metrics, self.base, run))

    def test_partial_run_or_missing_judge(self):
        for change in ({"judged_cases": 47}, {"executed_size": 2}, {"judge": False}, {"mode": "no_llm"}):
            with self.subTest(change=change):
                self.assertTrue(gate_errors(self.metrics, self.base, dict(self.run_meta, **change)))
        for key in ("faithfulness", "pass_rate", "avg_tokens_in"):
            with self.subTest(key=key):
                self.assertTrue(gate_errors(dict(self.metrics, **{key: None}), self.base, self.run_meta))
                self.assertTrue(gate_errors(self.metrics, dict(self.base, metrics={}), self.run_meta))

    def test_unreadable_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.json"
            self.assertFalse(enforce_gate(self.metrics, str(path), self.run_meta))
            path.write_text("{", encoding="utf-8")
            self.assertFalse(enforce_gate(self.metrics, str(path), self.run_meta))


if __name__ == "__main__":
    unittest.main()
