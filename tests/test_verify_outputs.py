import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_te_v4 as te


class VerifyOutputsTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.oof_path = Path(self.temp_dir.name) / "oof.npy"
        self.test_path = Path(self.temp_dir.name) / "test.npy"
        np.save(self.oof_path, np.full((2, te.N_CLASSES), 1.0 / te.N_CLASSES, dtype=np.float32))
        np.save(self.test_path, np.full((1, te.N_CLASSES), 1.0 / te.N_CLASSES, dtype=np.float32))

        self.train = pd.DataFrame({"shipment_id": [1, 2]})
        self.test = pd.DataFrame({"shipment_id": [3]})
        self.train_te = self.make_te([1, 2])
        self.test_te = self.make_te([3])

    def make_te(self, ids):
        columns = {"shipment_id": ids}
        for idx in range(te.N_CLASSES):
            columns[f"res_stage1_plus_te_{idx}"] = np.full(len(ids), 1.0 / te.N_CLASSES)
        return pd.DataFrame(columns)

    def test_accepts_gate_result_nested_under_residual_te(self):
        metrics = {"residual_te": {"gate_passed": True, "macro_f1_improvement": 0.04}}
        with (
            patch.object(te, "OOF_PATH", self.oof_path),
            patch.object(te, "TEST_PROBA_PATH", self.test_path),
            patch.object(te, "log"),
        ):
            te.verify_outputs(self.train, self.test, self.train_te, self.test_te, metrics)

    def test_reports_failed_gate_nested_under_residual_te(self):
        metrics = {"residual_te": {"gate_passed": False, "macro_f1_improvement": 0.02}}
        with (
            patch.object(te, "OOF_PATH", self.oof_path),
            patch.object(te, "TEST_PROBA_PATH", self.test_path),
            patch.object(te, "log"),
        ):
            with self.assertRaisesRegex(AssertionError, "F1 gate failed: improvement=0.020000"):
                te.verify_outputs(self.train, self.test, self.train_te, self.test_te, metrics)


if __name__ == "__main__":
    unittest.main()
