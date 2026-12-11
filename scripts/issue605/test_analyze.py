"""Regression checks for the issue 605 frozen-input analysis."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scipy.optimize import OptimizeWarning

import analyze


class AnalysisChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        patcher = patch.object(analyze, "OUT", self.out)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.endpoints, _ = analyze.extract()

    def test_reject_wrong_checkpoint_at_matching_size(self):
        data = analyze.read("vep_by_sequence_likelihood")
        data[0]["model"] = data[0]["model"].replace("215573", "215572")
        with patch.object(analyze, "read", return_value=data):
            with self.assertRaisesRegex(ValueError, "VEP checkpoint mismatch"):
                analyze.vep(self.endpoints)

    def test_reject_invalid_vep_measurements(self):
        for column, value in [("value", "nan"), ("se", "-0.01")]:
            with self.subTest(column=column):
                data = analyze.read("vep_by_sequence_likelihood")
                data[0][column] = value
                with patch.object(analyze, "read", return_value=data):
                    with self.assertRaisesRegex(ValueError, "Invalid AUPRC"):
                        analyze.vep(self.endpoints)

    def test_fit_warning_replaces_prior_success(self):
        fit = analyze._fit_kaplan_law
        report = self.out / "train10_fit.txt"
        report.write_text("prior successful fit")

        def warn_for_train10(params, losses, path):
            if path == report:
                raise OptimizeWarning("covariance unavailable")
            return fit(params, losses, path)

        with patch.object(analyze, "_fit_kaplan_law", side_effect=warn_for_train10):
            fits = {row["metric"]: row for row in analyze.scaling(self.endpoints)}
        self.assertEqual(
            fits["train10"]["status"], "OptimizeWarning: covariance unavailable"
        )
        self.assertIsNone(fits["train10"]["alpha"])
        self.assertIn("Fit failed for train10", report.read_text())
        with (self.out / "residuals.csv").open() as file:
            self.assertEqual(
                {r["metric"] for r in csv.DictReader(file)},
                {"monitor", "train50", "train100"},
            )
        self.assertEqual(fits["train100"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
