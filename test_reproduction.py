"""Offline checks for the CLI, published metrics and data guards."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from verify_results import DEFAULT, EXPECTED, read_results

ROOT = Path(__file__).resolve().parent


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)

    def cli(self, entry, *args):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / entry), *args],
            cwd=self.work, env=dict(os.environ, PYTHONIOENCODING="utf-8"),
            text=True, encoding="utf-8", capture_output=True, timeout=120,
        )

    def test_reference_table(self):
        result = self.cli("verify_results.py")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("All 39 scores match", result.stdout)
        self.assertIn("+33.4%", result.stdout)

    def test_changed_score(self):
        with DEFAULT.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        rows[1][1] = "40.00"
        path = self.work / "changed.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)
        result = self.cli("verify_results.py", path)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("39.80 to 40.00", result.stdout)

    def test_reject_partial_or_invalid_tables(self):
        key = next(iter(EXPECTED))
        for lines in [[f"{key},nan,1,2"], [f"{key},1,2,3"], [f"{key},1,2,3"] * 2]:
            with self.subTest(lines=lines):
                path = self.work / "partial.csv"
                path.write_text("실험,MAE,RMSE,MAPE\n" + "\n".join(lines), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_results(path)

    def test_missing_source_data_stops_before_training(self):
        archive = self.work / "incomplete.zip"
        with ZipFile(archive, "w") as z:
            z.writestr("notes.txt", "No inputs here")
        result = self.cli("reproduce.py", "full", "--archive", archive, "--check-only")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Expected exactly one original copy", result.stderr)

    def test_demo(self):
        before = DEFAULT.read_bytes()
        result = self.cli("reproduce.py", "demo")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Training rows 29,184 | Test rows 1,344", result.stdout)
        self.assertRegex(result.stdout, r"4-week mean\s+24\.49")
        self.assertRegex(result.stdout, r"XGBoost F5\s+\d+\.\d+")
        self.assertEqual(DEFAULT.read_bytes(), before)
        self.assertEqual(list(self.work.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
