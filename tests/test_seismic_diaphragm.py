"""Verification tests for the isolated `seismic_diaphragm` solver and deliverables."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import ezdxf
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = Path(
    "/mnt/c/Users/risha/OneDrive/Documents/ple/runs/plan-verify-20261226-183739/tasks/seismic-diaphragm-shear"
)
ZIP_PATH = ROOT / "artifacts/seismic_diaphragm/output/submission.zip"

from seismic_diaphragm import build_submission_zip, solve_design


class SeismicDiaphragmTests(unittest.TestCase):
    def test_submission_zip_structure_and_contents(self) -> None:
        self.assertTrue(ZIP_PATH.is_file(), f"Missing {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH) as zf:
            names = sorted(zf.namelist())
            self.assertEqual(
                names,
                [
                    "constraint_register.xlsx",
                    "design_basis.md",
                    "design_record.json",
                    "diaphragm_plan.dxf",
                    "seismic_calculations.xlsx",
                ],
            )
            design = json.loads(zf.read("design_record.json").decode("utf-8"))
            for key in (
                "sfrs",
                "design_format",
                "diaphragm_method",
                "seismic_basis",
                "as_built_piers",
                "deck_zones",
                "collector_lines",
                "wall_lines",
                "erection_bracing",
                "conflicts_resolved",
                "reported",
            ):
                self.assertIn(key, design)

            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                zf.extractall(td_path)
                wb_calc = load_workbook(td_path / "seismic_calculations.xlsx", read_only=True)
                self.assertEqual(
                    set(wb_calc.sheetnames),
                    {"WEIGHTS", "BASE_SHEAR", "DIAPHRAGM_FORCES", "WALL_FORCES", "PARAPET_ANCHORAGE", "CHORD_FORCES"},
                )
                wb_calc.close()

                wb_reg = load_workbook(td_path / "constraint_register.xlsx", read_only=True)
                ws = wb_reg[wb_reg.sheetnames[0]]
                rows = list(ws.iter_rows(values_only=True))
                wb_reg.close()
                self.assertEqual(list(rows[0]), ["DOCUMENT", "CLAUSE", "VALUE", "ITEMS BOUND", "REQUIREMENT"])
                self.assertEqual(len(rows) - 1, 40)

                doc = ezdxf.readfile(str(td_path / "diaphragm_plan.dxf"))
                layers = {l.dxf.name.upper() for l in doc.layers}
                for req_l in ("DIAPHRAGM_SHEAR", "WALL_FORCE", "CHORD", "COLLECTOR", "DECK_ZONE", "GRID", "TITLE"):
                    self.assertIn(req_l, layers)
                texts = " ".join(
                    (e.plain_text() if e.dxftype() == "MTEXT" else e.dxf.text)
                    for e in doc.modelspace()
                    if e.dxftype() in ("TEXT", "MTEXT")
                ).upper()
                for tok in ("REV", "W_PX", "F_X", "E-W", "N-S"):
                    self.assertIn(tok, texts)

    def test_deterministic_regeneration_and_official_grader(self) -> None:
        d1, _, c1 = solve_design(TASK_DIR)
        d2, _, c2 = solve_design(TASK_DIR)
        self.assertEqual(d1, d2)
        self.assertAlmostEqual(c1["total"], c2["total"], places=6)

        gparent = str(TASK_DIR / "tests" / "corrino" / "structural_task6_seismic_diaphragm_shear")
        if gparent not in sys.path:
            sys.path.insert(0, gparent)
        from grading.grade import grade  # type: ignore

        for split in ("dev", "heldout"):
            res = grade(str(ZIP_PATH), split=split)
            self.assertTrue(res["parse_ok"], split)
            self.assertEqual(res["exec_status"], "ok", split)
            self.assertTrue(res["hard_feasible_all_scenarios"], split)
            self.assertEqual(res["hard_pass_rate"], 1.0, split)
            self.assertEqual(res["mean_p"], 1.0, split)
            self.assertEqual(res["register"]["recall"], 1.0, split)
            self.assertEqual(res["register"]["hard_recall"], 1.0, split)
            self.assertEqual(res["register"]["wrong_rows"], 0, split)
            self.assertEqual(res["unregistered_families"], {}, split)


if __name__ == "__main__":
    unittest.main(verbosity=2)
