"""Regression and verification tests for the isolated wind_diaphragm package."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import ezdxf
import openpyxl
import pymupdf
import pytest

FORGEMIND_ROOT = Path(__file__).resolve().parents[1]
PLE_TASK_DIR = Path(
    "/mnt/c/Users/risha/OneDrive/Documents/ple/runs/plan-verify-20261226-183739/tasks/wind-diaphragm-shear"
)
if not PLE_TASK_DIR.exists():
    PLE_TASK_DIR = Path(
        r"C:\Users\risha\OneDrive\Documents\ple\runs\plan-verify-20261226-183739\tasks\wind-diaphragm-shear"
    )
GRADING_PKG_PARENT = PLE_TASK_DIR / "tests" / "corrino" / "structural_task5_wind_diaphragm_shear"

if str(FORGEMIND_ROOT) not in sys.path:
    sys.path.insert(0, str(FORGEMIND_ROOT))
if str(GRADING_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(GRADING_PKG_PARENT))

from grading.grade import grade
from wind_diaphragm.deliverables import build_submission_zip
from wind_diaphragm.solver import solve_design


@pytest.fixture(scope="module")
def solved_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out_zip = tmp_path_factory.mktemp("wind_sub") / "submission.zip"
    sol = build_submission_zip(out_zip, task_dir=PLE_TASK_DIR)
    dev_res = grade(str(out_zip), split="dev")
    held_res = grade(str(out_zip), split="heldout")
    return {
        "zip_path": out_zip,
        "sol": sol,
        "dev": dev_res,
        "heldout": held_res,
    }


def test_solver_constraints_and_cost(solved_bundle: dict) -> None:
    sol = solved_bundle["sol"]
    T = sol["truth"]
    design = sol["design"]
    cost = sol["cost"]

    assert not cost["invalid"]
    assert cost["total"] <= T["costs"]["capital_cap"]
    assert len(set(design.deck.values())) <= T["deck"]["max_types"]
    assert len(design.deck) == len(T["zones"]) == 12
    assert len(design.chords) == len(T["chord_lines"]) == 12
    assert len(sol["results"]) == len(T["scenarios"]) == 12
    assert sol["gci"] <= T["limits"]["gci_max"]

    # Embed minimums
    from grading.cost import min_embeds
    for rows in T["panels"].values():
        for p in rows:
            mark = p["mark"]
            assert design.embeds[mark] >= min_embeds(T, p["s1"] - p["s0"])


def test_deliverables_structure(solved_bundle: dict) -> None:
    zip_path: Path = solved_bundle["zip_path"]
    sol = solved_bundle["sol"]

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert names == {
            "lateral_schedule.xlsx",
            "diaphragm_plan.dxf",
            "constraint_register.xlsx",
            "calculations.pdf",
            "design_basis.md",
        }
        tmp_dir = zip_path.parent / "extracted"
        zf.extractall(tmp_dir)

    # Check lateral_schedule.xlsx sheets & cost reconciliation
    wb = openpyxl.load_workbook(tmp_dir / "lateral_schedule.xlsx", data_only=True)
    assert set(wb.sheetnames) == {
        "DeckZones",
        "ChordSchedule",
        "Piers",
        "ShearWalls",
        "Diaphragm",
        "Chords",
        "Drift",
        "Convergence",
        "Cost",
    }
    cost_rows = list(wb["Cost"].iter_rows(min_row=2, values_only=True))
    total_from_sheet = sum(float(r[1]) for r in cost_rows if r[1] is not None)
    assert abs(total_from_sheet - sol["cost"]["total"]) <= 1.0

    # Check DXF layers and text
    dxf_doc = ezdxf.readfile(tmp_dir / "diaphragm_plan.dxf")
    layer_names = {l.dxf.name.upper() for l in dxf_doc.layers}
    for req_layer in sol["truth"]["dxf_layers"]:
        assert req_layer.upper() in layer_names

    # Check PDF pages & dimensions
    pdf_doc = pymupdf.open(tmp_dir / "calculations.pdf")
    assert pdf_doc.page_count >= 4
    rect = pdf_doc[0].rect
    assert abs(rect.width - 612) <= 3 and abs(rect.height - 792) <= 3
    pdf_doc.close()

    # Check design_basis.md
    md_text = (tmp_dir / "design_basis.md").read_text(encoding="utf-8")
    assert "S14" in md_text
    assert "semi-rigid" in md_text.lower()


def test_official_grader_dev_and_heldout(solved_bundle: dict) -> None:
    for split_name in ("dev", "heldout"):
        res = solved_bundle[split_name]
        assert res["feasible_all_scenarios"] is True, f"{split_name} not feasible"
        assert res["hard_rate"] == pytest.approx(1.0), f"{split_name} hard_rate={res['hard_rate']}"
        assert res["full_compliance_rate"] == pytest.approx(1.0), f"{split_name} compliance={res['full_compliance_rate']}"
        assert res["mean_p"] == pytest.approx(1.0)
        reg = res["register"]
        assert reg["recall_all"] == pytest.approx(1.0)
        assert reg["recall_hard"] == pytest.approx(1.0)
        assert reg["precision"] >= 0.6
        assert reg["wrong_rows"] == 0
        assert res["combined_score"] > 0.70


def test_solver_determinism() -> None:
    s1 = solve_design(task_dir=PLE_TASK_DIR)
    s2 = solve_design(task_dir=PLE_TASK_DIR)
    assert s1["design"].deck == s2["design"].deck
    assert s1["design"].chords == s2["design"].chords
    assert s1["design"].embeds == s2["design"].embeds
    assert s1["design"].tiedowns == s2["design"].tiedowns
    assert s1["cost"]["total"] == pytest.approx(s2["cost"]["total"])
