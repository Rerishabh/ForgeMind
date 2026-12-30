"""Phase 2 tests: checker parity on ground_truth.ifc + standalone solution.py execution."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from mep_routing import (
    check_ifc,
    emit_solution_script,
    load_baseline_layout,
    load_offset_layout,
)

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = Path("/mnt/c/Users/risha/OneDrive/Documents/ple/runs/plan-verify-20261226-183739/tasks")
BASE_GT = TASKS_DIR / "data-hall-mep-routing/tests/evaluator/frontier_eval/reference/ground_truth.ifc"
OFF_GT = TASKS_DIR / "data-hall-mep-routing-offset/tests/evaluator/frontier_eval/reference/ground_truth.ifc"


class MepPhase2Tests(unittest.TestCase):
    def test_checker_scores_both_reference_ifcs_1_0(self) -> None:
        base_layout = load_baseline_layout()
        off_layout = load_offset_layout()

        for label, gt_path, layout in [
            ("baseline_gt", BASE_GT, base_layout),
            ("offset_gt", OFF_GT, off_layout),
        ]:
            res = check_ifc(gt_path, l_opt_mm=layout.l_opt_mm, service_entry_mm=layout.service_entry_reference_mm)
            self.assertEqual(res["exec_status"], "OK", f"{label}: {res}")
            self.assertEqual(res["clashes"], [], f"{label} clashes")
            self.assertTrue(res["connectivity"]["passed"], f"{label} connectivity")
            self.assertEqual(res["compliance"]["violating_pairs"], 0, f"{label} violations")
            self.assertAlmostEqual(res["score"], 1.0, places=6, msg=f"{label} score")

    def _verify_emitted_solution(self, layout, script_path: Path, label: str) -> None:
        emit_solution_script(layout, script_path)
        self.assertTrue(script_path.is_file())
        src = script_path.read_text(encoding="utf-8")
        self.assertNotIn("mep_routing", src)
        self.assertNotIn("ground_truth", src)
        self.assertNotIn(".png", src)

        with tempfile.TemporaryDirectory() as td:
            out_ifc = Path(td) / "model.ifc"
            t0 = time.monotonic()
            proc = subprocess.run(
                [sys.executable, str(script_path), str(out_ifc)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=300,
            )
            dt = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0, f"{label} stderr: {proc.stderr}")
            self.assertTrue(out_ifc.is_file(), f"{label} did not write {out_ifc}")
            self.assertLess(dt, 300.0)

            res = check_ifc(out_ifc, l_opt_mm=layout.l_opt_mm, service_entry_mm=layout.service_entry_reference_mm)
            print(
                f"[{label}] runtime={dt:.2f}s status={res['exec_status']} "
                f"clashes={len(res['clashes'])} viols={res['compliance']['violating_pairs']} "
                f"L_agent={res['routed_length']['total_mm']:.1f} L_opt={layout.l_opt_mm:.1f} "
                f"by_service={res['routed_length']['by_service']} score={res['score']:.4f}"
            )
            self.assertTrue(res["gate_0"]["passed"], f"{label} gate_0: {res['gate_0']}")
            self.assertEqual(res["clashes"], [], f"{label} clashes: {res['clashes'][:5]}")
            self.assertTrue(res["connectivity"]["passed"], f"{label} connectivity: {res['connectivity']}")
            self.assertEqual(res["compliance"]["violating_pairs"], 0, f"{label} rules: {res['compliance']['rules']}")
            self.assertEqual(res["exec_status"], "OK")
            self.assertGreater(res["score"], 0.90)

    def test_baseline_emitted_solution_headless(self) -> None:
        layout = load_baseline_layout()
        script = ROOT / "artifacts/mep_routing/data-hall-mep-routing/output/solution.py"
        self._verify_emitted_solution(layout, script, "baseline_agent")

    def test_offset_emitted_solution_headless(self) -> None:
        layout = load_offset_layout()
        script = ROOT / "artifacts/mep_routing/data-hall-mep-routing-offset/output/solution.py"
        self._verify_emitted_solution(layout, script, "offset_agent")


if __name__ == "__main__":
    unittest.main(verbosity=2)
