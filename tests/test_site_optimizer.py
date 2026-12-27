# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for deterministic site_optimizer.py and serve.py integration."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import ifc_generator  # noqa: E402
import ifc_validator  # noqa: E402
import site_constraint_checker  # noqa: E402
import site_optimizer  # noqa: E402


OPT_BRIEF = """
Every building shall be set back not less than 12 m from each and every lot line.
The aggregate footprint of all buildings, exclusive of stormwater basins and berms, shall not exceed 30.0 percent of the gross lot area.
No structure shall exceed 14.0 m in height above grade; berms and at-grade basins are exempt.
For multi-storey uses, floor-to-floor height (building height divided by storey count) shall be between 3.2 m and 5.5 m.
Class H-1 (standby generation; fuel storage): 28 m to any occupied structure.
On-site stormwater retention shall provide surface area of not less than 10.0 percent of the total impervious area created.
Occupied and hazardous-use structures: within 18 m of a conforming access road.
Network segments shall be treated as joined where they lie within 2 m of one another.
Utility connections shall be drawn to within 5 m of the structures they serve.
The site entrance shall be drawn to within 2 m of the designated frontage line.
The cumulative sound level attributable to on-site mechanical equipment, received at any identified residential receptor, shall not exceed 55.0 dB(A).
Generator yards and fuel storage shall be screened from direct view from the marked viewpoints (viewer eye height 1.7 m).
Design-to-cost: the weighted utility quantity shall not exceed 1200.
Phase 1 utility quantities are separately capped: the weighted sum shall not exceed 900.
"""

OPT_AV = {
    "site": {
        "parcel": [[0, 0], [300, 0], [300, 240], [0, 240]],
        "frontage_edge": [0],
        "receptors": [
            {"id": "R_WEST", "point": [-30, 120], "kind": "residential_receptor"},
        ],
        "utility_entries": [{"kind": "power", "point": [300, 120]}],
        "exclusions": [
            {
                "id": "EX_ZONE",
                "kind": "wetland",
                "buffer_m": 6.0,
                "blocks_roads": True,
                "polygon": [[110, 90], [170, 90], [170, 140], [110, 140]],
            }
        ],
    },
    "program": [
        {"id": "DH_A", "type": "data_hall", "phase": 1, "min_area_m2": 2000, "min_gfa_m2": 3600, "aspect_max": 2.5, "sound_power_db": 83.0},
        {"id": "DH_B", "type": "data_hall", "phase": 2, "min_area_m2": 2000, "min_gfa_m2": 3600, "aspect_max": 2.5, "sound_power_db": 83.0},
        {"id": "SUB_A", "type": "substation", "phase": 1, "min_area_m2": 600},
        {"id": "GEN_A", "type": "generator_yard", "phase": 1, "min_area_m2": 400, "sound_power_db": 100.0},
        {"id": "CTP_A", "type": "cooling_plant", "phase": 1, "min_area_m2": 500, "sound_power_db": 95.0},
        {"id": "BRM_A", "type": "berm", "phase": 1, "min_area_m2": 300},
        {"id": "RET_A", "type": "stormwater_retention", "phase": 1, "min_area_m2": 100},
    ],
    "objective": {"weights": {"mv_cable_length": 1.0, "road_length": 0.3}},
    "brief_document": OPT_BRIEF,
}


class SiteOptimizerTests(unittest.TestCase):
  """Tests 1-15 for deterministic site_optimizer.py."""

  def test_01_deterministic_for_identical_inputs(self):
    r1 = site_optimizer.optimize_plan(OPT_AV, max_iterations=10, time_budget_sec=5.0)
    r2 = site_optimizer.optimize_plan(OPT_AV, max_iterations=10, time_budget_sec=5.0)
    self.assertEqual(r1["best_plan"], r2["best_plan"])
    self.assertEqual(r1["final_objective"], r2["final_objective"])
    self.assertEqual(r1["status"], r2["status"])

  def test_02_respects_parcel_and_exclusions(self):
    res = site_optimizer.optimize_plan(OPT_AV, max_iterations=10, time_budget_sec=5.0)
    rep = res["final_report"]
    self.assertEqual(rep["constraints"]["c1"]["status"], "PASS", rep["constraints"]["c1"])
    self.assertEqual(rep["constraints"]["c10"]["status"], "PASS", rep["constraints"]["c10"])

  def test_03_road_connected_to_gate_and_access(self):
    res = site_optimizer.optimize_plan(OPT_AV, max_iterations=10, time_budget_sec=5.0)
    rep = res["final_report"]
    self.assertEqual(rep["constraints"]["c6"]["status"], "PASS", rep["constraints"]["c6"])
    self.assertEqual(rep["constraints"]["c5"]["status"], "PASS", rep["constraints"]["c5"])

  def test_04_mv_routing_and_phase_conflicts(self):
    res = site_optimizer.optimize_plan(OPT_AV, max_iterations=10, time_budget_sec=5.0)
    rep = res["final_report"]
    self.assertEqual(rep["constraints"]["c7"]["status"], "PASS", rep["constraints"]["c7"])
    self.assertEqual(rep["constraints"]["c12"]["status"], "PASS", rep["constraints"]["c12"])

  def test_05_retention_and_objective_reported(self):
    res = site_optimizer.optimize_plan(OPT_AV, max_iterations=10, time_budget_sec=5.0)
    rep = res["final_report"]
    self.assertEqual(rep["constraints"]["c4"]["status"], "PASS", rep["constraints"]["c4"])
    self.assertIsNotNone(res["final_objective"])
    self.assertGreater(res["final_objective"], 0.0)

  def test_06_improves_infeasible_initial_plan_and_reports_status(self):
    bad_init = {
        "buildings": [
            {"id": "DH_A", "x": 1, "y": 1, "width": 50, "height": 40, "height_m": 9.0, "storeys": [0.0, 4.5]},
            {"id": "DH_B", "x": 120, "y": 100, "width": 50, "height": 40, "height_m": 9.0, "storeys": [0.0, 4.5]},
            {"id": "SUB_A", "x": 200, "y": 20, "width": 30, "height": 20, "height_m": 5.0},
            {"id": "GEN_A", "x": 205, "y": 45, "width": 20, "height": 20, "height_m": 3.0},
            {"id": "CTP_A", "x": 180, "y": 20, "width": 25, "height": 20, "height_m": 5.0},
            {"id": "BRM_A", "x": 10, "y": 10, "width": 20, "height": 15, "height_m": 6.0},
            {"id": "RET_A", "x": 260, "y": 20, "width": 10, "height": 10, "height_m": 0.0},
        ],
        "networks": [],
        "graph": {"nodes": [], "edges": []},
    }
    res = site_optimizer.optimize_plan(OPT_AV, initial_plan=bad_init, max_iterations=10, time_budget_sec=5.0)
    self.assertIn(res["status"], ("FEASIBLE", "IMPROVED_INFEASIBLE"))
    self.assertGreater(res["initial_report"]["summary"]["fail"], res["final_report"]["summary"]["fail"])

  def test_07_budgets_and_fast_runtime(self):
    res = site_optimizer.optimize_plan(OPT_AV, max_iterations=5, time_budget_sec=5.0)
    self.assertLessEqual(res["iterations"], 5)
    self.assertLess(res["elapsed_seconds"], 5.0)

  def test_08_best_candidate_serializes_and_passes_structural_validation(self):
    res = site_optimizer.optimize_plan(OPT_AV, max_iterations=10, time_budget_sec=5.0)
    with tempfile.TemporaryDirectory() as td:
      out_p = Path(td) / "submission" / "model.ifc"
      gen = ifc_generator.generate_and_write_ifc(res["best_plan"], out_p, agent_view=OPT_AV)
      self.assertTrue(gen["ok"], gen)
      self.assertTrue(gen["written"])
      val = ifc_validator.validate_file(str(out_p))
      self.assertTrue(val["structural"]["passed"], val["structural"]["errors"])


if __name__ == "__main__":
  unittest.main(verbosity=2)
