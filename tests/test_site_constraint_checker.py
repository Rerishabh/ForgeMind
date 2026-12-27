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

"""Unit and regression tests for site_constraint_checker.py."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import asyncio  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

os.environ.setdefault("MODEL_NAME", "claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:4000/v1")

import ifc_generator  # noqa: E402
import serve  # noqa: E402
import site_constraint_checker  # noqa: E402


SYNTH_BRIEF = """
Every building shall be set back not less than 10 m from each and every lot line.
The aggregate footprint of all buildings, exclusive of stormwater basins and berms, shall not exceed 25.0 percent of the gross lot area.
No structure shall exceed 13.8 m in height above grade; berms and at-grade basins are exempt.
For multi-storey uses, floor-to-floor height (building height divided by storey count) shall be between 3.2 m and 6.5 m.
Class H-1 (standby generation; fuel storage): 28 m to any occupied structure.
On-site stormwater retention shall provide surface area of not less than 11.8 percent of the total impervious area created.
Occupied and hazardous-use structures: within 18 m of a conforming access road.
Network segments shall be treated as joined where they lie within 2 m of one another.
Utility connections shall be drawn to within 5 m of the structures they serve.
The site entrance shall be drawn to within 2 m of the designated frontage line.
The cumulative sound level attributable to on-site mechanical equipment, received at any identified residential receptor, shall not exceed 42.35 dB(A).
Generator yards and fuel storage shall be screened from direct view from the marked viewpoints (viewer eye height 1.7 m).
Design-to-cost: the weighted utility quantity shall not exceed 473.
Phase 1 utility quantities are separately capped: the weighted sum shall not exceed 314.
"""

SYNTH_AV = {
    "site": {
        "parcel": [[0, 0], [320, 0], [320, 280], [0, 280]],
        "frontage_edge": [0],
        "receptors": [
            {"id": "R1", "point": [-25, 140], "kind": "residential_receptor"},
            {"id": "R2", "point": [160, -30], "kind": "residential_receptor"},
        ],
        "utility_entries": [{"kind": "power", "point": [320, 195]}],
        "exclusions": [
            {
                "id": "WET1",
                "kind": "wetland",
                "buffer_m": 8.0,
                "blocks_roads": True,
                "polygon": [[15, 100], [150, 90], [160, 170], [25, 180]],
            },
            {
                "id": "WET2",
                "kind": "wetland",
                "buffer_m": 8.0,
                "blocks_roads": True,
                "polygon": [[200, 60], [320, 55], [320, 150], [205, 160]],
            },
        ],
    },
    "program": [
        {"id": "DH_P1", "type": "data_hall", "phase": 1, "min_area_m2": 4500, "min_gfa_m2": 7200, "sound_power_db": 83.5},
        {"id": "DH_P2", "type": "data_hall", "phase": 2, "min_area_m2": 4500, "min_gfa_m2": 7200, "sound_power_db": 83.5},
        {"id": "SUB", "type": "substation", "phase": 1, "min_area_m2": 1000},
        {"id": "GEN", "type": "generator_yard", "phase": 1, "min_area_m2": 500, "sound_power_db": 106.0},
        {"id": "CTP", "type": "cooling_plant", "phase": 1, "min_area_m2": 800, "sound_power_db": 100.0},
        {"id": "BRM", "type": "berm", "phase": 1, "min_area_m2": 300},
        {"id": "RET", "type": "stormwater_retention", "phase": 1, "min_area_m2": 100},
    ],
    "objective": {"weights": {"mv_cable_length": 1.0, "road_length": 0.3}},
    "brief_document": SYNTH_BRIEF,
}


def _passing_plan():
  # Synthetic feasible plan for SYNTH_AV (south/north upland + upland corridor x~185)
  return {
      "buildings": [
          {"id": "DH_P1", "x": 90, "y": 15, "width": 90, "height": 50, "height_m": 12.0, "storeys": [0.0, 6.0]},
          {"id": "DH_P2", "x": 20, "y": 195, "width": 90, "height": 50, "height_m": 12.0, "storeys": [0.0, 6.0]},
          {"id": "SUB", "x": 260, "y": 180, "width": 40, "height": 25, "height_m": 5.0},
          {"id": "GEN", "x": 200, "y": 220, "width": 25, "height": 20, "height_m": 3.0},
          {"id": "CTP", "x": 190, "y": 170, "width": 40, "height": 20, "height_m": 5.0},
          {"id": "BRM", "x": 169, "y": 170, "width": 15, "height": 80, "height_m": 12.0},
          {"id": "RET", "x": 20, "y": 10, "width": 60, "height": 35, "height_m": 0.0},
      ],
      "networks": [
          {"id": "ROAD_P1", "type": "road", "width_m": 6.0, "phase": 1, "geom": [[187, 0], [187, 225], [255, 195]]},
          {"id": "ROAD_P2", "type": "road", "width_m": 6.0, "phase": 2, "geom": [[187, 225], [187, 255], [115, 255], [115, 225]]},
          {"id": "MV_U", "type": "mv_power", "phase": 1, "geom": [[320, 195], [300, 195]]},
          {"id": "MV_P1", "type": "mv_power", "phase": 1, "geom": [[260, 185], [180, 60]]},
          {"id": "MV_P2", "type": "mv_power", "phase": 2, "geom": [[260, 195], [235, 165], [160, 165], [110, 195]]},
      ],
      "graph": {
          "nodes": ["GATE", "UTILITY", "DH_P1", "DH_P2", "SUB", "GEN", "CTP", "BRM", "RET"],
          "edges": [
              {"u": "GATE", "v": "DH_P1", "type": "vehicle_access", "via": "ROAD_P1"},
              {"u": "UTILITY", "v": "SUB", "type": "utility_feed", "via": "MV_U"},
              {"u": "SUB", "v": "DH_P1", "type": "power_feed", "via": "MV_P1"},
              {"u": "SUB", "v": "DH_P2", "type": "power_feed", "via": "MV_P2"},
          ],
      },
  }


class SiteConstraintCheckerTests(unittest.TestCase):
  """Tests for c3, c4, c5, c7, c8, c9, c10, c11, c13, c14, UNVERIFIED, and gate."""

  def test_passing_plan_all_constraints_pass(self):
    rep = site_constraint_checker.check_plan(_passing_plan(), SYNTH_AV)
    self.assertEqual(rep["overall_status"], "PASS", rep["constraints"])
    self.assertTrue(rep["passed"])

  def test_c3_fire_separation_20m_and_10m_fail(self):
    plan = _passing_plan()
    # Move GEN 20 m from SUB (260..300, 180..205) -> x=215..240, y=180..200 (20 m to SUB)
    # and move CTP to x=180..220, y=190..210 (10 m to GEN? place CTP at y=160..170 -> 10 m)
    for b in plan["buildings"]:
      if b["id"] == "GEN":
        b.update({"x": 215, "y": 180, "width": 25, "height": 20})
      if b["id"] == "CTP":
        b.update({"x": 215, "y": 150, "width": 40, "height": 20})
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c3"]["status"], "FAIL")
    self.assertIn("GEN~SUB", rep["constraints"]["c3"]["entities"])
    self.assertIn("GEN~CTP", rep["constraints"]["c3"]["entities"])

  def test_c4_retention_1200_vs_1664_fails(self):
    plan = _passing_plan()
    for b in plan["buildings"]:
      if b["id"] == "RET":
        b.update({"width": 40, "height": 30})  # 1200 m^2 < ~1500+ m^2 required
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c4"]["status"], "FAIL")
    self.assertEqual(rep["constraints"]["c4"]["measured"], 1200.0)

  def test_c5_disconnected_road_and_inaccessible_building_fail(self):
    plan = _passing_plan()
    # Disconnect ROAD_P1 from gate (start at y=10 instead of y=0)
    plan["networks"][0]["geom"] = [[175, 10], [175, 225], [260, 195]]
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c5"]["status"], "FAIL")

    # Gate connected, but add an isolated road stub & leave CTP > 18 m away
    plan2 = _passing_plan()
    plan2["networks"][0]["geom"] = [[175, 0], [175, 225], [260, 195]]
    for b in plan2["buildings"]:
      if b["id"] == "CTP":
        b.update({"x": 260, "y": 20})  # > 18 m from x=175
    rep2 = site_constraint_checker.check_plan(plan2, SYNTH_AV)
    self.assertEqual(rep2["constraints"]["c5"]["status"], "FAIL")
    self.assertIn("CTP", rep2["constraints"]["c5"]["entities"])

  def test_c7_missing_power_feed_and_utility_feed_edges_fail(self):
    plan = _passing_plan()
    plan["graph"]["edges"] = [e for e in plan["graph"]["edges"] if e["type"] != "power_feed"]
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c7"]["status"], "FAIL")
    self.assertTrue(any("missing_power_feed_edge" in x for x in rep["constraints"]["c7"]["entities"]))

    plan2 = _passing_plan()
    plan2["graph"]["edges"] = [e for e in plan2["graph"]["edges"] if e["type"] != "utility_feed"]
    rep2 = site_constraint_checker.check_plan(plan2, SYNTH_AV)
    self.assertEqual(rep2["constraints"]["c7"]["status"], "FAIL")
    self.assertIn("missing_utility_feed_edge", rep2["constraints"]["c7"]["entities"])

  def test_c7_invalid_network_via_reference_detected(self):
    plan = _passing_plan()
    plan["graph"]["edges"][1]["via"] = "NONEXISTENT_MV"
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c7"]["status"], "FAIL")

  def test_c8_and_c9_r2_noise_and_3d_screening_failure(self):
    plan = _passing_plan()
    # Place GEN near south receptor R2 (160, -30) with no barrier
    for b in plan["buildings"]:
      if b["id"] == "GEN":
        b.update({"x": 150, "y": 5, "width": 25, "height": 20, "height_m": 3.0})
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c8"]["status"], "FAIL")
    self.assertIn("R2", rep["constraints"]["c8"]["entities"])
    self.assertEqual(rep["constraints"]["c9"]["status"], "FAIL")
    self.assertIn("R2->GEN", rep["constraints"]["c9"]["entities"])

  def test_c10_wet2_791m_clearance_and_road_crossing_fail(self):
    plan = _passing_plan()
    # WET2 bottom edge is (200, 60)-(320, 55); place CTP at (200, 32.09) 40x20 -> top y=52.09 -> ~7.91 m < 8 m
    for b in plan["buildings"]:
      if b["id"] == "CTP":
        b.update({"x": 200, "y": 32.09, "width": 40, "height": 20})
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c10"]["status"], "FAIL")
    self.assertIn("CTP~WET2", rep["constraints"]["c10"]["entities"])

    # Road crossing WET1
    plan2 = _passing_plan()
    plan2["networks"][0]["geom"] = [[100, 0], [100, 200]]
    rep2 = site_constraint_checker.check_plan(plan2, SYNTH_AV)
    self.assertEqual(rep2["constraints"]["c10"]["status"], "FAIL")
    self.assertIn("ROAD_P1~WET1", rep2["constraints"]["c10"]["entities"])

  def test_c11_phase1_standalone_independent_of_full_buildout(self):
    # Full buildout has DH_P2 screening GEN from R1, but Phase 1 alone (without DH_P2!) fails c9
    plan = _passing_plan()
    for b in plan["buildings"]:
      if b["id"] == "DH_P2":
        b.update({"x": 20, "y": 195})
      if b["id"] == "GEN":
        # Screened from R1 (-25,140) ONLY by DH_P2, not by any Phase 1 building
        b.update({"x": 150, "y": 230, "width": 25, "height": 20, "height_m": 3.0})
      if b["id"] == "BRM":
        b.update({"x": 140, "y": 190, "width": 60, "height": 12, "height_m": 6.0})
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c11"]["status"], "FAIL")

  def test_c14_phase1_objective_341_vs_cap_314_fails(self):
    plan = _passing_plan()
    # Make MV_P1 very long (length ~ 250) + ROAD_P1 (length ~ 305 * 0.3 = 91.5) => ~341.5 > 314
    plan["networks"][3]["geom"] = [[260, 185], [260, 45], [190, 45], [190, 20], [190, 70]]
    rep = site_constraint_checker.check_plan(plan, SYNTH_AV)
    self.assertEqual(rep["constraints"]["c14"]["status"], "FAIL")
    self.assertGreater(rep["constraints"]["c14"]["measured"], 314.0)

  def test_missing_brief_thresholds_return_unverified(self):
    av_no_brief = copy.deepcopy(SYNTH_AV)
    av_no_brief["brief_document"] = ""
    rep = site_constraint_checker.check_plan(_passing_plan(), av_no_brief)
    self.assertEqual(rep["overall_status"], "UNVERIFIED")
    self.assertFalse(rep["passed"])
    self.assertEqual(rep["constraints"]["c3"]["status"], "UNVERIFIED")

  def test_structurally_invalid_ifc_blocks_serialization(self):
    with tempfile.TemporaryDirectory() as td:
      out_p = Path(td) / "submission" / "model.ifc"
      ok_res = ifc_generator.generate_and_write_ifc(
          _passing_plan(), out_p, agent_view=SYNTH_AV, check_constraints=True
      )
      self.assertTrue(ok_res["ok"], ok_res)
      prev_bytes = out_p.read_bytes()

      # Structurally invalid: road crosses DH_P1
      bad_struct = _passing_plan()
      bad_struct["networks"][0]["geom"] = [[120, 0], [120, 225]]
      res = ifc_generator.generate_and_write_ifc(
          bad_struct, out_p, agent_view=SYNTH_AV, check_constraints=True
      )
      self.assertFalse(res["ok"])
      self.assertFalse(res["written"])
      self.assertEqual(out_p.read_bytes(), prev_bytes)

  def test_structurally_valid_with_engineering_fail_still_serializes(self):
    with tempfile.TemporaryDirectory() as td:
      out_p = Path(td) / "submission" / "model.ifc"
      plan = _passing_plan()
      plan["graph"]["edges"] = [e for e in plan["graph"]["edges"] if e["type"] != "utility_feed"]
      res = ifc_generator.generate_and_write_ifc(
          plan, out_p, agent_view=SYNTH_AV, check_constraints=True
      )
      self.assertTrue(res["ok"], res)
      self.assertTrue(res["written"])
      self.assertTrue(out_p.is_file())
      self.assertEqual(res["constraints"]["overall_status"], "FAIL")

  def test_structurally_valid_with_unverified_engineering_still_serializes(self):
    av_no_brief = copy.deepcopy(SYNTH_AV)
    av_no_brief["brief_document"] = ""
    with tempfile.TemporaryDirectory() as td:
      out_p = Path(td) / "submission" / "model.ifc"
      res = ifc_generator.generate_and_write_ifc(
          _passing_plan(), out_p, agent_view=av_no_brief, check_constraints=True
      )
      self.assertTrue(res["ok"], res)
      self.assertTrue(res["written"])
      self.assertEqual(res["constraints"]["overall_status"], "UNVERIFIED")

  def test_candidate_tracker_prevents_worse_overwriting_better(self):
    tracker = ifc_generator.CandidateTracker()
    with tempfile.TemporaryDirectory() as td:
      out_p = Path(td) / "submission" / "model.ifc"
      # Candidate 1: only 1 engineering failure (missing utility_feed)
      c1 = _passing_plan()
      c1["graph"]["edges"] = [e for e in c1["graph"]["edges"] if e["type"] != "utility_feed"]
      r1 = ifc_generator.generate_and_write_ifc(
          c1, out_p, agent_view=SYNTH_AV, check_constraints=True, tracker=tracker
      )
      self.assertTrue(r1["written"])
      best_bytes = out_p.read_bytes()

      # Candidate 2: worse (missing utility_feed AND small RET -> 2 failures)
      c2 = copy.deepcopy(c1)
      for b in c2["buildings"]:
        if b["id"] == "RET":
          b["width"] = 10  # 350 m^2 < ~1600 m^2
      r2 = ifc_generator.generate_and_write_ifc(
          c2, out_p, agent_view=SYNTH_AV, check_constraints=True, tracker=tracker
      )
      self.assertTrue(r2["ok"])
      self.assertFalse(r2["written"])
      self.assertTrue(r2["kept_best"])
      self.assertEqual(out_p.read_bytes(), best_bytes)

      # Candidate 3: better (0 failures) replaces Candidate 1 atomically
      r3 = ifc_generator.generate_and_write_ifc(
          _passing_plan(), out_p, agent_view=SYNTH_AV, check_constraints=True, tracker=tracker
      )
      self.assertTrue(r3["written"])
      self.assertNotEqual(out_p.read_bytes(), best_bytes)
      leftovers = [p for p in out_p.parent.iterdir() if p.name.endswith(".tmp")]
      self.assertEqual(leftovers, [])

  def test_worker_receives_complete_engineering_report_from_generate_ifc(self):
    class FakeSession:
      def __init__(self):
        self.written = {}
      async def read_file(self, path):
        if path == "agent_view.json":
          return json.dumps(SYNTH_AV).encode()
        raise serve.taskbridge.TaskError("not found")
      async def write_file(self, path, content):
        self.written[path] = content
        return len(content)

    sess = FakeSession()
    tracker = ifc_generator.CandidateTracker()
    plan = _passing_plan()
    plan["graph"]["edges"] = [e for e in plan["graph"]["edges"] if e["type"] != "utility_feed"]
    raw = asyncio.run(
        serve.run_tool(
            sess,
            {"name": "generate_ifc", "arguments": json.dumps({"plan": plan})},
            tracker=tracker,
        )
    )
    res = json.loads(raw)
    self.assertTrue(res["ok"])
    self.assertTrue(res["written"])
    self.assertIn("submission/model.ifc", sess.written)
    self.assertEqual(res["constraints"]["constraints"]["c7"]["status"], "FAIL")

  def test_all_17_constraints_pass_fail_unverified(self):
    # c1, c2, c6, c12, c15, c16, c17 PASS on _passing_plan
    rep = site_constraint_checker.check_plan(_passing_plan(), SYNTH_AV)
    for cid in ("c1", "c2", "c6", "c12", "c15", "c16", "c17"):
      self.assertEqual(rep["constraints"][cid]["status"], "PASS", (cid, rep["constraints"][cid]))

    # c1 FAIL (setback violation)
    p1 = _passing_plan()
    p1["buildings"][0]["x"] = 2
    self.assertEqual(site_constraint_checker.check_plan(p1, SYNTH_AV)["constraints"]["c1"]["status"], "FAIL")

    # c2 FAIL (coverage > 25%)
    av_cov = copy.deepcopy(SYNTH_AV)
    av_cov["brief_document"] = av_cov["brief_document"].replace("25.0 percent", "5.0 percent")
    self.assertEqual(site_constraint_checker.check_plan(_passing_plan(), av_cov)["constraints"]["c2"]["status"], "FAIL")

    # c6 FAIL (gate > 2 m from frontage)
    p6 = _passing_plan()
    p6["networks"][0]["geom"][0] = [187, 10]
    self.assertEqual(site_constraint_checker.check_plan(p6, SYNTH_AV)["constraints"]["c6"]["status"], "FAIL")

    # c12 FAIL (phase-1 MV line crosses phase-2 building DH_P2 [20..110, 195..245])
    p12 = _passing_plan()
    p12["networks"][3]["geom"] = [[260, 185], [50, 220], [180, 60]]
    self.assertEqual(site_constraint_checker.check_plan(p12, SYNTH_AV)["constraints"]["c12"]["status"], "FAIL")

    # c15 FAIL (GFA below min_gfa_m2)
    p15 = _passing_plan()
    p15["buildings"][0]["storeys"] = [0.0]  # 4500 * 1 < 7200
    self.assertEqual(site_constraint_checker.check_plan(p15, SYNTH_AV)["constraints"]["c15"]["status"], "FAIL")

    # c16 FAIL (height > 13.8 m)
    p16 = _passing_plan()
    p16["buildings"][0]["height_m"] = 20.0
    self.assertEqual(site_constraint_checker.check_plan(p16, SYNTH_AV)["constraints"]["c16"]["status"], "FAIL")

    # c17 FAIL (f2f outside [3.2, 6.5])
    p17 = _passing_plan()
    p17["buildings"][0]["height_m"] = 13.5
    p17["buildings"][0]["storeys"] = [0.0, 6.75]
    self.assertEqual(site_constraint_checker.check_plan(p17, SYNTH_AV)["constraints"]["c17"]["status"], "FAIL")

    # UNVERIFIED when brief is empty
    av_empty = copy.deepcopy(SYNTH_AV)
    av_empty["brief_document"] = ""
    rep_u = site_constraint_checker.check_plan(_passing_plan(), av_empty)
    for cid in ("c1", "c2", "c6", "c16", "c17"):
      self.assertEqual(rep_u["constraints"][cid]["status"], "UNVERIFIED")

  def test_parse_brief_thresholds_p6_002_c14_cap_with_decimals(self):
    brief = (
        "Phase 1 utility quantities are separately capped: the weighted sum of "
        "Phase 1 medium-voltage length (x1.0) and Phase 1 roadway length (x0.3) "
        "shall not exceed 314."
    )
    thresh = site_constraint_checker.parse_brief_thresholds(brief)
    self.assertEqual(thresh["phase1_objective_cap"], 314.0)


if __name__ == "__main__":
  unittest.main(verbosity=2)
