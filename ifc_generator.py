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

"""Deterministic IFC4 STEP generator from structured campus design plans."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import uuid

import ifc_validator
import site_constraint_checker


def _ifc_guid() -> str:
  """Generates a compact 22-char unique identifier for STEP entities."""
  return uuid.uuid4().hex[:22]


def _step_str(text: str) -> str:
  """Escapes a Python string for ISO-10303-21 STEP literals."""
  return "'" + text.replace("'", "''") + "'"


def _step_float(val: float) -> str:
  """Formats a float cleanly for STEP."""
  if float(val).is_integer():
    return f"{int(val)}."
  return f"{val:.6f}".rstrip("0").rstrip(".")


def _polygon_area(pts: list[tuple[float, float]]) -> float:
  if len(pts) < 3:
    return 0.0
  area = 0.0
  for i in range(len(pts)):
    x1, y1 = pts[i]
    x2, y2 = pts[(i + 1) % len(pts)]
    area += x1 * y2 - x2 * y1
  return abs(area) * 0.5


def _normalize_footprint(b: dict[str, Any]) -> list[tuple[float, float]]:
  """Extracts a non-closed 2D ring of `(x, y)` tuples from a building spec."""
  if "footprint" in b and isinstance(b["footprint"], list):
    pts = [(float(p[0]), float(p[1])) for p in b["footprint"]]
    if len(pts) >= 2 and pts[0] == pts[-1]:
      pts = pts[:-1]
    if len(pts) < 3:
      raise ValueError(f"Building {b.get('id')!r} footprint needs >= 3 vertices")
    return pts
  if all(k in b for k in ("x", "y", "width", "height")):
    x, y = float(b["x"]), float(b["y"])
    w, h = float(b["width"]), float(b["height"])
    if w <= 0 or h <= 0:
      raise ValueError(f"Building {b.get('id')!r} width/height must be positive")
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
  raise ValueError(
      f"Building {b.get('id')!r} must specify 'footprint' or (x, y, width, height)"
  )


def generate_ifc_text(
    plan: dict[str, Any],
    agent_view: dict[str, Any] | None = None,
) -> str:
  """Serializes a structured campus design plan into a fresh IFC4 STEP file."""
  program_by_id: dict[str, dict[str, Any]] = {}
  if agent_view and isinstance(agent_view.get("program"), list):
    for item in agent_view["program"]:
      if isinstance(item, dict) and item.get("id"):
        program_by_id[str(item["id"])] = item

  buildings_in = plan.get("buildings")
  if not isinstance(buildings_in, list) or not buildings_in:
    raise ValueError("Plan must contain a non-empty 'buildings' list")

  ids = itertools.count(1)
  lines: list[str] = []

  def emit(expr: str) -> int:
    eid = next(ids)
    lines.append(f"#{eid}={expr};")
    return eid

  project_name = str(plan.get("project_name") or "dcbim_campus")
  site_name = str(plan.get("site_name") or "SITE_campus")

  # Core project, units, geometric context & Body subcontext
  proj_id = next(ids)  # #1
  u_len = emit("IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)")
  u_area = emit("IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.)")
  u_vol = emit("IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.)")
  ua_id = emit(f"IFCUNITASSIGNMENT((#{u_area},#{u_vol},#{u_len}))")
  pt0 = emit("IFCCARTESIANPOINT((0.,0.,0.))")
  dir_z = emit("IFCDIRECTION((0.,0.,1.))")
  dir_x = emit("IFCDIRECTION((1.,0.,0.))")
  ax0 = emit(f"IFCAXIS2PLACEMENT3D(#{pt0},#{dir_z},#{dir_x})")
  ctx_id = emit(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#{ax0},$)")
  subctx_id = emit(
      f"IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#{ctx_id},$,.MODEL_VIEW.,$)"
  )
  lines.insert(
      0,
      f"#{proj_id}=IFCPROJECT({_step_str(_ifc_guid())},$,{_step_str(project_name)},$,$,$,$,(#{ctx_id}),#{ua_id});",
  )

  site_place = emit(f"IFCLOCALPLACEMENT($,#{ax0})")
  site_id = emit(
      f"IFCSITE({_step_str(_ifc_guid())},$,{_step_str(site_name)},$,$,#{site_place},$,$,.ELEMENT.,$,$,$,$,$)"
  )
  emit(f"IFCRELAGGREGATES({_step_str(_ifc_guid())},$,$,$,#{proj_id},(#{site_id}))")

  building_eids: list[int] = []
  for b in buildings_in:
    bid = str(b.get("id") or "").strip()
    if not bid:
      raise ValueError("Every building in plan must have a non-empty 'id'")
    if bid.upper().startswith("EX_"):
      raise ValueError(f"Example identifier {bid!r} is forbidden")

    prog = program_by_id.get(bid, {})
    btype = str(b.get("type") or prog.get("type") or "").strip()
    if not btype:
      raise ValueError(f"Building {bid!r} missing 'type'")
    phase = int(b["phase"] if "phase" in b else prog.get("phase", 1))
    height_m = float(b.get("height_m", 0.0 if btype == "stormwater_retention" else 5.0))

    ring = _normalize_footprint(b)
    area = _polygon_area(ring)
    closed_ring = ring + [ring[0]]
    pts_str = ",".join(f"({_step_float(x)},{_step_float(y)})" for x, y in closed_ring)
    pt_list = emit(f"IFCCARTESIANPOINTLIST2D(({pts_str}))")
    idx_str = ",".join(str(i + 1) for i in range(len(ring))) + ",1"
    polycurve = emit(f"IFCINDEXEDPOLYCURVE(#{pt_list},(IFCLINEINDEX(({idx_str}))),$)")
    profile = emit(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{polycurve})")

    if height_m <= 0.0:
      z_start, depth = -0.3, 0.3
      reported_height = 0.0
    else:
      z_start, depth = 0.0, height_m
      reported_height = height_m

    solid_pt = emit(f"IFCCARTESIANPOINT((0.,0.,{_step_float(z_start)}))")
    solid_ax = emit(f"IFCAXIS2PLACEMENT3D(#{solid_pt},#{dir_z},#{dir_x})")
    solid = emit(
        f"IFCEXTRUDEDAREASOLID(#{profile},#{solid_ax},#{dir_z},{_step_float(depth)})"
    )
    sr = emit(f"IFCSHAPEREPRESENTATION(#{subctx_id},'Body','SweptSolid',(#{solid}))")
    pds = emit(f"IFCPRODUCTDEFINITIONSHAPE($,$,(#{sr}))")
    b_place = emit(f"IFCLOCALPLACEMENT(#{site_place},#{ax0})")
    b_eid = emit(
        f"IFCBUILDING({_step_str(_ifc_guid())},$,{_step_str(bid)},$,$,#{b_place},#{pds},$,.ELEMENT.,$,$,$)"
    )
    building_eids.append(b_eid)

    # Storeys for storeyed uses
    requires_gfa = prog.get("min_gfa_m2") is not None or "storeys" in b
    storey_elevs: list[float] = []
    if requires_gfa:
      raw_st = b.get("storeys")
      if isinstance(raw_st, list) and raw_st:
        storey_elevs = [float(e) for e in raw_st]
      elif isinstance(raw_st, int) and raw_st >= 1:
        storey_elevs = [round(i * (reported_height / raw_st), 4) for i in range(raw_st)]
      else:
        min_gfa = float(prog.get("min_gfa_m2") or area)
        n_st = max(1, int(-(-min_gfa // max(area, 1.0))))
        storey_elevs = [round(i * (reported_height / n_st), 4) for i in range(n_st)]

      storey_eids: list[int] = []
      for idx_s, elev in enumerate(storey_elevs, 1):
        st_name = f"{bid}_S{idx_s}"
        st_eid = emit(
            f"IFCBUILDINGSTOREY({_step_str(_ifc_guid())},$,{_step_str(st_name)},$,$,$,$,$,$,{_step_float(elev)})"
        )
        storey_eids.append(st_eid)
      st_refs = ",".join(f"#{eid}" for eid in storey_eids)
      emit(f"IFCRELAGGREGATES({_step_str(_ifc_guid())},$,$,$,#{b_eid},({st_refs}))")

    # DCD_Layout property set
    prop_eids = [
        emit(f"IFCPROPERTYSINGLEVALUE('LayoutId',$,IFCLABEL({_step_str(bid)}),$)"),
        emit(f"IFCPROPERTYSINGLEVALUE('LayoutType',$,IFCLABEL({_step_str(btype)}),$)"),
        emit(f"IFCPROPERTYSINGLEVALUE('Phase',$,IFCINTEGER({phase}),$)"),
        emit(f"IFCPROPERTYSINGLEVALUE('HeightM',$,IFCREAL({_step_float(reported_height)}),$)"),
    ]
    if storey_elevs:
      gfa = area * len(storey_elevs)
      prop_eids.append(
          emit(f"IFCPROPERTYSINGLEVALUE('GrossFloorAreaM2',$,IFCREAL({_step_float(gfa)}),$)")
      )
    prop_refs = ",".join(f"#{eid}" for eid in prop_eids)
    pset_eid = emit(
        f"IFCPROPERTYSET({_step_str(_ifc_guid())},$,'DCD_Layout',$,({prop_refs}))"
    )
    emit(f"IFCRELDEFINESBYPROPERTIES({_step_str(_ifc_guid())},$,$,$,(#{b_eid}),#{pset_eid})")

  b_refs = ",".join(f"#{eid}" for eid in building_eids)
  emit(f"IFCRELAGGREGATES({_step_str(_ifc_guid())},$,$,$,#{site_id},({b_refs}))")

  # DCD_Networks on IfcSite
  net_payload = {
      "networks": plan.get("networks") or [],
      "graph": plan.get("graph") or {"nodes": [], "edges": []},
  }
  net_json = json.dumps(net_payload, separators=(",", ":"))
  net_prop = emit(f"IFCPROPERTYSINGLEVALUE('json',$,IFCTEXT({_step_str(net_json)}),$)")
  net_pset = emit(f"IFCPROPERTYSET({_step_str(_ifc_guid())},$,'DCD_Networks',$,(#{net_prop}))")
  emit(f"IFCRELDEFINESBYPROPERTIES({_step_str(_ifc_guid())},$,$,$,(#{site_id}),#{net_pset})")

  header = [
      "ISO-10303-21;",
      "HEADER;",
      "FILE_DESCRIPTION(('ViewDefinition[DesignTransferView]'),'2;1');",
      "FILE_NAME('model.ifc','2026-12-27T00:00:00',(''),(''),'ForgeMind','ForgeMind','');",
      "FILE_SCHEMA(('IFC4'));",
      "ENDSEC;",
      "DATA;",
  ]
  footer = ["ENDSEC;", "END-ISO-10303-21;"]
  return "\n".join(header + lines + footer) + "\n"


def score_constraints(constraint_report: dict[str, Any] | None) -> tuple[int, int, float]:
  """Returns `(fail_count, unverified_count, normalized_severity)`; lower is better."""
  if not constraint_report:
    return (0, 0, 0.0)
  summary = constraint_report.get("summary") or {}
  fails = int(summary.get("fail", 0))
  unv = int(summary.get("unverified", 0))
  severity = 0.0
  for c in (constraint_report.get("constraints") or {}).values():
    if c.get("status") != "FAIL":
      continue
    margin = c.get("margin")
    thresh = c.get("threshold")
    if isinstance(margin, (int, float)) and margin < 0:
      denom = abs(float(thresh)) if isinstance(thresh, (int, float)) and thresh != 0 else 1.0
      severity += abs(float(margin)) / max(denom, 1.0)
    else:
      severity += 1.0 + 0.25 * len(c.get("entities") or [])
  return (fails, unv, round(severity, 6))


class CandidateTracker:
  """Tracks the best structurally valid IFC candidate within a session."""

  def __init__(self) -> None:
    self.best_score: tuple[int, int, float] | None = None
    self.best_ifc_text: str | None = None
    self.best_constraints: dict[str, Any] | None = None

  def should_accept(
      self, constraint_report: dict[str, Any] | None
  ) -> tuple[bool, tuple[int, int, float]]:
    score = score_constraints(constraint_report)
    if self.best_score is None or score <= self.best_score:
      return True, score
    return False, score

  def record(
      self,
      ifc_text: str,
      constraint_report: dict[str, Any] | None,
      score: tuple[int, int, float],
  ) -> None:
    self.best_score = score
    self.best_ifc_text = ifc_text
    self.best_constraints = constraint_report


def generate_and_write_ifc(
    plan: dict[str, Any],
    output_path: str | Path,
    agent_view: dict[str, Any] | None = None,
    agent_view_path: str | Path | None = None,
    check_constraints: bool = False,
    tracker: CandidateTracker | None = None,
) -> dict[str, Any]:
  """Generates IFC4 text, validates structurally, and atomically writes `output_path`.

  Engineering constraint failures/unverified statuses are reported in `constraints`
  but do NOT block serialization of a structurally valid IFC; when `tracker` is
  supplied, a structurally valid candidate with a worse engineering score will not
  overwrite a better previous candidate.
  """
  if agent_view is None and agent_view_path and Path(agent_view_path).is_file():
    agent_view = json.loads(Path(agent_view_path).read_text(encoding="utf-8"))

  constraint_report = None
  if agent_view is not None:
    constraint_report = site_constraint_checker.check_plan(plan, agent_view)
  elif check_constraints:
    constraint_report = {
        "overall_status": "UNVERIFIED",
        "passed": False,
        "constraints": {},
        "summary": {"pass": 0, "fail": 0, "unverified": 1},
        "warnings": ["agent_view.json unavailable; engineering constraints UNVERIFIED"],
    }

  ifc_text = generate_ifc_text(plan, agent_view=agent_view)
  out_p = Path(output_path)
  out_p.parent.mkdir(parents=True, exist_ok=True)

  fd, tmp_name = tempfile.mkstemp(prefix=".model_", suffix=".ifc.tmp", dir=str(out_p.parent))
  tmp_p = Path(tmp_name)
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as f:
      f.write(ifc_text)

    av_tmp_path: str | None = str(agent_view_path) if agent_view_path else None
    cleanup_av = False
    if av_tmp_path is None and agent_view is not None:
      av_fd, av_name = tempfile.mkstemp(prefix=".av_", suffix=".json.tmp", dir=str(out_p.parent))
      with os.fdopen(av_fd, "w", encoding="utf-8") as af:
        json.dump(agent_view, af)
      av_tmp_path = av_name
      cleanup_av = True

    try:
      report = ifc_validator.validate_file(str(tmp_p), agent_view_path=av_tmp_path)
    finally:
      if cleanup_av and av_tmp_path and Path(av_tmp_path).exists():
        Path(av_tmp_path).unlink()

    if not report["structural"]["passed"]:
      out = {"ok": False, "written": False, "report": report}
      if constraint_report is not None:
        out["constraints"] = constraint_report
      return out
    if report["geometry"]["verified"] and not report["geometry"]["passed"]:
      out = {"ok": False, "written": False, "report": report}
      if constraint_report is not None:
        out["constraints"] = constraint_report
      return out

    if tracker is not None:
      accept, score = tracker.should_accept(constraint_report)
      if not accept:
        return {
            "ok": True,
            "written": False,
            "kept_best": True,
            "score": list(score),
            "best_score": list(tracker.best_score or ()),
            "message": (
                "Candidate is structurally valid, but has more/worse"
                " engineering violations than the previous best candidate;"
                " kept previous best deliverable."
            ),
            "report": report,
            "constraints": constraint_report,
        }
      tracker.record(ifc_text, constraint_report, score)

    os.replace(tmp_p, out_p)
    report["file"] = str(out_p)
    out = {"ok": True, "written": True, "report": report}
    if constraint_report is not None:
      out["constraints"] = constraint_report
    return out
  finally:
    if tmp_p.exists():
      tmp_p.unlink()
