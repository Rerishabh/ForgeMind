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

"""Pure-Python pre-serialization engineering constraint checker."""

from __future__ import annotations

import math
import re
from typing import Any

EPS = 1e-9
TOL = 1e-6

OCCUPIED_TYPES = {"data_hall", "substation", "cooling_plant", "office", "warehouse"}
HAZARD_TYPES = {"generator_yard", "fuel_storage"}
ACCESS_REQUIRED_TYPES = OCCUPIED_TYPES | HAZARD_TYPES
NON_IMPERVIOUS_TYPES = {"berm", "stormwater_retention"}
SCREEN_EXCLUDED_TYPES = {"stormwater_retention"}


# ---------- Pure-Python 2D/3D Geometry ----------

def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
  return math.hypot(a[0] - b[0], a[1] - b[1])


def poly_area(poly: list[tuple[float, float]]) -> float:
  if len(poly) < 3:
    return 0.0
  a = 0.0
  for i in range(len(poly)):
    x1, y1 = poly[i]
    x2, y2 = poly[(i + 1) % len(poly)]
    a += x1 * y2 - x2 * y1
  return abs(a) * 0.5


def centroid(poly: list[tuple[float, float]]) -> tuple[float, float]:
  a2 = 0.0
  cx = cy = 0.0
  for i in range(len(poly)):
    x1, y1 = poly[i]
    x2, y2 = poly[(i + 1) % len(poly)]
    w = x1 * y2 - x2 * y1
    a2 += w
    cx += (x1 + x2) * w
    cy += (y1 + y2) * w
  if abs(a2) < EPS:
    return (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
  return (cx / (3.0 * a2), cy / (3.0 * a2))


def seg_point_dist(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
  abx, aby = b[0] - a[0], b[1] - a[1]
  apx, apy = p[0] - a[0], p[1] - a[1]
  denom = abx * abx + aby * aby
  if denom < EPS:
    return _dist(p, a)
  t = max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
  return math.hypot(p[0] - (a[0] + t * abx), p[1] - (a[1] + t * aby))


def segs_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
    *,
    closed: bool = True,
) -> bool:
  d1 = _cross(c, d, a)
  d2 = _cross(c, d, b)
  d3 = _cross(a, b, c)
  d4 = _cross(a, b, d)
  if ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and (
      (d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)
  ):
    return True
  if not closed:
    return False

  def on_seg(p: tuple[float, float], u: tuple[float, float], v: tuple[float, float]) -> bool:
    return (
        abs(_cross(u, v, p)) <= EPS
        and min(u[0], v[0]) - EPS <= p[0] <= max(u[0], v[0]) + EPS
        and min(u[1], v[1]) - EPS <= p[1] <= max(u[1], v[1]) + EPS
    )

  return on_seg(a, c, d) or on_seg(b, c, d) or on_seg(c, a, b) or on_seg(d, a, b)


def seg_seg_dist(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> float:
  if segs_intersect(a, b, c, d, closed=True):
    return 0.0
  return min(
      seg_point_dist(a, c, d),
      seg_point_dist(b, c, d),
      seg_point_dist(c, a, b),
      seg_point_dist(d, a, b),
  )


def point_in_poly(p: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
  n = len(poly)
  for i in range(n):
    if seg_point_dist(p, poly[i], poly[(i + 1) % n]) <= 1e-7:
      return True
  inside = False
  x, y = p
  j = n - 1
  for i in range(n):
    xi, yi = poly[i]
    xj, yj = poly[j]
    if (yi > y) != (yj > y):
      x_int = (xj - xi) * (y - yi) / (yj - yi) + xi
      if x < x_int:
        inside = not inside
    j = i
  return inside


def polys_overlap(p1: list[tuple[float, float]], p2: list[tuple[float, float]]) -> bool:
  for i in range(len(p1)):
    a, b = p1[i], p1[(i + 1) % len(p1)]
    for j in range(len(p2)):
      if segs_intersect(a, b, p2[j], p2[(j + 1) % len(p2)], closed=True):
        return True
  return point_in_poly(p1[0], p2) or point_in_poly(p2[0], p1)


def poly_poly_dist(p1: list[tuple[float, float]], p2: list[tuple[float, float]]) -> float:
  if polys_overlap(p1, p2):
    return 0.0
  best = math.inf
  for i in range(len(p1)):
    a, b = p1[i], p1[(i + 1) % len(p1)]
    for j in range(len(p2)):
      best = min(best, seg_seg_dist(a, b, p2[j], p2[(j + 1) % len(p2)]))
  return best


def polyline_length(line: list[tuple[float, float]]) -> float:
  return sum(_dist(line[i], line[i + 1]) for i in range(len(line) - 1))


def polyline_point_dist(line: list[tuple[float, float]], p: tuple[float, float]) -> float:
  return min(seg_point_dist(p, line[i], line[i + 1]) for i in range(len(line) - 1))


def polyline_poly_dist(
    line: list[tuple[float, float]], poly: list[tuple[float, float]]
) -> float:
  best = math.inf
  for i in range(len(line) - 1):
    a, b = line[i], line[i + 1]
    if point_in_poly(a, poly) or point_in_poly(b, poly):
      return 0.0
    for j in range(len(poly)):
      best = min(best, seg_seg_dist(a, b, poly[j], poly[(j + 1) % len(poly)]))
  return best


def polylines_touch(
    l1: list[tuple[float, float]], l2: list[tuple[float, float]], tol: float
) -> bool:
  for i in range(len(l1) - 1):
    for j in range(len(l2) - 1):
      if seg_seg_dist(l1[i], l1[i + 1], l2[j], l2[j + 1]) <= tol + TOL:
        return True
  return False


def connected_components(items: list[Any], touch_fn: Any) -> list[list[int]]:
  parent = list(range(len(items)))

  def find(x: int) -> int:
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  for i in range(len(items)):
    for j in range(i + 1, len(items)):
      if touch_fn(items[i], items[j]):
        ri, rj = find(i), find(j)
        if ri != rj:
          parent[ri] = rj

  groups: dict[int, list[int]] = {}
  for i in range(len(items)):
    groups.setdefault(find(i), []).append(i)
  return list(groups.values())


def seg_poly_cross_intervals(
    a: tuple[float, float], b: tuple[float, float], poly: list[tuple[float, float]]
) -> list[tuple[float, float]]:
  ax, ay = a
  rx, ry = b[0] - ax, b[1] - ay
  ts = {0.0, 1.0}
  n = len(poly)
  for i in range(n):
    p, q = poly[i], poly[(i + 1) % n]
    sx, sy = q[0] - p[0], q[1] - p[1]
    den = rx * sy - ry * sx
    if abs(den) < 1e-12:
      continue
    t = ((p[0] - ax) * sy - (p[1] - ay) * sx) / den
    u = ((p[0] - ax) * ry - (p[1] - ay) * rx) / den
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
      ts.add(min(1.0, max(0.0, t)))
  sorted_ts = sorted(ts)
  out: list[tuple[float, float]] = []
  for t0, t1 in zip(sorted_ts, sorted_ts[1:]):
    if t1 - t0 < 1e-12:
      continue
    tm = (t0 + t1) / 2.0
    if point_in_poly((ax + rx * tm, ay + ry * tm), poly):
      out.append((t0, t1))
  return out


def sightline_blocked_3d(
    src: tuple[float, float],
    src_z: float,
    dst: tuple[float, float],
    dst_z: float,
    obstacles: list[list[tuple[float, float]]],
    heights: list[float],
    exclude: set[int] | None = None,
) -> bool:
  excl = exclude or set()
  for i, poly in enumerate(obstacles):
    if i in excl:
      continue
    for t0, t1 in seg_poly_cross_intervals(src, dst, poly):
      z0 = src_z + (dst_z - src_z) * t0
      z1 = src_z + (dst_z - src_z) * t1
      if min(z0, z1) <= heights[i] + 1e-9:
        return True
  return False


def poly_to_boundary_min_dist(
    inner: list[tuple[float, float]], outer: list[tuple[float, float]]
) -> float:
  best = math.inf
  for i in range(len(inner)):
    a, b = inner[i], inner[(i + 1) % len(inner)]
    for j in range(len(outer)):
      best = min(best, seg_seg_dist(a, b, outer[j], outer[(j + 1) % len(outer)]))
  return best


def polyline_crosses_interior(
    line: list[tuple[float, float]], poly: list[tuple[float, float]]
) -> bool:
  for i in range(len(line) - 1):
    if seg_poly_cross_intervals(line[i], line[i + 1], poly):
      return True
  return False


# ---------- Brief Threshold Parsing ----------

def _match_float(pattern: str, text: str) -> float | None:
  m = re.search(pattern, text, re.I | re.S)
  if not m:
    return None
  try:
    return float(m.group(1).replace(",", ""))
  except ValueError:
    return None


def parse_brief_thresholds(brief: str) -> dict[str, float | None]:
  """Extracts engineering thresholds from `brief_document` without hardcoding defaults."""
  if not brief:
    return {}
  height_matches = [
      float(m)
      for m in re.findall(
          r"exceed\s+(\d+(?:\.\d+)?)\s*m\s+in\s+height\s+above\s+grade",
          brief,
          re.I,
      )
  ]
  f2f_m = re.search(
      r"floor-to-floor\s+height[^.]*?between\s+(\d+(?:\.\d+)?)\s*m\s+and\s+(\d+(?:\.\d+)?)\s*m",
      brief,
      re.I | re.S,
  )
  return {
      "setback_m": _match_float(
          r"set\s+back\s+not\s+less\s+than\s+(\d+(?:\.\d+)?)\s*m", brief
      )
      or _match_float(
          r"at\s+least\s+(\d+(?:\.\d+)?)\s*m\s+from\s+every\s+property\s+line", brief
      ),
      "coverage_max_frac": (
          (cv / 100.0)
          if (
              cv := (
                  _match_float(
                      r"shall\s+not\s+exceed\s+(\d+(?:\.\d+)?)\s*percent\s+of\s+the\s+gross\s+lot\s+area",
                      brief,
                  )
                  or _match_float(
                      r"coverage\s+shall\s+not\s+exceed\s+(\d+(?:\.\d+)?)\s*%", brief
                  )
              )
          )
          is not None
          else None
      ),
      "height_max_m": min(height_matches) if height_matches else None,
      "f2f_min_m": float(f2f_m.group(1)) if f2f_m else None,
      "f2f_max_m": float(f2f_m.group(2)) if f2f_m else None,
      "fire_separation_m": _match_float(
          r"Class\s+H-1[^:\n]*:\s*(\d+(?:\.\d+)?)\s*m", brief
      )
      or _match_float(
          r"no\s+closer\s+than\s+(\d+(?:\.\d+)?)\s*m\s+to\s+any\s+occupied", brief
      ),
      "retention_kappa": (
          (v / 100.0)
          if (
              v := (
                  _match_float(
                      r"not\s+less\s+than\s+(\d+(?:\.\d+)?)\s*percent\s+of\s+the\s+total\s+impervious",
                      brief,
                  )
                  or _match_float(
                      r"(\d+(?:\.\d+)?)\s*%\s+of\s+total\s+impervious", brief
                  )
              )
          )
          is not None
          else None
      ),
      "road_access_m": _match_float(
          r"within\s+(\d+(?:\.\d+)?)\s*m\s+of\s+a\s+conforming\s+access\s+road", brief
      )
      or _match_float(
          r"within\s+(\d+(?:\.\d+)?)\s*m\s+of\s+an\s+on-site\s+access\s+road", brief
      ),
      "join_tol_m": _match_float(
          r"within\s+(\d+(?:\.\d+)?)\s*m\s+of\s+one\s+another", brief
      ),
      "mv_attach_tol_m": _match_float(
          r"Utility\s+connections\s+shall\s+be\s+drawn\s+to\s+within\s+(\d+(?:\.\d+)?)\s*m",
          brief,
      ),
      "gate_tol_m": _match_float(
          r"site\s+entrance\s+shall\s+be\s+drawn\s+to\s+within\s+(\d+(?:\.\d+)?)\s*m",
          brief,
      ),
      "noise_limit_db": _match_float(
          r"not\s+exceed\s+(\d+(?:\.\d+)?)\s*dB\(A\)", brief
      ),
      "eye_height_m": _match_float(r"eye\s+height\s+(\d+(?:\.\d+)?)\s*m", brief),
      "objective_cap": _match_float(
          r"weighted\s+utility\s+quantity[^.]*?shall\s+not\s+exceed\s+(\d+(?:\.\d+)?)\b",
          brief,
      ),
      "phase1_objective_cap": _match_float(
          r"Phase\s+1\s+utility\s+quantities(?:[^.]|\.(?=\d))*?\bshall\s+not\s+exceed\s+(\d+(?:\.\d+)?)\b",
          brief,
      ),
  }


# ---------- Plan Normalization ----------

def _building_footprint(b: dict[str, Any]) -> list[tuple[float, float]] | None:
  if "footprint" in b and isinstance(b["footprint"], list):
    pts = [(float(p[0]), float(p[1])) for p in b["footprint"]]
    if len(pts) >= 2 and pts[0] == pts[-1]:
      pts = pts[:-1]
    return pts if len(pts) >= 3 else None
  if all(k in b for k in ("x", "y", "width", "height")):
    x, y, w, h = float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])
    if w > 0 and h > 0:
      return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
  return None


def _normalize_buildings(
    plan: dict[str, Any], program_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
  out: list[dict[str, Any]] = []
  for b in plan.get("buildings") or []:
    bid = str(b.get("id") or "")
    prog = program_by_id.get(bid, {})
    btype = str(b.get("type") or prog.get("type") or "")
    phase = int(b["phase"] if "phase" in b else prog.get("phase", 1))
    height_m = float(b.get("height_m", 0.0 if btype == "stormwater_retention" else 5.0))
    fp = _building_footprint(b)
    if fp is None:
      continue
    raw_st = b.get("storeys")
    if isinstance(raw_st, list):
      n_storeys = max(1, len(raw_st))
    elif isinstance(raw_st, int) and not isinstance(raw_st, bool):
      n_storeys = max(1, raw_st)
    else:
      n_storeys = 1
    out.append({
        "id": bid,
        "type": btype,
        "phase": phase,
        "height_m": height_m,
        "storeys": n_storeys,
        "footprint": fp,
        "area": poly_area(fp),
    })
  return out


def _normalize_networks(plan: dict[str, Any]) -> list[dict[str, Any]]:
  out: list[dict[str, Any]] = []
  for n in plan.get("networks") or []:
    if not isinstance(n, dict):
      continue
    raw = n.get("geom") or []
    if len(raw) < 2:
      continue
    geom = [(float(p[0]), float(p[1])) for p in raw]
    out.append({
        "id": str(n.get("id") or ""),
        "type": str(n.get("type") or ""),
        "phase": int(n.get("phase", 1)),
        "width_m": float(n.get("width_m") or 0.0),
        "geom": geom,
        "length": polyline_length(geom),
    })
  return out


def _make_result(
    cid: str,
    status: str,
    *,
    measured: Any = None,
    threshold: Any = None,
    margin: float | None = None,
    entities: list[str] | None = None,
    message: str = "",
    recommendations: list[str] | None = None,
) -> dict[str, Any]:
  return {
      "id": cid,
      "status": status,
      "measured": measured,
      "threshold": threshold,
      "margin": margin,
      "entities": entities or [],
      "message": message,
      "recommendations": recommendations or [],
  }


# ---------- Individual Constraint Checks ----------

def _check_c1(
    buildings: list[dict[str, Any]], site: dict[str, Any], thresh: dict[str, Any]
) -> dict[str, Any]:
  req = thresh.get("setback_m")
  raw_parcel = site.get("parcel") or []
  if req is None or len(raw_parcel) < 3:
    return _make_result("c1", "UNVERIFIED", message="Setback threshold or parcel geometry missing")
  parcel = [(float(p[0]), float(p[1])) for p in raw_parcel]
  viol: list[str] = []
  recs: list[str] = []
  min_d = math.inf
  for b in buildings:
    if b["type"] in NON_IMPERVIOUS_TYPES:
      continue
    inside = all(point_in_poly(v, parcel) for v in b["footprint"])
    d = poly_to_boundary_min_dist(b["footprint"], parcel) if inside else 0.0
    min_d = min(min_d, d)
    if not inside or d + TOL < req:
      viol.append(b["id"])
      recs.append(f"Move {b['id']} >= {req:.1f} m inside all parcel lot lines (current {d:.2f} m).")
  if viol:
    return _make_result(
        "c1", "FAIL", measured=round(min_d, 2) if min_d != math.inf else 0.0,
        threshold=req, margin=round(min_d - req, 2) if min_d != math.inf else -req,
        entities=viol, message=f"Setback < {req} m for: {', '.join(viol)}", recommendations=recs,
    )
  return _make_result(
      "c1", "PASS", measured=round(min_d, 2) if min_d != math.inf else req,
      threshold=req, margin=round(min_d - req, 2) if min_d != math.inf else 0.0,
      message=f"All non-exempt buildings satisfy {req} m setback",
  )


def _check_c2(
    buildings: list[dict[str, Any]], site: dict[str, Any], thresh: dict[str, Any]
) -> dict[str, Any]:
  cap = thresh.get("coverage_max_frac")
  raw_parcel = site.get("parcel") or []
  if cap is None or len(raw_parcel) < 3:
    return _make_result("c2", "UNVERIFIED", message="Coverage limit or parcel geometry missing")
  parcel = [(float(p[0]), float(p[1])) for p in raw_parcel]
  parcel_a = poly_area(parcel)
  if parcel_a <= 0:
    return _make_result("c2", "UNVERIFIED", message="Parcel area is zero")
  built = sum(b["area"] for b in buildings if b["type"] not in NON_IMPERVIOUS_TYPES)
  frac = built / parcel_a
  if frac > cap + TOL:
    return _make_result(
        "c2", "FAIL", measured=round(frac, 4), threshold=cap, margin=round(cap - frac, 4),
        entities=["site"],
        message=f"Building coverage {frac*100:.2f}% > max {cap*100:.2f}%",
        recommendations=[f"Reduce non-exempt building footprint area below {cap * parcel_a:.1f} m^2."],
    )
  return _make_result(
      "c2", "PASS", measured=round(frac, 4), threshold=cap, margin=round(cap - frac, 4),
      message=f"Building coverage {frac*100:.2f}% <= {cap*100:.2f}%",
  )


def _check_c6(
    networks: list[dict[str, Any]], site: dict[str, Any], thresh: dict[str, Any]
) -> dict[str, Any]:
  gate_tol = thresh.get("gate_tol_m")
  raw_parcel = site.get("parcel") or []
  if gate_tol is None or len(raw_parcel) < 3:
    return _make_result("c6", "UNVERIFIED", message="Gate tolerance or parcel geometry missing")
  frontage_idx = (site.get("frontage_edge") or [0])[0]
  fa = (float(raw_parcel[frontage_idx][0]), float(raw_parcel[frontage_idx][1]))
  fb = (float(raw_parcel[(frontage_idx + 1) % len(raw_parcel)][0]), float(raw_parcel[(frontage_idx + 1) % len(raw_parcel)][1]))
  roads = [n for n in networks if n["type"] == "road"]
  if not roads:
    return _make_result("c6", "FAIL", threshold=gate_tol, entities=["roads"], message="No road network to connect to frontage")
  min_d = min(seg_point_dist(v, fa, fb) for r in roads for v in r["geom"])
  if min_d > gate_tol + TOL:
    return _make_result(
        "c6", "FAIL", measured=round(min_d, 2), threshold=gate_tol, margin=round(gate_tol - min_d, 2),
        entities=["GATE"], message=f"Nearest road vertex to frontage is {min_d:.2f} m > {gate_tol} m",
        recommendations=[f"Place a road entrance vertex within {gate_tol} m of frontage edge {fa}->{fb}."],
    )
  return _make_result(
      "c6", "PASS", measured=round(min_d, 2), threshold=gate_tol, margin=round(gate_tol - min_d, 2),
      message=f"Road entrance within {min_d:.2f} m <= {gate_tol} m of designated frontage",
  )


def _check_c12(
    buildings: list[dict[str, Any]], networks: list[dict[str, Any]]
) -> dict[str, Any]:
  viol: list[str] = []
  recs: list[str] = []
  for n in networks:
    if n["type"] != "mv_power":
      continue
    for b in buildings:
      if b["phase"] == n["phase"]:
        continue
      if polyline_crosses_interior(n["geom"], b["footprint"]):
        viol.append(f"{n['id']}~{b['id']}")
        recs.append(f"Reroute phase-{n['phase']} MV line {n['id']} around phase-{b['phase']} building {b['id']}.")
  if viol:
    return _make_result(
        "c12", "FAIL", entities=viol,
        message=f"MV lines cross different-phase building pads: {', '.join(viol)}",
        recommendations=recs,
    )
  return _make_result("c12", "PASS", message="No MV lines cross different-phase building pads")


def _check_c15(
    buildings: list[dict[str, Any]], program_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
  req_by_id = {bid: p["min_gfa_m2"] for bid, p in program_by_id.items() if p.get("min_gfa_m2") is not None}
  if not req_by_id:
    return _make_result("c15", "UNVERIFIED", message="No min_gfa_m2 requirements in program")
  viol: list[str] = []
  recs: list[str] = []
  min_margin = math.inf
  for b in buildings:
    need = req_by_id.get(b["id"])
    if need is None:
      continue
    gfa = b["area"] * max(1, b["storeys"])
    margin = gfa - float(need)
    min_margin = min(min_margin, margin)
    if gfa + TOL < float(need):
      viol.append(b["id"])
      recs.append(f"Increase {b['id']} footprint/storeys so GFA >= {need} m^2 (current {gfa:.1f} m^2).")
  if viol:
    return _make_result(
        "c15", "FAIL", margin=round(min_margin, 2) if min_margin != math.inf else None,
        entities=viol, message=f"GFA below minimum for: {', '.join(viol)}", recommendations=recs,
    )
  return _make_result(
      "c15", "PASS", margin=round(min_margin, 2) if min_margin != math.inf else 0.0,
      message="All storeyed buildings satisfy minimum GFA",
  )


def _check_c16(buildings: list[dict[str, Any]], thresh: dict[str, Any]) -> dict[str, Any]:
  hmax = thresh.get("height_max_m")
  if hmax is None:
    return _make_result("c16", "UNVERIFIED", message="Maximum height threshold missing in brief_document")
  viol: list[str] = []
  recs: list[str] = []
  max_h = 0.0
  for b in buildings:
    if b["type"] in NON_IMPERVIOUS_TYPES:
      continue
    max_h = max(max_h, b["height_m"])
    if b["height_m"] > hmax + TOL:
      viol.append(b["id"])
      recs.append(f"Reduce {b['id']} height from {b['height_m']:.2f} m to <= {hmax:.1f} m.")
  if viol:
    return _make_result(
        "c16", "FAIL", measured=round(max_h, 2), threshold=hmax, margin=round(hmax - max_h, 2),
        entities=viol, message=f"Height exceeds {hmax} m for: {', '.join(viol)}", recommendations=recs,
    )
  return _make_result(
      "c16", "PASS", measured=round(max_h, 2), threshold=hmax, margin=round(hmax - max_h, 2),
      message=f"All non-exempt buildings <= {hmax} m",
  )


def _check_c17(
    buildings: list[dict[str, Any]],
    program_by_id: dict[str, dict[str, Any]],
    thresh: dict[str, Any],
) -> dict[str, Any]:
  fmin, fmax = thresh.get("f2f_min_m"), thresh.get("f2f_max_m")
  if fmin is None or fmax is None:
    return _make_result("c17", "UNVERIFIED", message="Floor-to-floor height range missing in brief_document")
  storeyed_ids = {bid for bid, p in program_by_id.items() if p.get("min_gfa_m2") is not None}
  viol: list[str] = []
  recs: list[str] = []
  for b in buildings:
    if b["id"] not in storeyed_ids:
      continue
    f2f = b["height_m"] / max(1, b["storeys"])
    if not (fmin - TOL <= f2f <= fmax + TOL):
      viol.append(b["id"])
      recs.append(f"Adjust {b['id']} height/storeys so floor-to-floor ({f2f:.2f} m) is in [{fmin}, {fmax}] m.")
  if viol:
    return _make_result(
        "c17", "FAIL", threshold=[fmin, fmax], entities=viol,
        message=f"Floor-to-floor height outside [{fmin}, {fmax}] m for: {', '.join(viol)}", recommendations=recs,
    )
  return _make_result("c17", "PASS", threshold=[fmin, fmax], message=f"All storeyed floor-to-floor heights in [{fmin}, {fmax}] m")


def _check_c3(buildings: list[dict[str, Any]], thresh: dict[str, Any]) -> dict[str, Any]:
  req = thresh.get("fire_separation_m")
  if req is None:
    return _make_result("c3", "UNVERIFIED", message="Fire separation threshold missing in brief_document")
  haz = [b for b in buildings if b["type"] in HAZARD_TYPES]
  occ = [b for b in buildings if b["type"] in OCCUPIED_TYPES]
  if not haz or not occ:
    return _make_result("c3", "PASS", measured=None, threshold=req, message="No hazard/occupied pairs in scope")
  min_d = math.inf
  viol: list[str] = []
  recs: list[str] = []
  for h in haz:
    for o in occ:
      d = poly_poly_dist(h["footprint"], o["footprint"])
      min_d = min(min_d, d)
      if d + TOL < req:
        pair = f"{h['id']}~{o['id']}"
        viol.append(pair)
        recs.append(f"Increase polygon separation between {h['id']} and {o['id']} from {d:.2f} m to >= {req:.1f} m.")
  if viol:
    return _make_result(
        "c3", "FAIL", measured=round(min_d, 2), threshold=req, margin=round(min_d - req, 2),
        entities=viol, message=f"Fire separation below {req} m: {', '.join(viol)}", recommendations=recs,
    )
  return _make_result(
      "c3", "PASS", measured=round(min_d, 2), threshold=req, margin=round(min_d - req, 2),
      message=f"All hazard/occupied pairs >= {req} m (min {min_d:.2f} m)",
  )


def _check_c4(
    buildings: list[dict[str, Any]], networks: list[dict[str, Any]], thresh: dict[str, Any]
) -> dict[str, Any]:
  kappa = thresh.get("retention_kappa")
  if kappa is None:
    return _make_result("c4", "UNVERIFIED", message="Retention fraction missing in brief_document")
  imperv_bldg = sum(b["area"] for b in buildings if b["type"] not in NON_IMPERVIOUS_TYPES)
  imperv_road = sum(n["length"] * n["width_m"] for n in networks if n["type"] == "road")
  imperv = imperv_bldg + imperv_road
  need = kappa * imperv
  actual = sum(b["area"] for b in buildings if b["type"] == "stormwater_retention")
  margin = actual - need
  if actual + TOL < need:
    return _make_result(
        "c4", "FAIL", measured=round(actual, 2), threshold=round(need, 2), margin=round(margin, 2),
        entities=["RET"],
        message=f"Retention {actual:.1f} m^2 < required {need:.1f} m^2 ({kappa*100:.1f}% of {imperv:.1f} m^2)",
        recommendations=[f"Increase stormwater_retention area by at least {need - actual:.1f} m^2 (to >= {need:.1f} m^2)."],
    )
  return _make_result(
      "c4", "PASS", measured=round(actual, 2), threshold=round(need, 2), margin=round(margin, 2),
      message=f"Retention {actual:.1f} m^2 >= required {need:.1f} m^2",
  )


def _check_c5(
    buildings: list[dict[str, Any]],
    networks: list[dict[str, Any]],
    site: dict[str, Any],
    thresh: dict[str, Any],
) -> dict[str, Any]:
  access_m = thresh.get("road_access_m")
  join_tol = thresh.get("join_tol_m")
  gate_tol = thresh.get("gate_tol_m")
  if access_m is None or join_tol is None or gate_tol is None:
    return _make_result("c5", "UNVERIFIED", message="Road access/join/gate tolerance missing in brief_document")
  parcel = site.get("parcel") or []
  frontage_idx = (site.get("frontage_edge") or [0])[0]
  if len(parcel) < 3:
    return _make_result("c5", "UNVERIFIED", message="Parcel geometry missing in agent_view.json")
  fa = (float(parcel[frontage_idx][0]), float(parcel[frontage_idx][1]))
  fb = (float(parcel[(frontage_idx + 1) % len(parcel)][0]), float(parcel[(frontage_idx + 1) % len(parcel)][1]))

  roads = [n for n in networks if n["type"] == "road"]
  if not roads:
    return _make_result(
        "c5", "FAIL", threshold=access_m, entities=["roads"],
        message="No road network defined", recommendations=["Add a connected road network starting at the south frontage gate."],
    )

  comps = connected_components(roads, lambda a, b: polylines_touch(a["geom"], b["geom"], join_tol))
  gate_comps = [
      c for c in comps
      if any(seg_point_dist(v, fa, fb) <= gate_tol + TOL for idx in c for v in roads[idx]["geom"])
  ]
  if not gate_comps:
    return _make_result(
        "c5", "FAIL", threshold=gate_tol, entities=[r["id"] for r in roads],
        message="No road network connects to designated frontage GATE",
        recommendations=[f"Connect a road vertex within {gate_tol} m of frontage edge {fa}->{fb}."],
    )

  gate_indices = {idx for c in gate_comps for idx in c}
  disconnected = [roads[i]["id"] for i in range(len(roads)) if i not in gate_indices]
  inaccessible: list[str] = []
  max_d = 0.0
  for b in buildings:
    if b["type"] not in ACCESS_REQUIRED_TYPES:
      continue
    d = min(polyline_poly_dist(roads[i]["geom"], b["footprint"]) for i in gate_indices)
    max_d = max(max_d, d)
    if d > access_m + TOL:
      inaccessible.append(b["id"])

  if disconnected or inaccessible:
    recs = []
    if disconnected:
      recs.append(f"Join disconnected road segments ({', '.join(disconnected)}) within {join_tol} m of the gate-connected network.")
    if inaccessible:
      recs.append(f"Extend the gate-connected road network to within {access_m} m of: {', '.join(inaccessible)}.")
    return _make_result(
        "c5", "FAIL", measured=round(max_d, 2), threshold=access_m, margin=round(access_m - max_d, 2),
        entities=disconnected + inaccessible,
        message=f"Road access failure (disconnected={disconnected}, inaccessible={inaccessible})",
        recommendations=recs,
    )
  return _make_result(
      "c5", "PASS", measured=round(max_d, 2), threshold=access_m, margin=round(access_m - max_d, 2),
      message=f"Gate-connected road reaches all required buildings (max dist {max_d:.2f} m <= {access_m} m)",
  )


def _check_c7(
    buildings: list[dict[str, Any]],
    networks: list[dict[str, Any]],
    graph: dict[str, Any],
    site: dict[str, Any],
    thresh: dict[str, Any],
) -> dict[str, Any]:
  join_tol = thresh.get("join_tol_m")
  attach_tol = thresh.get("mv_attach_tol_m")
  if join_tol is None or attach_tol is None:
    return _make_result("c7", "UNVERIFIED", message="MV join/attachment tolerance missing in brief_document")

  subs = [b for b in buildings if b["type"] == "substation"]
  halls = [b for b in buildings if b["type"] == "data_hall"]
  if not subs:
    return _make_result("c7", "FAIL", entities=["SUB"], message="Missing substation building")
  sub = subs[0]
  mv = [n for n in networks if n["type"] == "mv_power"]
  if not mv:
    return _make_result("c7", "FAIL", entities=["mv_power"], message="No mv_power networks defined")

  entries = [u for u in (site.get("utility_entries") or []) if u.get("kind") == "power"]
  entry_pt = (float(entries[0]["point"][0]), float(entries[0]["point"][1])) if entries else None

  def attaches_poly(n: dict[str, Any], poly: list[tuple[float, float]]) -> bool:
    return polyline_poly_dist(n["geom"], poly) <= attach_tol + TOL

  def attaches_pt(n: dict[str, Any], pt: tuple[float, float]) -> bool:
    return polyline_point_dist(n["geom"], pt) <= attach_tol + TOL

  def touch(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if polylines_touch(a["geom"], b["geom"], join_tol):
      return True
    return attaches_poly(a, sub["footprint"]) and attaches_poly(b, sub["footprint"])

  comps = connected_components(mv, touch)
  c_sub = next((c for c in comps if any(attaches_poly(mv[k], sub["footprint"]) for k in c)), None)
  if c_sub is None:
    return _make_result(
        "c7", "FAIL", entities=[sub["id"]],
        message=f"No mv_power line attaches within {attach_tol} m of {sub['id']}",
        recommendations=[f"Route an mv_power line to within {attach_tol} m of {sub['id']}."],
    )

  comp_ids = {mv[k]["id"] for k in c_sub}
  issues: list[str] = []
  recs: list[str] = []
  edges = graph.get("edges") or []

  if entry_pt is not None:
    if not any(attaches_pt(mv[k], entry_pt) for k in c_sub):
      issues.append("utility_entry_disconnected")
      recs.append(f"Route mv_power within {attach_tol} m of utility power entry {entry_pt}.")
    has_u_edge = any(
        isinstance(e, dict)
        and e.get("type") == "utility_feed"
        and sub["id"] in (e.get("u"), e.get("v"))
        and e.get("via") in comp_ids
        for e in edges
    )
    if not has_u_edge:
      issues.append("missing_utility_feed_edge")
      recs.append(f"Add graph edge type='utility_feed' connecting utility entry to {sub['id']} with via in {sorted(comp_ids)}.")

  for hall in halls:
    if not any(attaches_poly(mv[k], hall["footprint"]) for k in c_sub):
      issues.append(f"hall_disconnected:{hall['id']}")
      recs.append(f"Route mv_power within {attach_tol} m of {hall['id']} and join to {sub['id']}'s MV component.")
    has_p_edge = any(
        isinstance(e, dict)
        and e.get("type") == "power_feed"
        and {e.get("u"), e.get("v")} == {sub["id"], hall["id"]}
        and e.get("via") in comp_ids
        for e in edges
    )
    if not has_p_edge:
      issues.append(f"missing_power_feed_edge:{hall['id']}")
      recs.append(f"Add graph edge type='power_feed' between {sub['id']} and {hall['id']} with via in {sorted(comp_ids)}.")

  if issues:
    return _make_result(
        "c7", "FAIL", entities=issues, message="; ".join(issues), recommendations=recs,
    )
  return _make_result(
      "c7", "PASS", entities=sorted(comp_ids), message="MV polylines and graph edges (utility_feed, power_feed) connected",
  )


def _check_c10(
    buildings: list[dict[str, Any]], networks: list[dict[str, Any]], site: dict[str, Any]
) -> dict[str, Any]:
  exclusions = site.get("exclusions") or []
  if not exclusions:
    return _make_result("c10", "UNVERIFIED", message="No exclusions defined in agent_view.json")
  viol: list[str] = []
  recs: list[str] = []
  min_margin = math.inf
  for ex in exclusions:
    eid = str(ex.get("id") or "exclusion")
    poly = [(float(p[0]), float(p[1])) for p in (ex.get("polygon") or [])]
    buf = float(ex.get("buffer_m") or 0.0)
    if len(poly) < 3:
      continue
    for b in buildings:
      d = poly_poly_dist(b["footprint"], poly)
      margin = d - buf
      min_margin = min(min_margin, margin)
      if d + TOL < buf:
        viol.append(f"{b['id']}~{eid}")
        recs.append(f"Move {b['id']} outside {eid}'s {buf} m buffer (current {d:.2f} m; target >= {buf + 1.0:.1f} m).")
    if ex.get("blocks_roads"):
      for n in networks:
        if n["type"] == "road" and polyline_poly_dist(n["geom"], poly) == 0.0:
          viol.append(f"{n['id']}~{eid}")
          recs.append(f"Reroute road {n['id']} out of exclusion {eid}.")
  if viol:
    return _make_result(
        "c10", "FAIL", margin=round(min_margin, 2) if min_margin != math.inf else None,
        entities=viol, message=f"Exclusion/wetland violations: {', '.join(viol)}", recommendations=recs,
    )
  return _make_result(
      "c10", "PASS", margin=round(min_margin, 2) if min_margin != math.inf else None,
      message="All buildings and roads clear exclusion buffers",
  )


def _check_c8(
    buildings: list[dict[str, Any]],
    site: dict[str, Any],
    program_by_id: dict[str, dict[str, Any]],
    thresh: dict[str, Any],
) -> dict[str, Any]:
  limit = thresh.get("noise_limit_db")
  receptors = site.get("receptors") or []
  if limit is None or not receptors:
    return _make_result("c8", "UNVERIFIED", message="Noise limit or receptors missing")

  prog_lw = {
      p.get("type"): p.get("sound_power_db")
      for p in program_by_id.values()
      if p.get("sound_power_db") is not None
  }
  srcs = [(b, float(prog_lw[b["type"]])) for b in buildings if b["type"] in prog_lw]
  if not srcs:
    return _make_result("c8", "UNVERIFIED", message="No sound_power_db sources found in program")

  obstacles = [b["footprint"] for b in buildings]
  heights = [b["height_m"] for b in buildings]
  idx_of = {b["id"]: i for i, b in enumerate(buildings)}

  worst_db = -math.inf
  viol: list[str] = []
  recs: list[str] = []
  levels: dict[str, float] = {}
  for r in receptors:
    rid = str(r.get("id") or "R")
    rpt = (float(r["point"][0]), float(r["point"][1]))
    total_lin = 0.0
    for b, lw in srcs:
      spt = centroid(b["footprint"])
      sz = max(b["height_m"], 2.0)
      d = max(_dist(spt, rpt), 1.0)
      lp = lw - 20.0 * math.log10(d) - 11.0
      if sightline_blocked_3d(spt, sz, rpt, 1.5, obstacles, heights, exclude={idx_of[b["id"]]}):
        lp -= 10.0
      total_lin += 10.0 ** (lp / 10.0)
    total_db = 10.0 * math.log10(total_lin) if total_lin > 0 else -math.inf
    levels[rid] = round(total_db, 2)
    worst_db = max(worst_db, total_db)
    if total_db > limit + TOL:
      viol.append(rid)
      recs.append(f"Reduce noise at {rid} ({total_db:.2f} dB(A) > {limit:.2f} dB(A)) by increasing distance or placing a taller barrier.")

  if viol:
    return _make_result(
        "c8", "FAIL", measured=levels, threshold=limit, margin=round(limit - worst_db, 2),
        entities=viol, message=f"Noise exceeds {limit} dB(A) at {', '.join(viol)}", recommendations=recs,
    )
  return _make_result(
      "c8", "PASS", measured=levels, threshold=limit, margin=round(limit - worst_db, 2),
      message=f"All receptors <= {limit} dB(A) (max {worst_db:.2f} dB(A))",
  )


def _check_c9(
    buildings: list[dict[str, Any]], site: dict[str, Any], thresh: dict[str, Any]
) -> dict[str, Any]:
  eye_h = thresh.get("eye_height_m")
  receptors = [r for r in (site.get("receptors") or []) if r.get("kind") in ("residential_receptor", "viewpoint")]
  if eye_h is None or not receptors:
    return _make_result("c9", "UNVERIFIED", message="Screening eye height or receptors missing")

  haz = [b for b in buildings if b["type"] in HAZARD_TYPES]
  if not haz:
    return _make_result("c9", "PASS", message="No hazard yards in scope")

  screens = [b for b in buildings if b["type"] not in SCREEN_EXCLUDED_TYPES]
  viol: list[str] = []
  recs: list[str] = []
  for r in receptors:
    rid = str(r.get("id") or "R")
    rpt = (float(r["point"][0]), float(r["point"][1]))
    for b in haz:
      tgt = centroid(b["footprint"])
      tgt_z = max(b["height_m"], 2.0)
      obs = [sb["footprint"] for sb in screens if sb["id"] != b["id"]]
      hts = [sb["height_m"] for sb in screens if sb["id"] != b["id"]]
      if not sightline_blocked_3d(rpt, eye_h, tgt, tgt_z, obs, hts):
        viol.append(f"{rid}->{b['id']}")
        recs.append(f"Place a building or berm tall enough to intercept the 3D sightline from {rid} (z={eye_h} m) to {b['id']} (z={tgt_z} m).")
  if viol:
    return _make_result(
        "c9", "FAIL", entities=viol, message=f"Unscreened 3D sightlines: {', '.join(viol)}", recommendations=recs,
    )
  return _make_result("c9", "PASS", message="All hazard yards screened in 3D from all viewpoints")


def _objective_cost(networks: list[dict[str, Any]], weights: dict[str, float]) -> tuple[float, float, float]:
  mv_len = sum(n["length"] for n in networks if n["type"] == "mv_power")
  rd_len = sum(n["length"] for n in networks if n["type"] == "road")
  w_mv = float(weights.get("mv_cable_length", 1.0))
  w_rd = float(weights.get("road_length", 0.3))
  return mv_len * w_mv + rd_len * w_rd, mv_len, rd_len


def check_plan(plan: dict[str, Any], agent_view: dict[str, Any]) -> dict[str, Any]:
  """Validates a structured campus design plan against `agent_view.json`."""
  site = agent_view.get("site") or {}
  program = agent_view.get("program") or []
  program_by_id = {p["id"]: p for p in program if isinstance(p, dict) and p.get("id")}
  thresh = parse_brief_thresholds(agent_view.get("brief_document") or "")
  weights = ((agent_view.get("objective") or {}).get("weights")) or {"mv_cable_length": 1.0, "road_length": 0.3}

  buildings = _normalize_buildings(plan, program_by_id)
  networks = _normalize_networks(plan)
  graph = plan.get("graph") or {"nodes": [], "edges": []}

  results: dict[str, dict[str, Any]] = {
      "c1": _check_c1(buildings, site, thresh),
      "c2": _check_c2(buildings, site, thresh),
      "c3": _check_c3(buildings, thresh),
      "c4": _check_c4(buildings, networks, thresh),
      "c5": _check_c5(buildings, networks, site, thresh),
      "c6": _check_c6(networks, site, thresh),
      "c7": _check_c7(buildings, networks, graph, site, thresh),
      "c8": _check_c8(buildings, site, program_by_id, thresh),
      "c9": _check_c9(buildings, site, thresh),
      "c10": _check_c10(buildings, networks, site),
      "c12": _check_c12(buildings, networks),
      "c15": _check_c15(buildings, program_by_id),
      "c16": _check_c16(buildings, thresh),
      "c17": _check_c17(buildings, program_by_id, thresh),
  }

  # Phase 1 standalone (c11): independently evaluate Phase 1 buildings, networks, and graph
  p1_buildings = [b for b in buildings if b["phase"] == 1]
  p1_networks = [n for n in networks if n["phase"] == 1]
  p1_net_ids = {n["id"] for n in p1_networks}
  p1_graph = {
      "nodes": list(graph.get("nodes") or []),
      "edges": [e for e in (graph.get("edges") or []) if isinstance(e, dict) and e.get("via") in p1_net_ids],
  }
  p1_prog = {bid: p for bid, p in program_by_id.items() if p.get("phase", 1) == 1}
  p1_sub = {
      "c1": _check_c1(p1_buildings, site, thresh),
      "c2": _check_c2(p1_buildings, site, thresh),
      "c3": _check_c3(p1_buildings, thresh),
      "c4": _check_c4(p1_buildings, p1_networks, thresh),
      "c5": _check_c5(p1_buildings, p1_networks, site, thresh),
      "c6": _check_c6(p1_networks, site, thresh),
      "c7": _check_c7(p1_buildings, p1_networks, p1_graph, site, thresh),
      "c8": _check_c8(p1_buildings, site, p1_prog, thresh),
      "c9": _check_c9(p1_buildings, site, thresh),
      "c10": _check_c10(p1_buildings, p1_networks, site),
      "c12": _check_c12(p1_buildings, p1_networks),
      "c15": _check_c15(p1_buildings, p1_prog),
      "c16": _check_c16(p1_buildings, thresh),
      "c17": _check_c17(p1_buildings, p1_prog, thresh),
  }
  p1_fails = [f"{k}: {v['message']}" for k, v in p1_sub.items() if v["status"] == "FAIL"]
  p1_unv = [f"{k}: {v['message']}" for k, v in p1_sub.items() if v["status"] == "UNVERIFIED"]
  if p1_fails:
    results["c11"] = _make_result(
        "c11", "FAIL", entities=[k for k, v in p1_sub.items() if v["status"] == "FAIL"],
        message="Phase 1 standalone violations: " + "; ".join(p1_fails),
        recommendations=[r for v in p1_sub.values() for r in v.get("recommendations", [])],
    )
  elif p1_unv:
    results["c11"] = _make_result(
        "c11", "UNVERIFIED", message="Phase 1 standalone unverified: " + "; ".join(p1_unv),
    )
  else:
    results["c11"] = _make_result("c11", "PASS", message="Phase 1 independently satisfies all checks")

  # Objective caps (c13 full, c14 Phase 1)
  full_obj, full_mv, full_rd = _objective_cost(networks, weights)
  cap_full = thresh.get("objective_cap")
  if cap_full is None:
    results["c13"] = _make_result("c13", "UNVERIFIED", measured=round(full_obj, 2), message="Full objective cap missing in brief_document")
  elif full_obj > cap_full + TOL:
    results["c13"] = _make_result(
        "c13", "FAIL", measured=round(full_obj, 2), threshold=cap_full, margin=round(cap_full - full_obj, 2),
        message=f"Full objective {full_obj:.2f} (mv={full_mv:.1f}, road={full_rd:.1f}) > cap {cap_full}",
        recommendations=[f"Shorten MV/road lengths to bring weighted cost <= {cap_full} (reduce by {full_obj - cap_full:.1f})."],
    )
  else:
    results["c13"] = _make_result(
        "c13", "PASS", measured=round(full_obj, 2), threshold=cap_full, margin=round(cap_full - full_obj, 2),
        message=f"Full objective {full_obj:.2f} <= cap {cap_full}",
    )

  p1_obj, p1_mv, p1_rd = _objective_cost(p1_networks, weights)
  cap_p1 = thresh.get("phase1_objective_cap")
  if cap_p1 is None:
    results["c14"] = _make_result("c14", "UNVERIFIED", measured=round(p1_obj, 2), message="Phase 1 objective cap missing in brief_document")
  elif p1_obj > cap_p1 + TOL:
    results["c14"] = _make_result(
        "c14", "FAIL", measured=round(p1_obj, 2), threshold=cap_p1, margin=round(cap_p1 - p1_obj, 2),
        message=f"Phase 1 objective {p1_obj:.2f} (mv={p1_mv:.1f}, road={p1_rd:.1f}) > cap {cap_p1}",
        recommendations=[f"Shorten Phase 1 MV/road lengths to bring weighted cost <= {cap_p1} (reduce by {p1_obj - cap_p1:.1f})."],
    )
  else:
    results["c14"] = _make_result(
        "c14", "PASS", measured=round(p1_obj, 2), threshold=cap_p1, margin=round(cap_p1 - p1_obj, 2),
        message=f"Phase 1 objective {p1_obj:.2f} <= cap {cap_p1}",
    )

  statuses = [r["status"] for r in results.values()]
  if "FAIL" in statuses:
    overall = "FAIL"
  elif "UNVERIFIED" in statuses:
    overall = "UNVERIFIED"
  else:
    overall = "PASS"

  return {
      "overall_status": overall,
      "passed": overall == "PASS",
      "constraints": results,
      "summary": {
          "pass": statuses.count("PASS"),
          "fail": statuses.count("FAIL"),
          "unverified": statuses.count("UNVERIFIED"),
      },
  }
