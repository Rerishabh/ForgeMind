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

"""Pure-Python deterministic site-layout and routing optimizer."""

from __future__ import annotations

import copy
import heapq
import math
import time
from typing import Any

import ifc_generator
import site_constraint_checker as scc


def _rect_poly(x: float, y: float, w: float, h: float) -> list[tuple[float, float]]:
  return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _rect_valid(
    rect: list[tuple[float, float]],
    parcel: list[tuple[float, float]],
    setback: float,
    exclusions: list[dict[str, Any]],
    placed: list[dict[str, Any]],
    *,
    exempt_setback: bool = False,
    min_bldg_gap: float = 8.0,
    fire_sep: float = 28.0,
    btype: str = "",
    margin: float = 1.0,
) -> bool:
  if not all(scc.point_in_poly(v, parcel) for v in rect):
    return False
  if not exempt_setback and setback > 0:
    if scc.poly_to_boundary_min_dist(rect, parcel) + scc.TOL < setback:
      return False
  for ex in exclusions:
    poly = [(float(p[0]), float(p[1])) for p in (ex.get("polygon") or [])]
    if len(poly) < 3:
      continue
    buf = float(ex.get("buffer_m") or 0.0) + margin
    if scc.poly_poly_dist(rect, poly) + scc.TOL < buf:
      return False
  for ob in placed:
    d = scc.poly_poly_dist(rect, ob["footprint"])
    need = min_bldg_gap
    if (btype in scc.HAZARD_TYPES and ob["type"] in scc.OCCUPIED_TYPES) or (
        btype in scc.OCCUPIED_TYPES and ob["type"] in scc.HAZARD_TYPES
    ):
      need = max(need, fire_sep + margin)
    if d + scc.TOL < need:
      return False
  return True


def _astar_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    bbox: tuple[float, float, float, float],
    step: float,
    blocked_polys: list[tuple[list[tuple[float, float]], float]],
) -> list[list[float]]:
  """Fast 4-connected grid A* pathfinder avoiding buffered obstacle polygons."""
  xmin, ymin, xmax, ymax = bbox
  nx = max(2, int((xmax - xmin) / step) + 1)
  ny = max(2, int((ymax - ymin) / step) + 1)

  def to_grid(pt: tuple[float, float]) -> tuple[int, int]:
    ix = min(nx - 1, max(0, round((pt[0] - xmin) / step)))
    iy = min(ny - 1, max(0, round((pt[1] - ymin) / step)))
    return (ix, iy)

  def to_world(ix: int, iy: int) -> tuple[float, float]:
    return (round(xmin + ix * step, 2), round(ymin + iy * step, 2))

  def seg_blocked(p1: tuple[float, float], p2: tuple[float, float]) -> bool:
    for poly, _ in blocked_polys:
      if scc.polyline_poly_dist([p1, p2], poly) <= 0.25:
        return True
    return False

  def is_blocked_raw(ix: int, iy: int) -> bool:
    pt = to_world(ix, iy)
    for poly, buf in blocked_polys:
      if scc.point_in_poly(pt, poly) or scc.polyline_poly_dist([pt, pt], poly) < max(buf, 2.0):
        return True
    return False

  def snap_clear(pt: tuple[float, float]) -> tuple[int, int]:
    gx, gy = to_grid(pt)
    best = None
    best_d = math.inf
    for dx in (-1, 0, 1):
      for dy in (-1, 0, 1):
        ix, iy = gx + dx, gy + dy
        if 0 <= ix < nx and 0 <= iy < ny and not is_blocked_raw(ix, iy):
          wpt = to_world(ix, iy)
          if not seg_blocked(pt, wpt):
            d = math.hypot(pt[0] - wpt[0], pt[1] - wpt[1])
            if d < best_d:
              best_d = d
              best = (ix, iy)
    return best if best is not None else (gx, gy)

  sg = snap_clear(start)
  gg = snap_clear(goal)

  blocked_cache: dict[tuple[int, int], bool] = {}

  def is_blocked(ix: int, iy: int) -> bool:
    if (ix, iy) in (sg, gg):
      return False
    if (ix, iy) in blocked_cache:
      return blocked_cache[(ix, iy)]
    blk = is_blocked_raw(ix, iy)
    blocked_cache[(ix, iy)] = blk
    return blk

  pq: list[tuple[float, float, tuple[int, int]]] = []
  heapq.heappush(pq, (0.0, 0.0, sg))
  came_from: dict[tuple[int, int], tuple[int, int] | None] = {sg: None}
  cost_so_far: dict[tuple[int, int], float] = {sg: 0.0}
  neighbors = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)]

  found = False
  while pq:
    _, g_cur, cur = heapq.heappop(pq)
    if cur == gg:
      found = True
      break
    if g_cur > cost_so_far.get(cur, math.inf) + 1e-9:
      continue
    for dx, dy, w in neighbors:
      nxt = (cur[0] + dx, cur[1] + dy)
      if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny):
        continue
      if is_blocked(nxt[0], nxt[1]):
        continue
      if (cur == sg or nxt == gg) and seg_blocked(to_world(cur[0], cur[1]), to_world(nxt[0], nxt[1])):
        continue
      ng = g_cur + w * step
      if ng + 1e-9 < cost_so_far.get(nxt, math.inf):
        cost_so_far[nxt] = ng
        h = (abs(gg[0] - nxt[0]) + abs(gg[1] - nxt[1])) * step
        heapq.heappush(pq, (ng + h, ng, nxt))
        came_from[nxt] = cur

  if not found:
    return [[round(start[0], 2), round(start[1], 2)], [round(goal[0], 2), round(goal[1], 2)]]

  path_pts: list[tuple[float, float]] = []
  cur_node: tuple[int, int] | None = gg
  while cur_node is not None:
    path_pts.append(to_world(cur_node[0], cur_node[1]))
    cur_node = came_from[cur_node]
  path_pts.reverse()
  start_w = (round(start[0], 2), round(start[1], 2))
  goal_w = (round(goal[0], 2), round(goal[1], 2))
  if path_pts[0] != start_w:
    path_pts.insert(0, start_w)
  if path_pts[-1] != goal_w:
    path_pts.append(goal_w)

  simp: list[list[float]] = [[path_pts[0][0], path_pts[0][1]]]
  for i in range(1, len(path_pts) - 1):
    ax, ay = simp[-1]
    bx, by = path_pts[i]
    cx, cy = path_pts[i + 1]
    if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) > 1e-6 or seg_blocked((ax, ay), (cx, cy)):
      simp.append([bx, by])
  if path_pts[-1] != (simp[-1][0], simp[-1][1]):
    simp.append([path_pts[-1][0], path_pts[-1][1]])
  if len(simp) < 2:
    simp.append([round(goal[0], 2), round(goal[1], 2)])
  return simp


def _target_near_building(
    b: dict[str, Any],
    ref: tuple[float, float],
    offset: float = 3.0,
    all_buildings: list[dict[str, Any]] | None = None,
) -> tuple[float, float]:
  """Returns a point `offset` m outside `b`'s bounding box closest to `ref`."""
  xs = [p[0] for p in b["footprint"]]
  ys = [p[1] for p in b["footprint"]]
  xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
  cx = min(max(ref[0], xmin), xmax)
  cy = min(max(ref[1], ymin), ymax)
  candidates = [
      (xmin - offset, cy),
      (xmax + offset, cy),
      (cx, ymin - offset),
      (cx, ymax + offset),
  ]
  if all_buildings:
    clear = [
        c for c in candidates
        if not any(scc.polyline_poly_dist([c, c], ob["footprint"]) < 2.0 for ob in all_buildings)
    ]
    if clear:
      candidates = clear
  return min(candidates, key=lambda p: math.hypot(p[0] - ref[0], p[1] - ref[1]))


def _sample_polyline_points(
    geom: list[list[float]],
    step: float = 10.0,
) -> list[tuple[float, float]]:
  """Returns vertices and intermediate sampled points along a polyline."""
  pts: list[tuple[float, float]] = []
  for i, p in enumerate(geom):
    cur = (float(p[0]), float(p[1]))
    if i == 0:
      pts.append(cur)
      continue
    prev = (float(geom[i - 1][0]), float(geom[i - 1][1]))
    d = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
    if d > step:
      n_seg = max(2, int(math.ceil(d / step)))
      for k in range(1, n_seg):
        t = k / n_seg
        pts.append((
            round(prev[0] + t * (cur[0] - prev[0]), 2),
            round(prev[1] + t * (cur[1] - prev[1]), 2),
        ))
    pts.append(cur)
  return pts


def _route_networks(
    buildings: list[dict[str, Any]],
    agent_view: dict[str, Any],
    thresh: dict[str, float | None],
    margin: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  site = agent_view.get("site") or {}
  parcel = [(float(p[0]), float(p[1])) for p in (site.get("parcel") or [[0, 0], [100, 0], [100, 100], [0, 100]])]
  pxs, pys = [p[0] for p in parcel], [p[1] for p in parcel]
  bbox = (min(pxs), min(pys), max(pxs), max(pys))
  step = max(8.0, min(12.0, max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 30.0))

  exclusions = site.get("exclusions") or []
  road_blocks: list[tuple[list[tuple[float, float]], float]] = [
      (b["footprint"], margin) for b in buildings
  ]
  for ex in exclusions:
    if ex.get("blocks_roads"):
      poly = [(float(p[0]), float(p[1])) for p in (ex.get("polygon") or [])]
      if len(poly) >= 3:
        road_blocks.append((poly, margin))

  frontage_idx = (site.get("frontage_edge") or [0])[0]
  fa = parcel[frontage_idx]
  fb = parcel[(frontage_idx + 1) % len(parcel)]
  gate_pt = (round((fa[0] + fb[0]) / 2.0, 2), round((fa[1] + fb[1]) / 2.0, 2))

  networks: list[dict[str, Any]] = []
  edges: list[dict[str, Any]] = []
  nodes = ["GATE", "UTILITY"] + [b["id"] for b in buildings]

  # Phase 1 and Phase 2 roads: connect greedily to nearest point on existing road tree
  p1_targets = [b for b in buildings if b["phase"] == 1 and b["type"] in scc.ACCESS_REQUIRED_TYPES]
  p2_targets = [b for b in buildings if b["phase"] > 1 and b["type"] in scc.ACCESS_REQUIRED_TYPES]

  p1_tree: list[tuple[tuple[float, float], str]] = [(gate_pt, "GATE")]
  remaining_p1 = list(p1_targets)
  idx = 0
  while remaining_p1:
    idx += 1
    best_b = min(
        remaining_p1,
        key=lambda x: min(
            math.hypot(scc.centroid(x["footprint"])[0] - tp[0], scc.centroid(x["footprint"])[1] - tp[1])
            for tp, _ in p1_tree
        ),
    )
    remaining_p1.remove(best_b)
    bc = scc.centroid(best_b["footprint"])
    src_pt, src_node = min(p1_tree, key=lambda item: math.hypot(bc[0] - item[0][0], bc[1] - item[0][1]))
    tgt = _target_near_building(best_b, src_pt, offset=3.0, all_buildings=buildings)
    geom = _astar_route(src_pt, tgt, bbox, step, road_blocks)
    nid = f"ROAD_P1_{idx}"
    networks.append({"id": nid, "type": "road", "width_m": 6.0, "phase": 1, "geom": geom})
    edges.append({"u": src_node, "v": best_b["id"], "type": "vehicle_access", "via": nid})
    for pt in _sample_polyline_points(geom, step=step):
      p1_tree.append((pt, best_b["id"]))

  p2_tree = list(p1_tree)
  remaining_p2 = list(p2_targets)
  idx = 0
  while remaining_p2:
    idx += 1
    best_b = min(
        remaining_p2,
        key=lambda x: min(
            math.hypot(scc.centroid(x["footprint"])[0] - tp[0], scc.centroid(x["footprint"])[1] - tp[1])
            for tp, _ in p2_tree
        ),
    )
    remaining_p2.remove(best_b)
    bc = scc.centroid(best_b["footprint"])
    src_pt, src_node = min(p2_tree, key=lambda item: math.hypot(bc[0] - item[0][0], bc[1] - item[0][1]))
    tgt = _target_near_building(best_b, src_pt, offset=3.0, all_buildings=buildings)
    geom = _astar_route(src_pt, tgt, bbox, step, road_blocks)
    nid = f"ROAD_P2_{idx}"
    networks.append({"id": nid, "type": "road", "width_m": 6.0, "phase": 2, "geom": geom})
    edges.append({"u": best_b["id"], "v": src_node, "type": "vehicle_access", "via": nid})
    for pt in _sample_polyline_points(geom, step=step):
      p2_tree.append((pt, best_b["id"]))

  # MV routing (c7 + c12): connect to nearest point on existing MV tree
  subs = [b for b in buildings if b["type"] == "substation"]
  halls = [b for b in buildings if b["type"] == "data_hall"]
  entries = [u for u in (site.get("utility_entries") or []) if u.get("kind") == "power"]
  if subs:
    sub = subs[0]
    sub_c = scc.centroid(sub["footprint"])
    p2_blocks = [(b["footprint"], 1.0) for b in buildings if b["phase"] != 1]
    mv_tree: list[tuple[float, float]] = [
        _target_near_building(sub, sub_c, offset=1.0),
    ]
    # Include perimeter target points of SUB in mv_tree
    sxs = [p[0] for p in sub["footprint"]]
    sys_ = [p[1] for p in sub["footprint"]]
    mv_tree.extend([
        (min(sxs) - 1.0, sub_c[1]),
        (max(sxs) + 1.0, sub_c[1]),
        (sub_c[0], min(sys_) - 1.0),
        (sub_c[0], max(sys_) + 1.0),
    ])

    if entries:
      ep = (float(entries[0]["point"][0]), float(entries[0]["point"][1]))
      sub_pt = _target_near_building(sub, ep, offset=1.0)
      geom_u = _astar_route(ep, sub_pt, bbox, step, p2_blocks)
      networks.append({"id": "MV_U", "type": "mv_power", "width_m": 0.0, "phase": 1, "geom": geom_u})
      edges.append({"u": "UTILITY", "v": sub["id"], "type": "utility_feed", "via": "MV_U"})
      mv_tree.extend(_sample_polyline_points(geom_u, step=step))

    for h in sorted(halls, key=lambda x: (x["phase"], x["id"])):
      hc = scc.centroid(h["footprint"])
      sp = min(mv_tree, key=lambda pt: math.hypot(pt[0] - hc[0], pt[1] - hc[1]))
      hp = _target_near_building(h, sp, offset=1.0)
      blocks = p2_blocks if h["phase"] == 1 else [(b["footprint"], 1.0) for b in buildings if b["phase"] != h["phase"]]
      geom_h = _astar_route(sp, hp, bbox, step, blocks)
      nid = f"MV_{h['id']}"
      networks.append({"id": nid, "type": "mv_power", "width_m": 0.0, "phase": h["phase"], "geom": geom_h})
      edges.append({"u": sub["id"], "v": h["id"], "type": "power_feed", "via": nid})
      mv_tree.extend(_sample_polyline_points(geom_h, step=step))

  return networks, {"nodes": nodes, "edges": edges}


def _candidate_dims(prog: dict[str, Any], thresh: dict[str, float | None], est_imperv: float = 0.0) -> list[tuple[float, float, float, list[float] | None]]:
  """Returns `(width, height, height_m, storeys)` tuples for a program item."""
  btype = str(prog.get("type") or "")
  min_area = float(prog.get("min_area_m2") or 100.0)
  aspect_max = float(prog.get("aspect_max") or 2.5)
  min_gfa = prog.get("min_gfa_m2")

  if btype == "stormwater_retention":
    kappa = thresh.get("retention_kappa") or 0.12
    need = max(min_area, kappa * est_imperv * 1.15)
    s = math.ceil(math.sqrt(need))
    return [(s, s, 0.0, None), (round(s * 1.5, 1), math.ceil(need / (s * 1.5)), 0.0, None)]

  if btype == "berm":
    s = math.ceil(math.sqrt(min_area))
    return [(max(s, 30.0), max(12.0, math.ceil(min_area / max(s, 30.0))), 12.0, None)]

  fmin = thresh.get("f2f_min_m") or 3.2
  fmax = thresh.get("f2f_max_m") or 5.5
  hmax = thresh.get("height_max_m") or 13.8
  h_m = 5.0
  storeys: list[float] | None = None
  if min_gfa is not None:
    f2f = min(fmax, max(fmin, 4.5))
    n_st = 2 if f2f * 2 <= hmax + scc.TOL else 1
    h_m = round(f2f * n_st, 2)
    storeys = [round(i * f2f, 2) for i in range(n_st)]
    min_area = max(min_area, float(min_gfa) / n_st)

  w1 = math.ceil(math.sqrt(min_area * min(1.8, aspect_max)))
  h1 = math.ceil(min_area / w1)
  w2 = math.ceil(math.sqrt(min_area))
  h2 = math.ceil(min_area / w2)
  return [(w1, h1, h_m, storeys), (h1, w1, h_m, storeys), (w2, h2, h_m, storeys)]


def _build_candidate_plan(
    agent_view: dict[str, Any],
    thresh: dict[str, float | None],
    seed_idx: int,
    margin: float = 1.0,
) -> dict[str, Any] | None:
  site = agent_view.get("site") or {}
  parcel = [(float(p[0]), float(p[1])) for p in (site.get("parcel") or [])]
  if len(parcel) < 3:
    return None
  pxs, pys = [p[0] for p in parcel], [p[1] for p in parcel]
  xmin, xmax, ymin, ymax = min(pxs), max(pxs), min(pys), max(pys)
  exclusions = site.get("exclusions") or []
  receptors = site.get("receptors") or []
  setback = float(thresh.get("setback_m") or 0.0)
  fire_sep = float(thresh.get("fire_separation_m") or 28.0)

  program = list(agent_view.get("program") or [])
  # Order: generator_yard -> berm -> cooling_plant -> substation -> data_hall -> retention
  order_rank = {
      "generator_yard": 0, "berm": 1, "cooling_plant": 2,
      "substation": 3, "data_hall": 4, "stormwater_retention": 5,
  }
  ordered = sorted(program, key=lambda p: (order_rank.get(p.get("type", ""), 9), p.get("phase", 1), p.get("id", "")))

  step_x = max(10.0, (xmax - xmin) / 24.0)
  step_y = max(10.0, (ymax - ymin) / 24.0)
  grid_pts = [
      (round(xmin + ix * step_x, 1), round(ymin + iy * step_y, 1))
      for iy in range(int((ymax - ymin) / step_y) + 1)
      for ix in range(int((xmax - xmin) / step_x) + 1)
  ]

  placed: list[dict[str, Any]] = []
  est_imperv = sum(float(p.get("min_area_m2") or 0.0) for p in program if p.get("type") not in scc.NON_IMPERVIOUS_TYPES) + 5000.0

  for prog in ordered:
    bid = str(prog["id"])
    btype = str(prog.get("type") or "")
    phase = int(prog.get("phase", 1))
    exempt_sb = btype in scc.NON_IMPERVIOUS_TYPES
    dims_list = _candidate_dims(prog, thresh, est_imperv=est_imperv)
    if btype == "data_hall" and len(dims_list) > 1 and seed_idx > 0:
      d_rot = ((seed_idx // 7) + len(placed)) % len(dims_list)
      dims_list = dims_list[d_rot:] + dims_list[:d_rot]

    # Rotate grid ordering deterministically by seed_idx
    pts_ordered = grid_pts[seed_idx % len(grid_pts):] + grid_pts[:seed_idx % len(grid_pts)]
    is_noisy = (btype in scc.HAZARD_TYPES) or (float(prog.get("sound_power_db") or 0.0) >= 85.0)
    if btype == "substation":
      entries = [u for u in (site.get("utility_entries") or []) if u.get("kind") == "power"]
      if entries:
        ep = (float(entries[0]["point"][0]), float(entries[0]["point"][1]))
        pts_ordered = sorted(
            pts_ordered,
            key=lambda pt: math.hypot(pt[0] - ep[0], pt[1] - ep[1]),
        )
        k = (seed_idx // 7) % min(8, len(pts_ordered))
        if k > 0:
          pts_ordered = [pts_ordered[k]] + pts_ordered[:k] + pts_ordered[k + 1:]
    elif is_noisy and receptors:
      # Minimize cumulative worst-case receptor noise (including already-placed sources + 3D screening)
      lw = float(prog.get("sound_power_db") or 100.0)
      w0, h0, hm0, _ = dims_list[0]
      sz = max(hm0, 2.0)
      placed_obs = [p["footprint"] for p in placed]
      placed_hts = [p["height_m"] for p in placed]
      prog_lw = {
          str(p.get("type")): float(p["sound_power_db"])
          for p in program
          if p.get("sound_power_db") is not None
      }
      base_lin: list[float] = []
      for r in receptors:
        rpt = (float(r["point"][0]), float(r["point"][1]))
        tot = 0.0
        for p in placed:
          plw = prog_lw.get(p["type"])
          if plw is None:
            continue
          pc = scc.centroid(p["footprint"])
          pd = max(math.hypot(pc[0] - rpt[0], pc[1] - rpt[1]), 1.0)
          plp = plw - 20.0 * math.log10(pd) - 11.0
          if scc.sightline_blocked_3d(pc, max(p["height_m"], 2.0), rpt, 1.5, placed_obs, placed_hts, exclude={placed.index(p)}):
            plp -= 10.0
          tot += 10.0 ** (plp / 10.0)
        base_lin.append(tot)

      u_entries = [
          (float(u["point"][0]), float(u["point"][1]))
          for u in (site.get("utility_entries") or [])
          if u.get("kind") == "power"
      ]

      def _worst_noise(pt: tuple[float, float]) -> float:
        spt = (pt[0] + w0 / 2.0, pt[1] + h0 / 2.0)
        worst = -math.inf
        for idx_r, r in enumerate(receptors):
          rpt = (float(r["point"][0]), float(r["point"][1]))
          d = max(math.hypot(spt[0] - rpt[0], spt[1] - rpt[1]), 1.0)
          lp = lw - 20.0 * math.log10(d) - 11.0
          if placed_obs and scc.sightline_blocked_3d(spt, sz, rpt, 1.5, placed_obs, placed_hts):
            lp -= 10.0
          tot_db = 10.0 * math.log10(base_lin[idx_r] + 10.0 ** (lp / 10.0))
          if tot_db > worst:
            worst = tot_db
        if u_entries and btype == "cooling_plant":
          du = min(math.hypot(spt[0] - ep[0], spt[1] - ep[1]) for ep in u_entries)
          worst -= 0.005 * min(du, 150.0)
        return worst

      pts_ordered = sorted(pts_ordered, key=_worst_noise)
      if btype in scc.HAZARD_TYPES and seed_idx > 0:
        k = (seed_idx // 56) % min(3, len(pts_ordered))
        if k > 0:
          pts_ordered = [pts_ordered[k]] + pts_ordered[:k] + pts_ordered[k + 1:]
    elif btype == "data_hall":
      subs = [b for b in placed if b["type"] == "substation"]
      if subs:
        sc = scc.centroid(subs[0]["footprint"])
        w0, h0, _, _ = dims_list[0]

        def _dh_score(pt: tuple[float, float]) -> float:
          cx, cy = pt[0] + w0 / 2.0, pt[1] + h0 / 2.0
          d_sub = math.hypot(cx - sc[0], cy - sc[1])
          if receptors:
            min_r = min(
                math.hypot(cx - float(r["point"][0]), cy - float(r["point"][1]))
                for r in receptors
            )
            if min_r < 170.0:
              d_sub += (170.0 - min_r) * 5.0
          return d_sub

        pts_ordered = sorted(pts_ordered, key=_dh_score)
        k = seed_idx % min(12, len(pts_ordered))
        if k > 0:
          pts_ordered = [pts_ordered[k]] + pts_ordered[:k] + pts_ordered[k + 1:]
    elif btype == "berm" and receptors:
      gens = [b for b in placed if b["type"] in scc.HAZARD_TYPES]
      if gens:
        gc = scc.centroid(gens[0]["footprint"])
        pts_ordered = sorted(
            pts_ordered,
            key=lambda pt: (
                -sum(
                    1 for r in receptors
                    if scc.polyline_poly_dist(
                        [(float(r["point"][0]), float(r["point"][1])), gc],
                        _rect_poly(pt[0], pt[1], dims_list[0][0], dims_list[0][1]),
                    ) == 0.0
                ),
                max(
                    scc.seg_point_dist(
                        (pt[0] + dims_list[0][0] / 2.0, pt[1] + dims_list[0][1] / 2.0),
                        (float(r["point"][0]), float(r["point"][1])),
                        gc,
                    )
                    for r in receptors
                ),
            ),
        )

    chosen = None
    skip_valid = (seed_idx // 7) % 4 if btype == "cooling_plant" and seed_idx > 0 else 0
    for w, h, hm, st in dims_list:
      for x, y in pts_ordered:
        fp = _rect_poly(x, y, w, h)
        if _rect_valid(
            fp, parcel, setback, exclusions, placed,
            exempt_setback=exempt_sb, fire_sep=fire_sep, btype=btype, margin=margin,
        ):
          if skip_valid > 0:
            skip_valid -= 1
            continue
          chosen = {
              "id": bid,
              "type": btype,
              "phase": phase,
              "x": x,
              "y": y,
              "width": w,
              "height": h,
              "height_m": hm,
              "footprint": [[p[0], p[1]] for p in fp],
              **({"storeys": st} if st is not None else {}),
          }
          break
      if chosen is not None:
        break

    if chosen is None:
      return None
    placed.append({**chosen, "footprint": _rect_poly(chosen["x"], chosen["y"], chosen["width"], chosen["height"])})

  buildings_out = [
      {k: v for k, v in b.items() if k != "footprint"} | {"footprint": [[p[0], p[1]] for p in b["footprint"]]}
      for b in placed
  ]
  networks, graph = _route_networks(placed, agent_view, thresh, margin=margin)
  return {"buildings": buildings_out, "networks": networks, "graph": graph}


def optimize_plan(
    agent_view: dict[str, Any],
    initial_plan: dict[str, Any] | None = None,
    *,
    max_iterations: int = 40,
    time_budget_sec: float = 10.0,
    margin_m: float = 1.0,
) -> dict[str, Any]:
  """Deterministically optimizes a site plan for feasibility first, then weighted cost."""
  t0 = time.monotonic()
  thresh = scc.parse_brief_thresholds(agent_view.get("brief_document") or "")
  weights = ((agent_view.get("objective") or {}).get("weights")) or {
      "mv_cable_length": 1.0,
      "road_length": 0.3,
  }

  initial_report = None
  initial_objective = None
  initial_score = None
  if initial_plan is not None:
    initial_report = scc.check_plan(initial_plan, agent_view)
    initial_score = ifc_generator.score_constraints(initial_report)
    initial_objective = round(
        scc._objective_cost(scc._normalize_networks(initial_plan), weights)[0], 2
    )

  best_plan = copy.deepcopy(initial_plan) if initial_plan is not None else None
  best_report = initial_report
  best_score = initial_score
  best_objective = initial_objective

  iterations = 0
  for seed in range(max_iterations):
    if time.monotonic() - t0 >= time_budget_sec:
      break
    iterations += 1
    cand = _build_candidate_plan(agent_view, thresh, seed_idx=seed * 7, margin=margin_m)
    if cand is None:
      continue
    rep = scc.check_plan(cand, agent_view)
    score = ifc_generator.score_constraints(rep)
    # Penalize any road-building crossing so candidates pass structural road_clear_of_buildings
    norm_b = scc._normalize_buildings(cand, {p["id"]: p for p in (agent_view.get("program") or []) if isinstance(p, dict) and p.get("id")})
    norm_r = [n for n in scc._normalize_networks(cand) if n["type"] == "road"]
    road_hits = sum(
        1 for r in norm_r for b in norm_b
        if scc.polyline_poly_dist(r["geom"], b["footprint"]) == 0.0
    )
    score = (score[0] + road_hits, score[1], score[2] + road_hits)
    obj = round(scc._objective_cost(scc._normalize_networks(cand), weights)[0], 2)
    if best_plan is None or (score, obj) < (best_score, best_objective if best_objective is not None else math.inf):
      best_plan = cand
      best_report = rep
      best_score = score
      best_objective = obj
      if rep["overall_status"] == "PASS" and seed >= 5:
        # Already feasible; keep a few iterations to improve objective then stop
        break

  elapsed = round(time.monotonic() - t0, 3)
  if best_report is None:
    status = "NO_IMPROVEMENT"
  elif best_report["overall_status"] == "PASS":
    status = "FEASIBLE"
  elif initial_plan is None:
    status = "IMPROVED_INFEASIBLE"
  elif (best_score, best_objective) < (initial_score, initial_objective):
    status = "IMPROVED_INFEASIBLE"
  else:
    status = "NO_IMPROVEMENT"

  return {
      "status": status,
      "initial_report": initial_report,
      "final_report": best_report,
      "initial_objective": initial_objective,
      "final_objective": best_objective,
      "iterations": iterations,
      "elapsed_seconds": elapsed,
      "best_plan": best_plan,
  }
