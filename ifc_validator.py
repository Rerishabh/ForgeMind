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

"""Standalone STEP/IFC4 structural, geometry, and engineering validator."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


class _Derived:
  """Sentinel for STEP `*` derived attribute values."""

  def __repr__(self) -> str:
    return "*"


DERIVED = _Derived()


@dataclasses.dataclass(frozen=True)
class StepRef:
  """Reference to another STEP entity instance (`#123`)."""

  id: int


@dataclasses.dataclass(frozen=True)
class StepEnum:
  """STEP enumeration literal (`.ELEMENT.`)."""

  name: str


@dataclasses.dataclass(frozen=True)
class StepTyped:
  """Inline STEP typed value (`IFCLABEL('DH1')`, `IFCINTEGER(1)`, ...)."""

  type_name: str
  value: Any


@dataclasses.dataclass
class StepEntity:
  """Parsed STEP entity record (`#id = TYPE(args);`)."""

  id: int
  type_name: str
  args: list[Any]


@dataclasses.dataclass
class StepDocument:
  """Parsed ISO-10303-21 STEP Physical File."""

  schema: str
  entities: dict[int, StepEntity]
  errors: list[str]

  def by_type(self, type_name: str) -> list[StepEntity]:
    target = type_name.upper()
    return [e for e in self.entities.values() if e.type_name == target]


class StepParseError(ValueError):
  """Raised when STEP syntax is invalid."""


def _strip_comments_and_split(text: str) -> list[str]:
  """Splits STEP statements by `;` outside strings and `/* ... */` comments."""
  statements: list[str] = []
  buf: list[str] = []
  i, n = 0, len(text)
  in_string = False
  while i < n:
    ch = text[i]
    if in_string:
      buf.append(ch)
      if ch == "'":
        if i + 1 < n and text[i + 1] == "'":
          buf.append("'")
          i += 2
          continue
        in_string = False
      i += 1
      continue
    if ch == "'":
      in_string = True
      buf.append(ch)
      i += 1
      continue
    if ch == "/" and i + 1 < n and text[i + 1] == "*":
      end = text.find("*/", i + 2)
      if end == -1:
        raise StepParseError("Unterminated STEP comment")
      i = end + 2
      continue
    if ch == ";":
      stmt = "".join(buf).strip()
      if stmt:
        statements.append(stmt)
      buf.clear()
      i += 1
      continue
    buf.append(ch)
    i += 1
  if in_string:
    raise StepParseError("Unterminated STEP string literal")
  trailing = "".join(buf).strip()
  if trailing:
    raise StepParseError(f"Trailing non-terminated STEP text: {trailing[:80]!r}")
  return statements


class _ArgParser:
  """Recursive-descent parser for STEP argument lists."""

  def __init__(self, src: str):
    self.src = src
    self.pos = 0
    self.n = len(src)

  def _skip_ws(self) -> None:
    while self.pos < self.n and self.src[self.pos].isspace():
      self.pos += 1

  def parse_list_items(self) -> list[Any]:
    items: list[Any] = []
    self._skip_ws()
    if self.pos < self.n and self.src[self.pos] == ")":
      return items
    while True:
      items.append(self.parse_value())
      self._skip_ws()
      if self.pos >= self.n:
        raise StepParseError("Unexpected end of argument list")
      ch = self.src[self.pos]
      if ch == ",":
        self.pos += 1
        continue
      if ch == ")":
        break
      raise StepParseError(
          f"Expected ',' or ')' at position {self.pos}, got {ch!r}"
      )
    return items

  def parse_value(self) -> Any:
    self._skip_ws()
    if self.pos >= self.n:
      raise StepParseError("Unexpected end of STEP value")
    ch = self.src[self.pos]
    if ch == "$":
      self.pos += 1
      return None
    if ch == "*":
      self.pos += 1
      return DERIVED
    if ch == "'":
      return self._parse_string()
    if ch == "(":
      self.pos += 1
      items = self.parse_list_items()
      if self.pos >= self.n or self.src[self.pos] != ")":
        raise StepParseError("Missing closing ')' for tuple")
      self.pos += 1
      return tuple(items)
    if ch == "#":
      self.pos += 1
      start = self.pos
      while self.pos < self.n and self.src[self.pos].isdigit():
        self.pos += 1
      if self.pos == start:
        raise StepParseError(f"Invalid entity reference at {self.pos}")
      return StepRef(int(self.src[start : self.pos]))
    if ch == ".":
      self.pos += 1
      end = self.src.find(".", self.pos)
      if end == -1:
        raise StepParseError(f"Unterminated enumeration at {self.pos}")
      name = self.src[self.pos : end]
      self.pos = end + 1
      return StepEnum(name.upper())
    # Inline typed value e.g. IFCLABEL('DH1') or numeric literal
    if ch.isalpha() or ch == "_":
      start = self.pos
      while self.pos < self.n and (
          self.src[self.pos].isalnum() or self.src[self.pos] == "_"
      ):
        self.pos += 1
      ident = self.src[start : self.pos].upper()
      self._skip_ws()
      if self.pos >= self.n or self.src[self.pos] != "(":
        raise StepParseError(
            f"Unexpected bare identifier {ident!r} at {self.pos}"
        )
      self.pos += 1
      inner = self.parse_list_items()
      if self.pos >= self.n or self.src[self.pos] != ")":
        raise StepParseError(f"Missing ')' for typed value {ident}")
      self.pos += 1
      val = inner[0] if len(inner) == 1 else tuple(inner)
      return StepTyped(ident, val)
    # Number
    m = re.match(
        r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", self.src[self.pos :]
    )
    if m:
      raw = m.group(0)
      self.pos += len(raw)
      if "." in raw or "e" in raw or "E" in raw:
        return float(raw)
      return int(raw)
    raise StepParseError(f"Unexpected token {ch!r} at position {self.pos}")

  def _parse_string(self) -> str:
    self.pos += 1  # opening '
    chars: list[str] = []
    while self.pos < self.n:
      ch = self.src[self.pos]
      if ch == "'":
        if self.pos + 1 < self.n and self.src[self.pos + 1] == "'":
          chars.append("'")
          self.pos += 2
          continue
        self.pos += 1
        return "".join(chars)
      chars.append(ch)
      self.pos += 1
    raise StepParseError("Unterminated string literal")


def parse_step_args(arg_str: str) -> list[Any]:
  """Parses a STEP entity argument string (without outer parentheses)."""
  parser = _ArgParser(arg_str + ")")
  items = parser.parse_list_items()
  if parser.pos != len(arg_str):
    raise StepParseError(f"Trailing characters in argument list: {arg_str[parser.pos:]!r}")
  return items


def _collect_refs(value: Any, out: list[int]) -> None:
  if isinstance(value, StepRef):
    out.append(value.id)
  elif isinstance(value, (list, tuple)):
    for item in value:
      _collect_refs(item, out)
  elif isinstance(value, StepTyped):
    _collect_refs(value.value, out)


def parse_step_file(text: str) -> StepDocument:
  """Parses an ISO-10303-21 STEP Physical File into a `StepDocument`."""
  errors: list[str] = []
  entities: dict[int, StepEntity] = {}
  schema = ""

  statements = _strip_comments_and_split(text)
  if not statements or statements[0] != "ISO-10303-21":
    errors.append("Missing ISO-10303-21 header marker")
  if not statements or statements[-1] != "END-ISO-10303-21":
    errors.append("Missing END-ISO-10303-21 footer marker")

  section = None
  saw_footer = False
  data_sections = 0
  for stmt in statements:
    if saw_footer:
      errors.append(
          f"STEP entities found after closing marker END-ISO-10303-21: {stmt[:80]!r}"
      )
      break
    if stmt == "ISO-10303-21":
      continue
    if stmt == "END-ISO-10303-21":
      saw_footer = True
      continue
    if stmt == "HEADER":
      section = "HEADER"
      continue
    if stmt == "DATA":
      data_sections += 1
      section = "DATA"
      continue
    if stmt == "ENDSEC":
      section = None
      continue
    if section == "HEADER":
      if stmt.upper().startswith("FILE_SCHEMA"):
        m = re.match(r"FILE_SCHEMA\s*\((.*)\)$", stmt, re.I | re.S)
        if m:
          try:
            args = parse_step_args(m.group(1))
            if args and isinstance(args[0], tuple) and args[0]:
              schema = str(args[0][0])
          except StepParseError as exc:
            errors.append(f"Invalid FILE_SCHEMA: {exc}")
    elif section == "DATA":
      m = re.match(r"^#(\d+)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)$", stmt, re.S)
      if not m:
        errors.append(f"Malformed DATA entity statement: {stmt[:80]!r}")
        continue
      eid = int(m.group(1))
      etype = m.group(2).upper()
      if eid in entities:
        errors.append(f"Duplicate entity ID #{eid}")
        continue
      try:
        args = parse_step_args(m.group(3))
      except StepParseError as exc:
        errors.append(f"Entity #{eid} ({etype}): {exc}")
        continue
      entities[eid] = StepEntity(id=eid, type_name=etype, args=args)

  if data_sections != 1:
    errors.append(f"Expected 1 DATA section, found {data_sections}")

  # Dangling reference check
  for eid, ent in entities.items():
    refs: list[int] = []
    _collect_refs(ent.args, refs)
    for ref_id in refs:
      if ref_id not in entities:
        errors.append(
            f"Entity #{eid} ({ent.type_name}) has dangling reference #{ref_id}"
        )

  return StepDocument(schema=schema, entities=entities, errors=errors)


def _unwrap_str(val: Any) -> str | None:
  if isinstance(val, StepTyped) and isinstance(val.value, str):
    return val.value
  if isinstance(val, str):
    return val
  return None


def _unwrap_num(val: Any) -> float | None:
  if isinstance(val, StepTyped) and isinstance(val.value, (int, float)):
    return float(val.value)
  if isinstance(val, (int, float)) and not isinstance(val, bool):
    return float(val)
  return None


def _polygon_area(pts: list[tuple[float, float]]) -> float:
  if len(pts) < 3:
    return 0.0
  area = 0.0
  for i in range(len(pts)):
    x1, y1 = pts[i]
    x2, y2 = pts[(i + 1) % len(pts)]
    area += x1 * y2 - x2 * y1
  return abs(area) * 0.5


# Pure-Python 2D geometry matching geobench/geometry.py semantics
_GEOM_EPS = 1e-9


def _cross2(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_point_dist(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
  abx, aby = b[0] - a[0], b[1] - a[1]
  apx, apy = p[0] - a[0], p[1] - a[1]
  denom = abx * abx + aby * aby
  if denom < _GEOM_EPS:
    return math.hypot(apx, apy)
  t = max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
  return math.hypot(p[0] - (a[0] + t * abx), p[1] - (a[1] + t * aby))


def _segs_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
  """True if segment ab intersects segment cd (closed=True: boundary/touching counts)."""
  d1 = _cross2(c, d, a)
  d2 = _cross2(c, d, b)
  d3 = _cross2(a, b, c)
  d4 = _cross2(a, b, d)
  if ((d1 > _GEOM_EPS and d2 < -_GEOM_EPS) or (d1 < -_GEOM_EPS and d2 > _GEOM_EPS)) and (
      (d3 > _GEOM_EPS and d4 < -_GEOM_EPS) or (d3 < -_GEOM_EPS and d4 > _GEOM_EPS)
  ):
    return True

  def on_seg(p: tuple[float, float], u: tuple[float, float], v: tuple[float, float]) -> bool:
    return (
        abs(_cross2(u, v, p)) <= _GEOM_EPS
        and min(u[0], v[0]) - _GEOM_EPS <= p[0] <= max(u[0], v[0]) + _GEOM_EPS
        and min(u[1], v[1]) - _GEOM_EPS <= p[1] <= max(u[1], v[1]) + _GEOM_EPS
    )

  return on_seg(a, c, d) or on_seg(b, c, d) or on_seg(c, a, b) or on_seg(d, a, b)


def _seg_seg_dist(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> float:
  if _segs_intersect(a, b, c, d):
    return 0.0
  return min(
      _seg_point_dist(a, c, d),
      _seg_point_dist(b, c, d),
      _seg_point_dist(c, a, b),
      _seg_point_dist(d, a, b),
  )


def _point_in_poly(p: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
  """Ray casting; boundary counts as inside (tolerance 1e-7 via seg dist)."""
  n = len(poly)
  for i in range(n):
    if _seg_point_dist(p, poly[i], poly[(i + 1) % n]) <= 1e-7:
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


def _polyline_poly_dist(
    line: list[tuple[float, float]], poly: list[tuple[float, float]]
) -> float:
  best = math.inf
  n = len(poly)
  for i in range(len(line) - 1):
    a, b = line[i], line[i + 1]
    if _point_in_poly(a, poly) or _point_in_poly(b, poly):
      return 0.0
    for k in range(n):
      best = min(best, _seg_seg_dist(a, b, poly[k], poly[(k + 1) % n]))
  return best


def _axis2_xy_transform(
    doc: StepDocument, ref: Any
) -> tuple[float, float, float, float]:
  """Returns `(tx, ty, cos_a, sin_a)` for an `IfcAxis2Placement2D/3D`."""
  if not isinstance(ref, StepRef) or ref.id not in doc.entities:
    return (0.0, 0.0, 1.0, 0.0)
  ax = doc.entities[ref.id]
  if ax.type_name not in ("IFCAXIS2PLACEMENT2D", "IFCAXIS2PLACEMENT3D"):
    return (0.0, 0.0, 1.0, 0.0)
  tx, ty = 0.0, 0.0
  if ax.args and isinstance(ax.args[0], StepRef):
    pt = doc.entities.get(ax.args[0].id)
    if pt and pt.type_name == "IFCCARTESIANPOINT" and pt.args and isinstance(pt.args[0], tuple):
      coords = pt.args[0]
      if len(coords) >= 2:
        tx, ty = float(coords[0]), float(coords[1])
  dir_idx = 2 if ax.type_name == "IFCAXIS2PLACEMENT3D" else 1
  cos_a, sin_a = 1.0, 0.0
  if len(ax.args) > dir_idx and isinstance(ax.args[dir_idx], StepRef):
    d = doc.entities.get(ax.args[dir_idx].id)
    if d and d.type_name == "IFCDIRECTION" and d.args and isinstance(d.args[0], tuple):
      dc = d.args[0]
      if len(dc) >= 2:
        dx, dy = float(dc[0]), float(dc[1])
        norm = math.hypot(dx, dy)
        if norm > _GEOM_EPS:
          cos_a, sin_a = dx / norm, dy / norm
  return (tx, ty, cos_a, sin_a)


def _apply_xy(
    pts: list[tuple[float, float]], tf: tuple[float, float, float, float]
) -> list[tuple[float, float]]:
  tx, ty, c, s = tf
  return [(tx + x * c - y * s, ty + x * s + y * c) for x, y in pts]


def _building_world_footprint(
    doc: StepDocument,
    building: StepEntity,
    solid: StepEntity,
    local_pts: list[tuple[float, float]],
    prof: StepEntity,
) -> list[tuple[float, float]]:
  """Transforms 2D profile points into world XY coordinates."""
  pts = list(local_pts)
  if prof.type_name == "IFCRECTANGLEPROFILEDEF" and len(prof.args) >= 3:
    pts = _apply_xy(pts, _axis2_xy_transform(doc, prof.args[2]))
  if len(solid.args) >= 2:
    pts = _apply_xy(pts, _axis2_xy_transform(doc, solid.args[1]))
  chain: list[tuple[float, float, float, float]] = []
  cur = building.args[5] if len(building.args) > 5 else None
  seen: set[int] = set()
  while isinstance(cur, StepRef) and cur.id in doc.entities and cur.id not in seen:
    seen.add(cur.id)
    ent = doc.entities[cur.id]
    if ent.type_name == "IFCLOCALPLACEMENT" and len(ent.args) >= 2:
      chain.append(_axis2_xy_transform(doc, ent.args[1]))
      cur = ent.args[0]
    else:
      break
  for tf in chain:
    pts = _apply_xy(pts, tf)
  return pts


def _extract_profile_footprint(
    doc: StepDocument, profile_ent: StepEntity
) -> tuple[list[tuple[float, float]], float | None, list[str]]:
  """Extracts 2D footprint points and area from a profile entity."""
  errs: list[str] = []
  if profile_ent.type_name == "IFCRECTANGLEPROFILEDEF":
    if len(profile_ent.args) < 5:
      return [], None, [f"#{profile_ent.id} IFCRECTANGLEPROFILEDEF missing dims"]
    xd = _unwrap_num(profile_ent.args[3])
    yd = _unwrap_num(profile_ent.args[4])
    if xd is None or yd is None or xd <= 0 or yd <= 0:
      return [], None, [f"#{profile_ent.id} IFCRECTANGLEPROFILEDEF non-positive dims"]
    pts = [(-xd / 2, -yd / 2), (xd / 2, -yd / 2), (xd / 2, yd / 2), (-xd / 2, yd / 2)]
    return pts, xd * yd, errs
  if profile_ent.type_name != "IFCARBITRARYCLOSEDPROFILEDEF":
    return [], None, [f"#{profile_ent.id}: unsupported profile type {profile_ent.type_name}"]
  if len(profile_ent.args) < 3 or not isinstance(profile_ent.args[2], StepRef):
    return [], None, [f"#{profile_ent.id}: missing OuterCurve reference"]
  curve = doc.entities.get(profile_ent.args[2].id)
  if not curve:
    return [], None, [f"#{profile_ent.id}: broken OuterCurve reference"]
  if curve.type_name == "IFCPOLYLINE":
    if not curve.args or not isinstance(curve.args[0], tuple):
      return [], None, [f"#{curve.id} IFCPOLYLINE missing Points"]
    pts_2d: list[tuple[float, float]] = []
    for ref in curve.args[0]:
      if not isinstance(ref, StepRef) or ref.id not in doc.entities:
        return [], None, [f"#{curve.id} IFCPOLYLINE has invalid point ref"]
      pt_ent = doc.entities[ref.id]
      if pt_ent.type_name != "IFCCARTESIANPOINT" or not pt_ent.args or not isinstance(pt_ent.args[0], tuple):
        return [], None, [f"#{pt_ent.id}: invalid IFCCARTESIANPOINT"]
      coords = pt_ent.args[0]
      if len(coords) < 2:
        return [], None, [f"#{pt_ent.id}: point needs >= 2 coords"]
      pts_2d.append((float(coords[0]), float(coords[1])))
    if len(pts_2d) < 4 or pts_2d[0] != pts_2d[-1]:
      return [], None, [f"#{curve.id} IFCPOLYLINE must be closed (>=4 pts, first==last)"]
    return pts_2d[:-1], _polygon_area(pts_2d[:-1]), errs
  if curve.type_name == "IFCINDEXEDPOLYCURVE":
    if not curve.args or not isinstance(curve.args[0], StepRef):
      return [], None, [f"#{curve.id} IFCINDEXEDPOLYCURVE missing Points ref"]
    pt_list = doc.entities.get(curve.args[0].id)
    if not pt_list or pt_list.type_name != "IFCCARTESIANPOINTLIST2D":
      return [], None, [f"#{curve.id} IFCINDEXEDPOLYCURVE needs IFCCARTESIANPOINTLIST2D"]
    raw_coords = pt_list.args[0] if pt_list.args else ()
    pts_2d = [(float(p[0]), float(p[1])) for p in raw_coords if isinstance(p, tuple) and len(p) >= 2]
    if len(pts_2d) < 3:
      return [], None, [f"#{pt_list.id} IFCCARTESIANPOINTLIST2D needs >= 3 points"]
    ring = pts_2d[:-1] if pts_2d[0] == pts_2d[-1] else pts_2d
    return ring, _polygon_area(ring), errs
  return [], None, [f"#{curve.id}: unsupported curve type {curve.type_name}"]


def _placement_z(doc: StepDocument, ref: Any) -> float:
  """Computes total Z offset along an `IfcLocalPlacement` chain."""
  z = 0.0
  seen: set[int] = set()
  cur = ref
  while isinstance(cur, StepRef) and cur.id in doc.entities and cur.id not in seen:
    seen.add(cur.id)
    ent = doc.entities[cur.id]
    if ent.type_name == "IFCLOCALPLACEMENT" and len(ent.args) >= 2:
      if isinstance(ent.args[1], StepRef) and ent.args[1].id in doc.entities:
        ax = doc.entities[ent.args[1].id]
        if ax.type_name == "IFCAXIS2PLACEMENT3D" and ax.args and isinstance(ax.args[0], StepRef):
          pt = doc.entities.get(ax.args[0].id)
          if pt and pt.type_name == "IFCCARTESIANPOINT" and pt.args and isinstance(pt.args[0], tuple):
            if len(pt.args[0]) >= 3:
              z += float(pt.args[0][2])
      cur = ent.args[0]
    else:
      break
  return z


def _solid_z_range(doc: StepDocument, building: StepEntity, solid: StepEntity) -> tuple[float, float]:
  """Returns `(zmin, zmax)` for an `IfcExtrudedAreaSolid`."""
  z0 = _placement_z(doc, building.args[5])
  if len(solid.args) >= 2 and isinstance(solid.args[1], StepRef):
    ax = doc.entities.get(solid.args[1].id)
    if ax and ax.type_name == "IFCAXIS2PLACEMENT3D" and ax.args and isinstance(ax.args[0], StepRef):
      pt = doc.entities.get(ax.args[0].id)
      if pt and pt.type_name == "IFCCARTESIANPOINT" and pt.args and isinstance(pt.args[0], tuple):
        if len(pt.args[0]) >= 3:
          z0 += float(pt.args[0][2])
  depth = _unwrap_num(solid.args[3]) if len(solid.args) >= 4 else 0.0
  dz = 1.0
  if len(solid.args) >= 3 and isinstance(solid.args[2], StepRef):
    d_ent = doc.entities.get(solid.args[2].id)
    if d_ent and d_ent.type_name == "IFCDIRECTION" and d_ent.args and isinstance(d_ent.args[0], tuple):
      if len(d_ent.args[0]) >= 3:
        dz = float(d_ent.args[0][2])
  z1 = z0 + (depth or 0.0) * dz
  return min(z0, z1), max(z0, z1)


def validate_structural(
    text: str,
    required_buildings: list[str] | None = None,
    storeyed_ids: set[str] | None = None,
    program_spec: dict[str, dict[str, Any]] | None = None,
    parcel: list[list[float]] | None = None,
) -> dict[str, Any]:
  """Runs structural IFC4 validation on STEP text."""
  errors: list[str] = []
  warnings: list[str] = []
  if program_spec is None:
    warnings.append(
        "agent_view.json not provided; program-specific LayoutType, Phase, and"
        " required-storey checks skipped"
    )
  else:
    if required_buildings is None:
      required_buildings = list(program_spec.keys())
    if storeyed_ids is None:
      storeyed_ids = {
          k
          for k, v in program_spec.items()
          if v.get("min_gfa_m2") is not None
      }

  try:
    doc = parse_step_file(text)
  except StepParseError as exc:
    return {"passed": False, "errors": [f"STEP parse error: {exc}"], "warnings": []}

  errors.extend(doc.errors)
  if not doc.schema.upper().startswith("IFC4"):
    errors.append(f"Invalid or missing FILE_SCHEMA: {doc.schema!r}, expected 'IFC4'")

  if doc.by_type("IFCRELASSIGNSTODECOMPOSITION"):
    errors.append("Unsupported relationship IFCRELASSIGNSTODECOMPOSITION found; use IFCRELAGGREGATES")

  projects = doc.by_type("IFCPROJECT")
  if len(projects) != 1:
    errors.append(f"Expected 1 IfcProject, found {len(projects)}")
  sites = doc.by_type("IFCSITE")
  if len(sites) != 1:
    errors.append(f"Expected 1 IfcSite, found {len(sites)}")

  # SI metre check
  if len(projects) == 1:
    proj = projects[0]
    unit_ok = False
    if len(proj.args) >= 9 and isinstance(proj.args[8], StepRef):
      ua = doc.entities.get(proj.args[8].id)
      if ua and ua.type_name == "IFCUNITASSIGNMENT" and ua.args and isinstance(ua.args[0], tuple):
        for uref in ua.args[0]:
          if isinstance(uref, StepRef) and uref.id in doc.entities:
            u = doc.entities[uref.id]
            if (
                u.type_name == "IFCSIUNIT"
                and len(u.args) >= 4
                and u.args[1] == StepEnum("LENGTHUNIT")
                and u.args[2] is None
                and u.args[3] == StepEnum("METRE")
            ):
              unit_ok = True
    if not unit_ok:
      errors.append("Project length unit must be SI METRE (IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.))")

  # Aggregation maps
  aggregates: dict[int, list[int]] = {}
  for rel in doc.by_type("IFCRELAGGREGATES"):
    if len(rel.args) >= 6 and isinstance(rel.args[4], StepRef) and isinstance(rel.args[5], tuple):
      parent = rel.args[4].id
      for child in rel.args[5]:
        if isinstance(child, StepRef):
          aggregates.setdefault(parent, []).append(child.id)

  if len(projects) == 1 and len(sites) == 1:
    if sites[0].id not in aggregates.get(projects[0].id, []):
      errors.append(f"IfcSite #{sites[0].id} is not aggregated under IfcProject #{projects[0].id} via IfcRelAggregates")

  buildings = doc.by_type("IFCBUILDING")
  if not buildings:
    errors.append("No IfcBuilding entities found")

  site_children = set(aggregates.get(sites[0].id, [])) if len(sites) == 1 else set()

  # Property sets map: target_id -> {pset_name: {prop_name: (type_name, value)}}
  psets_by_target: dict[int, dict[str, dict[str, tuple[str, Any]]]] = {}
  pset_targets: dict[str, list[int]] = {}
  for rel in doc.by_type("IFCRELDEFINESBYPROPERTIES"):
    if len(rel.args) < 6 or not isinstance(rel.args[4], tuple) or not isinstance(rel.args[5], StepRef):
      continue
    pset = doc.entities.get(rel.args[5].id)
    if not pset or pset.type_name != "IFCPROPERTYSET" or len(pset.args) < 5:
      continue
    pset_name = _unwrap_str(pset.args[2]) or ""
    props: dict[str, tuple[str, Any]] = {}
    if isinstance(pset.args[4], tuple):
      for pref in pset.args[4]:
        if isinstance(pref, StepRef) and pref.id in doc.entities:
          pent = doc.entities[pref.id]
          if pent.type_name == "IFCPROPERTYSINGLEVALUE" and len(pent.args) >= 3:
            pname = _unwrap_str(pent.args[0])
            pval = pent.args[2]
            ptype = pval.type_name if isinstance(pval, StepTyped) else type(pval).__name__
            if pname:
              props[pname] = (ptype, pval)
    for tref in rel.args[4]:
      if isinstance(tref, StepRef):
        psets_by_target.setdefault(tref.id, {})[pset_name] = props
        pset_targets.setdefault(pset_name, []).append(tref.id)

  seen_layout_ids: set[str] = set()
  building_names_seen: dict[str, int] = {}
  building_footprints: list[tuple[str, list[tuple[float, float]]]] = []
  subcontexts = {
      e.id
      for e in doc.by_type("IFCGEOMETRICREPRESENTATIONSUBCONTEXT")
      if e.args and _unwrap_str(e.args[0]) == "Body"
  }

  for b in buildings:
    b_label = _unwrap_str(b.args[2]) if len(b.args) > 2 else f"#{b.id}"
    if b_label:
      building_names_seen[b_label] = building_names_seen.get(b_label, 0) + 1
      if b_label.upper().startswith("EX_"):
        errors.append(f"Unknown example identifier {b_label!r} on IfcBuilding #{b.id}")
    if len(sites) == 1 and b.id not in site_children:
      errors.append(f"IfcBuilding #{b.id} ({b_label}) is not aggregated under IfcSite #{sites[0].id}")

    # Exact 12-attribute IfcBuilding check
    if len(b.args) != 12:
      errors.append(
          f"IfcBuilding #{b.id} ({b_label}) has {len(b.args)} attributes, expected exactly 12"
      )
      continue

    # Pos 6 (idx 5): ObjectPlacement
    placement_ref = b.args[5]
    if placement_ref is not None:
      if not isinstance(placement_ref, StepRef) or placement_ref.id not in doc.entities:
        errors.append(f"IfcBuilding #{b.id} ({b_label}) pos 6 ObjectPlacement is invalid")
      elif doc.entities[placement_ref.id].type_name != "IFCLOCALPLACEMENT":
        errors.append(
            f"IfcBuilding #{b.id} ({b_label}) pos 6 ObjectPlacement must be IfcLocalPlacement, got {doc.entities[placement_ref.id].type_name}"
        )

    # Pos 9 (idx 8): CompositionType
    comp = b.args[8]
    if comp is not None and (not isinstance(comp, StepEnum) or comp.name not in ("COMPLEX", "ELEMENT", "PARTIAL")):
      errors.append(f"IfcBuilding #{b.id} ({b_label}) pos 9 CompositionType invalid: {comp!r}")

    # Pos 7 (idx 6): Representation
    rep_ref = b.args[6]
    footprint_area: float | None = None
    solid_z: tuple[float, float] | None = None
    if not isinstance(rep_ref, StepRef) or rep_ref.id not in doc.entities:
      errors.append(f"IfcBuilding #{b.id} ({b_label}) pos 7 Representation is NULL or invalid")
    else:
      pds = doc.entities[rep_ref.id]
      if pds.type_name != "IFCPRODUCTDEFINITIONSHAPE" or len(pds.args) < 3 or not isinstance(pds.args[2], tuple):
        errors.append(f"IfcBuilding #{b.id} ({b_label}) pos 7 must reference IfcProductDefinitionShape")
      else:
        body_reps = []
        for rref in pds.args[2]:
          if isinstance(rref, StepRef) and rref.id in doc.entities:
            sr = doc.entities[rref.id]
            if sr.type_name == "IFCSHAPEREPRESENTATION" and len(sr.args) >= 4:
              if _unwrap_str(sr.args[2]) == "BoundingBox":
                errors.append(f"IfcBuilding #{b.id} ({b_label}) has forbidden BoundingBox representation")
              if _unwrap_str(sr.args[1]) == "Body":
                body_reps.append(sr)
        if not body_reps:
          errors.append(f"IfcBuilding #{b.id} ({b_label}) has no 'Body' IfcShapeRepresentation")
        else:
          sr = body_reps[0]
          if subcontexts and (not isinstance(sr.args[0], StepRef) or sr.args[0].id not in subcontexts):
            errors.append(
                f"IfcShapeRepresentation #{sr.id} for {b_label} must reference Body IfcGeometricRepresentationSubContext"
            )
          if _unwrap_str(sr.args[2]) != "SweptSolid":
            errors.append(f"IfcShapeRepresentation #{sr.id} for {b_label} must have RepresentationType 'SweptSolid'")
          items = sr.args[3] if isinstance(sr.args[3], tuple) else ()
          solids = [
              doc.entities[iref.id]
              for iref in items
              if isinstance(iref, StepRef)
              and iref.id in doc.entities
              and doc.entities[iref.id].type_name == "IFCEXTRUDEDAREASOLID"
          ]
          if not solids:
            errors.append(f"IfcShapeRepresentation #{sr.id} for {b_label} has no IfcExtrudedAreaSolid")
          else:
            solid = solids[0]
            depth = _unwrap_num(solid.args[3]) if len(solid.args) >= 4 else None
            if depth is None or depth <= 0:
              errors.append(f"IfcExtrudedAreaSolid #{solid.id} for {b_label} must have positive Depth")
            if not isinstance(solid.args[2], StepRef) or solid.args[2].id not in doc.entities or doc.entities[solid.args[2].id].type_name != "IFCDIRECTION":
              errors.append(f"IfcExtrudedAreaSolid #{solid.id} for {b_label} missing IfcDirection")
            if not isinstance(solid.args[0], StepRef) or solid.args[0].id not in doc.entities:
              errors.append(f"IfcExtrudedAreaSolid #{solid.id} for {b_label} missing SweptArea profile")
            else:
              prof = doc.entities[solid.args[0].id]
              local_pts, footprint_area, prof_errs = _extract_profile_footprint(doc, prof)
              errors.extend(prof_errs)
              if local_pts and not prof_errs:
                world_pts = _building_world_footprint(doc, b, solid, local_pts, prof)
                footprint_area = _polygon_area(world_pts)
                building_footprints.append((b_label or f"#{b.id}", world_pts))
              solid_z = _solid_z_range(doc, b, solid)

    # DCD_Layout pset check
    dcd_layout = psets_by_target.get(b.id, {}).get("DCD_Layout")
    if dcd_layout is None:
      errors.append(f"IfcBuilding #{b.id} ({b_label}) missing DCD_Layout property set")
      continue

    for req_key, allowed_types in (
        ("LayoutId", ("IFCTEXT", "IFCLABEL")),
        ("LayoutType", ("IFCTEXT", "IFCLABEL")),
        ("Phase", ("IFCINTEGER",)),
    ):
      if req_key not in dcd_layout:
        errors.append(f"IfcBuilding #{b.id} ({b_label}) DCD_Layout missing {req_key}")
      else:
        ptype, pval = dcd_layout[req_key]
        if ptype not in allowed_types:
          errors.append(
              f"IfcBuilding #{b.id} ({b_label}) DCD_Layout.{req_key} has type {ptype}, expected {allowed_types}"
          )
        if req_key == "LayoutId":
          lid = _unwrap_str(pval)
          if not lid or lid != b_label:
            errors.append(
                f"IfcBuilding #{b.id} Name {b_label!r} does not match DCD_Layout.LayoutId {lid!r}"
            )
          if lid:
            if lid.upper().startswith("EX_"):
              errors.append(f"Unknown example identifier {lid!r} in DCD_Layout.LayoutId")
            if lid in seen_layout_ids:
              errors.append(f"Duplicate DCD_Layout.LayoutId {lid!r}")
            seen_layout_ids.add(lid)

    if program_spec is not None:
      lid_val = _unwrap_str(dcd_layout["LayoutId"][1]) if "LayoutId" in dcd_layout else None
      ltype_val = _unwrap_str(dcd_layout["LayoutType"][1]) if "LayoutType" in dcd_layout else None
      phase_val = _unwrap_num(dcd_layout["Phase"][1]) if "Phase" in dcd_layout else None
      spec = program_spec.get(lid_val or b_label or "")
      if spec is None:
        errors.append(
            f"IfcBuilding #{b.id} ({b_label}) LayoutId {lid_val!r} not found in agent_view.json program"
        )
      else:
        expected_type = spec.get("type")
        if expected_type and ltype_val != expected_type:
          errors.append(
              f"IfcBuilding #{b.id} ({b_label}) DCD_Layout.LayoutType={ltype_val!r} does not match expected program type {expected_type!r}"
          )
        expected_phase = spec.get("phase")
        if expected_phase is not None and (phase_val is None or int(phase_val) != int(expected_phase)):
          errors.append(
              f"IfcBuilding #{b.id} ({b_label}) DCD_Layout.Phase={phase_val!r} does not match expected program phase {expected_phase!r}"
          )
        min_area = spec.get("min_area_m2")
        if min_area is not None and footprint_area is not None and footprint_area + 1e-6 < float(min_area):
          errors.append(
              f"IfcBuilding #{b.id} ({b_label}) measured footprint area {footprint_area:.2f} m^2 is below program min_area_m2 {min_area}"
          )

    # Storeys and GFA check
    storey_ents = [
        doc.entities[cid]
        for cid in aggregates.get(b.id, [])
        if cid in doc.entities and doc.entities[cid].type_name == "IFCBUILDINGSTOREY"
    ]
    if storeyed_ids is not None:
      is_storeyed = (b_label in storeyed_ids)
    else:
      is_storeyed = (len(storey_ents) > 0 or "GrossFloorAreaM2" in dcd_layout)

    if is_storeyed:
      n_storeys = len(storey_ents)
      if not storey_ents:
        errors.append(f"IfcBuilding #{b.id} ({b_label}) missing IfcBuildingStorey entities")
      else:
        elevs: list[float] = []
        for st in storey_ents:
          ev = _unwrap_num(st.args[9]) if len(st.args) >= 10 else None
          if ev is None:
            errors.append(f"IfcBuildingStorey #{st.id} ({b_label}) missing Elevation")
          else:
            elevs.append(ev)
            if solid_z is not None and not (solid_z[0] - 0.5 <= ev <= solid_z[1] + 0.5):
              errors.append(
                  f"IfcBuildingStorey #{st.id} ({b_label}) elevation {ev} outside solid z-range {solid_z}"
              )
        if len(elevs) != len(set(elevs)):
          errors.append(f"IfcBuilding #{b.id} ({b_label}) has duplicate storey elevations")
        if solid_z is not None and solid_z[0] <= 0.0 <= solid_z[1] and 0.0 not in elevs:
          errors.append(f"IfcBuilding #{b.id} ({b_label}) missing ground storey at elevation 0.0")

      if "GrossFloorAreaM2" not in dcd_layout:
        errors.append(f"IfcBuilding #{b.id} ({b_label}) DCD_Layout missing GrossFloorAreaM2")
      else:
        gfa_type, gfa_val = dcd_layout["GrossFloorAreaM2"]
        if gfa_type != "IFCREAL":
          errors.append(f"IfcBuilding #{b.id} ({b_label}) GrossFloorAreaM2 must be IFCREAL, got {gfa_type}")
        elif footprint_area is not None:
          declared = _unwrap_num(gfa_val) or 0.0
          expected_gfa = footprint_area * n_storeys
          if n_storeys == 0:
            errors.append(
                f"IfcBuilding #{b.id} ({b_label}) GrossFloorAreaM2={declared:.2f} m^2 mismatches measured_area={footprint_area:.2f} m^2 * 0 storeys = 0.00 m^2"
            )
          elif expected_gfa <= 0 or abs(declared - expected_gfa) / expected_gfa > 0.01:
            errors.append(
                f"IfcBuilding #{b.id} ({b_label}) GrossFloorAreaM2={declared:.2f} m^2 mismatches measured_area={footprint_area:.2f} m^2 * {n_storeys} storeys = {expected_gfa:.2f} m^2 (>1% tolerance)"
            )
          if program_spec is not None:
            spec = program_spec.get(b_label or "")
            min_gfa = spec.get("min_gfa_m2") if spec else None
            if min_gfa is not None and expected_gfa + 1e-6 < float(min_gfa):
              errors.append(
                  f"IfcBuilding #{b.id} ({b_label}) measured GFA {expected_gfa:.2f} m^2 ({footprint_area:.2f} m^2 * {n_storeys} storeys) is below program min_gfa_m2 {min_gfa}"
              )

  if required_buildings:
    for req in required_buildings:
      count = building_names_seen.get(req, 0)
      if count == 0:
        errors.append(f"Missing required building {req}")
      elif count > 1:
        errors.append(f"Expected 1 IfcBuilding for {req!r}, found {count}")

  if parcel and building_footprints:
    all_pts = [pt for _, fp in building_footprints for pt in fp]
    if all_pts:
      xs = [p[0] for p in all_pts]
      ys = [p[1] for p in all_pts]
      scene_ext = max(max(xs) - min(xs), max(ys) - min(ys))
      pxs = [float(p[0]) for p in parcel]
      pys = [float(p[1]) for p in parcel]
      parcel_ext = max(max(pxs) - min(pxs), max(pys) - min(pys))
      if parcel_ext > 0 and not (parcel_ext / 5.0 <= scene_ext <= parcel_ext * 5.0):
        errors.append(
            f"Scene extent {scene_ext:.2f} m is implausible for parcel extent {parcel_ext:.2f} m (expected within 5x)"
        )

  # DCD_Networks on IfcSite
  if len(sites) == 1:
    if "DCD_Networks" in psets_by_target and len(pset_targets.get("DCD_Networks", [])) > 0:
      pass
    site_psets = psets_by_target.get(sites[0].id, {})
    dcd_net = site_psets.get("DCD_Networks")
    if dcd_net is None:
      if any(t != sites[0].id for t in pset_targets.get("DCD_Networks", [])):
        errors.append("DCD_Networks must be attached to IfcSite, not another entity")
      else:
        errors.append("IfcSite missing DCD_Networks property set")
    elif "json" not in dcd_net:
      errors.append("DCD_Networks missing 'json' property")
    else:
      jtype, jval = dcd_net["json"]
      if jtype not in ("IFCTEXT", "IFCLABEL"):
        errors.append(f"DCD_Networks.json must be IFCTEXT/IFCLABEL, got {jtype}")
      raw_json = _unwrap_str(jval) or ""
      try:
        net_data = json.loads(raw_json)
        if not isinstance(net_data, dict) or not isinstance(net_data.get("networks"), list) or not isinstance(net_data.get("graph"), dict):
          errors.append("DCD_Networks.json must be an object with 'networks' (list) and 'graph' (dict)")
        else:
          net_ids = {n.get("id") for n in net_data["networks"] if isinstance(n, dict) and n.get("id")}
          for nid in net_ids:
            if str(nid).upper().startswith("EX_"):
              errors.append(f"Unknown example identifier {nid!r} in DCD_Networks.networks")
          nodes = set(net_data["graph"].get("nodes") or [])
          for node_id in nodes:
            if str(node_id).upper().startswith("EX_"):
              errors.append(f"Unknown example identifier {node_id!r} in DCD_Networks.graph.nodes")
          for edge in net_data["graph"].get("edges") or []:
            if not isinstance(edge, dict):
              continue
            if edge.get("u") not in nodes or edge.get("v") not in nodes:
              errors.append(f"DCD_Networks graph edge {edge!r} references unknown node")
            via = edge.get("via")
            if via is not None and via not in net_ids:
              errors.append(f"DCD_Networks graph edge {edge!r} references unknown network via={via!r}")
          # Road clearance check matching geobench/schemas.py:road_clear_of_buildings
          for net in net_data["networks"]:
            if not isinstance(net, dict) or net.get("type") != "road":
              continue
            net_id = str(net.get("id") or "<unnamed>")
            raw_geom = net.get("geom")
            if not isinstance(raw_geom, list) or len(raw_geom) < 2:
              errors.append(f"road {net_id} has invalid geom (need >= 2 points)")
              continue
            try:
              line = [(float(p[0]), float(p[1])) for p in raw_geom]
            except (TypeError, ValueError, IndexError):
              errors.append(f"road {net_id} has malformed geom coordinates")
              continue
            for b_id, fp in building_footprints:
              if len(fp) >= 3 and _polyline_poly_dist(line, fp) == 0.0:
                errors.append(f"road {net_id} crosses {b_id}")
      except ValueError as exc:
        errors.append(f"DCD_Networks.json invalid JSON: {exc}")

  return {"passed": len(errors) == 0, "errors": errors, "warnings": warnings}


def validate_geometry(ifc_path: str, parcel: list[list[float]] | None = None) -> dict[str, Any]:
  """Runs geometry tessellation checks when IfcOpenShell + Shapely are available."""
  try:
    import ifcopenshell  # type: ignore
    import ifcopenshell.geom  # type: ignore
    import ifcopenshell.util.unit  # type: ignore
    import numpy as np  # type: ignore
    from shapely.geometry import Polygon  # type: ignore
    from shapely.ops import unary_union  # type: ignore
  except ImportError:
    return {
        "passed": False,
        "verified": False,
        "errors": [],
        "warnings": ["ifcopenshell/shapely not available in this environment; geometry tessellation skipped"],
    }

  errors: list[str] = []
  warnings: list[str] = []
  try:
    model = ifcopenshell.open(ifc_path)
    scale = ifcopenshell.util.unit.calculate_unit_scale(model)
    if abs(scale - 1.0) > 1e-9:
      errors.append(f"Unit scale is {scale} m, expected 1.0 m")
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    all_xy = []
    parcel_poly = Polygon(parcel) if parcel else None
    for b in model.by_type("IfcBuilding"):
      name = b.Name or b.GlobalId
      try:
        shape = ifcopenshell.geom.create_shape(settings, b)
      except Exception as exc:  # noqa: BLE001
        errors.append(f"{name}: no tessellatable Body: {exc}")
        continue
      verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
      faces = np.array(shape.geometry.faces, dtype=int).reshape(-1, 3)
      tris = []
      for i, j, k in faces:
        t = verts[[i, j, k]][:, :2]
        a = ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0])) / 2.0
        if abs(a) > 1e-10:
          tris.append(Polygon(t).buffer(0))
      merged = unary_union(tris) if tris else Polygon()
      if merged.geom_type != "Polygon" or merged.is_empty:
        errors.append(f"{name}: footprint is {merged.geom_type}, expected single Polygon")
      elif merged.interiors:
        errors.append(f"{name}: footprint has holes")
      elif parcel_poly is not None and not parcel_poly.buffer(1e-6).contains(merged):
        errors.append(f"{name}: footprint extends outside parcel")
      all_xy.append(verts[:, :2])
  except Exception as exc:  # noqa: BLE001
    errors.append(f"Geometry validation error: {exc}")

  return {"passed": len(errors) == 0, "verified": True, "errors": errors, "warnings": warnings}


def validate_engineering(
    text: str,
    agent_view: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Checks engineering/program requirements against `agent_view.json` when provided."""
  if not agent_view:
    return {
        "passed": False,
        "verified": False,
        "requirements_passed": 0,
        "requirements_total": 17,
        "errors": [],
        "warnings": ["agent_view.json not provided; engineering checks skipped"],
    }

  errors: list[str] = []
  warnings: list[str] = []
  program = agent_view.get("program") or []
  required_ids = [item["id"] for item in program if isinstance(item, dict) and item.get("id")]
  storeyed_ids = {
      item["id"]
      for item in program
      if isinstance(item, dict) and item.get("id") and item.get("min_gfa_m2") is not None
  }
  struct = validate_structural(text, required_buildings=required_ids, storeyed_ids=storeyed_ids)
  errors.extend(struct["errors"])
  warnings.append(
      "Full 17-constraint geometric/noise/wetland/routing evaluation requires the task evaluator; structural program & network presence checked"
  )
  return {
      "passed": False,
      "verified": False,
      "requirements_passed": 0,
      "requirements_total": 17,
      "errors": errors,
      "warnings": warnings,
  }


def validate_file(
    ifc_path: str,
    agent_view_path: str | None = None,
) -> dict[str, Any]:
  """Runs structural, geometry, and engineering validation on `ifc_path`."""
  text = Path(ifc_path).read_text(encoding="utf-8", errors="replace")
  agent_view = None
  required_buildings = None
  storeyed_ids = None
  program_spec = None
  parcel = None
  missing_av_warn = None
  if agent_view_path:
    if Path(agent_view_path).is_file():
      agent_view = json.loads(Path(agent_view_path).read_text(encoding="utf-8"))
      program = agent_view.get("program") or []
      program_spec = {
          p["id"]: p for p in program if isinstance(p, dict) and p.get("id")
      }
      required_buildings = list(program_spec.keys())
      storeyed_ids = {
          p["id"]
          for p in program
          if isinstance(p, dict) and p.get("id") and p.get("min_gfa_m2") is not None
      }
      parcel = (agent_view.get("site") or {}).get("parcel")
    else:
      missing_av_warn = (
          f"agent_view.json not found at {agent_view_path!r}; program-specific checks skipped"
      )

  structural = validate_structural(
      text,
      required_buildings=required_buildings,
      storeyed_ids=storeyed_ids,
      program_spec=program_spec,
      parcel=parcel,
  )
  if missing_av_warn and missing_av_warn not in structural["warnings"]:
    structural["warnings"].append(missing_av_warn)
  geometry = validate_geometry(ifc_path, parcel=parcel)
  engineering = validate_engineering(text, agent_view=agent_view)
  return {
      "file": ifc_path,
      "structural": structural,
      "geometry": geometry,
      "engineering": engineering,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Validate an IFC4 deliverable.")
  parser.add_argument("ifc_path", help="Path to the IFC file to validate.")
  parser.add_argument("--agent-view", default=None, help="Optional path to agent_view.json.")
  args = parser.parse_args(argv)
  report = validate_file(args.ifc_path, agent_view_path=args.agent_view)
  print(json.dumps(report, indent=2))
  if not report["structural"]["passed"]:
    return 1
  if report["geometry"]["verified"] and not report["geometry"]["passed"]:
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
