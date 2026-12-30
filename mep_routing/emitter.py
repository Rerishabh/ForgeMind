"""Emit self-contained `output/solution.py` scripts (ifcopenshell + numpy only)."""
from __future__ import annotations

import json
from pathlib import Path

from .layout import HallLayout
from .router import RouteSegment, plan_routes

_TEMPLATE = '''"""Self-contained IFC4 data-hall MEP model builder (no external data reads)."""
from __future__ import annotations

import sys
from pathlib import Path

import ifcopenshell
import ifcopenshell.api
import numpy as np

MM_PER_M = 1000.0
FACING_ANGLES = {"NORTH": 0.0, "EAST": 270.0, "SOUTH": 180.0, "WEST": 90.0}
_run = ifcopenshell.api.run

HALL_POLYGON_MM = __HALL_POLYGON__
HALL_MIN_Z_MM = __HALL_MIN_Z__
HALL_HEIGHT_MM = __HALL_HEIGHT__
BOX_ELEMENTS = __BOX_ELEMENTS__


def _translation_mm(x_mm: float, y_mm: float, z_mm: float = 0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (float(x_mm), float(y_mm), float(z_mm))
    return m


def _rotation_z(degrees: float) -> np.ndarray:
    r = np.radians(float(degrees))
    c, s = np.cos(r), np.sin(r)
    m = np.eye(4)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def _mm_matrix_to_ifc(matrix_mm: np.ndarray) -> np.ndarray:
    out = np.array(matrix_mm, dtype=float, copy=True)
    out[:3, 3] = out[:3, 3] / MM_PER_M
    return out


def _polyline_profile(model, points_mm):
    pts = list(points_mm)
    if pts[0] != pts[-1]:
        pts = pts + [pts[0]]
    poly = model.create_entity(
        "IfcPolyline",
        Points=[model.create_entity("IfcCartesianPoint", Coordinates=(float(x), float(y))) for x, y in pts],
    )
    return model.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA", OuterCurve=poly)


def _extrude(model, body_ctx, profile, height_mm: float):
    solid = model.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        Position=model.create_entity(
            "IfcAxis2Placement3D",
            Location=model.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, 0.0)),
        ),
        ExtrudedDirection=model.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)),
        Depth=float(height_mm),
    )
    return model.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=body_ctx,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )


def _place(model, product, x_mm: float, y_mm: float, z_mm: float = 0.0, rotation_deg: float = 0.0, pivot_mm=None):
    mat = _translation_mm(x_mm, y_mm, z_mm)
    if rotation_deg:
        if pivot_mm is not None:
            px, py = pivot_mm
            mat = mat @ _translation_mm(px, py, 0.0) @ _rotation_z(rotation_deg) @ _translation_mm(-px, -py, 0.0)
        else:
            mat = mat @ _rotation_z(rotation_deg)
    _run("geometry.edit_object_placement", model, product=product, matrix=_mm_matrix_to_ifc(mat))


def build_model(out_path: str | Path) -> Path:
    model = _run("project.create_file", version="IFC4")
    project = _run("root.create_entity", model, ifc_class="IfcProject", name="DC Model")
    _run("unit.assign_unit", model, length={"is_metric": True, "raw": "MILLIMETERS"})
    ctx = _run("context.add_context", model, context_type="Model")
    body = _run("context.add_context", model, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx)

    site = _run("root.create_entity", model, ifc_class="IfcSite", name="SITE")
    building = _run("root.create_entity", model, ifc_class="IfcBuilding", name="DC-01")
    storey = _run("root.create_entity", model, ifc_class="IfcBuildingStorey", name="LEVEL 1")
    hall = _run("root.create_entity", model, ifc_class="IfcSpace", name="DATA HALL 1")
    _run("aggregate.assign_object", model, products=[site], relating_object=project)
    _run("aggregate.assign_object", model, products=[building], relating_object=site)
    _run("aggregate.assign_object", model, products=[storey], relating_object=building)
    _run("aggregate.assign_object", model, products=[hall], relating_object=storey)

    _run("geometry.assign_representation", model, product=hall, representation=_extrude(model, body, _polyline_profile(model, HALL_POLYGON_MM), HALL_HEIGHT_MM))
    _place(model, hall, 0.0, 0.0, HALL_MIN_Z_MM)

    for el in BOX_ELEMENTS:
        prod = _run("root.create_entity", model, ifc_class=el["ifc_class"], name=el["name"])
        if el.get("predefined_type") is not None:
            prod.PredefinedType = el["predefined_type"]
        if el.get("object_type") is not None:
            prod.ObjectType = el["object_type"]
        _run("spatial.assign_container", model, products=[prod], relating_structure=hall)

        w, d, h = el["w"], el["d"], el["h"]
        rot = el.get("rot", 0.0)
        swap = abs(rot % 180.0 - 90.0) < 1.0
        lw, ld = (d, w) if swap else (w, d)
        px = el["x"] + w / 2.0 - lw / 2.0
        py = el["y"] + d / 2.0 - ld / 2.0
        pts = el.get("poly") or [(0.0, 0.0), (lw, 0.0), (lw, ld), (0.0, ld)]
        _run("geometry.assign_representation", model, product=prod, representation=_extrude(model, body, _polyline_profile(model, pts), h))
        _place(model, prod, px, py, el["z"], rotation_deg=rot, pivot_mm=(lw / 2.0, ld / 2.0))

        for pname, props in (el.get("psets") or {}).items():
            pset = _run("pset.add_pset", model, product=prod, name=pname)
            _run("pset.edit_pset", model, pset=pset, properties=props)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.write(str(out))
    return out


if __name__ == "__main__":
    dest = sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc"
    build_model(dest)
'''

_ROUTE_IFC_TYPES = {
    "cable_tray": ("IfcCableCarrierSegment", "CABLETRAYSEGMENT"),
    "busway": ("IfcCableSegment", "BUSBARSEGMENT"),
    "chw_pipe": ("IfcPipeSegment", "RIGIDSEGMENT"),
}


def _collect_elements(layout: HallLayout, segments: list[RouteSegment]) -> list[dict]:
    from .ifc_writer import FACING_ANGLES

    items: list[dict] = []
    poly = [list(p) for p in layout.hall_polygon_mm]
    for rf in layout.raised_floors:
        items.append({"ifc_class": "IfcCovering", "predefined_type": "FLOORING", "name": rf.name, "x": 0.0, "y": 0.0, "z": rf.z_mm, "w": rf.width_mm, "d": rf.depth_mm, "h": rf.height_mm, "poly": poly})
    for c in layout.columns:
        items.append({"ifc_class": "IfcColumn", "name": c.name, "x": c.x_mm, "y": c.y_mm, "z": c.z_mm, "w": c.width_mm, "d": c.depth_mm, "h": c.height_mm})
    for ct in layout.containment:
        items.append({"ifc_class": "IfcCovering", "predefined_type": "CLADDING", "name": ct.name, "x": ct.x_mm, "y": ct.y_mm, "z": ct.z_mm, "w": ct.width_mm, "d": ct.depth_mm, "h": ct.height_mm})
    for r in layout.racks:
        items.append({
            "ifc_class": "IfcFurniture", "predefined_type": "USERDEFINED", "object_type": "Rack", "name": r.name,
            "x": r.x_mm, "y": r.y_mm, "z": r.z_mm, "w": r.width_mm, "d": r.depth_mm, "h": r.height_mm, "rot": FACING_ANGLES[r.facing],
            "psets": {"Pset_DCM_Rack": {"RackUnits": int(r.rack_units), "WidthMM": float(r.width_mm), "DepthMM": float(r.depth_mm), "TileCoordinate": r.tile_coordinate, "RowId": r.row_id, "FacingDirection": r.facing, "CabinetType": r.cabinet_type}},
        })
    for u in layout.crahs:
        items.append({
            "ifc_class": "IfcUnitaryEquipment", "predefined_type": "AIRCONDITIONINGUNIT", "name": u.name,
            "x": u.x_mm, "y": u.y_mm, "z": u.z_mm, "w": u.width_mm, "d": u.depth_mm, "h": u.height_mm, "rot": FACING_ANGLES[u.facing],
            "psets": {"Pset_DCM_Cooling": {"CapacityKW": float(u.capacity_kw), "AirflowM3H": float(u.airflow_m3h), "FacingDirection": u.facing, "Placement": u.placement}},
        })
    for p in layout.pdus:
        items.append({
            "ifc_class": "IfcElectricDistributionBoard", "predefined_type": "DISTRIBUTIONBOARD", "name": p.name,
            "x": p.x_mm, "y": p.y_mm, "z": p.z_mm, "w": p.width_mm, "d": p.depth_mm, "h": p.height_mm, "rot": FACING_ANGLES[p.facing],
            "psets": {"Pset_DCM_Power": {"RatingKVA": float(p.rating_kva), "ServesRow": p.serves_row, "FacingDirection": p.facing}},
        })
    for sp in layout.sprinklers:
        items.append({"ifc_class": "IfcFireSuppressionTerminal", "predefined_type": "SPRINKLER", "name": sp.name, "x": sp.x_mm, "y": sp.y_mm, "z": sp.z_mm, "w": sp.body_mm, "d": sp.body_mm, "h": sp.body_mm})
    for seg in segments:
        lo, hi = seg.box_min_max
        cls, pre = _ROUTE_IFC_TYPES[seg.kind]
        items.append({
            "ifc_class": cls, "predefined_type": pre, "name": seg.name,
            "x": lo[0], "y": lo[1], "z": lo[2], "w": hi[0] - lo[0], "d": hi[1] - lo[1], "h": hi[2] - lo[2],
            "psets": {"Pset_DCM_Route": {"Service": seg.service, "Axis": seg.axis, "LengthMM": float(seg.length_mm)}},
        })
    return items


def emit_solution_script(layout: HallLayout, out_script_path: str | Path, segments: list[RouteSegment] | None = None) -> Path:
    """Route `layout` (unless `segments` supplied) and emit a standalone `solution.py`."""
    segs = segments if segments is not None else plan_routes(layout)
    elements = _collect_elements(layout, segs)
    src = (
        _TEMPLATE
        .replace("__HALL_POLYGON__", repr([list(p) for p in layout.hall_polygon_mm]))
        .replace("__HALL_MIN_Z__", repr(float(layout.hall_min_mm[2])))
        .replace("__HALL_HEIGHT__", repr(float(layout.hall_height_mm)))
        .replace("__BOX_ELEMENTS__", json.dumps(elements, separators=(",", ":")))
    )
    out = Path(out_script_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(src, encoding="utf-8")
    return out
