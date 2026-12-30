"""Constraint-first 2.5D multi-tier rectilinear MEP router."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import ifcopenshell

from .checker import (
    CLEAR_HEIGHT_MM,
    DEDICATED_ELECTRICAL_SPACE_MM,
    EPS_MM,
    POWER_TELECOM_SEPARATION_MM,
    SERVICE_REACH_MM,
    SPRINKLER_CLEARANCE_MM,
    SPRINKLER_OBSTRUCTION_OFFSET_MAX_MM,
    SPRINKLER_OBSTRUCTION_ZONE_MM,
    TRAY_BELOW_TILE_MM,
)
from .ifc_writer import IfcFitoutBuilder, build_fitout_ifc
from .layout import HallLayout


@dataclass(frozen=True)
class RouteSegment:
    kind: str  # "cable_tray" | "busway" | "chw_pipe"
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    length_mm: float
    width_mm: float
    height_mm: float
    axis: str  # "X" | "Y" | "Z"
    service: str  # "telecom" | "power" | "chilled_water"

    @property
    def box_min_max(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if self.axis == "X":
            dx, dy, dz = self.length_mm, self.width_mm, self.height_mm
        elif self.axis == "Y":
            dx, dy, dz = self.width_mm, self.length_mm, self.height_mm
        else:
            dx, dy, dz = self.width_mm, self.height_mm, self.length_mm
        return (self.x_mm, self.y_mm, self.z_mm), (self.x_mm + dx, self.y_mm + dy, self.z_mm + dz)


def _overlaps_box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    b_lo: tuple[float, float, float],
    b_hi: tuple[float, float, float],
    tol: float = 2.0,
) -> bool:
    return all(min(hi[i], b_hi[i]) - max(lo[i], b_lo[i]) > tol for i in range(3))


def _segment_valid(
    seg: RouteSegment,
    layout: HallLayout,
    *,
    allow_pdu_space: bool = True,
) -> bool:
    lo, hi = seg.box_min_max

    # Hall bounds (Z >= structural_slab_top, Z <= ceiling_soffit, XY inside hall)
    if lo[0] < layout.hall_min_mm[0] - EPS_MM or hi[0] > layout.hall_max_mm[0] + EPS_MM:
        return False
    if lo[1] < layout.hall_min_mm[1] - EPS_MM or hi[1] > layout.hall_max_mm[1] + EPS_MM:
        return False
    if lo[2] < layout.structural_slab_top_mm - EPS_MM or hi[2] > layout.ceiling_soffit_mm + EPS_MM:
        return False

    # Hard clash check against all fit-out elements (except raised_floor)
    obstacles: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for c in layout.columns:
        obstacles.append(((c.x_mm, c.y_mm, c.z_mm), (c.x_mm + c.width_mm, c.y_mm + c.depth_mm, c.z_mm + c.height_mm)))
    for r in layout.racks:
        obstacles.append(((r.x_mm, r.y_mm, r.z_mm), (r.x_mm + r.width_mm, r.y_mm + r.depth_mm, r.z_mm + r.height_mm)))
    for u in layout.crahs:
        obstacles.append(((u.x_mm, u.y_mm, u.z_mm), (u.x_mm + u.width_mm, u.y_mm + u.depth_mm, u.z_mm + u.height_mm)))
    for p in layout.pdus:
        obstacles.append(((p.x_mm, p.y_mm, p.z_mm), (p.x_mm + p.width_mm, p.y_mm + p.depth_mm, p.z_mm + p.height_mm)))
    for ct in layout.containment:
        obstacles.append(((ct.x_mm, ct.y_mm, ct.z_mm), (ct.x_mm + ct.width_mm, ct.y_mm + ct.depth_mm, ct.z_mm + ct.height_mm)))
    for sp in layout.sprinklers:
        obstacles.append(((sp.x_mm, sp.y_mm, sp.z_mm), (sp.x_mm + sp.body_mm, sp.y_mm + sp.body_mm, sp.z_mm + sp.body_mm)))

    for o_lo, o_hi in obstacles:
        if _overlaps_box(lo, hi, o_lo, o_hi, tol=2.0):
            return False

    # PDU dedicated space (CHW only)
    if not allow_pdu_space:
        for p in layout.pdus:
            p_lo = (p.x_mm, p.y_mm, p.z_mm + p.height_mm)
            p_hi = (p.x_mm + p.width_mm, p.y_mm + p.depth_mm, p.z_mm + p.height_mm + DEDICATED_ELECTRICAL_SPACE_MM)
            if _overlaps_box(lo, hi, p_lo, p_hi, tol=EPS_MM):
                return False

    # Overhead clear height (for segments above floor)
    if lo[2] > layout.hall_min_mm[2] + EPS_MM:
        if lo[2] - layout.hall_min_mm[2] < CLEAR_HEIGHT_MM - EPS_MM:
            return False

    # Sprinkler clearance (460 mm directly below) and 3x/610 mm obstruction offset
    w_horiz = min(hi[0] - lo[0], hi[1] - lo[1])
    req_off = min(3.0 * w_horiz, SPRINKLER_OBSTRUCTION_OFFSET_MAX_MM)
    for sp in layout.sprinklers:
        s_lo = (sp.x_mm, sp.y_mm, sp.z_mm)
        s_hi = (sp.x_mm + sp.body_mm, sp.y_mm + sp.body_mm, sp.z_mm + sp.body_mm)
        if hi[2] <= sp.z_mm + EPS_MM:
            # Direct plan overlap check
            if min(hi[0], s_hi[0]) - max(lo[0], s_lo[0]) > EPS_MM and min(hi[1], s_hi[1]) - max(lo[1], s_lo[1]) > EPS_MM:
                if sp.z_mm - hi[2] < SPRINKLER_CLEARANCE_MM - EPS_MM:
                    return False
        if hi[2] >= sp.z_mm - SPRINKLER_OBSTRUCTION_ZONE_MM - EPS_MM and lo[2] <= sp.z_mm:
            gap = max(max(s_lo[i] - hi[i], lo[i] - s_hi[i]) for i in (0, 1))
            if gap < req_off - EPS_MM:
                return False

    return True


def plan_routes(layout: HallLayout) -> list[RouteSegment]:
    """Plan clash-free, compliant multi-tier rectilinear routes for `layout`."""
    ct_spec = layout.services["cable_tray"]
    bw_spec = layout.services["busway"]
    chw_spec = layout.services["chw_pipe"]

    # West-strip underfloor N-S trunk X positions (separated by >= 300 mm tray-busway)
    x_tray = 200.0
    x_bus = x_tray + ct_spec.width_mm + POWER_TELECOM_SEPARATION_MM  # 1183.0
    x_chw = x_bus + bw_spec.width_mm + 100.0  # 1411.0

    # Underfloor Z: top at - (floor_thk + 20 mm) = -55.0 mm
    uf_top = -(layout.access_floor_thickness_mm + TRAY_BELOW_TILE_MM)
    oh_z = CLEAR_HEIGHT_MM + 20.0  # 2620.0 mm bottom

    # Group racks by RowId and sort south-to-north
    rows: dict[str, list[Any]] = {}
    for r in layout.racks:
        rows.setdefault(r.row_id, []).append(r)
    row_boxes = []
    for rid, rlist in rows.items():
        row_boxes.append({
            "row_id": rid,
            "x_min": min(r.x_mm for r in rlist),
            "x_max": max(r.x_mm + r.width_mm for r in rlist),
            "y_min": min(r.y_mm for r in rlist),
            "y_max": max(r.y_mm + r.depth_mm for r in rlist),
        })
    row_boxes.sort(key=lambda b: b["y_min"])

    # Pair consecutive rows into shared service corridors
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    i = 0
    while i < len(row_boxes):
        if i + 1 < len(row_boxes):
            pairs.append((row_boxes[i], row_boxes[i + 1]))
            i += 2
        else:
            pairs.append((row_boxes[i], None))
            i += 1

    segments: list[RouteSegment] = []
    branch_ys: dict[str, list[float]] = {"cable_tray": [], "busway": [], "chw_pipe": []}

    for idx, (r0, r1) in enumerate(pairs, 1):
        x_end = max(r0["x_max"], r1["x_max"] if r1 else r0["x_max"])
        y_lo = max(r0["y_min"] - SERVICE_REACH_MM, (r1["y_min"] - SERVICE_REACH_MM) if r1 else -1e9)
        y_hi = min(r0["y_max"] + SERVICE_REACH_MM, (r1["y_max"] + SERVICE_REACH_MM) if r1 else 1e9)
        y_mid = (r0["y_max"] + (r1["y_min"] if r1 else r0["y_min"])) / 2.0

        # Search for valid (y_chw, y_tray, y_bus) triplet in [y_lo, y_hi]
        best_triplet: tuple[float, float, float] | None = None
        best_score = 1e18
        total_w = chw_spec.width_mm + 100.0 + ct_spec.width_mm + POWER_TELECOM_SEPARATION_MM + bw_spec.width_mm
        y_cur = max(layout.hall_min_mm[1] + 200.0, y_lo)
        while y_cur + total_w <= min(layout.hall_max_mm[1] - 200.0, y_hi) + 1e-6:
            y_c = round(y_cur, 1)
            y_t = round(y_c + chw_spec.width_mm + 100.0, 1)
            y_b = round(y_t + ct_spec.width_mm + POWER_TELECOM_SEPARATION_MM, 1)

            seg_c = RouteSegment("chw_pipe", f"CHW-B{idx:02d}", x_chw, y_c, oh_z, x_end - x_chw, chw_spec.width_mm, chw_spec.height_mm, "X", "chilled_water")
            seg_t = RouteSegment("cable_tray", f"CT-B{idx:02d}", x_tray, y_t, oh_z, x_end - x_tray, ct_spec.width_mm, ct_spec.height_mm, "X", "telecom")
            seg_b = RouteSegment("busway", f"BW-B{idx:02d}", x_bus, y_b, oh_z, x_end - x_bus, bw_spec.width_mm, bw_spec.height_mm, "X", "power")
            ris_c = RouteSegment("chw_pipe", f"CHW-R{idx:02d}", x_chw, y_c, uf_top, oh_z - uf_top, chw_spec.width_mm, chw_spec.height_mm, "Z", "chilled_water")
            ris_t = RouteSegment("cable_tray", f"CT-R{idx:02d}", x_tray, y_t, uf_top, oh_z - uf_top, ct_spec.width_mm, ct_spec.height_mm, "Z", "telecom")
            ris_b = RouteSegment("busway", f"BW-R{idx:02d}", x_bus, y_b, uf_top, oh_z - uf_top, bw_spec.width_mm, bw_spec.height_mm, "Z", "power")

            ok = (
                _segment_valid(seg_c, layout, allow_pdu_space=False)
                and _segment_valid(ris_c, layout, allow_pdu_space=False)
                and _segment_valid(seg_t, layout, allow_pdu_space=True)
                and _segment_valid(ris_t, layout, allow_pdu_space=True)
                and _segment_valid(seg_b, layout, allow_pdu_space=True)
                and _segment_valid(ris_b, layout, allow_pdu_space=True)
            )
            if ok:
                dist_mid = abs((y_c + total_w / 2.0) - y_mid)
                if dist_mid < best_score:
                    best_score = dist_mid
                    best_triplet = (y_c, y_t, y_b)
            y_cur += 50.0

        if best_triplet is None:
            raise RuntimeError(f"No clash-free overhead lane found for row pair {idx} in [{y_lo}, {y_hi}]")

        y_c, y_t, y_b = best_triplet
        branch_ys["chw_pipe"].append(y_c)
        branch_ys["cable_tray"].append(y_t)
        branch_ys["busway"].append(y_b)

        segments.extend([
            RouteSegment("cable_tray", f"CT-B{idx:02d}", x_tray, y_t, oh_z, x_end - x_tray, ct_spec.width_mm, ct_spec.height_mm, "X", "telecom"),
            RouteSegment("cable_tray", f"CT-R{idx:02d}", x_tray, y_t, uf_top, oh_z - uf_top, ct_spec.width_mm, ct_spec.height_mm, "Z", "telecom"),
            RouteSegment("busway", f"BW-B{idx:02d}", x_bus, y_b, oh_z, x_end - x_bus, bw_spec.width_mm, bw_spec.height_mm, "X", "power"),
            RouteSegment("busway", f"BW-R{idx:02d}", x_bus, y_b, uf_top, oh_z - uf_top, bw_spec.width_mm, bw_spec.height_mm, "Z", "power"),
            RouteSegment("chw_pipe", f"CHW-B{idx:02d}", x_chw, y_c, oh_z, x_end - x_chw, chw_spec.width_mm, chw_spec.height_mm, "X", "chilled_water"),
            RouteSegment("chw_pipe", f"CHW-R{idx:02d}", x_chw, y_c, uf_top, oh_z - uf_top, chw_spec.width_mm, chw_spec.height_mm, "Z", "chilled_water"),
        ])

    # Perimeter CRAHs (not covered by row-pair CHW branches) -> underfloor CHW spur
    perim_crahs = [
        u for u in layout.crahs
        if not any(abs((u.y_mm + u.depth_mm / 2.0) - yc) <= SERVICE_REACH_MM for yc in branch_ys["chw_pipe"])
    ]
    chw_trunk_y0 = min(branch_ys["chw_pipe"])
    if perim_crahs:
        spur_y = round(max(u.y_mm + u.depth_mm for u in perim_crahs) + 100.0, 1)
        spur_x_end = max(u.x_mm + u.width_mm for u in perim_crahs)
        chw_trunk_y0 = min(chw_trunk_y0, spur_y)
        segments.append(
            RouteSegment(
                "chw_pipe",
                "CHW-S01",
                x_chw + chw_spec.width_mm,
                spur_y,
                uf_top - chw_spec.height_mm,
                spur_x_end - (x_chw + chw_spec.width_mm),
                chw_spec.width_mm,
                chw_spec.height_mm,
                "X",
                "chilled_water",
            )
        )

    # Underfloor N-S trunks connecting all risers (and reaching service entry)
    entry_y = layout.service_entry_reference_mm[1]
    t_y0 = min(min(branch_ys["cable_tray"]), entry_y)
    t_y1 = max(branch_ys["cable_tray"]) + ct_spec.width_mm
    segments.append(
        RouteSegment("cable_tray", "CT-T01", x_tray, t_y0, uf_top - ct_spec.height_mm, t_y1 - t_y0, ct_spec.width_mm, ct_spec.height_mm, "Y", "telecom")
    )

    b_y0 = min(min(branch_ys["busway"]), entry_y)
    b_y1 = max(branch_ys["busway"]) + bw_spec.width_mm
    segments.append(
        RouteSegment("busway", "BW-T01", x_bus, b_y0, uf_top - bw_spec.height_mm, b_y1 - b_y0, bw_spec.width_mm, bw_spec.height_mm, "Y", "power")
    )

    c_y0 = min(chw_trunk_y0, entry_y)
    c_y1 = max(branch_ys["chw_pipe"]) + chw_spec.width_mm
    segments.append(
        RouteSegment("chw_pipe", "CHW-T01", x_chw, c_y0, uf_top - chw_spec.height_mm, c_y1 - c_y0, chw_spec.width_mm, chw_spec.height_mm, "Y", "chilled_water")
    )

    return segments


_ROUTE_IFC_TYPES = {
    "cable_tray": ("IfcCableCarrierSegment", "CABLETRAYSEGMENT"),
    "busway": ("IfcCableSegment", "BUSBARSEGMENT"),
    "chw_pipe": ("IfcPipeSegment", "RIGIDSEGMENT"),
}


def route_and_build_ifc(layout: HallLayout, out_path: str | None = None) -> tuple[ifcopenshell.file, list[RouteSegment]]:
    """Build fit-out IFC and add routed MEP segments."""
    model, _ = build_fitout_ifc(layout, out_path=None)
    # Re-attach segments using a fresh builder? Better: build fitout + routes in one builder
    builder = IfcFitoutBuilder()
    builder.set_hall_geometry(layout.hall_polygon_mm, height_mm=layout.hall_height_mm, z_mm=layout.hall_min_mm[2])

    for rf in layout.raised_floors:
        builder.add_box(ifc_class="IfcCovering", predefined_type="FLOORING", name=rf.name, x_mm=0.0, y_mm=0.0, z_mm=rf.z_mm, width_mm=rf.width_mm, depth_mm=rf.depth_mm, height_mm=rf.height_mm, footprint_mm=layout.hall_polygon_mm)
    for col in layout.columns:
        builder.add_box(ifc_class="IfcColumn", name=col.name, x_mm=col.x_mm, y_mm=col.y_mm, z_mm=col.z_mm, width_mm=col.width_mm, depth_mm=col.depth_mm, height_mm=col.height_mm)
    for ct in layout.containment:
        builder.add_box(ifc_class="IfcCovering", predefined_type="CLADDING", name=ct.name, x_mm=ct.x_mm, y_mm=ct.y_mm, z_mm=ct.z_mm, width_mm=ct.width_mm, depth_mm=ct.depth_mm, height_mm=ct.height_mm)

    from .ifc_writer import FACING_ANGLES
    for rack in layout.racks:
        builder.add_box(ifc_class="IfcFurniture", predefined_type="USERDEFINED", object_type="Rack", name=rack.name, x_mm=rack.x_mm, y_mm=rack.y_mm, z_mm=rack.z_mm, width_mm=rack.width_mm, depth_mm=rack.depth_mm, height_mm=rack.height_mm, rotation_deg=FACING_ANGLES[rack.facing], psets={"Pset_DCM_Rack": {"RackUnits": int(rack.rack_units), "WidthMM": float(rack.width_mm), "DepthMM": float(rack.depth_mm), "TileCoordinate": rack.tile_coordinate, "RowId": rack.row_id, "FacingDirection": rack.facing, "CabinetType": rack.cabinet_type}})
    for crah in layout.crahs:
        builder.add_box(ifc_class="IfcUnitaryEquipment", predefined_type="AIRCONDITIONINGUNIT", name=crah.name, x_mm=crah.x_mm, y_mm=crah.y_mm, z_mm=crah.z_mm, width_mm=crah.width_mm, depth_mm=crah.depth_mm, height_mm=crah.height_mm, rotation_deg=FACING_ANGLES[crah.facing], psets={"Pset_DCM_Cooling": {"CapacityKW": float(crah.capacity_kw), "AirflowM3H": float(crah.airflow_m3h), "FacingDirection": crah.facing, "Placement": crah.placement}})
    for pdu in layout.pdus:
        builder.add_box(ifc_class="IfcElectricDistributionBoard", predefined_type="DISTRIBUTIONBOARD", name=pdu.name, x_mm=pdu.x_mm, y_mm=pdu.y_mm, z_mm=pdu.z_mm, width_mm=pdu.width_mm, depth_mm=pdu.depth_mm, height_mm=pdu.height_mm, rotation_deg=FACING_ANGLES[pdu.facing], psets={"Pset_DCM_Power": {"RatingKVA": float(pdu.rating_kva), "ServesRow": pdu.serves_row, "FacingDirection": pdu.facing}})
    for sp in layout.sprinklers:
        builder.add_box(ifc_class="IfcFireSuppressionTerminal", predefined_type="SPRINKLER", name=sp.name, x_mm=sp.x_mm, y_mm=sp.y_mm, z_mm=sp.z_mm, width_mm=sp.body_mm, depth_mm=sp.body_mm, height_mm=sp.body_mm)

    segs = plan_routes(layout)
    for seg in segs:
        lo, hi = seg.box_min_max
        ifc_cls, predef = _ROUTE_IFC_TYPES[seg.kind]
        builder.add_box(
            ifc_class=ifc_cls,
            predefined_type=predef,
            name=seg.name,
            x_mm=lo[0],
            y_mm=lo[1],
            z_mm=lo[2],
            width_mm=hi[0] - lo[0],
            depth_mm=hi[1] - lo[1],
            height_mm=hi[2] - lo[2],
            psets={"Pset_DCM_Route": {"Service": seg.service, "Axis": seg.axis, "LengthMM": float(seg.length_mm)}},
        )

    if out_path is not None:
        builder.write(out_path)
    return builder.model, segs
