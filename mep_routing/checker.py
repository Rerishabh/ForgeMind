"""Local Task B (MEP routing) validator and scorer with dcgrade parity."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.placement
import ifcopenshell.util.unit
import ifcopenshell.validate
import numpy as np

EPS_MM = 1.0
MM_PER_M = 1000.0
CLASH_TOLERANCE_M = 0.002
CLASH_TOLERANCE_MM = 2.0
JOINT_TOLERANCE_MM = 250.0
SERVICE_REACH_MM = 2500.0
SERVICE_COVERAGE = 0.80

CLEAR_HEIGHT_MM = 2600.0
SPRINKLER_CLEARANCE_MM = 460.0
SPRINKLER_OBSTRUCTION_ZONE_MM = 450.0
SPRINKLER_OBSTRUCTION_OFFSET_MAX_MM = 610.0
OBSTRUCTION_WIDTH_NEEDING_SPRINKLER_MM = 1200.0
TRAY_STACK_HEADROOM_MM = 300.0
TRAY_BELOW_TILE_MM = 20.0
DEDICATED_ELECTRICAL_SPACE_MM = 1800.0
POWER_TELECOM_SEPARATION_MM = 300.0

REQUIRED_SERVICES = ("cable_tray", "busway", "chw_pipe")
OVERHEAD_KINDS = frozenset({"sprinkler", "cable_tray", "busway", "chw_pipe"})
OBSTRUCTION_KINDS = frozenset({"cable_tray", "busway", "chw_pipe"})
FIXED_OBSTRUCTION_KINDS = OBSTRUCTION_KINDS | frozenset({"containment"})
CONNECTABLE_KINDS = frozenset({"crah"})

_IFC_TYPES: dict[tuple[str, str | None, str | None], str] = {
    ("IFCFURNITURE", "USERDEFINED", "RACK"): "rack",
    ("IFCUNITARYEQUIPMENT", "AIRCONDITIONINGUNIT", None): "crah",
    ("IFCELECTRICDISTRIBUTIONBOARD", "DISTRIBUTIONBOARD", None): "pdu",
    ("IFCCABLECARRIERSEGMENT", "CABLETRAYSEGMENT", None): "cable_tray",
    ("IFCCABLESEGMENT", "BUSBARSEGMENT", None): "busway",
    ("IFCPIPESEGMENT", "RIGIDSEGMENT", None): "chw_pipe",
    ("IFCFIRESUPPRESSIONTERMINAL", "SPRINKLER", None): "sprinkler",
    ("IFCCOVERING", "FLOORING", None): "raised_floor",
    ("IFCCOVERING", "CLADDING", None): "containment",
    ("IFCCOLUMN", None, None): "column",
}

_FALLBACK_FAMILY: dict[str, str] = {
    "IFCCABLECARRIERSEGMENT": "cable_tray",
    "IFCPIPESEGMENT": "chw_pipe",
    "IFCUNITARYEQUIPMENT": "crah",
    "IFCELECTRICDISTRIBUTIONBOARD": "pdu",
    "IFCFIRESUPPRESSIONTERMINAL": "sprinkler",
}

_GEOM_SETTINGS = ifcopenshell.geom.settings()
_GEOM_SETTINGS.set("use-world-coords", True)
_CLASH_SETTINGS = ifcopenshell.geom.settings()


@dataclass(frozen=True)
class Elem:
    eid: str
    name: str
    kind: str
    ifc_class: str
    min_mm: tuple[float, float, float]
    max_mm: tuple[float, float, float]
    psets: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def bottom_mm(self) -> float:
        return self.min_mm[2]

    @property
    def top_mm(self) -> float:
        return self.max_mm[2]

    def label(self) -> str:
        return f"{self.name or self.ifc_class} ({self.eid})"


@dataclass(frozen=True)
class Scene:
    elements: tuple[Elem, ...]
    hall: Elem | None = None

    def of_kind(self, *kinds: str) -> list[Elem]:
        want = set(kinds)
        return [e for e in self.elements if e.kind in want]

    @property
    def floor_z_mm(self) -> float:
        return self.hall.min_mm[2] if self.hall else 0.0

    @property
    def ceiling_z_mm(self) -> float | None:
        return self.hall.max_mm[2] if self.hall else None


def _classify(product) -> str:
    cls = product.is_a().upper()
    pt = getattr(product, "PredefinedType", None)
    ot = getattr(product, "ObjectType", None)
    pt_u = pt.upper() if pt else None
    ot_u = ot.upper() if ot else None
    for key in ((cls, pt_u, ot_u), (cls, pt_u, None), (cls, None, None)):
        if key in _IFC_TYPES:
            return _IFC_TYPES[key]
    if cls in _FALLBACK_FAMILY:
        return _FALLBACK_FAMILY[cls]
    if cls == "IFCCABLESEGMENT":
        txt = " ".join(str(x or "") for x in (product.Name, ot, getattr(product, "Description", None))).upper()
        if "BUS" in txt:
            return "busway"
    return "unknown"


def _psets_of(product) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rel in getattr(product, "IsDefinedBy", None) or []:
        if not rel.is_a("IfcRelDefinesByProperties"):
            continue
        defn = rel.RelatingPropertyDefinition
        if not defn.is_a("IfcPropertySet"):
            continue
        props: dict[str, Any] = {}
        for p in defn.HasProperties or []:
            if p.is_a("IfcPropertySingleValue"):
                props[p.Name] = p.NominalValue.wrappedValue if p.NominalValue is not None else None
        out[defn.Name] = props
    return out


def _mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    if faces.size == 0:
        return 0.0
    tri = verts[faces.reshape(-1, 3)]
    return float(abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0)


def _world_shapes(model: ifcopenshell.file, products: Sequence) -> dict[int, tuple[tuple[float, float, float], tuple[float, float, float], bool]]:
    out = {}
    if not products:
        return out
    it = ifcopenshell.geom.iterator(_GEOM_SETTINGS, model, 1, include=list(products))
    if not it.initialize():
        return out
    while True:
        shape = it.get()
        verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
        if verts.size:
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            ext = hi - lo
            box_vol = float(np.prod(ext))
            faces = np.asarray(shape.geometry.faces, dtype=np.int64)
            ratio = (_mesh_volume(verts, faces) / box_vol) if box_vol > 0.0 else 0.0
            is_box = ratio > (1.0 - 1.0e-3)
            out[shape.id] = (tuple(float(v * MM_PER_M) for v in lo), tuple(float(v * MM_PER_M) for v in hi), is_box)
        if not it.next():
            break
    return out


def build_scene(model: ifcopenshell.file) -> Scene:
    physical = [e for e in model.by_type("IfcElement") if not e.is_a("IfcFeatureElement")]
    spaces = model.by_type("IfcSpace")
    hall_prod = spaces[0] if spaces else None
    wanted = list(physical) + ([hall_prod] if hall_prod is not None else [])
    shapes = _world_shapes(model, wanted)

    def _to_elem(prod, kind_override: str | None = None) -> Elem | None:
        sh = shapes.get(prod.id())
        if sh is None:
            return None
        return Elem(
            eid=prod.GlobalId,
            name=prod.Name or "",
            kind=kind_override or _classify(prod),
            ifc_class=prod.is_a(),
            min_mm=sh[0],
            max_mm=sh[1],
            psets=_psets_of(prod),
        )

    elems = tuple(e for e in (_to_elem(p) for p in physical) if e is not None)
    hall = _to_elem(hall_prod, kind_override="hall") if hall_prod is not None else None
    return Scene(elements=elems, hall=hall)


def gate_0(path: str | Path) -> tuple[ifcopenshell.file | None, dict[str, Any]]:
    try:
        model = ifcopenshell.open(str(path))
    except Exception as exc:
        return None, {"passed": False, "status": "ERR_PARSE", "reason": str(exc), "errors": [str(exc)]}
    if model.schema != "IFC4":
        return None, {"passed": False, "status": "ERR_SCHEMA", "reason": f"schema={model.schema}", "errors": [model.schema]}
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(model, logger, express_rules=True)
    if logger.statements:
        msgs = [str(s.get("message", s)) for s in logger.statements]
        return None, {"passed": False, "status": "ERR_VALIDATE", "reason": msgs[0][:200], "errors": msgs[:20]}
    return model, {"passed": True, "status": "OK", "reason": "", "errors": []}


def hard_clashes(model: ifcopenshell.file) -> list[dict[str, str]]:
    elements = [e for e in model.by_type("IfcElement") if not e.is_a("IfcFeatureElement")]
    if not elements:
        return []
    kinds = {e.GlobalId: _classify(e) for e in elements}

    def excused(a_id: str, b_id: str) -> bool:
        pair = {kinds.get(a_id), kinds.get(b_id)}
        return "raised_floor" in pair and bool(pair & OBSTRUCTION_KINDS)

    found: dict[frozenset[str], dict[str, str]] = {}
    shapes = _world_shapes(model, elements)
    boxes = [(e, shapes[e.id()]) for e in elements if e.id() in shapes and shapes[e.id()][2]]
    for i, (a, sa) in enumerate(boxes):
        for b, sb in boxes[i + 1 :]:
            overlap = [min(sa[1][k], sb[1][k]) - max(sa[0][k], sb[0][k]) for k in range(3)]
            if min(overlap) <= CLASH_TOLERANCE_MM:
                continue
            if not excused(a.GlobalId, b.GlobalId):
                found.setdefault(
                    frozenset((a.GlobalId, b.GlobalId)),
                    {"a": a.GlobalId, "b": b.GlobalId, "detail": f"{a.Name} x {b.Name} ({overlap[0]:.0f}x{overlap[1]:.0f}x{overlap[2]:.0f}mm)"},
                )

    # Also run BVH clash_intersection_many / clash_collision_many for non-box shapes
    try:
        tree = ifcopenshell.geom.tree()
        it = ifcopenshell.geom.iterator(_CLASH_SETTINGS, model, 1, include=elements)
        if it.initialize():
            while True:
                tree.add_element(it.get())
                if not it.next():
                    break
            for res in (
                tree.clash_intersection_many(elements, elements, tolerance=CLASH_TOLERANCE_M, check_all=False),
                tree.clash_collision_many(elements, elements, allow_touching=False),
            ):
                for c in res:
                    a_id = c.a.get_argument(0)
                    b_id = c.b.get_argument(0)
                    if not excused(a_id, b_id):
                        found.setdefault(
                            frozenset((a_id, b_id)),
                            {"a": a_id, "b": b_id, "detail": f"{c.a.get_argument(2)} x {c.b.get_argument(2)}"},
                        )
    except Exception:
        pass
    return list(found.values())


def _gap_mm(a: Elem, b: Elem, axes: Sequence[int] = (0, 1, 2)) -> float:
    return max(max(a.min_mm[i], b.min_mm[i]) - min(a.max_mm[i], b.max_mm[i]) for i in axes)


def _plan_overlaps(a: Elem, b: Elem) -> bool:
    return all(min(a.max_mm[i], b.max_mm[i]) - max(a.min_mm[i], b.min_mm[i]) > EPS_MM for i in (0, 1))


def _within_plan(inner: Elem, outer: Elem) -> bool:
    return (
        inner.min_mm[0] >= outer.min_mm[0] - EPS_MM
        and inner.min_mm[1] >= outer.min_mm[1] - EPS_MM
        and inner.max_mm[0] <= outer.max_mm[0] + EPS_MM
        and inner.max_mm[1] <= outer.max_mm[1] + EPS_MM
    )


def _networks(runs: Sequence[Elem]) -> list[list[Elem]]:
    seen: set[str] = set()
    comps: list[list[Elem]] = []
    for start in runs:
        if start.eid in seen:
            continue
        seen.add(start.eid)
        stack, comp = [start], []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in runs:
                if nxt.eid not in seen and _gap_mm(cur, nxt) < JOINT_TOLERANCE_MM:
                    seen.add(nxt.eid)
                    stack.append(nxt)
        comps.append(comp)
    return comps


def _rows(scene: Scene) -> dict[str, list[Elem]]:
    rows: dict[str, list[Elem]] = {}
    for r in scene.of_kind("rack"):
        rid = r.psets.get("Pset_DCM_Rack", {}).get("RowId")
        key = str(rid) if rid else f"y={round((r.min_mm[1] + r.max_mm[1]) / 2.0):d}"
        rows.setdefault(key, []).append(r)
    return rows


def _covered_fraction(runs: Sequence[Elem], lo: float, hi: float, across_lo: float, across_hi: float, axis: int) -> float:
    other = 1 - axis
    spans: list[tuple[float, float]] = []
    for run in runs:
        if run.min_mm[other] > across_hi + SERVICE_REACH_MM or run.max_mm[other] < across_lo - SERVICE_REACH_MM:
            continue
        a, b = max(run.min_mm[axis], lo), min(run.max_mm[axis], hi)
        if b > a:
            spans.append((a, b))
    if not spans or hi <= lo:
        return 0.0
    spans.sort()
    total, reach = 0.0, spans[0][0]
    for a, b in spans:
        a = max(a, reach)
        if b > a:
            total += b - a
            reach = b
    return total / (hi - lo)


def check_connectivity(scene: Scene, service_entry_mm: tuple[float, float] | None = None) -> dict[str, Any]:
    if service_entry_mm is None:
        runs = scene.of_kind(*REQUIRED_SERVICES)
        if runs:
            west = min(runs, key=lambda r: r.min_mm[0])
            service_entry_mm = (west.min_mm[0], (west.min_mm[1] + west.max_mm[1]) / 2.0)

    disconnected: dict[str, str] = {}
    for svc in REQUIRED_SERVICES:
        runs = scene.of_kind(svc)
        if not runs:
            disconnected[svc] = "no segments modelled"
            continue
        parts = _networks(runs)
        if len(parts) > 1:
            disconnected[svc] = f"{len(parts)} separate components"
        elif service_entry_mm is not None and not any(
            (r.min_mm[0] - SERVICE_REACH_MM <= service_entry_mm[0] <= r.max_mm[0] + SERVICE_REACH_MM)
            and (r.min_mm[1] - SERVICE_REACH_MM <= service_entry_mm[1] <= r.max_mm[1] + SERVICE_REACH_MM)
            for r in runs
        ):
            disconnected[svc] = f"nothing within {SERVICE_REACH_MM:.0f}mm of entry {service_entry_mm}"

    unserved: dict[str, list[str]] = {}
    coverage: dict[str, dict[str, float]] = {}
    for row_id, racks in _rows(scene).items():
        x0, x1 = min(r.min_mm[0] for r in racks), max(r.max_mm[0] for r in racks)
        y0, y1 = min(r.min_mm[1] for r in racks), max(r.max_mm[1] for r in racks)
        if (x1 - x0) >= (y1 - y0):
            lo, hi, alo, ahi, axis = x0, x1, y0, y1, 0
        else:
            lo, hi, alo, ahi, axis = y0, y1, x0, x1, 1
        got = {svc: _covered_fraction(scene.of_kind(svc), lo, hi, alo, ahi, axis) for svc in REQUIRED_SERVICES}
        coverage[row_id] = {k: round(v, 3) for k, v in got.items()}
        miss = [svc for svc, frac in got.items() if frac < SERVICE_COVERAGE]
        if miss:
            unserved[row_id] = miss

    chw_runs = scene.of_kind("chw_pipe")
    unreached = [
        u.name or u.eid
        for u in scene.of_kind("crah")
        if not any(_gap_mm(run, u, (0, 1)) <= SERVICE_REACH_MM for run in chw_runs)
    ]

    return {
        "passed": not disconnected and not unserved and not unreached,
        "disconnected": disconnected,
        "unserved_rows": unserved,
        "unreached_consumers": unreached,
        "coverage": coverage,
    }


def _protecting_panel(scene: Scene, head: Elem) -> Elem | None:
    for panel in scene.of_kind("containment"):
        if _within_plan(head, panel) and head.top_mm <= panel.bottom_mm + EPS_MM:
            return panel
    return None


def check_task_b_rules(scene: Scene) -> dict[str, Any]:
    rules_out: dict[str, dict[str, Any]] = {}

    def _rec(name: str, checkable: list[str], viols: list[dict[str, str]]) -> None:
        rules_out[name] = {
            "n_checkable": len(checkable),
            "n_violations": len(viols),
            "violations": viols,
        }

    # 1. clear_height
    floor = scene.floor_z_mm
    ch_chk: list[str] = []
    ch_viol: list[dict[str, str]] = []
    if scene.hall is not None:
        ch_chk.append(scene.hall.eid)
        if scene.hall.max_mm[2] - scene.hall.min_mm[2] < CLEAR_HEIGHT_MM - EPS_MM:
            ch_viol.append({"id": scene.hall.eid, "name": scene.hall.name, "detail": "hall height < 2600mm"})
    standing = scene.of_kind(*CONNECTABLE_KINDS)
    for e in scene.elements:
        if e.kind not in OVERHEAD_KINDS or e.bottom_mm <= floor + EPS_MM:
            continue
        if e.kind == "sprinkler" and _protecting_panel(scene, e) is not None:
            continue
        if any(_within_plan(e, u) and e.bottom_mm >= u.top_mm - EPS_MM for u in standing):
            continue
        ch_chk.append(e.eid)
        if e.bottom_mm - floor < CLEAR_HEIGHT_MM - EPS_MM:
            ch_viol.append({"id": e.eid, "name": e.name, "detail": f"underside {e.bottom_mm - floor:.0f}mm < 2600mm"})
    _rec("clear_height", ch_chk, ch_viol)

    # 2. sprinkler_clearance
    heads = scene.of_kind("sprinkler")
    sc_viol: list[dict[str, str]] = []
    for h in heads:
        defl = h.bottom_mm
        for o in scene.elements:
            if o is h or o.kind == "sprinkler" or o.top_mm > defl + EPS_MM or not _plan_overlaps(h, o):
                continue
            if defl - o.top_mm < SPRINKLER_CLEARANCE_MM - EPS_MM:
                sc_viol.append({"id": h.eid, "name": h.name, "detail": f"{defl - o.top_mm:.0f}mm < 460mm before {o.label()}"})
                break
    _rec("sprinkler_clearance", [h.eid for h in heads], sc_viol)

    # 3. sprinkler_obstruction_offset
    runs = scene.of_kind(*OBSTRUCTION_KINDS)
    so_viol: list[dict[str, str]] = []
    for h in heads:
        defl = h.bottom_mm
        for r in runs:
            if r.top_mm < defl - SPRINKLER_OBSTRUCTION_ZONE_MM - EPS_MM or r.bottom_mm > defl:
                continue
            w = min(r.max_mm[0] - r.min_mm[0], r.max_mm[1] - r.min_mm[1])
            req = min(3.0 * w, SPRINKLER_OBSTRUCTION_OFFSET_MAX_MM)
            gap = max(max(h.min_mm[i] - r.max_mm[i], r.min_mm[i] - h.max_mm[i]) for i in (0, 1))
            if gap < req - EPS_MM:
                so_viol.append({"id": h.eid, "name": h.name, "detail": f"gap {gap:.0f}mm < {req:.0f}mm to {r.label()}"})
                break
    _rec("sprinkler_obstruction_offset", [h.eid for h in heads], so_viol)

    # 4. wide_obstruction_needs_sprinkler
    wide = [r for r in scene.of_kind(*FIXED_OBSTRUCTION_KINDS) if min(r.max_mm[0] - r.min_mm[0], r.max_mm[1] - r.min_mm[1]) > OBSTRUCTION_WIDTH_NEEDING_SPRINKLER_MM]
    wo_viol: list[dict[str, str]] = []
    for r in wide:
        if not any(h.top_mm <= r.bottom_mm + EPS_MM and _plan_overlaps(h, r) for h in heads):
            wo_viol.append({"id": r.eid, "name": r.name, "detail": "wide obstruction > 1200mm has no sprinkler beneath"})
    _rec("wide_obstruction_needs_sprinkler", [r.eid for r in wide], wo_viol)

    # 5. tray_stack_headroom
    ts_viol: list[dict[str, str]] = []
    for lo in runs:
        for up in runs:
            if up is lo or not _plan_overlaps(lo, up):
                continue
            gap = up.bottom_mm - lo.top_mm
            if up.kind == lo.kind and gap <= EPS_MM:
                continue
            if 0.0 <= gap < TRAY_STACK_HEADROOM_MM - EPS_MM:
                ts_viol.append({"id": lo.eid, "name": lo.name, "detail": f"stack gap {gap:.0f}mm < 300mm below {up.label()}"})
                break
    _rec("tray_stack_headroom", [r.eid for r in runs], ts_viol)

    # 6. tray_below_tile
    floors = scene.of_kind("raised_floor")
    tile_under = min((f.bottom_mm for f in floors), default=None)
    uf_trays = [] if tile_under is None else [t for t in scene.of_kind("cable_tray") if t.top_mm <= tile_under + EPS_MM]
    tbt_viol: list[dict[str, str]] = []
    for t in uf_trays:
        if tile_under - t.top_mm < TRAY_BELOW_TILE_MM - EPS_MM:  # type: ignore[operator]
            tbt_viol.append({"id": t.eid, "name": t.name, "detail": f"gap {tile_under - t.top_mm:.0f}mm < 20mm"})  # type: ignore[operator]
    _rec("tray_below_tile", [t.eid for t in uf_trays], tbt_viol)

    # 7. pdu_dedicated_space
    pdus = scene.of_kind("pdu")
    pipes = scene.of_kind("chw_pipe")
    pds_viol: list[dict[str, str]] = []
    for p in pdus:
        lo_b = (p.min_mm[0], p.min_mm[1], p.max_mm[2])
        hi_b = (p.max_mm[0], p.max_mm[1], p.max_mm[2] + DEDICATED_ELECTRICAL_SPACE_MM)
        for pipe in pipes:
            if all(min(pipe.max_mm[i], hi_b[i]) - max(pipe.min_mm[i], lo_b[i]) > EPS_MM for i in range(3)):
                pds_viol.append({"id": p.eid, "name": p.name, "detail": f"CHW {pipe.label()} inside 1800mm PDU space"})
                break
    _rec("pdu_dedicated_space", [p.eid for p in pdus], pds_viol)

    # 8. power_telecom_separation
    trays = scene.of_kind("cable_tray")
    buses = scene.of_kind("busway")
    pts_viol: list[dict[str, str]] = []
    for t in trays:
        for b in buses:
            gap = max(max(t.min_mm[i] - b.max_mm[i], b.min_mm[i] - t.max_mm[i]) for i in range(3))
            if gap < POWER_TELECOM_SEPARATION_MM - EPS_MM:
                pts_viol.append({"id": t.eid, "name": t.name, "detail": f"{max(0.0, gap):.0f}mm < 300mm from {b.label()}"})
                break
    _rec("power_telecom_separation", [t.eid for t in trays], pts_viol)

    checkable = sum(v["n_checkable"] for v in rules_out.values())
    violating = sum(v["n_violations"] for v in rules_out.values())
    rate = (violating / checkable) if checkable else 0.0
    return {"violation_rate": rate, "checkable_pairs": checkable, "violating_pairs": violating, "rules": rules_out}


def routed_length_mm(scene: Scene) -> dict[str, Any]:
    by_service = {
        svc: sum(max(r.max_mm[i] - r.min_mm[i] for i in range(3)) for r in scene.of_kind(svc))
        for svc in REQUIRED_SERVICES
    }
    return {"total_mm": sum(by_service.values()), "by_service": by_service}


def check_ifc(
    ifc_path: str | Path,
    *,
    l_opt_mm: float | None = None,
    service_entry_mm: tuple[float, float] | None = None,
) -> dict[str, Any]:
    model, g0 = gate_0(ifc_path)
    if model is None:
        return {"score": 0.0, "exec_status": g0["status"], "gate_0": g0, "clashes": [], "connectivity": None, "compliance": None}

    scene = build_scene(model)
    clashes = hard_clashes(model)
    conn = check_connectivity(scene, service_entry_mm=service_entry_mm)
    comp = check_task_b_rules(scene)
    routed = routed_length_mm(scene)

    if clashes:
        return {"score": 0.0, "exec_status": "ERR_CLASH", "gate_0": g0, "clashes": clashes, "connectivity": conn, "compliance": comp, "routed_length": routed}
    if not conn["passed"]:
        return {"score": 0.0, "exec_status": "ERR_CONNECTIVITY", "gate_0": g0, "clashes": clashes, "connectivity": conn, "compliance": comp, "routed_length": routed}

    l_agent = routed["total_mm"]
    if l_opt_mm is None or l_agent <= 0:
        obj = 1.0 if l_agent > 0 else 0.0
    elif math.isclose(l_agent, l_opt_mm, rel_tol=1.0e-12, abs_tol=1.0e-6):
        obj = 1.0
    else:
        obj = min(1.0, l_opt_mm / l_agent)
    score = (1.0 - comp["violation_rate"]) * obj
    return {
        "score": score,
        "exec_status": "OK",
        "gate_0": g0,
        "clashes": clashes,
        "connectivity": conn,
        "compliance": comp,
        "routed_length": routed,
        "objective": obj,
    }
