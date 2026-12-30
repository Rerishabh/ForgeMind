"""Drawing-derived layout schema and loaders for data-hall MEP tasks."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_INVESTIGATION_DIR = Path("/mnt/c/Users/risha/OneDrive/Documents/ForgeMind-MEP-Investigation")
if not DEFAULT_INVESTIGATION_DIR.exists():
    # Fallback for Windows native paths
    _win_dir = Path(r"C:\Users\risha\OneDrive\Documents\ForgeMind-MEP-Investigation")
    if _win_dir.exists():
        DEFAULT_INVESTIGATION_DIR = _win_dir


@dataclass(frozen=True)
class Rack:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    width_mm: float
    depth_mm: float
    height_mm: float
    facing: str
    row_id: str
    tile_coordinate: str
    rack_units: int
    cabinet_type: str


@dataclass(frozen=True)
class Column:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    width_mm: float
    depth_mm: float
    height_mm: float


@dataclass(frozen=True)
class CRAH:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    width_mm: float
    depth_mm: float
    height_mm: float
    facing: str
    capacity_kw: float
    airflow_m3h: float
    placement: str


@dataclass(frozen=True)
class PDU:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    width_mm: float
    depth_mm: float
    height_mm: float
    facing: str
    rating_kva: float
    serves_row: str


@dataclass(frozen=True)
class Containment:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    width_mm: float
    depth_mm: float
    height_mm: float


@dataclass(frozen=True)
class RaisedFloor:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    width_mm: float
    depth_mm: float
    height_mm: float


@dataclass(frozen=True)
class Sprinkler:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float
    body_mm: float


@dataclass(frozen=True)
class ServiceSpec:
    kind: str  # "cable_tray" | "busway" | "chw_pipe"
    tag: str
    width_mm: float
    height_mm: float
    bare_od_mm: float | None = None
    insulation_mm: float | None = None


@dataclass(frozen=True)
class HallLayout:
    world_id: str
    instance: str
    l_opt_mm: float
    hall_min_mm: tuple[float, float, float]
    hall_max_mm: tuple[float, float, float]
    hall_polygon_mm: tuple[tuple[float, float], ...]
    ceiling_soffit_mm: float
    sprinkler_deflector_mm: float
    structural_slab_top_mm: float
    access_floor_thickness_mm: float
    service_entry_y_mm: float
    service_entry_reference_mm: tuple[float, float]
    racks: tuple[Rack, ...]
    columns: tuple[Column, ...]
    crahs: tuple[CRAH, ...]
    pdus: tuple[PDU, ...]
    containment: tuple[Containment, ...]
    raised_floors: tuple[RaisedFloor, ...]
    sprinklers: tuple[Sprinkler, ...]
    services: dict[str, ServiceSpec] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def hall_height_mm(self) -> float:
        return self.hall_max_mm[2] - self.hall_min_mm[2]


def _parse_services(notes: dict[str, Any]) -> dict[str, ServiceSpec]:
    sec = notes.get("pathway_sections") or {}
    out: dict[str, ServiceSpec] = {}
    if "cable_tray" in sec:
        ct = sec["cable_tray"]
        out["cable_tray"] = ServiceSpec(
            kind="cable_tray",
            tag=str(ct.get("tag", "CT-1")),
            width_mm=float(ct["width_mm"]),
            height_mm=float(ct["height_mm"]),
        )
    if "busway" in sec:
        bw = sec["busway"]
        out["busway"] = ServiceSpec(
            kind="busway",
            tag=str(bw.get("tag", "BW-1")),
            width_mm=float(bw["width_mm"]),
            height_mm=float(bw["height_mm"]),
        )
    if "chw_pipe" in sec:
        chw = sec["chw_pipe"]
        od = float(chw["insulated_od_mm"])
        out["chw_pipe"] = ServiceSpec(
            kind="chw_pipe",
            tag=str(chw.get("tag", "CHW-1")),
            width_mm=od,
            height_mm=od,
            bare_od_mm=float(chw.get("bare_od_mm", 114.3)),
            insulation_mm=float(chw.get("insulation_mm", 25.4)),
        )
    return out


def load_layout(path: str | Path) -> HallLayout:
    """Load a layout configuration JSON file into a typed `HallLayout`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hall = data["hall"]
    notes = data.get("notes_from_drawings") or {}

    racks = tuple(
        Rack(
            name=r["name"],
            x_mm=float(r["min_mm"][0]),
            y_mm=float(r["min_mm"][1]),
            z_mm=float(r["min_mm"][2]),
            width_mm=float(r["size_mm"][0]),
            depth_mm=float(r["size_mm"][1]),
            height_mm=float(r["size_mm"][2]),
            facing=str(r["facing"]),
            row_id=str(r["psets"]["Pset_DCM_Rack"]["RowId"]),
            tile_coordinate=str(r["psets"]["Pset_DCM_Rack"]["TileCoordinate"]),
            rack_units=int(r["psets"]["Pset_DCM_Rack"]["RackUnits"]),
            cabinet_type=str(r["psets"]["Pset_DCM_Rack"]["CabinetType"]),
        )
        for r in data.get("racks", [])
    )

    columns = tuple(
        Column(
            name=c["name"],
            x_mm=float(c["min_mm"][0]),
            y_mm=float(c["min_mm"][1]),
            z_mm=float(c["min_mm"][2]),
            width_mm=float(c["size_mm"][0]),
            depth_mm=float(c["size_mm"][1]),
            height_mm=float(c["size_mm"][2]),
        )
        for c in data.get("columns", [])
    )

    crahs = tuple(
        CRAH(
            name=u["name"],
            x_mm=float(u["min_mm"][0]),
            y_mm=float(u["min_mm"][1]),
            z_mm=float(u["min_mm"][2]),
            width_mm=float(u["size_mm"][0]),
            depth_mm=float(u["size_mm"][1]),
            height_mm=float(u["size_mm"][2]),
            facing=str(u["facing"]),
            capacity_kw=float(u["psets"]["Pset_DCM_Cooling"]["CapacityKW"]),
            airflow_m3h=float(u["psets"]["Pset_DCM_Cooling"]["AirflowM3H"]),
            placement=str(u["psets"]["Pset_DCM_Cooling"]["Placement"]),
        )
        for u in data.get("crahs", [])
    )

    pdus = tuple(
        PDU(
            name=p["name"],
            x_mm=float(p["min_mm"][0]),
            y_mm=float(p["min_mm"][1]),
            z_mm=float(p["min_mm"][2]),
            width_mm=float(p["size_mm"][0]),
            depth_mm=float(p["size_mm"][1]),
            height_mm=float(p["size_mm"][2]),
            facing=str(p["facing"]),
            rating_kva=float(p["psets"]["Pset_DCM_Power"]["RatingKVA"]),
            serves_row=str(p["psets"]["Pset_DCM_Power"]["ServesRow"]),
        )
        for p in data.get("pdus", [])
    )

    containment = tuple(
        Containment(
            name=ct["name"],
            x_mm=float(ct["min_mm"][0]),
            y_mm=float(ct["min_mm"][1]),
            z_mm=float(ct["min_mm"][2]),
            width_mm=float(ct["size_mm"][0]),
            depth_mm=float(ct["size_mm"][1]),
            height_mm=float(ct["size_mm"][2]),
        )
        for ct in data.get("containment", [])
    )

    raised_floors = tuple(
        RaisedFloor(
            name=rf["name"],
            x_mm=float(rf["min_mm"][0]),
            y_mm=float(rf["min_mm"][1]),
            z_mm=float(rf["min_mm"][2]),
            width_mm=float(rf["size_mm"][0]),
            depth_mm=float(rf["size_mm"][1]),
            height_mm=float(rf["size_mm"][2]),
        )
        for rf in data.get("raised_floor", [])
    )

    sprinklers = tuple(
        Sprinkler(
            name=sp["name"],
            x_mm=float(sp["min_mm"][0]),
            y_mm=float(sp["min_mm"][1]),
            z_mm=float(sp["min_mm"][2]),
            body_mm=float(sp["size_mm"][0]),
        )
        for sp in data.get("sprinklers", [])
    )

    ref_entry = data.get("service_entry_reference_mm") or [200.0, float(notes.get("service_entry_y_mm", 0.0))]

    return HallLayout(
        world_id=str(data["world_id"]),
        instance=str(data["instance"]),
        l_opt_mm=float(data["l_opt_mm"]),
        hall_min_mm=tuple(float(v) for v in hall["min_mm"]),  # type: ignore[arg-type]
        hall_max_mm=tuple(float(v) for v in hall["max_mm"]),  # type: ignore[arg-type]
        hall_polygon_mm=tuple((float(p[0]), float(p[1])) for p in hall["polygon_mm"]),
        ceiling_soffit_mm=float(notes.get("ceiling_soffit_mm", hall["max_mm"][2])),
        sprinkler_deflector_mm=float(notes.get("sprinkler_deflector_mm", hall["max_mm"][2] - 25.4)),
        structural_slab_top_mm=float(notes.get("structural_slab_top_mm", -900.0)),
        access_floor_thickness_mm=float(notes.get("access_floor_thickness_mm", 35.0)),
        service_entry_y_mm=float(data.get("service_entry_drawing_y_mm", notes.get("service_entry_y_mm", 0.0))),
        service_entry_reference_mm=(float(ref_entry[0]), float(ref_entry[1])),
        racks=racks,
        columns=columns,
        crahs=crahs,
        pdus=pdus,
        containment=containment,
        raised_floors=raised_floors,
        sprinklers=sprinklers,
        services=_parse_services(notes),
        notes=notes,
    )


def load_baseline_layout(base_dir: str | Path = DEFAULT_INVESTIGATION_DIR) -> HallLayout:
    return load_layout(Path(base_dir) / "baseline_layout.json")


def load_offset_layout(base_dir: str | Path = DEFAULT_INVESTIGATION_DIR) -> HallLayout:
    return load_layout(Path(base_dir) / "offset_layout.json")
