"""Self-contained IFC4 fit-out writer for data-hall MEP tasks.

Conventions enforced here:
- Project units: MILLIMETERS (`IfcCartesianPoint` and `Depth` are written in mm).
- `ifcopenshell.api` `geometry.edit_object_placement` matrices: METRES (translations / 1000).
- Profiles: 2D `IfcCartesianPoint`s only so `IfcArbitraryClosedProfileDef.WR1` passes
  under `ifcopenshell.validate.validate(..., express_rules=True)`.
- Spatial structure: `IfcProject -> IfcSite -> IfcBuilding -> IfcBuildingStorey -> IfcSpace`
  via `IfcRelAggregates`, and physical elements contained in `IfcSpace` via
  `IfcRelContainedInSpatialStructure`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import ifcopenshell
import ifcopenshell.api
import numpy as np

from .layout import HallLayout

MM_PER_M = 1000.0
FACING_ANGLES: dict[str, float] = {
    "NORTH": 0.0,
    "EAST": 270.0,
    "SOUTH": 180.0,
    "WEST": 90.0,
}

_run = ifcopenshell.api.run


def _translation_mm(x_mm: float, y_mm: float, z_mm: float = 0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (float(x_mm), float(y_mm), float(z_mm))
    return m


def _rotation_z(degrees: float) -> np.ndarray:
    rad = np.radians(float(degrees))
    c, s = np.cos(rad), np.sin(rad)
    m = np.eye(4)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def _mm_matrix_to_ifc(matrix_mm: np.ndarray) -> np.ndarray:
    out = np.array(matrix_mm, dtype=float, copy=True)
    out[:3, 3] = out[:3, 3] / MM_PER_M
    return out


class IfcFitoutBuilder:
    """Builds an IFC4 data-hall fit-out model in millimetres."""

    def __init__(
        self,
        project_name: str = "DC Model",
        building_name: str = "DC-01",
        storey_name: str = "LEVEL 1",
        hall_name: str = "DATA HALL 1",
    ) -> None:
        self.model = _run("project.create_file", version="IFC4")
        self.project = _run(
            "root.create_entity", self.model, ifc_class="IfcProject", name=project_name
        )
        _run(
            "unit.assign_unit",
            self.model,
            length={"is_metric": True, "raw": "MILLIMETERS"},
        )

        ctx = _run("context.add_context", self.model, context_type="Model")
        self.body = _run(
            "context.add_context",
            self.model,
            context_type="Model",
            context_identifier="Body",
            target_view="MODEL_VIEW",
            parent=ctx,
        )

        self.site = _run("root.create_entity", self.model, ifc_class="IfcSite", name="SITE")
        self.building = _run(
            "root.create_entity", self.model, ifc_class="IfcBuilding", name=building_name
        )
        self.storey = _run(
            "root.create_entity",
            self.model,
            ifc_class="IfcBuildingStorey",
            name=storey_name,
        )
        self.hall = _run(
            "root.create_entity", self.model, ifc_class="IfcSpace", name=hall_name
        )

        _run("aggregate.assign_object", self.model, products=[self.site], relating_object=self.project)
        _run("aggregate.assign_object", self.model, products=[self.building], relating_object=self.site)
        _run("aggregate.assign_object", self.model, products=[self.storey], relating_object=self.building)
        _run("aggregate.assign_object", self.model, products=[self.hall], relating_object=self.storey)
        self._hall_placed = False

    def _polyline_profile(self, points_mm: Sequence[tuple[float, float]]):
        pts = list(points_mm)
        if pts[0] != pts[-1]:
            pts = pts + [pts[0]]
        poly = self.model.create_entity(
            "IfcPolyline",
            Points=[
                self.model.create_entity("IfcCartesianPoint", Coordinates=(float(x), float(y)))
                for x, y in pts
            ],
        )
        return self.model.create_entity(
            "IfcArbitraryClosedProfileDef", ProfileType="AREA", OuterCurve=poly
        )

    def _extrude(self, profile, height_mm: float):
        solid = self.model.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=profile,
            Position=self.model.create_entity(
                "IfcAxis2Placement3D",
                Location=self.model.create_entity(
                    "IfcCartesianPoint", Coordinates=(0.0, 0.0, 0.0)
                ),
            ),
            ExtrudedDirection=self.model.create_entity(
                "IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)
            ),
            Depth=float(height_mm),
        )
        return self.model.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=self.body,
            RepresentationIdentifier="Body",
            RepresentationType="SweptSolid",
            Items=[solid],
        )

    def _place(
        self,
        product,
        x_mm: float,
        y_mm: float,
        z_mm: float = 0.0,
        rotation_deg: float = 0.0,
        pivot_mm: tuple[float, float] | None = None,
    ) -> None:
        matrix = _translation_mm(x_mm, y_mm, z_mm)
        if rotation_deg:
            if pivot_mm is not None:
                px, py = pivot_mm
                matrix = (
                    matrix
                    @ _translation_mm(px, py, 0.0)
                    @ _rotation_z(rotation_deg)
                    @ _translation_mm(-px, -py, 0.0)
                )
            else:
                matrix = matrix @ _rotation_z(rotation_deg)
        _run(
            "geometry.edit_object_placement",
            self.model,
            product=product,
            matrix=_mm_matrix_to_ifc(matrix),
        )

    def set_hall_geometry(
        self,
        footprint_mm: Sequence[tuple[float, float]],
        height_mm: float,
        z_mm: float = 0.0,
    ) -> None:
        rep = self._extrude(self._polyline_profile(footprint_mm), height_mm)
        _run("geometry.assign_representation", self.model, product=self.hall, representation=rep)
        self._place(self.hall, 0.0, 0.0, z_mm)
        self._hall_placed = True

    def add_box(
        self,
        *,
        ifc_class: str,
        name: str,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        width_mm: float,
        depth_mm: float,
        height_mm: float,
        rotation_deg: float = 0.0,
        predefined_type: str | None = None,
        object_type: str | None = None,
        psets: dict[str, dict[str, Any]] | None = None,
        footprint_mm: Sequence[tuple[float, float]] | None = None,
    ):
        product = _run("root.create_entity", self.model, ifc_class=ifc_class, name=name)
        if predefined_type is not None:
            product.PredefinedType = predefined_type
        if object_type is not None:
            product.ObjectType = object_type

        _run(
            "spatial.assign_container",
            self.model,
            products=[product],
            relating_structure=self.hall,
        )

        # If rotated 90 or 270 deg, swap local width/depth so world AABB matches (width_mm, depth_mm)
        swap = abs(rotation_deg % 180.0 - 90.0) < 1.0
        local_w = depth_mm if swap else width_mm
        local_d = width_mm if swap else depth_mm
        cx = x_mm + width_mm / 2.0
        cy = y_mm + depth_mm / 2.0
        place_x = cx - local_w / 2.0
        place_y = cy - local_d / 2.0

        profile_pts = (
            footprint_mm
            if footprint_mm is not None
            else [(0.0, 0.0), (local_w, 0.0), (local_w, local_d), (0.0, local_d)]
        )
        rep = self._extrude(self._polyline_profile(profile_pts), height_mm)
        _run("geometry.assign_representation", self.model, product=product, representation=rep)
        self._place(
            product,
            place_x,
            place_y,
            z_mm,
            rotation_deg=rotation_deg,
            pivot_mm=(local_w / 2.0, local_d / 2.0),
        )

        for pset_name, props in (psets or {}).items():
            pset = _run("pset.add_pset", self.model, product=product, name=pset_name)
            _run("pset.edit_pset", self.model, pset=pset, properties=props)
        return product

    def write(self, path: str | Path) -> Path:
        if not self._hall_placed:
            raise RuntimeError("hall geometry never set before write()")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.model.write(str(out))
        return out


def build_fitout_ifc(layout: HallLayout, out_path: str | Path | None = None) -> tuple[ifcopenshell.file, Path | None]:
    """Build an IFC4 fit-out model from `layout`, optionally writing to `out_path`."""
    builder = IfcFitoutBuilder()
    builder.set_hall_geometry(
        layout.hall_polygon_mm,
        height_mm=layout.hall_height_mm,
        z_mm=layout.hall_min_mm[2],
    )

    for rf in layout.raised_floors:
        builder.add_box(
            ifc_class="IfcCovering",
            predefined_type="FLOORING",
            name=rf.name,
            x_mm=0.0,
            y_mm=0.0,
            z_mm=rf.z_mm,
            width_mm=rf.width_mm,
            depth_mm=rf.depth_mm,
            height_mm=rf.height_mm,
            footprint_mm=layout.hall_polygon_mm,
        )

    for col in layout.columns:
        builder.add_box(
            ifc_class="IfcColumn",
            name=col.name,
            x_mm=col.x_mm,
            y_mm=col.y_mm,
            z_mm=col.z_mm,
            width_mm=col.width_mm,
            depth_mm=col.depth_mm,
            height_mm=col.height_mm,
        )

    for ct in layout.containment:
        builder.add_box(
            ifc_class="IfcCovering",
            predefined_type="CLADDING",
            name=ct.name,
            x_mm=ct.x_mm,
            y_mm=ct.y_mm,
            z_mm=ct.z_mm,
            width_mm=ct.width_mm,
            depth_mm=ct.depth_mm,
            height_mm=ct.height_mm,
        )

    for rack in layout.racks:
        builder.add_box(
            ifc_class="IfcFurniture",
            predefined_type="USERDEFINED",
            object_type="Rack",
            name=rack.name,
            x_mm=rack.x_mm,
            y_mm=rack.y_mm,
            z_mm=rack.z_mm,
            width_mm=rack.width_mm,
            depth_mm=rack.depth_mm,
            height_mm=rack.height_mm,
            rotation_deg=FACING_ANGLES[rack.facing],
            psets={
                "Pset_DCM_Rack": {
                    "RackUnits": int(rack.rack_units),
                    "WidthMM": float(rack.width_mm),
                    "DepthMM": float(rack.depth_mm),
                    "TileCoordinate": rack.tile_coordinate,
                    "RowId": rack.row_id,
                    "FacingDirection": rack.facing,
                    "CabinetType": rack.cabinet_type,
                }
            },
        )

    for crah in layout.crahs:
        builder.add_box(
            ifc_class="IfcUnitaryEquipment",
            predefined_type="AIRCONDITIONINGUNIT",
            name=crah.name,
            x_mm=crah.x_mm,
            y_mm=crah.y_mm,
            z_mm=crah.z_mm,
            width_mm=crah.width_mm,
            depth_mm=crah.depth_mm,
            height_mm=crah.height_mm,
            rotation_deg=FACING_ANGLES[crah.facing],
            psets={
                "Pset_DCM_Cooling": {
                    "CapacityKW": float(crah.capacity_kw),
                    "AirflowM3H": float(crah.airflow_m3h),
                    "FacingDirection": crah.facing,
                    "Placement": crah.placement,
                }
            },
        )

    for pdu in layout.pdus:
        builder.add_box(
            ifc_class="IfcElectricDistributionBoard",
            predefined_type="DISTRIBUTIONBOARD",
            name=pdu.name,
            x_mm=pdu.x_mm,
            y_mm=pdu.y_mm,
            z_mm=pdu.z_mm,
            width_mm=pdu.width_mm,
            depth_mm=pdu.depth_mm,
            height_mm=pdu.height_mm,
            rotation_deg=FACING_ANGLES[pdu.facing],
            psets={
                "Pset_DCM_Power": {
                    "RatingKVA": float(pdu.rating_kva),
                    "ServesRow": pdu.serves_row,
                    "FacingDirection": pdu.facing,
                }
            },
        )

    for sp in layout.sprinklers:
        builder.add_box(
            ifc_class="IfcFireSuppressionTerminal",
            predefined_type="SPRINKLER",
            name=sp.name,
            x_mm=sp.x_mm,
            y_mm=sp.y_mm,
            z_mm=sp.z_mm,
            width_mm=sp.body_mm,
            depth_mm=sp.body_mm,
            height_mm=sp.body_mm,
        )

    written = builder.write(out_path) if out_path is not None else None
    return builder.model, written
