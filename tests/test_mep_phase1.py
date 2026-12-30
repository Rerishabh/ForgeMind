"""Phase 1 validation tests for `mep_routing` (layout + IFC4 fit-out writer)."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.placement
import ifcopenshell.util.unit
import ifcopenshell.validate
import numpy as np

from mep_routing import (
    HallLayout,
    build_fitout_ifc,
    ifc_writer,
    load_baseline_layout,
    load_offset_layout,
)
from mep_routing.layout import DEFAULT_INVESTIGATION_DIR


def _psets_of(product) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for rel in getattr(product, "IsDefinedBy", None) or []:
        if not rel.is_a("IfcRelDefinesByProperties"):
            continue
        defn = rel.RelatingPropertyDefinition
        if not defn.is_a("IfcPropertySet"):
            continue
        props: dict[str, object] = {}
        for p in defn.HasProperties or []:
            if p.is_a("IfcPropertySingleValue"):
                props[p.Name] = p.NominalValue.wrappedValue if p.NominalValue is not None else None
        out[defn.Name] = props
    return out


def _facing_from_placement(product) -> str | None:
    if product.ObjectPlacement is None:
        return "NORTH"
    mat = ifcopenshell.util.placement.get_local_placement(product.ObjectPlacement)
    deg = math.degrees(math.atan2(mat[1][0], mat[0][0])) % 360.0
    quad = round(deg / 90.0) % 4
    if abs(deg - quad * 90.0) > 1.0 and abs(deg - 360.0) > 1.0:
        return None
    return ("NORTH", "WEST", "SOUTH", "EAST")[quad]


def _world_bounds_mm(model: ifcopenshell.file, products: list) -> dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    out = {}
    it = ifcopenshell.geom.iterator(settings, model, 1, include=products)
    if not it.initialize():
        return out
    while True:
        shape = it.get()
        verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
        if verts.size:
            lo = tuple(float(v * 1000.0) for v in verts.min(axis=0))
            hi = tuple(float(v * 1000.0) for v in verts.max(axis=0))
            out[shape.id] = (lo, hi)  # type: ignore[assignment]
        if not it.next():
            break
    return out


class MepPhase1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.comparison = json.loads(
            (DEFAULT_INVESTIGATION_DIR / "task_comparison.json").read_text(encoding="utf-8")
        )["baseline_vs_offset"]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp.name)

        cls.base_layout = load_baseline_layout()
        cls.base_ifc_path = cls.tmp_path / "baseline_fitout.ifc"
        cls.base_model, _ = build_fitout_ifc(cls.base_layout, cls.base_ifc_path)

        cls.off_layout = load_offset_layout()
        cls.off_ifc_path = cls.tmp_path / "offset_fitout.ifc"
        cls.off_model, _ = build_fitout_ifc(cls.off_layout, cls.off_ifc_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _assert_express_valid(self, ifc_path: Path) -> ifcopenshell.file:
        model = ifcopenshell.open(str(ifc_path))
        self.assertEqual(model.schema, "IFC4")
        logger = ifcopenshell.validate.json_logger()
        ifcopenshell.validate.validate(model, logger, express_rules=True)
        self.assertEqual(logger.statements, [], f"EXPRESS validation failed: {logger.statements[:5]}")
        return model

    def _assert_layout_matches_ifc(self, layout: HallLayout, model: ifcopenshell.file, key: str) -> None:
        # 1. Exact counts vs task_comparison.json
        racks = [e for e in model.by_type("IfcFurniture") if e.ObjectType == "Rack"]
        cols = model.by_type("IfcColumn")
        crahs = model.by_type("IfcUnitaryEquipment")
        pdus = model.by_type("IfcElectricDistributionBoard")
        sprs = model.by_type("IfcFireSuppressionTerminal")

        self.assertEqual(len(racks), self.comparison["rack_count"][key])
        self.assertEqual(len(cols), self.comparison["column_count"][key] if "column_count" in self.comparison else len(layout.columns))
        self.assertEqual(len(crahs), self.comparison["crah_count"][key])
        self.assertEqual(len(pdus), self.comparison["pdu_count"][key])
        self.assertEqual(len(sprs), self.comparison["sprinkler_count"][key])

        # 2. Spatial hierarchy: Project -> Site -> Building -> Storey -> Space, elements contained in Space
        self.assertEqual(len(model.by_type("IfcProject")), 1)
        self.assertEqual(len(model.by_type("IfcSite")), 1)
        self.assertEqual(len(model.by_type("IfcBuilding")), 1)
        self.assertEqual(len(model.by_type("IfcBuildingStorey")), 1)
        spaces = model.by_type("IfcSpace")
        self.assertEqual(len(spaces), 1)
        hall_space = spaces[0]

        elements = [e for e in model.by_type("IfcElement") if not e.is_a("IfcFeatureElement")]
        for elem in elements:
            rels = getattr(elem, "ContainedInStructure", None) or []
            self.assertTrue(rels, f"{elem.Name} missing ContainedInStructure")
            self.assertEqual(rels[0].RelatingStructure.id(), hall_space.id())

        # 3. Units: mm file units, 2D profile points, and mm extrusion depths
        self.assertAlmostEqual(ifcopenshell.util.unit.calculate_unit_scale(model), 0.001, places=6)
        for prof in model.by_type("IfcArbitraryClosedProfileDef"):
            for pt in prof.OuterCurve.Points:
                self.assertEqual(len(pt.Coordinates), 2)

        # 4. World-space bounding boxes, elevations, facings, and Pset_DCM_* checks
        all_products = list(elements) + [hall_space]
        bounds = _world_bounds_mm(model, all_products)

        h_lo, h_hi = bounds[hall_space.id()]
        for i in range(3):
            self.assertAlmostEqual(h_lo[i], layout.hall_min_mm[i], delta=1.0)
            self.assertAlmostEqual(h_hi[i], layout.hall_max_mm[i], delta=1.0)

        rack_by_name = {r.Name: r for r in racks}
        for exp in layout.racks:
            prod = rack_by_name[exp.name]
            self.assertEqual(_facing_from_placement(prod), exp.facing)
            lo, hi = bounds[prod.id()]
            self.assertAlmostEqual(lo[0], exp.x_mm, delta=1.0)
            self.assertAlmostEqual(lo[1], exp.y_mm, delta=1.0)
            self.assertAlmostEqual(lo[2], exp.z_mm, delta=1.0)
            self.assertAlmostEqual(hi[0] - lo[0], exp.width_mm, delta=1.0)
            self.assertAlmostEqual(hi[1] - lo[1], exp.depth_mm, delta=1.0)
            self.assertAlmostEqual(hi[2] - lo[2], exp.height_mm, delta=1.0)

            pset = _psets_of(prod).get("Pset_DCM_Rack")
            self.assertIsNotNone(pset, f"{exp.name} missing Pset_DCM_Rack")
            self.assertIsInstance(pset["RackUnits"], int)
            self.assertIsInstance(pset["WidthMM"], float)
            self.assertIsInstance(pset["DepthMM"], float)
            self.assertEqual(pset["RowId"], exp.row_id)
            self.assertEqual(pset["FacingDirection"], exp.facing)
            self.assertEqual(pset["CabinetType"], exp.cabinet_type)
            self.assertEqual(pset["TileCoordinate"], exp.tile_coordinate)

        crah_by_name = {c.Name: c for c in crahs}
        for exp in layout.crahs:
            prod = crah_by_name[exp.name]
            self.assertEqual(_facing_from_placement(prod), exp.facing)
            lo, hi = bounds[prod.id()]
            self.assertAlmostEqual(lo[0], exp.x_mm, delta=1.0)
            self.assertAlmostEqual(lo[1], exp.y_mm, delta=1.0)
            self.assertAlmostEqual(hi[2] - lo[2], exp.height_mm, delta=1.0)
            pset = _psets_of(prod).get("Pset_DCM_Cooling")
            self.assertIsNotNone(pset)
            self.assertIsInstance(pset["CapacityKW"], float)
            self.assertIsInstance(pset["AirflowM3H"], float)
            self.assertEqual(pset["Placement"], exp.placement)

        pdu_by_name = {p.Name: p for p in pdus}
        for exp in layout.pdus:
            prod = pdu_by_name[exp.name]
            self.assertEqual(_facing_from_placement(prod), exp.facing)
            lo, hi = bounds[prod.id()]
            self.assertAlmostEqual(lo[0], exp.x_mm, delta=1.0)
            self.assertAlmostEqual(lo[1], exp.y_mm, delta=1.0)
            self.assertAlmostEqual(hi[2] - lo[2], exp.height_mm, delta=1.0)
            pset = _psets_of(prod).get("Pset_DCM_Power")
            self.assertIsNotNone(pset)
            self.assertIsInstance(pset["RatingKVA"], float)
            self.assertEqual(pset["ServesRow"], exp.serves_row)

        spr_by_name = {s.Name: s for s in sprs}
        for exp in layout.sprinklers:
            prod = spr_by_name[exp.name]
            lo, _ = bounds[prod.id()]
            self.assertAlmostEqual(lo[2], exp.z_mm, delta=1.0)

    def test_baseline_fitout_express_and_geometry(self) -> None:
        model = self._assert_express_valid(self.base_ifc_path)
        self.assertEqual(len(self.base_layout.racks), 128)
        self.assertEqual(len(self.base_layout.columns), 6)
        self.assertEqual(len(self.base_layout.crahs), 22)
        self.assertEqual(len(self.base_layout.pdus), 6)
        self.assertEqual(len(self.base_layout.sprinklers), 79)
        self._assert_layout_matches_ifc(self.base_layout, model, "baseline")

    def test_offset_fitout_express_and_geometry(self) -> None:
        model = self._assert_express_valid(self.off_ifc_path)
        self.assertEqual(len(self.off_layout.racks), 94)
        self.assertEqual(len(self.off_layout.columns), 8)
        self.assertEqual(len(self.off_layout.crahs), 16)
        self.assertEqual(len(self.off_layout.pdus), 4)
        self.assertEqual(len(self.off_layout.sprinklers), 104)
        self._assert_layout_matches_ifc(self.off_layout, model, "offset")

    def test_placement_api_receives_metres_while_profiles_use_mm(self) -> None:
        recorded_matrices: list[np.ndarray] = []
        orig_run = ifc_writer._run

        def spy_run(usecase: str, *args, **kwargs):
            if usecase == "geometry.edit_object_placement":
                recorded_matrices.append(np.array(kwargs["matrix"], dtype=float, copy=True))
            return orig_run(usecase, *args, **kwargs)

        with mock.patch.object(ifc_writer, "_run", side_effect=spy_run):
            model, _ = build_fitout_ifc(self.off_layout)

        self.assertTrue(recorded_matrices)
        # Hall max is 27000 mm = 27 m, so all placement translations must be in [0, 30] m (not thousands)
        max_trans = max(float(np.max(np.abs(m[:3, 3]))) for m in recorded_matrices)
        self.assertLess(max_trans, 50.0)
        self.assertGreater(max_trans, 10.0)
        # Extrusion depths must remain in mm (e.g. hall height 3050 mm, rack 2000 mm)
        depths = [s.Depth for s in model.by_type("IfcExtrudedAreaSolid")]
        self.assertIn(3050.0, depths)
        self.assertIn(2000.0, depths)


if __name__ == "__main__":
    unittest.main(verbosity=2)
