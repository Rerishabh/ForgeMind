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

"""Unit and integration tests for STEP parser, IFC4 validator, and serve.py."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

os.environ.setdefault("MODEL_NAME", "claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:4000/v1")

import ifc_generator  # noqa: E402
import ifc_validator  # noqa: E402
import serve  # noqa: E402


VALID_IFC = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition[DesignTransferView]'),'2;1');
FILE_NAME('model.ifc','2026-12-27T00:00:00',(''),(''),'ForgeMind','ForgeMind','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('1lXF4C$jXBsAD$f8IpBH0l',$,'dcbim_test',$,$,$,$,(#10),#5);
#2=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#3=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);
#4=IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.);
#5=IFCUNITASSIGNMENT((#3,#4,#2));
#6=IFCCARTESIANPOINT((0.,0.,0.));
#7=IFCDIRECTION((0.,0.,1.));
#8=IFCDIRECTION((1.,0.,0.));
#9=IFCAXIS2PLACEMENT3D(#6,#7,#8);
#10=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#9,$);
#11=IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#10,$,.MODEL_VIEW.,$);
#12=IFCSITE('00gV76XNn5wxa7Ft1prHlq',$,'SITE_test',$,$,$,$,$,$,$,$,$,$,$);
#13=IFCRELAGGREGATES('0wwycbEKfAaAnqlHQK9hBC',$,$,$,#1,(#12));
#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$,$);
#15=IFCRELAGGREGATES('2GHO6f6Ej0n9uKrB$iqoEL',$,$,$,#12,(#14));
#16=IFCLOCALPLACEMENT($,#9);
#17=IFCCARTESIANPOINTLIST2D(((0.,0.),(20.,0.),(20.,25.),(0.,25.),(0.,0.)));
#18=IFCINDEXEDPOLYCURVE(#17,(IFCLINEINDEX((1,2,3,4,5,1))),$);
#19=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#18);
#20=IFCEXTRUDEDAREASOLID(#19,#9,#7,9.);
#25=IFCSHAPEREPRESENTATION(#11,'Body','SweptSolid',(#20));
#26=IFCPRODUCTDEFINITIONSHAPE($,$,(#25));
#27=IFCBUILDINGSTOREY('3SNw4jIMT2v8cK4NTNp3Rl',$,'DH_P1_S1',$,$,$,$,$,$,0.);
#28=IFCBUILDINGSTOREY('1BOjTM$DH4qRTAozGPZ6Fo',$,'DH_P1_S2',$,$,$,$,$,$,4.5);
#29=IFCRELAGGREGATES('0DQRMvDED7jwNzGORPbyiz',$,$,$,#14,(#27,#28));
#30=IFCPROPERTYSET('1osWCvdxHCEgxO$SzAVbMU',$,'DCD_Layout',$,(#32,#33,#34,#35));
#31=IFCRELDEFINESBYPROPERTIES('3rUtvHMJfFDh8G88I5U1wc',$,$,$,(#14),#30);
#32=IFCPROPERTYSINGLEVALUE('LayoutId',$,IFCLABEL('DH_P1'),$);
#33=IFCPROPERTYSINGLEVALUE('LayoutType',$,IFCLABEL('data_hall'),$);
#34=IFCPROPERTYSINGLEVALUE('Phase',$,IFCINTEGER(1),$);
#35=IFCPROPERTYSINGLEVALUE('GrossFloorAreaM2',$,IFCREAL(1000.),$);
#58=IFCPROPERTYSET('10chWfKlzFmejvo5nIPc9L',$,'DCD_Networks',$,(#60));
#59=IFCRELDEFINESBYPROPERTIES('1deipJwlT53ebhtrKYd5Fz',$,$,$,(#12),#58);
#60=IFCPROPERTYSINGLEVALUE('json',$,IFCTEXT('{"networks":[{"id":"R1","type":"road","width_m":6.0,"geom":[[25,0],[35,0]]}],"graph":{"nodes":["DH_P1","GATE"],"edges":[{"u":"GATE","v":"DH_P1","type":"vehicle_access","via":"R1"}]}}'),$);
ENDSEC;
END-ISO-10303-21;
"""


class StepParserTests(unittest.TestCase):
  """Tests 1-8: STEP parser behavior."""

  def test_01_nested_parentheses(self):
    args = ifc_validator.parse_step_args("((10.,20.),(30.,40.)),#5")
    self.assertEqual(args[0], ((10.0, 20.0), (30.0, 40.0)))
    self.assertEqual(args[1], ifc_validator.StepRef(5))

  def test_02_quoted_strings_with_commas(self):
    args = ifc_validator.parse_step_args("'hello, world, 123',$,'a,b'")
    self.assertEqual(args, ["hello, world, 123", None, "a,b"])

  def test_03_escaped_apostrophes(self):
    args = ifc_validator.parse_step_args("'it''s a ''test'''")
    self.assertEqual(args, ["it's a 'test'"])

  def test_04_inline_typed_values(self):
    args = ifc_validator.parse_step_args("IFCLABEL('DH1'),IFCINTEGER(2),IFCREAL(1200.)")
    self.assertEqual(
        args,
        [
            ifc_validator.StepTyped("IFCLABEL", "DH1"),
            ifc_validator.StepTyped("IFCINTEGER", 2),
            ifc_validator.StepTyped("IFCREAL", 1200.0),
        ],
    )

  def test_05_enumerations(self):
    args = ifc_validator.parse_step_args(".ELEMENT.,.METRE.")
    self.assertEqual(
        args,
        [ifc_validator.StepEnum("ELEMENT"), ifc_validator.StepEnum("METRE")],
    )

  def test_06_null_and_derived_values(self):
    args = ifc_validator.parse_step_args("$,*,1")
    self.assertIsNone(args[0])
    self.assertIs(args[1], ifc_validator.DERIVED)
    self.assertEqual(args[2], 1)

  def test_07_duplicate_entity_ids(self):
    bad = VALID_IFC.replace("#15=IFCRELAGGREGATES", "#14=IFCRELAGGREGATES")
    doc = ifc_validator.parse_step_file(bad)
    self.assertTrue(any("Duplicate entity ID #14" in e for e in doc.errors))

  def test_08_dangling_references(self):
    bad = VALID_IFC.replace("#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26", "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#999,#26")
    doc = ifc_validator.parse_step_file(bad)
    self.assertTrue(any("dangling reference #999" in e for e in doc.errors))


class IfcBuildingTests(unittest.TestCase):
  """Tests 9-16: IfcBuilding 12-attribute schema and positions."""

  def test_09_valid_12_attribute_building(self):
    res = ifc_validator.validate_structural(VALID_IFC)
    self.assertTrue(res["passed"], res["errors"])

  def test_10_invalid_11_attribute_building(self):
    bad = VALID_IFC.replace(
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$,$);",
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$);",
    )
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("11 attributes, expected exactly 12" in e for e in res["errors"]))

  def test_11_invalid_13_attribute_building(self):
    bad = VALID_IFC.replace(
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$,$);",
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$,$,$);",
    )
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("13 attributes, expected exactly 12" in e for e in res["errors"]))

  def test_12_wrong_object_placement_at_pos_6(self):
    bad = VALID_IFC.replace(
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$,$);",
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#9,#26,$,.ELEMENT.,$,$,$);",
    )
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("pos 6 ObjectPlacement must be IfcLocalPlacement" in e for e in res["errors"]))

  def test_13_correct_representation_at_pos_7(self):
    res = ifc_validator.validate_structural(VALID_IFC)
    self.assertTrue(res["passed"])

  def test_14_null_representation(self):
    bad = VALID_IFC.replace(
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$,$);",
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,$,$,.ELEMENT.,$,$,$);",
    )
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("pos 7 Representation is NULL" in e for e in res["errors"]))

  def test_15_wrong_entity_type_at_pos_7(self):
    bad = VALID_IFC.replace(
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#26,$,.ELEMENT.,$,$,$);",
        "#14=IFCBUILDING('107qwQvHb1puCtejP3qw6s',$,'DH_P1',$,$,#16,#25,$,.ELEMENT.,$,$,$);",
    )
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("pos 7 must reference IfcProductDefinitionShape" in e for e in res["errors"]))

  def test_16_invalid_composition_type_at_pos_9(self):
    bad = VALID_IFC.replace(".ELEMENT.", ".INVALID.")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("pos 9 CompositionType invalid" in e for e in res["errors"]))


class RepresentationChainTests(unittest.TestCase):
  """Tests 17-22: Representation chain."""

  def test_17_valid_chain(self):
    self.assertTrue(ifc_validator.validate_structural(VALID_IFC)["passed"])

  def test_18_missing_product_definition_shape(self):
    bad = VALID_IFC.replace("#26=IFCPRODUCTDEFINITIONSHAPE($,$,(#25));\n", "")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])

  def test_19_missing_body_representation(self):
    bad = VALID_IFC.replace("'Body','SweptSolid'", "'Axis','SweptSolid'")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("no 'Body' IfcShapeRepresentation" in e for e in res["errors"]))

  def test_20_wrong_representation_type(self):
    bad = VALID_IFC.replace("'Body','SweptSolid'", "'Body','BoundingBox'")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("BoundingBox" in e for e in res["errors"]))

  def test_21_missing_swept_solid(self):
    bad = VALID_IFC.replace("#25=IFCSHAPEREPRESENTATION(#11,'Body','SweptSolid',(#20));", "#25=IFCSHAPEREPRESENTATION(#11,'Body','SweptSolid',());")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("no IfcExtrudedAreaSolid" in e for e in res["errors"]))

  def test_22_broken_profile_reference(self):
    bad = VALID_IFC.replace("#19=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#18);", "#19=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,$);")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("missing OuterCurve reference" in e for e in res["errors"]))


class SpatialHierarchyTests(unittest.TestCase):
  """Tests 23-26: Spatial hierarchy."""

  def test_23_valid_project_to_site_aggregation(self):
    self.assertTrue(ifc_validator.validate_structural(VALID_IFC)["passed"])

  def test_24_missing_project_to_site_aggregation(self):
    bad = VALID_IFC.replace("#13=IFCRELAGGREGATES('0wwycbEKfAaAnqlHQK9hBC',$,$,$,#1,(#12));\n", "")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("not aggregated under IfcProject" in e for e in res["errors"]))

  def test_25_missing_building_to_site_aggregation(self):
    bad = VALID_IFC.replace("#15=IFCRELAGGREGATES('2GHO6f6Ej0n9uKrB$iqoEL',$,$,$,#12,(#14));\n", "")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("not aggregated under IfcSite" in e for e in res["errors"]))

  def test_26_missing_required_building(self):
    res = ifc_validator.validate_structural(VALID_IFC, required_buildings=["DH_P1", "SUB"])
    self.assertFalse(res["passed"])
    self.assertTrue(any("Missing required building SUB" in e for e in res["errors"]))


class PropertySetAndStoreyTests(unittest.TestCase):
  """Tests 27-34: DCD_Layout and IfcBuildingStorey."""

  def test_27_valid_dcd_layout(self):
    self.assertTrue(ifc_validator.validate_structural(VALID_IFC)["passed"])

  def test_28_missing_required_property(self):
    bad = VALID_IFC.replace("#33=IFCPROPERTYSINGLEVALUE('LayoutType',$,IFCLABEL('data_hall'),$);\n", "").replace("#32,#33,#34,#35", "#32,#34,#35")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("DCD_Layout missing LayoutType" in e for e in res["errors"]))

  def test_29_incorrect_property_type(self):
    bad = VALID_IFC.replace("IFCPROPERTYSINGLEVALUE('Phase',$,IFCINTEGER(1),$)", "IFCPROPERTYSINGLEVALUE('Phase',$,IFCTEXT('1'),$)")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("DCD_Layout.Phase has type IFCTEXT" in e for e in res["errors"]))

  def test_30_incorrect_layout_id(self):
    bad = VALID_IFC.replace("IFCPROPERTYSINGLEVALUE('LayoutId',$,IFCLABEL('DH_P1'),$)", "IFCPROPERTYSINGLEVALUE('LayoutId',$,IFCLABEL('WRONG'),$)")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("does not match DCD_Layout.LayoutId" in e for e in res["errors"]))

  def test_31_missing_required_storey(self):
    bad = VALID_IFC.replace("#29=IFCRELAGGREGATES('0DQRMvDED7jwNzGORPbyiz',$,$,$,#14,(#27,#28));\n", "")
    res = ifc_validator.validate_structural(bad, storeyed_ids={"DH_P1"})
    self.assertFalse(res["passed"])
    self.assertTrue(any("missing IfcBuildingStorey entities" in e for e in res["errors"]))

  def test_32_duplicate_storey_elevations(self):
    bad = VALID_IFC.replace("4.5);", "0.);")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("duplicate storey elevations" in e for e in res["errors"]))

  def test_33_invalid_storey_elevation(self):
    bad = VALID_IFC.replace("4.5);", "15.0);")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("outside solid z-range" in e for e in res["errors"]))

  def test_34_incorrect_gfa(self):
    bad = VALID_IFC.replace("IFCREAL(1000.)", "IFCREAL(500.)")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("mismatches measured_area=" in e for e in res["errors"]))


class NetworkTests(unittest.TestCase):
  """Tests 35-39: DCD_Networks."""

  def test_35_valid_dcd_networks(self):
    self.assertTrue(ifc_validator.validate_structural(VALID_IFC)["passed"])

  def test_36_missing_network_property(self):
    bad = VALID_IFC.replace("#58=IFCPROPERTYSET('10chWfKlzFmejvo5nIPc9L',$,'DCD_Networks',$,(#60));", "#58=IFCPROPERTYSET('10chWfKlzFmejvo5nIPc9L',$,'DCD_Networks',$,());")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("DCD_Networks missing 'json' property" in e for e in res["errors"]))

  def test_37_invalid_json(self):
    bad = VALID_IFC.replace('{"networks":[{"id":"R1","type":"road","width_m":6.0,"geom":[[25,0],[35,0]]}],"graph":{"nodes":["DH_P1","GATE"],"edges":[{"u":"GATE","v":"DH_P1","type":"vehicle_access","via":"R1"}]}}', "{bad-json")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("invalid JSON" in e for e in res["errors"]))

  def test_38_invalid_graph_references(self):
    bad = VALID_IFC.replace('"v":"DH_P1"', '"v":"UNKNOWN_NODE"')
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("unknown node" in e for e in res["errors"]))

  def test_39_incorrect_property_set_attachment(self):
    bad = VALID_IFC.replace(
        "#59=IFCRELDEFINESBYPROPERTIES('1deipJwlT53ebhtrKYd5Fz',$,$,$,(#12),#58);",
        "#59=IFCRELDEFINESBYPROPERTIES('1deipJwlT53ebhtrKYd5Fz',$,$,$,(#14),#58);",
    )
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("DCD_Networks must be attached to IfcSite" in e for e in res["errors"]))


class IntegrationTests(unittest.TestCase):
  """Tests 40-42: Worker/verifier/validator integration."""

  def test_40_worker_does_not_finalize_after_structural_failure(self):
    class FakeSession:
      instruction = "Build submission/model.ifc"
      workdir = "/app"
      mcp_servers = []
      def __init__(self):
        self.logs = []
        self.final_message = ""
      def time_left(self):
        return 1000.0
      async def log(self, msg):
        self.logs.append(msg)
      async def read_file(self, path):
        if path == "submission/model.ifc":
          # Return invalid 11-attr IFC first, then valid IFC after fix round
          return (VALID_IFC if self.fix_called else VALID_IFC.replace(",$,$,$);", ",$,$);")).encode()
        raise serve.taskbridge.TaskError("not found")

    session = FakeSession()
    session.fix_called = False
    calls = []

    async def fake_agent(sess, messages, tools, until, final=False, mcp_registry=None):
      calls.append((len(tools), messages[-1]["content"][:60]))
      if len(calls) == 1:
        return "plan"
      if len(calls) == 2:
        return "initial summary"
      if len(calls) == 3:
        # Even if verifier says PASS, independent structural gate must catch the 11-attr error!
        return "PASS"
      if len(calls) == 4:
        session.fix_called = True
        return "fixed summary"
      return "PASS"

    orig_agent = serve.agent
    serve.agent = fake_agent
    try:
      out = asyncio.run(serve.solve(session))
    finally:
      serve.agent = orig_agent

    self.assertEqual(out, "fixed summary")
    self.assertTrue(session.fix_called)

  def test_41_skipped_geometry_validation_reported_unverified(self):
    # If ifcopenshell is absent, geometry.verified must be False; if present, verified is True.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
      p = Path(td) / "model.ifc"
      p.write_text(VALID_IFC, encoding="utf-8")
      rep = ifc_validator.validate_file(str(p))
      self.assertTrue(rep["structural"]["passed"])
      self.assertIn("verified", rep["geometry"])
      if not rep["geometry"]["verified"]:
        self.assertFalse(rep["geometry"]["passed"])
      self.assertFalse(rep["engineering"]["verified"])

  def test_42_verifier_has_independent_validate_ifc_tool(self):
    ro_names = {t["function"]["name"] for t in serve.READ_ONLY}
    self.assertIn("validate_ifc", ro_names)
    self.assertIn("validate_ifc", serve.VERIFIER)


class ProgramCrossCheckRegressionTests(unittest.TestCase):
  """Regression tests for smoke-test-3 DCD_Layout, storey, and gate fixes."""

  PROGRAM_AV = {
      "site": {"parcel": [[0, 0], [100, 0], [100, 100], [0, 100]]},
      "program": [
          {
              "id": "DH_P1",
              "type": "data_hall",
              "phase": 1,
              "min_gfa_m2": 1000,
          }
      ],
  }

  def _validate_with_av(self, ifc_text: str, av_data: dict | None = None):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
      ifc_p = Path(td) / "model.ifc"
      ifc_p.write_text(ifc_text, encoding="utf-8")
      av_p = None
      if av_data is not None:
        av_p = Path(td) / "agent_view.json"
        av_p.write_text(json.dumps(av_data), encoding="utf-8")
      return ifc_validator.validate_file(str(ifc_p), agent_view_path=str(av_p) if av_p else None)

  def test_43_layout_type_copied_from_id_fails(self):
    bad = VALID_IFC.replace("IFCLABEL('data_hall')", "IFCLABEL('DH_P1')")
    rep = self._validate_with_av(bad, self.PROGRAM_AV)
    self.assertFalse(rep["structural"]["passed"])
    self.assertTrue(
        any("LayoutType='DH_P1' does not match expected program type 'data_hall'" in e for e in rep["structural"]["errors"])
    )

  def test_44_layout_type_data_hall_passes(self):
    rep = self._validate_with_av(VALID_IFC, self.PROGRAM_AV)
    self.assertTrue(rep["structural"]["passed"], rep["structural"]["errors"])

  def test_45_missing_required_storey_fails_with_agent_view(self):
    bad = VALID_IFC.replace("#29=IFCRELAGGREGATES('0DQRMvDED7jwNzGORPbyiz',$,$,$,#14,(#27,#28));\n", "")
    rep = self._validate_with_av(bad, self.PROGRAM_AV)
    self.assertFalse(rep["structural"]["passed"])
    self.assertTrue(any("missing IfcBuildingStorey entities" in e for e in rep["structural"]["errors"]))

  def test_46_correctly_associated_storey_passes(self):
    rep = self._validate_with_av(VALID_IFC, self.PROGRAM_AV)
    self.assertTrue(rep["structural"]["passed"], rep["structural"]["errors"])

  def test_47_mismatched_phase_and_missing_layout_id_rejected(self):
    bad_phase = VALID_IFC.replace("IFCPROPERTYSINGLEVALUE('Phase',$,IFCINTEGER(1),$)", "IFCPROPERTYSINGLEVALUE('Phase',$,IFCINTEGER(2),$)")
    rep_phase = self._validate_with_av(bad_phase, self.PROGRAM_AV)
    self.assertFalse(rep_phase["structural"]["passed"])
    self.assertTrue(any("Phase=2.0 does not match expected program phase 1" in e for e in rep_phase["structural"]["errors"]))

    bad_lid = VALID_IFC.replace("IFCPROPERTYSINGLEVALUE('LayoutId',$,IFCLABEL('DH_P1'),$)", "IFCPROPERTYSINGLEVALUE('LayoutId',$,IFCLABEL('OTHER'),$)")
    rep_lid = self._validate_with_av(bad_lid, self.PROGRAM_AV)
    self.assertFalse(rep_lid["structural"]["passed"])
    self.assertTrue(any("does not match DCD_Layout.LayoutId" in e for e in rep_lid["structural"]["errors"]))

  def test_48_missing_agent_view_warns_skipped_program_checks(self):
    rep = self._validate_with_av(VALID_IFC, None)
    self.assertTrue(rep["structural"]["passed"])
    self.assertTrue(any("program-specific" in w and "skipped" in w for w in rep["structural"]["warnings"]))

  def test_49_solve_blocks_finalization_when_latest_ifc_invalid(self):
    class AlwaysInvalidSession:
      instruction = "Deliver submission/model.ifc"
      workdir = "/app"
      mcp_servers = []
      def __init__(self):
        self.logs = []
        self.final_message = ""
      def time_left(self):
        return 1000.0
      async def log(self, msg):
        self.logs.append(msg)
      async def read_file(self, path):
        if path == "submission/model.ifc":
          return VALID_IFC.replace("IFCLABEL('data_hall')", "IFCLABEL('DH_P1')").encode()
        if path == "agent_view.json":
          return json.dumps(ProgramCrossCheckRegressionTests.PROGRAM_AV).encode()
        raise serve.taskbridge.TaskError("not found")

    async def fake_agent(sess, messages, tools, until, final=False, mcp_registry=None):
      return "PASS"

    orig_agent = serve.agent
    serve.agent = fake_agent
    try:
      with self.assertRaises(RuntimeError) as ctx:
        asyncio.run(serve.solve(AlwaysInvalidSession()))
      self.assertIn("Finalization blocked", str(ctx.exception))
    finally:
      serve.agent = orig_agent


class RoadCollisionTests(unittest.TestCase):
  """Tests 50-54: Pure-Python road_clear_of_buildings and world placement checks."""

  def _with_road(self, ifc_text: str, geom: list[list[float]]) -> dict:
    old = '"geom":[[25,0],[35,0]]'
    new = f'"geom":{json.dumps(geom)}'
    return ifc_validator.validate_structural(ifc_text.replace(old, new))

  def test_50_road_crossing_building_fails(self):
    res = self._with_road(VALID_IFC, [[-5, 10], [25, 10]])
    self.assertFalse(res["passed"])
    self.assertTrue(any("road R1 crosses DH_P1" in e for e in res["errors"]))

  def test_51_road_endpoint_inside_building_fails(self):
    res = self._with_road(VALID_IFC, [[25, 10], [10, 10]])
    self.assertFalse(res["passed"])
    self.assertTrue(any("road R1 crosses DH_P1" in e for e in res["errors"]))

  def test_52_road_clear_of_buildings_passes(self):
    res = self._with_road(VALID_IFC, [[25, -5], [25, 30], [-5, 30]])
    self.assertTrue(res["passed"], res["errors"])

  def test_53_road_touching_building_boundary_fails(self):
    # Matches geobench/geometry.py: boundary counts as inside / closed=True intersection
    res = self._with_road(VALID_IFC, [[20, -5], [20, 30]])
    self.assertFalse(res["passed"])
    self.assertTrue(any("road R1 crosses DH_P1" in e for e in res["errors"]))

  def test_54_non_origin_placement_world_coords_respected(self):
    # Move DH_P1 IfcLocalPlacement to (50, 100, 0) -> world footprint [50, 70] x [100, 125]
    shifted = VALID_IFC.replace(
        "#16=IFCLOCALPLACEMENT($,#9);",
        "#61=IFCCARTESIANPOINT((50.,100.,0.));\n#62=IFCAXIS2PLACEMENT3D(#61,#7,#8);\n#16=IFCLOCALPLACEMENT($,#62);",
    )
    # Road at (5, 10) -> (15, 10) would collide in local coords, but is clear in world coords
    res_clear = self._with_road(shifted, [[5, 10], [15, 10]])
    self.assertTrue(res_clear["passed"], res_clear["errors"])

    # Road at (45, 110) -> (75, 110) crosses shifted world footprint
    res_hit = self._with_road(shifted, [[45, 110], [75, 110]])
    self.assertFalse(res_hit["passed"])
    self.assertTrue(any("road R1 crosses DH_P1" in e for e in res_hit["errors"]))


class GfaAndStoreyRegressionTests(unittest.TestCase):
  """Tests A-E: Measured GFA, min_area_m2, storey aggregation, and finalization gate."""

  DH_PROGRAM_AV = {
      "site": {"parcel": [[0, 0], [320, 0], [320, 280], [0, 280]]},
      "program": [
          {
              "id": "DH_P1",
              "type": "data_hall",
              "phase": 1,
              "min_area_m2": 4500,
              "min_gfa_m2": 7200,
          }
      ],
  }

  def _make_dh_ifc(self, w: float, h: float, gfa: float, *, include_storeys: bool = True, aggregate_to_site: bool = False) -> str:
    ifc = (
        VALID_IFC
        .replace("(20.,0.),(20.,25.),(0.,25.)", f"({w}.,0.),({w}.,{h}.),(0.,{h}.)")
        .replace("IFCREAL(1000.)", f"IFCREAL({gfa}.)")
        .replace("[[25,0],[35,0]]", "[[200,0],[210,0]]")
    )
    if not include_storeys:
      ifc = ifc.replace("#29=IFCRELAGGREGATES('0DQRMvDED7jwNzGORPbyiz',$,$,$,#14,(#27,#28));\n", "")
    elif aggregate_to_site:
      ifc = ifc.replace(
          "#29=IFCRELAGGREGATES('0DQRMvDED7jwNzGORPbyiz',$,$,$,#14,(#27,#28));",
          "#29=IFCRELAGGREGATES('0DQRMvDED7jwNzGORPbyiz',$,$,$,#12,(#27,#28));",
      )
    return ifc

  def _validate(self, ifc_text: str):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
      ifc_p = Path(td) / "model.ifc"
      av_p = Path(td) / "agent_view.json"
      ifc_p.write_text(ifc_text, encoding="utf-8")
      av_p.write_text(json.dumps(self.DH_PROGRAM_AV), encoding="utf-8")
      return ifc_validator.validate_file(str(ifc_p), agent_view_path=str(av_p))

  def test_55_a_incorrect_gfa_10x10_missing_storeys(self):
    bad = self._make_dh_ifc(10, 10, 7200, include_storeys=False)
    rep = self._validate(bad)
    self.assertFalse(rep["structural"]["passed"])
    errs = rep["structural"]["errors"]
    self.assertTrue(any("missing IfcBuildingStorey entities" in e for e in errs), errs)
    self.assertTrue(any("GrossFloorAreaM2=7200.00 m^2 mismatches measured_area=100.00 m^2 * 0 storeys" in e for e in errs), errs)
    self.assertTrue(any("below program min_area_m2 4500" in e for e in errs), errs)

  def test_56_b_valid_data_hall_90x50_two_storeys(self):
    ok = self._make_dh_ifc(90, 50, 9000, include_storeys=True)
    rep = self._validate(ok)
    self.assertTrue(rep["structural"]["passed"], rep["structural"]["errors"])

  def test_57_c_insufficient_footprint_below_min_area(self):
    bad = self._make_dh_ifc(40, 50, 4000, include_storeys=True)
    rep = self._validate(bad)
    self.assertFalse(rep["structural"]["passed"])
    self.assertTrue(any("measured footprint area 2000.00 m^2 is below program min_area_m2 4500" in e for e in rep["structural"]["errors"]))

  def test_58_d_incorrect_storey_aggregation_fails(self):
    bad = self._make_dh_ifc(90, 50, 9000, include_storeys=True, aggregate_to_site=True)
    rep = self._validate(bad)
    self.assertFalse(rep["structural"]["passed"])
    self.assertTrue(any("missing IfcBuildingStorey entities" in e for e in rep["structural"]["errors"]))

  def test_59_e_finalization_protection_blocks_invalid_gfa_and_storeys(self):
    bad_ifc = self._make_dh_ifc(10, 10, 7200, include_storeys=False)

    class InvalidGfaSession:
      instruction = "Deliver submission/model.ifc"
      workdir = "/app"
      mcp_servers = []
      def __init__(self):
        self.logs = []
        self.final_message = ""
      def time_left(self):
        return 1000.0
      async def log(self, msg):
        self.logs.append(msg)
      async def read_file(self, path):
        if path == "submission/model.ifc":
          return bad_ifc.encode()
        if path == "agent_view.json":
          return json.dumps(GfaAndStoreyRegressionTests.DH_PROGRAM_AV).encode()
        raise serve.taskbridge.TaskError("not found")

    async def fake_agent(sess, messages, tools, until, final=False, mcp_registry=None):
      return "PASS"

    orig_agent = serve.agent
    serve.agent = fake_agent
    try:
      with self.assertRaises(RuntimeError) as ctx:
        asyncio.run(serve.solve(InvalidGfaSession()))
      self.assertIn("Finalization blocked", str(ctx.exception))
      self.assertIn("missing IfcBuildingStorey entities", str(ctx.exception))
      self.assertIn("GrossFloorAreaM2=7200.00", str(ctx.exception))
    finally:
      serve.agent = orig_agent


class GeneratorAndHardeningTests(unittest.TestCase):
  """Tests 60-71: Deterministic IFC generator, EX_ rejection, footer, extent, atomic write."""

  SEVEN_BUILDING_AV = {
      "site": {"parcel": [[0, 0], [320, 0], [320, 280], [0, 280]]},
      "program": [
          {"id": "DH_P1", "type": "data_hall", "phase": 1, "min_area_m2": 4500, "min_gfa_m2": 7200},
          {"id": "DH_P2", "type": "data_hall", "phase": 2, "min_area_m2": 4500, "min_gfa_m2": 7200},
          {"id": "SUB", "type": "substation", "phase": 1, "min_area_m2": 1000},
          {"id": "GEN", "type": "generator_yard", "phase": 1, "min_area_m2": 500},
          {"id": "CTP", "type": "cooling_plant", "phase": 1, "min_area_m2": 800},
          {"id": "BRM", "type": "berm", "phase": 1, "min_area_m2": 300},
          {"id": "RET", "type": "stormwater_retention", "phase": 1, "min_area_m2": 100},
      ],
  }

  VALID_PLAN = {
      "buildings": [
          {"id": "DH_P1", "x": 20, "y": 20, "width": 90, "height": 50, "height_m": 9.0, "storeys": [0.0, 4.5]},
          {"id": "DH_P2", "x": 20, "y": 190, "width": 90, "height": 50, "height_m": 9.0, "storeys": [0.0, 4.5]},
          {"id": "SUB", "x": 180, "y": 20, "width": 40, "height": 25, "height_m": 5.0},
          {"id": "GEN", "x": 180, "y": 60, "width": 25, "height": 20, "height_m": 5.0},
          {"id": "CTP", "x": 130, "y": 20, "width": 40, "height": 20, "height_m": 5.0},
          {"id": "BRM", "x": 130, "y": 60, "width": 30, "height": 10, "height_m": 3.0},
          {"id": "RET", "x": 240, "y": 20, "width": 15, "height": 10, "height_m": 0.0},
      ],
      "networks": [
          {"id": "ROAD_P1", "type": "road", "width_m": 6.0, "phase": 1, "geom": [[120, 0], [120, 260]]},
          {"id": "MV_P1", "type": "mv_power", "phase": 1, "geom": [[320, 195], [200, 30], [65, 45]]},
      ],
      "graph": {
          "nodes": ["GATE", "DH_P1", "DH_P2", "SUB", "GEN", "CTP", "BRM", "RET"],
          "edges": [
              {"u": "GATE", "v": "DH_P1", "type": "vehicle_access", "via": "ROAD_P1"},
              {"u": "SUB", "v": "DH_P1", "type": "power_feed", "via": "MV_P1"},
          ],
      },
  }

  def test_60_valid_fresh_seven_building_ifc_generated(self):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
      out_p = Path(td) / "submission" / "model.ifc"
      res = ifc_generator.generate_and_write_ifc(
          self.VALID_PLAN, out_p, agent_view=self.SEVEN_BUILDING_AV
      )
      self.assertTrue(res["ok"], res["report"])
      self.assertTrue(out_p.is_file())
      text = out_p.read_text(encoding="utf-8")
      self.assertNotIn("EX_", text)
      self.assertTrue(text.strip().endswith("END-ISO-10303-21;"))

  def test_61_reject_ex_building_ids(self):
    bad = VALID_IFC.replace("'DH_P1'", "'EX_DH1'")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("EX_DH1" in e for e in res["errors"]))

  def test_62_reject_ex_network_and_graph_ids(self):
    bad = VALID_IFC.replace('"R1"', '"EX_road"').replace('"DH_P1","GATE"', '"EX_DH1","GATE"').replace('"v":"DH_P1"', '"v":"EX_DH1"')
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("EX_road" in e for e in res["errors"]))
    self.assertTrue(any("EX_DH1" in e for e in res["errors"]))

  def test_63_missing_required_program_buildings(self):
    text = ifc_generator.generate_ifc_text(
        {"buildings": [self.VALID_PLAN["buildings"][0]], "networks": self.VALID_PLAN["networks"], "graph": self.VALID_PLAN["graph"]},
        agent_view=self.SEVEN_BUILDING_AV,
    )
    res = ifc_validator.validate_structural(
        text,
        program_spec={p["id"]: p for p in self.SEVEN_BUILDING_AV["program"]},
        parcel=self.SEVEN_BUILDING_AV["site"]["parcel"],
    )
    self.assertFalse(res["passed"])
    self.assertTrue(any("Missing required building SUB" in e for e in res["errors"]))

  def test_64_missing_ifc_footer_rejected(self):
    bad = VALID_IFC.replace("END-ISO-10303-21;\n", "")
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("END-ISO-10303-21" in e for e in res["errors"]))

  def test_65_entities_after_footer_rejected(self):
    bad = VALID_IFC + "#999=IFCCARTESIANPOINT((0.,0.,0.));\n"
    res = ifc_validator.validate_structural(bad)
    self.assertFalse(res["passed"])
    self.assertTrue(any("after closing marker END-ISO-10303-21" in e for e in res["errors"]))

  def test_66_undersized_example_like_scene_extent_rejected(self):
    # 20x25 m single building on 320x280 m parcel -> extent 25 m < 320/5 = 64 m
    res = ifc_validator.validate_structural(
        VALID_IFC, parcel=self.SEVEN_BUILDING_AV["site"]["parcel"]
    )
    self.assertFalse(res["passed"])
    self.assertTrue(any("Scene extent" in e and "implausible" in e for e in res["errors"]))

  def test_67_atomic_generation_preserves_previous_valid_deliverable(self):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
      out_p = Path(td) / "submission" / "model.ifc"
      ok_res = ifc_generator.generate_and_write_ifc(
          self.VALID_PLAN, out_p, agent_view=self.SEVEN_BUILDING_AV
      )
      self.assertTrue(ok_res["ok"])
      original_bytes = out_p.read_bytes()

      # Now attempt an invalid plan (road crosses DH_P1)
      bad_plan = json.loads(json.dumps(self.VALID_PLAN))
      bad_plan["networks"][0]["geom"] = [[60, 0], [60, 260]]
      bad_res = ifc_generator.generate_and_write_ifc(
          bad_plan, out_p, agent_view=self.SEVEN_BUILDING_AV
      )
      self.assertFalse(bad_res["ok"])
      self.assertFalse(bad_res["written"])
      self.assertEqual(out_p.read_bytes(), original_bytes)


class ReasoningEffortProxyTests(unittest.TestCase):
  """Tests 68-70: Local proxy reasoning_effort translation vs native Claude."""

  def test_68_local_proxy_never_sends_max_uses_high(self):
    for env in (
        {"MODEL_PROXY_URL": "http://127.0.0.1:4000"},
        {"OPENAI_BASE_URL": "http://127.0.0.1:4000/v1"},
        {"OPENAI_BASE_URL": "http://localhost:4000/v1"},
        {"OPENAI_BASE_URL": "http://host.docker.internal:4000/v1"},
        {"OPENAI_BASE_URL": "http://172.25.5.129:4000/v1"},
    ):
      effort = serve.resolve_reasoning_effort("claude-opus-5-5", env=env)
      self.assertEqual(effort, "high", env)
      self.assertNotEqual(effort, "max", env)

  def test_69_native_claude_endpoint_preserves_max(self):
    for env in (
        {},
        {"OPENAI_BASE_URL": "https://api.anthropic.com/v1"},
    ):
      effort = serve.resolve_reasoning_effort("claude-opus-5-5", env=env)
      self.assertEqual(effort, "max", env)

  def test_70_agent_passes_translated_effort_to_client(self):
    import types

    captured = []

    class FakeCompletions:
      async def create(self, **kwargs):
        captured.append(kwargs)
        msg = types.SimpleNamespace(
            content="done",
            tool_calls=None,
            model_dump=lambda exclude_none=True: {"role": "assistant", "content": "done"},
        )
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
            usage=None,
        )

    class FakeSession:
      def time_left(self):
        return 600.0

    orig_client = serve.client
    orig_base = os.environ.get("OPENAI_BASE_URL")
    serve.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))
    try:
      os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:4000/v1"
      out = asyncio.run(serve.agent(FakeSession(), [{"role": "user", "content": "hi"}], serve.READ_ONLY, 60))
      self.assertEqual(out, "done")
      self.assertEqual(captured[-1]["reasoning_effort"], "high")
    finally:
      serve.client = orig_client
      if orig_base is None:
        os.environ.pop("OPENAI_BASE_URL", None)
      else:
        os.environ["OPENAI_BASE_URL"] = orig_base


if __name__ == "__main__":
  unittest.main(verbosity=2)
