"""Deliverable builders (XLSX, DXF, MD, JSON, ZIP) for seismic-diaphragm-shear."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import ezdxf
from openpyxl import Workbook

from .solver import DEFAULT_TASK_DIR, load_task_data, solve_design


def _build_constraint_register_xlsx(rmap: dict[str, Any], out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "REGISTER"
    ws.append(["DOCUMENT", "CLAUSE", "VALUE", "ITEMS BOUND", "REQUIREMENT"])

    for req in rmap["requirements"]:
        doc_key = req["doc"]
        doc_aliases = (rmap["docs"].get(doc_key) or {}).get("aliases") or [doc_key]
        doc_str = doc_aliases[0]
        clause_str = str(req["clause"])
        val = req["value"]
        val_str = str(val)
        binds_str = ", ".join(str(b) for b in req.get("binds", []))
        what_str = str(req.get("what", ""))
        ws.append([doc_str, clause_str, val_str, binds_str, what_str])

    wb.save(out_path)


def _build_seismic_calculations_xlsx(
    truth: dict[str, Any],
    design: dict[str, Any],
    ana: dict[str, Any],
    costs: dict[str, float],
    out_path: Path,
) -> None:
    wb = Workbook()
    wb.remove(wb.active)

    sb = design["seismic_basis"]
    rep = design["reported"]

    # 1. WEIGHTS
    ws = wb.create_sheet("WEIGHTS")
    ws.append(["Component", "Value", "Units", "Notes"])
    ws.append(["Roof Area", truth["roof_area_sf"], "sf", f"{truth['lx']} x {truth['ly']} ft less openings"])
    ws.append(["Roof Dead Load", truth["roof_dl_psf"], "psf", "Deck + roofing + MEP"])
    ws.append(["Total RTU Weight", sum(u["w"] for u in truth["rtus"]), "kips", "Existing RTUs"])
    for l, w in truth["wall_trib_kips"].items():
        ws.append([f"Wall Line {l} Tributary Weight", round(w, 3), "kips", f"{truth['wall_trib_plf'][l]:.1f} plf"])
    ws.append(["Effective Seismic Weight W", round(sb["W_kips"], 3), "kips", "Total base seismic weight"])

    # 2. BASE_SHEAR
    ws = wb.create_sheet("BASE_SHEAR")
    ws.append(["Parameter", "Value", "Units", "Basis"])
    ws.append(["SFRS", design["sfrs"], "-", design["diaphragm_method"]])
    ws.append(["Design Format", design["design_format"], "-", "ASCE 7-22"])
    ws.append(["SDS", sb["sds"], "g", "GEO-2026-071 / Site Class D"])
    ws.append(["SD1", sb["sd1"], "g", "GEO-2026-071 / Site Class D"])
    ws.append(["Ie", sb["ie"], "-", "Risk Category III"])
    ws.append(["R", sb["R"], "-", "ASCE 7-22 Table 12.2-1"])
    ws.append(["Cd", sb["cd"], "-", "ASCE 7-22 Table 12.2-1"])
    ws.append(["Omega0 (collector)", sb["omega0_collector"], "-", "Flexible diaphragm reduction applied"])
    ws.append(["Ta", round(sb["T_sec"], 4), "sec", "ASCE 7-22 12.8.2"])
    ws.append(["Cs", round(sb["cs"], 5), "-", "Governing seismic response coefficient"])
    ws.append(["V_base", round(sb["V_kips"], 3), "kips", "Cs * W"])

    # 3. DIAPHRAGM_FORCES
    ws = wb.create_sheet("DIAPHRAGM_FORCES")
    ws.append(["Direction / Scenario", "Wpx (kips)", "Fpx (kips)", "wpx (plf)", "Max Unit Shear (plf)", "Ax"])
    for d in ("X", "Y"):
        ws.append([f"Direction {d}", rep["wpx_kips"][d], rep["fpx_kips"][d], rep["wpx_plf"][d], "-", "-"])
    for sid, e in ana["scen"].items():
        ws.append([sid, "-", "-", "-", rep["diaphragm_unit_shear_plf"][sid]["max"], rep["ax"][sid]])

    # 4. WALL_FORCES
    ws = wb.create_sheet("WALL_FORCES")
    ws.append(["Scenario", "S (kips)", "N (kips)", "W (kips)", "E (kips)"])
    for sid in ana["scen"]:
        wf = rep["wall_force_kips"][sid]
        ws.append([sid, wf["S"], wf["N"], wf["W"], wf["E"]])

    # 5. PARAPET_ANCHORAGE
    ws = wb.create_sheet("PARAPET_ANCHORAGE")
    ws.append(["Wall Line", "ka", "H^2/(2h) (ft)", "Parapet Transfer (plf)", "Anchor Force (plf)", "Anchor", "Spacing (ft)"])
    for l, wd in design["wall_lines"].items():
        axis = truth["wall_lines"][l][0]
        direction = "Y" if axis == "X" else "X"
        ws.append([
            l,
            rep["ka"][direction],
            round(sb["wall_trib_height_ft"], 4),
            rep["parapet_transfer_plf"][l],
            rep["wall_anchor_force_plf"][l],
            wd["wall_anchor"],
            wd["wall_anchor_spacing_ft"],
        ])

    # 6. CHORD_FORCES
    ws = wb.create_sheet("CHORD_FORCES")
    ws.append(["Member ID", "Catalogue", "Max Demand (kip)", "Design Format"])
    for lid, ck in design["collector_lines"].items():
        max_p = max(ana["scen"][sid]["bar_axial_kip"].get(lid, 0.0) for sid in ana["scen"])
        ws.append([lid, ck, round(max_p, 3), design["design_format"]])
    ws.append(["Installed Cost", round(costs["total"], 2), "USD", "PROC-114"])

    wb.save(out_path)


def _build_diaphragm_plan_dxf(truth: dict[str, Any], design: dict[str, Any], out_path: Path) -> None:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    layers = ["DIAPHRAGM_SHEAR", "WALL_FORCE", "CHORD", "COLLECTOR", "DECK_ZONE", "GRID", "TITLE"]
    for ly in layers:
        if ly not in doc.layers:
            doc.layers.add(ly)

    lx, ly = truth["lx"], truth["ly"]
    # GRID outline
    msp.add_lwpolyline([(0, 0), (lx, 0), (lx, ly), (0, ly), (0, 0)], dxfattribs={"layer": "GRID"})

    # DECK_ZONE boxes + DIAPHRAGM_SHEAR labels
    for z, (x0, x1, y0, y1) in truth["deck_zones"].items():
        msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], dxfattribs={"layer": "DECK_ZONE"})
        msp.add_text(
            f"{z}: {design['deck_zones'][z]}",
            height=3.0,
            dxfattribs={"layer": "DIAPHRAGM_SHEAR", "insert": ((x0 + x1) / 2.0 - 8.0, (y0 + y1) / 2.0)},
        )

    # CHORD & COLLECTOR lines
    for lid, (axis, coord, c0, c1) in truth["collector_lines"].items():
        layer = "CHORD" if lid.startswith("CH-") or lid.startswith("OP-") else "COLLECTOR"
        p1, p2 = ((coord, c0), (coord, c1)) if axis == "X" else ((c0, coord), (c1, coord))
        msp.add_line(p1, p2, dxfattribs={"layer": layer})

    # WALL_FORCE annotations
    for line, (axis, coord, (c0, c1)) in truth["wall_lines"].items():
        mid = (c0 + c1) / 2.0
        pt = (coord, mid) if axis == "X" else (mid, coord)
        msp.add_text(f"WALL {line}: {design['wall_lines'][line]['wall_anchor']}", height=2.5, dxfattribs={"layer": "WALL_FORCE", "insert": pt})

    # Required annotations: REV, W_PX, F_X, E-W, N-S
    rep = design["reported"]
    msp.add_text("REV 2 - FOR CONSTRUCTION", height=4.0, dxfattribs={"layer": "TITLE", "insert": (5.0, -12.0)})
    msp.add_text(
        f"E-W LOADING: W_PX={rep['wpx_plf']['X']:.1f} PLF, F_X={rep['fpx_kips']['X']:.1f} KIPS",
        height=3.5,
        dxfattribs={"layer": "DIAPHRAGM_SHEAR", "insert": (5.0, -20.0)},
    )
    msp.add_text(
        f"N-S LOADING: W_PX={rep['wpx_plf']['Y']:.1f} PLF, F_X={rep['fpx_kips']['Y']:.1f} KIPS",
        height=3.5,
        dxfattribs={"layer": "DIAPHRAGM_SHEAR", "insert": (5.0, -28.0)},
    )

    doc.saveas(out_path)


def _build_design_basis_md(
    truth: dict[str, Any],
    design: dict[str, Any],
    costs: dict[str, float],
    out_path: Path,
) -> None:
    sb = design["seismic_basis"]
    rep = design["reported"]
    lines = [
        "# Building B - Seismic Diaphragm and Shear Wall Design Basis",
        "",
        f"Design format: {design['design_format']}",
        "",
        "## 1. Seismic basis",
        f"- Standard: ASCE/SEI 7-22, Site Class {sb['site_class']}, Risk Category {sb['risk_category']}, SDC {sb['sdc']}, Ie = {sb['ie']}",
        f"- Spectral parameters: SDS = {sb['sds']}, SD1 = {sb['sd1']}, Ta = {sb['T_sec']:.4f} s, Cs = {sb['cs']:.5f}",
        f"- Effective seismic weight W = {sb['W_kips']:.2f} kips, Base shear V = {sb['V_kips']:.2f} kips",
        "",
        "## 2. Seismic force-resisting system",
        f"- Selected SFRS: `{design['sfrs']}` (R = {sb['R']}, Cd = {sb['cd']}, Omega0_collector = {sb['omega0_collector']})",
        f"- Permitted in SDC {sb['sdc']} up to 40 ft (roof height {truth['h_roof']} ft); avoids special_precast panel detailing premium.",
        "",
        "## 3. As-built geometry",
        *(f"- {k}: {v['resolved_value']} ({v['basis']})" for k, v in design["conflicts_resolved"].items()),
        "",
        "## 4. Analysis",
        f"- Idealization: {rep['idealization']} over flexible, rigid, and semi-rigid DAP-2 models across all 12 scenarios (S01-S12).",
        "",
        "## 5. Diaphragm and wall forces",
        f"- E-W (X): Wpx = {rep['wpx_kips']['X']:.1f} kips, Fpx = {rep['fpx_kips']['X']:.1f} kips, w_px = {rep['wpx_plf']['X']:.1f} plf",
        f"- N-S (Y): Wpx = {rep['wpx_kips']['Y']:.1f} kips, Fpx = {rep['fpx_kips']['Y']:.1f} kips, w_px = {rep['wpx_plf']['Y']:.1f} plf",
        "",
        "## 6. Wall anchorage and the parapet cantilever",
        f"- Tributary parapet lever height H^2/(2h) = {sb['wall_trib_height_ft']:.4f} ft",
        *(f"- Wall {l}: anchorage = {rep['wall_anchor_force_plf'][l]:.1f} plf, parapet transfer = {rep['parapet_transfer_plf'][l]:.1f} plf" for l in truth["wall_lines"]),
        "",
        "## 7. Governing constraint per wall line",
        *(f"- Wall {l}: {rep['governing_family'][l]}" for l in truth["wall_lines"]),
        "",
        "## 8. Cost",
        f"- Total installed lateral cost: ${costs['total']:,.2f}",
        f"- Breakdown: deck=${costs['deck']:,.2f}, collectors=${costs['collectors']:,.2f}, joint_connectors=${costs['joint_connectors']:,.2f}, base_anchors=${costs['base_anchors']:,.2f}, wall_anchors=${costs['wall_anchors']:,.2f}, sfrs_detailing=${costs['sfrs_detailing']:,.2f}",
        "",
        "## 9. Alternatives rejected",
        "- `ordinary_precast`: not permitted in SDC D.",
        "- `special_precast`: higher per-panel detailing cost ($4,120 vs $1,850/panel) not required at 28 ft roof height.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_submission_zip(
    out_zip_path: str | Path,
    *,
    task_dir: Path = DEFAULT_TASK_DIR,
) -> dict[str, Any]:
    """Solve the design, generate all 5 deliverables, and bundle into `out_zip_path`."""
    truth, rmap, _ = load_task_data(task_dir)
    design, ana, costs = solve_design(task_dir)

    out_zip = Path(out_zip_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    stage = out_zip.parent / "_staging"
    stage.mkdir(parents=True, exist_ok=True)

    p_json = stage / "design_record.json"
    p_reg = stage / "constraint_register.xlsx"
    p_calc = stage / "seismic_calculations.xlsx"
    p_dxf = stage / "diaphragm_plan.dxf"
    p_md = stage / "design_basis.md"

    p_json.write_text(json.dumps(design, indent=2), encoding="utf-8")
    _build_constraint_register_xlsx(rmap, p_reg)
    _build_seismic_calculations_xlsx(truth, design, ana, costs, p_calc)
    _build_diaphragm_plan_dxf(truth, design, p_dxf)
    _build_design_basis_md(truth, design, costs, p_md)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in (p_json, p_reg, p_calc, p_dxf, p_md):
            zf.write(p, arcname=p.name)

    return {"zip_path": str(out_zip), "design": design, "costs": costs}
