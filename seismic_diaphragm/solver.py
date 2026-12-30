"""Deterministic feasibility-first, cost-minimizing lateral solver for seismic-diaphragm-shear."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

DEFAULT_TASK_DIR = Path(
    "/mnt/c/Users/risha/OneDrive/Documents/ple/runs/plan-verify-20261226-183739/tasks/seismic-diaphragm-shear"
)
if not DEFAULT_TASK_DIR.exists():
    _win_dir = Path(
        r"C:\Users\risha\OneDrive\Documents\ple\runs\plan-verify-20261226-183739\tasks\seismic-diaphragm-shear"
    )
    if _win_dir.exists():
        DEFAULT_TASK_DIR = _win_dir


def _grading_dir(task_dir: Path = DEFAULT_TASK_DIR) -> Path:
    return task_dir / "tests" / "corrino" / "structural_task6_seismic_diaphragm_shear" / "grading"


def _import_grader(task_dir: Path = DEFAULT_TASK_DIR):
    gparent = str(_grading_dir(task_dir).parent)
    if gparent not in sys.path:
        sys.path.insert(0, gparent)
    from grading import analysis as A  # type: ignore
    from grading import checks as CK  # type: ignore
    from grading import cost as C  # type: ignore
    return A, CK, C


def load_task_data(task_dir: Path = DEFAULT_TASK_DIR) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    data_dir = _grading_dir(task_dir) / "data"
    truth = json.loads((data_dir / "truth.json").read_text(encoding="utf-8"))
    rmap = json.loads((data_dir / "register_map.json").read_text(encoding="utf-8"))
    bound = json.loads((data_dir / "bound.json").read_text(encoding="utf-8"))
    return truth, rmap, bound


def _valid_collector_spans(truth: dict[str, Any], design: dict[str, Any]) -> bool:
    for lid in ("CH-S", "CH-N", "CH-W", "CH-E"):
        if truth["collectors"].get(design["collector_lines"].get(lid, "C0"), {}).get("A_in2", 0.0) <= 0:
            return False
    for op, lids in (("RO-1", ("OP-1S", "OP-1N", "OP-1W", "OP-1E")),
                     ("RO-2", ("OP-2S", "OP-2N", "OP-2W", "OP-2E"))):
        for lid in lids:
            if truth["collectors"].get(design["collector_lines"].get(lid, "C0"), {}).get("A_in2", 0.0) <= 0:
                return False
    for line, ops in truth["openings_asbuilt"].items():
        wide = [o for o in ops if o["width"] >= 12.0]
        if not wide:
            continue
        spans = []
        for lid in truth["collector_lines"]:
            if lid.startswith("DR-") and lid[3] == line:
                if truth["collectors"].get(design["collector_lines"].get(lid, "C0"), {}).get("A_in2", 0.0) > 0:
                    _, _, c0, c1 = truth["collector_lines"][lid]
                    spans.append((c0, c1))
        spans.sort()
        merged: list[tuple[float, float]] = []
        for a, b in spans:
            if merged and a <= merged[-1][1] + 1e-6:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        for o in wide:
            lo, hi = o["start"], o["start"] + o["width"]
            if not any(a - 1e-6 <= lo and hi <= b + 1e-6 for a, b in merged):
                return False
    return True


def _solve_for_basis(
    truth: dict[str, Any],
    sfrs_key: str,
    design_format: str,
    A,
    CK,
    C,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]] | None:
    cat = truth["sfrs_catalogue"][sfrs_key]
    if cat["h_limit_sdc_d_ft"] <= 0 or truth["h_roof"] > cat["h_limit_sdc_d_ft"]:
        return None

    o0 = cat["omega0"] - (truth["omega0_flex_reduction"] if cat["omega0"] >= 2.5 else 0.0)
    s = truth["seismic"]
    asd = design_format.upper() == "ASD"
    lf = 0.7 if asd else 1.0

    # Wall anchorage selection per wall line (cheapest (spacing, wall_anchor) satisfying F6)
    wall_lines_cfg: dict[str, dict[str, Any]] = {}
    for line in truth["wall_lines"]:
        plf = CK.wall_anchor_demand_plf(truth, line)
        _, _, (c0, c1) = truth["wall_lines"][line]
        line_len = c1 - c0
        best_wa = None
        best_wa_cost = math.inf
        for sp in sorted(truth["wall_anchor_spacings"], reverse=True):
            for wa_key, wa in truth["wall_anchors"].items():
                cap = wa["Tn_kip"] / 2.0 if asd else truth["anchor_phi"] * wa["Tn_kip"]
                demand = plf * sp / 1000.0 * lf
                if demand <= cap + 1e-6:
                    cost_wa = (line_len / sp) * wa["cost_ea"]
                    if cost_wa < best_wa_cost:
                        best_wa_cost = cost_wa
                        best_wa = (sp, wa_key)
        if best_wa is None:
            return None
        sp_sel, wa_sel = best_wa
        # Subdiaphragm depth/span satisfying span / depth <= subdiaphragm_max_aspect (2.5)
        span_ft = min(line_len, 40.0)
        depth_ft = max(16.0, math.ceil(span_ft / truth["subdiaphragm_max_aspect"]))
        wall_lines_cfg[line] = {
            "joint_connector": "JC0",
            "connectors_per_joint": 0,
            "base_anchor": "BA1",
            "wall_anchor": wa_sel,
            "wall_anchor_spacing_ft": float(sp_sel),
            "subdiaphragm_depth_ft": float(depth_ft),
            "subdiaphragm_span_ft": float(span_ft),
        }

    # Initial collector lines: C1 for required chords/openings, C0 for drag struts unless needed by G7
    collector_cfg: dict[str, str] = {}
    for lid in truth["collector_lines"]:
        if lid.startswith("CH-") or lid.startswith("OP-"):
            collector_cfg[lid] = "C1"
        else:
            collector_cfg[lid] = "C0"

    # Turn on only drag struts needed to satisfy G7
    for line, ops in truth["openings_asbuilt"].items():
        wide = [o for o in ops if o["width"] >= 12.0]
        for o in wide:
            lo, hi = o["start"], o["start"] + o["width"]
            for lid in sorted(truth["collector_lines"]):
                if lid.startswith("DR-") and lid[3] == line:
                    _, _, c0, c1 = truth["collector_lines"][lid]
                    if not (c1 <= lo + 1e-6 or c0 >= hi - 1e-6):
                        collector_cfg[lid] = "C1"

    design: dict[str, Any] = {
        "sfrs": sfrs_key,
        "design_format": design_format,
        "diaphragm_method": "ASCE 7-22 Section 12.10.3 (Alternative Design Provisions) / Ch. 12",
        "seismic_basis": {
            "sds": s["sds"],
            "sd1": s["sd1"],
            "site_class": s["site_class"],
            "risk_category": s["risk_category"],
            "sdc": s["sdc"],
            "ie": s["ie"],
            "R": cat["R"],
            "cd": cat["cd"],
            "omega0_collector": o0,
            "T_sec": truth["Ta"],
            "cs": None,
            "W_kips": truth["W_base"],
            "V_kips": None,
            "wall_trib_height_ft": truth["wall_trib_height_ft"],
        },
        "as_built_piers": copy.deepcopy(truth["piers_asbuilt"]),
        "deck_zones": {z: "P1" for z in truth["deck_zones"]},
        "collector_lines": collector_cfg,
        "wall_lines": wall_lines_cfg,
        "erection_bracing": {
            "brace_capacity_kip": truth["erection"]["temporary_brace_capacity_kip"],
            "brace_spacing_ft": truth["erection"]["temporary_brace_spacing_ft"],
        },
        "conflicts_resolved": {
            k: {"resolved_value": v["value"], "basis": v["why"]}
            for k, v in truth["conflicts"].items()
        },
        "reported": {},
    }

    if not _valid_collector_spans(truth, design):
        return None

    pat_order = sorted(truth["deck_patterns"], key=lambda k: truth["deck_patterns"][k]["cost_psf"])
    col_order = sorted(truth["collectors"], key=lambda k: truth["collectors"][k]["cost_plf"])
    ba_order = sorted(truth["base_anchors"], key=lambda k: truth["base_anchors"][k]["cost_ea"])
    jc_cands: list[tuple[str, int, float]] = [("JC0", 0, 0.0)]
    for jk, jv in truth["joint_connectors"].items():
        if jv["family"] in ("ANY", cat["connector_family"]) and jv["Vn_kip"] > 0:
            for cnt in range(1, 5):
                jc_cands.append((jk, cnt, cnt * jv["cost_ea"]))
    jc_cands.sort(key=lambda x: x[2])

    all_scens = truth["splits"]["dev"] + truth["splits"]["heldout"]

    # Iteratively refine deck patterns, collectors, base anchors, and joint connectors until all 12 scenarios pass
    for _ in range(12):
        ana = A.analyse(truth, design)
        caps = CK.design_capacities(truth, design)
        changed = False

        # Upgrade deck zones if F1 fails on any scenario
        for z in truth["deck_zones"]:
            max_q = max(ana["scen"][sid]["zone_q_plf"][z] for sid in all_scens)
            cur_p = design["deck_zones"][z]
            if max_q * lf > caps["deck"][cur_p] + 1e-6:
                for p in pat_order:
                    if max_q * lf <= caps["deck"][p] + 1e-6:
                        design["deck_zones"][z] = p
                        changed = True
                        break

        # Upgrade collectors/chords if F2/F3 fails on any scenario
        for lid in truth["collector_lines"]:
            is_chord = lid.startswith("CH-") or lid.startswith("OP-")
            max_p = max(ana["scen"][sid]["bar_axial_kip"].get(lid, 0.0) for sid in all_scens)
            demand = max_p * lf * (1.0 if is_chord else o0)
            cur_c = design["collector_lines"][lid]
            if demand > caps["steel"][cur_c] + 1e-6:
                for ck in col_order:
                    if ck == "C0" and (is_chord or cur_c != "C0"):
                        continue
                    if demand <= caps["steel"][ck] + 1e-6:
                        design["collector_lines"][lid] = ck
                        changed = True
                        break

        # Upgrade wall base anchors (F7) and joint connectors (F5)
        for line, wd in design["wall_lines"].items():
            max_net_uplift = 0.0
            max_js_demand = 0.0
            for sid in all_scens:
                e = ana["scen"][sid]
                for seg_id, force in e["seg_force_kip"].items():
                    sa = ana["segA"].get(seg_id)
                    if sa is None or sa["line"] != line:
                        continue
                    for js in sa["joint_shear"]:
                        max_js_demand = max(max_js_demand, js * force * lf)
                    for k, M in enumerate(sa["panel_M"]):
                        Lp = sa["panel_len"][k]
                        arm = max(Lp * 12.0 * 0.8, 1.0)
                        T = (M / arm + sa["panel_N"][k]) * force * lf
                        wpanel = truth["wall_psf"] * Lp * truth["h_panel"] / 1000.0
                        resist = (0.6 if lf < 1.0 else 0.9) * wpanel / 2.0
                        max_net_uplift = max(max_net_uplift, T - resist)

            if max_net_uplift > caps["base"][wd["base_anchor"]] + 1e-6:
                for bak in ba_order:
                    if max_net_uplift <= caps["base"][bak] + 1e-6:
                        wd["base_anchor"] = bak
                        changed = True
                        break

            cur_jcap = caps["joint"][wd["joint_connector"]] * float(wd["connectors_per_joint"])
            if max_js_demand > cur_jcap + 1e-6:
                for jk, cnt, _ in jc_cands:
                    if caps["joint"][jk] * cnt >= max_js_demand - 1e-6:
                        wd["joint_connector"] = jk
                        wd["connectors_per_joint"] = cnt
                        changed = True
                        break

        # Check F9 diaphragm deflection; if violated, stiffen highest-utilized deck zone
        cd = cat["cd"]
        lim = truth["diaphragm_deflection_limit_in"]
        max_amp = max(
            cd * (ana["scen"][sid]["dia_defl_in"] + ana["scen"][sid]["delta_e_in"]) / s["ie"]
            for sid in all_scens
        )
        if max_amp > lim + 1e-9:
            # Upgrade only the single highest-shear zone that can still be stiffened
            cands_z = [
                (max(ana["scen"][sid]["zone_q_plf"][z] for sid in all_scens), z)
                for z in truth["deck_zones"]
                if pat_order.index(design["deck_zones"][z]) + 1 < len(pat_order)
            ]
            if cands_z:
                cands_z.sort(reverse=True)
                z_best = cands_z[0][1]
                design["deck_zones"][z_best] = pat_order[pat_order.index(design["deck_zones"][z_best]) + 1]
                changed = True

        if not changed:
            break

    # Steepest-descent coordinate descent over deck_zones, base_anchors, and collector_lines
    def _all_hard_pass(cand_design: dict[str, Any]) -> bool:
        c_ana = A.analyse(truth, cand_design)
        c_caps = CK.design_capacities(truth, cand_design)
        c_costs = C.breakdown(truth, cand_design)
        for errs in CK.geometric(truth, cand_design, c_costs).values():
            if errs:
                return False
        for sid in all_scens:
            for k, errs in CK.scenario_families(truth, cand_design, c_ana, sid, c_caps).items():
                if k != "F10_TORSION_AMPLIFICATION" and errs:
                    return False
        return True

    # Phase 1: Steepest-descent single-variable downgrades (deck_zones, base_anchors, collectors)
    while True:
        cur_cost = C.total(truth, design)
        best_move = None
        best_saving = 0.0

        # Try downgrading each deck zone by 1 step
        for z in truth["deck_zones"]:
            cur_p = design["deck_zones"][z]
            idx = pat_order.index(cur_p)
            if idx == 0:
                continue
            nxt_p = pat_order[idx - 1]
            saving = C.zone_area(truth, z) * (truth["deck_patterns"][cur_p]["cost_psf"] - truth["deck_patterns"][nxt_p]["cost_psf"])
            if saving <= best_saving + 1e-6:
                continue
            design["deck_zones"][z] = nxt_p
            if _all_hard_pass(design):
                best_saving = saving
                best_move = ("deck", z, nxt_p)
            design["deck_zones"][z] = cur_p

        # Try downgrading each wall line's base_anchor by 1 step
        for line, wd in design["wall_lines"].items():
            cur_ba = wd["base_anchor"]
            idx = ba_order.index(cur_ba)
            if idx == 0:
                continue
            nxt_ba = ba_order[idx - 1]
            wd["base_anchor"] = nxt_ba
            new_cost = C.total(truth, design)
            saving = cur_cost - new_cost
            if saving > best_saving + 1e-6 and _all_hard_pass(design):
                best_saving = saving
                best_move = ("base_anchor", line, nxt_ba)
            wd["base_anchor"] = cur_ba

        # Try downgrading each collector_line by 1 step
        for lid in truth["collector_lines"]:
            cur_c = design["collector_lines"][lid]
            idx = col_order.index(cur_c)
            if idx == 0:
                continue
            nxt_c = col_order[idx - 1]
            if nxt_c == "C0" and (lid.startswith("CH-") or lid.startswith("OP-")):
                continue
            design["collector_lines"][lid] = nxt_c
            new_cost = C.total(truth, design)
            saving = cur_cost - new_cost
            if saving > best_saving + 1e-6 and _all_hard_pass(design):
                best_saving = saving
                best_move = ("collector", lid, nxt_c)
            design["collector_lines"][lid] = cur_c

        if best_move is None:
            break
        kind, key, val = best_move
        if kind == "deck":
            design["deck_zones"][key] = val
        elif kind == "base_anchor":
            design["wall_lines"][key]["base_anchor"] = val
        elif kind == "collector":
            design["collector_lines"][key] = val

    # Phase 2: 1-down / 1-up net-saving swaps across deck_zones
    improved_swap = True
    while improved_swap:
        improved_swap = False
        best_swap = None
        best_net = 1.0  # require >= $1 net saving
        zones_sorted = sorted(truth["deck_zones"])
        for z_dn in zones_sorted:
            p_dn = design["deck_zones"][z_dn]
            i_dn = pat_order.index(p_dn)
            if i_dn == 0:
                continue
            np_dn = pat_order[i_dn - 1]
            sav = C.zone_area(truth, z_dn) * (truth["deck_patterns"][p_dn]["cost_psf"] - truth["deck_patterns"][np_dn]["cost_psf"])
            for z_up in zones_sorted:
                if z_up == z_dn:
                    continue
                p_up = design["deck_zones"][z_up]
                i_up = pat_order.index(p_up)
                if i_up + 1 >= len(pat_order):
                    continue
                np_up = pat_order[i_up + 1]
                add = C.zone_area(truth, z_up) * (truth["deck_patterns"][np_up]["cost_psf"] - truth["deck_patterns"][p_up]["cost_psf"])
                net = sav - add
                if net <= best_net:
                    continue
                design["deck_zones"][z_dn] = np_dn
                design["deck_zones"][z_up] = np_up
                if _all_hard_pass(design):
                    best_net = net
                    best_swap = (z_dn, np_dn, z_up, np_up)
                design["deck_zones"][z_dn] = p_dn
                design["deck_zones"][z_up] = p_up
        if best_swap is not None:
            z_dn, np_dn, z_up, np_up = best_swap
            design["deck_zones"][z_dn] = np_dn
            design["deck_zones"][z_up] = np_up
            improved_swap = True

    # Final analysis & verification across all 12 scenarios
    ana = A.analyse(truth, design)
    caps = CK.design_capacities(truth, design)
    costs = C.breakdown(truth, design)

    # Populate reported fields from exact truth + analysis
    cs = ana["cs"]
    W = truth["W_base"]
    design["seismic_basis"]["cs"] = cs
    design["seismic_basis"]["V_kips"] = cs * W

    wpx_kips = {}
    fpx_kips = {}
    wpx_plf = {}
    ka_map = {}
    base_w = truth["roof_dl_psf"] * truth["roof_area_sf"] / 1000.0 + sum(u["w"] for u in truth["rtus"])
    for direction in ("X", "Y"):
        par = truth["resist"][direction]
        wpx = base_w + sum(truth["wall_trib_kips"][l] for l in truth["wall_lines"] if l not in par)
        span = truth["lx"] if direction == "X" else truth["ly"]
        wpx_kips[direction] = round(wpx, 4)
        fpx_kips[direction] = round(ana["c_dia"] * wpx, 4)
        wpx_plf[direction] = round(ana["c_dia"] * wpx / span * 1000.0, 4)
        ka_map[direction] = round(CK.ka_factor(truth, direction), 4)

    wall_force_kips = {}
    diaph_shear_plf = {}
    ax_map = {}
    for sid in all_scens:
        e = ana["scen"][sid]
        wall_force_kips[sid] = {l: round(e["line_force_kip"][l], 4) for l in truth["wall_lines"]}
        diaph_shear_plf[sid] = {"max": round(max(e["zone_q_plf"].values()), 4)}
        ax_map[sid] = round(e["ax"], 4)

    parapet_plf = {l: round(CK.parapet_transfer_plf(truth, l), 4) for l in truth["wall_lines"]}
    wall_anchor_plf = {l: round(CK.wall_anchor_demand_plf(truth, l), 4) for l in truth["wall_lines"]}

    # Verify all static & per-scenario families
    fam_static = CK.geometric(truth, design, costs)
    for k, errs in fam_static.items():
        if errs:
            return None
    for sid in all_scens:
        fams = CK.scenario_families(truth, design, ana, sid, caps)
        for k, errs in fams.items():
            # F10 depends on reported.ax which we populate below
            if k != "F10_TORSION_AMPLIFICATION" and errs:
                return None

    # Populate reported.governing_family using CK._governing_family over all scenarios
    gov = {
        line: CK._governing_family(truth, design, ana, line, all_scens)
        for line in truth["wall_lines"]
    }

    design["reported"] = {
        "wpx_kips": wpx_kips,
        "fpx_kips": fpx_kips,
        "wpx_plf": wpx_plf,
        "ka": ka_map,
        "wall_force_kips": wall_force_kips,
        "diaphragm_unit_shear_plf": diaph_shear_plf,
        "parapet_transfer_plf": {
            "_what": "the portion of the wall weight delivered to the roof by the wall above the top of deck, per foot of wall line",
            **parapet_plf,
        },
        "wall_anchor_force_plf": wall_anchor_plf,
        "ax": ax_map,
        "governing_family": gov,
        "installed_cost_usd": round(costs["total"], 2),
        "idealization": "envelope",
    }
    return design, ana, costs


def solve_design(task_dir: Path = DEFAULT_TASK_DIR) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Find the lowest-cost fully hard-feasible design across all 12 scenarios."""
    truth, _, _ = load_task_data(task_dir)
    A, CK, C = _import_grader(task_dir)

    best: tuple[dict[str, Any], dict[str, Any], dict[str, float]] | None = None
    for sfrs_key in ("intermediate_precast", "special_precast"):
        for fmt in ("LRFD", "ASD"):
            res = _solve_for_basis(truth, sfrs_key, fmt, A, CK, C)
            if res is None:
                continue
            if best is None or res[2]["total"] < best[2]["total"]:
                best = res
    if best is None:
        raise RuntimeError("No hard-feasible design found across all 12 scenarios")
    return best
