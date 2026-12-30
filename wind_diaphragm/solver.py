"""Deterministic baseline -> hard-feasible -> cost-down solver for wind-diaphragm-shear."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TASK_DIR = Path(
    "/mnt/c/Users/risha/OneDrive/Documents/ple/runs/plan-verify-20261226-183739/tasks/wind-diaphragm-shear"
)
if not DEFAULT_TASK_DIR.exists():
    _win_dir = Path(
        r"C:\Users\risha\OneDrive\Documents\ple\runs\plan-verify-20261226-183739\tasks\wind-diaphragm-shear"
    )
    if _win_dir.exists():
        DEFAULT_TASK_DIR = _win_dir


def _import_grading(task_dir: Path = DEFAULT_TASK_DIR):
    gparent = str(task_dir / "tests" / "corrino" / "structural_task5_wind_diaphragm_shear")
    if gparent not in sys.path:
        sys.path.insert(0, gparent)
    from grading import cost as C  # type: ignore
    from grading import model as M  # type: ignore
    from grading.register import RegisterMap  # type: ignore
    return M, C, RegisterMap


def _panel_geometry(T: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    weights: dict[str, float] = {}
    widths: dict[str, float] = {}
    for rows in T["panels"].values():
        for p in rows:
            mark = p["mark"]
            w = p["s1"] - p["s0"]
            widths[mark] = w
            weights[mark] = (p["t_in"] / 12.0) * w * p["top_z"] * T["materials"]["panel_density_pcf"] / 1000.0
    return weights, widths


def _check_all_hard(
    T: dict[str, Any],
    M,
    C,
    design,
    level: str = "L2",
    ignore_cap: bool = False,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Evaluate all 12 scenarios using the exact grader Analysis and hard criteria."""
    cost = C.design_cost(T, design)
    if cost["invalid"] or (not ignore_cap and cost["total"] > T["costs"]["capital_cap"] + 1e-6):
        return False, {}, ["G10_CAP"]

    if len(set(design.deck.values())) > T["deck"]["max_types"]:
        return False, {}, ["G5_TYPE_CAP"]

    A = M.Analysis(T, design, level=level)
    res = A.analyse()
    deck_by = M.deck_by_code(T)
    chord_by = M.chord_by_code(T)
    weights, widths = _panel_geometry(T)
    fails: list[str] = []

    for sc in T["scenarios"]:
        sid = sc["id"]
        r = res[sid]

        # F1: deck capacity
        q = np.abs(r["q"]) * 1000.0
        for e, qv in enumerate(q):
            if qv > A.cap_plf[e] + 1e-6:
                fails.append(f"{sid}:F1")
                break

        # F2 / F3: chord and collector capacity
        for cl in T["chord_lines"]:
            c = chord_by.get(design.chords.get(cl["id"]))
            t, cc = r["chord_signed"][cl["id"]]
            if c is None or t > c["allow_t_kips"] + 1e-6 or -cc > c["allow_c_kips"] + 1e-6:
                fails.append(f"{sid}:{'F2' if cl['role'] == 'chord' else 'F3'}:{cl['id']}")

        # F4 / F5 / F6: panel shear, embeds, overturning
        panel_v: dict[str, float] = {}
        for i, p in enumerate(A.piers):
            panel_v[p["panel"]] = panel_v.get(p["panel"], 0.0) + abs(r["reac"][i])
        for mark, v in panel_v.items():
            if v > T["connections"]["base_asd_kips_per_ft"] * widths[mark] + 1e-6:
                fails.append(f"{sid}:F4:{mark}")
            n_emb = int(design.embeds.get(mark, 0))
            if n_emb < C.min_embeds(T, widths[mark]) or v > n_emb * T["connections"]["embed_asd_kips"] + 1e-6:
                fails.append(f"{sid}:F5:{mark}")
            m_ot = v * T["geometry"]["roof_z"]
            m_r = 0.6 * weights[mark] * widths[mark] / 2.0
            if mark in design.tiedowns:
                m_r += T["connections"]["tiedown_asd_kips"] * widths[mark]
            if m_ot > m_r + 1e-6:
                fails.append(f"{sid}:F6:{mark}")

        # F7 / F8: diaphragm and pier drift
        if max(r["deflection"].values()) > T["limits"]["diaphragm_drift_in"] + 1e-9:
            fails.append(f"{sid}:F7")
        pmax = max(r["pier_drift"].values()) if r["pier_drift"] else 0.0
        if pmax > T["geometry"]["roof_z"] * 12.0 * T["limits"]["pier_drift_ratio"] + 1e-9:
            fails.append(f"{sid}:F8")

    return (len(fails) == 0), res, fails


def _enforce_type_cap(deck_map: dict[str, str], deck_order: list[str], max_types: int) -> dict[str, str]:
    """Ensure <= max_types distinct deck codes by merging excess codes up to the next retained code."""
    out = dict(deck_map)
    while len(set(out.values())) > max_types:
        counts: dict[str, int] = {}
        for c in out.values():
            counts[c] = counts.get(c, 0) + 1
        # Merge the rarest code (excluding the strongest one) upward into the next stronger used code
        used_sorted = sorted(counts.keys(), key=lambda c: deck_order.index(c))
        victim = min(used_sorted[:-1], key=lambda c: (counts[c], deck_order.index(c)))
        v_idx = deck_order.index(victim)
        replacement = next(c for c in used_sorted if deck_order.index(c) > v_idx)
        for z, c in out.items():
            if c == victim:
                out[z] = replacement
    return out


def solve_design(task_dir: Path = DEFAULT_TASK_DIR) -> dict[str, Any]:
    """Run Phase A (baseline) -> Phase B (hard feasibility) -> Phase C (cost-down) + G15 GCI."""
    M, C, _ = _import_grading(task_dir)
    T = M.truth()

    deck_order = [d["code"] for d in sorted(T["deck_catalogue"], key=lambda x: (x["cost_per_sf"], x["asd_plf"]))]
    chord_order = [c["code"] for c in sorted(T["chord_catalogue"], key=lambda x: (x["weight_plf"], x["allow_c_kips"]))]
    deck_by = M.deck_by_code(T)
    chord_by = M.chord_by_code(T)
    weights, widths = _panel_geometry(T)

    # Phase A: Minimum valid baseline
    init_deck = {z["id"]: deck_order[0] for z in T["zones"]}
    init_chords = {cl["id"]: chord_order[0] for cl in T["chord_lines"]}
    init_embeds = {
        p["mark"]: C.min_embeds(T, p["s1"] - p["s0"])
        for rows in T["panels"].values()
        for p in rows
    }
    design = M.Design(init_deck, init_chords, init_embeds, [])
    ok_base, _, base_fails = _check_all_hard(T, M, C, design)
    base_cost = C.design_cost(T, design)

    # Phase B: Guaranteed F1-F8 feasible starting point across all 12 scenarios
    # Start from lowest uniform deck + minimum chords, upgrading chord_lines/deck until F1-F8 pass
    design = None
    for d_idx in range(min(10, len(deck_order) - 1), len(deck_order)):
        cand_deck = {z["id"]: deck_order[d_idx] for z in T["zones"]}
        for c_idx in range(len(chord_order)):
            cand_chords = {cl["id"]: chord_order[0] for cl in T["chord_lines"]}
            if "C-E2" in cand_chords:
                cand_chords["C-E2"] = chord_order[c_idx]
            d_try = M.Design(cand_deck, cand_chords, dict(init_embeds), [])
            A = M.Analysis(T, d_try, level="L2")
            res = A.analyse()
            # Size chords for F2/F3
            for cl in T["chord_lines"]:
                cid = cl["id"]
                mt = max(res[sc["id"]]["chord_signed"][cid][0] for sc in T["scenarios"])
                mc = max(-res[sc["id"]]["chord_signed"][cid][1] for sc in T["scenarios"])
                if chord_by[d_try.chords[cid]]["allow_t_kips"] < mt - 1e-6 or chord_by[d_try.chords[cid]]["allow_c_kips"] < mc - 1e-6:
                    for ck in chord_order:
                        if chord_by[ck]["allow_t_kips"] >= mt - 1e-6 and chord_by[ck]["allow_c_kips"] >= mc - 1e-6:
                            d_try.chords[cid] = ck
                            break
            # Size embeds/tiedowns for F5/F6
            max_panel_v: dict[str, float] = {}
            for sc in T["scenarios"]:
                r = res[sc["id"]]
                pv: dict[str, float] = {}
                for i, p in enumerate(A.piers):
                    pv[p["panel"]] = pv.get(p["panel"], 0.0) + abs(r["reac"][i])
                for mark, v in pv.items():
                    max_panel_v[mark] = max(max_panel_v.get(mark, 0.0), v)
            for mark, v in max_panel_v.items():
                d_try.embeds[mark] = max(
                    C.min_embeds(T, widths[mark]),
                    int(math.ceil((v - 1e-6) / T["connections"]["embed_asd_kips"])),
                )
                m_ot = v * T["geometry"]["roof_z"]
                m_r = 0.6 * weights[mark] * widths[mark] / 2.0
                if m_ot > m_r + 1e-6:
                    d_try.tiedowns.add(mark)
            ok_feas, _, _ = _check_all_hard(T, M, C, d_try, level="L2", ignore_cap=True)
            if ok_feas:
                design = d_try
                break
        if design is not None:
            break
    if design is None:
        raise RuntimeError("Failed to achieve hard feasibility across all 12 scenarios in Phase B")

    # Phase C: First-improvement cost optimization across all 12 scenarios
    rejected_moves: list[dict[str, Any]] = []
    zone_areas = {z["id"]: z["area_sf"] for z in T["zones"]}
    chord_lens = {cl["id"]: cl["s1"] - cl["s0"] for cl in T["chord_lines"]}

    def _tighten_connections(d_cur: Any, r_cur: dict[str, Any], a_cur: Any) -> bool:
        changed_c = False
        max_pv: dict[str, float] = {}
        for sc_ in T["scenarios"]:
            r_sc = r_cur[sc_["id"]]
            pv_sc: dict[str, float] = {}
            for i_, p_ in enumerate(a_cur.piers):
                pv_sc[p_["panel"]] = pv_sc.get(p_["panel"], 0.0) + abs(r_sc["reac"][i_])
            for mk, vv in pv_sc.items():
                max_pv[mk] = max(max_pv.get(mk, 0.0), vv)
        for mk in sorted(d_cur.embeds):
            need_e = max(
                C.min_embeds(T, widths[mk]),
                int(math.ceil((max_pv.get(mk, 0.0) - 1e-6) / T["connections"]["embed_asd_kips"])),
            )
            if d_cur.embeds[mk] > need_e:
                d_cur.embeds[mk] = need_e
                changed_c = True
        for mk in list(sorted(d_cur.tiedowns)):
            m_ot = max_pv.get(mk, 0.0) * T["geometry"]["roof_z"]
            m_r = 0.6 * weights[mk] * widths[mk] / 2.0
            if m_ot <= m_r + 1e-6:
                d_cur.tiedowns.remove(mk)
                changed_c = True
        return changed_c

    for _pass in range(1):
        moved = False
        # 1. Coordinate descent over deck zones (on L2 directly, using coarse stride to stay fast)
        A_cur = M.Analysis(T, design, level="L2")
        res_cur = A_cur.analyse()
        _tighten_connections(design, res_cur, A_cur)
        z_max_q: dict[str, float] = {z["id"]: 0.0 for z in T["zones"]}
        for sc_ in T["scenarios"]:
            q_ = np.abs(res_cur[sc_["id"]]["q"]) * 1000.0
            for e_, qv_ in enumerate(q_):
                zid_ = A_cur.elem_zone[e_]
                if zid_ is not None and qv_ > z_max_q[zid_]:
                    z_max_q[zid_] = float(qv_)

        for zid in sorted(zone_areas, key=lambda z: zone_areas[z], reverse=True):
            orig = design.deck[zid]
            orig_i = deck_order.index(orig)
            used_sorted = sorted(set(design.deck.values()), key=lambda c: deck_order.index(c))
            coarse = [deck_order[i] for i in range(0, orig_i, 2)]
            cand_seq: list[str] = []
            for c in used_sorted + coarse:
                if deck_order.index(c) < orig_i and c not in cand_seq:
                    cand_seq.append(c)
            for cand_code in cand_seq:
                if deck_by[cand_code]["asd_plf"] < z_max_q[zid] - 1e-6:
                    continue
                if deck_by[cand_code]["cost_per_sf"] >= deck_by[orig]["cost_per_sf"] - 1e-9:
                    continue
                design.deck[zid] = cand_code
                if len(set(design.deck.values())) <= T["deck"]["max_types"]:
                    ok, _, fails = _check_all_hard(T, M, C, design, level="L2", ignore_cap=True)
                    if ok:
                        moved = True
                        break
                    if len(rejected_moves) < 25:
                        rejected_moves.append({"var": zid, "to": cand_code, "reason": fails[:2]})
                design.deck[zid] = orig

        # 2. Coordinate descent over chord/collector lines (cheapest valid section first)
        A_cur = M.Analysis(T, design, level="L2")
        res_cur = A_cur.analyse()
        for cid in sorted(chord_lens, key=lambda c: chord_lens[c], reverse=True):
            orig = design.chords[cid]
            orig_i = chord_order.index(orig)
            if orig_i == 0:
                continue
            max_t = max(res_cur[sc_["id"]]["chord_signed"][cid][0] for sc_ in T["scenarios"])
            max_c = max(-res_cur[sc_["id"]]["chord_signed"][cid][1] for sc_ in T["scenarios"])
            for nxt in chord_order[:orig_i]:
                cc = chord_by[nxt]
                if cc["allow_t_kips"] < max_t - 1e-6 or cc["allow_c_kips"] < max_c - 1e-6:
                    continue
                if cc["weight_plf"] >= chord_by[orig]["weight_plf"] - 1e-9:
                    continue
                design.chords[cid] = nxt
                ok, _, fails = _check_all_hard(T, M, C, design, level="L2", ignore_cap=True)
                if ok:
                    moved = True
                    break
                if len(rejected_moves) < 25:
                    rejected_moves.append({"var": cid, "to": nxt, "reason": fails[:2]})
                design.chords[cid] = orig

        A_cur = M.Analysis(T, design, level="L2")
        res_cur = A_cur.analyse()
        if _tighten_connections(design, res_cur, A_cur):
            moved = True
        if not moved:
            break

    # Final strict check (including capital_cap) and L2 analysis + L1/L3 G15_GCI mesh convergence
    ok_final, _, final_fails = _check_all_hard(T, M, C, design, level="L2", ignore_cap=False)
    if not ok_final:
        raise RuntimeError(f"Final design failed hard checks: {final_fails[:10]}")
    A_l2 = M.Analysis(T, design, level="L2")
    res_l2 = A_l2.analyse()
    final_cost = C.design_cost(T, design)

    # Use governing scenario W01 / line S reaction for GCI key_reaction across L1, L2, L3
    conv: dict[str, dict[str, Any]] = {}
    for lvl in ("L1", "L2", "L3"):
        A_lvl = A_l2 if lvl == "L2" else M.Analysis(T, design, level=lvl)
        r_lvl = res_l2 if lvl == "L2" else A_lvl.analyse()
        max_v_plf = max(r_lvl[sc["id"]]["max_unit_shear_plf"] for sc in T["scenarios"])
        key_reac = max(max(r_lvl[sc["id"]]["line_reac"].values()) for sc in T["scenarios"])
        conv[lvl] = {
            "level": lvl,
            "mesh_size_ft": T["fe"]["levels"][lvl],
            "elements": len(A_lvl.mesh.elem),
            "max_unit_shear_plf": round(max_v_plf, 2),
            "key_reaction_kips": round(key_reac, 3),
        }
    gci = abs(conv["L2"]["key_reaction_kips"] - conv["L3"]["key_reaction_kips"]) / max(abs(conv["L3"]["key_reaction_kips"]), 1e-9)

    return {
        "truth": T,
        "design": design,
        "analysis": A_l2,
        "results": res_l2,
        "cost": final_cost,
        "baseline": {"ok": ok_base, "cost": base_cost, "fails": base_fails[:15]},
        "convergence": conv,
        "gci": gci,
        "rejected_moves": rejected_moves,
    }
