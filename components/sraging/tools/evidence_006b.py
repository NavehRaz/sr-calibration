"""Spec 006b T047: the counts README's and the LaTeX section's profile_engine text cites that no record stores as a field,
derived here from the committed records only (no fit): specs/006b-profile-1-0/review/evidence/readme_006b.json.

sr-naveh's review (specs/006b-profile-1-0/review/sr-naveh_006b.md, B1-B6, M1, M4) asked for them; its M4: give the
counts a stored home rather than shaping the text around what `verify_readme` can read. tests/acceptance/
test_results_006b.py rebuilds this file from the records and compares it.

    .venv/bin/python tools/evidence_006b.py            # rewrite the JSON
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "tests", "acceptance", "results")
OUT_REL = "specs/006b-profile-1-0/review/evidence/readme_006b.json"
SR = ("eta", "beta", "epsilon", "kappa")
#: a gap above the claims' threshold: the fit's own walk found a point more than 1.92 nats above theta-hat
BASIN_NATS = 1.92
#: J's own stale class boundary and the re-centring trigger (FR-008)
STALE_NATS = 0.01
TOL_DEX = 0.0049


def _load(name):
    return json.load(open(os.path.join(RESULTS, name)))


#: the human life tables of the benchmark (v1 and v6): the Swedish and Danish cohort tables and their pooled female table;
#: other "-real-" cohorts (realfull-real-mice_M) are not human
HUMAN_TABLES = ("Sweden_", "Denmark_", "combined_human_")


def _human(cid: str) -> bool:
    return "-real-" in cid and any(h in cid for h in HUMAN_TABLES)


def _r(x, nd=4):
    return None if x is None else float(round(x, nd))


def _z(v):
    return dict(zip(SR, v)) if isinstance(v, list) else v


def g2b_basin() -> dict:
    """G2b's 10 cohorts, the walker held fixed (the v033 configuration) at both numerics; the records key the v033 arm
    "J" and the v1 arm "engine"."""
    d = _load("g2b_006b.json")
    sel = {s["key"]: s for s in d["selection"]}
    basin, both, attrib = [], [], []
    for p in d["pairs"]:
        g33, g1 = p["gap_nats"]["J"], p["gap_nats"]["engine"]
        row = {"cohort": p["cohort"], "v033_gap_nats": _r(g33, 3), "v1_gap_nats": _r(g1, 3),
               "census_estimate_dex": _r(sel[p["cohort"]]["bound_dex"], 4), "source": sel[p["cohort"]]["source"]}
        if p["attributable"]:
            attrib.append({**row, "dtheta_dex": {k: _r(v, 4) for k, v in p["dtheta_dex_measured"].items()},
                           "dloglik": _r(p["dloglik"], 6), "shape_changes": d["shape_changes"].get(p["cohort"], [])})
        elif g33 > BASIN_NATS or g1 > BASIN_NATS:
            basin.append({**row, "stale_arm": "v033" if g33 > g1 else "v1",
                          "dtheta_dex_max": _r(max(abs(v) for k, v in p["dtheta_dex_measured"].items()
                                                   if k != "kappa"), 2)})
        else:
            both.append(row)
    j688 = [s for s in d["selection"] if s["source"] == "j688"]
    bkeys = {b["cohort"] for b in basin}
    return {"n": len(d["pairs"]), "all_human": all(_human(p["cohort"]) for p in d["pairs"]),
            "basin": {"n": len(basin), "v033_stale_on_all": all(b["stale_arm"] == "v033" for b in basin),
                      "v033_gap_min": min(b["v033_gap_nats"] for b in basin),
                      "v033_gap_max": max(b["v033_gap_nats"] for b in basin),
                      "v1_gap_max": max(b["v1_gap_nats"] for b in basin),
                      "dtheta_dex_min": min(b["dtheta_dex_max"] for b in basin),
                      "dtheta_dex_max": max(b["dtheta_dex_max"] for b in basin), "rows": basin},
            "both_stale": {"n": len(both), "gap_min": min(min(b["v033_gap_nats"], b["v1_gap_nats"]) for b in both),
                           "gap_max": max(max(b["v033_gap_nats"], b["v1_gap_nats"]) for b in both), "rows": both},
            "attributable": attrib,
            "j688_selected": {"n": len(j688), "n_basin": sum(s["key"] in bkeys for s in j688),
                              "basin_estimate_min": _r(min(s["bound_dex"] for s in j688 if s["key"] in bkeys), 3),
                              "basin_estimate_max": _r(max(s["bound_dex"] for s in j688 if s["key"] in bkeys), 3)}}


def census() -> dict:
    """The census's cohorts above the cut (all sources), and each source's largest |Delta| and estimate."""
    c = _load("census_006b.json")["g2"]
    above = {}
    for src, s in c["sources"].items():
        for e in s["cohorts"]:
            if e.get("bound_dex") is not None and e["bound_dex"] > c["cut_dex"]:
                above[e["key"]] = {"source": src, "fittable": e["fittable"], "human": _human(e["cohort_id"])}
    above.update({n["key"]: {"source": "?", "fittable": False, "human": _human(n["key"])}
                  for n in c["not_fittable_above_cut"] if n["key"] not in above})
    per = {src: {"max_abs_delta_nats": _r(b["max_abs_delta"], 3),
                 "max_estimate_dex": _r(max(b[p]["max_bound_dex"] for p in SR if b[p].get("max_bound_dex") is not None), 4)}
           for src, b in c["bounds"].items()}
    walk = c["sources"]["g1_walk"]["cohorts"]
    nonhuman = [max(abs(v) for v in e["deltas"].values() if v is not None) for e in walk if not _human(e["cohort_id"])]
    human = sorted(max(abs(v) for v in e["deltas"].values() if v is not None) for e in walk if _human(e["cohort_id"]))
    return {"cut_dex": c["cut_dex"], "n_above_cut": len(above), "n_above_cut_fittable": sum(v["fittable"] for v in above.values()),
            "above_cut_all_human": all(v["human"] for v in above.values()), "sources": per,
            "g1_walk": {"n_nonhuman": len(nonhuman), "nonhuman_max_abs_delta_nats": float(f"{max(nonhuman):.2g}"),
                        "nonhuman_median_abs_delta_nats": float(f"{st.median(nonhuman):.2g}"),
                        "n_human": len(human), "human_max_abs_delta_nats": [_r(x, 0) for x in human]}}


def g2a() -> dict:
    """G2a (spec 001's 40 at v1 against G1's v033 run): the human cohorts' gaps, and the other parameters' end moves on
    the cohorts stale in neither arm (the records key the v033 arm "J")."""
    d = _load("g2a_006b.json")
    human = [{"cohort": p["cohort"], "v033_gap_nats": _r(p["gap_nats"]["J"], 3), "v1_gap_nats": _r(p["gap_nats"]["engine"], 3)}
             for p in d["pairs"] if _human(p["cohort"])]
    moves = {k: [] for k in SR}
    for p in d["pairs"]:
        if not p["attributable"]:
            continue
        a, b = p["row"]["claims"]["J"], p["row"]["claims"]["engine"]
        for k in SR:
            if a[k]["shape"] != b[k]["shape"]:
                continue
            for end in ("lower", "upper"):
                x, y = a[k][end], b[k][end]
                if x is not None and y is not None and x > 0 and y > 0 and math.isfinite(x) and math.isfinite(y):
                    moves[k].append(abs(math.log10(y / x)))
    ends = {k: {"n_ends": len(v), "n_above_0p0049": sum(m > TOL_DEX for m in v), "n_above_0p01": sum(m > 0.01 for m in v),
                "max_dex": _r(max(v), 4) if v else None} for k, v in moves.items()}
    return {"n": len(d["pairs"]), "n_attributable": d["n_attributable"], "human": human, "attributable_ends": ends,
            "share_all_cohorts": {k: d["share_all_cohorts"][k] for k in ("k", "n", "upper95")}}


def g3() -> dict:
    """G3's 85 rows: scope, re-centring, the box-limited labels on claims, cost and the re-fit stage."""
    d = _load("g3_006b.json")
    rows = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RESULTS, "gate_006b", "g3", "*.json"))}
    rc = d["report"]["recentring"]
    moved = [r for r in rows.values() if (r.get("recentring") or {}).get("moved")]
    kb = ka = up = far_eta = far_eps = 0
    deta, deps, gains = [], [], []
    for r in moved:
        zb, za, t = _z(r["recentring"]["z_before"]), _z(r["recentring"]["z_after"]), r["truth"]
        kb += math.exp(zb["kappa"]) <= 0.002
        ka += math.exp(za["kappa"]) >= 1.0
        up += math.exp(za["kappa"]) >= 150.0
        deta.append(abs(za["eta"] - zb["eta"]) / math.log(10))
        deps.append(abs(za["epsilon"] - zb["epsilon"]) / math.log(10))
        far_eta += abs(za["eta"] - math.log(t["eta"])) > abs(zb["eta"] - math.log(t["eta"]))
        far_eps += abs(za["epsilon"] - math.log(t["epsilon"])) > abs(zb["epsilon"] - math.log(t["epsilon"]))
        gains.append(r["recentring"]["ll_after"] - r["recentring"]["ll_before"])
    vs_best = {k: max(abs((rc["per_cohort"][c].get("theta_dex_from_j_best") or {}).get(k) or 0.0) for c in rc["engine_moved"])
               for k in SR}
    jg = [v["j_gap_nats"] for v in rc["per_cohort"].values()]
    box = {}
    for k in ("eta", "beta", "epsilon"):
        closed = [r["claims"][k] for r in rows.values() if r["claims"][k]["shape"] == "closed"]
        boxed = [c for c in closed if (c.get("label_info") or {}).get("kind") == "box_limited"]
        box[k] = {"closed": len(closed), "box_limited": len(boxed),
                  "by_edge": {e: sum((c["label_info"] or {}).get("edge") == e for c in boxed)
                              for e in sorted({(c["label_info"] or {}).get("edge") for c in boxed})}}
    ub = [r["claims"]["beta"] for r in rows.values() if r["claims"]["beta"]["shape"] == "upper_bound"]
    box["beta_upper_bounds"] = {"n": len(ub), "at_kappa_box": sum(c["upper"] is not None and "kappa" in c["label"]
                                                                  for c in ub)}
    cpu = d["report"]["cpu"]["per_cohort"]
    call = [(c["fit_cpu_s"] + c["leverage_cpu_s"]) / c["j_cpu_s"] for c in cpu]
    lev = [c["leverage_cpu_s"] / c["fit_cpu_s"] for c in cpu]
    fit = [c["fit_cpu_s"] for c in cpu]
    ns = sorted({r["n"] for r in rows.values()})
    return {"scope": {"n": len(rows), "by_n": {str(n): sum(r["n"] == n for r in rows.values()) for n in ns},
                      "n_values": ns, "count_by_n": [sum(r["n"] == n for r in rows.values()) for n in ns],
                      "truth_kappa": sorted({r["truth"]["kappa"] for r in rows.values()}),
                      "n_clusters": d["n_clusters"], "all_pure": all(c.startswith("pure-") for c in rows)},
            "recentring": {"n_j_gap_above_0p01": len(rc["j_gap_above_0p01"]), "n_engine_moved": len(rc["engine_moved"]),
                           "n_both": len(rc["both"]), "n_j_gap_above_0p1": sum(g > 0.1 for g in jg),
                           "j_gap_max": _r(max(jg), 2), "kappa_at_low_edge_before": kb, "kappa_ge_1_after": ka,
                           "kappa_ge_150_after": up, "max_dex_eta": _r(max(deta), 2), "max_dex_epsilon": _r(max(deps), 2),
                           "gain_min_nats": _r(min(gains), 3), "gain_max_nats": _r(max(gains), 2),
                           "eta_further_from_truth": far_eta, "epsilon_further_from_truth": far_eps,
                           "max_dex_from_j_best": {k: _r(v, 3) for k, v in vs_best.items()}},
            "box_limited": box,
            "cost": {"fit_over_j_median": _r(st.median(c["r"] for c in cpu), 2),
                     "call_over_j_median": _r(st.median(call), 2), "call_over_j_min": _r(min(call), 2),
                     "call_over_j_max": _r(max(call), 2), "leverage_share_median": _r(st.median(lev), 2),
                     "leverage_share_max": _r(max(lev), 2), "fit_cpu_s_median": _r(st.median(fit), 0),
                     "fit_cpu_s_min": _r(min(fit), 0), "fit_cpu_s_max": _r(max(fit), 0)},
            "refit_fired": sum(bool((r.get("stages") or {}).get("refit_fired")) for r in rows.values())}


def build() -> dict:
    return {"what": "counts derived from the committed records by tools/evidence_006b.py (no fit), for README's and the "
                    "tex's profile_engine text (T047; sr-naveh_006b.md B1-B6, M1, M4)",
            "sources": ["census_006b.json", "g2a_006b.json", "g2b_006b.json", "g3_006b.json", "gate_006b/g3/*.json"],
            "basin_nats": BASIN_NATS, "census": census(), "g2a": g2a(), "g2b": g2b_basin(), "g3": g3()}


def main():
    out = os.path.join(REPO, OUT_REL)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(build(), open(out, "w"), indent=1, sort_keys=True)
    open(out, "a").write("\n")
    print(out)


if __name__ == "__main__":
    main()
