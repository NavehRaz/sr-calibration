"""Spec 006b's pre-registered rules as pure functions (FR-019 to FR-024; the spec's "Pre-registered rules" table; the
seed gate `docs/planning/spec006b_seed_gate.md` section 3, G2 and G3, with M2-M7 and M11 for the numbers).

Nothing here reads a file, a record or the network, and no cut is written in this module: every function takes the
`rules` dict shaped like `tests/acceptance/rules_006b.toml` (`rules["rules"]["R-E"]`, `rules["g2"]`,
`rules["precondition"]`, loaded with tomllib) and reads its cuts from it. The style follows `sraging.default_gate`.

Row shapes (plain dicts, no positional parameter vectors)
---------------------------------------------------------
G2 row, one per cohort (`g2_select`, `attributable`):
    {"cohort": str,
     "spread_nats": float,                           # the profile's spread in the claims' region (FR-020)
     "half_width_dex": {param: float},               # w, per parameter
     "claims": {param: {"shape": "closed"|"upper_bound"|"lower_bound"|"none"}},
     "gap_nats": {"engine": float, "J": float}}      # ll_best - ll(theta-hat), per arm (attributable only)

G3 paired row, one per cohort, holding both sides, "engine" and "J" (`score_g3` and the eight rules):
    {"cohort": str, "cluster_key": str,
     "status": {"engine": "ok", "J": "ok"},
     "claims": {side: {param: {"shape": ..., "lower": float|None, "upper": float|None, "point": float|None}}},
        # param in eta, beta, epsilon, kappa; shapes as above
     "truth": {param: float},                         # theta, the generating value
     "ll_hat": float,                                 # the engine's ll(theta-hat)
     "ll_truth": float,                               # the engine's ll(truth)
     "j_best_loglik": float,                          # J's stored best_point.loglik
     "stages": {side: {"bisect": int, "inner_polish": int, "widen": int}},   # firing counts; > 0 means fired
     "null_closed_width_dex": {param: float|None}}    # the null's closed width, log10(upper / lower), if closed

`precondition` takes the G2a equal rows: G3-shaped rows whose "J" side is the first arm and "engine" the second.
"""
from __future__ import annotations

import math

import numpy as np

#: the shapes whose end(s) are finite numbers a claim commits to (R-E compares these ends).
END_SHAPES = ("closed", "upper_bound", "lower_bound")
#: the shapes G2 fits on (FR-020): a claim that is closed or one-sided.
CLAIMING_SHAPES = ("closed", "upper_bound", "lower_bound")
#: the parameters R-E, R-C and R-W score unless the rule's `params` says otherwise (the draft's "eta and epsilon").
SCORED_PARAMS = ("eta", "epsilon")
#: all four parameters, for R-K and R-A.
ALL_PARAMS = ("eta", "beta", "epsilon", "kappa")
#: a fit is stale when ll_best - ll(theta-hat) exceeds this in either arm (seed gate G2, "Attribution").
STALE_GAP_NATS = 0.01
#: 2 / 7.68 from the quadratic-profile edge bound (seed gate G2: 2 * delta * w / 7.68 dex).
BOUND_FACTOR = 2.0 / 7.68
#: the cluster bootstrap's draws and seed (gate_power.py used 4,000 draws); a rules dict may override with
#: rules["rules"]["R-E"]["bootstrap_draws"] / ["bootstrap_seed"].
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 20261117
#: the upper bound of the share's cluster bootstrap interval is this percentile (one-sided 95 %).
UPPER_PERCENTILE = 95.0


# ------------------------------------------------------------------------------------------------------- G2
def g2_bound(spread_nats: float, half_width_dex: float) -> float:
    """The largest edge move (dex) a difference of `spread_nats` can cause: 2 * spread * w / 7.68 (FR-019)."""
    return BOUND_FACTOR * spread_nats * half_width_dex


def row_bound(row: dict) -> float:
    """The cohort's bound: the largest g2_bound over its parameters with a closed or one-sided claim; 0.0 if none."""
    bounds = [g2_bound(row["spread_nats"], row["half_width_dex"][p])
              for p, c in row["claims"].items()
              if c.get("shape") in CLAIMING_SHAPES and p in row["half_width_dex"]]
    return max(bounds, default=0.0)


def g2_select(rows: list[dict], rules: dict) -> list[dict]:
    """The cohorts to fit in G2: bound above rules["g2"]["bound_dex"], at most rules["g2"]["max_fits"], largest first.
    Each result is the input row plus "bound_dex". A cohort whose claims are all "none" is never selected."""
    cut, cap = rules["g2"]["bound_dex"], rules["g2"]["max_fits"]
    scored = [dict(r, bound_dex=row_bound(r)) for r in rows]
    keep = [r for r in scored if r["bound_dex"] > cut]
    keep.sort(key=lambda r: -r["bound_dex"])
    return keep[:cap]


def attributable(row: dict) -> bool:
    """False when either arm's gap exceeds 0.01 nats: a stale cohort gets no delta-theta-hat attributed."""
    return all(row["gap_nats"][side] <= STALE_GAP_NATS for side in ("engine", "J"))


# ------------------------------------------------------------------------------------------------------- helpers
def _claim(row: dict, side: str, param: str) -> dict:
    return row["claims"][side].get(param) or {"shape": "none"}


def _finite_pos(x) -> bool:
    return x is not None and math.isfinite(x) and x > 0


def _params(rule: dict) -> tuple:
    return tuple(rule.get("params", SCORED_PARAMS))


def _hit(claim: dict, truth: float) -> bool:
    return claim["lower"] <= truth <= claim["upper"]


def end_shifts(rows: list[dict], params=SCORED_PARAMS) -> list[tuple[str, float]]:
    """Same-shape finite ends of both sides: (cohort, |log10(engine end / J end)|) for each lower and upper end of every
    parameter in `params` whose claim has the same shape (closed or one-sided) on both sides (gate_power.py `ends`)."""
    out = []
    for r in rows:
        for p in params:
            a, b = _claim(r, "engine", p), _claim(r, "J", p)
            if a["shape"] != b["shape"] or a["shape"] not in END_SHAPES:
                continue
            for end in ("lower", "upper"):
                x, y = a.get(end), b.get(end)
                if _finite_pos(x) and _finite_pos(y):
                    out.append((r["cohort"], abs(math.log10(x / y))))
    return out


def cluster_bootstrap_share(rows: list[dict], tolerance_dex: float, params=SCORED_PARAMS, draws: int = BOOTSTRAP_DRAWS,
                            seed: int = BOOTSTRAP_SEED) -> dict:
    """The share of ends moving more than `tolerance_dex`, with a cluster bootstrap over rows' cluster_key (clusters
    resampled with replacement, the share recomputed as pooled k / n), seeded. Returns share, k, n, lo95, upper95 (the
    95th percentile), se_cluster, se_binomial and design_effect = (se_cluster / se_binomial) ** 2 (gate_power.py)."""
    shifts = end_shifts(rows, params)
    by_cohort: dict[str, list[float]] = {}
    for c, d in shifts:
        by_cohort.setdefault(c, []).append(d)
    clusters: dict[str, list[str]] = {}
    for r in rows:
        clusters.setdefault(r["cluster_key"], []).append(r["cohort"])
    n_all = len(shifts)
    k_all = sum(d > tolerance_dex for _, d in shifts)
    if n_all == 0:
        return {"share": float("nan"), "k": 0, "n": 0, "lo95": float("nan"), "upper95": float("nan"),
                "se_cluster": float("nan"), "se_binomial": float("nan"), "design_effect": float("nan")}
    # per-cluster (k, n) so a draw is a sum over the sampled clusters
    keys = sorted(clusters)
    kn = np.array([[sum(d > tolerance_dex for c in clusters[key] for d in by_cohort.get(c, [])),
                    sum(len(by_cohort.get(c, [])) for c in clusters[key])] for key in keys], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(draws, len(keys)))
    k_b, n_b = kn[idx, 0].sum(axis=1), kn[idx, 1].sum(axis=1)
    ok = n_b > 0
    boots = k_b[ok] / n_b[ok]
    share = k_all / n_all
    se_clu = float(boots.std())
    se_bin = math.sqrt(share * (1 - share) / n_all)
    deff = (se_clu / se_bin) ** 2 if se_bin > 0 else float("nan")
    return {"share": share, "k": int(k_all), "n": int(n_all), "lo95": float(np.percentile(boots, 2.5)),
            "upper95": float(np.percentile(boots, UPPER_PERCENTILE)), "se_cluster": se_clu, "se_binomial": se_bin,
            "design_effect": deff}


# ------------------------------------------------------------------------------------------------------- G3 rules
def _boot_args(rule: dict) -> dict:
    return {"draws": rule.get("bootstrap_draws", BOOTSTRAP_DRAWS), "seed": rule.get("bootstrap_seed", BOOTSTRAP_SEED)}


def rule_e(rows: list[dict], rules: dict) -> dict:
    """R-E: the share of same-shape finite eta and epsilon ends moving more than tolerance_dex is <= max_share, and at
    most max_cohorts_above_0p1_dex cohorts have such an end moving more than 0.1 dex (counted by cohort: the ends move
    in pairs). Its `beta` line, where the rules carry one, holds beta's ends to their own tolerance_dex and max_share.
    Reports each line's cluster-bootstrap interval and design effect."""
    rule = rules["rules"]["R-E"]
    boot = cluster_bootstrap_share(rows, rule["tolerance_dex"], _params(rule), **_boot_args(rule))
    shifts = end_shifts(rows, _params(rule))
    above = [c for c, d in shifts if d > 0.1]
    cohorts = sorted(set(above))
    passed = boot["n"] > 0 and boot["share"] <= rule["max_share"] and len(cohorts) <= rule["max_cohorts_above_0p1_dex"]
    out = {"n_ends": boot["n"], "share": boot["share"], "n_moved": boot["k"],
           "ends_above_0p1_dex": len(above), "cohorts_above_0p1_dex": len(cohorts), "cohorts_above": cohorts,
           "max_dex": max((d for _, d in shifts), default=0.0),
           "lo95": boot["lo95"], "upper95": boot["upper95"], "design_effect": boot["design_effect"]}
    line = rule.get("beta")
    if line is not None:
        b = cluster_bootstrap_share(rows, line["tolerance_dex"], _params(line), **_boot_args(rule))
        ok = b["n"] > 0 and b["share"] <= line["max_share"]
        out["beta"] = {"passed": bool(ok), "n_ends": b["n"], "share": b["share"], "n_moved": b["k"], "lo95": b["lo95"],
                       "upper95": b["upper95"], "design_effect": b["design_effect"]}
        passed = passed and ok
    return {"passed": bool(passed), **out}


def rule_s(rows: list[dict], rules: dict) -> dict:
    """R-S: per stage, the engine fires on >= min_fraction of the cohorts where J's row shows it fired (count > 0). A
    stage that J never fired on is vacuously met (n_j_fired 0)."""
    rule = rules["rules"]["R-S"]
    per, passed = {}, True
    for stage in rule["stages"]:
        j_fired = [r for r in rows if r["stages"]["J"].get(stage, 0) > 0]
        both = sum(r["stages"]["engine"].get(stage, 0) > 0 for r in j_fired)
        frac = both / len(j_fired) if j_fired else float("nan")
        ok = (not j_fired) or frac >= rule["min_fraction"]
        per[stage] = {"n_j_fired": len(j_fired), "n_engine_fired": int(both), "fraction": frac, "passed": bool(ok)}
        passed &= ok
    return {"passed": bool(passed), "stages": per}


def rule_l(rows: list[dict], rules: dict) -> dict:
    """R-L: with d = J's stored best loglik - ll(theta-hat), d <= tolerance_nats on all but max_below cohorts, and
    d <= hard_floor_nats on every cohort."""
    rule = rules["rules"]["R-L"]
    d = np.array([r["j_best_loglik"] - r["ll_hat"] for r in rows], float)
    n_below = int((d > rule["tolerance_nats"]).sum())
    worst = float(d.max()) if d.size else 0.0
    return {"passed": bool(n_below <= rule["max_below"] and worst <= rule["hard_floor_nats"]),
            "n_below": n_below, "worst_nats": worst, "n": int(d.size)}


def rule_c(rows: list[dict], rules: dict) -> dict:
    """R-C: per parameter on cohorts closed on both sides, net = (J hit, engine miss) - (engine hit, J miss) <= max_net_flips.
    A hit is the truth inside [lower, upper]."""
    rule = rules["rules"]["R-C"]
    per, passed = {}, True
    for p in _params(rule):
        j_only = e_only = 0
        for r in rows:
            a, b = _claim(r, "engine", p), _claim(r, "J", p)
            if a["shape"] == b["shape"] == "closed":
                t = r["truth"][p]
                hj, he = _hit(b, t), _hit(a, t)
                j_only += hj and not he
                e_only += he and not hj
        net = int(j_only - e_only)
        ok = net <= rule["max_net_flips"]
        per[p] = {"j_hit_engine_miss": int(j_only), "engine_hit_j_miss": int(e_only), "net": net, "passed": bool(ok)}
        passed &= ok
    return {"passed": bool(passed), "params": per}


def _log_width(c: dict) -> float:
    return math.log10(c["upper"] / c["lower"])


def rule_w(rows: list[dict], rules: dict) -> dict:
    """R-W: per parameter, the median over cohorts closed on both sides of log-width(engine) / log-width(J) lies within
    ratio_range, and (narrower_than_null) the engine's median closed width in dex is below the null's median closed
    width (from "null_closed_width_dex"). A parameter with no paired closed cohort fails."""
    rule = rules["rules"]["R-W"]
    lo, hi = rule["ratio_range"]
    per, passed = {}, True
    for p in _params(rule):
        ratios, e_w, n_w = [], [], []
        for r in rows:
            a, b = _claim(r, "engine", p), _claim(r, "J", p)
            if a["shape"] == "closed":
                e_w.append(_log_width(a))
            nw = (r.get("null_closed_width_dex") or {}).get(p)
            if nw is not None:
                n_w.append(nw)
            if a["shape"] == b["shape"] == "closed":
                ratios.append(_log_width(a) / _log_width(b))
        if not ratios:
            per[p] = {"n": 0, "median_ratio": float("nan"), "passed": False}
            passed = False
            continue
        med = float(np.median(ratios))
        e_med = float(np.median(e_w))
        n_med = float(np.median(n_w)) if n_w else float("nan")
        in_range = lo <= med <= hi
        narrower = (e_med < n_med) if rule.get("narrower_than_null", True) else True
        per[p] = {"n": len(ratios), "median_ratio": med, "engine_median_dex": e_med, "null_median_dex": n_med,
                  "in_range": bool(in_range), "narrower_than_null": bool(narrower), "passed": bool(in_range and narrower)}
        passed &= in_range and narrower
    return {"passed": bool(passed), "params": per}


def rule_k(rows: list[dict], rules: dict) -> dict:
    """R-K: claim-shape changes (engine shape != J shape) over every cohort and all four parameters <= max_changes."""
    rule = rules["rules"]["R-K"]
    changes = sum(_claim(r, "engine", p)["shape"] != _claim(r, "J", p)["shape"] for r in rows for p in ALL_PARAMS)
    return {"passed": bool(changes <= rule["max_changes"]), "changes": int(changes), "n_claims": len(rows) * len(ALL_PARAMS)}


def rule_a(rows: list[dict], rules: dict) -> dict:
    """R-A: the engine's status is "ok" on every cohort (the panel's status_ok = 85 of 85; the count is reported against
    it), and per parameter its declines (shape "none") exceed J's by at most max_extra_declines_per_param."""
    rule = rules["rules"]["R-A"]
    n_ok = sum(r["status"]["engine"] == "ok" for r in rows)
    per, declines_ok = {}, True
    for p in ALL_PARAMS:
        e = sum(_claim(r, "engine", p)["shape"] == "none" for r in rows)
        j = sum(_claim(r, "J", p)["shape"] == "none" for r in rows)
        ok = e - j <= rule["max_extra_declines_per_param"]
        per[p] = {"engine_declines": int(e), "j_declines": int(j), "extra": int(e - j), "passed": bool(ok)}
        declines_ok &= ok
    status_ok = n_ok == len(rows)
    return {"passed": bool(status_ok and declines_ok), "n_ok": int(n_ok), "n": len(rows),
            "status_ok_required": rule["status_ok"], "params": per}


def rule_t(rows: list[dict], rules: dict) -> dict:
    """R-T: W = ll(truth) - ll(theta-hat) <= max_nats on every cohort."""
    rule = rules["rules"]["R-T"]
    w = np.array([r["ll_truth"] - r["ll_hat"] for r in rows], float)
    worst = float(w.max()) if w.size else 0.0
    return {"passed": bool(worst <= rule["max_nats"]), "worst_nats": worst, "n_above": int((w > rule["max_nats"]).sum())}


def score_g3(rows: list[dict], rules: dict) -> dict:
    """All eight rules, keyed "R-E" ... "R-T", plus "passed" (all eight)."""
    out = {"R-E": rule_e(rows, rules), "R-S": rule_s(rows, rules), "R-L": rule_l(rows, rules),
           "R-C": rule_c(rows, rules), "R-W": rule_w(rows, rules), "R-K": rule_k(rows, rules),
           "R-A": rule_a(rows, rules), "R-T": rule_t(rows, rules)}
    out["passed"] = all(v["passed"] for v in out.values())
    return out


def precondition(equal_rows: list[dict], rules: dict) -> dict:
    """G2a's equal share: the cluster-bootstrap upper 95 % bound of the share of eta and epsilon ends moving more than
    R-E's tolerance_dex must be <= precondition.max_upper. Otherwise "passed" is False and "alternative" carries the
    pre-registered alternative (tolerance_dex, max_share) to apply at the freeze; it is None when the precondition holds."""
    rule, pre = rules["rules"]["R-E"], rules["precondition"]
    boot = cluster_bootstrap_share(equal_rows, rule["tolerance_dex"], _params(rule), **_boot_args(rule))
    passed = boot["n"] > 0 and boot["upper95"] <= pre["max_upper"]
    return {"passed": bool(passed), "share": boot["share"], "upper95": boot["upper95"], "n_ends": boot["n"],
            "design_effect": boot["design_effect"], "alternative": None if passed else dict(pre["alternative"])}
