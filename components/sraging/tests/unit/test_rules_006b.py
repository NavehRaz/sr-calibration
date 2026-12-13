"""Spec 006b T031 and T036: the pre-registered G2 bound and the eight G3 rules, on planted rows (tools/rules_006b.py).
Each rule passes a planted EQUAL case and fails a planted DEFECT of its own kind; the cuts come from the draft
`tests/acceptance/rules_006b.toml`, never from the module."""
from __future__ import annotations

import copy
import importlib.util
import math
import pathlib
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("rules_006b", ROOT / "tools" / "rules_006b.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

RULES = tomllib.loads((ROOT / "tests" / "acceptance" / "rules_006b.toml").read_text())
PARAMS = ("eta", "beta", "epsilon", "kappa")
N_COHORTS, N_CLUSTERS = 40, 10
TRUTH = {"eta": 1e-4, "beta": 0.05, "epsilon": 0.3, "kappa": 0.01}
HALF = 0.5   # claims are closed, +-0.5 dex around the truth: a 1 dex width


def _closed(center, half=HALF):
    return {"shape": "closed", "lower": center * 10 ** -half, "upper": center * 10 ** half, "point": center}


def make_row(i: int, *, n_clusters: int = N_CLUSTERS) -> dict:
    claims = {p: _closed(TRUTH[p]) for p in PARAMS}
    stages = {"bisect": 1, "inner_polish": 1, "widen": 1}
    return {"cohort": f"c{i}", "cluster_key": f"k{i % n_clusters}",
            "status": {"engine": "ok", "J": "ok"},
            "claims": {"engine": copy.deepcopy(claims), "J": copy.deepcopy(claims)},
            "truth": dict(TRUTH), "ll_hat": -100.0, "ll_truth": -100.5, "j_best_loglik": -100.0,
            "stages": {"engine": dict(stages), "J": dict(stages)},
            "null_closed_width_dex": {"eta": 15.0, "beta": 15.0, "epsilon": 15.0}}


def make_rows(n: int = N_COHORTS) -> list[dict]:
    return [make_row(i) for i in range(n)]


def shift_ends(rows, every, dex, count=None, params=("eta", "epsilon")):
    """Move engine ends of `params` by `dex`: every ends with global index % every < frac, or the first `count` ends."""
    idx = 0
    for r in rows:
        for p in params:
            c = r["claims"]["engine"][p]
            for end in ("lower", "upper"):
                hit = (idx < count) if count is not None else (idx % 10 < every)
                if hit:
                    c[end] *= 10 ** dex
                idx += 1


# ------------------------------------------------------------------------------------------------------- G2
def test_g2_bound_formula():
    assert R.g2_bound(3.0, 0.5) == pytest.approx(2 * 3.0 * 0.5 / 7.68)
    assert R.g2_bound(0.0, 0.5) == 0.0


def _g2row(name, spread, w, shape="closed"):
    return {"cohort": name, "spread_nats": spread, "half_width_dex": {"eta": w},
            "claims": {"eta": {"shape": shape}}, "gap_nats": {"engine": 0.0, "J": 0.0}}


def test_g2_select_caps_orders_and_skips_none():
    rows = [_g2row(f"c{i}", 1.0 + i, 0.5) for i in range(15)]
    rows.append(_g2row("nonclaim", 1000.0, 0.5, shape="none"))
    rows.append(_g2row("tiny", 1e-6, 0.5))
    sel = R.g2_select(rows, RULES)
    assert len(sel) == RULES["g2"]["max_fits"]
    assert [r["cohort"] for r in sel] == [f"c{i}" for i in range(14, 4, -1)]
    assert all(r["bound_dex"] > RULES["g2"]["bound_dex"] for r in sel)
    assert "nonclaim" not in {r["cohort"] for r in sel} and "tiny" not in {r["cohort"] for r in sel}


def test_g2_select_fewer_than_cap_and_one_sided_counts():
    rows = [_g2row("a", 1.0, 0.5, shape="upper_bound"), _g2row("b", 1e-6, 0.5)]
    assert [r["cohort"] for r in R.g2_select(rows, RULES)] == ["a"]


def test_attributable_excludes_stale():
    r = _g2row("a", 1.0, 0.5)
    assert R.attributable(r)
    assert not R.attributable(dict(r, gap_nats={"engine": 0.02, "J": 0.0}))
    assert not R.attributable(dict(r, gap_nats={"engine": 0.0, "J": 0.5}))
    assert R.attributable(dict(r, gap_nats={"engine": 0.01, "J": 0.0}))


# ------------------------------------------------------------------------------------------------------- R-E
def test_re_equal_and_noise_pass():
    assert R.rule_e(make_rows(), RULES)["passed"]
    rows = make_rows()
    shift_ends(rows, 10, 1e-6 / 1.0)   # every end by 1e-6 dex
    out = R.rule_e(rows, RULES)
    assert out["passed"] and out["share"] == 0.0 and out["n_ends"] == 160


def test_re_defect_share_fails():
    rows = make_rows()
    shift_ends(rows, 3, 0.05)          # 30 % of ends
    out = R.rule_e(rows, RULES)
    assert not out["passed"] and out["share"] == pytest.approx(0.3) and out["ends_above_0p1_dex"] == 0


def test_re_defect_big_cohorts_fails_with_small_share():
    """The 0.1-dex clause counts cohorts, not ends (sr-naveh T040: ends move in eta/epsilon pairs). Three cohorts with
    one big end each fail although the share is small."""
    rows = make_rows()
    for r in rows[:3]:
        r["claims"]["engine"]["eta"]["upper"] *= 10 ** 0.2
    out = R.rule_e(rows, RULES)
    assert out["share"] < RULES["rules"]["R-E"]["max_share"]
    assert out["cohorts_above_0p1_dex"] == 3 and out["ends_above_0p1_dex"] == 3 and not out["passed"]


def test_re_two_big_cohorts_pass_however_many_ends():
    rows = make_rows()
    shift_ends(rows, 0, 0.2, count=8)     # all four eta/epsilon ends of rows 0 and 1
    out = R.rule_e(rows, RULES)
    assert out["ends_above_0p1_dex"] == 8 and out["cohorts_above_0p1_dex"] == 2 and out["passed"]


def test_re_beta_line_gates_beta_alone():
    """R-E's beta line (Naveh 2026-11-22, sr-naveh T040): beta's same-shape finite ends at their own tolerance and
    share. 30 % of beta ends moved 0.05 dex fail R-E with eta and epsilon untouched; 10 % pass."""
    rows = make_rows()
    shift_ends(rows, 3, 0.05, params=("beta",))
    out = R.rule_e(rows, RULES)
    assert out["share"] == 0.0 and out["beta"]["share"] == pytest.approx(0.3) and not out["beta"]["passed"]
    assert not out["passed"]
    rows = make_rows()
    shift_ends(rows, 1, 0.05, params=("beta",))
    out = R.rule_e(rows, RULES)
    assert out["beta"]["share"] == pytest.approx(0.1) and out["beta"]["passed"] and out["passed"]


def test_re_ignores_shape_changes_and_scores_beta_on_its_own_line():
    rows = make_rows()
    rows[0]["claims"]["engine"]["eta"] = {"shape": "none", "lower": None, "upper": None, "point": None}
    rows[1]["claims"]["engine"]["beta"]["lower"] *= 10   # beta is on R-E's beta line, not the eta/epsilon line
    out = R.rule_e(rows, RULES)
    assert out["n_ends"] == 158 and out["share"] == 0.0
    assert out["beta"]["n_ends"] == 80 and out["beta"]["n_moved"] == 1 and out["passed"]


def test_bootstrap_deterministic_and_wider_than_binomial_with_correlated_clusters():
    # whole clusters move together: 3 of 10 clusters have all their ends moved
    rows = make_rows()
    for r in rows:
        if int(r["cluster_key"][1:]) < 3:
            for p in ("eta", "epsilon"):
                for end in ("lower", "upper"):
                    r["claims"]["engine"][p][end] *= 10 ** 0.05
    a = R.cluster_bootstrap_share(rows, 0.0049)
    b = R.cluster_bootstrap_share(rows, 0.0049)
    assert a == b
    n, p = a["n"], a["share"]
    naive_upper = p + 1.6448536269514722 * math.sqrt(p * (1 - p) / n)
    assert a["upper95"] > naive_upper
    assert a["design_effect"] > 4          # a cluster of 16 ends moving together: design effect near 16
    assert 0.0 <= a["lo95"] <= p <= a["upper95"] <= 1.0


def test_bootstrap_uncorrelated_design_effect_near_one():
    rows = make_rows(N_COHORTS)
    for j, (r, p, end) in enumerate((r, p, e) for r in rows for p in ("eta", "epsilon") for e in ("lower", "upper")):
        if j % 3 == 0:                     # every cluster gets the same share
            r["claims"]["engine"][p][end] *= 10 ** 0.05
    a = R.cluster_bootstrap_share(rows, 0.0049)
    assert a["design_effect"] < 2.0


# ------------------------------------------------------------------------------------------------------- precondition
def test_precondition_passes_equal_and_switches_above_0p06():
    rows = make_rows()
    pre = R.precondition(rows, RULES)
    assert pre["passed"] and pre["alternative"] is None and pre["upper95"] == 0.0
    shift_ends(rows, 3, 0.05)              # 30 % moved: upper bound far above 0.06
    pre = R.precondition(rows, RULES)
    assert not pre["passed"] and pre["upper95"] > RULES["precondition"]["max_upper"]
    assert pre["alternative"] == {"tolerance_dex": 0.01, "max_share": 0.10}


def test_precondition_boundary_reads_the_rules_dict():
    rows = make_rows()
    shift_ends(rows, 1, 0.05)              # 10 % moved
    loose = copy.deepcopy(RULES)
    loose["precondition"]["max_upper"] = 0.99
    assert R.precondition(rows, loose)["passed"]
    assert not R.precondition(rows, RULES)["passed"]


# ------------------------------------------------------------------------------------------------------- R-S
def test_rs_equal_passes_and_dead_stage_fails():
    assert R.rule_s(make_rows(), RULES)["passed"]
    rows = make_rows()
    for r in rows:
        r["stages"]["engine"]["bisect"] = 0
    out = R.rule_s(rows, RULES)
    assert not out["passed"] and out["stages"]["bisect"]["fraction"] == 0.0
    assert out["stages"]["widen"]["passed"]


def test_rs_quarter_threshold_and_stage_j_never_fired():
    rows = make_rows(8)
    for r in rows[:6]:
        r["stages"]["engine"]["widen"] = 0
    assert R.rule_s(rows, RULES)["passed"]            # exactly a quarter (min_fraction 0.25, sr-naveh T040)
    rows[6]["stages"]["engine"]["widen"] = 0
    assert not R.rule_s(rows, RULES)["passed"]
    rows = make_rows(10)
    for r in rows:
        r["stages"]["J"]["widen"] = 0
        r["stages"]["engine"]["widen"] = 0
    assert R.rule_s(rows, RULES)["stages"]["widen"]["n_j_fired"] == 0


# ------------------------------------------------------------------------------------------------------- R-L
def test_rl_equal_and_defects():
    assert R.rule_l(make_rows(), RULES)["passed"]
    rows = make_rows()
    for r in rows[:2]:
        r["ll_hat"] -= 0.2
    assert R.rule_l(rows, RULES)["passed"]           # two allowed
    rows[2]["ll_hat"] -= 0.2
    out = R.rule_l(rows, RULES)
    assert not out["passed"] and out["n_below"] == 3
    rows = make_rows()
    rows[0]["ll_hat"] -= 2.0
    out = R.rule_l(rows, RULES)
    assert not out["passed"] and out["n_below"] == 1 and out["worst_nats"] == pytest.approx(2.0)


def test_rl_above_j_is_fine():
    rows = make_rows()
    rows[0]["ll_hat"] += 5.0
    assert R.rule_l(rows, RULES)["passed"]


# ------------------------------------------------------------------------------------------------------- R-C
def _narrow_miss(rows, param, count, half=0.4):
    """truth sits 0.45 dex above the centre: inside J's +-0.5 dex, outside the engine's narrowed +-0.4 dex."""
    for r in rows[:count]:
        t = TRUTH[param] * 10 ** 0.45
        r["truth"][param] = t
        r["claims"]["engine"][param] = _closed(TRUTH[param], half)


def test_rc_equal_passes_and_three_net_misses_fail():
    assert R.rule_c(make_rows(), RULES)["passed"]
    rows = make_rows()
    _narrow_miss(rows, "eta", 2)
    assert R.rule_c(rows, RULES)["passed"]
    rows = make_rows()
    _narrow_miss(rows, "eta", 3)
    out = R.rule_c(rows, RULES)
    assert not out["passed"] and out["params"]["eta"]["net"] == 3 and out["params"]["epsilon"]["passed"]


def test_rc_scores_beta():
    """R-C counts closed-beta coverage flips too (Naveh 2026-11-22): three net beta misses fail."""
    rows = make_rows()
    _narrow_miss(rows, "beta", 3)
    out = R.rule_c(rows, RULES)
    assert not out["passed"] and out["params"]["beta"]["net"] == 3 and out["params"]["eta"]["passed"]


def test_rc_is_net_and_counts_both_directions():
    rows = make_rows()
    _narrow_miss(rows, "epsilon", 5)
    # the engine wins three back: J misses, engine hits
    for r in rows[5:8]:
        t = TRUTH["epsilon"] * 10 ** 0.7
        r["truth"]["epsilon"] = t
        r["claims"]["engine"]["epsilon"] = _closed(TRUTH["epsilon"], 0.8)
    out = R.rule_c(rows, RULES)["params"]["epsilon"]
    assert (out["j_hit_engine_miss"], out["engine_hit_j_miss"], out["net"]) == (5, 3, 2) and out["passed"]


# ------------------------------------------------------------------------------------------------------- R-W
def test_rw_equal_passes_and_narrowed_fails():
    out = R.rule_w(make_rows(), RULES)
    assert out["passed"] and out["params"]["eta"]["median_ratio"] == pytest.approx(1.0)
    rows = make_rows()
    for r in rows:
        for p in ("eta", "epsilon"):
            r["claims"]["engine"][p] = _closed(TRUTH[p], HALF * 0.9)
    out = R.rule_w(rows, RULES)
    assert not out["passed"] and out["params"]["eta"]["median_ratio"] == pytest.approx(0.9)
    rows = make_rows()                                   # beta alone narrowed: R-W scores beta (Naveh 2026-11-22)
    for r in rows:
        r["claims"]["engine"]["beta"] = _closed(TRUTH["beta"], HALF * 0.9)
    out = R.rule_w(rows, RULES)
    assert not out["passed"] and out["params"]["beta"]["median_ratio"] == pytest.approx(0.9)
    assert out["params"]["eta"]["passed"] and out["params"]["epsilon"]["passed"]


def test_rw_wider_than_null_fails_and_unpaired_fails():
    rows = make_rows()
    for r in rows:
        r["null_closed_width_dex"] = {"eta": 0.5, "beta": 0.5, "epsilon": 0.5}
    out = R.rule_w(rows, RULES)
    assert not out["passed"] and not out["params"]["eta"]["narrower_than_null"] and out["params"]["eta"]["in_range"]
    rows = make_rows()
    for r in rows:
        r["claims"]["engine"]["eta"] = {"shape": "none"}
    assert not R.rule_w(rows, RULES)["passed"]


# ------------------------------------------------------------------------------------------------------- R-K
def test_rk_equal_and_eight_changes():
    assert R.rule_k(make_rows(), RULES)["passed"]
    rows = make_rows()
    for r in rows[:7]:
        r["claims"]["engine"]["kappa"] = {"shape": "upper_bound", "lower": None, "upper": 0.1, "point": 0.01}
    out = R.rule_k(rows, RULES)
    assert out["passed"] and out["changes"] == 7 and out["n_claims"] == 160
    rows[7]["claims"]["engine"]["beta"] = {"shape": "lower_bound", "lower": 0.01, "upper": None, "point": 0.05}
    out = R.rule_k(rows, RULES)
    assert not out["passed"] and out["changes"] == 8


# ------------------------------------------------------------------------------------------------------- R-A
def test_ra_equal_one_status_error_and_extra_declines():
    assert R.rule_a(make_rows(), RULES)["passed"]
    rows = make_rows()
    rows[0]["status"]["engine"] = "error"
    out = R.rule_a(rows, RULES)
    assert not out["passed"] and out["n_ok"] == 39
    rows = make_rows()
    for r in rows[:2]:
        r["claims"]["engine"]["kappa"] = {"shape": "none"}
    assert R.rule_a(rows, RULES)["passed"]
    rows[2]["claims"]["engine"]["kappa"] = {"shape": "none"}
    out = R.rule_a(rows, RULES)
    assert not out["passed"] and out["params"]["kappa"]["extra"] == 3


def test_ra_js_own_declines_are_allowed():
    rows = make_rows()
    for r in rows[:5]:
        r["claims"]["J"]["kappa"] = {"shape": "none"}
        r["claims"]["engine"]["kappa"] = {"shape": "none"}
    assert R.rule_a(rows, RULES)["passed"]


# ------------------------------------------------------------------------------------------------------- R-T
def test_rt_equal_and_one_cohort_two_nats_below_truth():
    assert R.rule_t(make_rows(), RULES)["passed"]
    rows = make_rows()
    rows[3]["ll_hat"] = rows[3]["ll_truth"] - 2.0
    out = R.rule_t(rows, RULES)
    assert not out["passed"] and out["worst_nats"] == pytest.approx(2.0) and out["n_above"] == 1


# ------------------------------------------------------------------------------------------------------- score_g3
def test_score_g3_all_eight_and_passed():
    out = R.score_g3(make_rows(), RULES)
    assert set(out) == {"R-E", "R-S", "R-L", "R-C", "R-W", "R-K", "R-A", "R-T", "passed"}
    assert out["passed"] and all(out[k]["passed"] for k in out if k != "passed")
    rows = make_rows()
    rows[0]["ll_hat"] -= 3.0               # 3.0 below J's best and 2.5 below truth (ll_truth is 0.5 below)
    out = R.score_g3(rows, RULES)
    assert not out["passed"] and not out["R-L"]["passed"] and not out["R-T"]["passed"] and out["R-E"]["passed"]


def test_cuts_come_from_the_rules_dict():
    rows = make_rows()
    shift_ends(rows, 3, 0.05)
    assert not R.rule_e(rows, RULES)["passed"]
    loose = copy.deepcopy(RULES)
    loose["rules"]["R-E"]["tolerance_dex"] = 0.06
    assert R.rule_e(rows, loose)["passed"]
