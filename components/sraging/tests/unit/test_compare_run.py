"""run_comparison's assembly (src/sraging/compare/run.py; tasks T022, T027): with the fits patched out, a design goes
through the control alone, the family, the decision, the intervals, leverage, labels and provenance into a valid
ComparisonResult, in joint and in fixed mode. Nothing fits or compiles here."""
import math

import numpy as np
import pytest

from sraging.compare import decide as D
from sraging.compare import run as RUN
from sraging.compare.effects import design
from sraging.compare.engine import J_MINUS_WIDEN
from sraging.compare.result import ComparisonResult
from sraging.inference.coords import SR_NAMES

import test_family as TF

THETA = dict(zip(SR_NAMES, (5e-4, 0.08, 6e-3, 0.1)))


def fake_family(beta_gain=12.0):
    def fam(d, config, **kw):
        models = {}
        for S in D.family(d.directions):
            ll = -1000.0 + (beta_gain if "beta" in S else 0.0) + 0.05 * len(S)
            models[D.name(S, d.directions)] = {
                "status": "ok", "fitted": True, "loglik": ll, "control_loglik": -600.0, "arm_loglik": ll + 600.0,
                "Lambda": None if not S else 2 * (ll + 1000.0), "delta_l_C": 0.01 * len(S), "start_from": "null",
                "restarts": 0, "rt_violation": False, "cpu_s": 1.0, "slot_values": {}, "theta_C": dict(THETA)}
        return {"directions": d.directions, "mode": d.mode, "control_alone": {"theta": THETA, "loglik": -599.9},
                "models": models, "rt": {"violations": [], "n": 0}, "compile_s": 0.0, "theta_C_fixed": None}
    return fam


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(RUN.W, "mle_stage", lambda pm, config, **kw: {"status": "ok", "theta": dict(THETA)})
    monkeypatch.setattr(RUN.F, "fit_family", fake_family())
    pr = {"verdict": "identified", "ci_lo": 1.1, "ci_hi": 1.6, "ci_level": 0.95, "ci_thr": 3.8415}
    monkeypatch.setattr(RUN, "profile_effect", lambda d, c, p, m, **kw: {"status": "ok", "pr": pr,
                                                                         "delta_hat": math.log(1.3)})


def test_a_joint_comparison_assembles_into_a_valid_result(patched, monkeypatch):
    from sraging.compare import leverage as LV
    seen = {}

    def lev(d_, config, models, decision, *, theta_C=None):
        seen.update(models=models, decision=decision, theta_C=theta_C)
        return {"control": {"status": "ok", "flag": False}, "arm": {"status": "ok", "flag": True}}
    monkeypatch.setattr(LV, "comparison_leverage", lev)
    d = design(TF.cohort(1), TF.cohort(2), window=(40.0, None))
    res = RUN.run_comparison(d, J_MINUS_WIDEN)
    assert isinstance(res, ComparisonResult) and res.status == "ok" and len(res.hypotheses) == 17
    assert res.decision["verdict"] == "change" and res.decision["selected"] == ["beta"]
    assert res.decision["omnibus"]["calibration_source"] == D.NOT_MEASURED
    (e,) = res.effects
    assert e["direction"] == "beta" and e["profiled_in"] == "beta" and e["shape"] == "closed"
    assert e["label"] == "experimental" and res.coverage == "experimental"
    assert res.provenance["grid_policy"] == "jax2-1.0.1" and res.provenance["configuration"]["name"] == "J minus widen"
    # T036: the leverage check runs on the reported model's family records and decision; its blocks are res.leverage
    assert res.leverage == {"control": {"status": "ok", "flag": False}, "arm": {"status": "ok", "flag": True}}
    assert seen["decision"].selected == ("beta",) and seen["theta_C"] is None and len(seen["models"]) == 17
    assert ComparisonResult.from_dict(res.to_dict()).canon() == res.canon()


def test_no_change_detected_runs_no_interval(patched, monkeypatch):
    monkeypatch.setattr(RUN.F, "fit_family", fake_family(beta_gain=0.0))
    res = RUN.run_comparison(design(TF.cohort(1), TF.cohort(2), window=(40.0, None)), J_MINUS_WIDEN)
    assert res.decision["verdict"] == "no change detected" and res.effects == []


def test_a_fixed_comparison_carries_its_kappa_ends_and_method_label(patched, monkeypatch):
    ends = {"kappa_lo": 0.05, "kappa_hi": 0.2, "theta_lo": dict(THETA), "theta_hi": dict(THETA),
            "box_limited_lo": False, "box_limited_hi": False}
    monkeypatch.setattr(RUN.FX, "kappa_ends", lambda c, config, **kw: ends)
    fam = fake_family()

    def fit_fixed(d, config, *, theta_hat, kappa_ends, **kw):
        runs = {k: fam(d, config) for k in ("theta_C_hat", "kappa_lo", "kappa_hi")}
        return {"runs": runs, "decisions": {}, "kappa_ends": kappa_ends,
                "method_label": RUN.FX.method_label(d.arm.ages.size, d.control.ages.size)}
    monkeypatch.setattr(RUN.FX, "fit_fixed", fit_fixed)
    res = RUN.run_comparison(design(TF.cohort(1), TF.cohort(2), window=(40.0, None), mode="fixed"), J_MINUS_WIDEN)
    assert res.fixed["kappa_ends"]["kappa_lo"] == 0.05 and res.coverage == "experimental"
    assert any(lb["kind"] == "METHOD" and "too narrow" in lb["text"] for lb in res.labels)
    assert all(e["label"] == "experimental" for e in res.effects)
    # T036: in fixed mode the control's leverage block says why it does not run; the stub records carry no z, so the
    # arm's is a labelled failure, never a raise
    assert res.leverage["control"]["status"] == "not run" and "fixed mode" in res.leverage["control"]["reason"]
    assert res.leverage["arm"]["status"] == "failed" and "no fitted z" in res.leverage["arm"]["reason"]


def test_profile_effect_reads_the_walkers_joint_profile(monkeypatch):
    """T027: the walker's joint result carries profiles[name] as [{value, loglik}] (the probe's shape); the claim's
    verdict is profile_ci's on those rows, and delta-hat is log of theta-hat's m."""
    rows = [{"value": v, "loglik": -1119.81 if v < 1 else -1119.81 + 2.2 * math.log(v) / math.log(20)}
            for v in (0.0505, 0.2, 0.9463, 1.3957, 2.0584, 4.4774, 12.6191, 17.825, 19.8, 20.0)]
    res = {"status": "ok", "kind": "joint", "profiles": {"delta_beta": rows},
           "theta": {"eta": 1e-4, "beta": 1e-4, "epsilon": 1e-3, "kappa": 1e-3, "delta_beta": 20.0}}
    seen = {}

    def fit(pm, config, **kw):
        seen["claimed"] = [c.name for c in pm.coords if c.role == "claimed"]
        return res
    monkeypatch.setattr(RUN.W, "fit", fit)
    d = design(TF.cohort(1), TF.cohort(2), window=(40.0, None))
    pe = RUN.profile_effect(d, J_MINUS_WIDEN, "beta", "beta")
    assert seen["claimed"] == ["delta_beta"]
    assert pe["pr"]["verdict"] == "one-sided:>" and pe["delta_hat"] == pytest.approx(math.log(20.0))


# ------------------------------------------------------------------------- T031: interval ends refined on the profile
def _box_edge_profile(lmax=-1000.0, a=0.3, p=2.6):
    """A profile whose maximum sits at the box edge m = 0.05: deviance a·u^p in u = ln(m/0.05) (p > 2: √deviance is
    convex there, as on K1's δ_A, so profile_ci's interpolant reads the end early)."""
    def prof(v, z=None):
        u = max(math.log(v / 0.05), 0.0)
        return lmax - 0.5 * a * u ** p, [0.0]
    root = 0.05 * math.exp((2 * RUN.THRESHOLD_NATS / a) ** (1 / p))
    return prof, root


def test_profile_ci_reads_a_box_edge_maximums_end_early_and_the_refinement_lands_on_the_profile():
    from sraging.compat.v033.fp_gof import profile_ci
    prof, root = _box_edge_profile()
    nodes = [[0.05 * math.exp(u), prof(0.05 * math.exp(u))[0], [0.0]] for u in (0.0, 1.0, 2.0, 3.2, 4.4)]
    pr0 = profile_ci([{"value": v, "loglik": ll} for v, ll, _z in nodes])
    assert pr0["verdict"] == "one-sided:<" and math.log(root) - math.log(pr0["ci_hi"]) > 0.01      # the defect: inward
    pr, rec = RUN.refine_ends(pr0, nodes, lambda: prof)
    assert rec["ends"]["hi"]["status"] == "ok" and abs(rec["ends"]["hi"]["residual_nats"]) <= RUN.END_TOL_NATS
    assert math.log(pr["ci_hi"]) == pytest.approx(math.log(root), abs=1e-3)
    assert rec["ends"]["hi"]["from_profile_ci"] == pr0["ci_hi"] and pr["verdict"] == pr0["verdict"]


def test_the_bracket_is_the_adjacent_inside_and_outside_nodes_on_the_ends_side():
    nodes = [[0.5, -1003.0, None], [0.8, -1001.0, None], [1.0, -1000.0, None], [1.3, -1001.5, None],
             [1.7, -1002.5, None]]
    thr = -1000.0 - RUN.THRESHOLD_NATS
    assert [n[0] for n in RUN.bracket(nodes, 1.5, "hi", thr)] == [1.3, 1.7]
    assert [n[0] for n in RUN.bracket(nodes, 0.7, "lo", thr)] == [0.8, 0.5]
    assert RUN.bracket(nodes[:3], 1.5, "hi", thr) is None


def test_a_stored_outside_node_that_is_inside_on_a_fresh_solve_moves_the_bracket_outward():
    """A walk node stored below the threshold (under-maximised) whose fresh value is above it: the bracket moves out."""
    prof, root = _box_edge_profile()
    inside = [0.05 * math.exp(1.0), prof(0.05 * math.exp(1.0))[0], [0.0]]
    stale = [0.05 * math.exp(2.0), -1e9, [0.0]]                                # its fresh value is inside
    r = RUN.refine_end(prof, inside, stale, -1000.0 - RUN.THRESHOLD_NATS)
    assert r["status"] == "ok" and r["value"] == pytest.approx(root, rel=1e-3)


def test_profile_effect_refines_the_walked_ends_and_keeps_profile_cis_reading(monkeypatch):
    prof, root = _box_edge_profile()
    us = (0.0, 1.0, 2.0, 3.2, 4.4)
    rows = [{"value": 0.05 * math.exp(u), "loglik": prof(0.05 * math.exp(u))[0]} for u in us]
    nodes = [[r["value"], r["loglik"], [0.0] * 5] for r in rows]
    res = {"status": "ok", "kind": "joint", "profiles": {"delta_A": rows}, "walked": {"delta_A": {"nodes": nodes}},
           "z_hat": [0.0] * 5, "theta": {"eta": 1e-4, "beta": 1e-4, "epsilon": 1e-3, "kappa": 1e-3, "delta_A": 0.05}}
    monkeypatch.setattr(RUN.W, "fit", lambda pm, config, **kw: res)
    built = []
    monkeypatch.setattr(RUN.W, "profile_value_solver",
                        lambda pm, config, name, *, z_hat: built.append(name) or prof)
    d = design(TF.cohort(1), TF.cohort(2), window=(40.0, None))
    pe = RUN.profile_effect(d, J_MINUS_WIDEN, "A", "A")
    assert built == ["delta_A"] and pe["pr"]["ci_hi"] == pytest.approx(root, rel=1e-3)
    assert pe["pr_nodes"]["ci_hi"] < root and pe["end_refinement"]["ends"]["hi"]["status"] == "ok"


def test_the_null_cells_design_carries_its_measured_size_and_coverage():
    """FR-014, FR-018 (T050's N1): a joint comparison at the null cell's design (C2010_M male-control ITP design, n_C 300,
    n_arm 150, [273.9375, inf) days, delta 1) carries "measured at …, size 11/475" and the coverage line; any other
    design, a finite window, a pair's interval or fixed mode stays "not measured" / "experimental"."""
    from sraging.compare import claims as CL
    dd = {"mode": "joint", "n_C": 300, "n_arm": 150, "window": [273.9375, math.inf], "delta": 1.0, "time_unit": "days"}
    nd = RUN.NULL_CELL["design"]
    assert RUN.calibration_source(dd) == "measured at a male-control ITP design, size 11/475"
    assert CL.coverage_label(dd, nd).startswith("coverage measured at: control C2010_M, n_C 300, n_arm 150, window "
                                                "[273.938, inf)")
    assert CL.claim_label(dd, "beta", nd) == CL.coverage_label(dd, nd)
    assert CL.claim_label(dd, "beta+A", nd) == "experimental"
    assert CL.claim_label({**dd, "window": [273.9375, 400.0]}, "beta", nd) == "experimental"
    for other in ({"n_arm": 151}, {"window": [259.0, math.inf]}, {"delta": 7.0}, {"time_unit": "months"},
                  {"mode": "fixed"}):
        assert RUN.calibration_source({**dd, **other}) == D.NOT_MEASURED
