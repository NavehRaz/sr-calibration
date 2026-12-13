"""Spec 007 T034/T035/T036 (FR-021; research R9; data-model "LeverageBlock"; constitution X's 003f rule): the leverage
check on both cohorts of a comparison (`sraging.compare.leverage`) and the segmented terms it reads
(`sraging.inference.leverage.segmented_terms_and_derivatives`).

On stubs (nothing compiles or fits):
- each cohort's terms come from its own objective: the control's plain one at its four inputs, the arm's segmented one
  at its nine (the SR four, then the five slots' log m on the window);
- the joint ΔZ is projected through A_jᵀ: a cohort's per-individual gradient enters z through its own rows of A, the
  information is the joint one, Σ_k A_kᵀ H_k A_k, and a fixed coordinate never moves;
- the most influential individual is the 003f ranking's top, over the flag quantities of θ_C and of θ_T after t0;
- the refit is in the reported model (the selected set's, or H_∅ when no change is detected), the better of the joint
  MLE stage from the standard start and a warm start from θ̂, the warm start winning only by more than WARM_GAIN_TOL;
- the flag is X's rule on θ_C and on θ_T = θ_C·m after t0 (A's m alone moves no θ);
- δ moves are reported, never flagged;
- the decision is not re-tested;
- fixed mode runs the arm's check only, and says why; the check never raises.

On a tiny real cohort (engine; n 60, J's grid): the segmented terms, G and H are consistent with the segmented
objective's value and gradient programs.
"""
import math
import types

import numpy as np
import pytest

from sraging import Cohort
from sraging.compare import decide as D
from sraging.compare import leverage as LV
from sraging.compare.effects import design
from sraging.compare.engine import J_MINUS_WIDEN
from sraging.inference.coords import SLOTS, SR_NAMES
from sraging.leverage import QUANTITIES, WARM_GAIN_TOL, influence, ranking, shifts

import test_family as TF

THETA = dict(zip(SR_NAMES, (5e-4, 0.08, 6e-3, 0.1)))
LOG_THETA = np.log([THETA[p] for p in SR_NAMES])
TOP = {0: 5, 1: 7}                                   # the planted most influential row of each cohort


def the_design(mode="joint"):
    return design(TF.cohort(1), TF.cohort(2), window=(40.0, None), mode=mode)


def change(*selected):
    return D.Decision(omnibus={"Lambda": 30.0, "df": 5, "p": 1e-5}, verdict="change", selected=tuple(selected),
                      equivalence_group=[D.name(frozenset(selected))], rejected={})


NO_CHANGE = D.Decision(omnibus={"Lambda": 1.0, "df": 5, "p": 0.9}, verdict="no change detected", selected=(),
                       equivalence_group=["null"], rejected={})


def z_named(pm, deltas=None):
    deltas = deltas or {}
    return {c.name: (float(np.log(c.value)) if c.role == "fixed" else
                     float(LOG_THETA[SR_NAMES.index(c.name)]) if c.name in SR_NAMES else float(deltas.get(c.name, 0.0)))
            for c in pm.coords}


def models_for(d, name, deltas=None, theta_C=None):
    pm = LV.model_map(d, name, theta_C=theta_C)
    return {name: {"status": "ok", "loglik": -500.0, "z": z_named(pm, deltas)}}


# ---- planted pieces --------------------------------------------------------------------------------------------------

def planted_derivatives(pm, z, j, objective, config):
    """Cohort j's terms, G (over its own inputs) and H: small random gradients, row TOP[j] large on every input;
    H negative definite."""
    n = pm.cohorts[j].n
    dim = len(pm.cohort_rows(j))
    rng = np.random.default_rng(20 + j)
    G = rng.normal(0.0, 0.01, (n, dim))
    G[TOP[j]] = 0.5
    return {"terms": rng.normal(-4.0, 0.3, n), "G": G, "H": -float(n) * np.eye(dim), "gradient": np.zeros(dim)}


class StubJoint:
    """A reduced JointObjective: its value is looked up at the exact z bytes (`stages.ll_at` reads `nll`)."""

    def __init__(self, j):
        self.j = j
        self.table = {}

    def nll(self, z):
        return -self.table[np.asarray(z, float).tobytes()]

    def nll_grad(self, z):
        return self.nll(z), np.zeros(len(z))


class Refits:
    """Stubs for the walker's joint MLE stage, the standard start and the reduced objective. `moves(j)` gives, for a
    drop from cohort j, {"mle": (dz by name, gain), "warm": (dz by name, gain)}: each refit ends at θ̂'s z moved by dz,
    gaining `gain` nats on the reduced objective (θ̂ at -100)."""

    def __init__(self, monkeypatch, moves):
        self.moves, self.calls, self.starts, self.objs = moves, [], [], {}
        monkeypatch.setattr(LV, "shared_objectives", lambda pm, config: {
            "control": types.SimpleNamespace(evaluator="control-ev"), "arm": types.SimpleNamespace(evaluator="arm-ev")})
        monkeypatch.setattr(LV, "cohort_derivatives", planted_derivatives)
        monkeypatch.setattr(LV, "reduced_objective", self.reduced)
        monkeypatch.setattr(LV.W, "_joint_start", self.joint_start)
        monkeypatch.setattr(LV.W, "joint_mle_stage", self.joint_mle_stage)

    def reduced(self, pm, config, shared, j):
        self.objs[j] = StubJoint(j)
        self.objs[j].pm = pm
        return self.objs[j]

    def joint_start(self, pm, fr, config):
        self.starts.append(pm)
        free = [pm.coords[k].name for k in fr.free]
        return {"z0": {p: 0.25 for p in free}, "z_seed": {p: -0.25 for p in free}}

    def joint_mle_stage(self, pm, config, *, z0, z_alt=None, obj=None, kappa_max=300.0, trace=False):
        kind = "mle" if z_alt is not None else "warm"
        self.calls.append({"kind": kind, "names": pm.names, "z0": dict(z0), "z_alt": z_alt, "obj": obj,
                           "fixed": {c.name: c.value for c in pm.coords if c.role == "fixed"}})
        z_hat = np.asarray(self.z_hat[pm.names], float)
        dz, gain = self.moves(obj.j)[kind]
        fixed = {c.name for c in pm.coords if c.role == "fixed"}
        z = z_hat + np.array([0.0 if p in fixed else dz.get(p, 0.0) for p in pm.names])
        obj.table[z_hat.tobytes()] = -100.0
        obj.table[z.tobytes()] = -100.0 + gain
        return {"status": "ok", "z_hat": z, "z": dict(zip(pm.names, z.tolist())), "loglik": -100.0 + gain,
                "plateau": False, "mle_s": 0.0}


def run_check(monkeypatch, d, name, decision, moves, deltas=None, theta_C=None):
    rf = Refits(monkeypatch, moves)
    models = models_for(d, name, deltas, theta_C)
    pm = LV.model_map(d, name, theta_C=theta_C)
    rf.z_hat = {pm.names: np.array([models[name]["z"][p] for p in pm.names])}
    out = LV.comparison_leverage(d, J_MINUS_WIDEN, models, decision, theta_C=theta_C)
    return out, rf


def same(dz=None, gain=3.0, warm_gain=None, warm_dz=None):
    """Both cohorts' drops alike: the MLE stage moves by dz (a small kappa move by default) gaining `gain`; the warm
    start moves by warm_dz (another small kappa move) gaining `warm_gain` (0 by default)."""
    dz = {"kappa": 1e-3} if dz is None else dz
    warm_dz = {"kappa": -1e-3} if warm_dz is None else warm_dz
    return lambda j: {"mle": (dz, gain), "warm": (warm_dz, 0.0 if warm_gain is None else warm_gain)}


# ---- each cohort's terms from its own objective ----------------------------------------------------------------------

def test_each_cohorts_terms_come_from_its_own_objective(monkeypatch):
    """The control's from its plain objective at its four inputs; the arm's from its segmented objective at its nine
    (the SR four, then each slot's log m), on the comparison's window and slots."""
    d = the_design()
    pm = LV.model_map(d, "beta")
    z = np.array([*LOG_THETA, math.log(1.3)])
    seen = []
    monkeypatch.setattr(LV.IL, "evaluator_terms_and_derivatives",
                        lambda ev, x: seen.append(("plain", ev, np.asarray(x).copy())) or {"plain": True})
    monkeypatch.setattr(LV.IL, "segmented_terms_and_derivatives",
                        lambda cohort, x, config, **kw: seen.append(("segmented", cohort, np.asarray(x).copy(), kw))
                        or {"segmented": True})
    objs = {"control": types.SimpleNamespace(evaluator="control-ev"), "arm": types.SimpleNamespace(evaluator="arm-ev")}
    assert LV.cohort_derivatives(pm, z, 0, objs["control"], J_MINUS_WIDEN) == {"plain": True}
    assert LV.cohort_derivatives(pm, z, 1, objs["arm"], J_MINUS_WIDEN) == {"segmented": True}
    (k0, ev0, x0), (k1, co1, x1, kw1) = seen
    assert k0 == "plain" and ev0 == "control-ev" and np.array_equal(x0, LOG_THETA)
    assert k1 == "segmented" and co1 is d.arm and x1.size == 4 + len(SLOTS)
    assert np.array_equal(x1[:4], LOG_THETA)
    assert x1[4 + SLOTS.index("seg:beta")] == math.log(1.3)
    assert all(x1[4 + i] == 0.0 for i, s in enumerate(SLOTS) if s != "seg:beta")      # pinned slots at m = 1
    assert kw1["window"] == pm.window and tuple(kw1["slots"]) == SLOTS and kw1["evaluator"] == "arm-ev"


# ---- the projection through A_j^T ------------------------------------------------------------------------------------

def test_the_joint_shift_is_projected_through_each_cohorts_rows_of_A():
    """In the model "beta" with H_c = -I4 and H_a = -I9 the joint information is diag(2, 2, 2, 2, 1). An arm individual
    whose gradient is on seg:beta moves delta_beta alone (by -1); one on seg:A moves nothing (delta_A is not in the
    model: its slot reads no coordinate); one on the arm's SR beta row moves theta_C's beta by -1/2, as a control
    individual on beta does."""
    d = the_design()
    pm = LV.model_map(d, "beta")
    z = np.array([*LOG_THETA, math.log(1.3)])
    Hz = LV.joint_hessian(pm, {"control": -np.eye(4), "arm": -np.eye(9)})
    assert np.allclose(Hz, -np.diag([2.0, 2.0, 2.0, 2.0, 1.0]))
    G_arm = np.zeros((3, 9))
    G_arm[0, 4 + SLOTS.index("seg:beta")] = 1.0
    G_arm[1, 4 + SLOTS.index("seg:A")] = 1.0
    G_arm[2, 1] = 1.0
    ci = LV.cohort_influence(pm, z, 1, G_arm, Hz)
    assert np.allclose(ci["DZ"][0], [0, 0, 0, 0, -1.0])
    assert np.allclose(ci["DZ"][1], 0.0)
    assert np.allclose(ci["DZ"][2], [0, -0.5, 0, 0, 0])
    assert np.allclose(LV.cohort_matrix(pm, 1) @ np.eye(5)[4], np.eye(9)[4 + SLOTS.index("seg:beta")])
    G_c = np.zeros((1, 4))
    G_c[0, 1] = 1.0
    assert np.allclose(LV.cohort_influence(pm, z, 0, G_c, Hz)["DZ"][0], [0, -0.5, 0, 0, 0])
    # the seg:beta individual moves theta_T's beta (and so rbar/eta) but no theta_C quantity
    assert all(ci["shift"]["theta_C"][q][0] == 0.0 for q in QUANTITIES)
    assert abs(ci["shift"]["theta_T"]["rbar_over_eta"][0]) > 0.5


def test_a_fixed_coordinate_never_moves_and_theta_T_ignores_A():
    d = the_design(mode="fixed")
    pm = LV.model_map(d, "ceiling", theta_C=THETA)
    z = np.array([*LOG_THETA, 0.1, 0.2, 0.3, 0.4, 0.5])
    Hz = LV.joint_hessian(pm, {"control": -np.eye(4), "arm": -np.eye(9)})
    rng = np.random.default_rng(0)
    ci = LV.cohort_influence(pm, z, 1, rng.normal(size=(6, 9)), Hz)
    assert np.all(ci["DZ"][:, :4] == 0.0) and np.any(ci["DZ"][:, 4:] != 0.0)
    assert np.allclose(LV.theta_T_log(pm, z), LOG_THETA + [0.1, 0.2, 0.3, 0.4])           # delta_A (0.5) absent
    assert np.array_equal(LV.theta_C_log(pm, z), LOG_THETA)


# ---- the 003f ranking ------------------------------------------------------------------------------------------------

def test_the_most_influential_individual_is_the_003f_rankings_top():
    """The top is ranking()'s over the closure's shifts, each individual scored by its larger move of theta_C's and
    theta_T's flag quantities; a planted row is found."""
    d = the_design()
    pm = LV.model_map(d, "eta+beta")
    z = np.array([*LOG_THETA, 0.2, -0.1])
    rng = np.random.default_rng(4)
    Hz = LV.joint_hessian(pm, {"control": -40.0 * np.eye(4), "arm": -30.0 * np.eye(9)})
    G = rng.normal(0.0, 0.01, (80, 9))
    G[33] = 0.4
    ci = LV.cohort_influence(pm, z, 1, G, Hz)
    assert ci["rank"]["top"] == 33
    lo, hi = LV.influence_bounds(pm, z)
    inf = influence(G @ LV.cohort_matrix(pm, 1), Hz, z, lo, hi)
    sC = shifts(inf["DZ"] @ pm.A[0:4].T, LV.theta_C_log(pm, z))
    sT = shifts(inf["DZ"] @ LV.theta_T_matrix(pm).T, LV.theta_T_log(pm, z))
    comb = {q: np.where(np.abs(sC[q]) >= np.abs(sT[q]), sC[q], sT[q]) for q in QUANTITIES}
    r = ranking(comb, "all4")
    assert ci["rank"]["top"] == r["top"] and np.array_equal(ci["rank"]["score"], r["score"])
    assert np.array_equal(r["score"], np.maximum(ranking(sC, "all4")["score"], ranking(sT, "all4")["score"]))


def test_an_individual_moving_only_theta_T_can_top_the_ranking():
    d = the_design()
    pm = LV.model_map(d, "beta")
    z = np.array([*LOG_THETA, math.log(1.3)])
    Hz = LV.joint_hessian(pm, {"control": -np.eye(4), "arm": -np.eye(9)})
    G = np.zeros((4, 9))
    G[:, 0] = 0.01                                       # small theta_C moves for everyone
    G[2, 4 + SLOTS.index("seg:beta")] = 1.0              # row 2 moves delta_beta alone
    ci = LV.cohort_influence(pm, z, 1, G, Hz)
    assert ci["rank"]["top"] == 2


# ---- the refit in the reported model ---------------------------------------------------------------------------------

@pytest.mark.parametrize("decision,name,effects", [(change("beta"), "beta", ("delta_beta",)),
                                                    (change("eta", "A"), "eta+A", ("delta_eta", "delta_A")),
                                                    (NO_CHANGE, "null", ()), (None, "null", ())])
def test_the_refit_is_in_the_reported_model(monkeypatch, decision, name, effects):
    d = the_design()
    assert LV.reported_model(d, decision) == name
    out, rf = run_check(monkeypatch, d, name, decision, same())
    assert {c["names"] for c in rf.calls} == {SR_NAMES + effects}
    assert sorted(c["kind"] for c in rf.calls) == ["mle", "mle", "warm", "warm"]   # each cohort: both refits
    for lab, j in (("control", 0), ("arm", 1)):
        b = out[lab]
        assert b["status"] == "ok" and b["model"] == name, b
        assert b["index"] == TOP[j]
        co = (d.control, d.arm)[j]
        assert b["age"] == float(co.ages[TOP[j]]) and b["event"] == int(co.events[TOP[j]])
        red = rf.objs[j].pm.cohorts[j]
        assert red.n == co.n - 1 and np.array_equal(red.ages, np.delete(co.ages, TOP[j]))
        assert rf.objs[j].pm.cohorts[1 - j] is (d.control, d.arm)[1 - j]                 # the other cohort as it was


def test_the_standard_start_and_the_warm_start(monkeypatch):
    """The joint MLE stage runs from the standard start (the walker's JOINT_START_RULE on the reduced map, its seeds as
    the fallback); the warm start from theta-hat's exact z."""
    d = the_design()
    out, rf = run_check(monkeypatch, d, "beta", change("beta"), same(), deltas={"delta_beta": math.log(1.3)})
    mle = [c for c in rf.calls if c["kind"] == "mle"]
    warm = [c for c in rf.calls if c["kind"] == "warm"]
    assert all(c["z0"] == {p: 0.25 for p in c["names"]} and c["z_alt"] == {p: -0.25 for p in c["names"]}
               for c in mle)
    zh = z_named(LV.model_map(d, "beta"), {"delta_beta": math.log(1.3)})
    assert all(c["z0"] == zh for c in warm)
    assert len(rf.starts) == 2 and all(any(co.n == 79 for co in pm.cohorts) for pm in rf.starts)


@pytest.mark.parametrize("warm_extra,start", [(0.5 * WARM_GAIN_TOL, "joint_mle"), (2.0 * WARM_GAIN_TOL, "warm")])
def test_the_better_refit_is_kept_the_warm_start_only_by_more_than_the_tolerance(monkeypatch, warm_extra, start):
    d = the_design()
    out, _rf = run_check(monkeypatch, d, "beta", change("beta"), same(gain=1.0, warm_gain=1.0 + warm_extra))
    for lab in ("control", "arm"):
        assert out[lab]["refit_from"] == start
        assert out[lab]["gain_nats"] == pytest.approx(1.0 if start == "joint_mle" else 1.0 + warm_extra, abs=1e-12)


# ---- the flag --------------------------------------------------------------------------------------------------------

def test_a_theta_T_move_above_1p5_with_a_gain_above_1p92_flags(monkeypatch):
    d = the_design()
    out, _ = run_check(monkeypatch, d, "beta", change("beta"), same({"delta_beta": math.log(2.0)}, gain=3.0),
                       deltas={"delta_beta": math.log(1.3)})
    for lab in ("control", "arm"):
        b = out[lab]
        assert b["flag"] is True and b["label"] == "flag"
        assert b["moved"]["theta_C"]["R"]["all4"] == pytest.approx(1.0)
        assert b["moved"]["theta_T"]["R"]["all4"] == pytest.approx(2.0)
        assert b["moved"]["theta_T"]["ratios"]["rbar_over_eta"]["ratio"] == pytest.approx(2.0)


def test_a_theta_C_move_flags(monkeypatch):
    d = the_design()
    out, _ = run_check(monkeypatch, d, "beta", change("beta"), same({"eta": math.log(2.0)}, gain=2.5))
    assert out["control"]["flag"] is True and out["control"]["moved"]["theta_C"]["R"]["all4"] == pytest.approx(2.0)


def test_the_same_move_at_a_smaller_gain_is_a_flat_valley_slide(monkeypatch):
    d = the_design()
    out, _ = run_check(monkeypatch, d, "beta", change("beta"), same({"delta_beta": math.log(2.0)}, gain=1.0))
    assert out["arm"]["flag"] is False and out["arm"]["label"] == "flat_valley_slide"


def test_a_refit_ending_below_theta_hat_fails(monkeypatch):
    d = the_design()
    out, _ = run_check(monkeypatch, d, "beta", change("beta"), same({"delta_beta": 0.01}, gain=-0.5, warm_gain=-0.4))
    assert out["arm"]["label"] == "failed" and out["arm"]["flag"] is False


def test_delta_moves_are_reported_never_flagged(monkeypatch):
    """In the model "A", delta_A moves 3x at a gain of 5 nats: A's m changes no theta, so nothing flags, and the move is
    reported (before, after, ratio)."""
    d = the_design()
    out, _ = run_check(monkeypatch, d, "A", change("A"), same({"delta_A": math.log(3.0)}, gain=5.0),
                       deltas={"delta_A": 0.2})
    for lab in ("control", "arm"):
        b = out[lab]
        assert b["flag"] is False and b["label"] == "no_flag"
        m = b["delta_moves"]["delta_A"]
        assert m["before"] == pytest.approx(0.2) and m["after"] == pytest.approx(0.2 + math.log(3.0))
        assert m["ratio"] == pytest.approx(3.0) and "flag" not in m


def test_the_decision_is_not_re_tested(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the decision must not be re-tested")
    monkeypatch.setattr(D, "decide", boom)
    monkeypatch.setattr(D, "family", boom)
    d = the_design()
    out, rf = run_check(monkeypatch, d, "beta", change("beta"), same())
    assert out["control"]["status"] == "ok" and out["arm"]["status"] == "ok"
    assert len({c["names"] for c in rf.calls}) == 1                     # one model refitted: the reported one


# ---- fixed mode, failures, the block -------------------------------------------------------------------------------

def test_fixed_mode_runs_the_arms_check_only(monkeypatch):
    d = the_design(mode="fixed")
    out, rf = run_check(monkeypatch, d, "beta", change("beta"), same({"delta_beta": math.log(2.0)}, gain=3.0),
                        theta_C=THETA)
    assert out["control"]["status"] == "not run" and "fixed" in out["control"]["reason"]
    assert out["arm"]["status"] == "ok" and out["arm"]["flag"] is True
    assert all(c["fixed"] == THETA for c in rf.calls) and len(rf.calls) == 2
    assert out["arm"]["moved"]["theta_C"]["R"]["all4"] == 1.0


def test_the_block_carries_the_data_models_fields(monkeypatch):
    d = the_design()
    out, _ = run_check(monkeypatch, d, "beta", change("beta"), same({"delta_beta": math.log(2.0)}, gain=3.0))
    for lab in ("control", "arm"):
        b = out[lab]
        for k in ("index", "age", "event", "influence", "share", "refit_from", "moved", "gain_nats", "flag",
                  "delta_moves", "status", "cpu_s"):
            assert k in b, (lab, k)
        assert b["cohort"] == lab and b["rule"]["ratio"] == 1.5 and b["rule"]["delta_total_nats"] == 1.92
        assert set(b["moved"]) >= {"theta_C", "theta_T"} and b["cpu_s"] >= 0.0


def test_the_check_never_raises(monkeypatch):
    d = the_design()
    rf = Refits(monkeypatch, same())
    out = LV.comparison_leverage(d, J_MINUS_WIDEN, {"null": {"status": "ok"}}, None)      # no z
    assert out["control"]["status"] == "failed" and out["arm"]["status"] == "failed"
    assert "z" in out["control"]["reason"]
    out = LV.comparison_leverage(d, J_MINUS_WIDEN, {}, change("beta"))                     # the model is missing
    assert out["arm"]["status"] == "not run" and "beta" in out["arm"]["reason"]
    assert rf.calls == []


def test_both_refits_failing_is_a_labelled_failure(monkeypatch):
    d = the_design()
    rf = Refits(monkeypatch, same())

    def fails(pm, config, **kw):
        return {"status": "all starts failed", "z_hat": None, "z": None, "theta": None, "loglik": float("nan"),
                "plateau": True, "mle_s": 0.0}
    monkeypatch.setattr(LV.W, "joint_mle_stage", fails)
    out = LV.comparison_leverage(d, J_MINUS_WIDEN, models_for(d, "beta"), change("beta"))
    assert out["arm"]["status"] == "failed" and out["arm"]["flag"] is False and "both refits" in out["arm"]["reason"]


# ---- the segmented terms on a tiny real cohort (T035) ----------------------------------------------------------------

@pytest.mark.engine
def test_segmented_terms_are_consistent_with_the_segmented_objective():
    from sraging.inference import leverage as IL
    from sraging.inference.objective import INERT_BOX, SegmentedCohortObjective
    rng = np.random.default_rng(1)
    arm = Cohort.from_arrays(np.sort(np.floor(rng.gamma(9.0, 16.0, 60)) + 1.0), (rng.random(60) < 0.9).astype(int),
                             delta=1.0, name="arm")
    cfg = J_MINUS_WIDEN
    window = (60.0, math.inf)
    obj = SegmentedCohortObjective(arm, numerics=cfg.numerics, grid=cfg.grid, window=window,
                                   box={p: INERT_BOX for p in SR_NAMES + SLOTS})
    x = np.array([*np.log([6e-4, 0.08, 8e-3, 0.1]), math.log(1.3), math.log(0.8), 0.1, -0.2, math.log(0.75)])
    td = IL.segmented_terms_and_derivatives(arm, x, cfg, window=window, evaluator=obj.evaluator)
    assert td["terms"].shape == (60,) and td["G"].shape == (60, 9) and td["H"].shape == (9, 9)
    assert td["inputs"]["names"] == SR_NAMES + SLOTS and td["inputs"]["window"] == window
    v, g = obj.nll_grad(x)
    assert float(np.sum(td["terms"])) == pytest.approx(-v, rel=1e-12)
    assert np.allclose(td["G"].sum(axis=0), -g, rtol=0, atol=1e-6 * np.max(np.abs(g)))
    assert np.array_equal(td["gradient"], -g)
    assert np.allclose(td["H"], td["H"].T)
    with pytest.raises(Exception, match="slot"):
        IL.segmented_terms_and_derivatives(arm, x[:5], cfg, window=window, slots=("seg:eta",),
                                           evaluator=obj.evaluator)
