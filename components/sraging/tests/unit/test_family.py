"""The family driver (src/sraging/compare/family.py; FR-010, FR-013; research R4; tasks T013, T019): the models fitted in
order of size, each from the best fitted model it contains (so Λ ≥ 0 by construction), the control alone for Δℓ_C,
R-T's one refit, fixed mode's null evaluated without a fit, and a model subset for the null cell. A quadratic stub
objective over real comparison maps gives exact answers; nothing compiles."""
import math

import numpy as np
import pytest

from sraging import Cohort
from sraging.compare import decide as D
from sraging.compare import family as F
from sraging.compare.effects import design
from sraging.compare.engine import J_MINUS_WIDEN
from sraging.inference.coords import SR_NAMES

A_ = np.log(np.array([5e-4, 0.08, 6e-3, 0.1]))             # the control's optimum, log theta (eta, beta, epsilon, kappa)
B_ = A_ + np.array([0.3, -0.4, 0.2, 0.0])                    # the arm's optimum: eta, beta, epsilon moved; kappa not
CA = 0.25                                                    # the arm's optimum for delta_A


def cohort(seed, n=80):
    rng = np.random.default_rng(seed)
    return Cohort.from_arrays(np.floor(rng.gamma(9.0, 10.0, n)) + 1.0, (rng.random(n) < 0.9).astype(int), delta=1.0)


def the_design(mode="joint"):
    return design(cohort(1), cohort(2), window=(40.0, None), mode=mode)


class Part:
    """A stub per-cohort objective: -loglik of a quadratic in its inputs."""

    def __init__(self, target, extra=0):
        self.target = np.asarray(target, float)

    def nll(self, x):
        d = np.asarray(x, float)[:self.target.size] - self.target
        return 0.5 * float(d @ d)


class Control(Part):
    pass


class Arm(Part):
    """inputs: the arm's SR log theta (4) then its slots' log m (eta, beta, epsilon, kappa, A): the effective SR log
    theta is log theta + log m; delta_A has its own optimum CA."""

    def nll(self, x):
        x = np.asarray(x, float)
        eff = x[:4] + x[4:8]
        d = eff - self.target
        return 0.5 * float(d @ d) + 0.5 * (x[8] - CA) ** 2


class StubJoint:
    """A JointObjective-like stub over a comparison map, with _lbfgs's counters and a central-difference gradient."""

    def __init__(self, pm, shared, worse_first=None):
        self.pm, self.shared, self.worse_first = pm, shared, worse_first
        self.n_alt_start = self.n_restart_plateau = self.n_fallback = self.n_fallback_improved = 0
        self.objectives = (shared["control"], shared["arm"])

    def note_exception(self, ex):
        return True

    def nll(self, z):
        z = np.asarray(z, float)
        return self.shared["control"].nll(self.pm.cohort_log_theta(z, 0)) + \
            self.shared["arm"].nll(self.pm.cohort_inputs(z, 1))

    def nll_grad(self, z):
        z = np.asarray(z, float)
        g = np.zeros_like(z)
        for k in range(z.size):
            e = np.zeros_like(z)
            e[k] = 1e-6
            g[k] = (self.nll(z + e) - self.nll(z - e)) / 2e-6
        return self.nll(z), g


def shared():
    return {"control": Control(A_), "arm": Arm(B_)}


CONTROL_ALONE = {"theta": dict(zip(SR_NAMES, np.exp(A_)))}
POOLED = {"theta": dict(zip(SR_NAMES, np.exp(0.5 * (A_ + B_)))), "from": "pooled"}   # the null's second start (T048)


def run(**kw):
    sh = kw.pop("shared", None) or shared()
    return F.fit_family(the_design(kw.pop("mode", "joint")), J_MINUS_WIDEN, shared=sh,
                        make_objective=lambda pm: StubJoint(pm, sh), control_alone=kw.pop("control_alone",
                                                                                          CONTROL_ALONE),
                        pooled=kw.pop("pooled", POOLED), **kw)


def test_the_family_is_fitted_in_order_of_size_each_from_the_best_model_it_contains():
    out = run()
    models = out["models"]
    assert list(models) == [D.name(S) for S in sorted(D.family(), key=len)]
    assert len(models) == 17 and out["control_alone"]["loglik"] == pytest.approx(0.0, abs=1e-9)
    assert all(models[p]["start_from"] == "null" for p in D.DIRECTIONS)
    assert models["eta+beta"]["start_from"] in ("eta", "beta")
    best_pair = max((n for n in models if n.count("+") == 1), key=lambda n: models[n]["loglik"])
    assert models["ceiling"]["start_from"] == best_pair


def test_the_fitted_values_are_the_quadratic_optima_and_every_lambda_is_nonnegative():
    out = run()
    m = out["models"]
    mism = B_ - A_
    null_ll = -(0.25 * float(mism @ mism) + 0.5 * CA ** 2)          # theta_C = (a + b) / 2, delta = 0
    assert m["null"]["loglik"] == pytest.approx(null_ll, abs=1e-6)
    assert m["ceiling"]["loglik"] == pytest.approx(0.0, abs=1e-6)
    assert m["kappa"]["Lambda"] == pytest.approx(0.0, abs=1e-6)       # kappa did not move
    assert m["A"]["Lambda"] == pytest.approx(CA ** 2, abs=1e-6)
    assert all(r["Lambda"] >= -1e-9 for n, r in m.items() if n != "null")
    assert all(r["status"] == "ok" and not r["rt_violation"] for r in m.values())


def test_delta_l_c_is_the_control_alone_fit_minus_the_controls_term_at_each_fit():
    out = run()
    m = out["models"]
    mism = B_ - A_
    assert m["null"]["delta_l_C"] == pytest.approx(0.125 * float(mism @ mism), abs=1e-6)   # control at (a + b) / 2
    assert m["ceiling"]["delta_l_C"] == pytest.approx(0.0, abs=1e-6)                         # control back at a
    assert m["null"]["control_loglik"] + m["null"]["arm_loglik"] == pytest.approx(m["null"]["loglik"], abs=1e-9)


def test_an_rt_violation_is_refitted_once_and_flagged(monkeypatch):
    """R-T (CODE): a single whose first fit comes back below the null (planted) is refitted once from the null's
    embedding and flagged; the refit's value is kept."""
    real = F.W.joint_mle_stage
    calls = {"beta": 0}

    def flaky(pm, config, **kw):
        out = real(pm, config, **kw)
        if pm.names[-1:] == ("delta_beta",) and len(pm.names) == 5 and calls["beta"] == 0:
            calls["beta"] += 1
            return {**out, "loglik": out["loglik"] - 50.0}
        return out
    monkeypatch.setattr(F.W, "joint_mle_stage", flaky)
    out = run()
    b = out["models"]["beta"]
    assert b["rt_violation"] and b["restarts"] == 1 and b["Lambda"] >= -1e-9
    assert out["rt"]["violations"] == ["beta"]


def test_a_subset_of_models_for_the_null_cell_starts_the_ceiling_from_the_best_single():
    fam = [frozenset()] + [frozenset({p}) for p in D.DIRECTIONS] + [frozenset(D.DIRECTIONS)]
    out = run(models=fam)
    m = out["models"]
    assert set(m) == {"null", *D.DIRECTIONS, "ceiling"}
    best_single = max(D.DIRECTIONS, key=lambda p: m[p]["loglik"])
    assert m["ceiling"]["start_from"] == best_single


def test_fixed_mode_evaluates_the_null_and_fits_only_the_effects():
    theta = {p: float(v) for p, v in zip(SR_NAMES, np.exp(A_))}
    out = run(mode="fixed", theta_C=theta, control_alone={"theta": theta})
    m = out["models"]
    assert m["null"]["start_from"] is None and m["null"]["fitted"] is False
    assert all(r["control_loglik"] == pytest.approx(0.0, abs=1e-12) for r in m.values())   # theta_C fixed at a
    assert m["ceiling"]["arm_loglik"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(Exception, match="theta_C"):
        run(mode="fixed")



# ------------------------------------------------------------- T048: two starts for the null and the ceiling (Naveh)
def _planted(monkeypatch, short_when):
    """joint_mle_stage, with a planted shortfall of 0.7 nats when `short_when(pm, z0)` holds (a worse local optimum)."""
    real = F.W.joint_mle_stage
    seen = []

    def stage(pm, config, **kw):
        out = real(pm, config, **kw)
        seen.append((pm.names, dict(kw["z0"])))
        if short_when(pm, kw["z0"]):
            return {**out, "loglik": out["loglik"] - 0.7}
        return out
    monkeypatch.setattr(F.W, "joint_mle_stage", stage)
    return seen


def test_the_ceiling_also_starts_from_the_null_embedding_and_keeps_the_better(monkeypatch):
    """n0's r048: the ceiling from the best contained model fell short; from the null's embedding it reached the
    maximum. Planted: the start with any effect away from 0 lands 0.7 nats short."""
    _planted(monkeypatch, lambda pm, z0: len([n for n in pm.names if n.startswith("delta_")]) == 5
             and any(abs(v) > 1e-12 for k, v in z0.items() if k.startswith("delta_")))
    fam = [frozenset()] + [frozenset({p}) for p in D.DIRECTIONS] + [frozenset(D.DIRECTIONS)]
    out = run(models=fam)
    c = out["models"]["ceiling"]
    assert c["start_from"] == "null embedding" and c["loglik"] == pytest.approx(0.0, abs=1e-6)
    assert [s["from"] for s in c["starts"]][1] == "null embedding" and c["starts"][0]["loglik"] < c["loglik"] - 0.6
    assert all(len(out["models"][p]["starts"]) == 1 for p in D.DIRECTIONS)     # a single keeps its one start


def test_the_joint_null_also_starts_from_the_pooled_fit_and_keeps_the_better(monkeypatch):
    """n0's r030: the joint null from the control alone came back 6.45 nats short. Planted: the control-alone start
    lands 0.7 nats short; the pooled start's fit is kept and named."""
    a0 = {p: float(v) for p, v in zip(SR_NAMES, A_)}
    _planted(monkeypatch, lambda pm, z0: len(pm.names) == 4 and all(abs(z0[p] - a0[p]) < 1e-12 for p in SR_NAMES))
    out = run()
    n = out["models"]["null"]
    mism = B_ - A_
    assert n["start_from"] == "pooled" and n["loglik"] == pytest.approx(-(0.25 * float(mism @ mism) + 0.5 * CA ** 2),
                                                                        abs=1e-6)
    assert [s["from"] for s in n["starts"]] == ["control alone", "pooled"]


def test_equal_starts_keep_the_first_and_fixed_mode_has_no_second_null_start():
    out = run()
    assert out["models"]["null"]["start_from"] == "control alone" and len(out["models"]["null"]["starts"]) == 2
    assert out["models"]["ceiling"]["start_from"] != "null embedding"
    theta = {p: float(v) for p, v in zip(SR_NAMES, np.exp(A_))}
    fx = run(mode="fixed", theta_C=theta, control_alone={"theta": theta})
    assert fx["models"]["null"]["starts"] == [] and len(fx["models"]["ceiling"]["starts"]) == 2


def test_the_null_cohorts_pool_with_one_delta_and_fall_back_to_the_arm_otherwise():
    import dataclasses
    d = the_design()
    co, what = F.second_null_cohort(d)
    assert what == "pooled" and co.ages.size == d.control.ages.size + d.arm.ages.size
    arm2 = Cohort.from_arrays(np.asarray(d.arm.ages), np.asarray(d.arm.events), delta=2.0)
    co, what = F.second_null_cohort(dataclasses.replace(d, arm=arm2))
    assert what == "arm alone" and co is arm2
