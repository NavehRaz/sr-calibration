"""Spec 007's walker pieces (tasks T017, T018; research R4, R5): `joint_mle_stage` (the joint MLE alone, from a given
start, on a JointObjective the caller builds once so a 17-model family compiles once) and the η ladder restricted to
θ's η. Stub objectives over real ParameterMaps; nothing compiles."""
import math
import types

import numpy as np
import pytest

from sraging import Cohort
from sraging.compare.engine import J_MINUS_WIDEN
from sraging.errors import UnsupportedOptionError
from sraging.inference import stages as S
from sraging.inference import walker as W
from sraging.inference.coords import Coordinate, ParameterMap


def cohort(seed, n=60):
    rng = np.random.default_rng(seed)
    return Cohort.from_arrays(np.floor(rng.gamma(9.0, 10.0, n)) + 1.0, (rng.random(n) < 0.9).astype(int), delta=1.0)


def joint_map(kappa_fixed=True):
    a, b = cohort(1), cohort(2)
    coords = [Coordinate("eta", role="claimed"), Coordinate("epsilon", role="claimed"),
              Coordinate("beta_A", role="claimed"), Coordinate("beta_B", role="claimed"),
              Coordinate("kappa", role="fixed", value=1e-3) if kappa_fixed else Coordinate("kappa", role="nuisance")]
    rows = {"A": {"eta": "eta", "beta": "beta_A", "epsilon": "epsilon", "kappa": "kappa"},
            "B": {"eta": "eta", "beta": "beta_B", "epsilon": "epsilon", "kappa": "kappa"}}
    return ParameterMap.joint({"A": a, "B": b}, coords=coords, rows=rows)


class Quadratic:
    """A stub JointObjective: nll(z) = 0.5 |z - target|^2 over the full z, with _lbfgs's counters."""

    def __init__(self, target, flat_at=None):
        self.target, self.flat_at = np.asarray(target, float), flat_at
        self.n_alt_start = self.n_restart_plateau = self.n_fallback = self.n_fallback_improved = 0
        self.calls = []

    def note_exception(self, ex):
        return True

    def nll_grad(self, z):
        z = np.asarray(z, float)
        self.calls.append(z.copy())
        if self.flat_at is not None and np.allclose(z, self.flat_at):
            return 5.0, np.zeros_like(z)                       # a plateau: zero gradient at the start
        d = z - self.target
        return 0.5 * float(d @ d), d

    def nll(self, z):
        return self.nll_grad(z)[0]


def test_joint_mle_stage_walks_the_free_coordinates_from_the_given_start():
    pm = joint_map()
    fr = W._Frame(pm)
    target = fr.base.copy()
    target[fr.free] = [math.log(5e-4), math.log(6e-3), math.log(0.08), math.log(0.12)]
    obj = Quadratic(target)
    z0 = {p: target[fr.index[p]] + 0.3 for p in ("eta", "epsilon", "beta_A", "beta_B")}
    out = W.joint_mle_stage(pm, J_MINUS_WIDEN, z0=z0, obj=obj)
    assert out["status"] == "ok" and out["loglik"] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(out["z_hat"], target, atol=1e-6)
    assert out["z"]["kappa"] == pytest.approx(math.log(1e-3)) and out["theta"]["kappa"] == pytest.approx(1e-3)
    assert np.allclose(obj.calls[0][fr.free], np.array(list(z0.values())))      # it started where it was told


def test_a_plateau_start_falls_back_to_the_alternative():
    pm = joint_map()
    fr = W._Frame(pm)
    target = fr.base.copy()
    target[fr.free] = [math.log(5e-4), math.log(6e-3), math.log(0.08), math.log(0.12)]
    z0 = target.copy()
    z0[fr.free] += 0.5
    obj = Quadratic(target, flat_at=z0)
    out = W.joint_mle_stage(pm, J_MINUS_WIDEN, z0=z0, z_alt=target + 0.1 * (np.arange(len(target)) > -1), obj=obj)
    assert out["status"] == "ok" and out["plateau"] and obj.n_alt_start == 1
    assert out["loglik"] == pytest.approx(0.0, abs=1e-9)


def test_no_finite_start_reads_all_starts_failed():
    pm = joint_map()

    class Dead(Quadratic):
        def nll_grad(self, z):
            return float("inf"), np.zeros(len(z))
    out = W.joint_mle_stage(pm, J_MINUS_WIDEN, z0=W._Frame(pm).base, obj=Dead(W._Frame(pm).base))
    assert out["status"] == "all starts failed" and out["z_hat"] is None and math.isnan(out["loglik"])


def test_joint_mle_stage_keeps_the_joint_refusals_and_mle_stage_still_refuses_joint_maps():
    pm = joint_map()
    with pytest.raises(UnsupportedOptionError, match="widen"):
        W.joint_mle_stage(pm, W.Configuration(name="J", numerics="v1", grid=J_MINUS_WIDEN.grid,
                                              stages={s: True for s in W.STAGES}, exceptions="raise",
                                              ll_source="memo"), z0=W._Frame(pm).base, obj=Quadratic(W._Frame(pm).base))
    with pytest.raises(UnsupportedOptionError):
        W.mle_stage(pm, J_MINUS_WIDEN)


def test_the_eta_ladder_steps_thetas_eta_never_an_effect_coordinate():
    """R5: the ladder's x10 rung would break delta_eta's +-3.0 box after one rung. On a joint map it takes the free
    coordinates feeding an "eta" row except effect coordinates; on the identity map it is "eta" by name, as before."""
    pm = joint_map()
    fr = W._Frame(pm)
    assert S.ladder_coordinates(fr) == [fr.index["eta"]]
    coords = [types.SimpleNamespace(role=r) for r in ("nuisance", "nuisance", "nuisance", "nuisance", "effect")]
    stub = types.SimpleNamespace(free=[0, 1, 2, 3, 4], index={"eta": 0},
                                 roles=types.SimpleNamespace(feeding=lambda s: [0, 4],
                                                             pmap=types.SimpleNamespace(coords=coords)))
    assert S.ladder_coordinates(stub) == [0]
    ident = types.SimpleNamespace(free=[0, 1, 2], index={"eta": 0, "beta": 1, "epsilon": 2}, roles=None)
    assert S.ladder_coordinates(ident) == [0]
    assert S.ladder_coordinates(types.SimpleNamespace(free=[1, 2], index={"eta": 0}, roles=None)) == []


def test_an_effect_coordinate_is_read_by_the_arm_and_shares_theta_cs_block():
    """T025: an effect is read through the arm's slot rows, so its multiplicity is 1 (one cohort reads it), not 0, and
    it is linked to theta_C's block (the arm reads both): its node solves re-maximise theta_C, the joint profile, not a
    fixed-control one. Planted: reading SR rows only (006b's rule) gives multiplicity 0 and a block of its own."""
    from sraging.compare.effects import design
    d = design(cohort(1, 120), cohort(2, 90), window=(40.0, None))
    pm = d.map(("beta",))
    roles = W._Roles(pm)
    k = pm.names.index("delta_beta")
    assert roles.m[k] == 1
    assert {pm.names.index(p) for p in ("eta", "beta", "epsilon", "kappa")} <= roles.block[k]
    sr_only = [sorted({kk for r in range(4 * j, 4 * j + 4) for kk, _a in pm.terms[r]}) for j in range(2)]
    assert k not in sr_only[0] + sr_only[1]                                  # the planted rule misses it


def test_a_map_without_slots_keeps_006bs_multiplicities_and_blocks():
    pm = joint_map(kappa_fixed=False)
    roles = W._Roles(pm)
    assert roles.m == {0: 2, 1: 2, 2: 1, 3: 1, 4: 2} and roles.blocks == [[0, 1, 2, 3, 4]]


@pytest.mark.slow
def test_a_planted_start_replaces_the_joint_start_rule(monkeypatch):
    """K2's hook: fit(..., start_z=) starts the joint MLE where it is told and never runs JOINT_START_RULE; the identity
    path refuses it. Tiny cohorts in the v033 configuration with every stage off, so it stays cheap."""
    pm = joint_map()
    called = []
    monkeypatch.setattr(W, "_joint_start", lambda *a, **k: called.append(1) or pytest.fail("joint start ran"))
    cfg = W.Configuration(name="t", numerics="v033", grid=W.v033_configuration().grid,
                          stages={s: False for s in W.STAGES}, exceptions="swallow", ll_source="memo")
    start = {"eta": math.log(5e-4), "epsilon": math.log(6e-3), "beta_A": math.log(0.08), "beta_B": math.log(0.08)}
    res = W.fit(pm, cfg, start_z=start)
    assert res["start"]["planted"] and res["start"]["z0"] == pytest.approx(start) and not called
    with pytest.raises(UnsupportedOptionError, match="planted start"):
        W.fit(ParameterMap.identity(cohort(1)), cfg, start_z=start)
    planted = W.fit(pm, cfg, mle_z=start)                 # the MLE itself planted: no optimisation (K2)
    assert planted["start"]["planted_mle"] and planted["theta"]["eta"] == pytest.approx(5e-4, rel=1e-12)
    with pytest.raises(UnsupportedOptionError, match="planted start"):
        W.fit(ParameterMap.identity(cohort(1)), cfg, mle_z=start)


def test_a_profile_node_with_no_nuisance_coordinate_is_evaluated_not_solved():
    """T051's dev run: in fixed mode a single's map has the walked δ as its only free coordinate, so the node solve had
    nothing to maximise and V's Nelder–Mead fallback crashed on an empty simplex. The node is the objective at the
    walked value; nothing is optimised; a non-finite value reads NaN."""
    calls = []

    class Obj:
        pending = "stale"

        def nll_grad(self, z):
            calls.append(np.array(z))
            return 0.5 * float(z[1] - 0.2) ** 2 + 7.0, np.zeros_like(z)
    fr = types.SimpleNamespace(roles=None, base=np.array([math.log(5e-4), 0.0, math.log(0.1)]))
    ll, z = W._profile_ll_at(Obj(), fr, {}, 1, math.exp(0.5), [])
    assert ll == pytest.approx(-(0.5 * 0.3 ** 2 + 7.0)) and z.shape == (0,) and len(calls) == 1
    assert calls[0][1] == pytest.approx(0.5) and calls[0][0] == pytest.approx(math.log(5e-4))

    class Bad(Obj):
        def nll_grad(self, z):
            return float("inf"), np.zeros_like(z)
    o = Bad()
    assert math.isnan(W._profile_ll_at(o, fr, {}, 1, 1.0, [])[0]) and o.pending is None
