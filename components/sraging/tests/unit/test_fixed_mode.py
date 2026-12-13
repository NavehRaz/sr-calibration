"""Fixed mode (src/sraging/compare/fixed.py; FR-012; research R8; tasks T015, T021): the arm's models at the
control-alone θ̂_C and at θ_C from both κ ends, side by side, with a METHOD label naming √(1 + n_arm/n_C); never a fixed
result without its κ-end sensitivity; the κ ends from a walk of κ alone on the control. Stubs only."""
import math

import numpy as np
import pytest

from sraging.compare import fixed as FX
from sraging.compare.engine import J_MINUS_WIDEN
from sraging.inference.coords import SR_NAMES

import test_family as TF                                   # the quadratic stub and the design


def theta_at(shift):
    return {p: float(v) for p, v in zip(SR_NAMES, np.exp(TF.A_ + shift))}


ENDS = {"kappa_lo": 0.05, "kappa_hi": 0.2, "theta_lo": theta_at(np.array([0, 0.01, 0, math.log(0.5)])),
        "theta_hi": theta_at(np.array([0, -0.01, 0, math.log(2.0)])), "box_limited_lo": False, "box_limited_hi": False}


def run(**kw):
    sh = TF.shared()
    return FX.fit_fixed(TF.the_design(), J_MINUS_WIDEN, theta_hat=theta_at(np.zeros(4)), kappa_ends=kw.pop("ends", ENDS),
                        shared=sh, make_objective=lambda pm: TF.StubJoint(pm, sh), **kw)


def test_fixed_mode_fits_the_arm_at_theta_hat_and_both_kappa_ends_side_by_side():
    out = run()
    assert set(out["runs"]) == {"theta_C_hat", "kappa_lo", "kappa_hi"}
    for k, r in out["runs"].items():
        assert r["mode"] == "fixed" and len(r["models"]) == 17, k
        assert r["models"]["null"]["fitted"] is False
    assert out["runs"]["theta_C_hat"]["theta_C_fixed"]["kappa"] == pytest.approx(math.exp(TF.A_[3]))
    assert out["runs"]["kappa_lo"]["theta_C_fixed"]["kappa"] == pytest.approx(0.5 * math.exp(TF.A_[3]))
    assert set(out["decisions"]) == {"theta_C_hat", "kappa_lo", "kappa_hi"}
    assert all(d["verdict"] in ("change", "no change detected") for d in out["decisions"].values())


def test_the_method_label_names_the_narrowing_at_this_n_ratio():
    out = run()
    lab = out["method_label"]
    n_arm, n_c = TF.the_design().arm.ages.size, TF.the_design().control.ages.size
    assert lab["kind"] == "METHOD" and lab["factor"] == pytest.approx(math.sqrt(1 + n_arm / n_c))
    assert "too narrow" in lab["text"] and f"{math.sqrt(1 + n_arm / n_c):.3f}" in lab["text"]


def test_no_fixed_result_without_its_kappa_end_sensitivity():
    with pytest.raises(ValueError, match="κ-end"):
        run(ends=None)
    with pytest.raises(ValueError, match="κ-end"):
        run(ends={k: v for k, v in ENDS.items() if k != "theta_hi"})


def test_the_kappa_ends_come_from_a_walk_of_kappa_alone(monkeypatch):
    """The control's walk map claims kappa only (eta, beta, epsilon nuisance), on the identity shape; its ends are the
    lowest- and highest-kappa nodes within 1.92 nats of the best (profile_v033's rule)."""
    pm = FX.kappa_walk_map(TF.cohort(1))
    assert pm.is_identity and [c.role for c in pm.coords] == ["nuisance", "nuisance", "nuisance", "claimed"]
    nodes = [(k, -(math.log(k / 0.1)) ** 2, [math.log(5e-4), math.log(0.08), math.log(6e-3)])
             for k in (0.02, 0.05, 0.07, 0.1, 0.14, 0.2, 0.5)]
    fake = {"status": "ok", "theta": dict(zip(SR_NAMES, (5e-4, 0.08, 6e-3, 0.1))),
            "profiles": {"kappa": {"coords": list(SR_NAMES), "nuisance": ["eta", "beta", "epsilon"],
                                   "nodes": [(k, ll, [z[0], z[1], z[2], math.log(k)]) for k, ll, z in nodes]}}}
    monkeypatch.setattr(FX.W, "fit", lambda pmap, config, **kw: fake)
    ends = FX.kappa_ends(TF.cohort(1), J_MINUS_WIDEN)
    assert ends["kappa_lo"] == 0.05 and ends["kappa_hi"] == 0.2              # within 1.92 nats of the best
    assert ends["theta_lo"]["kappa"] == 0.05 and ends["theta_lo"]["beta"] == pytest.approx(0.08)
