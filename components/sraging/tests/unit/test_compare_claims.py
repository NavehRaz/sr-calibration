"""δ claims (src/sraging/compare/claims.py; FR-016, FR-017, FR-018; research R7; tasks T024, T026): shapes through jax2's
VERDICT_TO_SHAPE, box edges reported as bounds, the model each claim was profiled in, the coverage label, the
fit-level β-negligible line, which intervals run by default, and the LRT identity. Stub profiles only."""
import math

import numpy as np
import pytest

from sraging.compare import claims as C
from sraging.compare import decide as D
from sraging.compat.v033.fp_gof import profile_ci

NULL_DESIGN = {"n_C": 300, "n_arm": 150, "window": [259.0, math.inf], "delta": 1.0, "time_unit": "days",
               "control": "C2010_M"}


def design(**over):
    d = {"n_C": 300, "n_arm": 150, "window": [259.0, math.inf], "delta": 1.0, "time_unit": "days", "mode": "joint"}
    d.update(over)
    return d


def quad_rows(m_hat, curv, lo=0.05, hi=20.0, n=41):
    """A profile over m, quadratic in log m around m_hat: ll = -curv (log m - log m_hat)^2."""
    ms = np.exp(np.linspace(math.log(lo), math.log(hi), n))
    ms = np.unique(np.append(ms, [1.0, m_hat]))
    return [{"value": float(m), "loglik": float(-curv * (math.log(m) - math.log(m_hat)) ** 2)} for m in ms]


def test_a_closed_interval_and_its_ends_in_delta():
    pr = profile_ci(quad_rows(1.25, 40.0))
    c = C.effect_claim("beta", "beta", math.log(1.25), pr, label="experimental")
    assert c["shape"] == "closed" and c["profiled_in"] == "beta" and c["m_hat"] == pytest.approx(1.25)
    assert c["lo"] == pytest.approx(math.log(pr["ci_lo"])) and c["hi"] == pytest.approx(math.log(pr["ci_hi"]))
    assert c["lo_edge"] == c["hi_edge"] == "value" and c["null_box"] == [pytest.approx(-2.9957, abs=1e-4),
                                                                         pytest.approx(2.9957, abs=1e-4)]


def test_a_one_sided_profile_is_a_bound_with_the_box_edge_named():
    rows = [r for r in quad_rows(0.05, 3.0) if r["value"] >= 0.05]           # rises only above the low box edge
    pr = profile_ci(rows)
    c = C.effect_claim("kappa", "kappa", math.log(0.05), pr, label="experimental")
    assert c["shape"] == "upper_bound" and c["lo"] is None and c["lo_edge"] == "box"
    assert c["hi"] == pytest.approx(math.log(pr["ci_hi"])) and c["hi_edge"] == "value"
    flat = profile_ci([{"value": m, "loglik": -1.0} for m in (0.05, 0.5, 1.0, 5.0, 20.0)])
    n = C.effect_claim("kappa", "kappa", 0.0, flat, label="experimental")
    assert n["shape"] == "none" and n["lo"] is None and n["hi"] is None and n["lo_edge"] == n["hi_edge"] == "box"


def test_pairs_and_finite_windows_are_experimental_and_singles_carry_the_coverage_label():
    measured = C.coverage_label(design(), NULL_DESIGN)
    assert measured.startswith("coverage measured at:") and "C2010_M" in measured
    assert C.claim_label(design(), "beta", NULL_DESIGN) == measured
    assert C.claim_label(design(), "beta+A", NULL_DESIGN) == "experimental"
    assert C.claim_label(design(window=[259.0, 640.0]), "beta", NULL_DESIGN) == "experimental"
    assert C.claim_label(design(n_arm=136), "beta", NULL_DESIGN) == "experimental"
    assert C.coverage_label(design(), None) == "experimental"                 # before the null design is frozen


def test_the_beta_negligible_line_is_fit_level_and_names_its_trigger():
    """R7 (FR-017 narrowed at the plan): the trigger is the control-alone beta-hat at its lower box edge; the cap is the
    treated beta at delta_beta's upper end."""
    note = C.beta_negligible_note(beta_C_hat=1e-6, beta_floor=1e-6, delta_hi=math.log(3.0))
    assert note.startswith("β negligible in control (β̂_C at its floor") and "treated β ≤ 3e-06" in note
    assert C.beta_negligible_note(beta_C_hat=0.11, beta_floor=1e-6, delta_hi=0.2) is None
    assert C.beta_negligible_note(beta_C_hat=1e-6 * (1 + 1e-9), beta_floor=1e-6, delta_hi=None).startswith("β negligible")


def test_which_intervals_run_by_default_and_on_request():
    sel = D.Decision({"Lambda": 30.0, "df": 5, "p": 1e-5, "calibration_source": "x"}, "change", ("beta", "A"),
                     ["beta+A"], {})
    assert C.intervals_to_run(sel, "selected") == [("beta", "beta+A"), ("A", "beta+A")]
    assert C.intervals_to_run(sel, ["eta"]) == [("eta", "eta")]
    assert C.intervals_to_run(sel, "none") == []
    none = D.Decision({"Lambda": 3.0, "df": 5, "p": 0.7, "calibration_source": "x"}, "no change detected", (),
                      ["null"], {})
    assert C.intervals_to_run(none, "selected") == []
    with pytest.raises(ValueError, match="xc"):
        C.intervals_to_run(sel, ["xc"])


@pytest.mark.parametrize("m_hat, curv", [(1.25, 40.0), (1.05, 40.0), (1.10, 200.0), (0.9, 30.0), (1.4, 9.0)])
def test_the_lrt_identity_zero_in_the_interval_iff_lambda_at_most_the_threshold(m_hat, curv):
    rows = quad_rows(m_hat, curv)
    pr = profile_ci(rows)
    c = C.effect_claim("beta", "beta", math.log(m_hat), pr, label="experimental")
    ll_hat = max(r["loglik"] for r in rows)
    ll_null = next(r["loglik"] for r in rows if r["value"] == 1.0)
    lam = 2.0 * (ll_hat - ll_null)
    assert C.contains_zero(c) == (lam <= C.THRESHOLD)
