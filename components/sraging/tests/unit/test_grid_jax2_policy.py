"""Spec 006b T017 (FR-016, FR-017; research R8): the "jax2-1.0.1" grid policy is J 1.0.1's grid, fit-free.

On six cohorts the policy's nodes, tau_max, L, N and dt equal, as exact floats, `profile_jax2.fit_inputs(...,
port=PORTS["1.0.1"])` plus `early_schedule`. A windowed cohort is refused naming W and H, `SRK_DT_CEILING` set is
refused, and an Evaluator with no grid still uses "v033". Four cohorts are the tester's v6 library (read-only arrays,
no oracle, no srbench); the exact-time and censor-tie cohorts are synthetic (the library has no exact-time cohort and
no tie that the relabel flips).
"""
import os
import sys

import numpy as np
import pytest

from conftest import not_applicable
from sraging import Cohort
from sraging.calibrators import profile_jax2 as PJ
from sraging.compat.jax2_101 import observation_model as OM
from sraging.engine.grid import GridPolicy
from sraging.errors import UnsupportedOptionError

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools"))
import acceptance_006b as ACC  # noqa: E402

pytestmark = pytest.mark.engine
PORT = PJ.PORTS["1.0.1"]

#: label -> library cohort (None: synthetic)
LIBRARY = {"delta_medium": "censor-k0.01-p01-c0-s0",          # delta 1.0, n 1000, N 900, out of DT_RULE's scope
           "delta_ceiling_binds": "censor-k0.316-p03-c0-s0",   # dt = (delta/L)/3 below auto_grid's dt
           "n3600": "censor-k0.01-p01-c1-s0",                  # n 10000, N 3600
           "dt_rule_scope": "nlad-k0.01-p00-n150-s1"}          # CV_c < 0.05: dt capped at CV/80


def _synthetic(kind):
    rng = np.random.default_rng(17)
    if kind == "exact_time":
        t = rng.gamma(9.0, 14.0, 300)
        return Cohort.from_arrays(t, (rng.random(300) < 0.85).astype(int), continuous=True, name="exact")
    t = np.minimum(np.floor(rng.gamma(9.0, 14.0, 400)) + 1.0, 130.0)     # censor_tie: every censoring at the last age,
    e = np.where(t < 130.0, 1, 0)                                         # and deaths recorded at that same age
    e[:12] = 1
    t[:12] = 130.0
    return Cohort.from_arrays(t, e, delta=1.0, name="censor_tie")


def _cohort(label):
    if label in ("exact_time", "censor_tie"):
        return _synthetic(label)
    try:
        return ACC.library_cohort(LIBRARY[label])[0]
    except (OSError, KeyError) as ex:
        not_applicable(f"the tester's v6 library is absent ({type(ex).__name__}: {ex})")


LABELS = ("delta_medium", "exact_time", "delta_ceiling_binds", "n3600", "dt_rule_scope", "censor_tie")


def _j(c):
    ref = ACC.jax2_reference(c)
    return ref


@pytest.mark.parametrize("label", LABELS)
def test_policy_equals_jax2_101s_grid_exactly(label):
    c = _cohort(label)
    ref, g = _j(c), GridPolicy("jax2-1.0.1").grid(c, "bdf2")
    assert (g.policy, g.policy_version) == ("jax2-1.0.1", 1)
    assert (g.L, g.N, g.tau_max) == (ref["L"], ref["N"], ref["tau_max"])
    if ref["nodes"] is None:                                   # exact times keep the uniform grid
        assert g.uniform and g.dt == ref["dt"] and g.nsteps == int(ref["tau_max"] / ref["dt"])
    else:
        assert not g.uniform and g.dt_tail == ref["dt"] and g.nodes == ref["nodes"]
        assert g.nsteps == len(ref["nodes"]) - 1 and g.nodes[0] == 0.0
    assert g.Gtol == 1e-11


def test_the_six_cohorts_cover_their_cases():
    """Each case is what its label says (so the equality above is not six copies of one grid)."""
    rows = {k: (_j(_cohort(k)), _cohort(k)) for k in LABELS}
    assert rows["exact_time"][0]["nodes"] is None and rows["exact_time"][1].delta is None
    assert all(rows[k][0]["nodes"] is not None for k in LABELS if k != "exact_time")
    assert rows["delta_medium"][0]["N"] == 900 and rows["n3600"][0]["N"] == 3600
    fi = lambda k: PJ.fit_inputs(rows[k][1], "profile_jax2", port=PORT)["dt_floor"]
    assert fi("delta_ceiling_binds")["raw_ceiling"] is not None
    assert fi("delta_medium")["grid_rule"]["dt_in_scope"] is False
    assert fi("dt_rule_scope")["grid_rule"]["dt_in_scope"] is True
    assert fi("dt_rule_scope")["grid_rule"]["cv_c"] < 0.05
    c = rows["censor_tie"][1]
    assert OM.prepare(list(c.ages), list(c.events), c.delta, None, window_on=False,
                      relabel_on=True).record["n_flipped"] > 0


def test_a_windowed_cohort_is_refused_naming_w_and_h():
    c = Cohort.from_arrays(np.arange(1.0, 200.0), np.ones(199, int), delta=1.0, window=(20.0, 150.0))
    with pytest.raises(UnsupportedOptionError) as ex:
        GridPolicy("jax2-1.0.1").grid(c, "bdf2")
    assert "profile_jax2_w" in str(ex.value) and "profile_jax2_h" in str(ex.value)


def test_srk_dt_ceiling_in_the_environment_is_refused(monkeypatch):
    c = _synthetic("censor_tie")
    GridPolicy("jax2-1.0.1").grid(c, "bdf2")                   # the twin: accepted without it
    monkeypatch.setenv("SRK_DT_CEILING", "1")
    with pytest.raises(UnsupportedOptionError, match="SRK_DT_CEILING"):
        GridPolicy("jax2-1.0.1").grid(c, "bdf2")


def test_the_policy_takes_no_arguments_and_the_default_stays_v033():
    with pytest.raises(UnsupportedOptionError):
        GridPolicy("jax2-1.0.1", N=900)
    from sraging.engine.evaluator import Evaluator
    c = Cohort.from_arrays(np.floor(np.random.default_rng(3).gamma(9.0, 14.0, 60)) + 1.0, np.ones(60, int), delta=1.0)
    assert Evaluator(c).grid.policy == "v033"
