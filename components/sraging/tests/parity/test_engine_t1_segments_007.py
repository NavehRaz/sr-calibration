"""T1 for the segments spec 007 uses (tasks T007; research R16; constitution VI): numerics "v033" against SRK's frozen
fp_piecewise, like for like, with test_engine_t1_segments.py's harness and tolerances.

test_engine_t1_segments.py covers chronic changes of every parameter and windowed beta, A and xc on bounded windows.
Spec 007 also needs windowed eta, epsilon and kappa, and open-ended windows [t0, inf) (every ITP arm is dosed from t0
to death), so these configurations add them. Edges are exact grid nodes (62 = 128 steps of 2^-8 L at L = 124), as the
harness requires (register D-113 is the off-grid case). On the engine an open window is `Segment(window=(62, inf))`,
its one edge at 62; fp_piecewise drops edges outside [0, t_end], so its window [62, 1e6] is open-ended on the same
cohort (t_end = the last age).
"""
import math

import numpy as np
import pytest

import test_engine_t1_segments as T1
import oracle_fp_piecewise as OP

pytestmark = [pytest.mark.parity, pytest.mark.engine]
OPEN = 1.0e6                                                  # past t_end: fp_piecewise keeps no edge there

CONFIGS = {
    "eta (62,124)": ([T1.iv("eta", 0.5, (62, 124))], [T1.seg("s", "eta", 0.5, (62, 124))]),
    "epsilon (62,124)": ([T1.iv("epsilon", 0.4, (62, 124))], [T1.seg("s", "epsilon", 0.4, (62, 124))]),
    "kappa (62,124)": ([T1.iv("kappa", 1.0, (62, 124))], [T1.seg("s", "kappa", 1.0, (62, 124))]),
    "eta [62,inf)": ([T1.iv("eta", 0.5, (62, OPEN))], [T1.seg("s", "eta", 0.5, (62, math.inf))]),
    "epsilon [62,inf)": ([T1.iv("epsilon", 0.4, (62, OPEN))], [T1.seg("s", "epsilon", 0.4, (62, math.inf))]),
    "kappa [62,inf)": ([T1.iv("kappa", 1.0, (62, OPEN))], [T1.seg("s", "kappa", 1.0, (62, math.inf))]),
    "beta [62,inf)": ([T1.iv("beta", -0.4, (62, OPEN))], [T1.seg("s", "beta", -0.4, (62, math.inf))]),
    "A slow [62,inf)": ([T1.iv("A", -0.3, (62, OPEN))], [T1.seg("s", "A", -0.3, (62, math.inf))]),
    "A fast [62,inf)": ([T1.iv("A", 0.25, (62, OPEN))], [T1.seg("s", "A", 0.25, (62, math.inf))]),
}


@pytest.fixture(scope="module")
def srk():
    try:
        with OP.session() as s:
            yield s
    except OP.NotApplicable as ex:
        pytest.skip(f"NOT APPLICABLE: {'; '.join(ex.problems)}")


@pytest.mark.parametrize("scheme", ["be", "bdf2"])
@pytest.mark.parametrize("name", list(CONFIGS))
def test_007s_segments_t1_against_fp_piecewise(srk, name, scheme):
    ivs, segs = CONFIGS[name]
    ev, p = T1._ours(segs, scheme)
    assert ev._gspec is not None                                        # built through the general march
    terms, aux = ev.terms(p)
    ref = np.asarray(T1._theirs(srk, ivs, scheme)["terms"])
    assert abs(float(np.sum(terms)) - float(np.sum(ref))) <= T1.TOTAL
    mass = np.where(T1.E == 1, aux["mass"], aux["S_i"])
    diff = np.abs(terms - ref)
    cut = 4.0 * 1.3e-11 / T1.TERM
    assert np.all(diff[mass >= cut] <= T1.TERM), f"worst resolved term {diff[mass >= cut].max():.3e}"
    assert np.all(diff[mass < cut] <= 4.0 * 1.3e-11 / np.maximum(mass[mass < cut], 1e-300) + T1.TERM)


def test_an_open_window_is_one_edge_at_t0():
    """The engine's open window and a window ending past the last age give the same terms on this cohort (the edge at
    infinity is not a node); both differ from the chronic change (the edge at t0 is real)."""
    ev_inf, p = T1._ours([T1.seg("s", "eta", 0.5, (62, math.inf))], "bdf2")
    ev_far, _ = T1._ours([T1.seg("s", "eta", 0.5, (62, OPEN))], "bdf2")
    ev_chr, _ = T1._ours([T1.seg("s", "eta", 0.5)], "bdf2")
    a, b, c = (float(np.sum(ev.terms(p)[0])) for ev in (ev_inf, ev_far, ev_chr))
    assert a == b and abs(a - c) > 1.0
