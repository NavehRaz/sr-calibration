"""Spec 006b T013 (FR-012, FR-018; research R2; data-model "Gate rows"): G1's comparison,
`tools/gate_006b.py:g1_compare`.

Two fits are G1-equal when status, theta-hat (hex), loglik (hex), every claim (shape, lower, upper, point, level,
n_components; floats by hex), `diagnostics["grid"]` and the deterministic counters (V's seventeen plus n_eval and
n_grad, as `identity_view()` and the walker's diagnostics hold them) are equal. Timings and sraging's own diagnostics
(code line, leverage, floor report, kappa ends) are not compared. A difference names the FIRST differing field in that
order.

The fast tests plant one difference per field kind in a synthetic FitResult. The slow ones (opt-in, `-m slow`) fit the
tiny delta cohort (tests/unit/data/small_cohort.csv, n = 300) with `profile_v033.fit` and `profile_engine.fit_v033`
under the planted D14 swap (register D-016; SR_algorithms Appendix A D14), each fit about 2.5 Mac CPU-min:

- "profile_ci": profile_ci's table 3.8415 replaced by the polish's chi2.ppf(0.95, 1) on the engine side only. Every
  interpolated interval end moves (sqrt(thr) enters the interpolant), so G1 fails and names a claim bound.
- "polish": the polish's chi2.ppf(0.95, 1) replaced by 3.8415, the swap tasks.md T013 names. It changes the walk only
  where a polish deviance lies in [3.841459, 3.8415), a window 4.1e-5 wide; on this cohort the nearest of the polish's
  comparisons is 0.054 away, so the swapped fit is G1-equal (measured here, pinned below).

The leverage check (a refit, outside identity_view and G1) is stubbed in the slow fits to save CPU.
"""
import json
import math
import os
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools"))

import gate_006b as G  # noqa: E402
from sraging.params import SRParams  # noqa: E402
from sraging.result import CheckRecord, Claim, FitResult  # noqa: E402

SR = ("eta", "beta", "epsilon", "kappa")
CSV = os.path.join(REPO, "tests", "unit", "data", "small_cohort.csv")
CPU = {}


def _counters(**over):
    c = {k: i + 3 for i, k in enumerate(G.G1_COUNTERS)}
    c.update(over)
    return c


def _fr(**over):
    """A profile_v033-shaped FitResult: the identity_view diagnostics, the timings and sraging's own blocks."""
    claims = (Claim("eta", "closed", 1.25e-4, 3.5e-3, 6.1e-4, 0.95, 1, "two-sided"),
              Claim("beta", "upper_bound", None, 192.64108103949195, 0.18386864471573383, 0.95, 1, "upper"),
              Claim("epsilon", "closed", 3.848730503032917e-05, 0.01621483900570107, 0.0017, 0.95, 1, "x"),
              Claim("kappa", "none", None, None, None, 0.95, 1, "not determined"))
    grid = {"eta": {"recentred": True, "old_centre": 6.1e-4, "new_centre": 6.3e-4, "gain_nats": 0.0123,
                    "down": "dev_stop", "up": "dev_stop", "n_nodes": 11, "n_violations": 0, "n_repaired": 0},
            "beta": {"recentred": False, "down": "box_edge", "up": "dev_stop", "n_nodes": 9, "n_violations": 1,
                     "n_repaired": 1},
            "epsilon": {"recentred": False, "down": "dev_stop", "up": "dev_stop", "n_nodes": 10, "n_violations": 0,
                        "n_repaired": 0},
            "kappa": {"recentred": False, "down": "flat", "up": "box_edge", "n_nodes": 7, "n_violations": 0,
                      "n_repaired": 0}}
    diag = {"verdicts": {"eta": "identified", "beta": "one-sided:<", "epsilon": "identified", "kappa": "flat"},
            "n_profile": 11, "grid": grid, "compile_s": 1.5, "seed_s": 0.01, "mle_s": 3.2,
            "solver": {"N": 900, "dt": 0.001, "tau_max": 2.0, "Gtol": 1e-11, "scheme": "bdf2", "sampling_dt": 1.0},
            "polish": True, **_counters(), "loglik": -1234.5678901234567, "dt_ceiling": None,
            "code": "sraging 0.1.0 (abc1234)", "leverage": {"label": "ok", "cost": {"cpu_s": 12.0}},
            "floor_report": {"deaths": []}}
    kw = dict(status="ok", cohort={"name": "c", "n": 300, "n_deaths": 300, "n_censored": 0, "delta": 1.0,
                                   "continuous": False},
              theta_hat=SRParams(eta=6.1e-4, beta=0.18386864471573383, epsilon=0.0017, kappa=12.5),
              theta_labels={}, claims=claims, loglik=-1234.5678901234567, warnings=(),
              checks=tuple(CheckRecord(c, True, False) for c in ("BASIN_GAIN", "BOX_EDGE")),
              diagnostics=diag, timing={"wall_s": 10.0, "cpu_s": 9.5, "compile_s": 1.5},
              provenance={"calibrator": {"name": "profile_v033", "version": "0.3.3"}})
    kw.update(over)
    return FitResult(**kw)


def _with_diag(r, **diag):
    return _fr(diagnostics={**r.diagnostics, **diag})


def _up(x):
    return math.nextafter(x, math.inf)


# ------------------------------------------------------------------------------------------------ the equal case
def test_two_identical_results_are_equal():
    out = G.g1_compare(_fr(), _fr())
    assert out["equal"] and out["first_difference"] is None and out["n_differences"] == 0


def test_a_result_equals_its_dict_its_json_and_its_stored_side():
    r = _fr()
    assert G.g1_compare(r, r.to_dict())["equal"]
    assert G.g1_compare(r, json.loads(r.to_json()))["equal"]
    side = json.loads(json.dumps(G.g1_side(r)))                       # a G1 row's side, as committed
    assert G.g1_compare(r, side)["equal"] and G.g1_compare(side, side)["equal"]
    assert side["theta_hat"]["eta"] == (6.1e-4).hex() and side["loglik"] == (-1234.5678901234567).hex()


def test_the_counters_are_vs_seventeen_plus_its_two_totals():
    from sraging.inference.objective import COUNTERS
    assert G.G1_COUNTERS == tuple(COUNTERS) + ("n_eval", "n_grad")


# ------------------------------------------------------------------------------------------ each planted field
def _plants():
    r = _fr()
    th = r.theta_hat.as_dict()
    claims = list(r.claims)

    def claim(i, **kw):
        c = dict(claims[i].__dict__)
        c.update(kw)
        out = list(claims)
        out[i] = Claim(**c)
        return _fr(claims=tuple(out))

    def grid(p, k, v):
        g = {q: dict(e) for q, e in r.diagnostics["grid"].items()}
        g[p][k] = v
        return _with_diag(r, grid=g)
    return [
        ("status", _fr(status="error:ValueError"), "status"),
        ("theta-hat", _fr(theta_hat=SRParams(**{**{p: th[p] for p in SR}, "kappa": _up(12.5)})), "theta_hat/kappa"),
        ("loglik", _fr(loglik=_up(-1234.5678901234567)), "loglik"),
        ("claim shape", claim(1, shape="none", upper=None, point=None), "claims/beta/shape"),
        ("claim lower", claim(2, lower=_up(3.848730503032917e-05)), "claims/epsilon/lower"),
        ("claim upper", claim(0, upper=_up(3.5e-3)), "claims/eta/upper"),
        ("claim point", claim(0, point=_up(6.1e-4)), "claims/eta/point"),
        ("grid float", grid("eta", "new_centre", _up(6.3e-4)), "grid/eta/new_centre"),
        ("grid count", grid("kappa", "n_nodes", 8), "grid/kappa/n_nodes"),
        ("grid reason", grid("beta", "down", "dev_stop"), "grid/beta/down"),
        ("counter", _with_diag(r, **_counters(n_polish_moved=99)), "counters/n_polish_moved"),
        ("total", _with_diag(r, n_grad=12345), "counters/n_grad"),
    ]


@pytest.mark.parametrize("what,planted,field", _plants(), ids=[p[0] for p in _plants()])
def test_a_planted_difference_is_named(what, planted, field):
    out = G.g1_compare(_fr(), planted)
    assert not out["equal"] and out["first_difference"] == field, (what, out)
    assert out["n_differences"] >= 1 and field in out["differences"]
    back = G.g1_compare(planted, _fr())                                  # either side first
    assert back["first_difference"] == field


def test_the_first_difference_follows_the_field_order():
    """status, theta-hat, loglik, claims, grid, counters: a counter, a grid entry and theta-hat planted together name
    theta-hat; all three are counted."""
    r = _fr()
    g = {q: dict(e) for q, e in r.diagnostics["grid"].items()}
    g["eta"]["gain_nats"] = 0.5
    th = {p: getattr(r.theta_hat, p) for p in SR}
    b = _fr(theta_hat=SRParams(**{**th, "beta": _up(th["beta"])}),
            diagnostics={**r.diagnostics, "grid": g, **_counters(n_f=1)})
    out = G.g1_compare(r, b)
    assert out["first_difference"] == "theta_hat/beta" and out["n_differences"] == 3
    assert out["differences"] == ["theta_hat/beta", "grid/eta/gain_nats", "counters/n_f"]


def test_a_missing_claim_or_grid_entry_is_a_difference():
    r = _fr()
    g = {q: e for q, e in r.diagnostics["grid"].items() if q != "kappa"}
    out = G.g1_compare(r, _with_diag(r, grid=g))
    assert not out["equal"] and out["first_difference"].startswith("grid/kappa")
    out = G.g1_compare(r, _fr(claims=tuple(r.claims)[:3]))
    assert not out["equal"] and out["first_difference"].startswith("claims/kappa")


# ------------------------------------------------------------------------------------- timings are not compared
def test_timings_and_sraging_diagnostics_are_ignored():
    r = _fr()
    other = _fr(timing={"wall_s": 99.0, "cpu_s": 98.0, "compile_s": 7.0},
                provenance={"calibrator": {"name": "profile_engine", "version": "1.0.0"}},
                diagnostics={**r.diagnostics, "compile_s": 9.0, "seed_s": 9.0, "mle_s": 9.0, "code": "other",
                             "leverage": {"label": "flagged", "cost": {"cpu_s": 99.0}}, "kappa_ends": {"x": 1.0},
                             "floor_report": None})
    assert G.g1_compare(r, other)["equal"]


# ------------------------------------------------------------------------------------------ floats by their hex
def test_floats_compare_by_hex_not_by_value():
    r = _fr()
    neg = _fr(loglik=-0.0)
    pos = _fr(loglik=0.0)
    assert -0.0 == 0.0 and G.g1_compare(neg, pos)["first_difference"] == "loglik"     # == says equal; hex does not
    nan_a, nan_b = _fr(loglik=float("nan")), _fr(loglik=float("nan"))
    assert G.g1_compare(nan_a, nan_b)["equal"]                                          # == says unequal; hex equal
    assert G.g1_compare(r, _with_diag(r, **_counters(n_f=float(_counters()["n_f"]))))["first_difference"] == \
        "counters/n_f"                                                                  # an int is not its float


def test_failed_results_compare_on_status_and_error():
    failed = dict(status="error:FloatingPointError", theta_hat=None, claims=(), loglik=float("nan"),
                  diagnostics={"exception": "x"})
    assert G.g1_compare(_fr(**failed), _fr(**failed))["equal"]
    out = G.g1_compare(_fr(), _fr(**failed))
    assert out["first_difference"] == "status"


def test_the_view_refuses_what_it_cannot_read():
    with pytest.raises(TypeError):
        G.g1_side([1, 2, 3])


# ------------------------------------------------------------------------------- the planted D14 swap (slow fits)
def _tiny():
    from sraging import Cohort
    return Cohort.from_csv(CSV, delta=1.0, name="small_cohort-delta1")


@pytest.fixture(scope="module")
def frozen():
    """The tiny cohort and profile_v033's fit of it (the leverage check stubbed: outside G1)."""
    from sraging.calibrators import profile_v033
    c = _tiny()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sraging.leverage.check_v033", G.no_leverage)
        t = time.process_time()
        r = profile_v033.fit(c)
        CPU["profile_v033"] = time.process_time() - t
    return c, r


@pytest.mark.slow
def test_the_planted_d14_swap_fails_g1_and_names_a_claim_bound(frozen):
    """profile_ci's 3.8415 -> chi2.ppf(0.95, 1) on the engine side: the claims' interpolated ends move, G1 names the
    first. The same run records the polish's comparisons: none lies in the window the "polish" swap would flip."""
    from sraging.calibrators import profile_engine
    c, ref = frozen
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sraging.leverage.check_v033", G.no_leverage)
        t = time.process_time()
        with G.planted_d14("profile_ci"), G.polish_comparisons() as devs:
            r = profile_engine.fit_v033(c)
        CPU["fit_v033 swapped profile_ci"] = time.process_time() - t
    out = G.g1_compare(ref, r)
    print(f"\n[T013] D14 profile_ci swap: {out['first_difference']} ({out['n_differences']} fields); CPU {CPU}")
    assert r.status == ref.status == "ok"
    assert not out["equal"] and out["first_difference"].startswith("claims/")
    assert out["first_difference"].rsplit("/", 1)[1] in ("lower", "upper")
    assert not [d for d in out["differences"] if d.startswith(("theta_hat", "loglik", "grid", "counters"))]
    power = G.d14_polish_power(devs)
    print(f"[T013] the polish swap's window: {power}")
    assert power["n_comparisons"] > 0
    assert not power["visible"]                       # the literal swap cannot change this cohort's walk


@pytest.mark.slow
def test_the_literal_polish_swap_is_g1_equal_on_the_tiny_cohort(frozen):
    """tasks.md T013's swap (the polish's chi2.ppf -> 3.8415) on the same cohort: no polish deviance lies in
    [3.841459, 3.8415), so the walk is unchanged and G1 cannot see it. Kept as the measured reason the phase plants
    the profile_ci direction."""
    from sraging.calibrators import profile_engine
    c, ref = frozen
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sraging.leverage.check_v033", G.no_leverage)
        t = time.process_time()
        with G.planted_d14("polish"):
            r = profile_engine.fit_v033(c)
        CPU["fit_v033 swapped polish"] = time.process_time() - t
    print(f"\n[T013] literal polish swap: {G.g1_compare(ref, r)}; CPU {CPU}")
    assert G.g1_compare(ref, r)["equal"]


def test_the_two_d14_constants_are_the_walkers_and_profile_cis():
    from sraging.compat.v033 import fp_gof
    from sraging.inference import walker
    assert G.D14_CHI2_PPF == walker._edge_threshold((0.95,)) and G.D14_TABLE == fp_gof._CHI2_1[0.95]
    assert G.D14_TABLE - G.D14_CHI2_PPF == pytest.approx(4.118e-5, rel=1e-3)


def test_the_planted_swaps_restore_the_walker():
    from sraging.inference import walker
    thr, gof = walker._edge_threshold, walker.GOF
    for kind in G.D14_SWAPS:
        with G.planted_d14(kind):
            assert (walker._edge_threshold, walker.GOF) != (thr, gof)
        assert walker._edge_threshold is thr and walker.GOF is gof
    with pytest.raises(ValueError):
        with G.planted_d14("both"):
            pass
    assert walker.GOF.profile_ci is not None and walker.GOF._CHI2_1[0.95] == 3.8415


def test_the_profile_ci_swap_moves_an_interpolated_end_and_nothing_else():
    """Fit-free: on one profile with an interpolated crossing each side, the swapped profile_ci gives other ends, the
    same verdict; the frozen module's table is untouched."""
    from sraging.inference import walker
    rows = [{"value": v, "loglik": -0.5 * (math.log(v) / 0.3) ** 2} for v in (0.2, 0.4, 0.7, 1.0, 1.5, 2.6, 5.0)]
    a = walker.GOF.profile_ci(rows, level=0.95)
    with G.planted_d14("profile_ci"):
        b = walker.GOF.profile_ci(rows, level=0.95)
    assert a["verdict"] == b["verdict"] == "identified"
    assert a["ci_lo"].hex() != b["ci_lo"].hex() and a["ci_hi"].hex() != b["ci_hi"].hex()
    assert walker.GOF.profile_ci(rows, level=0.95) == a


def test_the_polish_window_reads_its_comparisons():
    thr = G.D14_CHI2_PPF
    p = G.d14_polish_power([3.0, 3.8414, thr, 3.84149, 3.8415, 4.0])
    assert p["n_comparisons"] == 6 and p["in_window"] == [thr, 3.84149] and p["visible"]
    q = G.d14_polish_power([3.787353173599513, 4.25])
    assert not q["visible"] and q["nearest_distance"] == pytest.approx(thr - 3.787353173599513)


def test_the_polish_recorder_answers_as_the_float_threshold_would():
    """The recorder stands in for the threshold in `x >= thr` for Python floats and NumPy scalars alike, records x,
    and returns what the float comparison returns."""
    import numpy as np
    from sraging.inference import walker
    with G.polish_comparisons() as devs:
        thr = walker._edge_threshold((0.95,))
        got = [3.9 >= thr, np.float64(3.0) >= thr, np.float64(G.D14_CHI2_PPF) >= thr, float("nan") >= thr]
    assert got == [True, False, True, False]
    assert len(devs) == 4 and devs[0] == 3.9


# ------------------------------------------------------------------- spec 006b T024, T033, T034: the other elements
# PC1 (`element pc1`): the v033 configuration with the re-fit on, on one v6 cohort; G2a (`element g2a`): the v033
# configuration at numerics v1 on one of spec 001's 40; G2b (`element g2b`): both numerics on one census-selected cohort.
# Each fits through `profile_engine.fit_v033` with the configuration swapped in for the call and the walker's own result
# kept (`fit_configured`); the G1 element keeps its engine side's walk the same way (the census reads its nodes, G2a
# its gap). Fakes only: no fit runs here.
def _walk_res(config, *, fired=False, gap=0.004, ll=-100.25):
    """`walker.fit`'s result, cut to what the elements read."""
    th = [1e-3, 0.1, 2e-3, 3.0]
    z = [math.log(x) for x in th]
    rounds = ([{"round": 1, "accepted": True, "ll_before": -105.0, "ll_after": ll, "trigger_gain": 4.75,
                "trigger_param": "eta", "cpu_s": 3.0, "starts": [{"theta": {}, "ll": 0.0}]}] if fired else [])
    refit = ({"enabled": True, "fired": fired, "n_refit": len(rounds), "stop": "converged" if fired else "no_signature",
              "tol": 1.92, "rounds": rounds, "cpu_s": 4.0,
              "stock": {"theta": {"eta": 2e-3, "beta": 0.2, "epsilon": 4e-3, "kappa": 6.0}, "loglik": -105.0}
              if fired else None} if config.stages["refit"] else {"enabled": False})
    nodes = {p: {"coords": SR, "walked": p, "nuisance": tuple(q for q in SR if q != p),
                 "nodes": [[th[i] * f, ll - d, [z[k] + (math.log(f) if k == i else 0.0) for k in range(4)]]
                           for f, d in ((0.5, 1.0), (1.0, 0.0), (2.0, 1.5))]} for i, p in enumerate(SR)}
    return {"theta": th, "loglik": ll, "z_hat": z, "loglik_program": "scipy", "archive_points": 120,
            "archive_best": {"z": z, "ll": ll + gap, "program": "f", "row": 7},
            "self_consistency": {"gap_nats": gap, "ll_best": ll + gap, "stale": "none" if gap <= 0.01 else "minor",
                                 "n_points": 120},
            "stages": {"switches": dict(config.stages), "refit": refit}, "profiles": nodes}


class _Seen(list):
    """The configurations the fake walker ran; `.leverage`: the `leverage` flags fit_v033 was passed."""


def _engine_calling_the_walker(monkeypatch, *, ignore_config=False, **res_kw):
    """profile_engine.fit_v033 replaced by a fake that, like the real one, runs the `config` it is passed (v0.3.3's by
    default) through `walker.fit` (itself a fake returning `_walk_res`); `ignore_config` plants an engine that runs
    v0.3.3's configuration whatever it is asked."""
    from sraging.calibrators import profile_engine
    from sraging.inference import walker
    seen, seen_leverage = _Seen(), []
    monkeypatch.setattr(walker, "fit", lambda pmap, config, **k: seen.append(config) or _walk_res(config, **res_kw))

    def fit_v033(cohort, *, config=None, leverage=True):
        seen_leverage.append(leverage)
        cfg = walker.v033_configuration() if ignore_config or config is None else config
        walker.fit(None, cfg, levels=(0.95,), kappa_max=300.0)
        return _fr()
    monkeypatch.setattr(profile_engine, "fit_v033", fit_v033)
    seen.leverage = seen_leverage
    return seen


def test_the_derived_configurations_change_only_what_they_name():
    from sraging.inference import walker
    base = walker.v033_configuration().summary()
    pc1, v1 = G.pc1_configuration().summary(), G.g2_v1_configuration().summary()
    assert pc1["stages"] == {**base["stages"], "refit": True} and pc1["numerics"] == "v033"
    assert v1["numerics"] == "v1" and v1["stages"] == base["stages"]
    for s in (pc1, v1):
        assert {k: v for k, v in s.items() if k not in ("name", "stages", "numerics")} == \
               {k: v for k, v in base.items() if k not in ("name", "stages", "numerics")}
    assert pc1["name"] != base["name"] != v1["name"]
    assert walker.v033_configuration().summary() == base                       # nothing shared was changed


def test_captured_walks_keeps_the_walkers_result_and_puts_the_walker_back(monkeypatch):
    from sraging.inference import walker
    cfg = walker.v033_configuration()
    fake = lambda pmap, config, **k: {"ok": config.name}                     # noqa: E731
    monkeypatch.setattr(walker, "fit", fake)
    with G.captured_walks() as got:
        assert walker.fit(None, cfg) == {"ok": "v033"}
    assert walker.fit is fake and got == [{"config": cfg, "res": {"ok": "v033"}}]


def test_fit_configured_runs_the_named_configuration_through_fit_v033(monkeypatch):
    seen = _engine_calling_the_walker(monkeypatch)
    fr, walk = G.fit_configured(object(), G.g2_v1_configuration())
    assert fr.status == "ok" and seen[0].numerics == "v1" and walk["config"].numerics == "v1"
    assert walk["res"]["self_consistency"]["gap_nats"] == 0.004
    assert seen.leverage == [False]                         # passed explicitly: no module attribute swapped


def test_fit_configured_refuses_an_engine_that_ran_another_configuration(monkeypatch):
    _engine_calling_the_walker(monkeypatch, ignore_config=True)
    with pytest.raises(RuntimeError, match="v033@v1"):
        G.fit_configured(object(), G.g2_v1_configuration())


def test_refit_summary_reads_fired_rounds_stop_gain_and_the_point_before():
    cfg = G.pc1_configuration()
    s = G.refit_summary(_walk_res(cfg, fired=True)["stages"]["refit"])
    assert s["fired"] and s["n_rounds"] == 1 and s["n_refit"] == 1 and s["stop"] == "converged"
    assert s["gain_nats"] == pytest.approx(4.75) and s["theta_before"]["eta"] == 2e-3
    assert "starts" not in s["rounds"][0]
    off = G.refit_summary(_walk_res(cfg)["stages"]["refit"])
    assert not off["fired"] and off["n_rounds"] == 0 and off["gain_nats"] == 0.0 and off["stop"] == "no_signature"
    assert G.refit_summary({"enabled": False}) == {"enabled": False, "fired": False}


def test_walk_record_keeps_the_gap_the_point_and_the_nodes_exactly():
    from sraging.inference import walker
    res = _walk_res(walker.v033_configuration(), gap=0.02)
    w = json.loads(json.dumps(G.walk_record({"config": walker.v033_configuration(), "res": res})))
    assert w["gap_nats"] == 0.02 and w["stale"] == "minor" and w["configuration"]["numerics"] == "v033"
    assert w["z_hat"] == res["z_hat"] and w["loglik"] == res["loglik"]
    assert w["nodes"]["kappa"] == res["profiles"]["kappa"]["nodes"]
    assert "nodes" not in G.walk_record({"config": walker.v033_configuration(), "res": res}, nodes=False)
    assert G.walk_record(None) is None


def test_a_shipped_cohort_is_read_by_its_librarys_digest_and_read_as_exact_times_when_asked(tmp_path):
    import numpy as np
    ages, ev = np.array([1.0, 2.0, 3.0, 5.0]), np.array([1, 0, 1, 1])
    (tmp_path / "v6" / "cohorts").mkdir(parents=True)
    np.savez(tmp_path / "v6" / "cohorts" / "x.npz", ages=ages, events=ev)
    d = G.v6_cohort_digest()(ages, ev)
    entry = {"cohort_id": "x", "library": "v6", "digest": d, "delta": 1.0, "window": None,
             "npz": "v6/cohorts/x.npz"}
    c = G.shipped_cohort("x", entry, str(tmp_path))
    assert c.n == 4 and c.delta == 1.0 and not c.continuous and c.name == "x"
    e = G.shipped_cohort("x__exact", {**entry, "exact": True}, str(tmp_path))
    assert e.delta is None and e.continuous and e.name == "x__exact"
    with pytest.raises(ValueError, match="digest"):
        G.shipped_cohort("x", {**entry, "digest": "0" * 64}, str(tmp_path))
    with pytest.raises(ValueError, match="window"):
        G.shipped_cohort("x", {**entry, "window": [1.0, 4.0]}, str(tmp_path))
    with pytest.raises(ValueError, match="library"):
        G.shipped_cohort("x", {**entry, "library": "v5"}, str(tmp_path))
    assert G.v6_cohort_digest()(ages, ev) == G.v1_cohort_digest()(ages, ev)    # the tester's one function


def _no_cohort(monkeypatch):
    import types
    monkeypatch.setattr(G, "shipped_cohort", lambda key, entry, data: types.SimpleNamespace(name=key))


def test_the_pc1_row_records_the_refit_its_rounds_its_gain_and_both_points(monkeypatch):
    _no_cohort(monkeypatch)
    seen = _engine_calling_the_walker(monkeypatch, fired=True)
    row = G.pc1_row("pure-real-Denmark_M_1900_hetro-c2-s0", {"library": "v6"}, head="h" * 40, data_dir="/d")
    assert row["status"] == "ok" and row["cell"] == "pc1" and seen[0].stages["refit"] is True
    assert row["configuration"]["stages"]["refit"] is True and row["configuration"]["numerics"] == "v033"
    assert row["refit"]["fired"] and row["refit"]["n_rounds"] == 1 and row["refit"]["gain_nats"] == pytest.approx(4.75)
    assert row["theta_before"]["eta"] == 2e-3 and row["theta_after"]["eta"] == 1e-3
    assert row["fit_cpu_s"] >= 0 and row["element_cpu_s"] > 0 and row["host"] and "cpu_model" in row


def test_the_pc1_row_of_a_failed_fit_is_an_error_row(monkeypatch):
    _no_cohort(monkeypatch)
    from sraging.calibrators import profile_engine
    monkeypatch.setattr(profile_engine, "fit_v033", lambda c, **k: _fr(status="error:ValueError",
                                                                  diagnostics={"exception": "planted"}))
    row = G.pc1_row("x", {}, head="h", data_dir="/d")
    assert row["status"] == "error" and "planted" in row["error"]


def test_the_g2a_row_is_the_v1_arm_with_its_gap(monkeypatch):
    _no_cohort(monkeypatch)
    seen = _engine_calling_the_walker(monkeypatch, gap=0.003)
    row = G.g2a_row("pure-k0.01-p00-c0-s0", {"role": "quick"}, head="h", data_dir="/d")
    assert row["status"] == "ok" and row["cell"] == "g2a" and seen[0].numerics == "v1"
    assert row["side"] == json.loads(json.dumps(G.g1_side(_fr())))
    assert row["walk"]["gap_nats"] == 0.003 and row["walk"]["configuration"]["numerics"] == "v1"
    assert "nodes" not in row["walk"] and row["fit_cpu_s"] >= 0


def test_the_g2b_row_holds_both_numerics_in_one_process(monkeypatch):
    _no_cohort(monkeypatch)
    seen = _engine_calling_the_walker(monkeypatch)
    row = G.g2b_row("x__exact", {"cohort_id": "x", "exact": True}, head="h", data_dir="/d")
    assert row["status"] == "ok" and [c.numerics for c in seen] == ["v033", "v1"]
    assert {a: row["arms"][a]["walk"]["configuration"]["numerics"] for a in ("v033", "v1")} == {"v033": "v033",
                                                                                               "v1": "v1"}
    assert set(row["arms"]["v1"]) >= {"side", "walk", "cpu_s"}


def test_the_g1_row_keeps_the_engine_sides_walk_nodes_and_gap(monkeypatch):
    import types
    from sraging.calibrators import profile_v033
    monkeypatch.setattr(G, "g1_cohort", lambda cid, entry, data: types.SimpleNamespace(name=cid))
    monkeypatch.setattr(profile_v033, "fit", lambda c: _fr())
    _engine_calling_the_walker(monkeypatch, gap=0.002)
    row = G.g1_row("a", {"role": "quick"}, head="h", data_dir="/d")
    assert row["status"] == "ok" and row["equal"]
    w = row["engine_walk"]
    assert w["gap_nats"] == 0.002 and w["configuration"]["numerics"] == "v033" and len(w["nodes"]["eta"]) == 3


def test_the_element_runs_each_mode_and_writes_one_row(monkeypatch, tmp_path):
    panel = {"head": "h" * 40, "cohorts": {"a": {"library": "v6"}}}
    (tmp_path / "panel.json").write_text(json.dumps(panel))
    (tmp_path / "wave.txt").write_text("a\n")
    for mode in ("pc1", "g2a", "g2b", "g3"):
        monkeypatch.setattr(G, f"{mode}_row", lambda cid, entry, head, data_dir, m=mode: {
            "cohort_id": cid, "status": "ok", "mode": m, "head": head, "element_cpu_s": 1.0})
        out = tmp_path / mode
        G.element_main([mode, "--panel", str(tmp_path / "panel.json"), "--wave", str(tmp_path / "wave.txt"),
                        "--index", "1", "--data", str(tmp_path), "--out", str(out)])
        assert json.load(open(out / "a.json"))["mode"] == mode and os.listdir(out) == ["a.json"]
    assert G.MODES == ("g1", "pc1", "pc2", "g2a", "g2b", "g3")


def test_the_pc2_row_reads_the_shipped_csv_and_keeps_the_leverage_block(monkeypatch, tmp_path):
    import types
    from sraging.calibrators import profile_engine
    csv = os.path.join(G.REPO, "tests", "data", "itp_plus_age0.csv")
    (tmp_path / "itp_plus_age0.csv").write_text(open(csv).read())
    seen = []
    lev = {"label": "flag", "reason": None, "R": 9.0, "delta_total": 2.5, "delta_nats": 2.5, "cost": {"cpu_s": 3.0},
           "dropped": {"row": 1, "age": 0.0, "event": 1}}
    monkeypatch.setattr(profile_engine, "fit", lambda c: seen.append(c) or types.SimpleNamespace(
        status="ok", diagnostics={"leverage": lev}))
    row = G.pc2_row("itp_plus_age0", {"role": "pc2"}, head="h" * 40, data_dir=str(tmp_path))
    c = seen[0]
    assert c.delta == 1.0 and c.time_unit == "days" and 0.0 in list(c.ages)
    assert row["status"] == "ok" and row["cell"] == "pc2" and row["label"] == "flag" and row["dropped_age"] == 0.0
    assert row["R"] == 9.0 and row["delta_nats"] == 2.5 and row["fit_status"] == "ok" and row["fit_cpu_s"] >= 0.0
    assert row["host"] and "cpu_model" in row and row["element_cpu_s"] >= 0.0
    monkeypatch.setattr(profile_engine, "fit", lambda c: (_ for _ in ()).throw(ValueError("boom")))
    assert G.pc2_row("itp_plus_age0", {}, head="h", data_dir=str(tmp_path))["status"] == "error"


# ------------------------------------------------------------------------------------- spec 006b T038: the G3 element
# `element g3`: one medium-pure v6 cohort, its arrays checked against the pinned manifest's checksum (as PC1's), fitted
# with profile_engine's J configuration (`profile_engine.fit`), plus ll at the truth on the J configuration's own
# objective (`ll_at_truth`). One row per element (data-model "Gate rows", G3). Fakes only: no fit runs here.
G3_ENTRY = {"cohort_id": "pure-k0.01-p14-c0-s1", "library": "v6", "digest": "d" * 64, "delta": 1.0, "window": None,
            "n": 1000, "cluster_key": "k0.01|b1|e1", "arm": "pure", "group": "main", "rho_eta": 2.0, "rho_beta": 3.0,
            "rho_eps": 0.5, "kappa": 0.01, "L_phys": 100.0, "code_digest": "c" * 64, "phase": "pilot", "dev": False,
            "j": {"cpu_s": 412.0, "N": 900, "best_point_loglik": -100.2,
                  "claims": {"eta": {"shape": "closed", "lower": 1e-4, "upper": 3e-3, "point": 6e-4}}}}


def _j_fr(*, status="ok", ll=-100.25, label="flag", recentred=True, widened=("eta",)):
    """profile_engine.fit's FitResult in the J configuration, cut to what the G3 element reads."""
    th = {"eta": 6e-4, "beta": 0.18, "epsilon": 0.0017, "kappa": 12.5}
    z = [math.log(th[p]) for p in SR]
    claims = (Claim("eta", "closed", 1.25e-4, 3.5e-3, 6e-4, 0.95, 1, "two-sided", label_info={"kind": "widened"},
                    widening={"lower_moved_dex": 0.0, "upper_moved_dex": 0.02, "claims_profile": {"shape": "closed"}}),
              Claim("beta", "upper_bound", None, 192.5, 0.18, 0.95, 1, "upper"),
              Claim("epsilon", "closed", 3.8e-05, 0.0162, 0.0017, 0.95, 1, "two-sided"),
              Claim("kappa", "none", None, None, None, 0.95, 1, "not determined"))
    rec = {"enabled": True, "threshold_nats": 0.01, "moved": recentred, "gap_before": 0.12 if recentred else 1e-4,
           "z_before": z, "z_after": z, "ll_before": ll - (0.12 if recentred else 0.0), "ll_after": ll,
           "best": {"z": z, "ll": ll, "program": "vg", "row": 3}, "polish": None, "polish_gain": None, "gap_after": 0.0}
    diag = {"estimate": {"params": list(SR), "theta_z": z, "theta_hat": th, "loglik": ll, "loglik_program": "f",
                         "best_point": {"loglik": ll, "z": z, "theta": th, "program": "vg", "archive_row": 3},
                         "gap_nats": 0.0, "class": "none", "recentring": rec},
            "refit": {"enabled": True, "fired": False, "n_refit": 0, "stop": "no_signature"},
            "inner_polish": {"enabled": True, "n_solves": 30, "n_improved": 2},
            "bracket_bisect": {"enabled": True, "n_nodes": 3},
            "widening": {"enabled": True, "n_changed": len(widened)},
            "leverage": {"label": label, "reason": None, "R": 9.0, "delta_total": 2.5, "delta_nats": 2.5,
                         "dropped": {"row": 1, "age": 0.0, "event": 1}, "cost": {"cpu_s": 40.0, "share_of_fit": 0.1}},
            "kappa_ends": {"kappa_lo": 0.5, "kappa_hi": 300.0, "box_limited_lo": False, "box_limited_hi": True},
            "solver": {"N": 900}}
    mech = {"refit": {"fired": False, "rounds": 0}, "recentred": recentred, "inner_polish_improved": 2,
            "bisect_nodes": 3, "N": 900, "n_fallback": 0, "widened": list(widened)}
    return FitResult(status=status, cohort={"name": "x", "n": 1000}, theta_hat=SRParams(**th), theta_labels={},
                     claims=claims, loglik=ll, warnings=(), checks=(), diagnostics=diag,
                     timing={"wall_s": 410.0, "cpu_s": 400.0}, provenance={}, mechanisms=mech, gap_nats=0.0,
                     archive_points=1200)


def _fake_truth(seen=None, ll=-101.0):
    def ll_at_truth(cohort, th):
        if seen is not None:
            seen.append(dict(th))
        return {"loglik": ll, "program": "f", "in_box": True, "theta": dict(th),
                "z": [math.log(th[p]) for p in SR], "cpu_s": 2.0}
    return ll_at_truth


def _g3_fakes(monkeypatch, fr=None, truth_ll=-101.0):
    from sraging.calibrators import profile_engine
    seen = {"fit": [], "truth": []}
    _no_cohort(monkeypatch)
    monkeypatch.setattr(profile_engine, "fit", lambda c: seen["fit"].append(c) or (fr or _j_fr()))
    monkeypatch.setattr(G, "ll_at_truth", _fake_truth(seen["truth"], truth_ll))
    return seen


def test_the_truth_is_the_v6_manifests_rho_over_l():
    t = G.truth_theta(G3_ENTRY)
    assert t == {"eta": 2.0 / 100.0 / 100.0, "beta": 3.0 / 100.0, "epsilon": 0.5 / 100.0, "kappa": 0.01}


def test_the_g3_row_holds_claims_point_both_lls_recentring_stages_leverage_and_cpu(monkeypatch):
    seen = _g3_fakes(monkeypatch)
    row = G.g3_row(G3_ENTRY["cohort_id"], G3_ENTRY, head="h" * 40, data_dir="/d")
    assert row["status"] == "ok" and row["cell"] == "g3" and row["fit_status"] == "ok" and row["phase"] == "pilot"
    assert row["code_digest"] == "c" * 64 and row["dev"] is False and row["head"] == "h" * 40
    assert row["cluster_key"] == G3_ENTRY["cluster_key"] and row["n"] == 1000 and row["j_stored"] == G3_ENTRY["j"]
    assert seen["truth"] == [G.truth_theta(G3_ENTRY)] and row["truth"] == G.truth_theta(G3_ENTRY)
    assert set(row["claims"]) == set(SR)
    eta = row["claims"]["eta"]
    assert (eta["shape"], eta["lower"], eta["upper"], eta["point"]) == ("closed", 1.25e-4, 3.5e-3, 6e-4)
    assert eta["label"] == "two-sided" and eta["widening"]["upper_moved_dex"] == 0.02
    assert row["claims"]["beta"]["lower"] is None and row["claims"]["kappa"]["shape"] == "none"
    assert row["theta_hat"] == {"eta": 6e-4, "beta": 0.18, "epsilon": 0.0017, "kappa": 12.5}
    assert row["ll_hat"] == -100.25 and row["ll_hat_program"] == "f" and row["ll_truth"]["loglik"] == -101.0
    assert row["recentring"]["moved"] is True and row["estimate"]["best_point"]["loglik"] == -100.25
    assert row["stages"] == {"bisect": 3, "inner_polish": 2, "widen": 1, "refit_fired": False, "refit_rounds": 0,
                             "recentred": True}
    assert row["N"] == 900 and row["kappa_ends"]["box_limited_hi"] is True
    assert row["leverage"]["label"] == "flag" and row["leverage"]["flag"] is True and row["leverage_cpu_s"] == 40.0
    assert row["fit_cpu_s"] == 400.0 and row["ll_truth_cpu_s"] >= 0.0 and row["fit_call_cpu_s"] >= 0.0
    assert row["element_cpu_s"] > 0 and row["host"] and "cpu_model" in row and "sraging_from_deploy" in row
    assert G.g3_row_missing(row) == []
    assert json.loads(json.dumps(row)) == row                                    # plain JSON, one file per element


def test_a_g3_row_with_a_failed_fit_records_the_status_and_is_not_complete(monkeypatch):
    bad = FitResult(status="error:ValueError", cohort={}, theta_hat=None, theta_labels={}, claims=(),
                    loglik=float("nan"), warnings=(), checks=(), diagnostics={"exception": "planted"},
                    timing={"cpu_s": 3.0}, provenance={})
    _g3_fakes(monkeypatch, fr=bad)
    row = G.g3_row("x", G3_ENTRY, head="h", data_dir="/d")
    assert row["status"] == "ok" and row["fit_status"] == "error:ValueError" and "planted" in row["fit_error"]
    assert "claims" in G.g3_row_missing(row) and "fit_status" in G.g3_row_missing(row)
    _g3_fakes(monkeypatch, fr=_j_fr(label="not_assessed"))
    assert G.g3_row("x", G3_ENTRY, head="h", data_dir="/d")["leverage"]["flag"] is False


def test_a_g3_element_that_crashes_is_an_error_row(monkeypatch):
    def boom(key, entry, data):
        raise ValueError("x: the arrays' digest 0000 is not library v6's dddd")
    monkeypatch.setattr(G, "shipped_cohort", boom)
    row = G.g3_row("x", G3_ENTRY, head="h", data_dir="/d")
    assert row["status"] == "error" and "digest" in row["error"] and row["element_cpu_s"] > 0
    assert G.g3_row_missing(row) == ["status"]


def test_the_g3_element_reads_the_v6_arrays_by_the_manifests_checksum(monkeypatch, tmp_path):
    import numpy as np
    from sraging.calibrators import profile_engine
    ages, ev = np.array([1.0, 2.0, 3.0, 5.0]), np.array([1, 0, 1, 1])
    (tmp_path / "cohorts").mkdir()
    np.savez(tmp_path / "cohorts" / "x.npz", ages=ages, events=ev)
    fits = []
    monkeypatch.setattr(profile_engine, "fit", lambda c: fits.append(c) or _j_fr())
    monkeypatch.setattr(G, "ll_at_truth", _fake_truth())
    entry = {**G3_ENTRY, "cohort_id": "x", "digest": G.v6_cohort_digest()(ages, ev)}
    assert G.g3_row("x", entry, head="h", data_dir=str(tmp_path))["status"] == "ok"
    assert fits[-1].n == 4 and fits[-1].delta == 1.0
    bad = G.g3_row("x", {**entry, "digest": "0" * 64}, head="h", data_dir=str(tmp_path))
    assert bad["status"] == "error" and "digest" in bad["error"] and len(fits) == 1


def test_ll_at_truth_is_the_j_configurations_value_program_at_the_truths_exact_z(monkeypatch):
    from sraging.calibrators import profile_engine as PE
    from sraging.inference import objective
    from sraging.inference.coords import ParameterMap
    made = []

    class Obj:
        names = SR

        def __init__(self, cohort, *, numerics, grid, box, exceptions="swallow", trace=False):
            made.append({"cohort": cohort, "numerics": numerics, "grid": grid, "box": box, "exceptions": exceptions})

        def nll(self, z):
            made[-1]["z"] = [float(x) for x in z]
            return 123.5

        def nll_grad(self, z):
            return 124.0, None
    monkeypatch.setattr(objective, "CohortObjective", Obj)
    c = _tiny()
    th = {"eta": 2e-4, "beta": 0.03, "epsilon": 0.005, "kappa": 0.01}
    out = G.ll_at_truth(c, th)
    m = made[0]
    assert m["cohort"] is c and m["numerics"] == PE.J_CONFIGURATION.numerics == "v1"
    assert m["grid"] is PE.J_CONFIGURATION.grid and m["exceptions"] == PE.J_CONFIGURATION.exceptions
    assert m["box"] == {q.name: q.box for q in ParameterMap.identity(c).coords}
    assert m["z"] == [math.log(th[p]) for p in SR]                              # the truth's exact z, no rounding
    assert out["loglik"] == -123.5 and out["program"] == "f" and out["in_box"] is True and out["theta"] == th
    assert out["configuration"]["numerics"] == "v1" and out["cpu_s"] >= 0.0
    assert G.ll_at_truth(c, {**th, "kappa": 1e4})["in_box"] is False             # recorded, still evaluated
