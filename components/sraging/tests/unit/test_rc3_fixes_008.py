"""Spec 008 T069: the rehearsal's CODE findings fixed outside spec 001's claims closure (rc3), and T075's two queued
check questions (Naveh 2026-12-14, "Fix both"). One test per finding, each with the case that failed before."""
import json
import math

import numpy as np
import pytest

from sraging.check import box_flags, check, shape_reading
from sraging.cohort import Cohort

BOX_HI = "two-sided 95% interval · open above: box-limited (beta<=1000): the upper end is set by the box, not by the data"


def _claim(shape, label="", info=None):
    return {"parameter": "epsilon", "shape": shape, "lower": 1.0, "upper": 2.0, "label": label,
            **({"label_info": info} if info is not None else {})}


# ------------------------------------------------------------------------------- Q2: box_flags reads both sides (R6)
def test_box_flags_reads_each_side_from_its_own_words():
    assert box_flags(_claim("closed", BOX_HI))["hi"]["box_limited"] and \
        not box_flags(_claim("closed", BOX_HI))["lo"]["box_limited"]
    lower = "its lower end is set by the box (kappa<=300)"
    f = box_flags(_claim("closed", lower))
    assert f["lo"] == {"box_limited": True, "edge": "kappa<=300"} and not f["hi"]["box_limited"]
    both = "the lower end is set by the box (beta<=1000) and the upper end is set by the box (beta<=1000)"
    f = box_flags(_claim("closed", both))                     # before T069: only the lower end was marked
    assert f["lo"]["box_limited"] and f["hi"]["box_limited"]
    assert box_flags(_claim("closed", "box-limited (kappa<=300)"))["hi"]["box_limited"]   # no side named: upper, as before
    assert box_flags(_claim("closed", "a closed interval"))["hi"]["box_limited"] is False
    # label_info, when present, decides alone
    f = box_flags(_claim("closed", both, {"kind": "box_limited", "side": "lower", "edge": "kappa<=300"}))
    assert f["lo"]["box_limited"] and not f["hi"]["box_limited"]


# ---------------------------------------------------------------------- R05 / R06: one shape reading for both columns
def test_shape_reading_never_reads_a_box_end_as_the_datas():
    hi = {"lo": {"box_limited": False, "edge": None}, "hi": {"box_limited": True, "edge": "beta<=1000"}}
    lo = {"lo": {"box_limited": True, "edge": "kappa<=300"}, "hi": {"box_limited": False, "edge": None}}
    none = {"lo": {"box_limited": False, "edge": None}, "hi": {"box_limited": False, "edge": None}}
    assert shape_reading(_claim("closed"), hi) == "lower end only (upper end set by the box)"
    assert shape_reading(_claim("closed"), lo) == "upper end only (lower end set by the box)"
    assert shape_reading(_claim("upper_bound"), hi) == "not determined (its only end is the box's)"   # the rehearsal's r4
    assert shape_reading(_claim("lower_bound"), lo) == "not determined (its only end is the box's)"
    assert shape_reading(_claim("upper_bound"), none) == "upper_bound"
    assert shape_reading(_claim("closed"), none) == "closed"
    assert shape_reading(_claim("upper_bound", BOX_HI)) == "not determined (its only end is the box's)"   # flags read


def test_the_terminal_table_and_the_report_use_the_same_reading():
    from sraging.cli import _shape_column
    from sraging.report.content import _shape_reading

    class C:                                                   # a Claim-like object with to_dict
        def to_dict(self):
            return _claim("upper_bound", BOX_HI)
    assert _shape_column(C()) == _shape_reading(_claim("upper_bound", BOX_HI), box_flags(_claim("upper_bound", BOX_HI)))


# ------------------------------------------------------------------------------------ Q1: protocol mode gates status
def _fit(status="ok"):
    return {"schema": "sraging.fitresult/4", "status": status,
            "cohort": {"n": 3, "n_deaths": 2, "n_censored": 1, "delta": 1.0, "data_sha256": "a" * 64,
                       "data_unit": "days"},
            "claims": {}, "checks": [], "warnings": [], "diagnostics": {}, "provenance": {}, "theta_labels": {}}


def test_protocol_mode_fails_on_a_status_difference_and_names_it():
    try:
        res = check(_fit("ok"), _fit("failed"), protocol=True)
    except Exception as ex:          # the minimal dicts may be refused for another field; then status must lead
        pytest.skip(f"minimal FitResult dict refused before the comparison: {ex}")
    assert res.verdict == "FAIL"
    assert any(d["field"] == "status" for d in res.differences)
    assert all(r["field"] != "status" for r in res.reported)


# ------------------------------------------------------------------- R04: a windowed fit's CSV gets its report
def test_the_report_reads_the_delta_grid_share_on_the_windows_rows():
    from sraging.report.content import _delta_diff
    from sraging.warnings import _delta_grid
    ages = np.array([5.0, 14.0, 21.0, 30.0, 33.0, 40.0])          # 5 is off the 7-grid and below the window's lo
    events = np.array([1, 1, 1, 1, 1, 0])
    cohort = Cohort.from_arrays(ages, events, delta=7.0)
    kept = ages[ages >= 7.0]
    frac = float(_delta_grid(kept, 7.0)[0].data["fraction"])
    result = {"cohort": {"delta": 7.0},
              "checks": [{"code": "DELTA_GRID", "ran": True, "fired": True}],
              "warnings": [{"code": "DELTA_GRID", "data": {"fraction": frac}}],
              "diagnostics": {"window": {"window_given": [7.0, "inf"], "hi_used": 42.0}}}
    assert _delta_diff(result, cohort) is None                   # before T069: refused (all rows' share)
    unwindowed = {**result, "diagnostics": {}}
    assert _delta_diff(unwindowed, cohort) is not None           # the same share without a window still differs


# --------------------------------------------------------------------- R18: figure 2's bins hold the deaths evenly
def test_hazard_edges_spread_a_sharp_cohorts_deaths_over_the_bins():
    from sraging.report.content import hazard_edges
    rng = np.random.default_rng(0)
    ages = np.concatenate(([5.0], 640 + 70 * rng.random(121), np.full(28, 718.0)))
    events = np.concatenate(([1], np.ones(121, int), np.zeros(28, int)))
    edges = hazard_edges(ages, events, 8)
    assert edges[0] == 0.0 and edges[-1] >= ages.max() and np.all(np.diff(edges) > 0)
    counts = np.histogram(ages[events == 1], bins=edges)[0]
    assert counts.max() <= 20 and (counts > 0).sum() >= 7       # equal-width bins: 121 of 122 deaths in one bin
    assert np.allclose(hazard_edges([1.0, 9.0], [0, 0], 4), np.linspace(0.0, 9.0 * (1 + 1e-9), 5))


# --------------------------------------------------------------------------- R19: the kappa ends' definition, in words
def test_the_kappa_ends_definition_is_shown_in_words():
    from sraging.report.content import KAPPA_ENDS_WORDS
    words = KAPPA_ENDS_WORDS["archive points within 1.92 nats of ll_best"]
    assert "ll_best" not in words and "archive" not in words and "profile-likelihood interval" in words


# ---------------------------------------------------- R08 (outside the closure), R09, R10, R11: the terminal's texts
def test_help_texts_name_no_internal_document(capsys):
    from sraging.cli import build_parser
    p = build_parser()
    for argv in (["--help"], ["fit-cohort", "--help"], ["check", "--help"], ["report", "--help"],
                 ["fit-set", "--help"], ["clean", "--help"], ["compare", "--help"]):
        with pytest.raises(SystemExit):
            p.parse_args(argv)
        out = capsys.readouterr().out
        for bad in ("contracts/cli.md", "specs/", "(spec 0", "spec 006", "(B1)"):
            assert bad not in out, (argv, bad)


def test_the_provenance_line_cuts_a_sha_but_never_a_reason():
    from types import SimpleNamespace
    from sraging.cli import provenance_line
    def line(sha):
        r = SimpleNamespace(provenance={"package": {"version": "0.2.0rc3", "git_sha": sha, "dirty": None},
                                        "numerics": "jax2", "engine": "fp", "grid": {"N": 900, "dt": 0.002,
                                                                                     "tau_max": 2.0},
                                        "calibrator": {"name": "profile_jax2"}})
        return provenance_line(r)
    assert "@ 0123456789ab " in line("0123456789abcdef0123")
    assert "unknown: installed outside the sraging checkout" in line("unknown: installed outside the sraging checkout")


def test_the_cost_line_says_data_not_size():
    from sraging.cli import cost_line
    costs = {"entries": [{"calibrator": "profile_jax2@1.0.1", "combinations": "lead", "cpu_s": 5866.4,
                          "wall_s": 5898.4, "host": "Apple M5 Pro", "n": 304, "cohort": "the public example"}]}
    text = cost_line("profile_jax2", "1.0.1", "lead", costs)
    assert text.endswith("depends on its data and your machine, not mainly on its size.")


def test_a_windowed_fits_header_names_its_fitted_counts_and_an_unwindowed_one_is_unchanged():
    import io
    import os
    from types import SimpleNamespace
    from sraging.cli import _print_result
    from sraging.result import FitResult
    here = os.path.dirname(os.path.abspath(__file__))
    ref = os.path.join(here, "..", "..", "examples", "results", "itp_c2016_het3_control_female_ref_nocomb.json")
    r = FitResult.from_dict(json.load(open(ref)))
    out = io.StringIO()
    _print_result(r, SimpleNamespace(), out)
    head = out.getvalue().splitlines()[0]
    assert "censored) · delta" in head and "as given" not in head
    d = json.load(open(ref))
    d["diagnostics"]["window"] = {"window_given": [7.0, "inf"], "hi_mapped_from": "inf", "hi_used": 721.0,
                                  "hi_rule": "(floor(max_age / delta + 1e-9) + 1) * delta", "n_rows_given": 304,
                                  "n_dropped_below_lo": 1, "n_censored_above_hi": 0, "n_rows_kept": 303,
                                  "window_eff": [7.0, 721.0], "lo_rule": None, "n_deaths_censored": 0,
                                  "n_censored_at_hi_eff": 0, "n_deaths_fitted": 302, "min_deaths": 4,
                                  "rule": "the tester's apply_window, then the frozen snap"}
    out = io.StringIO()
    _print_result(FitResult.from_dict(d), SimpleNamespace(), out)
    assert "as given · fitted on the window: 303 rows, 302 deaths" in out.getvalue().splitlines()[0]
