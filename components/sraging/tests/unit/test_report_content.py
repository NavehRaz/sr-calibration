"""The report's content: every displayed number with its value, text and source (spec 008 US2; FR-004, FR-005, FR-007;
contracts/report.md; data-model "Numbers file"; research R6; tasks T022).

Fit-free: the stored results and their CSVs are read, and `fit_cohort` is patched to raise. The comparison is the
synthetic fixture tests/data/comparison_fixture_008.json (007's stored comparison is held back from the release); the
tests write CSVs whose counts match its design (n 300 with 5 censored; n 156 with 14 censored).
"""
import copy
import hashlib
import json
import math
import os

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
STORED_V033 = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female.json")
CSV = os.path.join(REPO, "examples", "data", "itp_c2016_het3_control_female.csv")
G3_ROW = os.path.join(REPO, "tests", "acceptance", "results", "gate_006b", "g3", "pure-k0.0316-p01-c1-s1.json")
#: [T-ENGINE-LABELINFO]'s stored row, pinned (FR-005; the same pin as tests/unit/test_check.py)
G3_ROW_SHA256 = "00dbea35cc80a8221e0f6c631f2f89d5f9646980d7ebe470674a2ea94040b6c3"
E2E_ROW = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)
#: profile_jax2's box (tests/unit/test_kappa_ends.py), for a stand-in J result that carries its kappa ends
BOX = {"eta": (1e-12, 1e3), "beta": (1e-12, 1e3), "epsilon": (1e-12, 1e3), "kappa": (0.001, 300.0)}
CREATED = "2026-12-09T12:00:00Z"
RIDGE = "representative point on a ridge, not an estimate"
KAPPA_MARKER = "κ ends not available: this result was written before spec 006; refit with a 1.0.1+ calibrator"
LEVERAGE_MARKER = "leverage not run"
COMBINATIONS_MARKER = "combinations not run: the data-determined removal quantity r̄/η is not reported"


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.fixture(autouse=True)
def never_fits(monkeypatch):
    """The report never refits: any fit raises."""
    import sraging
    import sraging.cli

    def boom(*a, **k):
        raise AssertionError("the report called a fit")
    monkeypatch.setattr(sraging, "fit_cohort", boom)
    monkeypatch.setattr(sraging.cli, "_fit", boom)


def load(path):
    with open(path) as fh:
        return json.load(fh)


def dump(tmp_path, d, name="result.json"):
    p = tmp_path / name
    with open(p, "w") as fh:
        json.dump(d, fh, indent=1, allow_nan=True)
    return str(p)


def build(result_path, csvs, created_at=CREATED):
    from sraging.report import content as C
    return C.build(C.prepare(result_path, list(csvs)), created_at=created_at, report_sraging="0.0.0-test")


def with_kappa_ends(d):
    from sraging.calibrators.profile_jax2 import kappa_ends_jax2
    d = copy.deepcopy(d)
    d["diagnostics"]["kappa_ends"] = kappa_ends_jax2(d["diagnostics"], BOX)
    return d


def cmp_result():
    return load(E2E_ROW)["result"]


def write_cmp_csvs(tmp_path, n_c=300, cens_c=5, n_a=156, cens_a=14):
    """Two CSVs whose counts match the stored comparison's design (whole days, δ = 1)."""
    rng = np.random.default_rng(2009)
    out = []
    for name, n, cens, mu in (("control.csv", n_c, cens_c, 880.0), ("arm.csv", n_a, cens_a, 990.0)):
        ages = np.clip(np.round(rng.normal(mu, 190.0, n)), 20, None)
        ev = np.ones(n, int)
        ev[np.argsort(ages)[-cens:]] = 0            # the longest-lived are censored at their age
        p = tmp_path / name
        with open(p, "w") as fh:
            fh.write("death times,events\n")
            for a, e in zip(ages, ev):
                fh.write(f"{a:.1f},{e}\n")
        out.append(str(p))
    return out


# ================================================================================ the numbers (data-model; FR-006)
def test_numbers_have_data_models_dotted_keys_each_with_value_text_and_source():
    c = build(STORED_J, [CSV])
    nums = c["numbers"]
    for key in ("cohort.n", "cohort.n_deaths", "cohort.n_censored", "cohort.delta", "claims.eta.lo",
                "claims.epsilon.lo", "claims.epsilon.hi", "claims.epsilon.point", "claims.rbar_over_eta.lo",
                "claims.rbar_over_eta.hi", "claims.eta_over_eps.lo", "loglik", "leverage.top.id",
                "leverage.top.shift"):
        assert key in nums, key
    for key, e in nums.items():
        assert set(e) == {"value", "text", "source"}, key
        assert isinstance(e["text"], str) and isinstance(e["source"], str) and e["source"], key
    d = load(STORED_J)
    assert nums["cohort.n"] == {"value": 304, "text": "304", "source": "cohort.n"}
    assert nums["cohort.n_deaths"]["value"] == 303 and nums["cohort.n_censored"]["value"] == 1
    assert nums["claims.eta.lo"]["value"] == d["claims"]["eta"]["lower"]          # the stored float, exactly
    assert nums["claims.eta.lo"]["text"] == "1.54e-5"
    assert nums["claims.epsilon.hi"]["text"] == "0.0158"
    assert nums["loglik"]["value"] == d["loglik"]
    assert nums["cohort.name"]["value"] is None                                   # a categorical: value null
    assert nums["cohort.name"]["text"] == "itp_c2016_het3_control_female.csv"
    # a box-limited end is not printed as a number: eta's upper end is set by the box
    assert "claims.eta.hi" not in nums and "claims.eta_over_eps.hi" not in nums


def test_kappa_ends_numbers_when_the_result_carries_them(tmp_path):
    d = with_kappa_ends(load(STORED_J))
    nums = build(dump(tmp_path, d), [CSV])["numbers"]
    ke = d["diagnostics"]["kappa_ends"]
    assert nums["kappa_ends.lo"]["value"] == ke["kappa_lo"] and nums["kappa_ends.lo"]["text"] == "0.001"
    assert nums["kappa_ends.hi"]["value"] == ke["kappa_hi"] and nums["kappa_ends.hi"]["text"] == "300"
    assert nums["kappa_ends.lo"]["source"] == "diagnostics.kappa_ends.kappa_lo"


# ================================================================================ wording by shape (contracts §3; R6)
def claim(shape, lower, upper, label="", info=None):
    return {"parameter": "q", "shape": shape, "lower": lower, "upper": upper, "point": None, "label": label,
            "label_info": info}


def test_wording_by_shape():
    from sraging.report.content import claim_wording
    box_up = {"kind": "box_limited", "edge": "kappa<=300", "side": "upper"}
    assert claim_wording(claim("closed", 0.0008131, 0.015787)) == "0.000813 to 0.0158"
    assert claim_wording(claim("closed", 1.5421e-5, 2.146e-4, info=box_up)) == \
        "≥ 1.54e-5 (upper end set by the box, kappa<=300)"
    low_text = "the lower end is set by the box (kappa<=300), not by the data"
    assert claim_wording(claim("closed", 0.2, 3.0, label=low_text)) == "≤ 3 (lower end set by the box, kappa<=300)"
    assert claim_wording(claim("lower_bound", 0.2, None)) == "≥ 0.2"
    assert claim_wording(claim("upper_bound", None, 14.559)) == "≤ 14.6"
    assert claim_wording(claim("none", None, None)) == "not determined by the data inside the prior box"


def test_an_unknown_shape_is_refused_by_name():
    from sraging.errors import UnsupportedOptionError
    from sraging.report.content import claim_wording
    with pytest.raises(UnsupportedOptionError, match="two_sided_union"):
        claim_wording(claim("two_sided_union", 1.0, 2.0))


def test_fr005_the_g3_rows_beta_prints_its_upper_end_open_set_by_the_box():
    from sraging.report.content import claim_wording
    assert file_sha(G3_ROW) == G3_ROW_SHA256
    beta = load(G3_ROW)["claims"]["beta"]
    assert beta["label_info"] is None and beta["shape"] == "upper_bound"          # the [T-ENGINE-LABELINFO] case
    text = claim_wording(beta)
    assert "upper end set by the box, kappa<=300" in text
    assert "≤" not in text and "14.6" not in text                                  # never a data bound


def table(c, section, head_word):
    """The rows (cell texts) of the first table in `section` whose head contains `head_word`."""
    from sraging.report.content import table_rows
    return table_rows(c, section, head_word)


def test_kappa_and_raw_beta_carry_the_ridge_text_in_place_of_a_point():
    c = build(STORED_J, [CSV])
    head, rows = table(c, "claims", "shape")
    col = head.index("value at θ̂")
    by_q = {r[0]: r for r in rows}
    assert by_q["β"][col] == RIDGE and by_q["κ"][col] == RIDGE
    assert by_q["η"][col] == "not a value to quote: open above" and by_q["ε"][col] == "0.00237"   # T063: η is open above
    assert "claims.eta.point" not in c["numbers"] and "claims.epsilon.point" in c["numbers"]
    shape = head.index("shape")
    assert by_q["η"][shape] == "lower end only (upper end set by the box)" and by_q["ε"][shape] == "closed"
    assert by_q["β"][shape] == "lower end only (upper end set by the box)" and by_q["κ"][shape] == "none"
    assert "claims.beta.point" not in c["numbers"] and "claims.kappa.point" not in c["numbers"]
    assert [r[0] for r in rows] == ["η", "ε", "β", "κ", "η/ε", "r̄/η"]      # eta, eps, beta, kappa, combinations
    interval = head.index("interval or bound (95 %)")
    assert by_q["η"][interval] == "≥ 1.54e-5 (upper end set by the box, kappa<=300)"
    assert by_q["κ"][interval] == "not determined by the data inside the prior box"
    assert by_q["r̄/η"][interval] == "630 to 1.21e3"


def test_one_time_unit_read_from_theta_hat(tmp_path):
    d = load(STORED_J)
    d["theta_hat"]["time_unit"] = "weeks"
    c = build(dump(tmp_path, d), [CSV])
    from sraging.report.content import all_text
    text = all_text(c)
    assert c["numbers"]["time_unit"]["text"] == "weeks" and c["numbers"]["time_unit"]["source"] == "theta_hat.time_unit"
    assert "weeks" in text
    assert "days" not in text and "input units" not in text      # L_SR's stored "input units" is never shown


# ================================================================================ markers (US2 scenario 3)
def markers(c):
    from sraging.report.content import marker_texts
    return marker_texts(c)


def test_markers_for_a_result_without_kappa_ends_leverage_or_combinations(tmp_path):
    j = build(STORED_J, [CSV])
    assert j["markers"] == ["kappa_ends"] and markers(j) == [KAPPA_MARKER]
    v = build(STORED_V033, [CSV])
    assert sorted(v["markers"]) == ["combinations", "kappa_ends", "leverage"]
    assert set(markers(v)) == {KAPPA_MARKER, LEVERAGE_MARKER, COMBINATIONS_MARKER}
    full = build(dump(tmp_path, with_kappa_ends(load(STORED_J))), [CSV])
    assert full["markers"] == [] and markers(full) == []
    off = load(STORED_J)
    off["combinations"] = {"on": False, "mode": None}
    for q in ("eta_over_eps", "rbar_over_eta"):
        del off["claims"][q]
    c = build(dump(tmp_path, off, "off.json"), [CSV])
    assert "combinations" in c["markers"] and COMBINATIONS_MARKER in markers(c)


def test_leverage_names_the_most_influential_animal_by_row_never_by_age():
    c = build(STORED_J, [CSV])
    from sraging.report.content import section_text
    lev = load(STORED_J)["diagnostics"]["leverage"]
    assert lev["dropped"] == {"row": 74, "age": 53.0, "event": 1}
    top = c["numbers"]["leverage.top.id"]
    assert top == {"value": 74, "text": "74", "source": "diagnostics.leverage.dropped.row"}
    assert c["numbers"]["leverage.top.shift"]["value"] == lev["R"]["all4"]
    text = section_text(c, "leverage")
    assert "row 74" in text and "flat_valley_slide" in text
    from sraging.report.content import all_text
    assert "leverage flat_valley_slide (dropping the most influential animal" in all_text(c)   # T063: the verdict's gloss
    assert "quote the intervals, not the points" in all_text(c)
    assert "53" not in text                                                    # the age is never shown
    assert all(e["value"] != 53.0 for k, e in c["numbers"].items() if k.startswith("leverage."))


# ================================================================================ the CSV check (contracts; scenario 4)
@pytest.mark.parametrize("field,value", [("n", 305), ("n_deaths", 302), ("n_censored", 2), ("delta", 2.0)])
def test_the_csv_check_refuses_naming_each_differing_field_alone(tmp_path, field, value):
    from sraging.report.content import ReportDataError, prepare
    d = load(STORED_J)
    d["cohort"][field] = value
    with pytest.raises(ReportDataError) as ei:
        prepare(dump(tmp_path, d), [CSV])
    assert ei.value.fields == [field]
    assert field in str(ei.value)


def test_the_csv_check_compares_the_fingerprint_when_present(tmp_path):
    from sraging.cohort import Cohort
    from sraging.fingerprint import data_sha256
    from sraging.report.content import ReportDataError, prepare
    co = Cohort.from_csv(CSV, delta=1.0)
    sha, unit = data_sha256(co.ages, co.events, "days")
    d = load(STORED_J)
    d["cohort"].update(data_sha256=sha, data_unit=unit)
    prepare(dump(tmp_path, d), [CSV])                                          # equal fingerprints pass
    nums = build(dump(tmp_path, d), [CSV])["numbers"]
    assert nums["cohort.data_sha256"]["text"] == sha
    d["cohort"]["data_sha256"] = "0" * 64
    with pytest.raises(ReportDataError) as ei:
        prepare(dump(tmp_path, d, "bad.json"), [CSV])
    assert ei.value.fields == ["data_sha256"]


def test_an_unknown_schema_is_refused_by_name(tmp_path):
    from sraging.errors import UnsupportedOptionError
    from sraging.report.content import prepare
    d = load(STORED_J)
    d["schema"] = "sraging.fitresult/9"
    with pytest.raises(UnsupportedOptionError, match="sraging.fitresult/9"):
        prepare(dump(tmp_path, d), [CSV])


# ================================================================================ a ComparisonResult (FR-007)
def test_a_comparison_shows_the_decision_hypotheses_effects_coverage_leverage_and_experimental(tmp_path):
    from sraging.compare.scope import COVERAGE_SCOPE, EXPERIMENTAL_LINE
    from sraging.report.content import section_text
    r = cmp_result()
    c = build(dump(tmp_path, r), write_cmp_csvs(tmp_path))
    assert c["kind"] == "comparison"
    nums = c["numbers"]
    om = r["decision"]["omnibus"]
    assert nums["cmp.lambda"]["value"] == om["Lambda"] and nums["cmp.lambda"]["text"] == "9.5"
    assert nums["cmp.p_omnibus"]["value"] == om["p"] and nums["cmp.p_omnibus"]["text"] == "0.0904"
    assert nums["cmp.df_omnibus"]["value"] == 5
    assert nums["cmp.margin_nats"] == {"value": 2.0, "text": "2", "source": "decision.margin_nats"}
    dec = section_text(c, "decision")
    assert "no change detected" in dec and "equivalence group" in dec and "null" in dec
    head, rows = table(c, "decision", "Λ against H_∅")
    assert len(rows) == 17 and rows[0][0] == "null" and rows[-1][0] == "ceiling"
    by = {row[0]: row for row in rows}
    assert by["eta"][head.index("Λ against H_∅")] == "5.82" and by["eta"][head.index("df")] == "1"
    assert by["eta+kappa"][head.index("df")] == "2" and by["ceiling"][head.index("df")] == "5"
    assert by["null"][head.index("Λ against H_∅")] == "—" and by["null"][head.index("df")] == "0"
    assert "no effect interval" in section_text(c, "effects")
    cov = section_text(c, "coverage")
    assert "experimental" in cov and COVERAGE_SCOPE not in cov                 # not a "measured" label
    assert EXPERIMENTAL_LINE in section_text(c, "header")
    assert nums["cmp.leverage.control.top.id"]["value"] == 85 and nums["cmp.leverage.arm.top.id"]["value"] == 34
    lev = section_text(c, "leverage")
    assert "row 85" in lev and "row 34" in lev
    assert "175" not in lev and "232" not in lev                               # their ages are never shown
    assert nums["cmp.control.n"]["value"] == 300 and nums["cmp.arm.n_censored"]["value"] == 14


def test_a_selected_effect_is_shown_beside_the_box_null_and_a_measured_label_carries_its_scope(tmp_path):
    from sraging.compare.scope import COVERAGE_SCOPE
    from sraging.report.content import section_text
    r = cmp_result()
    measured = ("coverage measured at: control control_fixture, n_C 300, n_arm 156, window [273.938, inf), "
                "delta 1 days, δ = 0")
    r["coverage"] = measured
    r["effects"] = [{"direction": "eta", "profiled_in": "eta", "delta_hat": -0.25, "m_hat": math.exp(-0.25),
                     "shape": "closed", "verdict": "identified", "lo": -0.5, "hi": -0.05, "lo_edge": "value",
                     "hi_edge": "value", "null_box": [math.log(0.05), math.log(20.0)], "threshold": 3.8415,
                     "label": measured, "note": None},
                    {"direction": "kappa", "profiled_in": "eta+kappa", "delta_hat": 0.4, "m_hat": math.exp(0.4),
                     "shape": "lower_bound", "verdict": "lower_only", "lo": 0.1, "hi": None, "lo_edge": "value",
                     "hi_edge": "box", "null_box": [math.log(0.05), math.log(20.0)], "threshold": 3.8415,
                     "label": "experimental", "note": None}]
    c = build(dump(tmp_path, r), write_cmp_csvs(tmp_path))
    head, rows = table(c, "effects", "box null")
    by = {row[0]: row for row in rows}
    assert by["eta"][head.index("δ̂")] == "-0.25"
    assert by["eta"][head.index("interval or bound (95 %)")] == "-0.5 to -0.05"
    assert by["eta"][head.index("box null")] == "-3 to 3"
    assert by["kappa"][head.index("interval or bound (95 %)")] == "≥ 0.1"
    assert by["kappa"][head.index("profiled in")] == "eta+kappa"
    assert COVERAGE_SCOPE in by["eta"][head.index("label")]
    assert COVERAGE_SCOPE not in by["kappa"][head.index("label")]
    assert c["numbers"]["cmp.delta.eta.lo"]["value"] == -0.5 and c["numbers"]["cmp.delta.eta.hi"]["value"] == -0.05
    assert "cmp.delta.kappa.hi" not in c["numbers"]
    cov = section_text(c, "coverage")
    assert measured in cov and COVERAGE_SCOPE in cov


def test_the_comparison_csv_check_names_the_cohort_and_field(tmp_path):
    from sraging.report.content import ReportDataError, prepare
    path = dump(tmp_path, cmp_result())
    ctl, arm = write_cmp_csvs(tmp_path, cens_a=13)
    with pytest.raises(ReportDataError) as ei:
        prepare(path, [ctl, arm])
    assert ei.value.fields == ["arm.n_deaths", "arm.n_censored"]
    with pytest.raises(ReportDataError, match="control.n"):
        prepare(path, list(reversed(write_cmp_csvs(tmp_path))))                # control and arm swapped
