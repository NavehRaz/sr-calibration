"""The report's verify step (spec 008 FR-006; research R5; data-model "The verify step"; contracts/report.md "Verify";
tasks T024). Verify passes on a fresh report and fails on each plant, naming its key or location: a value changed in the
numbers file, a span's text changed, a digit inserted into a table cell outside a span, one figure array changed, and an
input whose sha256 differs. Only the contract's fixed strings may carry digits outside a span. Fit-free."""
import json
import os
import shutil

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
CSV = os.path.join(REPO, "examples", "data", "itp_c2016_het3_control_female.csv")
CREATED = "2026-12-09T12:00:00Z"
STEM = "itp_c2016_het3_control_female_jax2"


@pytest.fixture(autouse=True)
def never_fits(monkeypatch):
    import sraging
    import sraging.cli

    def boom(*a, **k):
        raise AssertionError("the report called a fit")
    monkeypatch.setattr(sraging, "fit_cohort", boom)
    monkeypatch.setattr(sraging.cli, "_fit", boom)


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    """A report of the stored J result, written once; each test plants into its own copy."""
    from sraging.report import write_report
    d = tmp_path_factory.mktemp("fresh")
    write_report(STORED_J, [CSV], str(d), created_at=CREATED)
    return str(d)


@pytest.fixture
def rep(fresh, tmp_path):
    d = tmp_path / "rep"
    shutil.copytree(fresh, d)
    return str(d)


def html_path(d):
    return os.path.join(d, f"{STEM}.report.html")


def numbers_path(d):
    return os.path.join(d, f"{STEM}.numbers.json")


def edit_html(d, old, new):
    p = html_path(d)
    s = open(p).read()
    assert s.count(old) >= 1, old
    with open(p, "w") as fh:
        fh.write(s.replace(old, new, 1))


def verify(d, result=STORED_J, csv=CSV):
    from sraging.report import verify as V
    return V(d, result, [csv])


def named(res, *words):
    """The failures naming every word."""
    return [f for f in res.failures if all(w in f for w in words)]


def test_verify_passes_on_a_fresh_report(rep):
    res = verify(rep)
    assert res.ok and res.failures == []
    numbers = json.load(open(numbers_path(rep)))
    assert res.n_numbers == len(numbers["numbers"]) and res.n_figures == 2 == len(numbers["figures"])


# ---------------------------------------------------------------------------------------- the three plants (V)
def test_plant_a_value_changed_in_the_numbers_file_fails_naming_its_key(rep):
    p = numbers_path(rep)
    numbers = json.load(open(p))
    numbers["numbers"]["claims.eta.lo"]["value"] *= 1.01
    with open(p, "w") as fh:
        json.dump(numbers, fh)
    res = verify(rep)
    assert not res.ok
    assert named(res, "claims.eta.lo")
    assert all("claims.eta.lo" in f for f in res.failures)


def test_plant_a_spans_text_changed_in_the_html_fails_naming_its_key(rep):
    edit_html(rep, '<span class="n" data-k="cohort.n">304</span>', '<span class="n" data-k="cohort.n">305</span>')
    res = verify(rep)
    assert not res.ok and named(res, "cohort.n", "305")
    assert all("cohort.n" in f for f in res.failures)


def test_plant_a_digit_in_a_table_cell_outside_a_span_fails_naming_its_location(rep):
    edit_html(rep, "<td>closed</td>", "<td>closed 7</td>")
    res = verify(rep)
    assert not res.ok
    assert named(res, "<td>", "closed 7")
    assert len(res.failures) == 1


# ---------------------------------------------------------------------------------------- figures and inputs
def test_plant_one_figure_array_changed_fails_on_its_arrays_sha256(rep, monkeypatch):
    from sraging.report import figures as F
    real = F.binned_hazard

    def shifted(cohort, edges):
        mid, h, d, e = real(cohort, edges)
        h = h.copy()
        h[h.argmax()] *= 1.0 + 1e-12                              # one value of one array
        return mid, h, d, e
    monkeypatch.setattr(F, "binned_hazard", shifted)
    res = verify(rep)
    assert not res.ok
    assert named(res, "figure2", "arrays_sha256")
    assert not named(res, "figure1")


def test_an_input_whose_sha256_differs_fails(rep, tmp_path):
    rows = open(CSV).read().splitlines(keepends=True)
    rows[1], rows[2] = rows[2], rows[1]                            # same animals, same counts: another file
    swapped = tmp_path / "swapped.csv"
    swapped.write_text("".join(rows))
    res = verify(rep, csv=str(swapped))
    assert not res.ok and named(res, "inputs.csv.sha256")
    redumped = tmp_path / f"{STEM}.json"
    with open(redumped, "w") as fh:
        json.dump(json.load(open(STORED_J)), fh, indent=2)       # same content, other bytes
    res = verify(rep, result=str(redumped))
    assert not res.ok and named(res, "inputs.result.sha256")


# ---------------------------------------------------------------------------------------- the fixed strings
@pytest.mark.parametrize("text", ["95 %", "spec 006", "spec 007", "1.0.1+", "Figure 1", "Figure 2"])
def test_the_fixed_strings_are_allowed_outside_spans(rep, text):
    edit_html(rep, "</main>", f"<p>a fixed string: {text}.</p></main>")
    assert verify(rep).ok


@pytest.mark.parametrize("text", ["96 %", "spec 008", "1.0.2+", "Figure 3", "page 3", "95%"])
def test_nothing_else_carries_a_digit_outside_a_span(rep, text):
    edit_html(rep, "</main>", f"<p>not allowed: {text}.</p></main>")
    res = verify(rep)
    assert not res.ok and named(res, "<p>", text)


def test_section_numbers_one_to_eight_only_in_headings(rep):
    edit_html(rep, "</main>", "<h2>9. Extra</h2></main>")
    assert named(verify(rep), "<h2>", "9. Extra")


def test_a_numbers_file_of_another_schema_is_a_failure_by_name(rep):
    p = numbers_path(rep)
    numbers = json.load(open(p))
    numbers["schema"] = "sraging.report-numbers/2"
    with open(p, "w") as fh:
        json.dump(numbers, fh)
    res = verify(rep)
    assert not res.ok and named(res, "sraging.report-numbers/2")
