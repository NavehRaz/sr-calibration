"""`sraging compare`, a thin experimental wrapper over spec 007's compare() (spec 008 FR-011, research R11;
contracts/cli.md "sraging compare"; tasks T037, T039). compare() is patched: no fit runs."""
import json
import os

import pytest

import sraging.compare as C
from sraging import cli
from sraging.compare.result import ComparisonResult
from sraging.compare.scope import COVERAGE_SCOPE, EXPERIMENTAL_LINE
from sraging.errors import UnsupportedOptionError

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
E2E = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)


def stored():
    return ComparisonResult.from_dict(json.load(open(E2E))["result"])


@pytest.fixture
def csvs(tmp_path):
    a, b = tmp_path / "control.csv", tmp_path / "arm.csv"
    a.write_text("death times,events\n300,1\n500,1\n700,0\n900,1\n")
    b.write_text("age,status\n350,1\n650,1\n950,0\n")
    return str(a), str(b)


@pytest.fixture
def patched(monkeypatch):
    calls = []

    def fake(control, arm, *more, window, **options):
        calls.append({"control": control, "arm": arm, "more": more, "window": window, "options": options})
        return stored()
    monkeypatch.setattr(C, "compare", fake)
    return calls


def test_the_call_reads_both_cohorts_with_the_data_options(csvs, patched, tmp_path, capsys):
    out = tmp_path / "cmp.json"
    code = cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], "--delta", "1", "--time-unit", "days",
                     "--window", "273.9375", "--mode", "fixed", "--json", str(out)])
    assert code == 0
    (call,) = patched
    assert call["control"].n == 4 and call["arm"].n == 3 and call["more"] == ()
    assert (call["control"].name, call["arm"].name) == ("control", "arm")             # the file stems
    assert call["control"].time_unit == call["arm"].time_unit == "days"
    assert float(call["control"].delta) == 1.0 and not call["control"].continuous
    assert call["window"] == (273.9375, None) and call["options"] == {"mode": "fixed"}
    assert json.load(open(out)) == json.loads(stored().to_json())


def test_a_closed_window_and_continuous_times(csvs, patched):
    cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], "--continuous", "--time-unit", "days",
              "--window", "100", "800"])
    assert patched[0]["window"] == (100.0, 800.0) and patched[0]["control"].continuous
    assert patched[0]["options"] == {"mode": "joint"}


def test_the_output_says_experimental_first_and_prints_the_decision(csvs, patched, capsys):
    cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], "--delta", "1", "--time-unit", "days",
              "--window", "273.9375"])
    out = capsys.readouterr().out.splitlines()
    assert out[0] == EXPERIMENTAL_LINE
    text = "\n".join(out)
    assert "no change detected" in text and "omnibus" in text and "coverage: experimental" in text


def test_a_measured_label_carries_its_scope(csvs, monkeypatch, capsys):
    d = json.load(open(E2E))["result"]
    d["coverage"] = "coverage measured at: control itp_C2010_M, n_C 300, n_arm 150"
    monkeypatch.setattr(C, "compare", lambda *a, **k: ComparisonResult.from_dict(d))
    cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], "--delta", "1", "--time-unit", "days",
              "--window", "273.9375"])
    assert COVERAGE_SCOPE in capsys.readouterr().out


def test_the_help_says_experimental(capsys):
    with pytest.raises(SystemExit):
        cli.main(["compare", "--help"])
    assert "experimental" in capsys.readouterr().out


@pytest.mark.parametrize("window", [[], ["500", "400"], ["500", "500"]])
def test_a_missing_or_reversed_window_is_a_usage_error(csvs, patched, window, capsys):
    with pytest.raises(SystemExit) as ex:
        cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], "--delta", "1", "--time-unit", "days",
                  *(["--window", *window] if window else [])])
    assert ex.value.code == 2 and patched == []


def test_the_data_options_are_required(csvs, patched):
    for argv in (["--time-unit", "days", "--window", "10"], ["--delta", "1", "--window", "10"]):
        with pytest.raises(SystemExit) as ex:
            cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], *argv])
        assert ex.value.code == 2


def test_compares_refusal_is_passed_through_by_name(csvs, monkeypatch, capsys):
    def refuse(*a, **k):
        raise UnsupportedOptionError("window", "compare: chronic A (t0 = 0) is refused ([T-INTERV-CHRONIC-A])")
    monkeypatch.setattr(C, "compare", refuse)
    code = cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], "--delta", "1", "--time-unit", "days",
                     "--window", "0"])
    assert code == 4 and "chronic A (t0 = 0) is refused" in capsys.readouterr().err


def test_a_bad_csv_is_refused_with_code_3(csvs, patched, tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("age,status\n-3,1\n")
    code = cli.main(["compare", "--control", str(bad), "--arm", csvs[1], "--delta", "1", "--time-unit", "days",
                     "--window", "10"])
    assert code == 3 and patched == [] and "refused" in capsys.readouterr().err


def test_an_effect_is_printed_with_its_interval_and_the_box_null(csvs, monkeypatch, capsys):
    d = json.load(open(E2E))["result"]
    d["effects"] = [{"direction": "beta", "profiled_in": "beta", "delta_hat": 0.4, "m_hat": 1.4918, "shape": "closed",
                     "verdict": "closed", "lo": 0.1, "hi": 0.7, "lo_edge": "value", "hi_edge": "value",
                     "null_box": [-2.9957, 2.9957], "threshold": 1.92, "label": "selected", "note": None}]
    monkeypatch.setattr(C, "compare", lambda *a, **k: ComparisonResult.from_dict(d))
    cli.main(["compare", "--control", csvs[0], "--arm", csvs[1], "--delta", "1", "--time-unit", "days",
              "--window", "273.9375"])
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("effect "))
    assert line.startswith("effect delta_beta: closed [0.1, 0.7]") and "box null -2.9957 to 2.9957" in line
