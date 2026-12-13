"""`sraging report` (spec 008 FR-003; contracts/cli.md "sraging report"; tasks T025): it writes the HTML and the numbers
file and verifies them; `--verify DIR` writes nothing; `--figures DIR` writes the PNGs; a comparison takes `--csv`
twice; a mismatched CSV is code 3; no `plots` extra and an unknown schema are code 4; a failed self-verify is code 5
with the files kept; it never refits (`fit_cohort` raises in every test here)."""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from sraging import cli

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
CSV = os.path.join(REPO, "examples", "data", "itp_c2016_het3_control_female.csv")
E2E_ROW = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)
STEM = "itp_c2016_het3_control_female_jax2"
PNG = b"\x89PNG\r\n\x1a\n"
PLOTS_MESSAGE = "report needs the plots extra: uv sync --extra plots"
PASS = re.compile(r"^verify: PASS \((\d+) numbers, (\d+) figures\)$", re.M)


@pytest.fixture(autouse=True)
def never_fits(monkeypatch):
    import sraging

    def boom(*a, **k):
        raise AssertionError("the report called a fit")
    monkeypatch.setattr(sraging, "fit_cohort", boom)
    monkeypatch.setattr(cli, "_fit", boom)


def run(argv, capsys):
    code = cli.main(argv)
    out, err = capsys.readouterr()
    return code, out, err


def write_cmp_csvs(tmp_path):
    rng = np.random.default_rng(2009)
    out = []
    for name, n, cens, mu in (("control.csv", 300, 5, 880.0), ("arm.csv", 156, 14, 990.0)):
        ages = np.clip(np.round(rng.normal(mu, 190.0, n)), 20, None)
        ev = np.ones(n, int)
        ev[np.argsort(ages)[-cens:]] = 0
        p = tmp_path / name
        with open(p, "w") as fh:
            fh.write("death times,events\n")
            fh.writelines(f"{a:.1f},{e}\n" for a, e in zip(ages, ev))
        out.append(str(p))
    return out


def test_report_writes_the_html_and_numbers_then_prints_the_verify_line(tmp_path, capsys):
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--out", str(tmp_path)], capsys)
    assert code == 0, err
    html = tmp_path / f"{STEM}.report.html"
    nums = tmp_path / f"{STEM}.numbers.json"
    assert html.exists() and nums.exists()
    m = PASS.search(out)
    assert m, out
    numbers = json.load(open(nums))
    assert int(m.group(1)) == len(numbers["numbers"]) and int(m.group(2)) == 2


def test_the_default_out_dir_is_beside_the_result(tmp_path, capsys):
    res = tmp_path / f"{STEM}.json"
    shutil.copy(STORED_J, res)
    code, out, err = run(["report", str(res), "--csv", CSV], capsys)
    assert code == 0, err
    assert (tmp_path / f"{STEM}.report.html").exists() and (tmp_path / f"{STEM}.numbers.json").exists()


def test_a_failed_self_verify_exits_5_and_keeps_the_files(tmp_path, capsys, monkeypatch):
    from sraging.report import content as C
    monkeypatch.setattr(C, "HOW_TO_READ", C.HOW_TO_READ + " See page 3.")    # an unmarked digit
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--out", str(tmp_path)], capsys)
    assert code == 5
    assert (tmp_path / f"{STEM}.report.html").exists() and (tmp_path / f"{STEM}.numbers.json").exists()
    assert "verify: FAIL" in out + err and "page 3" in err


def test_verify_mode_writes_nothing_and_returns_0_then_1_naming_the_key(tmp_path, capsys):
    assert run(["report", STORED_J, "--csv", CSV, "--out", str(tmp_path)], capsys)[0] == 0
    before = {p: os.stat(tmp_path / p).st_mtime_ns for p in os.listdir(tmp_path)}
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--verify", str(tmp_path)], capsys)
    assert code == 0 and PASS.search(out), err
    assert {p: os.stat(tmp_path / p).st_mtime_ns for p in os.listdir(tmp_path)} == before
    p = tmp_path / f"{STEM}.numbers.json"
    numbers = json.load(open(p))
    numbers["numbers"]["cohort.n"]["value"] = 305
    with open(p, "w") as fh:
        json.dump(numbers, fh)
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--verify", str(tmp_path)], capsys)
    assert code == 1 and "cohort.n" in out + err


def test_figures_dir_writes_each_figure_as_png(tmp_path, capsys):
    figs = tmp_path / "figs"
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--out", str(tmp_path / "out"), "--figures", str(figs)],
                         capsys)
    assert code == 0, err
    names = sorted(os.listdir(figs))
    assert names == [f"{STEM}_figure1.png", f"{STEM}_figure2.png"]
    assert all(open(figs / n, "rb").read().startswith(PNG) for n in names)


def test_a_comparison_needs_csv_twice_control_then_arm(tmp_path, capsys):
    res = tmp_path / "arm_fixture.json"
    with open(res, "w") as fh:
        json.dump(json.load(open(E2E_ROW))["result"], fh)
    ctl, arm = write_cmp_csvs(tmp_path)
    code, out, err = run(["report", str(res), "--csv", ctl, "--out", str(tmp_path / "out")], capsys)
    assert code == 2 and "--csv" in err
    code, out, err = run(["report", str(res), "--csv", ctl, "--csv", arm, "--out", str(tmp_path / "out")], capsys)
    assert code == 0, err
    m = PASS.search(out)
    assert m and int(m.group(2)) == 1


def test_a_fit_takes_one_csv(tmp_path, capsys):
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--csv", CSV, "--out", str(tmp_path)], capsys)
    assert code == 2 and "--csv" in err


def test_a_mismatched_csv_exits_3_naming_each_difference(tmp_path, capsys):
    rows = open(CSV).read().splitlines(keepends=True)
    short = tmp_path / "short.csv"
    short.write_text("".join(r for i, r in enumerate(rows) if i != 1))       # one death fewer
    code, out, err = run(["report", STORED_J, "--csv", str(short), "--out", str(tmp_path / "out")], capsys)
    assert code == 3
    assert "n_deaths" in err and re.search(r"\bn\b", err) and "303" in err and "304" in err
    assert not (tmp_path / "out").exists() or not os.listdir(tmp_path / "out")    # refused before anything is written


def test_without_the_plots_extra_it_exits_4_naming_the_extra(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)                        # import matplotlib now fails
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--out", str(tmp_path)], capsys)
    assert code == 4
    assert PLOTS_MESSAGE in err.splitlines()
    assert not os.listdir(tmp_path)


def test_an_unknown_schema_exits_4_naming_it(tmp_path, capsys):
    d = json.load(open(STORED_J))
    d["schema"] = "sraging.something/1"
    p = tmp_path / "x.json"
    with open(p, "w") as fh:
        json.dump(d, fh)
    code, out, err = run(["report", str(p), "--csv", CSV, "--out", str(tmp_path)], capsys)
    assert code == 4 and "sraging.something/1" in err


def test_verify_with_out_or_figures_is_refused(tmp_path, capsys):
    code, out, err = run(["report", STORED_J, "--csv", CSV, "--verify", str(tmp_path), "--figures", str(tmp_path)],
                         capsys)
    assert code == 2 and "--figures" in err


def test_importing_the_report_package_loads_nothing_heavy():
    code = ("import sys, sraging.report as R; "
            "assert hasattr(R, 'add_parser') and hasattr(R, 'main'); "
            "heavy = [m for m in ('matplotlib', 'jax', 'scipy') if m in sys.modules]; "
            "assert not heavy, heavy")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stderr
