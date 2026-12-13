"""`sraging check MINE.json REFERENCE.json [--protocol] [--tau DEX --tau-loglik NATS] [--json OUT]` (spec 008
contracts/cli.md "sraging check" and its exit codes; tasks T018, T021). Fit-free: stored results and JSON copies.

Exit codes: 0 PASS, 1 FAIL, 2 usage (two tau sources, half a tau pair, --tau with --protocol), 4 refused by name
(a ComparisonResult, an unknown schema, a missing fingerprint or "input units" under --protocol, no sidecar and no
--tau), 5 other (an unreadable file). The verdict line is stdout's first line; every refusal names what and why on
stderr.
"""
import hashlib
import json
import os

import pytest

from sraging import cli

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
E2E_COMPARISON = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)
TAU = ["--tau", "0.001", "--tau-loglik", "0.0001"]


def J():
    return json.load(open(STORED_J))


def write(tmp_path, name, d):
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return str(p)


def sidecar(ref_path, tau=0.005, tau_loglik=0.0002, sha=None):
    sha = sha or hashlib.sha256(open(ref_path, "rb").read()).hexdigest()
    path = ref_path[: -len(".json")] + ".tau.json"
    with open(path, "w") as fh:
        json.dump({"schema": "sraging.tau/1", "reference_sha256": sha, "tau_dex": tau, "tau_loglik": tau_loglik,
                   "d_dex": tau / 5, "d_loglik": tau_loglik / 5, "hosts": [], "rule": "tau = max(1e-3, 5 d)",
                   "record": "tests/acceptance/results/tau_008.json"}, fh)
    return path


def run(capsys, argv):
    code = cli.main(["check", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def pair(tmp_path, mine=None, ref=None):
    return write(tmp_path, "mine.json", J() if mine is None else mine), write(tmp_path, "ref.json", J() if ref is None
                                                                               else ref)


def with_fp(d, sha="a" * 64):
    d["cohort"].update(data_sha256=sha, data_unit="days")
    return d


def test_pass_exits_0_with_the_verdict_line_first(capsys, tmp_path):
    code, out, err = run(capsys, [*pair(tmp_path), *TAU])
    assert code == 0, err
    assert out.splitlines()[0].startswith("PASS (install, tau 0.001 dex and 0.0001 nats from --tau and --tau-loglik): ")


def test_fail_exits_1_with_the_verdict_line_first(capsys, tmp_path):
    mine = J()
    mine["cohort"]["n"] = 305
    code, out, _ = run(capsys, [*pair(tmp_path, mine), *TAU])
    assert code == 1
    lines = out.splitlines()
    assert lines[0] == "FAIL (install): 1 difference(s): categorical n (mine 305, reference 304)"
    assert lines[1] == "categorical n (mine 305, reference 304)"


def test_a_matching_sidecar_gives_tau(capsys, tmp_path):
    mine_path, ref_path = pair(tmp_path)
    sidecar(ref_path)
    code, out, err = run(capsys, [mine_path, ref_path])
    assert code == 0, err
    assert "from the reference's sidecar" in out.splitlines()[0]


def test_two_tau_sources_exit_2(capsys, tmp_path):
    mine_path, ref_path = pair(tmp_path)
    side = sidecar(ref_path)
    code, out, err = run(capsys, [mine_path, ref_path, *TAU])
    assert code == 2 and out == ""
    assert "--tau" in err and "sidecar" in err and side in err and "one tau source" in err


def test_half_a_tau_pair_exits_2_naming_the_missing_option(capsys, tmp_path):
    code, _, err = run(capsys, [*pair(tmp_path), "--tau", "0.001"])
    assert code == 2 and "--tau-loglik" in err


def test_tau_with_protocol_exits_2(capsys, tmp_path):
    code, _, err = run(capsys, [*pair(tmp_path, with_fp(J()), with_fp(J())), "--protocol", *TAU])
    assert code == 2 and "--protocol" in err and "--tau" in err


def test_no_sidecar_and_no_tau_exits_4_naming_both_options(capsys, tmp_path):
    code, out, err = run(capsys, pair(tmp_path))
    assert code == 4 and out == ""
    assert "--tau" in err and "--tau-loglik" in err and "sidecar" in err


def test_a_mismatched_sidecar_without_tau_exits_4_saying_why(capsys, tmp_path):
    mine_path, ref_path = pair(tmp_path)
    sidecar(ref_path, sha="0" * 64)
    code, _, err = run(capsys, [mine_path, ref_path])
    assert code == 4 and "sha256" in err and "--tau-loglik" in err


@pytest.mark.parametrize("who", ["mine", "reference"])
def test_a_comparison_result_exits_4(capsys, tmp_path, who):
    comp = json.load(open(E2E_COMPARISON))["result"]
    args = pair(tmp_path, comp, None) if who == "mine" else pair(tmp_path, None, comp)
    code, out, err = run(capsys, [*args, *TAU])
    assert code == 4 and out == ""
    assert "check compares fits, not comparisons" in err and "sraging.comparisonresult/1" in err


def test_an_unknown_schema_exits_4_naming_it(capsys, tmp_path):
    mine = J()
    mine["schema"] = "sraging.fitresult/9"
    code, _, err = run(capsys, [*pair(tmp_path, mine), *TAU])
    assert code == 4 and "sraging.fitresult/9" in err


@pytest.mark.parametrize("who", ["mine", "reference"])
def test_protocol_with_a_missing_fingerprint_exits_4(capsys, tmp_path, who):
    a, b = (J(), with_fp(J())) if who == "mine" else (with_fp(J()), J())
    code, _, err = run(capsys, [*pair(tmp_path, a, b), "--protocol"])
    assert code == 4 and "data_sha256" in err and "--protocol" in err


def test_protocol_with_input_units_exits_4(capsys, tmp_path):
    mine = with_fp(J())
    mine["theta_hat"]["time_unit"] = "input units"
    code, _, err = run(capsys, [*pair(tmp_path, mine, with_fp(J())), "--protocol"])
    assert code == 4 and "input units" in err


def test_protocol_pass_and_preparation_fail(capsys, tmp_path):
    code, out, _ = run(capsys, [*pair(tmp_path, with_fp(J()), with_fp(J())), "--protocol"])
    assert code == 0 and out.splitlines()[0].startswith("PASS (protocol, tau 0.03 dex, the protocol's fixed tolerance)")
    code, out, _ = run(capsys, [*pair(tmp_path, with_fp(J(), "b" * 64), with_fp(J())), "--protocol"])
    assert code == 1 and out.splitlines()[0].startswith("FAIL (protocol): 1 difference(s): preparation data_sha256")


def test_json_out_writes_the_check_result(capsys, tmp_path):
    mine = J()
    mine["cohort"]["n"] = 305
    mine_path, ref_path = pair(tmp_path, mine)
    out_path = str(tmp_path / "check.json")
    code, out, _ = run(capsys, [mine_path, ref_path, *TAU, "--json", out_path])
    assert code == 1
    d = json.load(open(out_path))
    assert d["schema"] == "sraging.check/1" and d["verdict"] == "FAIL" and d["mode"] == "install"
    assert d["pass_line"] == out.splitlines()[0]
    assert d["mine"]["path"] == mine_path and d["reference"]["path"] == ref_path
    assert d["differences"] == [{"layer": "categorical", "field": "n", "mine": 305, "reference": 304, "dex": None}]


def test_an_unreadable_file_exits_5_naming_it(capsys, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    code, _, err = run(capsys, [str(bad), write(tmp_path, "ref.json", J()), *TAU])
    assert code == 5 and str(bad) in err
    code, _, err = run(capsys, [str(tmp_path / "missing.json"), write(tmp_path, "ref.json", J()), *TAU])
    assert code == 5 and "missing.json" in err


def test_an_unwritable_json_out_exits_5(capsys, tmp_path):
    code, out, err = run(capsys, [*pair(tmp_path), *TAU, "--json", str(tmp_path / "no" / "such" / "c.json")])
    assert code == 5 and out.splitlines()[0].startswith("PASS") and "--json" in err


def test_every_refusal_says_sraging_check_refused_and_why(capsys, tmp_path):
    code, _, err = run(capsys, pair(tmp_path))
    assert code == 4 and err.startswith("sraging check: refused")


def test_the_help_lists_the_options(capsys):
    with pytest.raises(SystemExit) as ei:
        cli.main(["check", "--help"])
    assert ei.value.code == 0
    out = capsys.readouterr().out
    for opt in ("MINE.json", "REFERENCE.json", "--protocol", "--tau", "--tau-loglik", "--json"):
        assert opt in out
