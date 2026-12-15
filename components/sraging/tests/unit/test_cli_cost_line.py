"""`fit-cohort`'s spec 008 changes (FR-010, FR-013, research R2, R12; contracts/cli.md "fit-cohort: changes"; tasks
T008, T014): the cost line before the fit, the data fingerprint written into `cohort`, and the provenance line for
profile_engine. No fit runs: `cli._fit` returns a stored result.
"""
import copy
import dataclasses
import json
import os

import numpy as np

from sraging import cli
from sraging.cohort import Cohort
from sraging.fingerprint import data_sha256
from sraging.result import FitResult

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
V033 = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female.json")
PUBLIC = os.path.join(REPO, "examples", "data", "itp_c2016_het3_control_female.csv")
COSTS = {"schema": "sraging.costs/1",
         "entries": [{"calibrator": "profile_jax2@1.0.1", "combinations": "none", "cpu_s": 2084.0, "wall_s": 2100.0,
                      "host": "Apple M-series", "n": 304, "cohort": "the public example",
                      "record": "tests/acceptance/results/refs_008.json"}]}
LINE = ("cost: profile_jax2@1.0.1 without combinations took 2,084 CPU-s (35 min) on the public example (n 304, Apple "
        "M-series); your cohort's cost depends on its data and your machine, not mainly on its size.")


def stored():
    return FitResult.from_json(STORED)


def run(monkeypatch, capsys, argv, result, costs=COSTS):
    seen = {}

    def fake(cohort, calibrator, version, combinations=None):
        seen["err_at_fit"] = capsys.readouterr().err
        seen["cohort"] = cohort
        return result
    monkeypatch.setattr(cli, "_fit", fake)
    monkeypatch.setattr(cli, "_load_costs", lambda: costs)
    code = cli.main(argv)
    out = capsys.readouterr()
    return code, seen, out


def test_the_cost_line_is_printed_before_the_fit(monkeypatch, capsys, tmp_path):
    code, seen, _ = run(monkeypatch, capsys, ["fit-cohort", "--csv", PUBLIC, "--delta", "1", "--time-unit", "days",
                                              "--no-combinations", "--json", str(tmp_path / "r.json")], stored())
    assert code == 0
    assert seen["err_at_fit"].splitlines()[0] == LINE


def test_no_entry_says_not_measured(monkeypatch, capsys, tmp_path):
    _, seen, _ = run(monkeypatch, capsys, ["fit-cohort", "--csv", PUBLIC, "--delta", "1", "--time-unit", "days"],
                     stored())
    assert "cost: not measured for this calibrator and mode" in seen["err_at_fit"]
    _, seen, _ = run(monkeypatch, capsys, ["fit-cohort", "--csv", PUBLIC, "--delta", "1", "--time-unit", "days",
                                           "--no-combinations"], stored(), costs={"schema": "sraging.costs/1",
                                                                                  "entries": []})
    assert "cost: not measured for this calibrator and mode" in seen["err_at_fit"]


def test_the_cost_text_is_built_from_the_entry():
    assert cli.cost_line("profile_jax2", "1.0.1", "none", COSTS) == LINE
    lead = {**COSTS["entries"][0], "combinations": "lead", "cpu_s": 7512.0, "wall_s": 8100.0}
    assert cli.cost_line("profile_jax2", "1.0.1", "lead", {"entries": [lead]}).startswith(
        "cost: profile_jax2@1.0.1 with lead combinations took 7,512 CPU-s (135 min) on the public example")
    assert cli.cost_line("profile_v033", "0.3.3", "none", COSTS) == "cost: not measured for this calibrator and mode"


def test_the_fingerprint_pair_is_written_into_cohort(monkeypatch, capsys, tmp_path):
    out = tmp_path / "r.json"
    run(monkeypatch, capsys, ["fit-cohort", "--csv", PUBLIC, "--delta", "1", "--time-unit", "days",
                              "--no-combinations", "--json", str(out)], stored())
    d = json.load(open(out))
    c = Cohort.from_csv(PUBLIC, delta=1.0)
    assert (d["cohort"]["data_sha256"], d["cohort"]["data_unit"]) == data_sha256(c.ages, c.events, "days")
    assert {k: d["cohort"][k] for k in stored().cohort} == stored().cohort


def test_the_fingerprint_ignores_the_window(monkeypatch, capsys, tmp_path):
    """The window is its own field: the fingerprint covers the CSV as read."""
    out = tmp_path / "r.json"
    run(monkeypatch, capsys, ["fit-cohort", "--csv", PUBLIC, "--delta", "1", "--time-unit", "days",
                              "--calibrator", "profile_jax2_w", "--window", "100", "inf", "--json", str(out)],
        stored())
    c = Cohort.from_csv(PUBLIC, delta=1.0)
    assert json.load(open(out))["cohort"]["data_sha256"] == data_sha256(c.ages, c.events, "days")[0]


def test_input_units_hash_in_their_own_name(monkeypatch, capsys, tmp_path):
    out = tmp_path / "r.json"
    run(monkeypatch, capsys, ["fit-cohort", "--csv", PUBLIC, "--delta", "1", "--json", str(out)], stored())
    assert json.load(open(out))["cohort"]["data_unit"] == "input units"


def test_the_result_round_trips_and_identity_is_unchanged(monkeypatch, capsys, tmp_path):
    out = tmp_path / "r.json"
    run(monkeypatch, capsys, ["fit-cohort", "--csv", PUBLIC, "--delta", "1", "--time-unit", "days",
                              "--no-combinations", "--json", str(out)], stored())
    r = FitResult.from_json(str(out))
    assert r.schema == "sraging.fitresult/4"
    assert json.loads(r.to_json()) == json.load(open(out))
    base = dataclasses.replace(stored(), theta_hat=dataclasses.replace(stored().theta_hat, time_unit="days"))
    assert r.identity_view() == base.identity_view()


def test_profile_engines_provenance_line_shows_the_grid_policy():
    """[T-ENGINE-CLI-PROVENANCE]: the J grid's policy and mesh summary, not dt=None."""
    d = json.load(open(STORED))
    e = copy.deepcopy(d)
    e["provenance"]["calibrator"] = {"name": "profile_engine", "version": "1.0.0", "configuration": "J"}
    e["provenance"]["grid"] = {"N": 900, "dt": None, "dt_tail": None, "tau_max": 2.0, "Gtol": 1e-11, "scheme": "bdf2",
                               "sampling_dt": 1.0, "L_km": 869.95, "dt_ceiling": None, "policy": "jax2-1.0.1",
                               "policy_version": 1, "mesh": {"kind": "graded", "n_nodes": 4123, "dt_min": 1e-08,
                                                             "dt_max": 0.000383, "tau_end": 2.0}}
    line = cli.provenance_line(FitResult.from_dict(e))
    assert "dt=None" not in line and "dt_ceiling=None" not in line
    assert "grid policy jax2-1.0.1 (v1)" in line and "graded mesh 4123 nodes" in line


def test_other_calibrators_provenance_line_is_unchanged():
    for path in (STORED, V033):
        r = FitResult.from_json(path)
        p, g = r.provenance, r.provenance.get("grid", {})
        pk = p.get("package", {})
        old = (f"provenance: sraging {pk.get('version')} @ {str(pk.get('git_sha'))[:12]}"
               f"{' (dirty)' if pk.get('dirty') else ''} · numerics {p.get('numerics')} · engine {p.get('engine')} · "
               f"grid N={g.get('N')} dt={g.get('dt')} tau_max={g.get('tau_max')} dt_ceiling={g.get('dt_ceiling')}")
        assert cli.provenance_line(r) == old


def test_ages_are_read_as_float():
    assert data_sha256(np.array([1, 2]), np.array([1, 0]), "days")[0] == \
        data_sha256(np.array([1.0, 2.0]), np.array([1, 0]), "days")[0]
