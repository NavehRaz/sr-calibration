"""profile_engine@1.0.0 registered after G3 passed (spec 006b T043; Dl, FR-003, FR-023; contracts/cli.md): selected by
name and version, never the default; `fit-cohort` and `fit-set` take it through the registry; a window is refused
naming W and H; every start failed exits 5. Canned FitResults keep these fast."""
import dataclasses

import pytest

from sraging import cli, fit_cohort, fitset, registry
from test_cli import csv_path, fake_fit, quiet  # noqa: F401 -- fixtures
from test_cli_006 import long_csv  # noqa: F401 -- fixture

#: the engine check's block as `inference.leverage.check_engine` writes it (fields the CLI reads)
LEVERAGE = {"version": "1.0.0", "check_version": "006b/1", "label": "flat_valley_slide", "reason": None,
            "cost": {"cpu_s": 206.8, "share_of_fit": 0.16}, "dropped": {"row": 1000, "age": 126.0, "event": 1},
            "ratios": {k: {"ratio": 1.1} for k in ("eta_over_eps", "rbar_over_eta", "eta", "epsilon")},
            "delta_total": 0.08, "refit": {"start": "mle_stage"}, "gap_sd": {"flagged": False, "g": 0.35}}
MECHANISMS = {"refit": {"fired": True, "rounds": 2}, "recentred": True, "inner_polish_improved": 3,
              "bisect_nodes": 5, "N": 900, "n_fallback": 1, "widened": ["beta"]}


def engine_result(**over):
    r = quiet()
    prov = {**r.provenance, "calibrator": {"name": "profile_engine", "version": "1.0.0",
                                           "configuration": "J"}, "numerics": "v1"}
    kw = dict(provenance=prov, diagnostics={**r.diagnostics, "leverage": LEVERAGE}, mechanisms=MECHANISMS,
              gap_nats=0.004, archive_points=3000,
              combinations={"on": False, "cost_s": 0.0, "order": [], "order_source": "profile_engine gives none"})
    kw.update(over)
    return dataclasses.replace(r, **kw)


def test_profile_engine_is_registered_by_name_and_version_and_is_not_the_default():
    assert "profile_engine@1.0.0" in registry.names()
    spec = registry.get("profile_engine")
    assert (spec.name, spec.version, spec.numerics) == ("profile_engine", "1.0.0", "v1")
    assert registry.get("profile_engine", "1.0.0") is spec and registry.current("profile_engine") == "1.0.0"
    assert registry.DEFAULT == "profile_jax2" and registry.get().name == "profile_jax2"      # the twin: FR-003


def test_fit_cohort_passes_the_name_through_the_registry(csv_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_fit", lambda cohort, calibrator, version, combinations=None:
                        seen.append((calibrator, version)) or engine_result())
    assert cli.main(["fit-cohort", "--csv", csv_path, "--delta", "1", "--calibrator", "profile_engine"]) == 0
    assert cli.main(["fit-cohort", "--csv", csv_path, "--delta", "1", "--calibrator", "profile_engine@1.0.0"]) == 0
    assert seen == [("profile_engine", None), ("profile_engine", "1.0.0")]


def test_fit_cohort_refuses_a_window_before_any_fit_naming_w_and_h(csv_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_fit", lambda *a, **k: pytest.fail("no fit may start"))
    assert cli.main(["fit-cohort", "--csv", csv_path, "--delta", "1", "--window", "4", "inf", "--calibrator",
                     "profile_engine"]) == 4
    err = capsys.readouterr().err
    assert "profile_engine@1.0.0 does not fit a window" in err and "profile_jax2_w" in err and "profile_jax2_h" in err
    assert cli.window_refused("profile_jax2_w") is None                                        # the twin


def test_fit_set_takes_profile_engine_and_refuses_its_window(long_csv, tmp_path, monkeypatch, capsys):
    seen = []

    def fake_fit_set(s, *, workers, calibrator, out_dir):
        seen.append(calibrator)
        raise SystemExit(0)
    monkeypatch.setattr(fitset, "fit_set", fake_fit_set)
    base = ["fit-set", "--csv", long_csv, "--cohort-col", "cohort", "--delta", "1", "--time-unit", "days",
            "--calibrator", "profile_engine"]
    with pytest.raises(SystemExit):
        cli.main(base + ["--out", str(tmp_path / "a")])
    assert seen == ["profile_engine"]
    assert cli.main(base + ["--window", "4", "10", "--out", str(tmp_path / "b")]) == 2
    assert "profile_jax2_w" in capsys.readouterr().err and seen == ["profile_engine"]


def test_every_start_failed_exits_5_and_says_failed(csv_path, fake_fit, capsys):
    fake_fit(engine_result(diagnostics={"error": "all starts failed", "leverage": {**LEVERAGE, "label": "not_run",
                                                                                   "reason": "all starts failed"}},
                           mechanisms=None))
    assert cli.main(["fit-cohort", "--csv", csv_path, "--delta", "1", "--calibrator", "profile_engine"]) == 5
    out = capsys.readouterr().out
    assert "RESULT FAILED — every optimiser start failed" in out and "RESULT ok" not in out


def test_the_summary_prints_the_engine_leverage_line_mechanisms_and_measured_cost(csv_path, fake_fit, capsys):
    fake_fit(engine_result())
    assert cli.main(["fit-cohort", "--csv", csv_path, "--delta", "1", "--calibrator", "profile_engine"]) == 0
    out = capsys.readouterr().out
    assert "calibrator profile_engine@1.0.0" in out and "fit cost" in out and "(measured)" in out
    assert "leverage: flat_valley_slide -- dropped row 1000 (age 126, death)" in out and "(16% of the fit)" in out
    line = next(ln for ln in out.splitlines() if ln.startswith("mechanisms:"))
    assert "N=900" in line and "re-fit fired (2 rounds)" in line and "re-centred" in line
    assert "inner polish improved 3" in line and "bisected nodes 5" in line and "widened beta" in line
    assert "profile_engine gives none (spec 003 FR-018)" in out and "below the 1.92-nat threshold" in out
    for jax2_only in ("basin re-fit", "censor-tie relabel", "floored dt", "reference cost"):           # the twin
        assert jax2_only not in out


def test_combination_flags_are_ignored_with_a_note(csv_path, fake_fit, capsys):
    fake_fit(engine_result())
    assert cli.main(["fit-cohort", "--csv", csv_path, "--delta", "1", "--calibrator", "profile_engine",
                     "--no-combinations"]) == 0
    assert "ignored: profile_engine gives no combination claims" in capsys.readouterr().err


def test_the_help_lists_profile_engine_as_opt_in():
    help_ = " ".join(cli.build_parser()._subparsers._group_actions[0].choices["fit-cohort"].format_help().split())
    assert "profile_engine" in help_


def test_the_api_refuses_a_window_and_a_hazard_by_name():
    from sraging import Cohort
    from sraging.errors import UnsupportedOptionError
    c = Cohort.from_arrays([3.0, 5.0, 8.0], [1, 0, 1], delta=1.0, window=(2.0, 9.0))
    with pytest.raises(UnsupportedOptionError, match="profile_jax2_w"):
        fit_cohort(c, calibrator="profile_engine")
    with pytest.raises(UnsupportedOptionError, match="hazard"):
        registry.get("profile_engine").fit(Cohort.from_arrays([3.0, 5.0, 8.0], [1, 0, 1], delta=1.0), hazard=True)
