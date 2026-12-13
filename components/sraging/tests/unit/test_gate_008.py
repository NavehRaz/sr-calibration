"""Spec 008's WEXAC plumbing (tools/acceptance_008.py's cell steps, tools/gate_008.py's element row; task T004;
research R19): the file rule (one `-o` log, no `-e`; tarpack after each wave), a host pin for τ's CPU models, a poller
that stops after 3 failed polls, each row's CPU model, peak memory and environment check, the WEXAC ledger in gate_008,
and a wave past its cap never submitted. Each planted case beside its twin; nothing contacts WEXAC."""
import json
import os
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools"))

import acceptance_005 as A5  # noqa: E402
import acceptance_008 as ACC  # noqa: E402
import gate_008 as G  # noqa: E402
import ledger_008 as L  # noqa: E402

PATHS = ACC.cell_paths("abc1234", "tau")


def test_the_submit_line_logs_to_one_file_and_has_no_stderr_file():
    cmd = ACC.submit_command(PATHS, "abc1234", "tau", 1, 2)
    line = cmd[-1]
    assert cmd[:2] == ["ssh", "wexac"] and f"-o ~/{PATHS['logs']}/%J_%I.out" in line
    assert " -e " not in line and "g008_tau_abc1234_w1[1-2]" in line and "./job.sh wave_1.txt" in line
    assert " -m " not in line
    pinned = ACC.submit_command(PATHS, "abc1234", "tau", 1, 1, host="cn123")[-1]
    assert " -m cn123 " in pinned and " -e " not in pinned


def test_the_job_script_is_single_threaded_and_calls_gate_008():
    s = ACC.job_script(PATHS, "tau")
    assert ACC.THREAD_ENV in s and "tools/gate_008.py element tau" in s and "$LSB_JOBINDEX" in s
    assert PATHS["root"].startswith("sraging_008/abc1234/tau")


def test_pack_runs_tarpack_with_the_lab_archive_and_zip_flags():
    cmd = ACC.pack_command(PATHS["root"], "sraging 008 tau abc1234: rows fetched", "tree", age_min=0)
    assert cmd[:2] == ["ssh", "wexac"]
    assert cmd[-1].startswith("~/tar_cleanup/tarpack.sh -r sraging -z -a 0 ") and cmd[-1].endswith(f"tree {PATHS['root']}")


def test_lshosts_is_read_into_host_models():
    text = ("HOST_NAME  type  model  cpuf ncpus maxmem maxswp server RESOURCES\n"
            "cn101  X86_64 AMD_EPYC_9634 60.0 168 1.5T - Yes (mg)\n\n"
            "cn202  X86_64 AMD_EPYC_7702 40.0 128 1T - Yes (mg)\n")
    assert ACC.lshosts_models(text) == {"cn101": "AMD_EPYC_9634", "cn202": "AMD_EPYC_7702"}


def test_a_silent_waiter_stops_after_three_failed_polls():
    calls = []

    def dead(cmd):
        calls.append(cmd)
        raise RuntimeError("ssh: connect to host wexac: Operation timed out")
    with pytest.raises(RuntimeError):
        ACC.poll("123", 2, remote=dead, wait_s=0)
    assert len(calls) == ACC.POLL_STOP_AFTER == 3


def test_a_row_carries_its_cpu_model_memory_env_and_head(tmp_path):
    env = {"ok": False, "problems": ["uv.lock: jax: 0.10.0 on WEXAC, pinned 0.11.1"], "python": "3.14.6"}
    row = G.element_row("abc1234", "tau", "cn101", {"x": 1}, time.process_time(), env)
    assert row["peak_rss_mb"] > 0 and row["element_cpu_s"] >= 0 and row["head"] == "abc1234" and row["x"] == 1
    assert row["cpu_model"] and row["env"] == env
    path = G.write_row(str(tmp_path), row)
    assert os.listdir(tmp_path) == ["cn101.json"] and json.load(open(path))["env"]["ok"] is False


def test_the_env_check_reads_this_interpreter_against_uv_lock():
    """On the Mac's project venv (pinned) the check is clean; it names each problem otherwise."""
    env = G.env_check()
    assert env["python"] == A5.runtime_pins()["python"]
    assert env["ok"] is (env["problems"] == [])


def test_an_unbuilt_element_exits_naming_its_task():
    with pytest.raises(SystemExit, match="T058"):
        G._todo("tau")({}, "cn101", "/tmp")


def test_the_wexac_ledger_is_008s_and_counts_in_the_spec_total(monkeypatch, tmp_path):
    monkeypatch.setattr(ACC, "GATE", str(tmp_path))
    ACC.ledger_add("T", {"wave": 1, "element_cpu_s": 7200.0})
    assert ACC.ledger_spent_h("T") == pytest.approx(2.0)
    assert L.wexac_spent_h(tmp_path) == pytest.approx(2.0)
    assert L.GATE.endswith(os.path.join("results", "gate_008"))


def test_a_wave_past_the_cap_is_never_submitted(monkeypatch, tmp_path):
    """run_waves checks the cell's spend plus the wave's expected CPU against the cap before submitting."""
    monkeypatch.setattr(ACC, "GATE", str(tmp_path))
    monkeypatch.setattr(ACC, "fetch_rows", lambda paths, local: None)
    monkeypatch.setattr(ACC, "_remote", lambda cmd: pytest.fail(f"contacted WEXAC: {cmd}"))
    plan = {"waves": [["cn101", "cn202"]], "expected_s": {"cn101": 5400.0, "cn202": 5400.0}}
    budget = A5.Budget("tau", 2.5)
    out = ACC.run_waves("tau", plan, "abc1234def", PATHS, str(tmp_path), budget, rundir=str(tmp_path))
    assert out["stopped"] and budget.capped and out["waves"] == []


# ------------------------------------------------------------------------------- the CLI compare call (T038, T040)
E2E = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)


def test_two_results_equal_except_timing_are_the_same_content():
    r = json.load(open(E2E))["result"]
    other = json.loads(json.dumps(r))
    for h in other["hypotheses"].values():
        h["cpu_s"] = (h.get("cpu_s") or 0.0) + 17.0
    other["leverage"]["arm"]["setup_cpu_s"] = 1.0
    assert G.same_content(r, other) is None


def test_one_changed_number_is_a_difference():
    r = json.load(open(E2E))["result"]
    other = json.loads(json.dumps(r))
    other["decision"]["omnibus"]["Lambda"] += 1e-12
    d = G.same_content(r, other)
    assert d is not None and d.startswith(".decision.omnibus.Lambda")
    gone = json.loads(json.dumps(r))
    del gone["coverage"]
    assert "coverage" in G.same_content(r, gone)


def test_the_stored_result_round_trips_byte_stable():
    from sraging.compare.result import ComparisonResult
    r = json.load(open(E2E))["result"]
    text = ComparisonResult.from_dict(r).to_json()
    assert ComparisonResult.from_json(text).to_json() == text
    assert G.same_content(json.loads(text), r) is None


def test_the_compare_cli_element_runs_the_cli_and_carries_its_json(tmp_path, monkeypatch):
    """The element with compare() patched: pins checked, cohorts named by stem, the CLI's JSON in the row; a moved
    dataset fits nothing."""
    import hashlib
    import sraging.compare as C
    from sraging.compare.result import ComparisonResult
    data = tmp_path / "data"
    data.mkdir()
    (data / "ctl.csv").write_text("death times,events\n300,1\n500,1\n700,0\n")
    (data / "arm.csv").write_text("death times,events\n350,1\n650,0\n")
    sha = {f: hashlib.sha256((data / f).read_bytes()).hexdigest() for f in ("ctl.csv", "arm.csv")}
    seen = {}

    def fake(control, arm, *more, window, **options):
        seen.update(names=(control.name, arm.name), window=window, options=options)
        return ComparisonResult.from_dict(json.load(open(E2E))["result"])
    monkeypatch.setattr(C, "compare", fake)
    panel = {"calls": {"arm_fixture": {
        "control": {"file": "ctl.csv", "sha256": sha["ctl.csv"], "name": "control_fixture"},
        "arm": {"file": "arm.csv", "sha256": sha["arm.csv"], "name": "arm_fixture"},
        "options": ["--delta", "1", "--time-unit", "days", "--window", "273.9375"]}}}
    row = G.compare_cli_element(panel, "arm_fixture", str(data))
    assert row["status"] == "ok" and row["returncode"] == 0
    assert seen["names"] == ("control_fixture", "arm_fixture") and seen["window"] == (273.9375, None)
    assert row["stdout"][0].startswith("experimental:")
    assert G.same_content(row["result"], json.load(open(E2E))["result"]) is None
    assert row["argv"][2] == "control_fixture.csv"
    panel["calls"]["arm_fixture"]["arm"]["sha256"] = "0" * 64
    bad = G.compare_cli_element(panel, "arm_fixture", str(data))
    assert bad["status"] == "pin_mismatch" and bad["role"] == "arm"
