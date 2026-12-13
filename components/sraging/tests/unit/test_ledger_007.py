"""Spec 007's CPU ledgers and budget gate (tools/ledger_007.py; FR-032, FR-033; research R14; tasks T002).

No tool read `[budget] mac_cpu_h` through spec 006b (gate M9), and every spec since 004 but 005 overran its Mac line.
These tests show the gate refusing a planted over-budget ledger (V) before it is trusted.
"""
import json
import os
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import ledger_007 as L  # noqa: E402

RULES = {"budget": {"wexac_cpu_h": 80.0, "mac_cpu_h": 12.0},
         "caps": {"f0": 1.0, "known": 3.2, "unchanged": 2.1, "dev": 6.0, "k2": 3.0, "k3": 1.5, "k1": 18.0, "n0": 85.0,
                  "parity": 15.0, "n1": 250.0, "e2e": 5.0}}


def closed(path, cell, cpu_h, *, dev=False, eid=None):
    eid = eid or f"{cell}-{cpu_h}-{time.time_ns()}"
    t = 1_700_000_000.0
    with open(path, "a") as f:
        f.write(json.dumps({"event": "open", "id": eid, "pid": 1, "host": "planted", "cell": cell, "dev": dev,
                            "start": t}) + "\n")
        f.write(json.dumps({"event": "close", "id": eid, "end": t + 10, "cpu_s": cpu_h * 3600.0}) + "\n")


def test_a_planted_over_budget_ledger_is_refused(tmp_path):
    """The plant (V): closed entries totalling 12.5 Mac CPU-h make the gate refuse any further Mac work; 11.9 does
    not."""
    p = tmp_path / "mac_ledger.jsonl"
    closed(p, "known", 6.0)
    closed(p, "dev", 5.9)
    assert L.spec_allows("mac", 0.01, rules=RULES, mac_path=p)
    closed(p, "unchanged", 0.6)
    assert L.mac_spent_h(p) == pytest.approx(12.5)
    assert not L.spec_allows("mac", 0.01, rules=RULES, mac_path=p)


def test_a_dead_entry_is_charged_from_wall_time(tmp_path):
    """An entry whose process died without closing (a killed attempt) is charged its last heartbeat minus its start,
    marked charged_from = "wall" (006b lost about 4.8 Mac CPU-h this way, unrecorded)."""
    proc = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead_pid = int(proc.stdout)
    p = tmp_path / "mac_ledger.jsonl"
    t = 1_700_000_000.0
    with open(p, "w") as f:
        f.write(json.dumps({"event": "open", "id": "k", "pid": dead_pid, "host": L.HOST, "cell": "known",
                            "dev": False, "start": t}) + "\n")
        f.write(json.dumps({"event": "beat", "id": "k", "t": t + 1800}) + "\n")
        f.write(json.dumps({"event": "beat", "id": "k", "t": t + 3600}) + "\n")
    (e,) = L.mac_entries(p)
    assert e["charged_from"] == "wall" and e["cpu_h"] == pytest.approx(1.0)
    assert L.mac_cell_spent_h("known", p) == pytest.approx(1.0)


def test_a_dev_run_is_charged_and_closed_with_its_cpu(tmp_path):
    """`charged(..., dev=True)` writes an open entry, heartbeats, and closes with the process's CPU; the spend counts
    in the Mac total like any other run."""
    p = tmp_path / "mac_ledger.jsonl"
    with L.charged("dev", dev=True, path=p, rules=RULES, beat_s=0.02) as c:
        x = 0
        t0 = time.process_time()
        while time.process_time() - t0 < 0.15:
            x += 1
        time.sleep(0.08)
        assert c.spent_h > 0
    (e,) = L.mac_entries(p)
    assert e["dev"] and e["charged_from"] == "cpu" and e["cpu_h"] * 3600 >= 0.15
    assert e["beats"] >= 1
    assert L.mac_spent_h(p) == pytest.approx(e["cpu_h"])


def test_charged_refuses_to_start_over_the_mac_budget(tmp_path):
    """The enforcement point: once the Mac total is at its bound, no new Mac run starts, and the refusal names the
    totals."""
    p = tmp_path / "mac_ledger.jsonl"
    closed(p, "dev", 12.0)
    with pytest.raises(L.BudgetExceeded, match=r"mac.*12\.0"):
        with L.charged("known", path=p, rules=RULES):
            pass
    assert len(L.mac_entries(p)) == 1


def test_the_wexac_side_sums_every_cells_wave_ledger(tmp_path):
    """WEXAC spend is every cell's gate ledger (006b's format: waves with element_cpu_s), every wave of every
    attempt."""
    for cell, waves in (("n0", [3600.0, 7200.0]), ("k2", [1800.0])):
        json.dump({"phase": cell, "waves": [{"element_cpu_s": w} for w in waves]},
                  open(tmp_path / f"{cell}_ledger.json", "w"))
    assert L.wexac_spent_h(tmp_path) == pytest.approx(3.5)
    assert L.spec_allows("wexac", 76.5, rules=RULES, gate=tmp_path)
    assert not L.spec_allows("wexac", 76.6, rules=RULES, gate=tmp_path)


def test_mac_caps_are_checked_per_record(tmp_path):
    """A cell's own cap is read against that cell's Mac spend: known at 3.15 of 3.2 cannot take 0.1 more."""
    p = tmp_path / "mac_ledger.jsonl"
    closed(p, "known", 3.15)
    assert not L.cell_allows("known", 0.1, rules=RULES, mac_path=p)
    assert L.cell_allows("known", 0.04, rules=RULES, mac_path=p)
    assert L.cell_allows("f0", 0.5, rules=RULES, mac_path=p)


def test_an_external_run_is_recorded_with_its_measured_cpu(tmp_path):
    """A run measured outside the ledger (T001's results suites ran before it existed) is entered with its measured
    CPU and a note."""
    p = tmp_path / "mac_ledger.jsonl"
    L.record_external("f0", 403.6, "T001: test_results_007 + 006b, measured by /usr/bin/time", path=p)
    (e,) = L.mac_entries(p)
    assert e["cell"] == "f0" and e["cpu_h"] == pytest.approx(403.6 / 3600) and e["note"].startswith("T001")


def test_the_rules_file_carries_the_frozen_totals_and_the_caps():
    """rules_007.toml's [budget]: WEXAC 80 -> 95 (Naveh 2026-12-01, T048) -> 115 (2026-12-02, T048: finish n0) -> 360
    (2026-12-05, T049: N1 at 250) and Mac 12; its caps as re-registered (n0 60 -> 85; n1 250; 2026-12-05, T057: e2e 5,
    unchanged 1.25 -> 2.1). Since T057 the Mac caps sum to 12.3, past the Mac bound of 12, as the WEXAC caps may: spend
    is gated by the total (spec_allows; charged refuses a run once the Mac total is spent)."""
    r = L.rules()
    assert r["budget"] == {"wexac_cpu_h": 360.0, "mac_cpu_h": 12.0}
    assert r["caps"] == RULES["caps"]
    mac = sum(r["caps"][c] for c in ("f0", "known", "unchanged", "dev"))
    assert mac == pytest.approx(12.3) and r["budget"]["mac_cpu_h"] == 12.0


def test_ledger_run_charges_its_child_and_returns_its_exit_code(monkeypatch, tmp_path):
    """tools/ledger_run.py: the wrapped command's CPU lands on the ledger as a finished child's; its exit code is
    returned."""
    import ledger_run as R
    p = tmp_path / "mac_ledger.jsonl"
    monkeypatch.setattr(L, "MAC_LEDGER", str(p))
    burn = "import time; t = time.process_time()\nwhile time.process_time() - t < 0.2: pass\nraise SystemExit(3)"
    assert R.main(["dev", "--dev", "--", sys.executable, "-c", burn]) == 3
    (e,) = L.mac_entries(p)
    assert e["dev"] and e["cell"] == "dev" and e["cpu_h"] * 3600 >= 0.2
