"""Spec 008's CPU ledgers and budget gate (tools/ledger_008.py; FR-002, SC-008; research R18; tasks T002).

The ledger refuses a planted over-budget ledger (V) before it is trusted, reads both totals, charges a dead entry from
wall time and a dev run, caps each cell from rules_008.toml, and refuses an H or A cell Naveh has not approved.
"""
import json
import os
import subprocess
import sys
import time
import tomllib

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import ledger_008 as L  # noqa: E402

RULES = {"budget": {"mac": 16.0, "wexac": 6.0},
         "caps": {"B": 3.5, "R": 8.2, "E": 3.4, "L": 1.5, "U": 1.25, "T": 4.0, "C": 1.25, "H": 2.6, "A": 1.3},
         "approved": {"H-p01": "Naveh 2026-12-20: p01's cohort, H at the default cap",
                      "H-p02": {"cap": 3.0, "naveh_ok": "Naveh 2026-12-21: p02's cohort is larger"}}}


def closed(path, cell, cpu_h, *, dev=False, eid=None):
    eid = eid or f"{cell}-{cpu_h}-{time.time_ns()}"
    t = 1_700_000_000.0
    with open(path, "a") as f:
        f.write(json.dumps({"event": "open", "id": eid, "pid": 1, "host": "planted", "cell": cell, "dev": dev,
                            "start": t}) + "\n")
        f.write(json.dumps({"event": "close", "id": eid, "end": t + 10, "cpu_s": cpu_h * 3600.0}) + "\n")


def wave_ledger(gate, cell, *cpu_h):
    os.makedirs(gate, exist_ok=True)
    with open(os.path.join(gate, f"{cell}_ledger.json"), "w") as f:
        json.dump({"waves": [{"element_cpu_s": h * 3600.0} for h in cpu_h]}, f)


def test_a_planted_over_budget_ledger_is_refused(tmp_path):
    """The plant (V): closed entries totalling 16.5 Mac CPU-h make the gate refuse any further Mac work; 15.9 does
    not."""
    p = tmp_path / "mac_ledger.jsonl"
    closed(p, "R", 8.0)
    closed(p, "B", 3.4)
    closed(p, "E", 3.3)
    closed(p, "L", 1.2)
    assert L.mac_spent_h(p) == pytest.approx(15.9)
    assert L.spec_allows("mac", 0.01, rules=RULES, mac_path=p, gate=tmp_path / "g")
    closed(p, "U", 0.6)
    assert not L.spec_allows("mac", 0.01, rules=RULES, mac_path=p, gate=tmp_path / "g")
    with pytest.raises(L.BudgetExceeded, match="ask Naveh"):
        with L.charged("U", path=p, rules=RULES):
            pass


def test_spec_allows_reads_both_totals(tmp_path):
    """WEXAC from gate_008/<cell>_ledger.json, Mac from the Mac ledger; each against its own [budget] line."""
    g, p = tmp_path / "gate_008", tmp_path / "mac_ledger.jsonl"
    wave_ledger(g, "T", 2.0, 1.5)
    wave_ledger(g, "C", 0.8)
    assert L.wexac_spent_h(g) == pytest.approx(4.3)
    assert L.spec_allows("wexac", 1.7, rules=RULES, mac_path=p, gate=g)
    assert not L.spec_allows("wexac", 1.8, rules=RULES, mac_path=p, gate=g)
    assert L.spec_allows("mac", 15.9, rules=RULES, mac_path=p, gate=g)
    with pytest.raises(ValueError, match="mac.*wexac"):
        L.spec_allows("cloud", 0.1, rules=RULES, mac_path=p, gate=g)


def test_a_dead_entry_is_charged_from_wall_time(tmp_path):
    """An entry whose process died without closing is charged its last heartbeat minus its start (charged_from
    "wall")."""
    proc = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead_pid = int(proc.stdout)
    p = tmp_path / "mac_ledger.jsonl"
    t = 1_700_000_000.0
    with open(p, "w") as f:
        f.write(json.dumps({"event": "open", "id": "k", "pid": dead_pid, "host": L.HOST, "cell": "E",
                            "dev": False, "start": t}) + "\n")
        f.write(json.dumps({"event": "beat", "id": "k", "t": t + 1800}) + "\n")
        f.write(json.dumps({"event": "beat", "id": "k", "t": t + 3600}) + "\n")
    (e,) = L.mac_entries(p)
    assert e["charged_from"] == "wall" and e["cpu_h"] == pytest.approx(1.0)
    assert L.cell_spent_h("E", mac_path=p) == pytest.approx(1.0)


def test_a_dev_run_is_charged_and_closed_with_its_cpu(tmp_path):
    p = tmp_path / "mac_ledger.jsonl"
    with L.charged("B", dev=True, path=p, rules=RULES, note="a dev run"):
        sum(i * i for i in range(200_000))
    (e,) = L.mac_entries(p)
    assert e["dev"] is True and e["cell"] == "B" and e["charged_from"] == "cpu" and e["cpu_h"] > 0
    assert e["note"] == "a dev run"


def test_caps_come_from_the_rules_and_a_cell_at_its_cap_starts_nothing(tmp_path):
    """Each cell's cap is rules_008.toml's; a Mac cell already at 100 % of its cap is refused (Naveh is asked)."""
    p = tmp_path / "mac_ledger.jsonl"
    assert L.cap_of("B", rules=RULES) == 3.5 and L.cap_of("U", rules=RULES) == 1.25
    closed(p, "U", 1.25)
    assert not L.cell_allows("U", 1e-9, rules=RULES, mac_path=p)
    assert L.cell_allows("B", 3.4, rules=RULES, mac_path=p)
    with pytest.raises(L.BudgetExceeded, match="U.*cap 1.25"):
        with L.charged("U", path=p, rules=RULES):
            pass


def test_h_and_a_cells_are_per_cohort_and_need_naveh(tmp_path):
    """H-<pseudonym> and A-<session> cells take [caps].H and [caps].A each, or the cap Naveh set; one not listed in
    [approved] is refused by name; an unknown cell name is refused (no uncapped cell)."""
    p = tmp_path / "mac_ledger.jsonl"
    assert L.cap_of("H-p01", rules=RULES) == 2.6
    assert L.cap_of("H-p02", rules=RULES) == 3.0
    with pytest.raises(L.NotApproved, match="H-p03.*approved"):
        L.cap_of("H-p03", rules=RULES)
    with pytest.raises(L.NotApproved, match="A-p01"):
        L.cap_of("A-p01", rules=RULES)
    with pytest.raises(ValueError, match="unknown cell 'dev'"):
        L.cap_of("dev", rules=RULES)
    with pytest.raises(L.NotApproved):
        with L.charged("H-p03", path=p, rules=RULES):
            pass
    closed(p, "H-p01", 2.0)
    assert L.cell_allows("H-p01", 0.5, rules=RULES, mac_path=p)
    assert not L.cell_allows("H-p01", 0.7, rules=RULES, mac_path=p)


def test_wexac_cells_are_capped_from_their_wave_ledgers(tmp_path):
    g = tmp_path / "gate_008"
    wave_ledger(g, "T", 3.0)
    assert L.cell_spent_h("T", gate=g) == pytest.approx(3.0)
    assert L.cell_allows("T", 0.9, rules=RULES, gate=g) and not L.cell_allows("T", 1.1, rules=RULES, gate=g)


def test_the_committed_rules_file_is_the_data_models():
    """rules_008.toml as data-model.md: [budget] mac 16, wexac 6; [caps] B R E L U T C H A; [approved] present; [exit]
    present (frozen at T064). Re-registered since, each in results/freeze_008.json with Naveh's words: E 4.8, T 5.9,
    WEXAC 8 (2026-12-10, the strict re-run of P1 and P2); L 4.0 and the Mac 18 (2026-12-13, the rehearsal's fits with
    combinations); E 7.0, T 7.9, B 4.0, the Mac 20 and WEXAC 10 (2026-12-14, rc3's P2, P1 and P3); then E 7.2, B 5.0,
    the Mac 21.5, and T070's H 2.8 and A 5.2 (2026-12-14)."""
    with open(os.path.join(L.REPO, L.RULES_REL), "rb") as f:
        r = tomllib.load(f)
    assert r["budget"] == {"mac": 21.5, "wexac": 10.0}
    assert r["caps"] == {**RULES["caps"], "E": 7.2, "T": 7.9, "L": 4.0, "B": 5.0, "H": 2.8, "A": 5.2}
    assert r["exit"]["frozen"] is True
    assert "approved" in r and "exit" in r
    assert L.MAC_LEDGER.endswith(os.path.join("results", "gate_008", "mac_ledger.jsonl"))


def test_every_reader_defaults_to_008s_ledger(tmp_path, monkeypatch):
    """The plant: 007's functions default to 007's ledger (11 Mac CPU-h at its close); 008's wrappers must not read it."""
    import inspect
    for fn in (L.mac_entries, L.mac_spent_h, L.mac_cell_spent_h, L.record_external):
        assert inspect.signature(fn).parameters["path"].default == L.MAC_LEDGER, fn.__name__
    assert L.MAC_LEDGER != L.L7.MAC_LEDGER
    p = tmp_path / "mac_ledger.jsonl"
    L.record_external("B", 36.0, "a measured run", dev=True, path=p)
    assert L.mac_spent_h(p) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="unknown cell"):
        L.record_external("dev", 1.0, "no such cell", path=p)
