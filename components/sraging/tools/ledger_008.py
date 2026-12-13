"""Spec 008's CPU ledgers and budget gate (FR-002, SC-008; research R18; tasks T002).

`ledger_007`'s functions with 008's paths: the Mac ledger is `results/gate_008/mac_ledger.jsonl` (append-only JSON
lines: open, beat, close; a dead entry is charged its last heartbeat minus its start, `charged_from = "wall"`), the WEXAC
side every `results/gate_008/<cell>_ledger.json` wave ledger. `ledger_007.py` is not edited (007's results test is
bounded at its merge); where 007 binds a constant, this module wraps it.

- **The totals** are `tests/acceptance/rules_008.toml [budget]`: `mac` and `wexac`, in CPU-h (16 and 6 until the
  rehearsal re-prices them, Naveh's Dl). `spec_allows(where, h)` reads both.
- **The cells** are `[caps]`: B, R, E, L, U (Mac); T, C (WEXAC); `H-<pseudonym>` (Mac) and `A-<session>` (WEXAC) take
  `[caps].H` and `[caps].A` each, or the cap Naveh set, and only once `[approved]` lists them (Naveh names the testers
  and asks each adjudication). An unknown cell name is refused: there is no uncapped cell.
- **`charged(cell)`** refuses to start when the Mac total is at its bound or the cell is at its cap (a cell at 100 %
  stops and Naveh is asked).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ledger_007 as L7  # noqa: E402

REPO = L7.REPO
RULES_REL = "tests/acceptance/rules_008.toml"
GATE = os.path.join(REPO, "tests", "acceptance", "results", "gate_008")
MAC_LEDGER = os.path.join(GATE, "mac_ledger.jsonl")
HOST = L7.HOST
MAC_CELLS = ("B", "R", "E", "L", "U")
WEXAC_CELLS = ("T", "C")
PER_ITEM = {"H": "mac", "A": "wexac"}             # H-<pseudonym>, A-<session>

BudgetExceeded = L7.BudgetExceeded


# 007's functions take 007's ledger as their default path; every one used here defaults to 008's
def mac_entries(path=MAC_LEDGER, *, now=None) -> list[dict]:
    return L7.mac_entries(path, now=now)


def mac_spent_h(path=MAC_LEDGER) -> float:
    return L7.mac_spent_h(path)


def mac_cell_spent_h(cell, path=MAC_LEDGER) -> float:
    return L7.mac_cell_spent_h(cell, path)


def record_external(cell: str, cpu_s: float, note: str, *, dev=False, path=MAC_LEDGER):
    where_of(cell)
    return L7.record_external(cell, cpu_s, note, dev=dev, path=path)


class NotApproved(BudgetExceeded):
    """An H or A cell that rules_008.toml [approved] does not list: Naveh sets H per cohort and asks each A."""


def rules(path=None) -> dict:
    return L7.rules(path or os.path.join(REPO, RULES_REL))


def wexac_spent_h(gate=GATE) -> float:
    return L7.wexac_spent_h(gate)


def where_of(cell: str) -> str:
    """"mac" or "wexac" for a cell name; ValueError for a name no rule knows."""
    if cell in MAC_CELLS:
        return "mac"
    if cell in WEXAC_CELLS:
        return "wexac"
    head, sep, item = cell.partition("-")
    if sep and item and head in PER_ITEM:
        return PER_ITEM[head]
    raise ValueError(f"unknown cell {cell!r}: rules_008.toml's cells are {', '.join(MAC_CELLS + WEXAC_CELLS)}, "
                     f"H-<pseudonym> and A-<session>")


def cap_of(cell: str, *, rules=None) -> float:
    """The cell's cap in CPU-h: [caps][cell]; for H-/A- cells the cap Naveh set in [approved], else [caps].H or .A."""
    r = rules if rules is not None else globals()["rules"]()
    where_of(cell)
    caps = r.get("caps") or {}
    head = cell.partition("-")[0]
    if head in PER_ITEM and "-" in cell:
        ok = (r.get("approved") or {}).get(cell)
        if ok is None:
            raise NotApproved(f"cell {cell!r} is not in rules_008.toml [approved]: Naveh sets each "
                              f"{'H (per tester cohort)' if head == 'H' else 'A (per adjudication)'} first")
        if isinstance(ok, dict) and "cap" in ok:
            return float(ok["cap"])
        return float(caps[head])
    return float(caps[cell])


def cell_spent_h(cell: str, *, mac_path=MAC_LEDGER, gate=GATE) -> float:
    """A Mac cell's ledger spend, or a WEXAC cell's waves (gate_008/<cell>_ledger.json)."""
    if where_of(cell) == "mac":
        return mac_cell_spent_h(cell, mac_path)
    import json
    p = os.path.join(os.fspath(gate), f"{cell}_ledger.json")
    if not os.path.exists(p):
        return 0.0
    return sum(w["element_cpu_s"] for w in json.load(open(p))["waves"]) / 3600.0


def spec_allows(where: str, h: float, *, rules=None, mac_path=MAC_LEDGER, gate=GATE) -> bool:
    """True when `where`'s spent total plus `h` stays within rules_008.toml [budget] (`mac` or `wexac`, CPU-h)."""
    if where not in ("mac", "wexac"):
        raise ValueError(f"spec_allows: where is 'mac' or 'wexac', not {where!r}")
    r = rules if rules is not None else globals()["rules"]()
    bound = float(r["budget"][where])
    spent = mac_spent_h(mac_path) if where == "mac" else wexac_spent_h(gate)
    return spent + h <= bound


def cell_allows(cell: str, h: float, *, rules=None, mac_path=MAC_LEDGER, gate=GATE) -> bool:
    """The cell's spend plus `h` within its cap."""
    return cell_spent_h(cell, mac_path=mac_path, gate=gate) + h <= cap_of(cell, rules=rules)


class charged(L7.charged):
    """`with charged("E") as c:` -- a Mac run on 008's ledger. Refuses to start when the Mac total is at its bound
    (rules_008.toml [budget] mac), when the cell is at its cap, or when an H cell is not approved."""

    def __init__(self, cell, *, dev=False, path=MAC_LEDGER, rules=None, beat_s=60.0, note=""):
        super().__init__(cell, dev=dev, path=path, rules=rules, beat_s=beat_s, note=note)

    def __enter__(self):
        r = self._rules if self._rules is not None else rules()
        if where_of(self.cell) != "mac":
            raise ValueError(f"cell {self.cell!r} is a WEXAC cell: its CPU goes on gate_008/{self.cell}_ledger.json")
        cap = cap_of(self.cell, rules=r)                              # NotApproved for an unlisted H cell
        if not spec_allows("mac", 1e-9, rules=r, mac_path=self.path):
            raise BudgetExceeded(f"mac total {mac_spent_h(self.path):.2f} CPU-h is at its bound "
                                 f"{float(r['budget']['mac'])} (rules_008.toml [budget]); ask Naveh")
        if not cell_allows(self.cell, 1e-9, rules=r, mac_path=self.path):
            raise BudgetExceeded(f"cell {self.cell} has spent {cell_spent_h(self.cell, mac_path=self.path):.2f} of "
                                 f"its cap {cap:g} CPU-h (rules_008.toml [caps]); ask Naveh")
        self._rules = {**r, "budget": {**r["budget"], "mac_cpu_h": r["budget"]["mac"]}}   # 007's key, for its check
        return super().__enter__()
