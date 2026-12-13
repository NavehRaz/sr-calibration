"""Spec 007's CPU ledgers and budget gate (FR-032, FR-033; research R14; tasks T002).

No tool read `[budget] mac_cpu_h` through spec 006b (seed gate M9): dev runs went unrecorded and killed attempts were
charged by hand afterwards. Here every Mac run, dev scripts included, goes through `charged(cell)`:

- **The Mac ledger** (`results/gate_007/mac_ledger.jsonl`) is append-only JSON lines: an `open` event (id, pid, host,
  cell, dev, start), `beat` events every `beat_s` seconds from a daemon thread, and a `close` event with the run's CPU
  (process + finished children, as 005's Budget counts). An entry whose process died without closing is charged its
  last heartbeat minus its start, marked `charged_from = "wall"`.
- **The WEXAC side** is every cell's wave ledger (`results/gate_007/<cell>_ledger.json`, 006b's format: each wave's
  `element_cpu_s`, the larger of LSF's and the elements' own count).
- **The gate:** `spec_allows(where, h)` refuses when the spent total plus `h` exceeds `[budget]` in
  `tests/acceptance/rules_007.toml` (WEXAC 80 and Mac 12 until N0 re-prices, Naveh's Dn); `cell_allows` checks one
  cell's own cap against its Mac spend (per record). `charged` refuses to start once the Mac total is at its bound.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import threading
import time
import tomllib
import uuid

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RULES_REL = "tests/acceptance/rules_007.toml"
GATE = os.path.join(REPO, "tests", "acceptance", "results", "gate_007")
MAC_LEDGER = os.path.join(GATE, "mac_ledger.jsonl")
HOST = platform.node()
_LOCK = threading.Lock()


class BudgetExceeded(RuntimeError):
    """A run refused because the spec's total (or a cell's cap) would be exceeded; Naveh decides what happens next."""


def rules(path=None) -> dict:
    with open(path or os.path.join(REPO, RULES_REL), "rb") as f:
        return tomllib.load(f)


def _append(path, event: dict):
    os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
    line = json.dumps(event, sort_keys=True) + "\n"
    with _LOCK, open(path, "a") as f:
        f.write(line)
        f.flush()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def mac_entries(path=MAC_LEDGER, *, now=None) -> list[dict]:
    """The ledger folded into one dict per run: its open fields, `beats`, `end`, and `cpu_h` with `charged_from`
    ("cpu" when closed, "wall" when its process is gone without a close, "running" while it is alive)."""
    if not os.path.exists(path):
        return []
    runs: dict[str, dict] = {}
    for line in open(path):
        if not line.strip():
            continue
        ev = json.loads(line)
        kind, eid = ev.pop("event"), ev.pop("id")
        if kind in ("open", "external"):
            runs[eid] = {**ev, "id": eid, "beats": 0, "last": ev.get("start")}
            if kind == "external":
                runs[eid].update(cpu_h=ev["cpu_s"] / 3600.0, charged_from="cpu", end=ev.get("start"))
        elif kind == "beat" and eid in runs:
            runs[eid]["beats"] += 1
            runs[eid]["last"] = ev["t"]
        elif kind == "close" and eid in runs:
            runs[eid].update(end=ev["end"], cpu_h=ev["cpu_s"] / 3600.0, charged_from="cpu")
    now = time.time() if now is None else now
    for r in runs.values():
        if "charged_from" in r:
            continue
        alive = r.get("host") == HOST and _pid_alive(r["pid"])
        r["charged_from"] = "running" if alive else "wall"
        r["cpu_h"] = max(0.0, ((now if alive else r["last"]) - r["start"]) / 3600.0)
    return list(runs.values())


def mac_spent_h(path=MAC_LEDGER) -> float:
    return sum(r["cpu_h"] for r in mac_entries(path))


def mac_cell_spent_h(cell, path=MAC_LEDGER) -> float:
    return sum(r["cpu_h"] for r in mac_entries(path) if r["cell"] == cell)


def wexac_spent_h(gate=GATE) -> float:
    """Every WEXAC cell's waves, every attempt and head (FR-033)."""
    gate = os.fspath(gate)
    if not os.path.isdir(gate):
        return 0.0
    total = 0.0
    for name in sorted(os.listdir(gate)):
        if name.endswith("_ledger.json"):
            total += sum(w["element_cpu_s"] for w in json.load(open(os.path.join(gate, name)))["waves"])
    return total / 3600.0


def spec_allows(where: str, h: float, *, rules=None, mac_path=MAC_LEDGER, gate=GATE) -> bool:
    """True when `where`'s spent total plus `h` stays within rules_007.toml's [budget] ("mac" or "wexac")."""
    r = rules if rules is not None else globals()["rules"]()
    bound = (r.get("budget") or {}).get(f"{where}_cpu_h")
    if bound is None:
        return True
    spent = mac_spent_h(mac_path) if where == "mac" else wexac_spent_h(gate)
    return spent + h <= float(bound)


def cell_allows(cell: str, h: float, *, rules=None, mac_path=MAC_LEDGER) -> bool:
    """One Mac cell's own cap against its spend so far (Mac caps are checked per record)."""
    r = rules if rules is not None else globals()["rules"]()
    cap = (r.get("caps") or {}).get(cell)
    return cap is None or mac_cell_spent_h(cell, mac_path) + h <= float(cap)


def record_external(cell: str, cpu_s: float, note: str, *, dev=False, path=MAC_LEDGER):
    """A Mac run measured outside the ledger, entered with its measured CPU (e.g. a run before the ledger existed)."""
    _append(path, {"event": "external", "id": uuid.uuid4().hex, "pid": os.getpid(), "host": HOST, "cell": cell,
                   "dev": dev, "start": time.time(), "cpu_s": float(cpu_s), "note": note})


def _children_cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


class charged:
    """`with charged("known") as c:` -- a Mac run on the ledger. Refuses to start when the Mac total is already at its
    bound; heartbeats every `beat_s`; closes with this process's CPU plus its finished children's since entry."""

    def __init__(self, cell, *, dev=False, path=MAC_LEDGER, rules=None, beat_s=60.0, note=""):
        self.cell, self.dev, self.path, self.beat_s, self.note = cell, dev, path, beat_s, note
        self._rules = rules
        self.id = uuid.uuid4().hex
        self._stop = threading.Event()

    @property
    def spent_h(self) -> float:
        return (time.process_time() - self.c0 + _children_cpu_s() - self.k0) / 3600.0

    def _beat(self):
        while not self._stop.wait(self.beat_s):
            _append(self.path, {"event": "beat", "id": self.id, "t": time.time()})

    def __enter__(self):
        r = self._rules if self._rules is not None else rules()
        if not spec_allows("mac", 1e-9, rules=r, mac_path=self.path):      # at the bound is over it: nothing starts
            raise BudgetExceeded(f"mac total {mac_spent_h(self.path):.2f} CPU-h is at its bound "
                                 f"{float(r['budget']['mac_cpu_h'])} (rules_007.toml [budget]); ask Naveh")
        self.c0, self.k0 = time.process_time(), _children_cpu_s()
        _append(self.path, {"event": "open", "id": self.id, "pid": os.getpid(), "host": HOST, "cell": self.cell,
                            "dev": self.dev, "start": time.time(), "note": self.note})
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        _append(self.path, {"event": "close", "id": self.id, "end": time.time(),
                            "cpu_s": (time.process_time() - self.c0) + (_children_cpu_s() - self.k0)})
        return False
