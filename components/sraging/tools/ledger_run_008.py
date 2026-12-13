"""Run one command on spec 008's Mac ledger (tasks T002; FR-002): `tools/ledger_run_008.py <cell> [--dev] -- <cmd ...>`.

The command runs as a child of a `ledger_008.charged(cell)` entry, so its CPU (a finished child's, as 005's Budget
counts) is charged; a run killed before it closes is charged from its heartbeats. Every Mac pytest run and dev script of
spec 008 goes through it (or through tools/acceptance_008.py, which charges itself). The exit code is the command's.
"""
from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ledger_008 as L  # noqa: E402


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv or argv.index("--") == 0:
        sys.exit("usage: tools/ledger_run_008.py <cell> [--dev] -- <cmd ...>")
    i = argv.index("--")
    opts, cmd = argv[:i], argv[i + 1:]
    cell, dev = opts[0], "--dev" in opts[1:]
    try:
        with L.charged(cell, dev=dev, path=L.MAC_LEDGER, note=" ".join(cmd)[:200]):
            return subprocess.run(cmd).returncode
    except L.BudgetExceeded as e:
        sys.exit(f"refused: {e}")


if __name__ == "__main__":
    sys.exit(main())
