"""Spec 008's WEXAC elements (tasks T004, T040, T058, T073; research R9, R11, R19).

    ~/sraging_cov003/venv/bin/python tools/gate_008.py element <mode> --panel P --wave W --index I --data D --out O

One array element does one item of its cell (a τ fit on one CPU model, the CLI compare call, an adjudication refit) and
writes exactly one row file, `<out>/<id>.json` (WEXAC's file rule: one results file per element; its log is the `-o`
file only). Every row carries the head it ran at, its own CPU, its peak resident memory, the host, the CPU model and
the node's environment checked against uv.lock (Python 3.14.6, JAX 0.11.1, ...), so a fit on an unpinned node is seen
in its own row. The modes are stubs until their tasks land.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import resource  # noqa: E402


# gate_007's row helpers, copied: tools/gate_007.py is held back from the release with 007's evidence (Naveh
# 2026-12-09, T043), and this element must run from the released tree.
def peak_rss_mb() -> float:
    """This process's peak resident set, in MB (ru_maxrss is bytes on macOS, kilobytes on Linux)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0


def cpu_model() -> str:
    try:
        return next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "?")
    except OSError:
        return platform.processor() or "?"


def write_row(out_dir, row: dict) -> str:
    """Atomically write the element's one row file."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{row['id']}.json")
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(row, f, indent=1, allow_nan=True)
        f.write("\n")
    os.replace(tmp, path)
    return path

#: the task that builds each element mode (tasks.md)
MODE_TASK = {"tau": "T058", "compare_cli": "T040", "adjudicate": "T073"}


def env_check() -> dict:
    """This node's Python and runtime packages against uv.lock (acceptance_005's pins): {"ok", "problems", "python"}."""
    import importlib.metadata as m

    import acceptance_005 as A5
    freeze = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in m.distributions()))
    probs = A5.runtime_problems(freeze, platform.python_version(), A5.runtime_pins())
    return {"ok": probs == [], "problems": probs, "python": platform.python_version()}


def element_row(head, mode, item_id, payload: dict, cpu0: float, env: dict) -> dict:
    """The row one element writes: its payload plus the provenance, environment and cost every row carries."""
    return {"head": head, "mode": mode, "id": item_id, **payload,
            "element_cpu_s": time.process_time() - cpu0, "peak_rss_mb": peak_rss_mb(),
            "host": platform.node(), "cpu_model": cpu_model(), "python": platform.python_version(), "env": env,
            "lsf_jobid": os.environ.get("LSB_JOBID"), "lsf_index": os.environ.get("LSB_JOBINDEX")}


# ----------------------------------------------------------------------------- the CLI compare call (T040; FR-011)
#: keys that hold a run's timing, dropped before two ComparisonResults are compared for content (R11)
TIMING_KEYS = ("timing", "created_at", "cpu_s", "wall_s")


def _timing_key(k) -> bool:
    return k in TIMING_KEYS or str(k).endswith(("_cpu_s", "_wall_s"))


def comparable(d):
    """A ComparisonResult dict without its timing keys (every 'cpu_s', '*_cpu_s', 'wall_s', 'timing', 'created_at'),
    floats as float.hex so equality is exact (NaN equal to NaN)."""
    if isinstance(d, dict):
        return {k: comparable(v) for k, v in d.items() if not _timing_key(k)}
    if isinstance(d, (list, tuple)):
        return [comparable(v) for v in d]
    if isinstance(d, float):
        return d.hex()
    return d


def first_difference(a, b, path="") -> str | None:
    """The first path where two comparable() trees differ, or None when equal."""
    if type(a) is not type(b):
        return f"{path or '.'}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}.{k}: present in {'one' if k in a else 'the other'} only"
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} vs {len(b)} items"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


#: the run's identity, dropped with timing (R11 as amended 2026-12-10, Naveh): e2e's node cn841 was closed by the
#: admins, so the CLI call ran on another EPYC 9754 node, and the reason the git sha is unknown is the node's (a
#: git-archive tree: "not a git checkout", or a timeout walking a slow NFS). The platform, CPU model, libraries,
#: numerics and every statistic are still compared.
RUN_IDENTITY = (("provenance", "host", "node"), ("provenance", "package", "git_sha"))


def without_run_identity(d: dict) -> dict:
    """A copy of a ComparisonResult dict without RUN_IDENTITY's fields (absent ones skipped)."""
    import copy
    out = copy.deepcopy(d)
    for path in RUN_IDENTITY:
        node = out
        for k in path[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(path[-1], None)
    return out


def same_content(a: dict, b: dict) -> str | None:
    """None when two ComparisonResult dicts are equal in content except timing and the run's identity (RUN_IDENTITY);
    else the first difference."""
    return first_difference(comparable(without_run_identity(a)), comparable(without_run_identity(b)))


def compare_cli_element(panel, item_id, data_dir) -> dict:
    """One real `sraging compare` call (FR-011; close7 [G-f]): the two datasets checked against their pins, copied under
    their cohort names (the CLI names each cohort by its file stem, as 007's e2e call named them), then the CLI's own
    entry point (`sraging.cli.main`, in this process so its CPU is the element's) with the panel's argv. The row
    carries the argv, the exit code, the printed lines and the ComparisonResult JSON."""
    import contextlib
    import hashlib
    import io
    import shutil
    import tempfile
    from sraging import cli
    spec = panel["calls"][item_id]
    with tempfile.TemporaryDirectory(prefix="sraging008_cmp_") as tmp:
        paths = {}
        for role in ("control", "arm"):
            src = os.path.join(data_dir, spec[role]["file"])
            got = hashlib.sha256(open(src, "rb").read()).hexdigest()
            if got != spec[role]["sha256"]:
                return {"status": "pin_mismatch", "role": role, "sha256": got, "pinned": spec[role]["sha256"]}
            paths[role] = os.path.join(tmp, f"{spec[role]['name']}.csv")
            shutil.copy2(src, paths[role])
        out_json = os.path.join(tmp, "comparison.json")
        argv = ["compare", "--control", paths["control"], "--arm", paths["arm"], *spec["options"], "--json", out_json]
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            try:
                rc = cli.main(argv)
            except SystemExit as ex:
                rc = ex.code
        result = json.load(open(out_json)) if os.path.exists(out_json) else None
    shown = [a if not a.startswith(tmp) else os.path.basename(a) for a in argv]
    return {"status": "ok" if rc == 0 and result is not None else "failed", "argv": shown, "returncode": rc,
            "stdout": so.getvalue().splitlines(), "stderr": se.getvalue().splitlines()[-20:], "result": result}


# --------------------------------------------------------------------------------------------- tau's fits (T058)
def tau_element(panel, item_id, data_dir) -> dict:
    """One P1 host's fit (FR-020): the public example with the install-check command, through the CLI's own entry
    point in this process (its CPU is the element's), the CSV checked against its pin. The row carries the FitResult."""
    import contextlib
    import hashlib
    import io
    import tempfile
    from sraging import cli
    spec = panel["fit"]
    src = os.path.join(data_dir, spec["csv"])
    got = hashlib.sha256(open(src, "rb").read()).hexdigest()
    if got != spec["sha256"]:
        return {"status": "pin_mismatch", "sha256": got, "pinned": spec["sha256"]}
    with tempfile.TemporaryDirectory(prefix="sraging008_tau_") as tmp:
        out = os.path.join(tmp, "fit.json")
        argv = ["fit-cohort", "--csv", src, *spec["options"], "--json", out]
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            try:
                rc = cli.main(argv)
            except SystemExit as ex:
                rc = ex.code
        result = json.load(open(out)) if os.path.exists(out) else None
        fit_sha = hashlib.sha256(open(out, "rb").read()).hexdigest() if result is not None else None
    return {"status": "ok" if rc == 0 and result is not None else "failed", "model": item_id, "returncode": rc,
            "stderr": se.getvalue().splitlines()[-10:], "fit_sha256": fit_sha, "result": result}


def _todo(mode):
    def run(panel, item_id, data_dir):
        sys.exit(f"element {mode}: not implemented yet (specs/008-interface-release/tasks.md {MODE_TASK[mode]})")
    return run


MODES = {m: _todo(m) for m in MODE_TASK}
MODES["compare_cli"] = compare_cli_element
MODES["tau"] = tau_element


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    el = sub.add_parser("element")
    el.add_argument("mode", choices=sorted(MODES))
    el.add_argument("--panel", required=True)
    el.add_argument("--wave", required=True)
    el.add_argument("--index", type=int, required=True)
    el.add_argument("--data", required=True)
    el.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cpu0 = time.process_time()
    panel = json.load(open(args.panel))
    item_id = open(args.wave).read().split()[args.index - 1]
    env = env_check()                                     # recorded, never skipped: a row from an unpinned node shows it
    payload = MODES[args.mode](panel, item_id, args.data)
    write_row(args.out, element_row(panel["head"], args.mode, item_id, payload, cpu0, env))


if __name__ == "__main__":
    main()
