"""Spec 008's acceptance phases (specs/008-interface-release/contracts/acceptance.md; research R18-R20).

    .venv/bin/python tools/acceptance_008.py <phase> [--dev] [--dry-run]

Phases: t001, claims, f0, census, refs, tau, plants, compare_cli, rehearsal, sessions, unchanged.

Every phase runs through spec 003's `acceptance_003.Run` (suffix "008"): a clean committed tree, its price printed
first, its result in tests/acceptance/results/<phase>_008.json with the repo head, the host and its cost. Every
invocation runs inside the Mac ledger (`ledger_008.charged`; FR-002): the phase's own cell for a Mac phase, B for a
WEXAC phase's Mac-side work (ssh, rsync, scoring) and for every --dev run; nothing starts once the Mac total or the
cell's cap is spent. Caps come from rules_008.toml's [caps] (one source); a phase that reaches its cap stops, keeps what
finished and reads `capped`, never PASS. WEXAC's file rule: one `-o` log per element and no `-e`, and each wave's logs
and deploy tree are packed with tarpack.sh once its rows are fetched (tools/gate_008.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.pycache_prefix = os.path.join(REPO, ".cache", "pycache")

import acceptance_003 as A3  # noqa: E402
import ledger_008 as L  # noqa: E402
from acceptance_005 import Budget, file_sha256, phase_status  # noqa: E402

RULES_REL = L.RULES_REL
RULES = os.path.join(REPO, RULES_REL)
RESULTS = os.path.join(REPO, "tests", "acceptance", "results")

PHASES = ("t001", "claims", "f0", "census", "refs", "tau", "plants", "compare_cli", "rehearsal", "sessions",
          "unchanged")
#: where each phase spends its CPU (the Mac and WEXAC are counted separately)
WHERE = {"t001": "mac", "claims": "mac", "f0": "mac", "census": "mac", "refs": "mac", "tau": "wexac", "plants": "mac",
         "compare_cli": "wexac", "rehearsal": "mac", "sessions": "mac", "unchanged": "mac"}
#: the cap cell a phase spends from (contracts/acceptance.md's table)
CELL_OF = {"t001": "B", "claims": "R", "f0": "B", "census": "B", "refs": "E", "tau": "T", "plants": "B",
           "compare_cli": "C", "rehearsal": "L", "sessions": "B", "unchanged": "U"}
PRICE = {"t001": "seconds, Mac, fit-free (cell B) [I]",
         "claims": "6.5 CPU-h, Mac, spec 001's 40 cohorts in one wave (measured 6.11-6.56, gate M12) [M]",
         "f0": "in cell B (2.5 CPU-h for the build), Mac, fit-free [I]",
         "census": "in cell B, Mac, fit-free [I]",
         "refs": "2.7 CPU-h, Mac, the lead-combinations and --no-combinations references (7,512 + 2,084 CPU-s, M3) [M]",
         "tau": "2.9 CPU-h, WEXAC, one --no-combinations fit per CPU model (2,084 s x r_host 1.65, up to 2.27) [I]",
         "plants": "in cell B, Mac, fit-free [I]",
         "compare_cli": "0.8 CPU-h, WEXAC, one real CLI compare call on e2e's arm (e2e_007 0.80) [M]",
         "rehearsal": "1.2 CPU-h, Mac, a cold install, two fits and the blind reference [I]",
         "sessions": "in cell B, Mac, fit-free (the session records' recomputation) [I]",
         "unchanged": "0.8 CPU-h, Mac, the MAIN checkout (0.75 at 007) [M]"}
#: the task that builds each phase (tasks.md); every phase is a stub until its task lands
TASK = {"t001": "T003", "claims": "T012", "f0": "T053", "census": "T042", "refs": "T057", "tau": "T058",
        "plants": "T060", "compare_cli": "T040", "rehearsal": "T068", "sessions": "T074", "unchanged": "T077"}


def read_rules() -> dict:
    return L.rules(RULES)


def cap_for(phase) -> float:
    """The phase's cap in CPU-h, from rules_008.toml's [caps] for its cell."""
    return L.cap_of(CELL_OF[phase], rules=read_rules())


# --------------------------------------------------------------------------------------------- the envelope
def start(phase, *, dev) -> "A3.Run":
    """Spec 003's Run (suffix 008): refuses a dirty tree or an uncommitted manifest unless dev."""
    return A3.Run(phase, manifests=[RULES_REL], dev=dev, cost=PRICE[phase], suffix="008")


def finish(run, payload: dict, budget: Budget | None = None):
    out = dict(payload)
    out["manifests_sha256"] = {m: file_sha256(os.path.join(REPO, m)) for m in run.manifests
                               if os.path.exists(os.path.join(REPO, m))}
    if budget is not None:
        out["cap"] = {**budget.record(), "where": WHERE[run.phase], "cell": CELL_OF[run.phase]}
        out["status"] = phase_status(out.get("status"), budget)
    return run.write(out)


def ledger_cell(phase, dev) -> str:
    """The Mac ledger cell an invocation is charged to: B for a dev run and for a WEXAC phase's Mac-side work."""
    if dev or WHERE[phase] != "mac":
        return "B"
    return CELL_OF[phase]


def dispatch(args):
    """Run one phase inside the Mac ledger; refuse when the Mac total or the cell's cap is spent (SC-008)."""
    try:
        with L.charged(ledger_cell(args.phase, args.dev), dev=args.dev, path=L.MAC_LEDGER,
                       note=f"acceptance_008 {args.phase}"):
            PHASE_FUNCS[args.phase](args)
    except L.BudgetExceeded as e:
        sys.exit(f"[{args.phase}] REFUSED: {e}")


# ------------------------------------------------------------------------- the WEXAC cells (research R19; T004)
# 007's run_waves and deploy_cell are bound to 007's own root, job names, element script and ledger, so 008 has its
# own copies of those steps here (as 007 did for 006b's); the generic helpers (LSF settings, polling, rows, wave records,
# pins) are 005's and 006's, imported. A τ element is pinned to one host (`-m`), so each CPU model gets its own fit.
import acceptance_005 as A5  # noqa: E402
import acceptance_006 as A6  # noqa: E402
from acceptance_006 import LSF, SSH_OPTS, THREAD_ENV, lsf_cpu, running_job, wave_allowed  # noqa: E402,F401

#: ~/.ssh/config's alias and the pinned venv (checked against uv.lock at each submit); everything remote lives under
#: ~/sraging_008/<head7>/<phase>/
WEXAC = {"host": "wexac", "python": "~/sraging_cov003/venv/bin/python", "root": "sraging_008"}
#: the lab's archiver: `-r` the archive's owner, `-z` compressed, one logged archive per call
TARPACK = "~/tar_cleanup/tarpack.sh"
TARPACK_RECIPIENT = "sraging"
#: a poller stops and reports after this many consecutive failed polls (flydr's 27-hour silent waiter, 2026-11-14)
POLL_STOP_AFTER = 3
GATE = L.GATE


def _remote(cmd, *, capture=True):
    """Every ssh and rsync of the WEXAC phases (006's, with its ssh timeouts); tests replace it."""
    return A6._remote(cmd, capture=capture)


def cell_paths(short, phase) -> dict:
    """One phase's cell on WEXAC under ~/sraging_008/<head7>/<phase>/: its copy of the committed tree (repo), the data it
    ships (data), what the elements read (run: panel.json, job.sh, the wave files), their rows (out) and their `-o` logs
    (logs). Each cell's tree is packed alone once its rows are fetched."""
    root = f"{WEXAC['root']}/{short}/{phase}"
    return {"root": root, "repo": f"{root}/repo", "data": f"{root}/data", "run": f"{root}/run", "out": f"{root}/out",
            "logs": f"{root}/logs"}


def job_script(paths, mode) -> str:
    """The array element's script: the single-thread environment, then one `gate_008.py element <mode>` per
    $LSB_JOBINDEX (its wave file is the script's $1)."""
    return ("#!/bin/bash\n"
            f"export {THREAD_ENV}\n"
            f"cd $HOME/{paths['repo']}\n"
            f"exec {WEXAC['python']} tools/gate_008.py element {mode} --panel $HOME/{paths['run']}/panel.json "
            f"--wave $HOME/{paths['run']}/$1 --index $LSB_JOBINDEX --data $HOME/{paths['data']} "
            f"--out $HOME/{paths['out']}\n")


def submit_command(paths, short, phase, k, n, *, host=None) -> list:
    """bsub with one `-o` log per element and no `-e` (stderr goes into the same file): the lab's file-count rule.
    `host` pins the array to one node (`-m`): τ's elements each run on a chosen CPU model (R9)."""
    import shlex
    name = f"g008_{phase}_{short}_w{k}"
    res = f"{LSF['select']} rusage[mem={LSF['mem_mb']}] span[hosts=1]"
    pin = "" if host is None else f"-m {shlex.quote(host)} "
    return ["ssh", WEXAC["host"], f"cd ~/{paths['run']} && bsub -q {LSF['queue']} -W {LSF['wlimit']} -n 1 {pin}-R "
                                  f"{shlex.quote(res)} -J {shlex.quote(name + f'[1-{n}]')} -o ~/{paths['logs']}/%J_%I.out "
                                  f"./job.sh wave_{k}.txt"]


def lshosts_models(text) -> dict:
    """{host: LSF model} from `lshosts -w` output (HOST_NAME type model cpuf ncpus ...), header and blank lines skipped.
    The CPU model itself (/proc/cpuinfo) is recorded by each element's row."""
    out = {}
    for ln in text.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0] != "HOST_NAME":
            out[parts[0]] = parts[2]
    return out


def pack_command(path, note, mode, age_min=None, name=None) -> list:
    """`ssh wexac ~/tar_cleanup/tarpack.sh -r sraging -z [-a MIN] [-n NAME] -N "<note>" <mode> <path>` (006b's form):
    "tree" packs a deploy dir, "files" a directory's loose files (then `path` is "<dir> '*.out'"); age_min=0 packs a
    wave as soon as its rows are fetched."""
    import shlex
    age = "" if age_min is None else f"-a {int(age_min)} "
    if name is None and mode.split()[0] == "files":
        name = "logs"
    nm = "" if name is None else f"-n {shlex.quote(name)} "
    return ["ssh", WEXAC["host"], f"{TARPACK} -r {TARPACK_RECIPIENT} -z {age}{nm}-N {shlex.quote(note)} {mode} {path}"]


def pack(paths, note, mode="tree", age_min=None, name=None):
    """Pack a wave's logs or a cell's deploy tree once its rows are fetched. tarpack removes the originals only after
    verifying the archive; deleting without an archive needs Naveh's OK and is never done here."""
    for path in paths:
        _remote(["ssh", *SSH_OPTS, *pack_command(path, note, mode, age_min, name)[1:]])


def cell_archived(paths) -> bool:
    """The cell's deploy tree was packed (~/<root>.tar.gz exists): its rows were fetched before it was packed."""
    out = _remote(["ssh", WEXAC["host"], f"test -e ~/{paths['root']}.tar.gz && echo yes || echo no"])
    return out.strip().endswith("yes")


def fetch_rows(paths, local):
    _remote(["rsync", "-az", f"{WEXAC['host']}:{paths['out']}/", f"{local}/"])


def fetch_then_pack(paths, local, note) -> dict:
    """The cell's last fetch, then its `-o` logs and its deploy tree packed (tarpack's 2-day age rule off)."""
    fetch_rows(paths, local)
    logs = f"{paths['logs']} '*.out'"
    pack([logs], f"{note} logs", mode="files", age_min=0)
    pack([paths["root"]], f"{note} deploy", mode="tree", age_min=0)
    return {"logs": logs, "tree": paths["root"]}


def remote_sha256(directory) -> dict:
    """{relative path: sha256} of every file of a WEXAC directory (caches excluded). `find -exec ... +` runs nothing on
    an empty directory (`xargs sha256sum` hashed stdin there and reported a file `-`: K1's first deploy, no data files)."""
    out = {}
    for ln in _remote(["ssh", WEXAC["host"], f"cd ~/{directory} && find . -type f -not -path './.cache/*' -not -path "
                                             f"'*/__pycache__/*' -exec sha256sum {{}} +"]).splitlines():
        if ln.strip():
            sha, p = ln.split(None, 1)
            out[p.strip().removeprefix("./")] = sha
    return out


def deploy_cell(tmp, head, paths, *, cell, mode, panel: dict, data_files: dict, resume=False) -> list[str]:
    """A cell's deploy: `git archive` of the committed head, `data_files` ({path under data/: source file}) and the panel
    ({cell, head, **panel}) with the element's job script, rsynced to the cell's tree; then WEXAC's copy checked file by
    file against them (007's deploy data go this way, pinned by sha256, never read live from Dropbox). [] or each problem.
    An archived cell (its tree packed) is not deployed again: a --resume collects from the local rows, and a new run at
    the same head is refused (K1's resume re-created a packed tree, 2026-11-28)."""
    if cell_archived(paths):
        if resume:
            print(f"[{cell}] the cell at {paths['root']} is archived: --resume reads the fetched rows; no deploy", flush=True)
            return []
        sys.exit(f"[{cell}] REFUSED: the cell at {paths['root']} is archived (its tree packed); a new run needs a new head")
    import json
    import shutil
    import subprocess
    exp, data, rundir = (os.path.join(tmp, d) for d in ("repo", "data", "run"))
    for d in (exp, data, rundir):
        os.makedirs(d)
    subprocess.run(["git", "-C", REPO, "archive", "--format=tar", "-o", os.path.join(tmp, "head.tar"), head],
                   check=True)
    subprocess.run(["tar", "-x", "-C", exp, "-f", os.path.join(tmp, "head.tar")], check=True)
    for rel, src in data_files.items():
        os.makedirs(os.path.dirname(os.path.join(data, rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(data, rel))
    json.dump({"cell": cell, "head": head, **panel}, open(os.path.join(rundir, "panel.json"), "w"), indent=1)
    open(os.path.join(rundir, "job.sh"), "w").write(job_script(paths, mode))
    os.chmod(os.path.join(rundir, "job.sh"), 0o755)
    h = WEXAC["host"]
    _remote(["ssh", h, " ".join(["mkdir", "-p"] + [f"~/{paths[k]}" for k in ("repo", "data", "run", "out", "logs")])])
    _remote(["rsync", "-az", "--delete", f"{exp}/", f"{h}:{paths['repo']}/"])
    _remote(["rsync", "-az", f"{data}/", f"{h}:{paths['data']}/"])
    _remote(["rsync", "-az", f"{rundir}/", f"{h}:{paths['run']}/"])
    probs = A5.tree_problems(A5.tree_sha256(exp), remote_sha256(paths["repo"]))
    probs += [f"data/{p}" for p in A5.tree_problems(A5.tree_sha256(data), remote_sha256(paths["data"]))]
    return probs


def node_pin_problems() -> list[str]:
    """The node's environment against uv.lock (Python 3.14.6, JAX 0.11.1, ...), checked before each submit."""
    h = WEXAC["host"]
    freeze = _remote(["ssh", h, f"{WEXAC['python']} -c {A5._q(A5.FREEZE_PY)}"])
    py = _remote(["ssh", h, f"{WEXAC['python']} -c {A5._q('import platform; print(platform.python_version())')}"]
                 ).strip()
    return [f"uv.lock: {p}" for p in A5.runtime_problems(freeze, py, A5.runtime_pins())]


def poll(job_id, n, *, remote=None, wait_s=None) -> dict:
    """006's poller with a short fuse: it raises after POLL_STOP_AFTER consecutive failed polls, so a dead connection is
    reported, never waited out silently."""
    return A6.poll_array(job_id, n, remote=remote or _remote, wait_s=wait_s, retries=POLL_STOP_AFTER - 1)


def ledger_path(cell) -> str:
    return os.path.join(GATE, f"{cell}_ledger.json")


def ledger_spent_h(cell) -> float:
    """The cell's WEXAC CPU so far, every wave of every attempt and head (FR-033)."""
    import json
    p = ledger_path(cell)
    return sum(w["element_cpu_s"] for w in json.load(open(p))["waves"]) / 3600.0 if os.path.exists(p) else 0.0


def ledger_add(cell, wave: dict):
    import json
    p = ledger_path(cell)
    d = json.load(open(p)) if os.path.exists(p) else {"phase": cell, "waves": []}
    d["waves"].append(wave)
    os.makedirs(GATE, exist_ok=True)
    json.dump(d, open(p, "w"), indent=1, sort_keys=True)


def unrecorded_jobs(cell, rows: dict) -> dict:
    """{job id: [items]} of fetched rows whose LSF job the ledger has not counted (a poller that died)."""
    import json
    p = ledger_path(cell)
    known = {str(w["job_id"]) for w in json.load(open(p))["waves"]} if os.path.exists(p) else set()
    out = {}
    for c, r in rows.items():
        jid = str(r.get("lsf_jobid") or "")
        if jid and jid not in known:
            out.setdefault(jid, []).append(c)
    return out


def wave_expected_h(plan, todo, local, head) -> float:
    """A wave's expected CPU-h: the plan's prices; a plan with `price_from_done` (the walk probe: replicate 1's walk
    first and priced, then the rest) takes its finished rows' measured mean wherever that is higher (2026-12-04: walk 1
    measured 2.53 CPU-h against 0.67 priced, and the rest went out on the old price)."""
    exp = [plan["expected_s"][c] for c in todo]
    if plan.get("price_from_done"):
        done = A6.read_rows(local, [c for c in plan["ids"] if c not in todo], head)
        cpu = [r["element_cpu_s"] for r in done.values() if r.get("element_cpu_s")]
        if cpu:
            m = sum(cpu) / len(cpu)
            exp = [max(e, m) for e in exp]
    return sum(exp) / 3600.0


def run_waves(phase, plan, head, paths, local, budget, *, rundir, resume=False, pack=True, after_wave=None,
              host=None) -> dict:
    """The cell's LSF arrays, wave by wave (007's loop on 008's root, names, element and ledger): before each wave its
    finished rows are fetched and any uncounted job is counted; the wave goes only if the cell's spend plus its expected
    CPU stays within the cap and the spec's WEXAC bound (ledger_008.spec_allows); a live array of that wave is polled,
    never resubmitted; --resume never submits. After the last wave the logs and the deploy tree are packed (unless
    `pack` is False); a stopped cell keeps its tree. `after_wave(k, record)` runs after each wave but the last: the null
    cell packs each wave's logs and checks its stops there."""
    import re
    h, short, cap_h = WEXAC["host"], head[:7], budget.cap_cpu_h
    cell = CELL_OF[phase]
    jobs, stopped, unsubmitted = [], False, []
    budget.remote_cpu_s = ledger_spent_h(cell) * 3600.0
    archived = resume and cell_archived(paths)          # its rows were fetched before the tree was packed
    if archived:
        print(f"[{phase}] archived cell: the rows are read locally; nothing is fetched, submitted or packed", flush=True)

    def count(rec):
        ledger_add(cell, rec)
        jobs.append(rec)
        budget.remote_cpu_s = ledger_spent_h(cell) * 3600.0
    for k, wave in enumerate(plan["waves"], 1):
        if not archived:
            fetch_rows(paths, local)
        done = A6.read_rows(local, wave, head)
        for jid, cs in unrecorded_jobs(cell, done).items():
            rec = A6.wave_record(k, jid, head, cs, {c: done[c] for c in cs}, poll(jid, len(cs)), lsf_cpu(jid))
            print(f"[{phase}] wave {k}: job {jid} ran without being counted; counted now "
                  f"({rec['element_cpu_s'] / 3600:.2f} CPU-h)", flush=True)
            count(rec)
        todo = [c for c in wave if c not in done]
        if not todo:
            continue
        exp_h = wave_expected_h(plan, todo, local, head)
        if not wave_allowed(budget.spent_cpu_h, exp_h, cap_h):
            budget.capped = stopped = True
            print(f"[{phase}] STOP: spent {budget.spent_cpu_h:.2f} + wave {k}'s expected {exp_h:.2f} CPU-h > cap "
                  f"{cap_h}: ask Naveh (FR-033)", flush=True)
            break
        if not L.spec_allows("wexac", exp_h, gate=GATE):
            budget.capped = stopped = True
            print(f"[{phase}] STOP: the spec's WEXAC spend {L.wexac_spent_h(GATE):.2f} + wave {k}'s expected "
                  f"{exp_h:.2f} CPU-h > its bound: ask Naveh (FR-033)", flush=True)
            break
        job_id = running_job(f"g008_{phase}_{short}_w{k}")
        if job_id:
            print(f"[{phase}] wave {k}: job {job_id} is still running; polling it", flush=True)
        elif resume:
            print(f"[{phase}] wave {k}: {len(todo)} item(s) have no row at {short} and no live job; --resume never "
                  f"submits: {todo}", flush=True)
            unsubmitted += todo
            continue
        else:
            wf = os.path.join(rundir, f"wave_{k}.txt")
            open(wf, "w").write("\n".join(todo) + "\n")
            _remote(["rsync", "-az", wf, f"{h}:{paths['run']}/"])
            sub = _remote(submit_command(paths, short, phase, k, len(todo), host=host))
            m = re.search(r"Job <(\d+)>", sub)
            if not m:
                raise RuntimeError(f"bsub gave no job id: {sub!r}")
            job_id = m.group(1)
            print(f"[{phase}] wave {k}: {len(todo)} items, job {job_id}, expected {exp_h:.2f} CPU-h", flush=True)
        states = poll(job_id, len(todo))
        fetch_rows(paths, local)
        got = A6.read_rows(local, todo, head)
        rec = A6.wave_record(k, job_id, head, todo, got, states, lsf_cpu(job_id))
        count(rec)
        if after_wave is not None and k < len(plan["waves"]):
            if after_wave(k, rec) is False:       # a pre-registered stop fired (the null cell's wave-0 stops)
                stopped = True
                break
        if budget.reached():
            budget.capped = True
            print(f"[{phase}] STOP: the cell reached its cap ({budget.spent_cpu_h:.2f} of {cap_h} CPU-h): ask Naveh "
                  f"(FR-033)", flush=True)
            if k < len(plan["waves"]):
                stopped = True
                break
    packed = None
    if pack and not stopped and not unsubmitted and not archived:
        packed = fetch_then_pack(paths, local, f"sraging 008 {phase} {short}: rows fetched to "
                                               f"{os.path.relpath(local, REPO)}")
    return {"waves": jobs, "stopped": stopped, "unsubmitted": unsubmitted, "packed": packed}


# ------------------------------------------------------------------------------------------------ t001 (T003)
RESULTS_007_REL = "tests/acceptance/test_results_007.py"
CLOSURE_START_REL = "tests/acceptance/results/closure_008_start.json"
CLOSED_AT_007 = "d641944"
CAP_CELLS = ("B", "R", "E", "L", "U", "T", "C", "H", "A")


def results_007_bounded(text: str) -> bool:
    """test_results_007.py reads 007's merge: CLOSED_AT = "d641944" and BOUND = CLOSED_AT (T001)."""
    return (re.search(r'^CLOSED_AT = "d641944"', text, re.M) is not None
            and re.search(r"^BOUND = CLOSED_AT\b", text, re.M) is not None)


def closure_start_ok(rec: dict, closure: list) -> list:
    """Problems with T001's closure record: 70 files, each with a sha256, equal to the closure walked now, at d641944."""
    out = []
    if rec.get("base") != CLOSED_AT_007:
        out.append(f"base {rec.get('base')!r} is not {CLOSED_AT_007}")
    files = rec.get("files") or {}
    if rec.get("n") != 70 or len(files) != 70:
        out.append(f"n {rec.get('n')} / {len(files)} files, not 70")
    if sorted(files) != sorted(closure):
        out.append("the record's files are not the closure walked now")
    bad = [f for f, s in files.items() if not re.fullmatch(r"[0-9a-f]{64}", str(s))]
    if bad:
        out.append(f"{len(bad)} file(s) without a sha256: {bad[:3]}")
    return out


def rules_ok(r: dict) -> list:
    """rules_008.toml carries [budget] mac and wexac and [caps] with every cell (R18)."""
    out = []
    b = r.get("budget") or {}
    if not {"mac", "wexac"} <= set(b):
        out.append(f"[budget] has {sorted(b)}, needs mac and wexac")
    c = r.get("caps") or {}
    missing = [k for k in CAP_CELLS if k not in c]
    if missing:
        out.append(f"[caps] lacks {missing}")
    return out


def ledger_plant_refused(r: dict) -> bool:
    """The plant (V): a temporary ledger just over [budget].mac makes spec_allows refuse and charged refuse to start."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "mac_ledger.jsonl")
        t = time.time()
        with open(p, "w") as f:
            f.write(json.dumps({"event": "external", "id": "plant", "pid": 1, "host": "planted", "cell": "B",
                                "dev": True, "start": t, "cpu_s": (float(r["budget"]["mac"]) + 0.5) * 3600.0,
                                "note": "planted over-budget ledger (T003)"}) + "\n")
        refused = not L.spec_allows("mac", 0.01, rules=r, mac_path=p, gate=os.path.join(d, "gate"))
        try:
            with L.charged("B", path=p, rules=r, beat_s=3600.0):
                started = True
        except L.BudgetExceeded:
            started = False
        return refused and not started


def t001_verdict(bounded: bool, closure_problems: list, rules_problems: list, plant_refused: bool) -> str:
    return "pass" if bounded and not closure_problems and not rules_problems and plant_refused else "fail"


def phase_t001(args):
    """T003: 007's results test bounded at d641944, T001's closure record, the rules' [budget] and [caps], and the ledger
    plant refused. t001_008.json; pass iff t001_verdict."""
    run = start("t001", dev=args.dev)
    budget = Budget("t001", cap_for("t001"))
    bounded = results_007_bounded(open(os.path.join(REPO, RESULTS_007_REL)).read())
    rec = json.load(open(os.path.join(REPO, CLOSURE_START_REL)))
    cp = closure_start_ok(rec, A3.import_closure())
    r = read_rules()
    rp = rules_ok(r)
    plant = ledger_plant_refused(r)
    status = t001_verdict(bounded, cp, rp, plant)
    finish(run, {"status": status, "results_007_bounded": bounded, "closure": {"n": rec.get("n"), "problems": cp},
                 "rules": {"budget": r.get("budget"), "caps": r.get("caps"), "problems": rp},
                 "ledger_plant_refused": plant}, budget)


# --------------------------------------------------------------------------------------------- claims (T012)
CLAIMS_RECORD_REL = "tests/acceptance/results/claims-001_003.json"
#: spec 003's closure edit list for 008 (test_results_008.CLOSURE_EDITS_008; kept equal by a unit test)
CLOSURE_EDITS_008 = ("src/sraging/__init__.py",)
#: the lab trees spec 001's claims re-run reads or sits beside (006b's T049): HEAD and status before and after
CODE5_TREES = ("sr_calibration_tester", "sr_calibration_tester_jax2", "sr_calibration_tester_jax2_freeze")


def tree_state(path) -> dict:
    """{"head", "status"} of one git tree (status --porcelain, untracked included), or {"missing": path}."""
    import subprocess
    if not os.path.isdir(path):
        return {"missing": path}
    head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True).stdout
    return {"head": head, "status": sorted(st.splitlines())}


def trees_state() -> dict:
    code5 = os.environ.get("SRAGING_CODE5") or ""
    return {t: tree_state(os.path.join(code5, t)) for t in CODE5_TREES}


def closure_diff_vs_start(rev="HEAD") -> list:
    """The closure files whose content at `rev` differs from T001's record (closure_008_start.json)."""
    rec = json.load(open(os.path.join(REPO, CLOSURE_START_REL)))
    import subprocess
    out = []
    for f, sha in sorted(rec["files"].items()):
        blob = subprocess.run(["git", "-C", REPO, "show", f"{rev}:{f}"], capture_output=True).stdout
        import hashlib
        if hashlib.sha256(blob).hexdigest() != sha:
            out.append(f)
    return out


def claims_verdict(inner: dict, before: dict, after: dict, closure_changed: list) -> dict:
    """PASS iff spec 003's re-run passed (40/40 on every check, no untouched violation), the lab trees read the same
    before and after, none is missing, and the closure differs from T001's record only by CLOSURE_EDITS_008."""
    missing = [t for t, s in before.items() if "missing" in s]
    trees_same = before == after
    unlisted = [f for f in closure_changed if f not in CLOSURE_EDITS_008]
    inner_ok = str(inner.get("status")) == "pass"
    ok = inner_ok and trees_same and not missing and not unlisted
    return {"status": "pass" if ok else "fail", "inner_status": inner.get("status"), "trees_same": trees_same,
            "trees_missing": missing, "closure_changed": closure_changed, "closure_unlisted": unlisted}


def phase_claims(args):
    """T012 (FR-014, SC-007; cell R, Mac): after the one closure edit, spec 001's claims re-run (spec 003's `unchanged`
    phase, which writes claims-001_003.json), with the lab trees read before and after and the closure compared with
    T001's record. claims_008.json; pass iff claims_verdict."""
    import subprocess
    run = start("claims", dev=args.dev)
    budget = Budget("claims", cap_for("claims"))
    before = trees_state()
    cmd = [sys.executable, os.path.join(REPO, "tools", "acceptance_003.py"), "unchanged", "--workers",
           str(args.workers)] + (["--dev"] if args.dev else [])
    print(f"[claims] {' '.join(cmd[1:])}", flush=True)
    rc = subprocess.run(cmd, cwd=REPO).returncode
    after = trees_state()
    inner = json.load(open(os.path.join(REPO, CLAIMS_RECORD_REL)))
    v = claims_verdict(inner, before, after, closure_diff_vs_start())
    keep = ("checks", "n_cohorts", "roles", "untouched", "rerun_required", "claims_status", "claims_run",
            "cpu_s", "wall_s")
    finish(run, {**v, "returncode": rc, "trees_before": before, "trees_after": after,
                 "claims_record": {"path": CLAIMS_RECORD_REL, "sha256": file_sha256(os.path.join(REPO, CLAIMS_RECORD_REL)),
                                   "repo_head": inner.get("repo_head"), "written_at": inner.get("written_at"),
                                   **{k: inner.get(k) for k in keep if k in inner}}}, budget)


# ---------------------------------------------------------------------------------------- compare_cli (T040, T061)
E2E_ROW_REL = "tests/acceptance/results/gate_007/e2e/C2009_M_Rapa_mid.json"
CENSUS_007_REL = "tests/acceptance/results/census_007.json"
COMPARE_ARM = "C2009_M_Rapa_mid"
COMPARE_EXPECTED_S = 2900.0                   # e2e_007's element CPU (0.80 CPU-h) [M]


def hosts_by_cpu_model(root=None) -> dict:
    """{CPU model: sorted short host names} from every stored WEXAC row (gate_006b, gate_007, gate_008 rows record
    their host and /proc/cpuinfo model). LSF's own model names one family ("AMD_EPYC"), so this is how an element is
    pinned to one CPU model: `bsub -m "<its hosts>"` and LSF picks an open one."""
    import glob
    root = root or os.path.join(REPO, "tests", "acceptance", "results")
    out = {}
    for f in glob.glob(os.path.join(root, "gate_00*", "**", "*.json"), recursive=True):
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("host") and d.get("cpu_model"):
            out.setdefault(d["cpu_model"], set()).add(str(d["host"]).split(".")[0])
    return {k: sorted(v) for k, v in out.items()}


def compare_cli_verdict(row: dict | None, e2e_result: dict) -> dict:
    """FR-011 (close7 [G-f]): the CLI call ran (exit 0, "experimental" first), its JSON validates as a
    ComparisonResult, round-trips byte-stable, and equals 007's e2e result in content except timing and the run's
    identity (gate_008.RUN_IDENTITY: R11 as amended 2026-12-10). Pure."""
    import gate_008 as G
    from sraging.compare.result import ComparisonResult
    from sraging.compare.scope import EXPERIMENTAL_LINE
    checks, notes = {}, {}
    checks["ran"] = bool(row) and row.get("status") == "ok" and row.get("returncode") == 0
    checks["experimental_first"] = bool(row) and (row.get("stdout") or [""])[0] == EXPERIMENTAL_LINE
    res = (row or {}).get("result")
    try:
        text = ComparisonResult.from_dict(res).to_json()
        checks["validates"] = True
        checks["round_trips"] = ComparisonResult.from_json(text).to_json() == text
    except Exception as ex:  # noqa: BLE001 -- recorded as the failing check
        checks["validates"] = checks["round_trips"] = False
        notes["validation_error"] = f"{type(ex).__name__}: {ex}"
    diff = G.same_content(res, e2e_result) if isinstance(res, dict) else "no result"
    checks["equals_e2e_007"] = diff is None
    if diff is not None:
        notes["first_difference"] = diff
    return {"status": "pass" if all(checks.values()) else "fail", "checks": checks, "notes": notes}


def phase_compare_cli(args):
    """T061 (FR-011; cell C, WEXAC): one real `sraging compare` on 007's e2e arm (C2009_M_Rapa_mid against its own
    control), from the datasets 007 shipped (census_007's pins), pinned to the node e2e ran on so the content can be
    compared exactly. compare_cli_008.json; pass iff compare_cli_verdict."""
    import hashlib
    import tempfile
    import census_007 as C
    if getattr(args, "rejudge", False):
        return phase_compare_cli_rejudge(args)
    phase, arm = "compare_cli", COMPARE_ARM
    head = A3.git("rev-parse", "HEAD")
    short = head[:7]
    e2e = json.load(open(os.path.join(REPO, E2E_ROW_REL)))
    cz = json.load(open(os.path.join(REPO, CENSUS_007_REL)))
    rec = C.load_record(arm)
    if rec["_sha256"] != cz["r2_pins"][arm] or rec["_sha256"] != e2e["sha256"]:
        sys.exit(f"[{phase}] REFUSED: {arm}'s R2 record moved since 007's census and e2e pinned it")
    a = rec["arm"]
    files, calls = {}, {}
    spec = {"options": ["--delta", "1", "--time-unit", "days", "--window", repr(float(a["start_day_raw"]))]
            + ([] if a.get("stop_day_raw") is None else [repr(float(a["stop_day_raw"]))])}
    for role, rel, name in (("control", a["control_dataset"], os.path.basename(a["control_dataset"])[:-4]),
                            ("arm", a["dataset"], a["uid"])):
        src = os.path.normpath(os.path.join(C.code5_root(), "datasets", rel))
        files[f"datasets/{os.path.basename(rel)}"] = src
        spec[role] = {"file": f"datasets/{os.path.basename(rel)}", "name": name,
                      "sha256": hashlib.sha256(open(src, "rb").read()).hexdigest()}
    calls[arm] = spec
    plan = {"ids": [arm], "waves": [[arm]], "expected_s": {arm: COMPARE_EXPECTED_S}}
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    # e2e ran on cn841 (EPYC 9754), closed by the admins on 2026-12-09: any open host of the same CPU model will do
    host = " ".join(hosts_by_cpu_model().get(e2e.get("cpu_model"), [])) or None
    if args.dry_run:
        print(f"[{phase}] {arm} against {spec['control']['name']}: {' '.join(spec['options'])}; cap {cap_h}; host "
              f"{host}; deploy ~/{paths['root']}")
        print(f"[{phase}] wave 1: {' '.join(submit_command(paths, short, phase, 1, 1, host=host))}")
        sys.exit(0)
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    local = os.path.join(GATE, phase)
    os.makedirs(local, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sraging008_cmp_") as tmp:
        probs = deploy_cell(tmp, head, paths, cell=phase, mode=phase, panel={"calls": calls}, data_files=files)
        if probs:
            sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        rp = node_pin_problems()
        if rp:
            finish(run, {"status": "not_applicable", "reasons": rp}, budget)
            sys.exit(1)
        cell = run_waves(phase, plan, head, paths, local, budget, rundir=os.path.join(tmp, "run"), host=host)
    rows = A6.read_rows(local, plan["ids"], head)
    out = compare_cli_verdict(rows.get(arm), e2e["result"])
    print(f"[{phase}] {out['status']}: {out['checks']} {out['notes']}", flush=True)
    res = finish(run, {**out, "head": head, "arm": arm, "calls": calls, "host_pinned": host, "rows": rows, **cell,
                       "ledger": os.path.relpath(ledger_path(phase), REPO)}, budget)
    if res["status"] != "pass":
        sys.exit(1)


COMPARE_RECORD_REL = "tests/acceptance/results/compare_cli_008.json"
#: the only src file that may differ between the archived row's head and the re-judge (display data no compare reads)
REJUDGE_SRC_OK = ("src/sraging/data/costs_008.json",)


def rejudge_problems(row_head: str, head: str = "HEAD") -> list:
    """Why the archived row may not be re-judged at `head`: src changed since the row's head beyond REJUDGE_SRC_OK, or
    the e2e row moved. Empty = the row still stands for the code at `head`."""
    moved = [f for f in A3.git("diff", "--name-only", row_head, head, "--", "src").split() if f not in REJUDGE_SRC_OK]
    out = [f"src changed since the row's head {row_head[:7]}: {', '.join(moved)}"] if moved else []
    if A3.git("diff", "--name-only", row_head, head, "--", E2E_ROW_REL).strip():
        out.append(f"{E2E_ROW_REL} changed since the row's head")
    return out


def phase_compare_cli_rejudge(args):
    """T061 after R11's amendment (Naveh 2026-12-10, "Amend R11, re-judge"): compare_cli_verdict, as amended, on the
    archived row of the committed FAIL record, without a new WEXAC call. Refused if src moved since the row's head
    beyond costs_008.json, or the e2e row moved. Writes compare_cli_008.json with both heads and the previous record's
    sha256; the cell's spend is the original run's (nothing new is charged)."""
    prev_path = os.path.join(REPO, COMPARE_RECORD_REL)
    prev = json.load(open(prev_path))
    row_head = prev["head"]
    probs = rejudge_problems(row_head)
    if probs:
        sys.exit(f"[compare_cli] REFUSED to re-judge: {probs}")
    arm = prev["arm"]
    row_path = os.path.join(GATE, "compare_cli", f"{arm}.json")
    row = json.load(open(row_path))
    if row.get("head") != row_head:
        sys.exit(f"[compare_cli] REFUSED: the archived row ran at {str(row.get('head'))[:7]}, the record at {row_head[:7]}")
    e2e = json.load(open(os.path.join(REPO, E2E_ROW_REL)))
    run = start("compare_cli", dev=args.dev)
    out = compare_cli_verdict(row, e2e["result"])
    print(f"[compare_cli] re-judged at R11 as amended: {out['status']}: {out['checks']} {out['notes']}", flush=True)
    keep = {k: prev[k] for k in ("arm", "calls", "host_pinned", "rows", "waves", "stopped", "unsubmitted", "packed",
                                 "ledger", "cap") if k in prev}
    res = finish(run, {**out, **keep, "head": row_head,
                       "rejudged": {"rule": "R11 as amended 2026-12-10 (Naveh): equal in content except timing and the "
                                            "run's identity (gate_008.RUN_IDENTITY)",
                                    "row_head": row_head, "row": os.path.relpath(row_path, REPO),
                                    "row_sha256": file_sha256(row_path),
                                    "previous_status": prev["status"],
                                    "previous_record_sha256": file_sha256(prev_path),
                                    "previous_first_difference": (prev.get("notes") or {}).get("first_difference"),
                                    "src_changed_since_row": [f for f in A3.git("diff", "--name-only", row_head, "HEAD",
                                                                                "--", "src").split()]}})
    if res["status"] != "pass":
        sys.exit(1)


# ----------------------------------------------------------------------------------------------- census (T042)
def census_verdict(res: dict, decisions: dict) -> dict:
    """FR-017: the census passes once every (i) file has Naveh's decision (exclude or release) and (ii)-(v) are empty
    (fixed). Pure."""
    first = sorted({f["file"] for f in res["flagged"]["i"]})
    undecided = [f for f in first if decisions.get(f) not in ("exclude", "release")]
    open_rest = {c: len(res["flagged"][c]) for c in ("ii", "iii", "iv", "v") if res["flagged"][c]}
    ok = not undecided and not open_rest
    return {"status": "pass" if ok else "fail", "n_flagged_i": len(first), "undecided_i": undecided,
            "open_ii_v": open_rest}


def phase_census(args):
    """T042 (FR-017; cell B, fit-free): tools/release_008.py's census at HEAD against sr-calibration's manifest (read
    only), its outputs in specs/008-interface-release/review/release/, and census_008.json here; pass iff
    census_verdict (Naveh's decisions are read back from census_008.json's `decisions`, filled at T043)."""
    import release_008 as RL
    run = start("census", dev=args.dev)
    budget = Budget("census", cap_for("census"))
    man = RL.default_manifest()
    prev = os.path.join(RL.RELEASE_DIR, "census_008.json")
    old = json.load(open(prev)) if os.path.exists(prev) else {}
    res = RL.census(REPO, man)
    files = sorted({x["file"] for x in res["flagged"]["i"]})
    res["decisions"] = {f: d for f, d in (old.get("decisions") or {}).items() if f in files and d}
    res["group_decisions"] = dict(old.get("group_decisions") or {})      # Naveh's, per group (T043)
    if old.get("decided_by"):
        res["decided_by"] = old["decided_by"]
    v = census_verdict(res, RL.expand_decisions(res))
    print(f"[census] {v['status']}: (i) {v['n_flagged_i']} flagged, {len(v['undecided_i'])} undecided; open "
          f"(ii)-(v) {v['open_ii_v']}", flush=True)
    # the run's record first: census_008.{json,md} are tracked, so writing them first would make this run see its own
    # change and record itself as a development run
    finish(run, {**v, "manifest": {"path": man, "sha256": file_sha256(man)},
                 "census": {k: res[k] for k in res if k not in ("decisions", "group_decisions")},
                 "decisions": res["decisions"], "group_decisions": res["group_decisions"],
                 "groups": {g: sum(1 for f in files if RL.group_of(f) == g) for g in {RL.group_of(f) for f in files}}},
           budget)
    RL.write_census(res, RL.RELEASE_DIR)


# --------------------------------------------------------------------------------------------------- f0 (T053)
#: the fit-free foundations of every story, each group 0 failures, 0 errors and 0 skips (contracts/acceptance.md f0)
F0_GROUPS = {
    "foundations": ["tests/unit/test_version_008.py", "tests/unit/test_fingerprint.py",
                    "tests/unit/test_cli_cost_line.py"],
    "check": ["tests/unit/test_check.py", "tests/unit/test_check_plants.py", "tests/unit/test_cli_check.py"],
    "report": ["tests/unit/test_report_content.py", "tests/unit/test_report_render.py",
               "tests/unit/test_report_verify.py", "tests/unit/test_cli_report.py"],
    "exit_tools": ["tests/unit/test_labsheet_008.py", "tests/unit/test_reading_key_008.py",
                   "tests/unit/test_sessions_008.py"],
    "compare": ["tests/unit/test_cli_compare.py", "tests/unit/test_gate_008.py"],
    "release": ["tests/unit/test_release_008.py", "tests/unit/test_readme.py"],
    "docs": ["tests/unit/test_docs_008.py"],
    "harness": ["tests/unit/test_ledger_008.py", "tests/unit/test_acceptance_008.py"],
    "closure_and_bound": ["tests/acceptance/test_results_008.py"],
}


def closure_check() -> dict:
    """C4: the closure walked now is T001's record; the files whose HEAD content differs from it (only the allowed edit
    may)."""
    stored = json.load(open(os.path.join(REPO, CLOSURE_START_REL)))
    now = sorted(A3.import_closure())
    changed = closure_diff_vs_start()
    return {"n": len(now), "same_files": now == sorted(stored["files"]), "changed": changed,
            "unlisted": [f for f in changed if f not in CLOSURE_EDITS_008]}


def f0_verdict(groups: dict, closure: dict) -> str:
    """PASS iff every group ran with tests, 0 failures, 0 errors and 0 skips, and the closure differs from T001's record
    only by CLOSURE_EDITS_008."""
    groups_ok = set(groups) == set(F0_GROUPS) and all(
        g["failures"] == 0 and g["errors"] == 0 and g["skipped"] == 0 and g["tests"] > 0 for g in groups.values())
    closure_ok = closure["same_files"] and not closure["unlisted"] and closure["n"] == 70
    return "pass" if groups_ok and closure_ok else "fail"


def phase_f0(args):
    """T053: the fit-free foundations of spec 008, before any fit. f0_008.json; pass iff f0_verdict."""
    import acceptance_004 as A4
    import acceptance_005 as A5
    run = start("f0", dev=args.dev)
    budget = Budget("f0", cap_for("f0"))
    closure = closure_check()
    with tempfile.TemporaryDirectory(prefix="sraging008_f0_") as tmp:
        rows = A5.run_capped(budget, list(F0_GROUPS), lambda g: {"group": g, **A4.unchanged_group(g, F0_GROUPS[g], tmp)})
    groups = {r.pop("group"): r for r in rows}
    for g in groups.values():
        g.pop("cases", None)
    status = f0_verdict(groups, closure)
    print(f"[f0] closure {closure['n']} files, changed {closure['changed']}; groups "
          f"{ {k: (v['passed'], v['failures'], v['errors'], v['skipped']) for k, v in groups.items()} }", flush=True)
    out = finish(run, {"status": status, "closure": closure, "groups": groups}, budget)
    if out["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------------- refs (T057)
RC1_TAG = "v0.2.0rc1"
#: the candidate whose src the references and tau are measured at: rc1 at T057/T058; rc2 after T063's report fixes
#: (Naveh 2026-12-10: "Fix and re-run P1 and P2"), a src change, so a new P2, P1 and P3, re-registered at T064
CANDIDATE_TAG = "v0.2.0rc3"
PUBLIC_CSV_REL = "examples/data/itp_c2016_het3_control_female.csv"
#: the public example's fingerprint, computed from the raw CSV with the stdlib (tests/unit/test_fingerprint.py)
PUBLIC_SHA256 = "52f4570d70993b771f04b911755805ffe078e782b20d36e94cea07e6d2af105e"
REF_NOCOMB_REL = "examples/results/itp_c2016_het3_control_female_ref_nocomb.json"
REF_LEAD_REL = "examples/results/itp_c2016_het3_control_female_ref_lead.json"
COSTS_REL = "src/sraging/data/costs_008.json"
REF_FITS = (("nocomb", REF_NOCOMB_REL, ["--no-combinations"], "none"), ("lead", REF_LEAD_REL, [], "lead"))
PARAMETERS = ("eta", "beta", "epsilon", "kappa")


def host_label() -> str:
    """The Mac's chip, e.g. 'Apple M5 Pro' (sysctl), else the platform."""
    import platform
    import subprocess
    r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    return r.stdout.strip() or platform.processor() or platform.machine()


def refs_verdict(fits: dict) -> dict:
    """FR-021 (P2): both fits status ok, with kappa_ends and leverage, the public example's fingerprint, and a clean
    checkout in their provenance (the references ship: T063 found rc1's two marked dirty by the run's own tracked
    writes); the lead fit's per-parameter claims equal the --no-combinations fit's byte for byte (canonical JSON).
    Pure."""
    checks = {}
    for key, d in fits.items():
        diag = d.get("diagnostics") or {}
        checks[f"{key}.status_ok"] = d.get("status") == "ok"
        checks[f"{key}.kappa_ends"] = isinstance(diag.get("kappa_ends"), dict)
        checks[f"{key}.leverage"] = isinstance(diag.get("leverage"), dict) and bool(diag["leverage"].get("label"))
        checks[f"{key}.fingerprint"] = (d.get("cohort") or {}).get("data_sha256") == PUBLIC_SHA256
        checks[f"{key}.provenance_clean"] = ((d.get("provenance") or {}).get("package") or {}).get("dirty") is False
    same = {q: json.dumps(fits["lead"]["claims"].get(q), sort_keys=True) ==
            json.dumps(fits["nocomb"]["claims"].get(q), sort_keys=True) for q in PARAMETERS}
    checks["per_parameter_claims_byte_equal"] = all(same.values())
    return {"status": "pass" if all(checks.values()) else "fail", "checks": checks, "claims_equal": same}


def costs_entries(runs: dict, host: str, n: int) -> list:
    """costs_008.json's entries from the measured runs (R12): calibrator@version, mode, CPU-s and wall-s of the whole
    command, the host and n."""
    out = []
    for key, run in runs.items():
        out.append({"calibrator": run["calibrator"], "combinations": run["mode"], "cpu_s": round(run["cpu_s"], 1),
                    "wall_s": round(run["wall_s"], 1), "host": host, "n": n, "cohort": "the public example",
                    "record": "tests/acceptance/results/refs_008.json"})
    return out


def phase_refs(args):
    """T057 (FR-021, P2; cell E, Mac): the public example fitted through the CLI at the candidate's sraging commit,
    --no-combinations (the install-check reference) and the default lead combinations (the tutorial's result), one after
    the other. refs_008.json; pass iff refs_verdict.
    The fits write to a scratch directory, and the Mac ledger (tracked; its heartbeat writes during the fits) is hidden
    from `git status` (skip-worktree) while they run, so each fit's provenance reads a clean checkout; the Run envelope
    excludes both. The record is written first; only then are the references (tracked) moved into place and
    costs_008.json (tracked) written from the two commands' measured CPU and wall. rc2's first P2 record read
    development because the references were moved in before it."""
    if getattr(args, "rejudge", False):
        return phase_refs_rejudge(args)
    import resource
    import shutil
    import subprocess
    import tempfile
    moved = A3.git("diff", "--name-only", CANDIDATE_TAG, "HEAD", "--", "src").split()
    if moved and not args.dev:
        sys.exit(f"[refs] REFUSED: src differs from {CANDIDATE_TAG} ({moved}); the references are fitted at the candidate")
    run = start("refs", dev=args.dev)
    budget = Budget("refs", cap_for("refs"))
    exe = os.path.join(os.path.dirname(sys.executable), "sraging")
    fits, runs = {}, {}
    ledger_rel = os.path.relpath(L.MAC_LEDGER, REPO)
    scratch = tempfile.mkdtemp(prefix="sraging008_refs_")
    A3.git("update-index", "--skip-worktree", ledger_rel)
    try:
        for key, rel, extra, mode in REF_FITS:
            if budget.reached():
                budget.capped = True
                break
            out_json = os.path.join(scratch, os.path.basename(rel))
            cmd = [exe, "fit-cohort", "--csv", PUBLIC_CSV_REL, "--delta", "1", "--time-unit", "days", *extra,
                   "--json", out_json]
            print(f"[refs] {key}: {' '.join(cmd[1:-1])} {rel}", flush=True)
            k0, t0 = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
            p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            k1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu = (k1.ru_utime - k0.ru_utime) + (k1.ru_stime - k0.ru_stime)
            d = json.load(open(out_json)) if p.returncode in (0, 5) and os.path.exists(out_json) else {}
            cal = (d.get("provenance") or {}).get("calibrator") or {}
            runs[key] = {"returncode": p.returncode, "cpu_s": cpu, "wall_s": time.time() - t0, "mode": mode,
                         "calibrator": f"{cal.get('name')}@{cal.get('version')}", "stderr_tail": p.stderr.splitlines()[-5:],
                         "sha256": file_sha256(out_json) if d else None}
            fits[key] = d
            print(f"[refs] {key}: exit {p.returncode}, {cpu:.0f} CPU-s, {runs[key]['wall_s']:.0f} s wall", flush=True)
    finally:
        A3.git("update-index", "--no-skip-worktree", ledger_rel)
    v = refs_verdict(fits) if set(fits) == {"nocomb", "lead"} else {"status": "fail", "checks": {"both_fits": False}}
    host = host_label()
    entries = costs_entries(runs, host, 304)
    print(f"[refs] {v['status']}: {v['checks']}", flush=True)
    out = finish(run, {**v, "runs": runs, "host": host, "candidate": {"tag": CANDIDATE_TAG, "commit": A3.git("rev-parse", CANDIDATE_TAG + "^{commit}")},
                       "references": {k: {"path": r, "sha256": runs.get(k, {}).get("sha256")} for k, r, *_ in REF_FITS},
                       "costs": entries}, budget)
    for key, rel, *_ in REF_FITS:                       # tracked: after the record (the sha256s above are these bytes)
        if fits.get(key):
            shutil.copyfile(os.path.join(scratch, os.path.basename(rel)), os.path.join(REPO, rel))
    shutil.rmtree(scratch, ignore_errors=True)
    if out["status"] == "pass" and not args.dev:
        with open(os.path.join(REPO, COSTS_REL), "w") as f:
            json.dump({"schema": "sraging.costs/1", "note": "Measured on the public example by tools/acceptance_008.py "
                       "refs (spec 008 T057; research R12): CPU and wall of the whole fit-cohort command.",
                       "entries": entries}, f, indent=1)
            f.write("\n")
    if out["status"] != "pass":
        sys.exit(1)



# ------------------------------------------------------------------- refs re-judge at rc2 (Naveh 2026-12-10)
REFS_LEDGER_NOTE = "acceptance_008 refs"


def _show_bytes(head: str, rel: str) -> bytes | None:
    import subprocess
    p = subprocess.run(["git", "-C", REPO, "show", f"{head}:{rel}"], capture_output=True)
    return p.stdout if p.returncode == 0 else None


def refs_rejudge_problems(prev: dict, record_commit: str, *, head: str = "HEAD", entries=None, tag: str | None = None) -> list:
    """Why a development-labelled P2 record may not be re-judged as an acceptance run without a refit (Naveh
    2026-12-10, "Re-judge, no refit"). rc2's record read development only because phase_refs moved its own outputs into
    place before writing it (fixed in bb0a191); the re-judge checks, from committed files at `head` and the Mac ledger,
    that nothing else could have:
    (a) a passing refs record for CANDIDATE_TAG whose run started at the commit it names (`candidate.commit`), with src
        there equal to the tag's but costs_008.json (the tag may sit on a later commit: rc1's practice, and Naveh's
        answer for rc2, 2026-12-10, 'Move the tag to the ship commit');
    (b) each reference at `head` is the bytes the run wrote (the record's sha256), and its provenance names that commit
        with a clean checkout;
    (c) src at `head` differs from that commit only in costs_008.json, which holds the run's own entries;
    (d) the run is in the Mac ledger as cell E, not --dev (start() refuses a dirty checkout outside --dev), and its entry
        spans the record's writing;
    (e) the commit holding the record sits directly on the run's head (no commit during the run).
    Empty = the record stands for the candidate."""
    tag = tag or CANDIDATE_TAG                         # the record's candidate (rc2's record names rc2's tag)
    import datetime
    import hashlib
    probs = []
    fit_commit = (prev.get("candidate") or {}).get("commit") or ""
    if prev.get("phase") != "refs" or prev.get("status") != "pass":
        probs.append("(a) not a passing refs record")
    if (prev.get("candidate") or {}).get("tag") != tag or not fit_commit or prev.get("repo_head") != fit_commit:
        probs.append(f"(a) the run did not start at the commit its record names for {tag}")
    elif [f for f in A3.git("diff", "--name-only", fit_commit, tag, "--", "src").split() if f != COSTS_REL]:
        probs.append(f"(a) src at {tag} differs from the run's commit {fit_commit[:7]} beyond {COSTS_REL}")
    for key, rel, *_ in REF_FITS:
        want = (prev.get("references") or {}).get(key, {}).get("sha256")
        raw = _show_bytes(head, rel)
        if raw is None or want is None or hashlib.sha256(raw).hexdigest() != want \
                or (prev.get("runs") or {}).get(key, {}).get("sha256") != want:
            probs.append(f"(b) {rel} at {head} is not the bytes the run wrote")
            continue
        pkg = (json.loads(raw).get("provenance") or {}).get("package") or {}
        if not fit_commit or pkg.get("git_sha") != fit_commit or pkg.get("dirty") is not False:
            probs.append(f"(b) {rel}'s provenance is not the run's clean checkout: {pkg}")
    moved = [f for f in A3.git("diff", "--name-only", fit_commit or tag, head, "--", "src").split()
             if f != COSTS_REL]
    if moved:
        probs.append(f"(c) src changed since the run's commit: {moved}")
    costs = _show_bytes(head, COSTS_REL)
    if costs is None or json.loads(costs).get("entries") != prev.get("costs"):
        probs.append(f"(c) {COSTS_REL} at {head} does not hold the run's entries")
    written = datetime.datetime.strptime(prev.get("written_at", "1970-01-01T00:00:00Z"),
                                         "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
    mine = [e for e in (L.mac_entries() if entries is None else entries)
            if e.get("note") == REFS_LEDGER_NOTE and e.get("start", 0) <= written <= (e.get("end") or 0)]
    if len(mine) != 1 or mine[0].get("cell") != "E" or mine[0].get("dev") is not False:
        probs.append(f"(d) no single cell-E, non-dev ledger entry spans the record ({len(mine)} found)")
    if A3.git("rev-parse", record_commit + "^") != prev.get("repo_head"):
        probs.append(f"(e) {record_commit[:7]} does not sit directly on the run's head")
    return probs


def phase_refs_rejudge(args):
    """T057 at rc2 (Naveh 2026-12-10, "Re-judge, no refit"): refs_rejudge_problems on the committed record, and
    refs_verdict recomputed on the committed references (it must equal the record's); no fit. Writes refs_008.json with
    the run's fields, `fit_head` (the run's head) and a `rejudged` block naming the previous record by sha256; touches
    neither the references nor costs_008.json. Nothing new is charged beyond the ledger's entry for this invocation."""
    prev_path = os.path.join(REPO, REFS_RECORD_REL)
    prev = json.load(open(prev_path))
    record_commit = A3.git("log", "-1", "--format=%H", "--", REFS_RECORD_REL)
    probs = refs_rejudge_problems(prev, record_commit)
    if probs:
        sys.exit(f"[refs] REFUSED to re-judge: {probs}")
    fits = {k: json.load(open(os.path.join(REPO, rel))) for k, rel, *_ in REF_FITS}
    v = refs_verdict(fits)
    if v["status"] != "pass" or v["checks"] != prev.get("checks"):
        sys.exit(f"[refs] REFUSED to re-judge: refs_verdict on the committed references is {v['status']}: {v['checks']}")
    run = start("refs", dev=args.dev)
    keep = {k: prev[k] for k in ("runs", "host", "candidate", "references", "costs", "cap") if k in prev}
    print(f"[refs] re-judged (Naveh 2026-12-10, no refit): {v['status']}: {v['checks']}", flush=True)
    res = finish(run, {**v, **keep, "fit_head": prev["repo_head"],
                       "rejudged": {"rule": "Naveh 2026-12-10, 'Re-judge, no refit': the record read development "
                                            "because phase_refs moved its own outputs into place before writing it "
                                            "(fixed in bb0a191); refs_rejudge_problems (a)-(e) found nothing else",
                                    "previous_record_commit": record_commit,
                                    "previous_record_sha256": file_sha256(prev_path),
                                    "previous_status_for_acceptance": prev.get("status_for_acceptance"),
                                    "previous_written_at": prev.get("written_at"),
                                    "previous_wall_s": prev.get("wall_s")}})
    if res["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------------- tau (T058)
#: P1's WEXAC CPU models in R9's order (the records name EPYC 9634 and 7702, M4; e2e's 9754 stands in if one has no
#: known host); the first TAU_N_MODELS with known hosts run, each pinned to its model's hosts
TAU_MODELS = {"epyc9634": "AMD EPYC 9634 84-Core Processor", "epyc7702": "AMD EPYC 7702 64-Core Processor",
              "epyc9754": "AMD EPYC 9754 128-Core Processor"}
TAU_N_MODELS = 2                             # R9: "WEXAC nodes of two CPU models"
TAU_EXPECTED_S = 3440.0                      # 2,084 s x r_host 1.65 (gate M12) [I]
TAU_CEILING_DEX = 0.03                       # the reference condition (spec's rules table; Dn)
TAU_OPTIONS = ["--delta", "1", "--time-unit", "days", "--no-combinations"]
NO_OTHER_MAC = ("Naveh 2026-12-09 (FR-020): no Apple Silicon Mac of another generation; P1 runs on this Mac and the "
                "WEXAC CPU models")


def code_moved_since_rc1(names) -> list:
    """The src files changed since the candidate (CANDIDATE_TAG; rc1 at T058) other than P2's costs file (the plan's costs_008 exception: a data file the cost
    line prints, written from refs' record; no code)."""
    return [f for f in names if f != COSTS_REL]


def data_determined_ends(d: dict) -> dict:
    """{"<q>.<lo|hi>": value} for eta, epsilon and each combination: ends present and not box-limited (check.box_flags);
    raw beta and kappa are never compared (X). The same quantities as check's numeric layer."""
    from sraging.check import box_flags
    from sraging.claims.combinations import KEYS
    out = {}
    for q, c in (d.get("claims") or {}).items():
        if not (q in ("eta", "epsilon") or q in KEYS) or not isinstance(c, dict):
            continue
        flags = box_flags(c)
        for side, key in (("lo", "lower"), ("hi", "upper")):
            v = c.get(key)
            if v is not None and not flags[side]["box_limited"] and isinstance(v, (int, float)) and v > 0:
                out[f"{q}.{side}"] = float(v)
    return out


def tau_compute(fits: dict) -> dict:
    """FR-020 / the rules table: d = the largest pairwise |log10| difference over the ends data-determined on every host,
    d_l the largest log-likelihood difference; tau = max(1e-3, 5 d), tau_l = max(1e-4, 5 d_l). The reference condition:
    every categorical field equal across hosts (check's categorical layer, pairwise) and tau <= 0.03 dex. Pure."""
    import itertools
    import math
    from sraging.check import check
    labels = sorted(fits)
    ends = {k: data_determined_ends(fits[k]) for k in labels}
    common = sorted(set.intersection(*(set(e) for e in ends.values()))) if ends else []
    d = max((abs(math.log10(ends[a][q] / ends[b][q])) for a, b in itertools.combinations(labels, 2) for q in common),
            default=0.0)
    d_l = max((abs(float(fits[a]["loglik"]) - float(fits[b]["loglik"])) for a, b in itertools.combinations(labels, 2)),
              default=0.0)
    cat = {}
    for a, b in itertools.combinations(labels, 2):
        res = check(fits[a], fits[b], tau=1e9, tau_loglik=1e9)
        diffs = [x["field"] for x in res.differences if x["layer"] == "categorical"]
        if diffs:
            cat[f"{a}~{b}"] = diffs
    tau, tau_l = max(1e-3, 5.0 * d), max(1e-4, 5.0 * d_l)
    ok = not cat and tau <= TAU_CEILING_DEX
    return {"hosts": labels, "ends_compared": common, "d_dex": d, "d_loglik": d_l, "tau_dex": tau, "tau_loglik": tau_l,
            "categorical_differences": cat, "reference_condition": ok,
            "per_host": {k: {**ends[k], "loglik": fits[k].get("loglik")} for k in labels}}


def phase_tau(args):
    """T058 (FR-020, P1; cell T, WEXAC; the Mac host is refs' --no-combinations fit): one element per WEXAC CPU model,
    each a single-element array pinned to its model's known hosts and submitted together, then polled; tau and the
    reference condition from every host's fit. tau_008.json; pass iff the reference condition holds (else the
    fallback, T059, is Naveh's to approve)."""
    import hashlib
    import tempfile
    head = A3.git("rev-parse", "HEAD")
    moved = code_moved_since_rc1(A3.git("diff", "--name-only", CANDIDATE_TAG, "HEAD", "--", "src").split())
    if moved and not args.dev:
        sys.exit(f"[tau] REFUSED: src differs from {CANDIDATE_TAG} ({moved}); tau is measured at the candidate's code")
    short, phase = head[:7], "tau"
    by_model = hosts_by_cpu_model()
    items = [m for m, name in TAU_MODELS.items() if by_model.get(name)][:TAU_N_MODELS]
    if len(items) < TAU_N_MODELS:
        sys.exit(f"[tau] STOP: only {items} of R9's CPU models have known hosts; ask Naveh")
    csv_name = os.path.basename(PUBLIC_CSV_REL)          # the cohort keeps the Mac fit's name (its file stem)
    csv_sha = hashlib.sha256(open(os.path.join(REPO, PUBLIC_CSV_REL), "rb").read()).hexdigest()
    panel = {"fit": {"csv": csv_name, "sha256": csv_sha, "options": TAU_OPTIONS}}
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    if args.dry_run:
        for k, m in enumerate(items, 1):
            print(f"[tau] {m}: {' '.join(submit_command(paths, short, phase, k, 1, host=' '.join(by_model[TAU_MODELS[m]])))}")
        sys.exit(0)
    refs = json.load(open(os.path.join(REPO, "tests", "acceptance", "results", "refs_008.json")))
    mac_fit = json.load(open(os.path.join(REPO, REF_NOCOMB_REL)))
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    local = os.path.join(GATE, phase)
    os.makedirs(local, exist_ok=True)
    budget.remote_cpu_s = ledger_spent_h(CELL_OF[phase]) * 3600.0
    exp_h = TAU_EXPECTED_S * len(items) / 3600.0
    if not A6.wave_allowed(budget.spent_cpu_h, exp_h, cap_h) or not L.spec_allows("wexac", exp_h, gate=GATE):
        sys.exit(f"[tau] STOP: {exp_h:.2f} expected CPU-h would pass the cap {cap_h} or the WEXAC total; ask Naveh")
    with tempfile.TemporaryDirectory(prefix="sraging008_tau_") as tmp:
        probs = deploy_cell(tmp, head, paths, cell=phase, mode=phase, panel=panel,
                            data_files={csv_name: os.path.join(REPO, PUBLIC_CSV_REL)})
        if probs:
            sys.exit(f"[tau] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        rp = node_pin_problems()
        if rp:
            finish(run, {"status": "not_applicable", "reasons": rp}, budget)
            sys.exit(1)
        import re as _re
        # a re-run at the same head collects (run_waves' rule): rows already fetched are kept and an uncounted job
        # is counted; a live job of a model is polled, never resubmitted; only a model with neither is submitted
        fetch_rows(paths, local)
        done = A6.read_rows(local, items, head)
        for jid, ms in unrecorded_jobs(CELL_OF[phase], done).items():
            k = items.index(ms[0]) + 1
            rec = A6.wave_record(k, jid, head, ms, {m: done[m] for m in ms}, poll(jid, len(ms)), lsf_cpu(jid))
            ledger_add(CELL_OF[phase], rec)
            print(f"[tau] {ms}: job {jid} ran without being counted; counted now", flush=True)
        jobs = {}
        for k, m in enumerate(items, 1):
            if m in done:
                print(f"[tau] {m}: row at {short} already fetched (job {done[m].get('lsf_jobid')})", flush=True)
                continue
            jid = running_job(f"g008_{phase}_{short}_w{k}")
            if jid:
                print(f"[tau] {m}: job {jid} is still running; polling it", flush=True)
            else:
                wf = os.path.join(tmp, "run", f"wave_{k}.txt")
                open(wf, "w").write(m + "\n")
                _remote(["rsync", "-az", wf, f"{WEXAC['host']}:{paths['run']}/"])
                sub = _remote(submit_command(paths, short, phase, k, 1, host=" ".join(by_model[TAU_MODELS[m]])))
                got = _re.search(r"Job <(\d+)>", sub)
                if not got:
                    raise RuntimeError(f"bsub gave no job id: {sub!r}")
                jid = got.group(1)
                print(f"[tau] {m}: job {jid}", flush=True)
            jobs[m] = (k, jid)
        states = {m: poll(j, 1) for m, (k, j) in jobs.items()}
        fetch_rows(paths, local)
        rows = A6.read_rows(local, items, head)
        for m, (k, j) in jobs.items():
            rec = A6.wave_record(k, j, head, [m], {m: rows[m]} if m in rows else {}, states[m], lsf_cpu(j))
            ledger_add(CELL_OF[phase], rec)
        budget.remote_cpu_s = ledger_spent_h(CELL_OF[phase]) * 3600.0
        packed = fetch_then_pack(paths, local, f"sraging 008 tau {short}: rows fetched to {os.path.relpath(local, REPO)}")
    fits = {"mac": mac_fit}
    for m in items:
        r = rows.get(m) or {}
        if r.get("status") == "ok" and r.get("result"):
            fits[m] = r["result"]
    ok_hosts = sum(1 for k in fits if k != "mac") == len(items)
    t = tau_compute(fits)
    status = "pass" if ok_hosts and t["reference_condition"] else "fail"
    print(f"[tau] {status}: tau {t['tau_dex']:.3g} dex (d {t['d_dex']:.3g}), tau_l {t['tau_loglik']:.3g} nats; "
          f"categorical {t['categorical_differences'] or 'equal'}; hosts {sorted(fits)}", flush=True)
    finish(run, {"status": status, **t, "enough_hosts": ok_hosts, "other_mac": NO_OTHER_MAC,
                 "mac": {"host": refs.get("host"), "fit": REF_NOCOMB_REL,
                         "sha256": file_sha256(os.path.join(REPO, REF_NOCOMB_REL))},
                 "wexac": {m: {"host": (rows.get(m) or {}).get("host"), "cpu_model": (rows.get(m) or {}).get("cpu_model"),
                               "env": (rows.get(m) or {}).get("env"),
                               "job": (rows.get(m) or {}).get("lsf_jobid") or (jobs.get(m) or (None, None))[1],
                               "fit_sha256": (rows.get(m) or {}).get("fit_sha256"),
                               "element_cpu_s": (rows.get(m) or {}).get("element_cpu_s")} for m in items},
                 "packed": packed, "ledger": os.path.relpath(ledger_path(CELL_OF[phase]), REPO)}, budget)
    if status != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------------ plants (T060)
V033_RESULT_REL = "examples/results/itp_c2016_het3_control_female.json"
TAU_RECORD_REL = "tests/acceptance/results/tau_008.json"
REFS_RECORD_REL = "tests/acceptance/results/refs_008.json"


def plants_verdict(rows: list, protocol_rows: list) -> dict:
    """T060 (FR-022, R8): pass iff every plant and every protocol plant is judged as expected (plants_008.judge: the
    verdict with exactly its fields). A must-fail plant that check passes is CODE: it blocks the sessions. Pure."""
    every = list(rows) + list(protocol_rows)
    not_ok = [r["id"] for r in every if not r["ok"]]
    code = [r["id"] for r in every if r["expected"] == "FAIL" and r["verdict"] == "PASS"]
    return {"status": "pass" if not not_ok else "fail", "not_ok": not_ok, "code": code,
            "n_plants": len(rows), "n_protocol": len(protocol_rows)}


def _protocol_row(p, check) -> dict:
    from sraging.errors import UnsupportedOptionError
    import plants_008 as P
    try:
        res = check(p["mine"], p["reference"], protocol=True)
        verdict, fields = res.verdict, [d["field"] for d in res.differences]
    except UnsupportedOptionError as ex:
        res, verdict, fields = ex, "refused", []
    return {"id": p["id"], "change": p["change"], "expected": p["expected"], "verdict": verdict, "fields": fields,
            "ok": P.judge(p, res)}


def phase_plants(args):
    """T060 (FR-022, R8; cell B, fit-free): contracts/check.md's plants on T057's --no-combinations reference with
    T058's tau and tau_l (each P1 host's fit a must-pass plant), and the protocol plants on the same reference with
    the public example's fingerprint. plants_008.json; pass iff plants_verdict. A must-fail passed is CODE."""
    import sraging.check as SC
    from sraging.cohort import Cohort
    import plants_008 as P
    tau_rec = json.load(open(os.path.join(REPO, TAU_RECORD_REL)))
    if (tau_rec.get("status") != "pass" or tau_rec.get("status_for_acceptance") != "acceptance") and not args.dev:
        sys.exit(f"[plants] REFUSED: {TAU_RECORD_REL} is not an accepted pass; P3 runs on T058's tau (T059 first)")
    refs = json.load(open(os.path.join(REPO, REFS_RECORD_REL)))
    ref_path = os.path.join(REPO, REF_NOCOMB_REL)
    if file_sha256(ref_path) != refs["references"]["nocomb"]["sha256"]:
        sys.exit(f"[plants] REFUSED: {REF_NOCOMB_REL} differs from the one refs_008.json pinned")
    ref, v033 = json.load(open(ref_path)), json.load(open(os.path.join(REPO, V033_RESULT_REL)))
    tau, tau_l = float(tau_rec["tau_dex"]), float(tau_rec["tau_loglik"])
    hosts, host_rows = {}, {}
    for m in tau_rec["wexac"]:
        rp = os.path.join(GATE, "tau", f"{m}.json")
        hosts[m] = json.load(open(rp))["result"]
        host_rows[m] = {"path": os.path.relpath(rp, REPO), "sha256": file_sha256(rp)}
    run = start("plants", dev=args.dev)
    budget = Budget("plants", cap_for("plants"))
    plants = P.build(ref, v033, tau, tau_l, hosts=hosts)
    rows = P.run_plants(plants, ref, check=SC.check, tau=tau, tau_loglik=tau_l)
    for p, r in zip(plants, rows):
        r["change"] = p["change"]
        r["expected_fields"] = p["fields"]
    c = Cohort.from_csv(os.path.join(REPO, PUBLIC_CSV_REL), delta=1.0)
    prot = [_protocol_row(p, SC.check) for p in P.build_protocol(ref, c.ages, c.events, 1.0)]
    v = plants_verdict(rows, prot)
    for r in rows + prot:
        print(f"[plants] {'ok ' if r['ok'] else 'NOT'} {r['id']}: expected {r['expected']}, got {r['verdict']} "
              f"{r['fields'] or ''}", flush=True)
    pa = next(r for r in rows if r["id"] == "P-a")
    print(f"[plants] {v['status']}: {len(rows)} plants, {len(prot)} protocol plants; not ok {v['not_ok'] or 'none'}; "
          f"CODE {v['code'] or 'none'}; P-a {pa['expected']} at tau {tau:.3g}", flush=True)
    finish(run, {**v, "tau_dex": tau, "tau_loglik": tau_l,
                 "tau_record": {"path": TAU_RECORD_REL, "sha256": file_sha256(os.path.join(REPO, TAU_RECORD_REL))},
                 "reference": {"path": REF_NOCOMB_REL, "sha256": file_sha256(ref_path)},
                 "v033": {"path": V033_RESULT_REL, "sha256": file_sha256(os.path.join(REPO, V033_RESULT_REL))},
                 "hosts": host_rows, "plants": rows, "protocol": prot}, budget)
    if v["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------ the rehearsal (T068)
REHEARSAL_DIR_REL = "specs/008-interface-release/review/rehearsal"
REHEARSAL_SESSION_REL = "specs/008-interface-release/review/sessions/rehearsal.json"
REHEARSAL_FINDINGS_REL = f"{REHEARSAL_DIR_REL}/findings.json"
REHEARSAL_PROTOCOL_REL = f"{REHEARSAL_DIR_REL}/protocol_check.json"
REHEARSAL_BLIND_REL = f"{REHEARSAL_DIR_REL}/blind_reference.json"
REHEARSAL_KEYS_REL = (f"{REHEARSAL_DIR_REL}/agent/key_my_cohort.json",
                      f"{REHEARSAL_DIR_REL}/agent/key_my_cohort_noA030.json")
FINDING_CLASSES = ("MODEL", "CODE", "DOCS", "ENV", "USER", "MODALITY")


def rehearsal_verdict(record_problems, protocol: dict, record: dict, findings: dict) -> dict:
    """contracts/acceptance.md `rehearsal`: the session record validates (`record_problems` empty); its protocol check
    against the blind reference PASSES, or each difference carries a class; every finding has an id and one of the
    rules' classes; every DOCS and CODE finding names the candidate that fixed it (`fixed_in`) before any human
    session. Until T069 ships those fixes the verdict is fail with `fixes_pending` listing them."""
    reasons = []
    if record_problems:
        reasons.append(f"session record invalid: {record_problems}")
    if protocol.get("verdict") != "PASS":
        unclassified = [d.get("field") for d in protocol.get("differences") or [] if d.get("class") not in FINDING_CLASSES]
        if unclassified or not protocol.get("differences"):
            reasons.append(f"protocol check {protocol.get('verdict')} with unclassified differences {unclassified}")
    ref_fp = protocol.get("reference_data_sha256")
    if ref_fp and (record.get("fingerprints") or {}).get("reference") != ref_fp:
        reasons.append("the record's reference fingerprint is not the blind reference's")
    fs = findings.get("findings") or []
    ids = [f.get("id") for f in fs]
    bad = [f.get("id") for f in fs if not f.get("id") or f.get("class") not in FINDING_CLASSES]
    if bad or len(set(ids)) != len(ids):
        reasons.append(f"findings without an id or a rules class, or repeated ids: {bad}")
    pending = [f["id"] for f in fs if f.get("class") in ("DOCS", "CODE") and not f.get("fixed_in")]
    if pending:
        reasons.append(f"{len(pending)} DOCS/CODE findings not yet fixed in a candidate (T069)")
    by_class = {c: sum(1 for f in fs if f.get("class") == c) for c in FINDING_CLASSES}
    return {"status": "fail" if reasons else "pass", "reasons": reasons, "fixes_pending": pending,
            "findings_by_class": {c: n for c, n in by_class.items() if n}, "n_findings": len(fs)}


def phase_rehearsal(args):
    """T068 (FR-023, SC-004; cell L, fit-free here: the fits ran in the session and are charged to L): validate the
    rehearsal's session record, recompute S1-S5, read the protocol check against the blind reference and the
    observer's classified findings; rehearsal_008.json. Pass iff rehearsal_verdict (every DOCS and CODE finding fixed
    in a later candidate, so the T068 run records fail with the fixes pending; T069 re-runs it naming rc3)."""
    import sessions_008 as S
    rec = json.load(open(os.path.join(REPO, REHEARSAL_SESSION_REL)))
    try:
        S.validate_record(rec)
        problems = []
    except S.SessionRecordError as e:
        problems = [str(e)]
    prot = json.load(open(os.path.join(REPO, REHEARSAL_PROTOCOL_REL)))
    blind = json.load(open(os.path.join(REPO, REHEARSAL_BLIND_REL)))
    findings = json.load(open(os.path.join(REPO, REHEARSAL_FINDINGS_REL)))
    run = start("rehearsal", dev=args.dev)
    budget = Budget("rehearsal", cap_for("rehearsal"))
    if prot.get("reference", {}).get("sha256") != file_sha256(os.path.join(REPO, REHEARSAL_BLIND_REL)):
        problems.append("protocol_check.json's reference is not the committed blind reference")
    prot_v = {**prot, "reference_data_sha256": blind["cohort"]["data_sha256"]}
    v = rehearsal_verdict(problems, prot_v, rec, findings)
    s = S.recompute_s(rec)
    print(f"[rehearsal] {v['status']}: record {'valid' if not problems else 'INVALID'}; protocol {prot['verdict']}; "
          f"S {[s[k] for k in ('S1', 'S2', 'S3', 'S4', 'S5')]}; findings {v['findings_by_class']}; pending "
          f"{len(v['fixes_pending'])}", flush=True)
    rel = lambda p: {"path": p, "sha256": file_sha256(os.path.join(REPO, p))}   # noqa: E731
    finish(run, {**v,
                 "session": {**rel(REHEARSAL_SESSION_REL), "pseudonym": rec["pseudonym"], "kind": rec["kind"],
                             "s": {k: s[k] for k in ("S1", "S2", "S3", "S4", "S5")}, "why": s.get("why"),
                             "misreadings": rec["reading"]["misreadings"], "t": rec["t"],
                             "wall_min": rec["wall_min"], "fits": rec["fits"],
                             "sr_calibration_commit": rec["sr_calibration_commit"],
                             "sraging_commit": rec["sraging_commit"]},
                 "protocol_check": {**rel(REHEARSAL_PROTOCOL_REL), "verdict": prot["verdict"],
                                    "differences": prot.get("differences")},
                 "blind_reference": {**rel(REHEARSAL_BLIND_REL), "data_sha256": blind["cohort"]["data_sha256"]},
                 "keys": [rel(k) for k in REHEARSAL_KEYS_REL],
                 "findings": {**rel(REHEARSAL_FINDINGS_REL), "candidate": findings.get("candidate"),
                              "list": findings["findings"]},
                 "cell_L_spent_h": round(L.cell_spent_h("L"), 3)}, budget)
    if v["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------------- the table
def _todo(name):
    def phase(args):
        sys.exit(f"{name}: not implemented yet (specs/008-interface-release/tasks.md {TASK[name]})")
    phase.__name__ = f"phase_{name}"
    return phase


PHASE_FUNCS = {p: _todo(p) for p in PHASES}
PHASE_FUNCS["t001"] = phase_t001
PHASE_FUNCS["claims"] = phase_claims
PHASE_FUNCS["compare_cli"] = phase_compare_cli
PHASE_FUNCS["census"] = phase_census
PHASE_FUNCS["f0"] = phase_f0
PHASE_FUNCS["refs"] = phase_refs
PHASE_FUNCS["tau"] = phase_tau
PHASE_FUNCS["plants"] = phase_plants
PHASE_FUNCS["rehearsal"] = phase_rehearsal


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--dev", action="store_true", help="development run: never counts; charged to cell B")
    ap.add_argument("--dry-run", action="store_true", help="the WEXAC phases: print the exact commands; contact nothing")
    ap.add_argument("--rejudge", action="store_true",
                    help="compare_cli: re-judge the committed record's archived row (R11 as amended), no new "
                         "call; refs: re-judge the committed P2 record (Naveh 2026-12-10), no refit")
    ap.add_argument("--workers", type=int, default=10, help="claims: spec 003's worker processes (default 10)")
    args = ap.parse_args(argv)
    if args.dry_run and WHERE[args.phase] != "wexac":
        ap.error("--dry-run is the WEXAC phases'")
    dispatch(args)


if __name__ == "__main__":
    main()
