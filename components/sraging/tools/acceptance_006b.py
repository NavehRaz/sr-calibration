"""Spec 006b's acceptance phases (specs/006b-profile-1-0/contracts/acceptance.md; research R12).

    .venv/bin/python tools/acceptance_006b.py <phase> [--dev] [--dry-run] [--resume JOBID --job-head SHA]

Phases: census, ids, shim (Mac, fit-free or tiny), g1, pc1, pc2 (WEXAC), g2a, g2b (WEXAC), stored (Mac, 0 fits),
pilot and g3 (WEXAC, one cell: the pilot is G3's wave 0), unchanged (the MAIN checkout).

Every phase runs through spec 003's `acceptance_003.Run` (suffix "006b"): a clean committed tree, its price printed
first, its result in tests/acceptance/results/<phase>_006b.json with the repo head, the host and its cost. `stored` and
`g3` read G3's rules, so a non-dev run needs tests/acceptance/rules_006b.toml committed with `frozen = true` (Naveh's
OK, T041); `pilot` records CPU only and may run before the freeze, and every other phase reads no rule. `--dev` runs a
pilot, labelled "development", which never counts. CPU is this process's plus its children's plus a WEXAC job's; a phase
that reaches its cap (CAPS, the same as rules_006b.toml's [caps]) stops, keeps what finished and reads `capped`, never
PASS. The pilot and g3 spend from one cap (CELL_OF). WEXAC's file rule (Naveh, 2026-11-17; research R12): one `-o` log
per element and no `-e`, and each batch's logs and deploy tree are packed with tarpack.sh once its rows are fetched.
The generic WEXAC helpers are spec 006's, imported.
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
import tomllib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.pycache_prefix = os.path.join(REPO, ".cache", "pycache")

import acceptance_003 as A3  # noqa: E402
import acceptance_005 as A5  # noqa: E402
import acceptance_003b as A3B  # noqa: E402
import acceptance_004 as A4  # noqa: E402
import acceptance_006 as A6  # noqa: E402
from acceptance_005 import (Budget, FREEZE_PY, counts_as_pass, file_sha256, phase_status, run_capped,  # noqa: E402,F401
                            runtime_pins, runtime_problems)
from acceptance_006 import (LSF, SSH_OPTS, THREAD_ENV, array_done, array_states, bhist_elements, lsf_cpu,  # noqa: E402,F401
                            pack_waves, poll_array, running_job, wave_allowed)

RULES_REL = "tests/acceptance/rules_006b.toml"
RULES = os.path.join(REPO, RULES_REL)

PHASES = ("census", "ids", "shim", "g1", "pc1", "pc2", "g2a", "g2b", "stored", "pilot", "g3", "unchanged")
#: contracts/acceptance.md and tasks T002, in CPU-h; rules_006b.toml's [caps] repeats them (tests/unit/
#: test_acceptance_006b.py checks it). The pilot and g3 are one cell, so both read 82.
CAPS = {"census": 1.0, "ids": 1.5, "shim": 0.6, "g1": 20.0, "pc1": 2.0, "pc2": 6.0, "g2a": 10.0, "g2b": 10.0,
        "stored": 0.4, "pilot": 82.0, "g3": 82.0, "unchanged": 1.25}
#: the cells that are not phases: spec 001's claims re-run (T049), G1's conditional re-run (FR-018), fits outside a cell
EXTRA_CAPS = {"claims": 8.2, "g1-rerun": 20.0, "dev": 4.0}
#: the cap cell a phase spends from: the pilot is G3's wave 0, so both count against one 82
CELL_OF = {p: p for p in PHASES} | {"pilot": "g3"}
#: the phases that read G3's rules, so a non-dev run needs the freeze (the pilot reads CPU only)
RULE_GATED = ("stored", "g3")
#: where each phase's CPU is spent (the Mac and WEXAC are counted separately)
WHERE = {"census": "mac", "ids": "mac", "shim": "mac", "g1": "wexac", "pc1": "wexac", "pc2": "wexac", "g2a": "wexac",
         "g2b": "wexac", "stored": "mac", "pilot": "wexac", "g3": "wexac", "unchanged": "mac"}
PRICE = {"census": "0.5 CPU-h, Mac, fit-free [I]", "ids": "0.8 CPU-h, Mac, 2 known-answer fits [I]",
         "shim": "0.5 CPU-h, Mac, 2 cohorts and the planted swap [I]", "g1": "16 CPU-h, WEXAC, 40 cohorts [I]",
         "pc1": "1.5 CPU-h, WEXAC, one re-fit [I]", "pc2": "3 CPU-h, WEXAC, one J-configuration fit with its leverage check [I]",
         "g2a": "8 CPU-h, WEXAC [I]", "g2b": "8 CPU-h, WEXAC, up to 10 cohorts [I]",
         "stored": "seconds, Mac, 0 fits [I]",
         "pilot": "pilot + g3: 65.5 CPU-h, WEXAC (44.5 at r 1.5), the pilot's 6 cohorts first [I]",
         "g3": "pilot + g3: 65.5 CPU-h, WEXAC (44.5 at r 1.5), 85 cohorts in waves [I]",
         "unchanged": "1.0 CPU-h, Mac, the MAIN checkout (+ the claims re-run 6.6) [I]"}
#: where and at what price the cells that are not phases run (EXTRA_CAPS): G1's conditional re-run (FR-018)
EXTRA_WHERE = {"g1-rerun": "wexac"}
EXTRA_PRICE = {"g1-rerun": "16 CPU-h, WEXAC, spec 001's 40 again at the final head, both sides side by side (FR-018) [I]"}


def where_of(phase) -> str:
    """Where a phase or an extra cell spends its CPU (WHERE, else EXTRA_WHERE)."""
    return WHERE[phase] if phase in WHERE else EXTRA_WHERE[phase]


def price_of(phase) -> str:
    return PRICE[phase] if phase in PRICE else EXTRA_PRICE[phase]


#: the task that builds each phase (tasks.md); every phase is a stub until its task lands
TASK = {"census": "T019/T032", "ids": "T027", "shim": "T014", "g1": "T015", "pc1": "T024", "pc2": "T030",
        "g2a": "T033", "g2b": "T034", "stored": "T037", "pilot": "T038", "g3": "T038", "unchanged": "T050"}


def read_rules() -> dict:
    return tomllib.load(open(RULES, "rb"))


# --------------------------------------------------------------------------------------------- the envelope
def start(phase, *, dev) -> "A3.Run":
    """Spec 003's Run (suffix 006b): refuses a dirty tree or an uncommitted manifest unless dev; a non-dev run of a
    phase that reads a rule (RULE_GATED) also needs rules_006b.toml frozen (T041)."""
    if not dev and phase in RULE_GATED and not read_rules().get("frozen"):
        sys.exit(f"[{phase}] REFUSED: {RULES_REL} is not frozen (frozen = false): no non-dev run before the freeze "
                 f"with Naveh's OK (tasks T041); pass --dev for a pilot that never counts")
    return A3.Run(phase, manifests=[RULES_REL], dev=dev, cost=price_of(phase), suffix="006b")


def cap_for(phase) -> float:
    """The phase's cap in CPU-h: CAPS (the pilot's is g3's cell), or EXTRA_CAPS for the cells that are not phases."""
    return float(CAPS[phase] if phase in CAPS else EXTRA_CAPS[phase])


def finish(run, payload: dict, budget: Budget | None = None):
    out = dict(payload)
    out["manifests_sha256"] = {m: file_sha256(os.path.join(REPO, m)) for m in run.manifests
                               if os.path.exists(os.path.join(REPO, m))}
    if budget is not None:
        out["cap"] = {**budget.record(), "where": where_of(run.phase)}
        out["status"] = phase_status(out.get("status"), budget)
    return run.write(out)


# ------------------------------------------------------------------------- the WEXAC cells (FR-018, FR-022; R12)
#: ~/.ssh/config's alias and the pinned venv (checked against uv.lock at each submit); everything remote lives under
#: ~/sraging_006b/<head7>/
WEXAC = {"host": "wexac", "python": "~/sraging_cov003/venv/bin/python", "root": "sraging_006b"}
#: the lab's archiver (wiki pages/wexac.md "File count"): `-r` the archive's owner, `-z` compressed, one logged archive
TARPACK = "~/tar_cleanup/tarpack.sh"
TARPACK_RECIPIENT = "sraging"


def cell_paths(short, phase) -> dict:
    """One phase's cell on WEXAC, all under ~/sraging_006b/<head7>/<phase>/ (`root`, its deploy tree): its own copy
    of the committed tree (repo), the arrays it ships (data), what the elements read (run: panel.json, job.sh, the wave
    files), their rows (out) and their `-o` logs (logs). Each phase's tree is packed alone once its rows are fetched
    (R12), so packing one cell never touches another's."""
    root = f"{WEXAC['root']}/{short}/{phase}"
    return {"root": root, "repo": f"{root}/repo", "data": f"{root}/data", "run": f"{root}/run", "out": f"{root}/out",
            "logs": f"{root}/logs"}


def job_script(paths, mode="g1") -> str:
    """The array element's script: the single-thread environment, then one `gate_006b.py element <mode>` per
    $LSB_JOBINDEX (its wave file is the script's $1)."""
    return ("#!/bin/bash\n"
            f"export {THREAD_ENV}\n"
            f"cd $HOME/{paths['repo']}\n"
            f"exec {WEXAC['python']} tools/gate_006b.py element {mode} --panel $HOME/{paths['run']}/panel.json "
            f"--wave $HOME/{paths['run']}/$1 --index $LSB_JOBINDEX --data $HOME/{paths['data']} "
            f"--out $HOME/{paths['out']}\n")


def submit_command(paths, short, phase, k, n) -> list:
    """bsub with one `-o` log per element and no `-e` (stderr goes into the same file): the lab's file-count rule."""
    name = f"g006b_{phase}_{short}_w{k}"
    res = f"{LSF['select']} rusage[mem={LSF['mem_mb']}] span[hosts=1]"
    return ["ssh", WEXAC["host"], f"cd ~/{paths['run']} && bsub -q {LSF['queue']} -W {LSF['wlimit']} -n 1 -R "
                                  f"{shlex.quote(res)} -J {shlex.quote(name + f'[1-{n}]')} -o ~/{paths['logs']}/%J_%I.out "
                                  f"./job.sh wave_{k}.txt"]


def pack_command(path, note, mode, age_min=None, name=None) -> list:
    """`ssh wexac ~/tar_cleanup/tarpack.sh -r sraging -z [-a MIN] -N "<note>" <mode> <path>`: mode "tree" packs a deploy
    dir, "files" packs a directory's loose files (then `path` is "<dir> '*.out'"). tarpack skips files modified in
    the last 2 days unless `-a MIN` says otherwise (lsf-cluster skill, "File count"): a batch packed as soon as its rows
    are fetched passes age_min=0."""
    age = "" if age_min is None else f"-a {int(age_min)} "
    if name is None and mode.split()[0] == "files":
        name = "logs"                        # else the archive reads archive_archive_<date>
    nm = "" if name is None else f"-n {shlex.quote(name)} "
    return ["ssh", WEXAC["host"], f"{TARPACK} -r {TARPACK_RECIPIENT} -z {age}{nm}-N {shlex.quote(note)} {mode} {path}"]


def pack(paths, note, mode="tree", age_min=None, name=None):
    """Pack a batch's deploy tree or logs once its rows are fetched (R12). tarpack removes the originals only after
    verifying the archive against the disk, and logs it (the file rule's default); deleting without an archive needs
    Naveh's OK and is never done here. `name`: the archive's name (a cell packing its logs once per wave names each
    wave's, so two archives of one day never share a name)."""
    for path in paths:
        A5._remote(["ssh", *SSH_OPTS, *pack_command(path, note, mode, age_min, name)[1:]])


# ------------------------------------------------------------------------------------------------ the phases
def _todo(name):
    def phase(args):
        sys.exit(f"{name}: not implemented yet (specs/006b-profile-1-0/tasks.md {TASK[name]})")
    phase.__name__ = f"phase_{name.replace('-', '_')}"
    return phase


# ------------------------------------------------------------------------------------- census, part A (T019)
CENSUS_003B = os.path.join(REPO, "tests", "acceptance", "results", "census_003b.json")
#: a `--dev` run is a smoke: the first rows only, never counted
DEV_ROWS = 20
NODE_FIELDS = ("nodes", "tau_max", "L", "N", "dt")


def library_root(version="v6") -> str:
    """The tester's library, read-only: SRAGING_TESTER_V6, else under the tools' tester checkout (`oracle_v033.TESTER`:
    SRAGING_TESTER_ROOT, else this machine's default; the released adapter has no machine path since 0.1.0)."""
    env = os.environ.get("SRAGING_TESTER_V6")
    if env:
        return env
    import oracle_v033
    return os.path.join(oracle_v033.TESTER, "data", "library", version)


_MANIFESTS: dict = {}


def library_cohort(cid, root=None):
    """(Cohort, spec window) of a library cohort as the tester shows it to a method: the arrays through the tester's
    window rule (compat/tester_f94ec2b, verbatim), delta from the spec (None: continuous times). Read-only, no srbench
    import, no oracle. Raises `CohortDataError`/`CohortSpecError` where sraging's Cohort refuses the rows."""
    import json
    import numpy as np
    from sraging import Cohort
    from sraging.compat.tester_f94ec2b.observation import apply_window
    root = root or library_root()
    if root not in _MANIFESTS:
        _MANIFESTS[root] = {s["cohort_id"]: s for s in json.load(open(os.path.join(root, "manifest.json")))["specs"]}
    spec = _MANIFESTS[root][cid]
    with np.load(os.path.join(root, "cohorts", f"{cid}.npz")) as z:
        ages, events = np.asarray(z["ages"], float), np.asarray(z["events"], int)
    win = None if spec.get("window") is None else tuple(float(x) if x is not None else float("inf")
                                                       for x in spec["window"])
    ages, events = apply_window(ages, events, win)
    d = spec.get("delta")
    return Cohort.from_arrays(ages, events, delta=d, continuous=d is None, name=cid, window=win), win


def jax2_reference(cohort) -> dict:
    """J 1.0.1's grid of a cohort, the other side of the census: `profile_jax2.fit_inputs` on the 1.0.1 port, then
    `early_schedule` where the grid carries an early mesh. nodes is None for the uniform grid."""
    from sraging.calibrators import profile_jax2 as PJ
    port = PJ.PORTS["1.0.1"]
    fi = PJ.fit_inputs(cohort, "profile_jax2", port=port)
    kw = fi["kw"]
    early = kw.get("early")
    nodes = None
    if early is not None:
        tau = port.fp_jax.early_schedule(kw["dt"], kw["tau_max"], early.get("nstart", 20), early["dt0"],
                                         early["ratio"])[1]
        nodes = tuple(float(x) for x in tau)
    return {"nodes": nodes, "tau_max": float(kw["tau_max"]), "L": float(fi["L"]), "N": int(kw["N"]),
            "dt": float(kw["dt"]), "Gtol": float(kw["Gtol"]), "early": None if early is None else dict(early)}


def policy_nodes(cohort) -> dict:
    """The "jax2-1.0.1" policy's values in the reference's terms (dt is the uniform step, after any graded start)."""
    from sraging.engine.grid import GridPolicy
    g = GridPolicy("jax2-1.0.1").grid(cohort, "bdf2")
    return {"nodes": g.nodes, "tau_max": g.tau_max, "L": g.L, "N": g.N, "dt": g.dt if g.nodes is None else g.dt_tail}


def _equal(f, a, b) -> bool:
    if f == "nodes":
        return (a is None and b is None) or (a is not None and b is not None and len(a) == len(b)
                                              and all(A3B.bit_equal(x, y) for x, y in zip(a, b)))
    return A3B.bit_equal(a, b)


def graded_start_difference(ref: dict) -> dict | None:
    """D-214: the engine's `graded_start` (same dt0, ratio, dt and tau_max) against `early_schedule`'s nodes: the node
    counts, how many common indices differ, the largest |difference| and the first index that differs. None where the
    grid is uniform (no early mesh)."""
    import numpy as np
    from sraging.engine.grid import graded_start
    if ref["nodes"] is None:
        return None
    e = ref["early"]
    a = np.asarray(ref["nodes"], float)
    try:
        b = np.asarray(graded_start(e["dt0"], e["ratio"], ref["dt"], ref["tau_max"]), float)
    except ValueError as ex:
        return {"error": str(ex), "n_early_schedule": int(a.size)}
    m = min(a.size, b.size)
    diff = np.flatnonzero(a[:m] != b[:m])
    return {"n_early_schedule": int(a.size), "n_graded_start": int(b.size), "n_differ": int(diff.size),
            "max_abs_diff": float(np.max(np.abs(a[:m] - b[:m]))) if m else 0.0,
            "first_diff": int(diff[0]) if diff.size else None, "same_count": bool(a.size == b.size)}


def node_census(rows, cohort_of, reference_of=jax2_reference, policy_of=policy_nodes, budget=None) -> dict:
    """The node census over `rows` ([cid, view, ...]): the policy against J's reference on nodes, tau_max, L, N and dt.
    A windowed cohort must be refused by name (an UnsupportedOptionError naming W and H); it is counted, not compared.
    `cohort_of(cid, view)` gives the Cohort (it may raise: the row is `rejected`, a failure unless windowed)."""
    from sraging.errors import UnsupportedOptionError
    compared, differ, refused, rejected, bad_refusals, d214 = 0, [], [], [], [], []
    seen = 0
    for r in rows:
        if budget is not None and budget.reached():
            budget.capped = True
            break
        seen += 1
        cid, view = r[0], r[1]
        try:
            c = cohort_of(cid, view)
        except Exception as ex:                                  # noqa: BLE001 -- recorded per row
            rejected.append({"cid": cid, "view": view, "error": f"{type(ex).__name__}: {str(ex)[:120]}"})
            continue
        if getattr(c, "window", None) is not None:
            try:
                policy_of(c)
                bad_refusals.append({"cid": cid, "view": view, "why": "a windowed cohort was not refused"})
            except UnsupportedOptionError as ex:
                if "profile_jax2_w" in str(ex) and "profile_jax2_h" in str(ex):
                    refused.append({"cid": cid, "view": view})
                else:
                    bad_refusals.append({"cid": cid, "view": view, "why": f"refused without naming W and H: {ex}"})
            continue
        ref, got = reference_of(c), policy_of(c)
        bad = [f for f in NODE_FIELDS if not _equal(f, ref.get(f), got.get(f))]
        compared += 1
        if bad:
            differ.append({"cid": cid, "view": view, "fields": bad})
        d = graded_start_difference(ref)
        if d is not None:
            d214.append({"cid": cid, "view": view, **d})
    ok = not differ and not bad_refusals and not [x for x in rejected if x["cid"] not in {y["cid"] for y in refused}]
    return {"rows": len(rows), "rows_done": seen, "compared": compared, "equal": compared - len(differ), "differences": differ,
            "windowed_refused": len(refused), "refused_rows": refused, "bad_refusals": bad_refusals,
            "rejected": rejected, "ok": bool(ok), "d214_rows": d214}


def d214_block(rows: list) -> dict:
    """The D-214 summary over `graded_start_difference` rows (Delta-ll at J's stored theta-hat is T032's)."""
    ok = [x for x in rows if "error" not in x]
    differ = [x for x in ok if x["n_differ"] or not x["same_count"]]
    return {"cohorts": len(rows), "errors": len(rows) - len(ok), "identical": len(ok) - len(differ),
            "differing": len(differ), "count_differs": sum(1 for x in ok if not x["same_count"]),
            "max_abs_diff": max((x["max_abs_diff"] for x in ok), default=0.0),
            "first_diff_min": min((x["first_diff"] for x in differ if x["first_diff"] is not None), default=None),
            "first_diff_max": max((x["first_diff"] for x in differ if x["first_diff"] is not None), default=None),
            "delta_ll": "not measured here: T032 (the G2 block) holds J's stored theta-hat Delta-ll",
            "rows": rows}


def census_rows() -> list:
    import json
    return json.load(open(CENSUS_003B))["table"]


def phase_census(args):
    """T019 part A: the node census and D-214's node differences, fit-free, on 003b's census rows. T032 part B: the G2
    block (Delta = ll_v1 - ll_v033 on GridPolicy("v033") at the four sources' points, each claim's bound and the
    selection, `census_g2`) and D-214's Delta-ll at J's theta-hat on the 85. One cap (1.0) for both. pass needs part A
    and every G2 source done; a source pending G1 reads `incomplete` (the census re-runs after G1), never pass."""
    run = start("census", dev=args.dev)
    rows = census_rows()
    if args.dev:
        rows = rows[:DEV_ROWS]
    root = library_root()
    cache = {}

    def cohort_of(cid, view):
        if cid not in cache:
            cache[cid] = library_cohort(cid, root)[0]
        return cache[cid]

    budget = Budget("census", cap_for("census"))
    res = node_census(rows, cohort_of, budget=budget)
    d214 = d214_block(res.pop("d214_rows"))
    full = not args.dev
    ok_a = res.pop("ok") and not budget.capped and (not full or res["rows"] == A3B.CENSUS_EXPECT["rows"])
    print(f"[census] nodes: {res['equal']} of {res['compared']} compared rows equal; {res['windowed_refused']} windowed "
          f"refused by name; {len(res['rejected'])} rejected; D-214: {d214['differing']} of {d214['cohorts']} "
          f"graded cohorts differ (max |d| {d214['max_abs_diff']:.3g})", flush=True)
    for d in res["differences"][:20]:
        print(f"  DIFFERS {d['cid']} {d['view']}: {d['fields']}", flush=True)
    g2, dll = census_g2(budget, read_rules(), dev=args.dev)
    d214["delta_ll"] = dll
    for name, blk in g2["sources"].items():
        print(f"[census] g2 {name}: {blk['status']}, {len(blk.get('cohorts') or [])} cohorts", flush=True)
    print(f"[census] g2: {g2['n_selected']} cohort(s) selected for G2b "
          f"{[(s['key'], round(s['bound_dex'], 4)) for s in g2['selection']]}; complete {g2['complete']}; D-214 "
          f"Delta-ll {dll.get('status')} (max |d| {dll.get('max_abs')})", flush=True)
    ok = ok_a and g2["complete"] and dll.get("status") == "done"
    status = "pass" if ok else ("fail" if not ok_a else "incomplete")
    finish(run, {"status": status, "full": full, "census_source": os.path.relpath(CENSUS_003B, REPO),
                 "provenance": A3B.provenance(library="v6"), "nodes": res, "d214": d214, "g2": g2}, budget)
    if not ok:
        sys.exit(1)

# ------------------------------------------------------------------------------------------ stored (T037)
STORED_RUNS = {"J": "jax2-v6-full-bign", "V": "jax033-v6-full-bign", "null": "null_prior-v6-full-bign"}
PINS_REL = "tests/acceptance/pins_003g.json"
STORED_N = 85
#: the gate's numbers (seed gate M5, M6, M11) the stored phase reproduces; reported beside the measured ones, never gating
STORED_EXPECTED = {"R-E": {"n_ends": 337, "n_moved": 95, "share": 0.282, "ends_above_0p1_dex": 6,
                           "cohorts_above_0p1_dex": 3, "beta_share": 0.359},
                   "R-L": {"n_below": 11}, "R-S": {"bisect": 25, "inner_polish": 44, "widen": 12},
                   "R-C@0.8": {"eta": 3, "epsilon": 5, "beta": 7}, "R-C@0.9": {"epsilon": 4, "beta": 3},
                   "R-W@0.9": {"median_ratio": 0.90}}
R_T_NOTE = ("its defect is not demonstrable on stored records (shown on the planted unit case); its equal case is J's own "
            "W, ll(truth) on the J configuration's objective against J's stored best loglik (`stored_rt`)")
#: R-T's equal case: the cohorts (J's cheapest by stored CPU) on which the J configuration's objective is also read at
#: J's best point, against J's stored loglik (the two numerics at one theta, reported beside W)
N_RT_CHECK = 5
G2A_RESULT = os.path.join(REPO, "tests", "acceptance", "results", "g2a_006b.json")
#: the precondition's populations (rules_006b.toml [precondition] population) as a test on a G2a pair's cohort id
PRECONDITION_POPULATIONS = {"pure synthetic": lambda cid: cid.startswith("pure-k")}
GROSS_SHAPE_CHANGES = 8


class _Store:
    """Just the store's record path, for `Pins.read_record`."""

    def __init__(self, root):
        self.root = root

    def _path(self, key):
        return os.path.join(self.root, "data", "store", key[:2], key[2:4], key + ".json")


def medium85_ids(specs: list) -> list:
    """The pure cohorts among the first 360 `main` cohorts of the v6 manifest in `position` order (rules_006b.toml)."""
    main = sorted((s for s in specs if s["group"] == "main"), key=lambda s: s["position"])
    return [s["cohort_id"] for s in main[:360] if s["arm"] == "pure"]


def load_stored(root=None, pins_path=None, *, ids_of=None, runs=None, expect=STORED_N) -> dict:
    """{"ids", "specs": {cid: spec}, "all_specs": [every v6 spec], "records": {label: {cid: record}}, "problems": [...]}
    for medium pure 85 (or `ids_of(specs)`'s cohorts, `expect` of them, from `runs`, default STORED_RUNS): the v6
    manifest, the run manifests and each record read once, read-only, from the tools' tester root
    (`oracle_v033.TESTER`) and checked against pins_003g.json. Any refusal, missing file or a count other than `expect`
    is a problem (the phase is then not_applicable, never a pass)."""
    import json
    import oracle_v033
    from sraging.adapters import srbench as ADP
    from sraging.errors import UnsupportedOptionError
    root = root or oracle_v033.TESTER
    ids_of, runs = ids_of or medium85_ids, runs or STORED_RUNS
    out = {"ids": [], "specs": {}, "all_specs": [], "records": {k: {} for k in runs}, "problems": []}
    try:
        pins = ADP.load_pins(pins_path or os.path.join(REPO, PINS_REL), root)
        man = json.loads(pins.read_file(pins.data["libraries"]["v6"]["path"]))
        specs = {s["cohort_id"]: s for s in man["specs"]}
        ids = ids_of(man["specs"])
        out["ids"], out["specs"], out["all_specs"] = ids, {c: specs[c] for c in ids}, list(man["specs"])
        store = _Store(root)
        for label, run in runs.items():
            rman = json.loads(pins.read_file(os.path.join("runs", f"{run}.json")))
            for c in ids:
                out["records"][label][c] = json.loads(pins.read_record(run, c, rman["keys"][c], store))
    except (UnsupportedOptionError, OSError, KeyError, ValueError) as ex:
        out["problems"].append(f"{type(ex).__name__}: {str(ex)[:300]}")
    if not out["problems"] and len(out["ids"]) != expect:
        out["problems"].append(f"the stored set has {len(out['ids'])} cohorts, expected {expect}")
    return out


def _claims(record) -> dict:
    """{param: {shape, lower, upper, point}} of a stored record's claim set; a parameter it does not claim is "none"."""
    got = {c["parameter"]: c for c in record["claim_set"].get("claims", [])}
    out = {}
    for p in ("eta", "beta", "epsilon", "kappa"):
        c = got.get(p) or {}
        out[p] = {"shape": c.get("shape", "none"), "lower": c.get("lower"), "upper": c.get("upper"),
                  "point": c.get("point")}
    return out


def _truth(spec) -> dict:
    L = float(spec["L_phys"])
    return {"eta": spec["rho_eta"] / L / L, "beta": spec["rho_beta"] / L, "epsilon": spec["rho_eps"] / L,
            "kappa": float(spec["kappa"])}


def _stages(record) -> dict:
    d = record["claim_set"].get("diagnostics") or {}
    return {"bisect": int((d.get("bracket_bisect") or {}).get("n_nodes") or 0),
            "inner_polish": int((d.get("inner_polish") or {}).get("n_improved") or 0),
            "widen": int((d.get("self_consistency") or {}).get("n_changed") or 0)}


def _null_width(record) -> dict:
    import math
    out = {}
    for p, c in _claims(record).items():
        out[p] = math.log10(c["upper"] / c["lower"]) if c["shape"] == "closed" else None
    return out


def equal_rows(data) -> list:
    """Paired rows with J on both sides: the engine's claims, stages and status are J's record, its ll(theta-hat) is
    J's best point (a re-centred theta-hat), and ll(truth) is set to ll(theta-hat), so R-T is vacuous (the stored
    records have no ll at the truth). `j_theta_hat_loglik` (J's theta-hat's own ll) is kept for the R-L defect."""
    import copy
    rows = []
    for c in data["ids"]:
        rj, spec = data["records"]["J"][c], data["specs"][c]
        est = ((rj["claim_set"].get("diagnostics") or {}).get("estimate")) or {}
        ll_theta = est.get("theta_hat_loglik")
        best = (est.get("best_point") or {}).get("loglik", ll_theta)
        claims, stages = _claims(rj), _stages(rj)
        status = rj.get("status", "ok")
        rows.append({"cohort": c, "cluster_key": spec["cluster_key"],
                     "status": {"engine": status, "J": status},
                     "claims": {"engine": copy.deepcopy(claims), "J": copy.deepcopy(claims)},
                     "truth": _truth(spec), "ll_hat": best, "ll_truth": best, "j_best_loglik": best,
                     "j_theta_hat_loglik": ll_theta,
                     "stages": {"engine": dict(stages), "J": dict(stages)},
                     "null_closed_width_dex": _null_width(data["records"]["null"][c])})
    return rows


def _with(rows) -> list:
    import copy
    return [copy.deepcopy(r) for r in rows]


def defect_e(rows, data) -> list:
    """R-E's real defect: the engine side is v0.3.3's stored claims."""
    out = _with(rows)
    for r in out:
        r["claims"]["engine"] = _claims(data["records"]["V"][r["cohort"]])
    return out


def defect_narrow(rows, f, params=("eta", "beta", "epsilon")) -> list:
    """J's own closed claims of `params` (R-C's and R-W's) narrowed in log width by f about the point (gate_power.py)."""
    import math
    out = _with(rows)
    for r in out:
        for p in params:
            c = r["claims"]["engine"][p]
            if c["shape"] != "closed":
                continue
            pt = c["point"] or math.sqrt(c["lower"] * c["upper"])
            lp = math.log10(pt)
            c["lower"] = 10 ** (lp - f * (lp - math.log10(c["lower"])))
            c["upper"] = 10 ** (lp + f * (math.log10(c["upper"]) - lp))
    return out


def defect_no_recentre(rows) -> list:
    """R-L's real defect: J's theta-hat as it is, its own ll against its stored best point (no re-centring)."""
    out = _with(rows)
    for r in out:
        r["ll_hat"] = r["j_theta_hat_loglik"]
    return out


def defect_stage_off(rows, stage) -> list:
    out = _with(rows)
    for r in out:
        r["stages"]["engine"][stage] = 0
    return out


def defect_shapes(rows, n) -> list:
    """R-K's gross failure: n claims change shape (closed -> upper_bound; any other shape -> closed), in cohort order."""
    out = _with(rows)
    left = n
    for r in out:
        for p, c in r["claims"]["engine"].items():
            if left == 0:
                return out
            if c["shape"] == "closed":
                c["shape"], c["lower"] = "upper_bound", None
            else:
                up = c.get("upper") or 1.0
                c.update(shape="closed", lower=up / 10, upper=up, point=c.get("point") or up / 3)
            left -= 1
    return out


def defect_status(rows) -> list:
    """R-A's gross failure: one cohort's engine status is an error."""
    out = _with(rows)
    out[0]["status"]["engine"] = "error"
    return out


def stored_defects(rows, data, rules) -> list:
    """[{id, rule, what, rows, gating}]: each rule's real defect (gating) and the informational neighbours."""
    n_k = max(GROSS_SHAPE_CHANGES, rules["rules"]["R-K"]["max_changes"] + 1)
    d = [("R-E", "R-E", "v0.3.3's stored claims on the engine side", defect_e(rows, data), True),
         ("R-C@0.8", "R-C", "J's closed claims narrowed f = 0.8", defect_narrow(rows, 0.8), True),
         ("R-C@0.9", "R-C", "J's closed claims narrowed f = 0.9", defect_narrow(rows, 0.9), False),
         ("R-W@0.9", "R-W", "J's closed claims narrowed f = 0.9", defect_narrow(rows, 0.9), True),
         ("R-L", "R-L", "J's theta-hat without re-centring", defect_no_recentre(rows), True)]
    for st in rules["rules"]["R-S"]["stages"]:
        d.append((f"R-S/{st}", "R-S", f"stage {st} forced to 0", defect_stage_off(rows, st), True))
    d += [("R-K", "R-K", f"{n_k} claims change shape", defect_shapes(rows, n_k), True),
          ("R-A", "R-A", "one cohort's engine status is an error", defect_status(rows), True)]
    return [{"id": i, "rule": r, "what": w, "rows": rw, "gating": g} for i, r, w, rw, g in d]


def _scored(rows, rules) -> dict:
    """score_g3 with R-T replaced: the stored records carry no ll(truth), so the rule is not demonstrated here."""
    import rules_006b as R
    s = R.score_g3(rows, rules)
    s["R-T"] = {"passed": None, "note": R_T_NOTE}
    s["passed"] = all(v["passed"] for k, v in s.items() if k not in ("passed", "R-T"))
    return s


def stored_rt(data, rules, ll_of) -> dict:
    """R-T's equal case (Naveh 2026-11-22, on sr-naveh's T040): J's own W = ll(truth) - J's stored best loglik on each
    stored cohort, ll(truth) on the J configuration's objective (`ll_of(cid, theta, at="truth")`, one value call, 0
    fits), scored by rules_006b.rule_t. Beside it, on the N_RT_CHECK cohorts cheapest by J's stored CPU, that objective
    at J's best point against J's stored loglik (`at="best"`): the two numerics at one theta, never gating."""
    import rules_006b as R
    per = []
    for c in data["ids"]:
        best = _j_best(data["records"]["J"][c])
        lt = float(ll_of(c, _truth(data["specs"][c]), at="truth"))
        per.append({"cohort": c, "ll_truth": lt, "j_best_loglik": best, "w_nats": lt - best})
    rule = R.rule_t([{"ll_truth": x["ll_truth"], "ll_hat": x["j_best_loglik"]} for x in per], rules)
    cheap = sorted(data["ids"], key=lambda c: (float(data["records"]["J"][c].get("cpu_seconds") or 0.0), c))[:N_RT_CHECK]
    chk = []
    for c in cheap:
        est = _j_estimate(data["records"]["J"][c])
        theta = (est.get("best_point") or {}).get("theta") or est.get("theta_hat")
        if theta:
            lb = float(ll_of(c, theta, at="best"))
            chk.append({"cohort": c, "ll_engine": lb, "j_best_loglik": _j_best(data["records"]["J"][c]),
                        "diff_nats": lb - _j_best(data["records"]["J"][c])})
    max_nats = rules["rules"]["R-T"]["max_nats"]
    return {"what": "J's own W = ll(truth) on the J configuration's objective - J's stored best loglik", "rule": rule,
            "above": [x["cohort"] for x in per if x["w_nats"] > max_nats], "per_cohort": per,
            "numerics_check": {"n": len(chk), "max_abs_nats": max((abs(x["diff_nats"]) for x in chk), default=None),
                               "rows": chk}}


def stored_ll_of(data):
    """`ll_of(cid, theta, at)` for `stored_rt`: the shipped v6 cohort (`gate_006b.shipped_cohort`, its checksum the
    pinned manifest's) on the J configuration's objective (`gate_006b.ll_at_truth`)."""
    import gate_006b as G
    root, entries, cache = library_root("v6"), v6_entries(data["ids"]), {}

    def ll_of(cid, theta, *, at):
        if cid not in cache:
            cache[cid] = G.shipped_cohort(cid, entries[cid], root)
        return G.ll_at_truth(cache[cid], theta)["loglik"]
    return ll_of


def read_g2a() -> dict:
    import json
    with open(G2A_RESULT) as f:
        return json.load(f)


def freeze_precondition(g2a: dict, rules) -> dict:
    """The precondition at the freeze (T041) on G2a's pairs in rules_006b.toml's [precondition] population (Naveh
    2026-11-22: "pure synthetic", stale included, counted as R-E counts): rules_006b.precondition, and R-E's beta
    line's equal share on the same pairs. An unknown population is refused."""
    import rules_006b as R
    pop = rules["precondition"]["population"]
    if pop not in PRECONDITION_POPULATIONS:
        raise ValueError(f"precondition population {pop!r} is not one of {tuple(PRECONDITION_POPULATIONS)}")
    keep = [p for p in g2a["pairs"] if PRECONDITION_POPULATIONS[pop](p["cohort"])]
    rows = [p["row"] for p in keep]
    out = R.precondition(rows, rules)
    line, re_ = rules["rules"]["R-E"].get("beta"), rules["rules"]["R-E"]
    if line is not None:
        b = R.cluster_bootstrap_share(rows, line["tolerance_dex"], tuple(line["params"]), **R._boot_args(re_))
        out["beta"] = {"share": b["share"], "n_ends": b["n"], "n_moved": b["k"], "upper95": b["upper95"],
                       "max_share": line["max_share"]}
    return {**out, "population": pop, "n_cohorts": len(rows), "n_clusters": len({r["cluster_key"] for r in rows}),
            "n_stale": sum(not p.get("attributable", True) for p in keep)}


def stored_summary(data, rules, rt=None, precondition=None) -> dict:
    """The phase's verdict as a payload: every rule passing J against itself (R-T's equal case where `rt`, J's own W,
    is given), each real defect failing its rule, and the precondition holding where it is given. `failures` names
    what did not behave."""
    rows = equal_rows(data)
    eq = _scored(rows, rules)
    if rt is not None:
        eq["R-T"] = rt["rule"]
        eq["passed"] = eq["passed"] and rt["rule"]["passed"]
    failures = [f"{k}: fails J against itself" for k, v in eq.items() if k not in ("passed",) and v["passed"] is False]
    if precondition is not None and not precondition["passed"]:
        failures.append(f"precondition: upper95 {precondition['upper95']:.3f} > {rules['precondition']['max_upper']}")
    defects = {}
    for d in stored_defects(rows, data, rules):
        sc = _scored(d["rows"], rules)
        fails = not sc[d["rule"]]["passed"]
        defects[d["id"]] = {"rule": d["rule"], "what": d["what"], "gating": d["gating"], "fails": bool(fails),
                            "result": sc[d["rule"]], "other_rules_failing": [k for k, v in sc.items()
                                                                              if k not in ("passed", d["rule"]) and v["passed"] is False]}
        if d["gating"] and not fails:
            failures.append(f"{d['id']}: the defect ({d['what']}) does not fail {d['rule']}")
    return {"status": "pass" if not failures else "fail", "failures": failures, "n_cohorts": len(rows),
            "n_clusters": len({r["cluster_key"] for r in rows}), "equal_case": eq, "defects": defects,
            "r_t": R_T_NOTE, "r_t_equal": rt, "precondition": precondition, "expected_gate": STORED_EXPECTED,
            "j_stage_counts": {st: sum(r["stages"]["J"][st] > 0 for r in rows) for st in ("bisect", "inner_polish", "widen")}}


def phase_stored(args):
    """T037 (FR-022, V): at 0 fits, medium pure 85 from the pinned stored records. Each rule passes J against itself and
    fails its real defect (seed gate M5-M11). not_applicable when the records are missing or differ from their pins."""
    run = start("stored", dev=args.dev)
    budget = Budget("stored", cap_for("stored"))
    rules = read_rules()
    data = load_stored()
    if data["problems"]:
        print(f"[stored] not_applicable: {data['problems']}", flush=True)
        finish(run, {"status": "not_applicable", "reasons": data["problems"]}, budget)
        sys.exit(3)
    pre = freeze_precondition(read_g2a(), rules)
    print(f"[stored] precondition ({pre['population']}, {pre['n_cohorts']} cohorts): share {pre['share']:.3f}, upper95 "
          f"{pre['upper95']:.3f}: {'holds' if pre['passed'] else 'FAILS'}", flush=True)
    rt = stored_rt(data, rules, stored_ll_of(data))
    print(f"[stored] R-T, J against itself: worst W {rt['rule']['worst_nats']:.3f} nats, {rt['rule']['n_above']} above "
          f"{rules['rules']['R-T']['max_nats']}; numerics check max |diff| {rt['numerics_check']['max_abs_nats']}", flush=True)
    out = stored_summary(data, rules, rt=rt, precondition=pre)
    eq, df = out["equal_case"], out["defects"]
    print(f"[stored] equal case: " + ", ".join(f"{k} {'ok' if v['passed'] else 'FAIL'}" for k, v in eq.items()
                                               if k != "passed"), flush=True)
    d = df["R-E"]["result"]
    print(f"[stored] R-E v0.3.3: share {d['share']:.3f} ({d['n_moved']}/{d['n_ends']}), {d['ends_above_0p1_dex']} ends "
          f"in {d['cohorts_above_0p1_dex']} cohorts above 0.1 dex, upper95 {d['upper95']:.3f}; beta share "
          f"{d['beta']['share']:.3f}", flush=True)
    for k, v in df.items():
        print(f"[stored] defect {k}: {'fails' if v['fails'] else 'DOES NOT FAIL'} {v['rule']}", flush=True)
    finish(run, out, budget)
    if out["status"] != "pass":
        for f in out["failures"]:
            print(f"[stored] FAIL {f}", flush=True)
        sys.exit(1)


# ------------------------------------------------------------------------------------- spec 001's 40 (T014, T015)
#: rules_006b.toml [panel] g1: spec 001's 40, the quick tier's 30 then the 10 named, from the tester's library v1
G1_PANEL_REL = "tests/acceptance/panel_v1.toml"
#: the stored v0.3.3 CPU per cohort: spec 001's claims re-run at release 0.1.0 (e4fb420; the oracle's own count,
#: `cpu_s.oracle`, Mac), committed; it orders G1's waves, prices them and picks the shim's cohorts
CLAIMS_RECORD_REL = "tests/acceptance/results/claims-001_003.json"
#: G1's price (PRICE["g1"]: 2.5 x the Mac's 6.6 CPU-h for both sides, research R12, gate M8); a cohort's expected
#: WEXAC CPU is its stored v0.3.3 CPU x G1_PRICE_H / the 40's stored total
G1_PRICE_H = 16.0
G1_WAVE_MAX = 10
#: the shim's cohorts: the cheapest of the 40 by stored v0.3.3 CPU
SHIM_N = 2
#: the shim's fits per cohort as a multiple of its stored v0.3.3 CPU: profile_v033, the shim, fit_v033 and the two
#: swapped fit_v033 (five fits), plus the two unswapped fits' leverage checks at about 0.25 of a fit each [I]
SHIM_FACTOR = 5.5


def g1_ids() -> list:
    """Spec 001's 40 (panel_v1.toml): the quick tier, then the named cohorts, in the file's order."""
    p = tomllib.load(open(os.path.join(REPO, G1_PANEL_REL), "rb"))
    return list(p["quick"]) + [n["cohort_id"] for n in p["named"]]


def g1_roles() -> dict:
    p = tomllib.load(open(os.path.join(REPO, G1_PANEL_REL), "rb"))
    return {**{c: "quick" for c in p["quick"]}, **{n["cohort_id"]: n["role"] for n in p["named"]}}


def v033_cpu(path=None) -> dict:
    """{cohort: stored v0.3.3 CPU-s} from the committed claims record (`results[].cpu_s.oracle`)."""
    import json
    d = json.load(open(path or os.path.join(REPO, CLAIMS_RECORD_REL)))
    return {r["cohort_id"]: float(r["cpu_s"]["oracle"]) for r in d["results"]}


def shim_ids(prices=None, n=SHIM_N) -> list:
    """The n cheapest of the 40 by stored v0.3.3 CPU (ties by id)."""
    prices = v033_cpu() if prices is None else prices
    return sorted(g1_ids(), key=lambda c: (prices[c], c))[:n]


def library_v1() -> str:
    """The tester's library v1, read-only, through the tools' tester root (`oracle_v033.LIBRARY_V1`:
    SRAGING_TESTER_ROOT, else this machine's default), never the released adapter's."""
    import oracle_v033
    return oracle_v033.LIBRARY_V1


def g1_entries(ids, root=None) -> dict:
    """{cohort: {delta, window, digest, n, role}} from library v1's manifest: what the element needs to rebuild the
    cohort as spec 001's claims run gave it (the digest is the manifest's checksum)."""
    import json
    root = root or library_v1()
    man = json.load(open(os.path.join(root, "manifest.json")))
    specs, roles = {s["cohort_id"]: s for s in man["specs"]}, g1_roles()
    return {c: {"delta": specs[c].get("delta"), "window": specs[c].get("window"), "digest": man["checksums"][c],
                "n": specs[c].get("n"), "role": roles.get(c), "cluster_key": specs[c].get("cluster_key")} for c in ids}


def pack_waves_n(prices: dict, factor, limit_s: float, max_n: int) -> list[list]:
    """006's `pack_waves` (cheapest first, a wave's expected CPU within limit_s, a cohort above it alone) with at most
    max_n cohorts per wave."""
    waves, cur, tot = [], [], 0.0
    for c in sorted(prices, key=lambda k: (prices[k], k)):
        e = prices[c] * (factor[c] if isinstance(factor, dict) else factor)
        if cur and (tot + e > limit_s or len(cur) >= max_n):
            waves.append(cur)
            cur, tot = [], 0.0
        cur.append(c)
        tot += e
    if cur:
        waves.append(cur)
    return waves


def cell_plan(ids, prices: dict, price_h: float, max_n: int) -> dict:
    """A WEXAC cell's waves: `ids` ordered by their stored CPU, each wave at most `max_n` cohorts and at most 1/4 of the
    cell's price (FR-027; a cohort above that goes alone), each cohort's expected CPU-s its stored CPU scaled so the
    cell's total is its price."""
    missing = [c for c in ids if c not in prices]
    if missing:
        raise KeyError(f"no stored v0.3.3 CPU for {missing} in {CLAIMS_RECORD_REL}")
    p = {c: float(prices[c]) for c in ids}
    factor = price_h * 3600.0 / sum(p.values())
    waves = pack_waves_n(p, factor, price_h * 3600.0 / 4.0, max_n)
    return {"ids": list(ids), "prices": p, "factor": factor, "expected_s": {c: p[c] * factor for c in ids},
            "waves": waves}


def g1_plan(prices=None) -> dict:
    """G1's waves: the 40 ordered by stored v0.3.3 CPU, each wave at most G1_WAVE_MAX cohorts and at most 1/4 of the
    cell's price (FR-027), with each cohort's expected WEXAC CPU-s."""
    return cell_plan(g1_ids(), v033_cpu() if prices is None else prices, G1_PRICE_H, G1_WAVE_MAX)


# --------------------------------------------------------------------------------------------- shim (T014)
def phase_shim(args):
    """T014 (FR-012; Mac, cap 0.6): on the 2 cheapest of spec 001's 40, the frozen walker, the shim and the copied
    walker in one process; the planted D14 swap shown failing G1's comparison on both (tools/shim_006b.py)."""
    run = start("shim", dev=args.dev)
    budget = Budget("shim", cap_for("shim"))
    import gate_006b as G
    import shim_006b as S
    prices = v033_cpu()
    ids = shim_ids(prices)
    expected = {c: prices[c] * SHIM_FACTOR for c in ids}
    try:
        root = library_v1()
        entries = g1_entries(ids, root)
    except (OSError, KeyError, ValueError) as ex:
        finish(run, {"status": "not_applicable", "reasons": [f"library v1: {type(ex).__name__}: {ex}"],
                     "cohorts": ids}, budget)
        sys.exit(3)
    print(f"[shim] {ids}: stored v0.3.3 {[round(prices[c], 1) for c in ids]} CPU-s; expected "
          f"{sum(expected.values()) / 3600:.2f} Mac CPU-h (x{SHIM_FACTOR}), cap {cap_for('shim')}", flush=True)
    rows = []
    for cid in ids:
        if budget.reached():
            budget.capped = True
            break
        row = S.run_cohort(G.g1_cohort(cid, entries[cid], root), budget=budget)
        row.update(role=entries[cid]["role"], v033_cpu_s_stored=prices[cid], expected_cpu_s=expected[cid])
        rows.append(row)
        print(f"[shim] {cid}: fits {[(k, round(v['cpu_s'])) for k, v in row['fits'].items()]} CPU-s; three agree "
              f"{row.get('all_three_agree')}; D14 profile_ci fails "
              f"{(row.get('d14', {}).get('profile_ci') or {}).get('fails')}; literal polish swap fails "
              f"{(row.get('d14', {}).get('polish') or {}).get('fails')}", flush=True)
        if not row["complete"]:
            break
    out = S.shim_verdict(rows, len(ids))
    finish(run, {**out, "cohorts": ids, "price_source": CLAIMS_RECORD_REL, "library": "v1",
                 "expected_cpu_h": sum(expected.values()) / 3600.0, "swaps": G.D14_SWAPS, "planted": "profile_ci",
                 "rows": rows}, budget)
    for f in out["failures"]:
        print(f"[shim] FAIL {f}", flush=True)
    if out["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------------ g1 (T015)
RESULTS_GATE = os.path.join(REPO, "tests", "acceptance", "results", "gate_006b")
ORACLE_FREEZE_REL = "tests/oracle/v033/pip_freeze.txt"


def _remote(cmd, *, capture=True):
    """Every ssh and rsync of the WEXAC phases (006's, with its ssh timeouts); tests replace it."""
    return A6._remote(cmd, capture=capture)


def ledger_path(phase):
    return os.path.join(RESULTS_GATE, f"{phase}_ledger.json")


def ledger_spent_h(phase) -> float:
    """The cell's WEXAC CPU so far, every wave of every attempt and head (FR-027)."""
    import json
    p = ledger_path(phase)
    if not os.path.exists(p):
        return 0.0
    return sum(w["element_cpu_s"] for w in json.load(open(p))["waves"]) / 3600.0


def ledger_add(phase, wave: dict):
    import json
    p = ledger_path(phase)
    d = json.load(open(p)) if os.path.exists(p) else {"phase": phase, "waves": []}
    d["waves"].append(wave)
    os.makedirs(RESULTS_GATE, exist_ok=True)
    json.dump(d, open(p, "w"), indent=1, sort_keys=True)


def unrecorded_jobs(phase, rows: dict) -> dict:
    """{job id: [cohorts]} of fetched rows whose LSF job the ledger has not counted (a poller that died)."""
    import json
    p = ledger_path(phase)
    known = {str(w["job_id"]) for w in json.load(open(p))["waves"]} if os.path.exists(p) else set()
    out = {}
    for c, r in rows.items():
        jid = str(r.get("lsf_jobid") or "")
        if jid and jid not in known:
            out.setdefault(jid, []).append(c)
    return out


def spec_spent_wexac_h() -> float:
    """The spec's WEXAC CPU so far: every WEXAC cell's ledger (the pilot's is g3's cell; G1's re-run is its own)."""
    cells = {CELL_OF[q] for q in PHASES if WHERE[q] == "wexac"} | {c for c, w in EXTRA_WHERE.items() if w == "wexac"}
    return sum(ledger_spent_h(p) for p in sorted(cells))


def spec_allows(expected_h: float, rules) -> bool:
    """The spec's WEXAC bound (rules_006b.toml [budget] wexac_cpu_h, 125 until the freeze): the next wave goes only if
    every cell's spend plus its expected CPU stays within it."""
    bound = (rules.get("budget") or {}).get("wexac_cpu_h")
    return bound is None or spec_spent_wexac_h() + expected_h <= float(bound)


def oracle_pin_problems(remote_freeze: str, remote_python: str) -> list[str]:
    """The node against the v0.3.3 oracle's environment (tests/oracle/v033/pip_freeze.txt and its MANIFEST's Python):
    the packages the oracle's own preflight compares (`oracle_v033.FREEZE_CRITICAL`: numpy, scipy, jax, jaxlib) and
    the exact Python. uv.lock's pins are `runtime_problems`'."""
    import json
    import oracle_v033 as O
    want, got = O._freeze(), A5._freeze_map(remote_freeze)
    out = [f"{p}: {got.get(p, 'missing')} on WEXAC, {ORACLE_FREEZE_REL} {want.get(p)}" for p in O.FREEZE_CRITICAL
           if got.get(p) != want.get(p)]
    py = json.load(open(O.MANIFEST))["python"].split()[0]
    if remote_python != py:
        out.append(f"python: {remote_python} on WEXAC, the oracle snapshot's {py}")
    return out


def g1_verdict(rows: dict, ids: list, mac_fit_cpu: dict | None = None) -> dict:
    """pass: a row for each of the 40, every element ok and run from the deploy's own src, and each G1-equal, the
    `equal` recomputed from the row's two stored sides (`gate_006b.g1_compare`), never read from the element. FAILED
    (fail) names each unequal cohort with its first difference and first diverging request; missing rows without an
    unequal one read `incomplete` (never a pass). r_host: WEXAC's fit CPU against the Mac's for profile_v033's own fit
    (the claims record's `cpu_s.port`), per cohort."""
    import statistics
    import gate_006b as G
    missing = [c for c in ids if c not in rows]
    errors, unequal, foreign, equal = [], [], [], []
    for c in ids:
        r = rows.get(c)
        if r is None:
            continue
        if r.get("status") != "ok":
            errors.append({"cohort_id": c, "error": r.get("error")})
            continue
        if r.get("sraging_from_deploy") is not True:
            foreign.append({"cohort_id": c, "sraging_file": r.get("sraging_file")})
        cmp = G.g1_compare(r["v033"], r["engine"])
        if cmp["equal"] and r.get("equal") is True:
            equal.append(c)
        else:
            unequal.append({"cohort_id": c, "first_difference": cmp["first_difference"], "row_equal": r.get("equal"),
                            "first_diverging_request": (r.get("trace") or {}).get("first_diverging_request"),
                            "request": (r.get("trace") or {}).get("request")})
    status = "fail" if (errors or unequal or foreign) else ("incomplete" if missing else "pass")
    got = [rows[c] for c in ids if c in rows and rows[c].get("status") == "ok"]
    ratios = [r["fit_cpu_s"]["v033"] / mac_fit_cpu[r["cohort_id"]] for r in got
              if mac_fit_cpu and mac_fit_cpu.get(r["cohort_id"]) and (r.get("fit_cpu_s") or {}).get("v033")]
    return {"status": status, "n_cohorts": len(ids), "n_rows": len(rows), "n_equal": len(equal), "unequal": unequal,
            "errors": errors, "not_from_deploy": foreign, "missing": missing,
            "hosts": sorted({r.get("host") for r in got}), "cpu_models": sorted({str(r.get("cpu_model")) for r in got}),
            "cpu_s": {"v033": sum((r.get("cpu_s") or {}).get("v033") or 0.0 for r in got),
                      "engine": sum((r.get("cpu_s") or {}).get("engine") or 0.0 for r in got),
                      "elements": sum(float(r.get("element_cpu_s") or 0.0) for r in got)},
            "identity_view_equal": sum(1 for r in got if r.get("identity_view_equal")),
            "r_host": None if not ratios else {"median": statistics.median(ratios), "min": min(ratios),
                                               "max": max(ratios), "n": len(ratios),
                                               "what": "profile_v033 fit CPU, WEXAC row / Mac claims record"}}


def mac_fit_cpu(path=None) -> dict:
    """{cohort: profile_v033's own fit CPU-s on the Mac} (the claims record's `cpu_s.port`), for r_host."""
    import json
    d = json.load(open(path or os.path.join(REPO, CLAIMS_RECORD_REL)))
    return {r["cohort_id"]: r["cpu_s"].get("port") for r in d["results"]}


def job_head(args, phase) -> tuple:
    """(head, resume): HEAD, or --resume's --job-head (rows of another commit never count unless --dev)."""
    head = A3.git("rev-parse", "HEAD")
    resume = bool(getattr(args, "resume", None))
    if resume:
        job = A3.git("rev-parse", args.job_head)
        if job != head and not args.dev:
            sys.exit(f"[{phase}] REFUSED: --job-head {args.job_head} is not HEAD, and rows of another commit never "
                     f"count (pass --dev to collect them as a development result)")
        head = job
    return head, resume


def fetch_rows(paths, local):
    _remote(["rsync", "-az", f"{WEXAC['host']}:{paths['out']}/", f"{local}/"])


def fetch_then_pack(paths, local, note) -> dict:
    """The batch's last fetch, then its `-o` logs and its deploy tree packed (R12; tarpack's 2-day age rule off: the
    rows are fetched and the array is done)."""
    fetch_rows(paths, local)
    logs = f"{paths['logs']} '*.out'"
    pack([logs], f"{note} logs", mode="files", age_min=0)
    pack([paths["root"]], f"{note} deploy", mode="tree", age_min=0)
    return {"logs": logs, "tree": paths["root"]}


def remote_sha256(directory) -> dict:
    """{relative path: sha256} of every file of a WEXAC directory (caches excluded)."""
    out = {}
    for ln in _remote(["ssh", WEXAC["host"], f"cd ~/{directory} && find . -type f -not -path './.cache/*' -not -path "
                                             f"'*/__pycache__/*' -print0 | xargs -0 sha256sum"]).splitlines():
        if ln.strip():
            sha, p = ln.split(None, 1)
            out[p.strip().removeprefix("./")] = sha
    return out


def deploy_g1(tmp, head, plan, paths, entries, root) -> list[str]:
    """`git archive` of the committed head, the 40's library v1 arrays and the panel, rsynced to the cell's tree; then
    WEXAC's copy checked file by file against them. [] or each problem."""
    return deploy_cell(tmp, head, paths, cell="g1", mode="g1", library="v1", library_root=root,
                       cohorts={c: {**entries[c], "v033_cpu_s": plan["prices"][c],
                                    "expected_cpu_s": plan["expected_s"][c]} for c in plan["ids"]},
                       arrays={f"cohorts/{c}.npz": os.path.join(root, "cohorts", f"{c}.npz") for c in plan["ids"]})


def deploy_cell(tmp, head, paths, *, cell, mode, library, library_root, cohorts: dict, arrays: dict) -> list[str]:
    """A cell's deploy: `git archive` of the committed head, `arrays` ({path under data/: source file}) and the panel
    ({cell, head, library, library_root, cohorts}) with the element's job script (`mode`), rsynced to the cell's tree;
    then WEXAC's copy checked file by file against them. [] or each problem."""
    import json
    import shutil
    import subprocess
    exp, data, rundir = (os.path.join(tmp, d) for d in ("repo", "data", "run"))
    for d in (exp, data, rundir):
        os.makedirs(d)
    subprocess.run(["git", "-C", REPO, "archive", "--format=tar", "-o", os.path.join(tmp, "head.tar"), head],
                   check=True)
    subprocess.run(["tar", "-x", "-C", exp, "-f", os.path.join(tmp, "head.tar")], check=True)
    for rel, src in arrays.items():
        os.makedirs(os.path.dirname(os.path.join(data, rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(data, rel))
    panel = {"cell": cell, "head": head, "library": library, "library_root": library_root, "cohorts": cohorts}
    json.dump(panel, open(os.path.join(rundir, "panel.json"), "w"), indent=1)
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


def run_waves(phase, plan, head, paths, local, budget, rules, *, rundir, resume=False, pack=True,
              after_wave=None) -> dict:
    """The cell's LSF arrays, wave by wave (006's `phase_cell` loop, R12's file rule): before each wave its finished
    rows are fetched and any uncounted job is counted; the wave goes only if the cell's spend (the ledger, max(LSF,
    element) per wave) plus its expected CPU stays within the cap and the spec's WEXAC bound; a live array of that
    wave is polled, never resubmitted; --resume never submits. After the last wave, its rows fetched, the logs and the
    deploy tree are packed (unless `pack` is False: a later wave of the cell may still need the tree); a stopped cell
    keeps its tree. The spend is the phase's cell's (CELL_OF: the pilot's waves go into g3's ledger, marked with their
    phase). `after_wave(k, record)` runs after each wave's rows are fetched and counted, except the plan's last wave
    (whose batch the final fetch-and-pack takes): G3 packs each wave's logs there."""
    import re
    h, short, cap_h = WEXAC["host"], head[:7], budget.cap_cpu_h
    cell = CELL_OF.get(phase, phase)
    jobs, stopped, unsubmitted = [], False, []
    budget.remote_cpu_s = ledger_spent_h(cell) * 3600.0

    def count(rec):
        if cell != phase:
            rec["phase"] = phase
        ledger_add(cell, rec)
        jobs.append(rec)
        budget.remote_cpu_s = ledger_spent_h(cell) * 3600.0
    for k, wave in enumerate(plan["waves"], 1):
        fetch_rows(paths, local)
        done = A6.read_rows(local, wave, head)
        for jid, cs in unrecorded_jobs(cell, done).items():
            rec = A6.wave_record(k, jid, head, cs, {c: done[c] for c in cs}, poll_array(jid, len(cs)), lsf_cpu(jid))
            print(f"[{phase}] wave {k}: job {jid} ran without being counted; counted now "
                  f"({rec['element_cpu_s'] / 3600:.2f} CPU-h)", flush=True)
            count(rec)
        todo = [c for c in wave if c not in done]
        if not todo:
            continue
        exp_h = sum(plan["expected_s"][c] for c in todo) / 3600.0
        if not wave_allowed(budget.spent_cpu_h, exp_h, cap_h):
            budget.capped = stopped = True
            print(f"[{phase}] STOP: spent {budget.spent_cpu_h:.2f} + wave {k}'s expected {exp_h:.2f} CPU-h > cap "
                  f"{cap_h}: ask Naveh (FR-027)", flush=True)
            break
        if not spec_allows(exp_h, rules):
            budget.capped = stopped = True
            print(f"[{phase}] STOP: the spec's WEXAC spend {spec_spent_wexac_h():.2f} + wave {k}'s expected "
                  f"{exp_h:.2f} CPU-h > its bound: ask Naveh (FR-027)", flush=True)
            break
        job_id = running_job(f"g006b_{phase}_{short}_w{k}")
        if job_id:
            print(f"[{phase}] wave {k}: job {job_id} is still running; polling it", flush=True)
        elif resume:
            print(f"[{phase}] wave {k}: {len(todo)} cohort(s) have no row at {short} and no live job; --resume never "
                  f"submits: {todo}", flush=True)
            unsubmitted += todo
            continue
        else:
            wf = os.path.join(rundir, f"wave_{k}.txt")
            open(wf, "w").write("\n".join(todo) + "\n")
            _remote(["rsync", "-az", wf, f"{h}:{paths['run']}/"])
            sub = _remote(submit_command(paths, short, phase, k, len(todo)))
            m = re.search(r"Job <(\d+)>", sub)
            if not m:
                raise RuntimeError(f"bsub gave no job id: {sub!r}")
            job_id = m.group(1)
            print(f"[{phase}] wave {k}: {len(todo)} cohorts, job {job_id}, expected {exp_h:.2f} CPU-h", flush=True)
        states = poll_array(job_id, len(todo))
        fetch_rows(paths, local)
        got = A6.read_rows(local, todo, head)
        rec = A6.wave_record(k, job_id, head, todo, got, states, lsf_cpu(job_id))
        count(rec)
        if after_wave is not None and k < len(plan["waves"]):
            after_wave(k, rec)
        if budget.reached():                     # the cell reads capped, never PASS; a later wave never starts
            budget.capped = True
            print(f"[{phase}] STOP: the cell reached its cap ({budget.spent_cpu_h:.2f} of {cap_h} CPU-h): ask Naveh "
                  f"(FR-027)", flush=True)
            if k < len(plan["waves"]):
                stopped = True
                break
    packed = None
    if pack and not stopped and not unsubmitted:
        packed = fetch_then_pack(paths, local, f"sraging 006b {phase} {short}: rows fetched to "
                                               f"{os.path.relpath(local, REPO)}")
    return {"waves": jobs, "stopped": stopped, "unsubmitted": unsubmitted, "packed": packed}


def _g1_head() -> str | None:
    """G1's own record's job head (the re-run's `rerun_of`)."""
    import json
    p = os.path.join(REPO, "tests", "acceptance", "results", "g1_006b.json")
    return json.load(open(p)).get("head") if os.path.exists(p) else None


def phase_g1(args):
    """T015 (FR-018, C6; WEXAC, cap 20): spec 001's 40, profile_v033 and profile_engine's v033 configuration side by
    side in one process per cohort (tools/gate_006b.py element g1), in waves ordered by stored v0.3.3 CPU; the verdict
    is 40/40 G1-equal. Rows land in tests/acceptance/results/gate_006b/g1/, the spend in g1_ledger.json.

    `--rerun` (T049; FR-018's code digest, Naveh 2026-11-22 and 2026-11-25): the same at the close, as the cell `g1-rerun` (cap 20,
    EXTRA_CAPS): its own deploy tree, logs, ledger, rows (gate_006b/g1-rerun/) and record (g1_rerun_006b.json), so G1's
    own record and rows stay as they were."""
    import tempfile
    phase = "g1-rerun" if getattr(args, "rerun", False) else "g1"
    head, resume = job_head(args, phase)
    short = head[:7]
    plan = g1_plan()
    paths = cell_paths(short, phase)
    cap_h = cap_for(phase)
    if args.dry_run:
        print(f"[{phase}] {len(plan['ids'])} cohorts, stored v0.3.3 {sum(plan['prices'].values()) / 3600:.2f} CPU-h x "
              f"{plan['factor']:.2f} = {sum(plan['expected_s'].values()) / 3600:.1f} WEXAC CPU-h expected, cap "
              f"{cap_h}; {len(plan['waves'])} waves of {[len(w) for w in plan['waves']]}; deploy ~/{paths['root']}")
        for k, w in enumerate(plan["waves"], 1):
            print(f"[{phase}] wave {k} ({sum(plan['expected_s'][c] for c in w) / 3600:.2f} CPU-h): "
                  f"{' '.join(submit_command(paths, short, phase, k, len(w)))}")
        sys.exit(0)
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    rules = read_rules()
    local = os.path.join(RESULTS_GATE, phase)
    os.makedirs(local, exist_ok=True)
    try:
        root = library_v1()
        entries = g1_entries(plan["ids"], root)
    except (OSError, KeyError, ValueError) as ex:
        finish(run, {"status": "not_applicable", "reasons": [f"library v1: {type(ex).__name__}: {ex}"], "head": head},
               budget)
        sys.exit(3)
    with tempfile.TemporaryDirectory(prefix="sraging006b_g1_") as tmp:
        probs = deploy_g1(tmp, head, plan, paths, entries, root)
        if probs:
            sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        h = WEXAC["host"]
        freeze = _remote(["ssh", h, f"{WEXAC['python']} -c {A5._q(A5.FREEZE_PY)}"])
        py = _remote(["ssh", h, f"{WEXAC['python']} -c {A5._q('import platform; print(platform.python_version())')}"]
                     ).strip()
        rp = [f"uv.lock: {p}" for p in A5.runtime_problems(freeze, py, A5.runtime_pins())]
        rp += [f"oracle: {p}" for p in oracle_pin_problems(freeze, py)]
        if rp:
            finish(run, {"status": "not_applicable", "reasons": rp, "head": head}, budget)
            sys.exit(3)
        waves = run_waves(phase, plan, head, paths, local, budget, rules, rundir=os.path.join(tmp, "run"),
                          resume=resume)
    rows = A6.read_rows(local, plan["ids"], head)
    out = g1_verdict(rows, plan["ids"], mac_fit_cpu())
    print(f"[{phase}] {out['status']}: {out['n_equal']} of {out['n_cohorts']} equal; {len(out['unequal'])} unequal, "
          f"{len(out['errors'])} errors, {len(out['missing'])} missing", flush=True)
    for u in out["unequal"]:
        print(f"[{phase}] FAILED {u['cohort_id']}: first difference {u['first_difference']}, first diverging request "
              f"{u['first_diverging_request']}", flush=True)
    if phase == "g1-rerun":
        out["rerun_of"] = {"record": "tests/acceptance/results/g1_006b.json", "head": _g1_head()}
    finish(run, {**out, "head": head, "waves": waves["waves"], "stopped": waves["stopped"],
                 "unsubmitted": waves["unsubmitted"], "packed": waves["packed"], "factor": plan["factor"],
                 "price_cpu_h": sum(plan["expected_s"].values()) / 3600.0, "plan": plan["waves"],
                 "pins": {"uv_lock": "checked", "oracle_freeze": ORACLE_FREEZE_REL},
                 "ledger": os.path.relpath(ledger_path(phase), REPO)}, budget)
    if out["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------- census, part B (T032)
#: the census's sources (research R9; FR-019): J's theta-hat and 8 extent points on the 688 pure cohorts, G1's walk nodes
#: on spec 001's 40, the round-off panel's cohorts at their stored theta-hat, quick 30 read as exact times (D-106)
G2_SOURCES = ("j688", "g1_walk", "roundoff", "quick_exact")
SR = ("eta", "beta", "epsilon", "kappa")
PURE_GROUPS = ("main", "bign")
PURE_N = 688
QUICK_N = 30
ROUNDOFF_PANEL_REL = "tests/acceptance/panel_002_roundoff.toml"
#: a --dev census's cohorts per G2 source (a smoke; never counts)
DEV_G2 = 3
G2_WHAT = ("Delta(z) = ll_v1(z) - ll_v033(z) on GridPolicy('v033') (two Evaluators per cohort, fit-free); per claim, "
           "the spread of Delta over the claim's points bounds its edge's move at 2 x spread x w / 7.68 dex "
           "(rules_006b.row_bound; w the largest distance in dex from the claim's point to a finite end)")


def pure688_ids(specs) -> list:
    """The 688 pure cohorts of v6's main and bign groups (R10; tests/acceptance/test_results_006b.py `pure_arm`)."""
    return sorted(s["cohort_id"] for s in specs if s["arm"] == "pure" and s["group"] in PURE_GROUPS)


def quick30_ids(specs) -> list:
    """v6's quick 30: the first 30 `main` cohorts in `position` order (the seed gate's M4 probe)."""
    main = sorted((s for s in specs if s["group"] == "main"), key=lambda s: s["position"])
    return [s["cohort_id"] for s in main[:QUICK_N]]


def _pos(x) -> bool:
    import math
    return x is not None and math.isfinite(x) and x > 0


def half_width_dex(claim) -> float | None:
    """A claim's w in dex: the largest distance from its point to a finite end (an asymmetric closed claim takes its
    wider side; a one-sided claim its one end); a closed claim without a point, half its log width. None for a "none"
    claim, or a one-sided claim without a point."""
    import math
    import rules_006b as R
    if claim.get("shape", "none") not in R.CLAIMING_SHAPES:
        return None
    ends = [claim.get(k) for k in ("lower", "upper") if _pos(claim.get(k))]
    pt = claim.get("point")
    if _pos(pt) and ends:
        return max(abs(math.log10(e / pt)) for e in ends)
    if claim.get("shape") == "closed" and len(ends) == 2:
        return 0.5 * abs(math.log10(ends[1] / ends[0]))
    return None


def claim_rows(key, claims: dict, deltas: dict, groups: dict) -> list[dict]:
    """One G2 row per parameter (rules_006b's G2 row, one claim each): its points' labels, the spread of the finite
    Deltas among them (None with fewer than 2), w, and `row_bound` (0.0 for a "none" claim or without w; None when the
    spread is unknown)."""
    import math
    import rules_006b as R
    out = []
    for p in SR:
        c = claims.get(p) or {"shape": "none"}
        labs = list(groups.get(p) or [])
        vals = [deltas[lb] for lb in labs if deltas.get(lb) is not None and math.isfinite(deltas[lb])]
        spread = float(max(vals) - min(vals)) if len(vals) >= 2 else None
        w = half_width_dex(c)
        row = {"cohort": key, "param": p, "shape": c.get("shape", "none"), "points": labs, "n_points": len(vals),
               "spread_nats": spread, "half_width_dex": {} if w is None else {p: w},
               "claims": {p: {"shape": c.get("shape", "none")}}}
        row["bound_dex"] = None if spread is None else float(R.row_bound(row))
        out.append(row)
    return out


def j_points(record) -> tuple[dict, dict]:
    """({label: z}, {param: [labels]}) of a stored J record: theta-hat's z (log of `estimate.theta_hat`) and the 8
    self-consistency extent points (`z_qmin`, `z_qmax`, exact; log of `theta_q*` where z was not stored); each claim's
    points are theta-hat and its own two extents."""
    import math
    d = record["claim_set"].get("diagnostics") or {}
    est = d.get("estimate") or {}
    if tuple(est.get("params", SR)) != SR:
        raise ValueError(f"the record's parameters are {est.get('params')}, not {SR}")
    th = est["theta_hat"]
    z0 = [math.log(float(th[p])) for p in SR]
    pts, groups = {"theta_hat": z0}, {p: ["theta_hat"] for p in SR}
    ext = (d.get("self_consistency") or {}).get("extents") or {}
    for p in SR:
        e = ext.get(p) or {}
        for side in ("qmin", "qmax"):
            z = e.get(f"z_{side}")
            if z is None and e.get(f"theta_{side}") is not None:
                z = [math.log(x) for x in e[f"theta_{side}"]]
            if z is not None and len(z) == len(SR):
                pts[f"{p}_{side}"] = [float(x) for x in z]
                groups[p].append(f"{p}_{side}")
    return pts, groups


def walk_points(walk) -> tuple[dict, dict]:
    """({label: z}, {param: [labels]}) of G1's engine walk: theta-hat's z and every walked coordinate's final nodes
    (full z); each claim's points are theta-hat and its own profile's nodes."""
    pts, groups = {}, {p: [] for p in SR}
    if walk.get("z_hat") is not None:
        pts["theta_hat"] = [float(x) for x in walk["z_hat"]]
        groups = {p: ["theta_hat"] for p in SR}
    for p in SR:
        for j, (_v, _ll, z) in enumerate((walk.get("nodes") or {}).get(p) or []):
            if z is not None:
                pts[f"{p}_node{j}"] = [float(x) for x in z]
                groups[p].append(f"{p}_node{j}")
    return pts, groups


def end_points(theta: dict, claims: dict) -> tuple[dict, dict]:
    """({label: z}, {param: [labels]}) around a stored theta-hat with no stored extents (the round-off panel's v0.3.3
    records): theta-hat, and for each claim its finite ends with the other coordinates at theta-hat (not profiled)."""
    import math
    import rules_006b as R
    z0 = [math.log(float(theta[p])) for p in SR]
    pts, groups = {"theta_hat": z0}, {p: ["theta_hat"] for p in SR}
    for i, p in enumerate(SR):
        c = claims.get(p) or {}
        if c.get("shape") not in R.CLAIMING_SHAPES:
            continue
        for end in ("lower", "upper"):
            if _pos(c.get(end)):
                z = list(z0)
                z[i] = math.log(float(c[end]))
                pts[f"{p}_{end}"] = z
                groups[p].append(f"{p}_{end}")
    return pts, groups


def _unhex(x):
    if x is None:
        return None
    return float.fromhex(x) if isinstance(x, str) else float(x)


def side_claims(side) -> dict:
    """{param: {shape, lower, upper, point}} as floats from a hexed G1 side (`gate_006b.g1_side`)."""
    raw = (side or {}).get("claims") or {}
    out = {}
    for p in SR:
        c = raw.get(p) or {}
        out[p] = {"shape": c.get("shape", "none"), **{k: _unhex(c.get(k)) for k in ("lower", "upper", "point")}}
    return out


def v6_cohort(cid, exact=False):
    """A v6 cohort as the census reads it: the tester's reading (`library_cohort`), or with its ages read as exact times
    (delta dropped: D-106's reading)."""
    from sraging import Cohort
    c, win = library_cohort(cid)
    if not exact:
        return c
    return Cohort.from_arrays(c.ages, c.events, delta=None, continuous=True, name=f"{cid}__exact", window=win)


def make_delta_fn(cohort, *, grid=None, scheme="bdf2", fixed=None):
    """z -> (ll_v1(z), ll_v033(z)): two Evaluators on one grid (GridPolicy("v033") unless given), their value programs
    called on the exact z (no exp/log round trip)."""
    import numpy as np
    from sraging.engine.evaluator import Evaluator
    from sraging.engine.grid import GridPolicy
    g = grid or GridPolicy("v033")
    f1 = Evaluator(cohort, numerics="v1", grid=g, scheme=scheme, fixed=fixed).objective()[0]
    f3 = Evaluator(cohort, numerics="v033", grid=g, scheme=scheme, fixed=fixed).objective()[0]

    def delta(z):
        z = np.asarray(z, float)
        return float(f1(z)), float(f3(z))
    return delta


def item_delta_fn(item):
    """An item's Delta function: its cohort (or (cohort, Evaluator keywords)) loaded, then `make_delta_fn`."""
    got = item["load"]()
    cohort, kw = got if isinstance(got, tuple) else (got, {})
    return make_delta_fn(cohort, **kw)


_ITEM_META = ("key", "cohort_id", "library", "exact", "source", "fittable", "why_not", "cluster_key", "v033_cpu_s",
              "note")


def census_cohort(item, delta_of) -> dict:
    """One cohort's census row: Delta at each of its points (a point that fails is named in `errors` and left out of
    every spread), its claim rows and its bound (the largest over its claims; None when none is bounded)."""
    import time
    import numpy as np
    t0 = time.process_time()
    meta = {k: item.get(k) for k in _ITEM_META}
    deltas, errors = {}, {}
    try:
        fn = delta_of(item) if item["points"] else None
    except Exception as ex:  # noqa: BLE001 -- the cohort's setup failed: named, never a silent gap
        fn, errors["_setup"] = None, f"{type(ex).__name__}: {str(ex)[:200]}"
    if fn is not None:
        for lab, z in item["points"].items():
            try:
                a, b = fn(np.asarray(z, float))
                deltas[lab] = float(a) - float(b)
            except Exception as ex:  # noqa: BLE001 -- a point that fails is named and left out
                deltas[lab], errors[lab] = None, f"{type(ex).__name__}: {str(ex)[:160]}"
    rows = claim_rows(item["key"], item["claims"], deltas, item["groups"])
    bounds = [r["bound_dex"] for r in rows if r["bound_dex"] is not None]
    return {**meta, "deltas": deltas, "errors": errors, "claims": rows,
            "bound_dex": max(bounds) if bounds else None, "cpu_s": time.process_time() - t0}


def census_source(name, items, delta_of=None, budget=None) -> dict:
    """One G2 source over its items, in order; once the cap is reached no new cohort starts (status `capped`)."""
    import time
    delta_of = delta_of or item_delta_fn
    rows, status, c0 = [], "done", time.process_time()
    for it in items:
        if budget is not None and budget.reached():
            budget.capped = True
            status = "capped"
            break
        rows.append(census_cohort(it, delta_of))
    return {"source": name, "status": status, "n_items": len(items), "n_done": len(rows), "cohorts": rows,
            "cpu_s": time.process_time() - c0}


def j688_items(data, *, cohort_of=None, exact=False, ids=None, source=None) -> list:
    """Census items from J's stored records (`load_stored` over the 688): theta-hat and its 8 extents, J's claims, the
    cluster key, and v0.3.3's stored CPU (the "V" run's record, where loaded). `exact` reads the ages as exact times
    (quick 30, D-106); the key then ends in "__exact"."""
    cohort_of = cohort_of or v6_cohort
    out = []
    for cid in (data["ids"] if ids is None else ids):
        rec = data["records"]["J"][cid]
        note = None
        try:
            pts, groups = j_points(rec)
        except (KeyError, TypeError, ValueError) as ex:          # a record without a usable theta-hat: named, no points
            pts, groups, note = {}, {p: [] for p in SR}, f"no J theta-hat: {type(ex).__name__}: {ex}"
        v = (data["records"].get("V") or {}).get(cid) or {}
        out.append({"key": cid + ("__exact" if exact else ""), "cohort_id": cid, "library": "v6", "exact": bool(exact),
                    "source": source or ("quick_exact" if exact else "j688"), "fittable": True, "why_not": None,
                    "cluster_key": (data["specs"].get(cid) or {}).get("cluster_key"),
                    "v033_cpu_s": v.get("cpu_seconds"), "points": pts, "groups": groups, "claims": _claims(rec),
                    "note": note, "load": (lambda c=cid: cohort_of(c, exact))})
    return out


def _g1_usable(row) -> bool:
    return bool(row) and row.get("status") == "ok" and bool((row.get("engine_walk") or {}).get("nodes"))


def g1_rows_local(ids) -> dict:
    """{cohort: G1 row} of the fetched G1 rows (tests/acceptance/results/gate_006b/g1/), whatever their head."""
    import json
    out = {}
    for c in ids:
        p = os.path.join(RESULTS_GATE, "g1", f"{c}.json")
        if os.path.exists(p):
            out[c] = json.load(open(p))
    return out


def g1_walk_items(rows: dict, entries: dict, cohort_of, prices=None) -> tuple[list, list]:
    """(items, missing): census items from G1 rows that kept their engine walk (`engine_walk`, T015's row as extended
    in T032): theta-hat and each profile's nodes, the engine side's claims, library v1 (key "<id>__v1")."""
    prices = v033_cpu() if prices is None else prices
    items, missing = [], []
    for cid, r in rows.items():
        if not _g1_usable(r):
            missing.append(cid)
            continue
        pts, groups = walk_points(r["engine_walk"])
        items.append({"key": f"{cid}__v1", "cohort_id": cid, "library": "v1", "exact": False, "source": "g1_walk",
                      "fittable": True, "why_not": None, "cluster_key": (entries.get(cid) or {}).get("cluster_key"),
                      "v033_cpu_s": prices.get(cid), "points": pts, "groups": groups,
                      "claims": side_claims(r.get("engine")), "load": (lambda c=cid: cohort_of(c))})
    return items, missing


def census_g1_walk(budget, *, rows=None, ids=None, entries=None, cohort_of=None, delta_of=None) -> dict:
    """G1's walk nodes on the 40 (FR-019): `pending G1` while no fetched G1 row keeps its walk (the census re-runs after
    G1); `partial: pending G1` while some are missing."""
    ids = g1_ids() if ids is None else list(ids)
    rows = g1_rows_local(ids) if rows is None else rows
    if not any(_g1_usable(rows.get(c)) for c in ids):
        return {"source": "g1_walk", "status": "pending G1", "cohorts": [], "missing": ids,
                "note": "no G1 row with its engine walk under tests/acceptance/results/gate_006b/g1/ yet"}
    if cohort_of is None:
        import gate_006b as G
        root = library_v1()
        entries = g1_entries(ids, root) if entries is None else entries
        cohort_of = (lambda cid: G.g1_cohort(cid, entries[cid], root))
    items, _ = g1_walk_items({c: rows[c] for c in ids if c in rows}, entries or {}, cohort_of)
    blk = census_source("g1_walk", items, delta_of, budget)
    blk["missing"] = [c for c in ids if c not in {i["cohort_id"] for i in items}]
    blk["g1_heads"] = sorted({str(rows[c].get("head")) for c in ids if c in rows})
    if blk["missing"] and blk["status"] == "done":
        blk["status"] = "partial: pending G1"
    return blk


def roundoff_items() -> list:
    """The round-off panel's cohorts (panel_002_roundoff.toml [[case]], each cohort once, as its first case reads it) at
    their stored theta-hat: the production theta-hat spec 002 reads (`acceptance_002_ref.stored_theta_hat`'s source,
    the stored v0.3.3 reference record `oracle_v033.stored_reference_record`, library v1), its claims, and around it each
    claim's finite ends (`end_points`). Evaluated on spec 002's own setup of the case (`acceptance_002_mpref.
    _roundoff_setup`: the cohort's v033 grid, its window and external hazard as the case gives them). A windowed or
    hazard case is not fittable by the v033 configuration, so never selected."""
    import json
    import acceptance_002_mpref as M2
    import oracle_v033 as O
    panel = tomllib.load(open(os.path.join(REPO, ROUNDOFF_PANEL_REL), "rb"))
    man = json.load(open(os.path.join(library_v1(), "manifest.json")))
    specs = {s["cohort_id"]: s for s in man["specs"]}
    first = {}
    for case in panel["case"]:
        first.setdefault(case["cohort"], case)
    items = []
    for cid, case in first.items():
        rec = O.stored_reference_record(cid)
        claims = _claims(rec)
        th = {p: claims[p]["point"] for p in SR}
        spec = specs.get(cid) or {}
        why = ("a window: the v033 configuration fits none" if case.get("window") else
               "an external hazard: the v033 configuration fits none" if spec.get("external_hazard") else None)
        note = None
        if any(v is None for v in th.values()):
            pts, groups, note = {}, {p: [] for p in SR}, "no stored theta-hat point (spec 002 fitted it; the census fits nothing)"
        else:
            pts, groups = end_points(th, claims)
        exact = bool(case.get("exact"))
        items.append({"key": f"{cid}__v1" + ("__exact" if exact else ""), "cohort_id": cid, "library": "v1",
                      "exact": exact, "source": "roundoff", "fittable": why is None, "why_not": why,
                      "cluster_key": spec.get("cluster_key"), "v033_cpu_s": rec.get("cpu_seconds"), "note": note,
                      "points": pts, "groups": groups, "claims": claims,
                      "load": (lambda c=case: (lambda cs: (cs["coh"], cs["kw"]))(M2._roundoff_setup(c)))})
    return items


def v1_value(cohort, policy):
    """z -> ll_v1(z) on `policy`'s grid (an Evaluator's value program on the exact z)."""
    from sraging.engine.evaluator import Evaluator
    return Evaluator(cohort, numerics="v1", grid=policy).objective()[0]


def d214_delta_ll(cohort, z, *, reference_of=None, value_of=None) -> dict | None:
    """D-214 at J's theta-hat: ll_v1 on the engine's `graded_start` mesh (J's dt0, ratio, dt, tau_max, as a "fixed"
    node list) minus ll_v1 on J's own `early_schedule` mesh (GridPolicy("jax2-1.0.1")). None where J's grid is
    uniform."""
    import numpy as np
    from sraging.engine.grid import GridPolicy, graded_start
    ref = (reference_of or jax2_reference)(cohort)
    if ref.get("nodes") is None:
        return None
    value_of = value_of or v1_value
    e = ref["early"]
    nodes = graded_start(e["dt0"], e["ratio"], ref["dt"], ref["tau_max"])
    fixed = GridPolicy("fixed", N=int(ref["N"]), nodes=nodes, tau_max=float(nodes[-1]), L=float(ref["L"]),
                       Gtol=float(ref.get("Gtol", 1e-11)))
    z = np.asarray(z, float)
    a = float(value_of(cohort, GridPolicy("jax2-1.0.1"))(z))
    b = float(value_of(cohort, fixed)(z))
    return {"ll_early_schedule": a, "ll_graded_start": b, "delta_ll": b - a, "n_early_schedule": len(ref["nodes"]),
            "n_graded_start": len(nodes)}


def d214_dll_block(data, budget, *, dev=False) -> dict:
    """D-214's Delta-ll on medium pure 85 at J's stored theta-hat (v1), one grid each."""
    import statistics
    ids = medium85_ids(data["all_specs"])
    ids = ids[:DEV_G2] if dev else ids
    rows, status = [], "done"
    for cid in ids:
        if budget is not None and budget.reached():
            budget.capped, status = True, "capped"
            break
        try:
            d = d214_delta_ll(v6_cohort(cid), j_points(data["records"]["J"][cid])[0]["theta_hat"])
        except Exception as ex:  # noqa: BLE001 -- named per cohort
            d = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
        if d is not None:
            rows.append({"cid": cid, **d})
    ok = [abs(r["delta_ll"]) for r in rows if "error" not in r]
    return {"what": "ll_v1 on graded_start's mesh - ll_v1 on early_schedule's mesh (J's grid), at J's stored theta-hat",
            "status": status, "cohorts": len(ids), "n_graded": len(rows), "errors": sum("error" in r for r in rows),
            "max_abs": max(ok) if ok else None, "median_abs": statistics.median(ok) if ok else None, "rows": rows}


def _not_applicable(name, reasons):
    return {"source": name, "status": "not_applicable", "reasons": list(reasons), "cohorts": []}


def g2_selection(cohorts: list, rules) -> tuple[list, list]:
    """(selection, not fittable above the cut): `rules_006b.g2_select` over every fittable cohort's bounded claim rows
    (bound above rules["g2"]["bound_dex"], largest first), one entry per cohort (its largest claim), at most
    rules["g2"]["max_fits"]."""
    import rules_006b as R
    cut, cap = float(rules["g2"]["bound_dex"]), int(rules["g2"]["max_fits"])
    cands, unfit = [], {}
    for i, c in enumerate(cohorts):
        for r in c["claims"]:
            if r["spread_nats"] is None:
                continue
            if not c.get("fittable"):
                b = float(R.row_bound(r))
                if b > cut and b > unfit.get(c["key"], {}).get("bound_dex", -1.0):
                    unfit[c["key"]] = {"key": c["key"], "bound_dex": b, "why_not": c.get("why_not")}
                continue
            cands.append(dict(r, _i=i))
    ranked = R.g2_select(cands, {**rules, "g2": {**rules["g2"], "max_fits": len(cands)}})
    out, seen = [], set()
    for r in ranked:
        c = cohorts[r["_i"]]
        if c["key"] in seen:
            continue
        seen.add(c["key"])
        out.append({"key": c["key"], "cohort_id": c["cohort_id"], "library": c["library"], "exact": bool(c["exact"]),
                    "source": c["source"], "cluster_key": c.get("cluster_key"), "v033_cpu_s": c.get("v033_cpu_s"),
                    "param": r["param"], "bound_dex": r["bound_dex"], "spread_nats": r["spread_nats"],
                    "half_width_dex": r["half_width_dex"].get(r["param"])})
        if len(out) == cap:
            break
    return out, sorted(unfit.values(), key=lambda u: -u["bound_dex"])


def g2_bounds(blk, cut) -> dict:
    """Per parameter over a source's cohorts: claims that are closed or one-sided, how many are bounded, the largest
    bound and its cohort, how many exceed the cut; and the largest |Delta| (anywhere, and at theta-hat)."""
    import math
    out = {}
    cohorts = blk.get("cohorts") or []
    for p in SR:
        rs = [(c["key"], r) for c in cohorts for r in c["claims"] if r["param"] == p and r["half_width_dex"]]
        b = [(r["bound_dex"], k) for k, r in rs if r["bound_dex"] is not None]
        top = max(b) if b else (None, None)
        out[p] = {"n_claims": len(rs), "n_bounded": len(b), "max_bound_dex": top[0], "argmax": top[1],
                  "n_above_cut": sum(1 for v, _ in b if v > cut)}
    finite = [abs(v) for c in cohorts for v in c["deltas"].values() if v is not None and math.isfinite(v)]
    at_hat = [abs(c["deltas"]["theta_hat"]) for c in cohorts if c["deltas"].get("theta_hat") is not None
              and math.isfinite(c["deltas"]["theta_hat"])]
    out["max_abs_delta"] = max(finite) if finite else None
    out["max_abs_delta_theta_hat"] = max(at_hat) if at_hat else None
    return out


def g2_block(sources: dict, rules) -> dict:
    """The census's g2 block: each source as computed, the bounds per source and claim, the selection (<= 10 fittable
    cohorts over the cut), what lies over the cut but cannot be fitted, and `complete` (every source done)."""
    cut = float(rules["g2"]["bound_dex"])
    cohorts = [c for s in sources.values() for c in (s.get("cohorts") or [])]
    selection, unfit = g2_selection(cohorts, rules)
    pending = [s for s in G2_SOURCES if (sources.get(s) or {}).get("status") != "done"]
    return {"what": G2_WHAT, "cut_dex": cut, "max_fits": int(rules["g2"]["max_fits"]), "sources": sources,
            "bounds": {name: g2_bounds(blk, cut) for name, blk in sources.items()}, "selection": selection,
            "n_selected": len(selection), "not_fittable_above_cut": unfit, "complete": not pending,
            "pending": pending}


def census_g2(budget, rules, *, dev=False) -> tuple[dict, dict]:
    """T032 (FR-019; Mac, fit-free): (the g2 block, D-214's Delta-ll block). J's and v0.3.3's stored records for the 688
    through pins_003g.json; the cap (`budget`, shared with part A) checked before each cohort."""
    data = load_stored(ids_of=pure688_ids, runs={"J": STORED_RUNS["J"], "V": STORED_RUNS["V"]}, expect=PURE_N)
    sources = {}
    if data["problems"]:
        for name in ("j688", "quick_exact"):
            sources[name] = _not_applicable(name, data["problems"])
        dll = {"status": "not_applicable", "reasons": data["problems"]}
    else:
        ids = data["ids"][:DEV_G2] if dev else data["ids"]
        sources["j688"] = census_source("j688", j688_items(data, ids=ids), budget=budget)
        q = [c for c in quick30_ids(data["all_specs"]) if c in data["records"]["J"]]
        q = q[:DEV_G2] if dev else q
        sources["quick_exact"] = census_source("quick_exact", j688_items(data, ids=q, exact=True), budget=budget)
        dll = d214_dll_block(data, budget, dev=dev)
    try:
        sources["g1_walk"] = census_g1_walk(budget, ids=g1_ids()[:DEV_G2] if dev else None)
    except (OSError, KeyError, ValueError) as ex:
        sources["g1_walk"] = _not_applicable("g1_walk", [f"{type(ex).__name__}: {ex}"])
    try:
        items = roundoff_items()
        sources["roundoff"] = census_source("roundoff", items[:1] if dev else items, budget=budget)
    except (OSError, KeyError, ValueError, ImportError) as ex:
        sources["roundoff"] = _not_applicable("roundoff", [f"{type(ex).__name__}: {ex}"])
    return g2_block({s: sources[s] for s in G2_SOURCES}, rules), dll


# ----------------------------------------------------------------------------- the WEXAC cells' shared steps
def node_pin_problems() -> list[str]:
    """The node's environment against uv.lock and the v0.3.3 oracle's freeze (as phase_g1 checks it at each submit)."""
    h = WEXAC["host"]
    freeze = _remote(["ssh", h, f"{WEXAC['python']} -c {A5._q(A5.FREEZE_PY)}"])
    py = _remote(["ssh", h, f"{WEXAC['python']} -c {A5._q('import platform; print(platform.python_version())')}"]
                 ).strip()
    rp = [f"uv.lock: {p}" for p in A5.runtime_problems(freeze, py, A5.runtime_pins())]
    return rp + [f"oracle: {p}" for p in oracle_pin_problems(freeze, py)]


def print_plan(phase, plan, paths, short, cap_h, what=""):
    """--dry-run: the cell's plan and each wave's exact bsub (`-o` only); nothing is contacted."""
    print(f"[{phase}] {len(plan['ids'])} cohort(s){what}, {sum(plan['expected_s'].values()) / 3600:.1f} WEXAC CPU-h "
          f"expected, cap {cap_h}; {len(plan['waves'])} wave(s) of {[len(w) for w in plan['waves']]}; deploy "
          f"~/{paths['root']}")
    for k, w in enumerate(plan["waves"], 1):
        print(f"[{phase}] wave {k} ({sum(plan['expected_s'][c] for c in w) / 3600:.2f} CPU-h): "
              f"{' '.join(submit_command(paths, short, phase, k, len(w)))}")


def v6_manifest(root=None, pins_path=None) -> dict:
    """The v6 manifest's pinned bytes (pins_003g.json), parsed."""
    import json
    import oracle_v033
    from sraging.adapters import srbench as ADP
    pins = ADP.load_pins(pins_path or os.path.join(REPO, PINS_REL), root or oracle_v033.TESTER)
    return json.loads(pins.read_file(pins.data["libraries"]["v6"]["path"]))


def v6_entries(ids, man=None) -> dict:
    """{cohort: element entry} from the pinned v6 manifest: library v6, delta, window, the checksum the element checks
    the shipped arrays against, n, the cluster key."""
    man = man or v6_manifest()
    specs = {s["cohort_id"]: s for s in man["specs"]}
    return {c: {"cohort_id": c, "library": "v6", "delta": specs[c].get("delta"), "window": specs[c].get("window"),
                "digest": man["checksums"][c], "n": specs[c].get("n"), "cluster_key": specs[c].get("cluster_key"),
                "arm": specs[c].get("arm"), "group": specs[c].get("group")} for c in ids}


def _stop_not_applicable(run, budget, phase, reasons, head):
    finish(run, {"status": "not_applicable", "reasons": list(reasons), "head": head}, budget)
    print(f"[{phase}] not_applicable: {reasons}", flush=True)
    sys.exit(3)


# -------------------------------------------------------------------------------------------------- PC1 (T024)
#: PC1's price (contracts/acceptance.md; FR-027: 1.5, cap 2.0), charged per element: the backup runs only if the cell
#: can still afford a whole re-fit
PC1_PRICE_H = 1.5


def pc1_ids(rules=None) -> tuple[str, str]:
    """(primary, backup): rules_006b.toml [panel] pc1 and pc1_backup (research R10)."""
    rules = rules or read_rules()
    return rules["panel"]["pc1"], rules["panel"]["pc1_backup"]


def pc1_plan(primary, backup) -> dict:
    e = PC1_PRICE_H * 3600.0
    return {"ids": [primary, backup], "waves": [[primary]], "prices": {primary: e, backup: e},
            "expected_s": {primary: e, backup: e}}


def pc1_verdict(rows: dict, primary, backup) -> dict:
    """PC1 (FR-025): pass iff the re-fit fired on the cohort used, which is the primary, or the backup only when the
    primary's element errored. Missing rows read `incomplete`; both erroring is a fail."""
    p, b = rows.get(primary), rows.get(backup)
    base = {"primary": primary, "backup": backup,
            "primary_error": None if p is None or p.get("status") == "ok" else p.get("error")}
    if p is None:
        return {**base, "status": "incomplete", "cohort_used": None, "fired": None, "why": "no row for the primary"}
    used = p
    if p.get("status") != "ok":
        if b is None:
            return {**base, "status": "incomplete", "cohort_used": None, "fired": None,
                    "why": "the primary's element errored and the backup has no row"}
        if b.get("status") != "ok":
            return {**base, "status": "fail", "cohort_used": None, "fired": None, "backup_error": b.get("error"),
                    "why": "both elements errored"}
        used = b
    rf = used.get("refit") or {}
    fired = bool(rf.get("fired"))
    return {**base, "status": "pass" if fired else "fail", "cohort_used": used.get("cohort_id"), "fired": fired,
            "n_rounds": rf.get("n_rounds"), "n_refit": rf.get("n_refit"), "stop": rf.get("stop"),
            "gain_nats": rf.get("gain_nats"), "theta_before": used.get("theta_before"),
            "theta_after": used.get("theta_after"), "fit_cpu_s": used.get("fit_cpu_s"),
            "element_cpu_s": used.get("element_cpu_s"), "host": used.get("host"), "cpu_model": used.get("cpu_model"),
            "why": None if fired else "the re-fit did not fire"}


def pc1_cell(primary, backup, plan, head, paths, local, budget, rules, *, rundir, resume=False) -> dict:
    """PC1's waves: the primary alone; only if its element errored, the backup as wave 2 under the same cap; then one
    fetch and pack of the batch (logs, then the deploy tree), never before the backup has had its chance."""
    w1 = run_waves("pc1", {**plan, "waves": [[primary]]}, head, paths, local, budget, rules, rundir=rundir,
                   resume=resume, pack=False)
    waves, stopped, unsub = list(w1["waves"]), w1["stopped"], list(w1["unsubmitted"])
    rows = A6.read_rows(local, [primary], head)
    backup_ran = False
    if not stopped and primary in rows and rows[primary].get("status") != "ok":
        print(f"[pc1] the primary's element errored ({rows[primary].get('error')}); the backup {backup} runs",
              flush=True)
        w2 = run_waves("pc1", {**plan, "waves": [[primary], [backup]]}, head, paths, local, budget, rules,
                       rundir=rundir, resume=resume, pack=False)
        waves += w2["waves"]
        stopped, unsub, backup_ran = w2["stopped"], unsub + list(w2["unsubmitted"]), True
    packed = None
    if not stopped and not unsub:
        packed = fetch_then_pack(paths, local, f"sraging 006b pc1 {head[:7]}: rows fetched to "
                                               f"{os.path.relpath(local, REPO)}")
    return {"waves": waves, "stopped": stopped, "unsubmitted": unsub, "packed": packed, "backup_ran": backup_ran}


def phase_pc1(args):
    """T024 (FR-025, research R10; WEXAC, cap 2.0): the re-fit control. One element (`gate_006b.py element pc1`): the
    v033 configuration with the re-fit on, on rules [panel] pc1, its v6 arrays shipped and checked against the pinned
    manifest's checksum; the backup only if that element errors. pass iff `refit.fired`. Rows land in
    tests/acceptance/results/gate_006b/pc1/."""
    import tempfile
    phase = "pc1"
    head, resume = job_head(args, phase)
    short = head[:7]
    rules = read_rules()
    primary, backup = pc1_ids(rules)
    plan = pc1_plan(primary, backup)
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    if args.dry_run:
        print(f"[{phase}] {primary}: the v033 configuration with the re-fit on, one element, {PC1_PRICE_H} WEXAC CPU-h "
              f"expected, cap {cap_h}; deploy ~/{paths['root']}")
        print(f"[{phase}] wave 1: {' '.join(submit_command(paths, short, phase, 1, 1))}")
        print(f"[{phase}] if its element errors, the backup {backup} runs as wave 2 under the same cap")
        sys.exit(0)
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    local = os.path.join(RESULTS_GATE, phase)
    os.makedirs(local, exist_ok=True)
    try:
        root, entries = library_root("v6"), v6_entries([primary, backup])
    except (OSError, KeyError, ValueError) as ex:
        _stop_not_applicable(run, budget, phase, [f"library v6: {type(ex).__name__}: {ex}"], head)
    with tempfile.TemporaryDirectory(prefix="sraging006b_pc1_") as tmp:
        probs = deploy_cell(tmp, head, paths, cell=phase, mode=phase, library="v6", library_root=root,
                            cohorts={c: {**entries[c], "expected_cpu_s": plan["expected_s"][c]} for c in plan["ids"]},
                            arrays={f"cohorts/{c}.npz": os.path.join(root, "cohorts", f"{c}.npz") for c in plan["ids"]})
        if probs:
            sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        rp = node_pin_problems()
        if rp:
            _stop_not_applicable(run, budget, phase, rp, head)
        cell = pc1_cell(primary, backup, plan, head, paths, local, budget, rules, rundir=os.path.join(tmp, "run"),
                        resume=resume)
    rows = A6.read_rows(local, plan["ids"], head)
    out = pc1_verdict(rows, primary, backup)
    print(f"[{phase}] {out['status']}: {out.get('cohort_used')} re-fit fired {out.get('fired')}, rounds "
          f"{out.get('n_rounds')}, stop {out.get('stop')}, gain {out.get('gain_nats')} nats", flush=True)
    finish(run, {**out, "head": head, "configuration": "the v033 configuration with the re-fit on (gate_006b."
                 "pc1_configuration)", "rows": rows, **cell, "price_cpu_h": PC1_PRICE_H,
                 "ledger": os.path.relpath(ledger_path(phase), REPO)}, budget)
    if out["status"] != "pass":
        sys.exit(1)


# -------------------------------------------------------------------------------------------------- PC2 (T030)
#: the one element's id: its row is OUT/<id>.json and its csv DATA/<id>.csv
PC2_ID = "itp_plus_age0"
#: PC2's price (PRICE["pc2"]; Naveh 2026-11-18: moved to WEXAC, cap 6.0)
PC2_PRICE_H = 3.0


def pc2_plan() -> dict:
    e = PC2_PRICE_H * 3600.0
    return {"ids": [PC2_ID], "waves": [[PC2_ID]], "prices": {PC2_ID: e}, "expected_s": {PC2_ID: e}}


def pc2_arrays() -> dict:
    """What PC2's deploy ships under data/: the ITP example's csv (read exactly as spec 006's `itp_control` does)."""
    return {f"{PC2_ID}.csv": os.path.join(REPO, A6.ITP_AGE0)}


def pc2_verdict(row) -> dict:
    """PC2 (FR-026, C10): pass iff the element's fit is ok and its leverage block's label is "flag" with the age-0
    death dropped (`dropped_age` 0.0, as `itp_control` reads check_v033's block). Anything else fails and says which."""
    if row is None:
        return {"status": "incomplete", "flagged_age0": None, "why": "no row for the element"}
    base = {"label": row.get("label"), "dropped_age": row.get("dropped_age"), "R": row.get("R"),
            "delta_total": row.get("delta_total"), "delta_nats": row.get("delta_nats"),
            "fit_status": row.get("fit_status"), "fit_cpu_s": row.get("fit_cpu_s"),
            "element_cpu_s": row.get("element_cpu_s"), "host": row.get("host"), "cpu_model": row.get("cpu_model")}
    if row.get("status") != "ok":
        why = f"the element errored: {row.get('error')}"
    elif row.get("fit_status") != "ok":
        why = f"the fit's status is {row.get('fit_status')}"
    elif row.get("label") != "flag":
        why = f"the leverage label is {row.get('label')!r}, not 'flag' ({row.get('reason')})"
    elif row.get("dropped_age") != 0.0:
        why = f"the dropped death is at age {row.get('dropped_age')}, not 0.0"
    else:
        why = None
    return {**base, "status": "fail" if why else "pass", "flagged_age0": why is None, "why": why}


def phase_pc2(args):
    """T030 (FR-026, C10; WEXAC, cap 6.0): the ITP example in the J configuration (`profile_engine.fit`, unregistered),
    one element (`gate_006b.py element pc2`) reading tests/data/itp_plus_age0.csv shipped with the deploy; the leverage
    check must flag its age-0 death. Naveh 2026-11-18 moved it from the Mac."""
    import tempfile
    phase = "pc2"
    head, resume = job_head(args, phase)
    short = head[:7]
    plan = pc2_plan()
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    if args.dry_run:
        print(f"[{phase}] {PC2_ID}: the J configuration fit with its leverage check, one element, {PC2_PRICE_H} WEXAC "
              f"CPU-h expected, cap {cap_h}; deploy ~/{paths['root']}")
        print(f"[{phase}] wave 1: {' '.join(submit_command(paths, short, phase, 1, 1))}")
        sys.exit(0)
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    rules = read_rules()
    local = os.path.join(RESULTS_GATE, phase)
    os.makedirs(local, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sraging006b_pc2_") as tmp:
        probs = deploy_cell(tmp, head, paths, cell=phase, mode=phase, library="none", library_root=None,
                            cohorts={PC2_ID: {"role": "pc2", "csv": A6.ITP_AGE0,
                                              "expected_cpu_s": plan["expected_s"][PC2_ID]}},
                            arrays=pc2_arrays())
        if probs:
            sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        rp = node_pin_problems()
        if rp:
            _stop_not_applicable(run, budget, phase, rp, head)
        cell = run_waves(phase, plan, head, paths, local, budget, rules, rundir=os.path.join(tmp, "run"),
                         resume=resume, pack=False)
        packed = None
        if not cell["stopped"] and not cell["unsubmitted"]:
            packed = fetch_then_pack(paths, local, f"sraging 006b pc2 {head[:7]}: rows fetched to "
                                                   f"{os.path.relpath(local, REPO)}")
    rows = A6.read_rows(local, plan["ids"], head)
    out = pc2_verdict(rows.get(PC2_ID))
    print(f"[{phase}] {out['status']}: leverage {out.get('label')}, dropped age {out.get('dropped_age')}"
          f"{'' if out.get('why') is None else ' (' + out['why'] + ')'}", flush=True)
    finish(run, {**out, "head": head, "cohort": A6.ITP_AGE0, "n": (rows.get(PC2_ID) or {}).get("n"),
                 "calibrator": "profile_engine (the J configuration; unregistered)",
                 "leverage": (rows.get(PC2_ID) or {}).get("leverage"), "rows": rows, **cell, "packed": packed,
                 "price_cpu_h": PC2_PRICE_H, "ledger": os.path.relpath(ledger_path(phase), REPO)}, budget)
    if out["status"] != "pass":
        sys.exit(1)


# --------------------------------------------------------------------------------------- G2a, G2b (T033, T034)
#: FR-020: what G2a measures on spec 001's 40, never "D-004's impact"
G2_LABEL = "path noise under a 1e-10-nat perturbation"
G2B_LABEL = ("v1 against v033 in the v033 configuration on the census-selected cohorts (D-004; D-106 where read as "
             "exact times)")
#: the cells' prices (FR-027: 8, cap 10 each); G2a's is spread over the 40 by stored v0.3.3 CPU, as G1's
G2A_PRICE_H = 8.0
G2B_PRICE_H = 8.0
CENSUS_RESULT = os.path.join(REPO, "tests", "acceptance", "results", "census_006b.json")
EMPTY_G2B = "no cohort's bound exceeds 0.0049 dex"


def arm_view(side, walk) -> dict:
    """One arm as plain floats: status, theta-hat, ll, claims (from a hexed G1 side) and the archive's gap (from the
    kept walk; None when the walk was not recorded)."""
    side = side or {}
    th = side.get("theta_hat") or {}
    return {"status": side.get("status"), "theta": {p: _unhex(th.get(p)) for p in SR} if th else None,
            "loglik": _unhex(side.get("loglik")), "claims": side_claims(side),
            "gap_nats": None if not walk else walk.get("gap_nats")}


def g2_pair(key, cluster_key, a033: dict, a1: dict) -> dict:
    """One cohort's G2 comparison, v1 against v033 (the precondition's sides: "J" the v033 arm, "engine" the v1 arm):
    Delta-loglik, Delta-theta-hat in dex per parameter (attributed only when neither arm is stale, rules_006b.
    `attributable`; the measured value is kept apart), the parameters whose claim shape changed, both gaps."""
    import math
    import rules_006b as R
    gap = {"J": a033["gap_nats"], "engine": a1["gap_nats"]}
    if gap["J"] is None:
        why = "the v033 arm's gap was not recorded"
    elif gap["engine"] is None:
        why = "the v1 arm's gap was not recorded"
    elif not R.attributable({"gap_nats": gap}):
        why = f"stale: a gap above {R.STALE_GAP_NATS} nats"
    else:
        why = None
    dth = None
    if a033["theta"] and a1["theta"] and all(_pos(a033["theta"][p]) and _pos(a1["theta"][p]) for p in SR):
        dth = {p: math.log10(a1["theta"][p] / a033["theta"][p]) for p in SR}
    dll = None if a1["loglik"] is None or a033["loglik"] is None else a1["loglik"] - a033["loglik"]
    return {"cohort": key, "cluster_key": cluster_key, "dloglik": dll, "dtheta_dex": dth if why is None else None,
            "dtheta_dex_measured": dth, "gap_nats": gap, "attributable": why is None, "why_not_attributable": why,
            "shape_changes": [p for p in SR if a033["claims"][p]["shape"] != a1["claims"][p]["shape"]],
            "row": {"cohort": key, "cluster_key": cluster_key, "claims": {"J": a033["claims"], "engine": a1["claims"]}}}


def g2_summary(pairs: list, rules, *, precondition=False) -> dict:
    """Over the attributable pairs: the share of eta and epsilon ends moving more than R-E's tolerance (0.0049 dex)
    with its cluster bootstrap (rules_006b.cluster_bootstrap_share, 4,000 draws) and, for G2a, G3's precondition
    (rules_006b.precondition); the share over every pair beside it; the largest |Delta-loglik| and |Delta-theta-hat|."""
    import rules_006b as R
    rule = rules["rules"]["R-E"]
    tol = float(rule["tolerance_dex"])
    boot = {"draws": rule.get("bootstrap_draws", R.BOOTSTRAP_DRAWS), "seed": rule.get("bootstrap_seed", R.BOOTSTRAP_SEED)}
    used = [p for p in pairs if p["attributable"]]
    rows = [p["row"] for p in used]
    dll = [abs(p["dloglik"]) for p in pairs if p["dloglik"] is not None]
    out = {"n_pairs": len(pairs), "n_attributable": len(used),
           "excluded_stale": [p["cohort"] for p in pairs if not p["attributable"]],
           "excluded_why": {p["cohort"]: p["why_not_attributable"] for p in pairs if not p["attributable"]},
           "tolerance_dex": tol, "bootstrap": boot,
           "share": R.cluster_bootstrap_share(rows, tol, R.SCORED_PARAMS, **boot),
           "share_all_cohorts": R.cluster_bootstrap_share([p["row"] for p in pairs], tol, R.SCORED_PARAMS, **boot),
           "dloglik_max_abs": max(dll) if dll else None,
           "dtheta_dex_max_abs": {q: max((abs(p["dtheta_dex"][q]) for p in used if p["dtheta_dex"]), default=None)
                                  for q in SR},
           "n_shape_changes": sum(len(p["shape_changes"]) for p in pairs),
           "shape_changes": {p["cohort"]: p["shape_changes"] for p in pairs if p["shape_changes"]}}
    if precondition:
        out["precondition"] = R.precondition(rows, rules)
    return out


def g2a_plan(prices=None) -> dict:
    """G2a's waves: the 40, ordered and priced as G1's (one fit each: G2A_PRICE_H)."""
    return cell_plan(g1_ids(), v033_cpu() if prices is None else prices, G2A_PRICE_H, G1_WAVE_MAX)


def g2a_verdict(rows: dict, g1_rows: dict, ids, clusters: dict, rules) -> dict:
    """G2a (FR-020): each of the 40 paired, the v033 arm G1's engine side (its row and kept walk), the v1 arm G2a's
    row. pass when all 40 are paired (the share and the precondition are recorded, never gating here: the precondition
    is read at the freeze); a missing row in either arm reads `incomplete`; an error row fails."""
    errors, pairs = [], []
    for c in ids:
        a, g = rows.get(c), g1_rows.get(c)
        if a is not None and a.get("status") != "ok":
            errors.append({"cohort_id": c, "arm": "v1 (g2a)", "error": a.get("error")})
        if g is not None and g.get("status") != "ok":
            errors.append({"cohort_id": c, "arm": "v033 (G1's engine side)", "error": g.get("error")})
        if a is None or g is None or a.get("status") != "ok" or g.get("status") != "ok":
            continue
        pairs.append(g2_pair(c, clusters.get(c), arm_view(g.get("engine"), g.get("engine_walk")),
                             arm_view(a.get("side"), a.get("walk"))))
    missing_g2a = [c for c in ids if c not in rows]
    missing_g1 = [c for c in ids if c not in g1_rows]
    status = "fail" if errors else ("incomplete" if missing_g2a or missing_g1 else "pass")
    return {"status": status, "label": G2_LABEL, "n_cohorts": len(ids), "missing_g2a": missing_g2a,
            "missing_g1": missing_g1, "errors": errors, "pairs": pairs, **g2_summary(pairs, rules, precondition=True),
            "g1_heads": sorted({str(g1_rows[c].get("head")) for c in ids if c in g1_rows}),
            "cpu_s": {"elements": sum(float(r.get("element_cpu_s") or 0.0) for r in rows.values())}}


def phase_g2a(args):
    """T033 (FR-020; WEXAC, cap 10): spec 001's 40 at numerics v1 in the v033 configuration (`gate_006b.py element
    g2a`), deployed, waved and packed as G1; then paired on the Mac with G1's engine side (gate_006b/g1/). Reported as
    "path noise under a 1e-10-nat perturbation"; its precondition is G3's (read at the freeze, T041)."""
    import tempfile
    phase = "g2a"
    head, resume = job_head(args, phase)
    short = head[:7]
    plan = g2a_plan()
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    if args.dry_run:
        print_plan(phase, plan, paths, short, cap_h, " (spec 001's 40 at numerics v1, the v033 configuration)")
        sys.exit(0)
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    rules = read_rules()
    local = os.path.join(RESULTS_GATE, phase)
    os.makedirs(local, exist_ok=True)
    try:
        root = library_v1()
        entries = g1_entries(plan["ids"], root)
    except (OSError, KeyError, ValueError) as ex:
        _stop_not_applicable(run, budget, phase, [f"library v1: {type(ex).__name__}: {ex}"], head)
    with tempfile.TemporaryDirectory(prefix="sraging006b_g2a_") as tmp:
        probs = deploy_cell(tmp, head, paths, cell=phase, mode=phase, library="v1", library_root=root,
                            cohorts={c: {**entries[c], "cohort_id": c, "library": "v1",
                                         "v033_cpu_s": plan["prices"][c], "expected_cpu_s": plan["expected_s"][c]}
                                     for c in plan["ids"]},
                            arrays={f"cohorts/{c}.npz": os.path.join(root, "cohorts", f"{c}.npz") for c in plan["ids"]})
        if probs:
            sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        rp = node_pin_problems()
        if rp:
            _stop_not_applicable(run, budget, phase, rp, head)
        waves = run_waves(phase, plan, head, paths, local, budget, rules, rundir=os.path.join(tmp, "run"),
                          resume=resume)
    rows = A6.read_rows(local, plan["ids"], head)
    out = g2a_verdict(rows, g1_rows_local(plan["ids"]), plan["ids"],
                      {c: entries[c].get("cluster_key") for c in plan["ids"]}, rules)
    pre = out["precondition"]
    print(f"[{phase}] {out['status']}: {out['n_pairs']} of {out['n_cohorts']} paired, {out['n_attributable']} "
          f"attributable; share {out['share']['share']:.3f} ({out['share']['k']}/{out['share']['n']}), upper95 "
          f"{pre['upper95']:.3f}: precondition {'holds' if pre['passed'] else 'FAILS (the alternative applies)'}",
          flush=True)
    finish(run, {**out, "head": head, "waves": waves["waves"], "stopped": waves["stopped"],
                 "unsubmitted": waves["unsubmitted"], "packed": waves["packed"], "factor": plan["factor"],
                 "price_cpu_h": G2A_PRICE_H, "plan": plan["waves"], "configuration": "gate_006b.g2_v1_configuration",
                 "ledger": os.path.relpath(ledger_path(phase), REPO)}, budget)
    if out["status"] != "pass":
        sys.exit(1)


def g2b_selection(path=None) -> tuple[list | None, str | None]:
    """(selection, why not usable) from census_006b.json's g2 block: no file or no g2 block gives (None, why); an
    incomplete block gives (its selection, why)."""
    import json
    path = path or CENSUS_RESULT
    rel = os.path.relpath(path, REPO)
    if not os.path.exists(path):
        return None, f"{rel} does not exist: run census part B (T032) first"
    g2 = json.load(open(path)).get("g2")
    if g2 is None:
        return None, f"{rel} has no g2 block: run census part B (T032) first"
    if not g2.get("complete"):
        return list(g2.get("selection") or []), (f"the census's g2 block is incomplete (pending {g2.get('pending')}): "
                                                 f"re-run census once G1's rows are in")
    return list(g2.get("selection") or []), None


def g2b_plan(selection) -> dict:
    """G2b's waves: the selected cohorts ordered by stored v0.3.3 CPU (a cohort without one at the others' mean), the
    cell's price spread over them, each wave at most 1/4 of it."""
    import statistics
    raw = {s["key"]: s.get("v033_cpu_s") for s in selection}
    known = [float(v) for v in raw.values() if v]
    fill = statistics.mean(known) if known else 1.0
    return cell_plan([s["key"] for s in selection], {k: float(v) if v else fill for k, v in raw.items()},
                     G2B_PRICE_H, G1_WAVE_MAX)


def g2b_entries(selection) -> tuple[dict, dict]:
    """({key: element entry}, {path under data/: source file}): each selected cohort as the census read it, from its
    library's manifest (v6 pinned; v1 the tester's), shipped under data/<library>/cohorts/."""
    import json
    mans, roots, entries, arrays = {}, {}, {}, {}
    for s in selection:
        lib, cid = s["library"], s["cohort_id"]
        if lib not in mans:
            roots[lib] = library_root("v6") if lib == "v6" else library_v1()
            mans[lib] = v6_manifest() if lib == "v6" else json.load(open(os.path.join(roots[lib], "manifest.json")))
        spec = {x["cohort_id"]: x for x in mans[lib]["specs"]}[cid]
        rel = f"{lib}/cohorts/{cid}.npz"
        entries[s["key"]] = {"cohort_id": cid, "library": lib, "exact": bool(s.get("exact")), "delta": spec.get("delta"),
                             "window": None, "manifest_window": spec.get("window"),
                             "digest": mans[lib]["checksums"][cid], "n": spec.get("n"),
                             "cluster_key": spec.get("cluster_key"), "npz": rel, "source": s.get("source"),
                             "bound_dex": s.get("bound_dex"), "param": s.get("param")}
        arrays[rel] = os.path.join(roots[lib], "cohorts", f"{cid}.npz")
    return entries, arrays


def g2b_verdict(rows: dict, selection, rules) -> dict:
    """G2b (FR-020): each selected cohort's two arms (one row) compared as G2a's pairs. pass when every selected cohort
    has its row; missing reads `incomplete`; an error row fails."""
    keys = [s["key"] for s in selection]
    clusters = {s["key"]: s.get("cluster_key") for s in selection}
    errors, pairs = [], []
    for k in keys:
        r = rows.get(k)
        if r is None:
            continue
        if r.get("status") != "ok":
            errors.append({"cohort_id": k, "error": r.get("error")})
            continue
        arms = r["arms"]
        pairs.append(g2_pair(k, clusters.get(k), arm_view(arms["v033"].get("side"), arms["v033"].get("walk")),
                             arm_view(arms["v1"].get("side"), arms["v1"].get("walk"))))
    missing = [k for k in keys if k not in rows]
    status = "fail" if errors else ("incomplete" if missing else "pass")
    return {"status": status, "label": G2B_LABEL, "n_cohorts": len(keys), "missing": missing, "errors": errors,
            "pairs": pairs, **g2_summary(pairs, rules),
            "cpu_s": {"elements": sum(float(r.get("element_cpu_s") or 0.0) for r in rows.values())}}


def phase_g2b(args):
    """T034 (FR-020; WEXAC, cap 10): the census-selected cohorts (census_006b.json's g2 block, at most 10) at both
    numerics in the v033 configuration (`gate_006b.py element g2b`). An empty selection records EMPTY_G2B with 0 fits
    and passes; an absent or incomplete census block is refused (an incomplete one runs only with --dev)."""
    import tempfile
    phase = "g2b"
    selection, why = g2b_selection()
    if selection is None or (why and not args.dev):
        sys.exit(f"[{phase}] REFUSED: {why}")
    rel = os.path.relpath(CENSUS_RESULT, REPO)
    if not selection:
        if args.dry_run:
            print(f"[{phase}] {EMPTY_G2B}: 0 fits, nothing to submit")
            sys.exit(0)
        run = start(phase, dev=args.dev)
        budget = Budget(phase, cap_for(phase))
        print(f"[{phase}] pass: {EMPTY_G2B}; 0 fits", flush=True)
        finish(run, {"status": "pass", "note": EMPTY_G2B, "n_fits": 0, "selection": [], "census": rel, "pairs": [],
                     "label": G2B_LABEL}, budget)
        return
    head, resume = job_head(args, phase)
    short = head[:7]
    plan = g2b_plan(selection)
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    if args.dry_run:
        print_plan(phase, plan, paths, short, cap_h, " (census-selected, both numerics, the v033 configuration)")
        sys.exit(0)
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    rules = read_rules()
    local = os.path.join(RESULTS_GATE, phase)
    os.makedirs(local, exist_ok=True)
    try:
        entries, arrays = g2b_entries(selection)
    except (OSError, KeyError, ValueError) as ex:
        _stop_not_applicable(run, budget, phase, [f"the selected cohorts' library: {type(ex).__name__}: {ex}"], head)
    with tempfile.TemporaryDirectory(prefix="sraging006b_g2b_") as tmp:
        probs = deploy_cell(tmp, head, paths, cell=phase, mode=phase, library="v6+v1",
                            library_root={lib: os.path.dirname(os.path.dirname(src)) for lib, src in
                                          ((e["library"], arrays[e["npz"]]) for e in entries.values())},
                            cohorts={k: {**e, "expected_cpu_s": plan["expected_s"][k]} for k, e in entries.items()},
                            arrays=arrays)
        if probs:
            sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        rp = node_pin_problems()
        if rp:
            _stop_not_applicable(run, budget, phase, rp, head)
        waves = run_waves(phase, plan, head, paths, local, budget, rules, rundir=os.path.join(tmp, "run"),
                          resume=resume)
    rows = A6.read_rows(local, plan["ids"], head)
    out = g2b_verdict(rows, selection, rules)
    print(f"[{phase}] {out['status']}: {out['n_pairs']} of {out['n_cohorts']} fitted at both numerics; max "
          f"|dll| {out['dloglik_max_abs']}", flush=True)
    finish(run, {**out, "head": head, "census": rel, "selection": selection,
                 "n_fits": 2 * sum(1 for r in rows.values() if r.get("status") == "ok"), "waves": waves["waves"],
                 "stopped": waves["stopped"], "unsubmitted": waves["unsubmitted"], "packed": waves["packed"],
                 "factor": plan["factor"], "price_cpu_h": G2B_PRICE_H, "plan": plan["waves"],
                 "ledger": os.path.relpath(ledger_path(phase), REPO)}, budget)
    if out["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------------- ids (T027)
#: the two synthetic cohorts (sraging-gen-1, spec 003d; library v5's points K01_P00 and K2_P05, as
#: tests/unit/test_generator.py names them), n 1,000, delta 1, no censoring; seeds recorded
IDS_SPECS = {
    "A": dict(name="ids-A-K01_P00-n1000-s20261117", rho_eta=2.2434680350647502, rho_beta=0.22189823414589713,
              rho_eps=0.001995262314968879, kappa=0.1, n=1000, L_phys=100.0, seed=20261117, delta=1.0,
              censor_frac=0.0),
    "B": dict(name="ids-B-K2_P05-n1000-s20261118", rho_eta=2.113047133591786, rho_beta=0.4923882631706739,
              rho_eps=0.001, kappa=2.0, n=1000, L_phys=100.0, seed=20261118, delta=1.0, censor_frac=0.0),
}
#: the comparison, stated before any fit (FR-015; research R7). The walker's MLE stops at L-BFGS-B's gtol 1e-6 (on the
#: projected gradient of -ll in z) or ftol 1e-13, so two fits of one optimum differ by optimiser tolerance, not by
#: zero; the tolerances are set against the statistical scale (each coordinate's own interval) so that a defect of the
#: map (a deviance not doubled, a block not separated) fails, which `control` shows on the run's own profiles.
IDS_TOLERANCES = {
    "gtol": 1e-6, "ftol": 1e-13,
    "theta_z_abs": 1e-3,
    "theta_z_rel_half_width": 0.01,
    "loglik_nats_per_cohort": 1e-3,
    "end_rel_half_width": 0.10,
    "note": ("theta-hat: per coordinate |z_joint - z_single| <= max(theta_z_abs, theta_z_rel_half_width x the single "
             "interval's half-width in z on its nearer finite side). loglik: per cohort-equivalent (the duplicate's "
             "ll / 2; the disjoint's ll against ll_A + ll_B, tolerance x 2). An interval end: |log10(end_joint / "
             "end_single)| <= end_rel_half_width x the single interval's half-width on that side in dex (|log10(end / "
             "theta-hat)|); NaN ends must match, verdicts must be equal. The duplicate's joint profile is read at twice "
             "the threshold (its log-likelihoods halved, profile_ci at 0.95); the disjoint's blocks at the threshold. "
             "Control (power): the same rule on the deviance NOT rescaled (the duplicate's profile at the plain "
             "threshold; the disjoint's at twice it) must fail at least one finite end, else the block has no power "
             "and does not pass."),
}


def ids_configuration():
    """The configuration both sides run (single and joint): numerics "v033" on GridPolicy("v033"), every stage off,
    exceptions "swallow" (v0.3.3's), ll_source "memo" (the value at theta-hat's exact z), no order assertion (the
    v033 configuration's would refuse a joint map)."""
    from sraging.engine.grid import GridPolicy
    from sraging.inference import walker as W
    return W.Configuration(name="ids-v033", numerics="v033", grid=GridPolicy("v033"),
                           stages={s: False for s in W.STAGES}, exceptions="swallow", ll_source="memo")


def ids_cohort(label):
    """(Cohort, record): sraging-gen-1's draw of IDS_SPECS[label], with its spec, seed, version and digest."""
    import hashlib
    import numpy as np
    from sraging import Cohort
    from sraging import generator as GEN
    spec = GEN.CohortSpec(**IDS_SPECS[label])
    g = GEN.materialize(spec)
    ages, events = np.asarray(g.death_times, float), np.asarray(g.events, int)
    digest = hashlib.sha256(ages.tobytes() + events.astype(np.int64).tobytes()).hexdigest()
    rec = {"label": label, "spec": {f: getattr(spec, f) for f in GEN.FIELDS}, "seed": spec.seed,
           "generator_version": GEN.GENERATOR_VERSION, "n": int(ages.size), "n_deaths": int(events.sum()),
           "sha256_ages_events": digest, "caveats": list(g.caveats)}
    return Cohort.from_arrays(ages, events, delta=spec.delta, name=spec.name), rec


def ids_maps(cohorts: dict) -> dict:
    """The two known-answer maps: duplicate (A, A), every coordinate shared (named eta, beta, epsilon, kappa); disjoint
    (A, B), no shared column (eta_A ... kappa_B). Every coordinate claimed, v0.3.3's boxes. Each with its blocks
    ({cohort label: {SR name: coordinate}})."""
    from sraging.inference.coords import Coordinate, ParameterMap
    A, B = cohorts["A"], cohorts["B"]
    dup_rows = {k: {p: p for p in SR} for k in ("A1", "A2")}
    dis_rows = {k: {p: f"{p}_{k}" for p in SR} for k in ("A", "B")}
    return {"duplicate": {"map": ParameterMap.joint({"A1": A, "A2": A}, coords=[Coordinate(p, role="claimed")
                                                                                 for p in SR], rows=dup_rows),
                          "rows": dup_rows},
            "disjoint": {"map": ParameterMap.joint({"A": A, "B": B}, coords=[Coordinate(f"{p}_{k}", role="claimed")
                                                                             for k in ("A", "B") for p in SR],
                                                   rows=dis_rows),
                         "rows": dis_rows}}


#: what `ids_summary` keeps of each coordinate's walk record (the walker's `grid` row): each side's stop reason (after
#: any polish extension), the node and repair counts, and on a joint fit the multiplicity and each side's walk record
IDS_WALK_KEYS = ("down", "up", "n_nodes", "n_violations", "n_repaired", "recentred", "scale", "walk", "block")


def ids_walks(grid) -> dict:
    """Each coordinate's walk record from a walker result's `grid` (`diagnostics["grid"]` on the identity path, `grid`
    on a joint fit): {coordinate: {down, up, n_nodes, ...}} (IDS_WALK_KEYS), so a miss names how each side stopped."""
    return {p: {k: g[k] for k in IDS_WALK_KEYS if k in g} for p, g in (grid or {}).items()}


def ids_summary(res) -> dict:
    """A walker result (the identity path's V-shaped `res`, or a joint one) by coordinate name: status, theta, z,
    loglik, the 0.95 intervals, verdicts, profile rows and each coordinate's walk record (`walks`, `ids_walks`)."""
    if res.get("kind") == "joint":
        names, theta = list(res["names"]), dict(res["theta"])
        z = None if res.get("z_hat") is None else dict(zip(names, res["z_hat"]))
        verdicts, profiles, status = dict(res["verdicts"]), dict(res["profiles"]), res["status"]
        walks = ids_walks(res.get("grid"))
    else:
        names, theta = list(SR), dict(zip(SR, res["theta"]))
        z = None if res.get("z_hat") is None else dict(zip(SR, res["z_hat"]))
        diag = res.get("diagnostics") or {}
        verdicts, profiles = dict(diag.get("verdicts") or {}), dict(diag.get("profiles") or {})
        status = "ok" if z is not None else "all starts failed"
        walks = ids_walks(diag.get("grid"))
    ci = {k.rsplit("@", 1)[0]: [float(v[0]), float(v[1])] for k, v in (res.get("ci") or {}).items()
          if k.endswith("@0.95")}
    out = {"status": status, "names": names, "theta": theta, "z": z, "loglik": float(res["loglik"]), "ci": ci,
           "verdicts": verdicts, "profiles": profiles, "loglik_program": res.get("loglik_program"), "walks": walks}
    if res.get("kind") == "joint":                      # what a miss needs, without re-fitting
        st = res.get("start") or {}
        out.update(counters=res.get("counters"), multiplicity=res.get("multiplicity"),
                   cohort_counts={lab: {k: c.get(k) for k in ("n_f", "n_g", "n_f_total", "n_g_total")}
                                  for lab, c in (res.get("cohorts") or {}).items()},
                   start={k: st.get(k) for k in ("z0", "z_seed", "plateau", "n_single_fits")} | {
                       "singles": {lab: {k: v.get(k) for k in ("status", "theta", "loglik", "fixed")}
                                   for lab, v in (st.get("singles") or {}).items()}})
    else:
        diag = res.get("diagnostics") or {}
        out["counters"] = {k: diag.get(k) for k in ("n_eval", "n_grad", "n_fallback", "n_restart", "n_polish")}
    return out


def ids_interval(rows, scale=1.0) -> dict:
    """profile_ci at 0.95 of profile rows whose log-likelihoods are divided by `scale` (2: twice the threshold)."""
    from sraging.compat.v033 import fp_gof as GOF
    c = GOF.profile_ci([dict(value=float(r["value"]), loglik=float(r["loglik"]) / scale) for r in rows], level=0.95)
    return {"ci": [float(c["ci_lo"]), float(c["ci_hi"])], "verdict": c["verdict"]}


def _finite_pos(x) -> bool:
    import math
    return x is not None and math.isfinite(x) and x > 0


def ids_end_checks(ref_ci, ref_theta, other_ci, tol=None) -> list:
    """Each end of an interval against the reference's (IDS_TOLERANCES "end_rel_half_width"): [{side, ref, other,
    delta_dex, tol_dex, ok, finite}]."""
    import math
    rel = IDS_TOLERANCES["end_rel_half_width"] if tol is None else tol
    out = []
    for side, er, eo in (("lower", ref_ci[0], other_ci[0]), ("upper", ref_ci[1], other_ci[1])):
        if not _finite_pos(er) or not _finite_pos(eo):
            out.append(dict(side=side, ref=er, other=eo, delta_dex=None, tol_dex=None, finite=False,
                            ok=(not _finite_pos(er)) and (not _finite_pos(eo))))
            continue
        hw = abs(math.log10(er / ref_theta))
        d = abs(math.log10(eo / er))
        out.append(dict(side=side, ref=er, other=eo, delta_dex=d, tol_dex=rel * hw, finite=True, ok=d <= rel * hw))
    return out


def ids_theta_check(ref, other, name) -> dict:
    """theta-hat of one coordinate (IDS_TOLERANCES): |dz| against max(abs, rel x the single interval's half-width in z
    on its nearer finite side)."""
    import math
    p = name[0]
    q = name[1]
    zr, zo = ref["z"][p], other["z"][q]
    sides = [abs(zr - math.log(e)) for e in ref["ci"].get(p, [math.nan, math.nan]) if _finite_pos(e)]
    hw = min(sides) if sides else None
    tol = max(IDS_TOLERANCES["theta_z_abs"], IDS_TOLERANCES["theta_z_rel_half_width"] * hw if hw else 0.0)
    dz = abs(zo - zr)
    return dict(coordinate=q, single=p, z_single=zr, z_joint=zo, dz=dz, half_width_z=hw, tol=tol, ok=dz <= tol)


def _ids_profile_rows(fit, q):
    return fit["profiles"].get(q) or []


def ids_block(single_of: dict, joint: dict, names: dict, *, scale, n_equiv) -> dict:
    """One known-answer block. `single_of`: {SR name: the single fit's summary} per joint coordinate (via `names`,
    {joint coordinate: (single label, SR name)}); `joint`: the joint fit's summary; `scale`: the joint profile's
    log-likelihood divisor that makes it the single's (2 for the duplicate, 1 for the disjoint); `n_equiv`: the
    single fits' total log-likelihood count (the duplicate: A counted twice)."""
    rows, failures, power = [], [], []
    for q, (lab, p) in names.items():
        ref = single_of[lab]
        th = ids_theta_check(ref, joint, (p, q))
        got = ids_interval(_ids_profile_rows(joint, q), scale=scale)
        ref_ci = ref["ci"].get(p, [float("nan"), float("nan")])
        ends = ids_end_checks(ref_ci, ref["theta"][p], got["ci"])
        control = ids_interval(_ids_profile_rows(joint, q), scale=(1.0 if scale != 1.0 else 2.0))
        cends = ids_end_checks(ref_ci, ref["theta"][p], control["ci"])
        verdict_ok = got["verdict"] == ref["verdicts"].get(p)
        walk = {"single": {k: (ref.get("walks") or {}).get(p, {}).get(k) for k in ("down", "up")},
                "joint": {k: (joint.get("walks") or {}).get(q, {}).get(k) for k in ("down", "up")}}
        row = dict(coordinate=q, single=lab, name=p, theta=th, single_ci=ref_ci, joint_ci=got["ci"],
                   single_verdict=ref["verdicts"].get(p), joint_verdict=got["verdict"], verdict_ok=verdict_ok,
                   ends=ends, control_ci=control["ci"], control_ends=cends,
                   control_fails=any(e["finite"] and not e["ok"] for e in cends), walk=walk)
        rows.append(row)
        if not th["ok"]:
            failures.append(f"{q}: theta-hat |dz| {th['dz']:.3g} > {th['tol']:.3g}")
        for e in ends:
            if not e["ok"]:
                sd = "down" if e["side"] == "lower" else "up"
                failures.append(f"{q}: {e['side']} end {e['other']!r} against the single's {e['ref']!r}"
                                + (f" ({e['delta_dex']:.3g} dex > {e['tol_dex']:.3g})" if e["finite"] else "")
                                + f" (the {sd} walks stopped: joint {walk['joint'][sd]!r}, single "
                                  f"{walk['single'][sd]!r})")
        if not verdict_ok:
            failures.append(f"{q}: verdict {got['verdict']!r} against the single's {ref['verdicts'].get(p)!r}")
        power.append(row["control_fails"])
    ll_single = sum(single_of[lab]["loglik"] for lab in n_equiv)
    ll_joint = joint["loglik"]
    ll_tol = IDS_TOLERANCES["loglik_nats_per_cohort"] * len(n_equiv)
    ll_ok = abs(ll_joint - ll_single) <= ll_tol
    if not ll_ok:
        failures.append(f"loglik {ll_joint!r} against the single fits' {ll_single!r} (tolerance {ll_tol})")
    has_power = any(power)
    if not has_power:
        failures.append("no power: the control (the deviance not rescaled) fails no finite end")
    return dict(status="pass" if not failures else "fail", failures=failures, rows=rows, loglik_joint=ll_joint,
                loglik_singles=ll_single, loglik_ok=ll_ok, loglik_tol=ll_tol, scale=scale, power=has_power)


def ids_verdict(fits: dict) -> dict:
    """The phase's verdict from the fits' summaries ({"single_A", "duplicate", "single_B", "disjoint"}): each block
    pass / fail, or missing (capped or an error) -- never a pass. Status pass iff both blocks pass."""
    blocks, failures = {}, []

    def ok(name):
        return name in fits and fits[name].get("status") == "ok"

    def unmet(needs):
        """A needed fit that ran and did not give "ok" (an error, all starts failed) fails the block; one that never
        ran (the cap) leaves it missing."""
        bad = {n: fits[n].get("status") for n in needs if n in fits and not ok(n)}
        if bad:
            return dict(status="fail", failures=[f"{n} is {st!r}" for n, st in bad.items()])
        return dict(status="missing", needs=[n for n in needs if n not in fits])
    if ok("single_A") and ok("duplicate"):
        blocks["duplicate"] = ids_block({"A": fits["single_A"]}, fits["duplicate"], {p: ("A", p) for p in SR},
                                        scale=2.0, n_equiv=("A", "A"))
    else:
        blocks["duplicate"] = unmet(("single_A", "duplicate"))
    if ok("single_A") and ok("single_B") and ok("disjoint"):
        blocks["disjoint"] = ids_block({"A": fits["single_A"], "B": fits["single_B"]}, fits["disjoint"],
                                       {f"{p}_{k}": (k, p) for k in ("A", "B") for p in SR}, scale=1.0,
                                       n_equiv=("A", "B"))
    else:
        blocks["disjoint"] = unmet(("single_A", "single_B", "disjoint"))
    for b, blk in blocks.items():
        failures += [f"{b}: {f}" for f in blk.get("failures", [])]
        if blk["status"] == "missing":
            failures.append(f"{b}: missing {blk['needs']} (not run: the cap)")
    st = [blk["status"] for blk in blocks.values()]
    status = "pass" if all(x == "pass" for x in st) else ("fail" if "fail" in st else "incomplete")
    return {"status": status, "blocks": blocks, "failures": failures}


def phase_ids(args):
    """T027 (FR-015; research R7; Mac, cap 1.0): the known-answer fits on two sraging-gen-1 cohorts, both sides in
    ids_configuration(): A's single fit, the duplicate (A, A) all shared, B's single fit, the disjoint (A, B). The cap
    is checked before each fit; the verdict is ids_verdict's."""
    import time
    phase = "ids"
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_for(phase))
    from sraging.inference import walker as W
    from sraging.inference.coords import ParameterMap
    cohorts, records = {}, {}
    for lab in IDS_SPECS:
        cohorts[lab], records[lab] = ids_cohort(lab)
    cfg = ids_configuration()
    maps = ids_maps(cohorts)
    steps = [("single_A", lambda: W.fit(ParameterMap.identity(cohorts["A"]), cfg)),
             ("duplicate", lambda: W.fit(maps["duplicate"]["map"], cfg)),
             ("single_B", lambda: W.fit(ParameterMap.identity(cohorts["B"]), cfg)),
             ("disjoint", lambda: W.fit(maps["disjoint"]["map"], cfg))]
    print(f"[{phase}] {[r['spec']['name'] for r in records.values()]}; {PRICE[phase]}; cap {cap_for(phase)}",
          flush=True)
    fits = {}
    for name, fn in steps:
        if budget.reached():
            budget.capped = True
            break
        c0 = time.process_time()
        try:
            fits[name] = ids_summary(fn())
        except Exception as ex:  # noqa: BLE001 - recorded, never a pass
            fits[name] = {"status": f"error:{type(ex).__name__}", "error": str(ex)[:500]}
        fits[name]["cpu_s"] = time.process_time() - c0
        print(f"[{phase}] {name}: {fits[name]['status']}, {fits[name]['cpu_s']:.0f} CPU-s, spent "
              f"{budget.spent_cpu_h:.3f} of {cap_for(phase)} CPU-h", flush=True)
    out = ids_verdict(fits)
    finish(run, {**out, "cohorts": records, "configuration": cfg.summary(), "tolerances": IDS_TOLERANCES,
                 "start_rule": W.JOINT_START_RULE, "walk_rule": W.WALK_SCALE_RULE, "role_rule": W.JOINT_ROLE_RULE,
                 "maps": {k: {"names": list(v["map"].names), "labels": list(v["map"].labels), "rows": v["rows"]}
                          for k, v in maps.items()},
                 "fits": fits}, budget)
    for f in out["failures"]:
        print(f"[{phase}] FAIL {f}", flush=True)
    if out["status"] != "pass":
        sys.exit(1)


# ------------------------------------------------------------------------------------------- pilot and G3 (T038)
#: G3's cell before the pilot re-prices it (FR-027; PRICE["g3"]): 65.5 WEXAC CPU-h for medium pure 85, cap 82. The
#: pilot's expected CPU is J's stored CPU x G3_PRICE_H / the 85's stored J CPU (28.0 CPU-h)
G3_PRICE_H = 65.5
PILOT_RESULT = os.path.join(REPO, "tests", "acceptance", "results", "pilot_006b.json")
#: what a G3 element computes with: a row written at another head is reused only where these are byte-equal
#: (`code_digest`), so the freeze's commit (rules_006b.toml) and committed results never re-run a pilot row
CODE_PATHS = ("src", "tools/gate_006b.py", "tools/gate_006.py")
#: the v6 spec fields the element computes the truth from (gate_006b.truth_theta, as `_truth` reads them here)
TRUTH_FIELDS = ("rho_eta", "rho_beta", "rho_eps", "kappa", "L_phys")
#: the eight rules in score_g3's order (a failed verdict names them in this order)
RULE_ORDER = ("R-E", "R-S", "R-L", "R-C", "R-W", "R-K", "R-A", "R-T")
#: leverage labels counted as refusals beside the flags (FR-024, FR-026; T044 compares both with 003f's null)
LEVERAGE_REFUSALS = ("not_assessed", "not_assessable", "failed", "not_run")
#: 003f's null for the leverage rates (its `panel` record: median drops, labels, Wilson interval), read if present
NULL_003F = os.path.join(REPO, "tests", "acceptance", "results", "panel_003f.json")
PILOT_SEALED = ("no rule is evaluated on the pilot's rows (T038, FR-022): they are read for CPU and mechanics only and "
                "are G3's wave 0 under the frozen rules (gate_006b/g3/)")
REPRICE_WHAT = ("G3 re-priced from the pilot: sum over medium pure 85 of J's stored CPU x median r x (1 + the median "
                "leverage share of the fit), r = profile_engine's fit CPU (the FitResult's own count) / J's stored "
                "cpu_seconds; the stop reads the cell's spend (g3's ledger, the pilot's waves included) plus the re-"
                "priced CPU of the cohorts without a pilot row against the cap")


def code_digest(head) -> str:
    """sha256 of `git ls-tree -r <head> -- CODE_PATHS` (each file's mode, blob and path): equal at two heads iff the
    code a G3 element runs is byte-equal there."""
    import hashlib
    out = A3.git("ls-tree", "-r", head, "--", *CODE_PATHS)
    if not out:
        raise RuntimeError(f"git ls-tree {head} lists nothing under {CODE_PATHS}")
    return hashlib.sha256(out.encode()).hexdigest()


def pilot_ids(rules) -> list:
    """rules_006b.toml [panel] pilot: research R10's six cohorts."""
    return list(rules["panel"]["pilot"])


def j_cpu(data) -> dict:
    """{cohort: J's stored cpu_seconds} for the stored set (`load_stored`)."""
    return {c: float(data["records"]["J"][c]["cpu_seconds"]) for c in data["ids"]}


def _j_estimate(record) -> dict:
    return (((record.get("claim_set") or {}).get("diagnostics") or {}).get("estimate")) or {}


def _j_best(record):
    """J's stored best point's loglik, its theta-hat's when none is recorded (as `equal_rows`)."""
    est = _j_estimate(record)
    return (est.get("best_point") or {}).get("loglik", est.get("theta_hat_loglik"))


def _j_gap(record):
    est = _j_estimate(record)
    bp = est.get("best_point") or {}
    if bp.get("gap_nats") is not None:
        return float(bp["gap_nats"])
    if bp.get("loglik") is not None and est.get("theta_hat_loglik") is not None:
        return float(bp["loglik"]) - float(est["theta_hat_loglik"])
    return None


def _j_N(record):
    return ((((record.get("claim_set") or {}).get("diagnostics") or {}).get("solver")) or {}).get("N")


def g3_entries(ids, data, *, phase, digest, dev) -> dict:
    """{cohort: element entry}: `v6_entries`' (library v6, delta, window, the pinned manifest's checksum, n, cluster),
    the spec's truth fields, the deploy's code digest, the phase (pilot or g3), dev, and J's stored side as shipped
    (CPU, N, claims, best point), which the row keeps for the record."""
    base = v6_entries(ids)
    out = {}
    for c in ids:
        spec, rj = data["specs"][c], data["records"]["J"][c]
        out[c] = {**base[c], **{k: spec[k] for k in TRUTH_FIELDS}, "code_digest": digest, "phase": phase,
                  "dev": bool(dev), "j": {"cpu_s": float(rj["cpu_seconds"]), "N": _j_N(rj), "claims": _claims(rj),
                                          "best_point_loglik": _j_best(rj)}}
    return out


def _g3_arrays(root, ids) -> dict:
    return {f"cohorts/{c}.npz": os.path.join(root, "cohorts", f"{c}.npz") for c in ids}


def pilot_plan(ids, cpu: dict) -> dict:
    """The pilot's one wave (research R10's six), ordered by J's stored CPU, each expected at J's CPU x G3's prior
    factor (G3_PRICE_H over the stored set's J CPU)."""
    factor = G3_PRICE_H * 3600.0 / sum(cpu.values())
    ids = sorted(ids, key=lambda c: (cpu[c], c))
    return {"ids": ids, "waves": [list(ids)], "prices": {c: cpu[c] for c in ids}, "factor": factor,
            "expected_s": {c: cpu[c] * factor for c in ids}}


def _median(xs):
    import statistics
    return float(statistics.median(xs)) if xs else None


def pilot_mechanics(rows: dict, ids, digest) -> dict:
    """The pilot's mechanics (no value is read): a row per cohort, each element ok, run from the deploy's own src at
    the deploy's code digest, and complete (`gate_006b.g3_row_missing`: every field G3 pairs present)."""
    import gate_006b as G
    got = [rows[c] for c in ids if c in rows]
    ok = [c for c in ids if c in rows and rows[c].get("status") == "ok"]
    out = {"n_expected": len(ids), "n_rows": len(got), "missing": [c for c in ids if c not in rows],
           "errors": [{"cohort_id": c, "error": rows[c].get("error")} for c in ids
                      if c in rows and rows[c].get("status") != "ok"],
           "not_from_deploy": [c for c in ok if rows[c].get("sraging_from_deploy") is not True],
           "incomplete": {c: G.g3_row_missing(rows[c]) for c in ok if G.g3_row_missing(rows[c])},
           "other_code_digest": [c for c in ok if rows[c].get("code_digest") != digest],
           "hosts": sorted({str(r.get("host")) for r in got}), "cpu_models": sorted({str(r.get("cpu_model"))
                                                                                     for r in got})}
    out["complete"] = not (out["missing"] or out["errors"] or out["not_from_deploy"] or out["incomplete"]
                           or out["other_code_digest"])
    return out


def pilot_cpu(rows: dict, ids, cpu: dict) -> list:
    """Per pilot cohort, CPU only: J's stored CPU, the fit's (the FitResult's own count), r = fit / J, the leverage
    check's CPU and its share of the fit, the whole fit call's, ll(truth)'s and the element's (LSF's own count is in
    the ledger)."""
    out = []
    for c in ids:
        r = rows.get(c) or {}
        fit, lev, el = r.get("fit_cpu_s"), r.get("leverage_cpu_s"), r.get("element_cpu_s")
        ok = r.get("status") == "ok" and r.get("fit_status") == "ok" and bool(fit)
        out.append({"cohort": c, "j_cpu_s": cpu[c], "fit_cpu_s": fit, "r": fit / cpu[c] if ok else None,
                    "leverage_cpu_s": lev, "leverage_share": (lev / fit) if ok and lev is not None else None,
                    "fit_call_cpu_s": r.get("fit_call_cpu_s"), "ll_truth_cpu_s": r.get("ll_truth_cpu_s"),
                    "element_cpu_s": el, "element_over_j": (el / cpu[c]) if el else None, "host": r.get("host")})
    return out


def reprice(per: list, cpu: dict, pilot: list, *, spent_h: float, cap_h: float) -> dict:
    """G3 re-priced from the pilot (REPRICE_WHAT; tasks T039): the per-cohort factor median r x (1 + the median
    leverage share), over the stored set (`repriced_cpu_h`, the cell's waves are 1/4 of it) and over the cohorts
    without a pilot row (`remaining_cpu_h`); `over_cap` when the cell's spend plus the remaining price passes the cap
    (the main session then stops for Naveh). Beside it, not gating: the pooled leverage share and a price at the
    elements' own CPU (median element CPU / J's)."""
    rs = [x["r"] for x in per if x["r"] is not None]
    shares = [x["leverage_share"] for x in per if x["leverage_share"] is not None]
    pooled = [(x["leverage_cpu_s"], x["fit_cpu_s"]) for x in per if x["leverage_share"] is not None]
    els = [x["element_over_j"] for x in per if x["element_over_j"] is not None]
    tot = sum(cpu.values())
    rest = [c for c in cpu if c not in set(pilot)]
    base = {"what": REPRICE_WHAT, "j_cpu_h": tot / 3600.0, "n_cohorts": len(cpu), "n_remaining": len(rest),
            "spent_cpu_h": spent_h, "cap_cpu_h": cap_h}
    if not rs:
        return {**base, "median_r": None, "repriced_cpu_h": None, "per_cohort_factor": None, "over_cap": None,
                "why": "no pilot row has a fit CPU: nothing to re-price from"}
    med_r = _median(rs)
    lev = _median(shares) if shares else 0.0
    f = med_r * (1.0 + lev)
    rem_h = sum(cpu[c] for c in rest) * f / 3600.0
    over = bool(spent_h + rem_h > cap_h)
    el = _median(els)
    out = {**base, "median_r": med_r, "r": {"min": min(rs), "max": max(rs), "n": len(rs)},
           "leverage_overhead": lev, "leverage_overhead_n": len(shares),
           "leverage_overhead_pooled": (sum(a for a, _ in pooled) / sum(b for _, b in pooled)) if pooled else None,
           "per_cohort_factor": f, "repriced_cpu_h": tot * f / 3600.0, "remaining_cpu_h": rem_h,
           "over_cap": over,
           "element_cross_check": None if el is None else {
               "median_element_over_j": el, "repriced_cpu_h": tot * el / 3600.0,
               "remaining_cpu_h": sum(cpu[c] for c in rest) * el / 3600.0,
               "over_cap": bool(spent_h + sum(cpu[c] for c in rest) * el / 3600.0 > cap_h),
               "what": "the same price at the elements' own CPU (fit, leverage, ll(truth), compile and I/O), reported "
                       "beside it, not gating"}}
    if over:
        out["stop"] = (f"the cell's spend {spent_h:.2f} + the remaining re-priced {rem_h:.2f} CPU-h > its cap {cap_h}: "
                       f"the main session stops for Naveh (T039, FR-027)")
    return out


def pilot_summary(rows: dict, ids, cpu: dict, digest, *, spent_h, cap_h) -> dict:
    """The pilot's record, CPU, r and the re-price ONLY (no claim, ll, stage or leverage label; PILOT_SEALED): status
    pass (mechanics complete, within the cap), over_cap (complete, past the cap: Naveh), fail (an element failed, ran
    outside the deploy or wrote an incomplete row) or incomplete (rows missing)."""
    mech = pilot_mechanics(rows, ids, digest)
    per = pilot_cpu(rows, ids, cpu)
    rp = reprice(per, cpu, ids, spent_h=spent_h, cap_h=cap_h)
    if mech["errors"] or mech["not_from_deploy"] or mech["incomplete"] or mech["other_code_digest"]:
        status = "fail"
    elif mech["missing"] or rp["repriced_cpu_h"] is None:
        status = "incomplete"
    else:
        status = "over_cap" if rp["over_cap"] else "pass"
    return {"status": status, "code_digest": digest, "cohorts": per, "reprice": rp, "mechanics": mech,
            "sealed": PILOT_SEALED}


def phase_pilot(args):
    """T038 (FR-022, research R10, R12; WEXAC, g3's cell, cap 82; may run before the freeze): research R10's six
    cohorts as ONE wave of `gate_006b.py element g3` (the J configuration, ll(truth)), deployed with their v6 arrays,
    fetched into tests/acceptance/results/gate_006b/g3/ (G3's wave 0), then packed. It records CPU, r and the re-priced
    G3 only (pilot_006b.json): no rule is called on its rows (PILOT_SEALED)."""
    import tempfile
    phase, cell = "pilot", CELL_OF["pilot"]
    head, resume = job_head(args, phase)
    short = head[:7]
    rules = read_rules()
    ids = pilot_ids(rules)
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    data = load_stored()
    absent = [c for c in ids if c not in data["ids"]]
    problems = list(data["problems"]) + ([f"pilot cohorts not in medium pure 85: {absent}"] if absent else [])
    if args.dry_run:
        if problems:
            sys.exit(f"[{phase}] not_applicable: {problems}")
        cpu = j_cpu(data)
        plan = pilot_plan(ids, cpu)
        print_plan(phase, plan, paths, short, cap_h, f" (research R10's pilot, G3's wave 0: J's stored "
                                                     f"{sum(cpu[c] for c in ids) / 3600:.3f} CPU-h; CPU only)")
        sys.exit(0)
    run = start(phase, dev=args.dev)
    budget = Budget(phase, cap_h)
    if problems:
        _stop_not_applicable(run, budget, phase, problems, head)
    cpu = j_cpu(data)
    plan = pilot_plan(ids, cpu)
    local = os.path.join(RESULTS_GATE, cell)
    os.makedirs(local, exist_ok=True)
    digest = code_digest(head)
    try:
        root, entries = library_root("v6"), g3_entries(ids, data, phase=phase, digest=digest, dev=args.dev)
    except (OSError, KeyError, ValueError) as ex:
        _stop_not_applicable(run, budget, phase, [f"library v6: {type(ex).__name__}: {ex}"], head)
    with tempfile.TemporaryDirectory(prefix="sraging006b_pilot_") as tmp:
        probs = deploy_cell(tmp, head, paths, cell=phase, mode="g3", library="v6", library_root=root,
                            cohorts={c: {**entries[c], "expected_cpu_s": plan["expected_s"][c]} for c in ids},
                            arrays=_g3_arrays(root, ids))
        if probs:
            sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
        rp = node_pin_problems()
        if rp:
            _stop_not_applicable(run, budget, phase, rp, head)
        waves = run_waves(phase, plan, head, paths, local, budget, rules, rundir=os.path.join(tmp, "run"),
                          resume=resume)
    rows = A6.read_rows(local, ids, head)
    budget.remote_cpu_s = ledger_spent_h(cell) * 3600.0
    out = pilot_summary(rows, ids, cpu, digest, spent_h=budget.spent_cpu_h, cap_h=cap_h)
    rp, m = out["reprice"], out["mechanics"]
    print(f"[{phase}] {out['status']}: {m['n_rows']} of {m['n_expected']} rows; median r {rp.get('median_r')}, "
          f"leverage share {rp.get('leverage_overhead')}; G3 re-priced {rp.get('repriced_cpu_h')} CPU-h, remaining "
          f"{rp.get('remaining_cpu_h')}, spent {rp['spent_cpu_h']:.2f} of {cap_h}"
          f"{'; ' + rp['stop'] if rp.get('stop') else ''}", flush=True)
    finish(run, {**out, "head": head, "ids": ids, "price_source": f"{STORED_RUNS['J']} cpu_seconds (pins_003g.json)",
                 "plan": plan["waves"], "expected_cpu_h": sum(plan["expected_s"].values()) / 3600.0,
                 "waves": waves["waves"], "stopped": waves["stopped"], "unsubmitted": waves["unsubmitted"],
                 "packed": waves["packed"], "rows_dir": os.path.relpath(local, REPO),
                 "ledger": os.path.relpath(ledger_path(cell), REPO)}, budget)
    if out["status"] != "pass":
        sys.exit(1)


def read_pilot_reprice(path=None, *, dev=False) -> tuple[dict | None, str | None]:
    """(the pilot's re-price, None) from pilot_006b.json, or (None, why): no record, a development record for a
    non-dev G3, a pilot that did not pass its mechanics (pass and over_cap are read; over_cap is Naveh's call, and the
    cap is checked between G3's waves anyway), or no re-price."""
    import json
    path = path or PILOT_RESULT
    rel = os.path.relpath(path, REPO)
    if not os.path.exists(path):
        return None, f"{rel} does not exist: run the pilot first (T039)"
    d = json.load(open(path))
    if not dev and d.get("status_for_acceptance") != "acceptance":
        return None, (f"{rel} is a {d.get('status_for_acceptance')} record: a development pilot never prices G3 "
                      f"(run the pilot, T039, or pass --dev)")
    if not dev and d.get("status") not in ("pass", "over_cap"):
        return None, f"{rel} reads {d.get('status')}: G3 runs on a pilot whose mechanics passed (T039)"
    rp = d.get("reprice") or {}
    if not all(isinstance(rp.get(k), (int, float)) for k in ("repriced_cpu_h", "per_cohort_factor")):
        return None, f"{rel} has no re-price (status {d.get('status')}): run the pilot (T039)"
    return {**rp, "pilot_head": d.get("repo_head"), "pilot_status": d.get("status"),
            "pilot_code_digest": d.get("code_digest")}, None


def local_rows(local, ids) -> dict:
    """{cohort: row} of every fetched G3 row in `local`, at any head."""
    import json
    out = {}
    for c in ids:
        p = os.path.join(local, f"{c}.json")
        if os.path.exists(p):
            out[c] = json.load(open(p))
    return out


def g3_split(rows: dict, ids, head, digest, *, dev) -> dict:
    """Each cohort of the stored set by its row: `current` (a row at this head), `reused` (a row at another head and
    this code digest, the pilot's wave 0; a development row only in a development run), `rerun` (a row at another
    code digest, or a development row in a non-dev run) and `fresh` (no row)."""
    out = {"reused": [], "rerun": [], "current": [], "fresh": []}
    for c in ids:
        r = rows.get(c)
        if r is None:
            out["fresh"].append(c)
        elif r.get("head") == head:
            out["current"].append(c)
        elif r.get("code_digest") == digest and (dev or not r.get("dev")):
            out["reused"].append(c)
        else:
            out["rerun"].append(c)
    return out


def g3_rows(local, ids, head, digest, *, dev) -> dict:
    """The rows G3 scores: this head's and the reused (same code digest)."""
    rows = local_rows(local, ids)
    sp = g3_split(rows, ids, head, digest, dev=dev)
    return {c: rows[c] for c in ids if c in set(sp["current"]) | set(sp["reused"])}


def set_aside(local, cids, rows) -> list:
    """Rows to be re-run (another code digest) moved to `local`/superseded/<cohort>@<head7>.json before their re-run
    overwrites them (their CPU stays in the ledger; nothing is deleted)."""
    sup = os.path.join(local, "superseded")
    out = []
    for c in cids:
        os.makedirs(sup, exist_ok=True)
        dst = os.path.join(sup, f"{c}@{str(rows[c].get('head'))[:7]}.json")
        os.replace(os.path.join(local, f"{c}.json"), dst)
        out.append(os.path.relpath(dst, REPO))
    return out


def g3_plan(ids, cpu: dict, rp: dict) -> dict:
    """G3's waves: `ids` ordered by J's stored CPU, each expected at J's CPU x the pilot's per-cohort factor, each
    wave at most 1/4 of the re-priced cell (`repriced_cpu_h`; a cohort above it goes alone; FR-027)."""
    f = float(rp["per_cohort_factor"])
    limit = float(rp["repriced_cpu_h"]) * 3600.0 / 4.0
    p = {c: float(cpu[c]) for c in ids}
    return {"ids": sorted(ids, key=lambda c: (cpu[c], c)), "prices": p, "factor": f, "limit_s": limit,
            "expected_s": {c: p[c] * f for c in ids}, "waves": pack_waves_n(p, f, limit, max(1, len(ids)))}


def g3_cell(plan, head, paths, local, budget, rules, *, rundir, resume=False) -> dict:
    """G3's waves (`run_waves`, g3's cell, the pilot's spend counted): each wave's `-o` logs packed once its rows are
    fetched (an archive per wave), the last wave's logs and the deploy tree after the final fetch."""
    note = f"sraging 006b g3 {head[:7]}: rows fetched to {os.path.relpath(local, REPO)}"

    def after(k, rec):
        pack([f"{paths['logs']} '*.out'"], f"{note} (wave {k} logs)", mode="files", age_min=0, name=f"logs_w{k}")
    return run_waves("g3", plan, head, paths, local, budget, rules, rundir=rundir, resume=resume, after_wave=after)


def _num(x) -> float:
    return float("nan") if x is None else float(x)


def g3_pair(cid, row: dict, data) -> dict:
    """One G3 paired row in rules_006b's schema (its module docstring): the engine side from the G3 row (status: the
    fit's, "error" for an element that failed; claims shape, lower, upper, point, a missing parameter "none"; the stage
    counts bisect, inner_polish, widen; ll(theta-hat); ll(truth)), the J side from J's pinned record (`_claims`,
    `_stages`, its status, its stored best point's loglik), the truth and cluster from the v6 manifest (`_truth`), the
    null's closed widths (`_null_width`)."""
    rj, spec = data["records"]["J"][cid], data["specs"][cid]
    ok = row.get("status") == "ok"
    got = (row.get("claims") or {}) if ok else {}
    eng = {}
    for p in SR:
        c = got.get(p) or {}
        eng[p] = {"shape": c.get("shape") or "none", "lower": c.get("lower"), "upper": c.get("upper"),
                  "point": c.get("point")}
    st = (row.get("stages") or {}) if ok else {}
    return {"cohort": cid, "cluster_key": spec["cluster_key"],
            "status": {"engine": (row.get("fit_status") or "error") if ok else "error", "J": rj.get("status", "ok")},
            "claims": {"engine": eng, "J": _claims(rj)}, "truth": _truth(spec),
            "ll_hat": _num(row.get("ll_hat")) if ok else float("nan"),
            "ll_truth": _num((row.get("ll_truth") or {}).get("loglik")) if ok else float("nan"),
            "j_best_loglik": _j_best(rj),
            "stages": {"engine": {k: int(st.get(k) or 0) for k in ("bisect", "inner_polish", "widen")},
                       "J": _stages(rj)},
            "null_closed_width_dex": _null_width(data["records"]["null"][cid])}


def g3_verdict(rows: dict, data, rules, ids) -> dict:
    """G3 (FR-022, FR-023): every cohort of the stored set paired (`g3_pair`) and scored with `rules_006b.score_g3`
    under the given (frozen) rules. pass iff the eight rules pass and every row ran from the deploy's own src; fail
    names each failed rule (RULE_ORDER) and any row from elsewhere; a missing row reads `incomplete` and nothing is
    scored (never a score on part of the panel)."""
    import rules_006b as R
    missing = [c for c in ids if c not in rows]
    ok = [c for c in ids if c in rows and rows[c].get("status") == "ok"]
    base = {"n_cohorts": len(ids), "n_rows": len(ids) - len(missing), "missing": missing,
            "errors": [{"cohort_id": c, "error": rows[c].get("error")} for c in ids
                       if c in rows and rows[c].get("status") != "ok"],
            "fit_errors": {c: rows[c].get("fit_status") for c in ok if rows[c].get("fit_status") != "ok"},
            "not_from_deploy": [c for c in ok if rows[c].get("sraging_from_deploy") is not True],
            "n_clusters": len({data["specs"][c]["cluster_key"] for c in ids})}
    if missing:
        return {**base, "status": "incomplete", "score": None, "failed_rules": None, "pairs": [],
                "why": f"{len(missing)} cohort(s) have no row: G3 is never scored on part of the panel"}
    pairs = [g3_pair(c, rows[c], data) for c in ids]
    score = R.score_g3(pairs, rules)
    failed = [k for k in RULE_ORDER if not score[k]["passed"]]
    why = ([f"failed: {', '.join(failed)}"] if failed else []) + (
        [f"rows not run from the deploy's own src: {base['not_from_deploy']}"] if base["not_from_deploy"] else [])
    status = "pass" if score["passed"] and not base["not_from_deploy"] else "fail"
    return {**base, "status": status, "score": score, "failed_rules": failed, "why": "; ".join(why) or None,
            "pairs": pairs}


def _wilson(k, n):
    from sraging.scoring.paired import wilson
    lo, hi = wilson(k, n)
    return [lo, hi]


def _closed_hit(c, t) -> tuple[bool, bool]:
    """(closed with two finite positive ends, the truth inside them)."""
    closed = bool(c.get("shape") == "closed" and _pos(c.get("lower")) and _pos(c.get("upper")))
    return closed, bool(closed and c["lower"] <= t <= c["upper"])


def null_003f(path=None) -> dict | None:
    """003f's null for the leverage rates (panel_003f.json: the median drops' flags, n, Wilson interval, labels, and
    the n <= 10,000 null), or None when the record is absent."""
    import json
    path = path or NULL_003F
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    return {"source": os.path.relpath(path, REPO), "median_drops": d.get("median_drops"),
            "effective_null": (d.get("median_drops") or {}).get("effective_null")}


def g3_report(pairs: list, rows: dict, data, *, tolerance_dex=0.0049) -> dict:
    """FR-024, reported and never gated: absolute closed coverage per parameter with Wilson 95 % intervals for the
    engine, J and the null; beta and kappa ends (same-shape finite ends against J's, as R-E reads eta and epsilon) and
    the walk-node kappa ends; re-centring moves against J's stored best point; the leverage flag and refusal rates
    beside 003f's null; r = fit CPU / J's stored CPU and the CPU totals."""
    import collections
    import math
    import rules_006b as R
    ids = [x["cohort"] for x in pairs]
    cov = {}
    for p in SR:
        cov[p] = {}
        for side in ("engine", "J", "null"):
            k = n = 0
            for x in pairs:
                c = x["claims"][side][p] if side != "null" else _claims(data["records"]["null"][x["cohort"]])[p]
                closed, hit = _closed_hit(c, x["truth"][p])
                n += closed
                k += closed and hit
            cov[p][side] = {"n": n, "hits": k, "rate": k / n if n else None, "wilson95": _wilson(k, n)}
    ends = {}
    for p in ("beta", "kappa"):
        d = [x for _, x in R.end_shifts(pairs, (p,))]
        ends[p] = {"n_ends": len(d), "n_above_tolerance": sum(x > tolerance_dex for x in d),
                   "n_above_0p1_dex": sum(x > 0.1 for x in d), "max_dex": max(d, default=0.0),
                   "tolerance_dex": tolerance_dex,
                   "shapes": {s: dict(collections.Counter(x["claims"][s][p]["shape"] for x in pairs))
                              for s in ("engine", "J")},
                   "shape_changes": sum(x["claims"]["engine"][p]["shape"] != x["claims"]["J"][p]["shape"]
                                        for x in pairs)}
    ke = [rows[c].get("kappa_ends") or {} for c in ids]
    ends["kappa"]["walk_nodes"] = {"n": sum(bool(e) for e in ke),
                                   "box_limited_lo": sum(bool(e.get("box_limited_lo")) for e in ke),
                                   "box_limited_hi": sum(bool(e.get("box_limited_hi")) for e in ke)}
    per = {}
    for x in pairs:
        c, rj, row = x["cohort"], data["records"]["J"][x["cohort"]], rows[x["cohort"]]
        bp, th = (_j_estimate(rj).get("best_point") or {}).get("theta"), row.get("theta_hat") or {}
        jth = _j_estimate(rj).get("theta_hat") or {}

        def dex(a, b):
            return {p: math.log10(a[p] / b[p]) for p in SR if _pos(a.get(p)) and _pos(b.get(p))} or None
        per[c] = {"engine_moved": bool((row.get("recentring") or {}).get("moved")),
                  "engine_gap_before": (row.get("recentring") or {}).get("gap_before"), "j_gap_nats": _j_gap(rj),
                  "ll_hat_minus_j_best": x["ll_hat"] - x["j_best_loglik"],
                  "theta_dex_from_j_best": dex(th, bp) if bp else None, "theta_dex_from_j_theta_hat": dex(th, jth)}
    moved = [c for c in ids if per[c]["engine_moved"]]
    jmov = [c for c in ids if (per[c]["j_gap_nats"] or 0.0) > 0.01]
    recentring = {"engine_moved": moved, "j_gap_above_0p01": jmov, "both": [c for c in moved if c in jmov],
                  "engine_only": [c for c in moved if c not in jmov], "j_only": [c for c in jmov if c not in moved],
                  "per_cohort": per}
    labels = collections.Counter(str((rows[c].get("leverage") or {}).get("label")) for c in ids
                                 if rows[c].get("status") == "ok")
    n = sum(labels.values())
    flags, refusals = labels.get("flag", 0), sum(labels.get(x, 0) for x in LEVERAGE_REFUSALS)
    leverage = {"n": n, "labels": dict(sorted(labels.items())), "flags": flags, "flag_rate": flags / n if n else None,
                "flag_wilson95": _wilson(flags, n), "refusals": refusals,
                "refusal_rate": refusals / n if n else None, "refusal_wilson95": _wilson(refusals, n),
                "refusal_labels": list(LEVERAGE_REFUSALS), "null_003f": null_003f()}
    cpu_per = []
    for c in ids:
        row, jc = rows[c], float(data["records"]["J"][c]["cpu_seconds"])
        fit = row.get("fit_cpu_s")
        cpu_per.append({"cohort": c, "j_cpu_s": jc, "fit_cpu_s": fit, "r": fit / jc if fit else None,
                        "leverage_cpu_s": row.get("leverage_cpu_s"), "element_cpu_s": row.get("element_cpu_s")})
    rs = [x["r"] for x in cpu_per if x["r"] is not None]
    tot = lambda k: sum(float(x[k] or 0.0) for x in cpu_per) / 3600.0  # noqa: E731
    cpu = {"r": {"median": _median(rs), "min": min(rs, default=None), "max": max(rs, default=None), "n": len(rs)},
           "fit_cpu_h": tot("fit_cpu_s"), "leverage_cpu_h": tot("leverage_cpu_s"),
           "element_cpu_h": tot("element_cpu_s"), "j_cpu_h": tot("j_cpu_s"), "per_cohort": cpu_per}
    return {"coverage": cov, "beta_kappa_ends": ends, "recentring": recentring, "leverage": leverage, "cpu": cpu,
            "note": "FR-024: reported, not gated"}


def phase_g3(args):
    """T038 (FR-022-FR-024; WEXAC, cap 82 with the pilot; RULE_GATED: refused non-dev before the freeze): medium pure
    85 less the pilot's rows at this code digest (reused as wave 0; rows at another digest set aside and re-run), in
    waves of at most 1/4 of the pilot's re-priced cell (pilot_006b.json) ordered by J's stored CPU, the cap checked
    between waves with the pilot's spend counted (g3's ledger), `-o` only, each wave's logs packed after its fetch and
    the tree after the last. Then every row is paired with J's pinned record and scored (`g3_verdict`), with FR-024's
    report beside it (`g3_report`): g3_006b.json. pass iff the eight rules pass."""
    import tempfile
    phase = "g3"
    run = None if args.dry_run else start(phase, dev=args.dev)         # refused non-dev before the freeze (T041)
    head, resume = job_head(args, phase)
    short = head[:7]
    rules = read_rules()
    rp, why = read_pilot_reprice(dev=args.dev)
    if rp is None:
        sys.exit(f"[{phase}] REFUSED: {why}")
    data = load_stored()
    if data["problems"]:
        if run is None:
            sys.exit(f"[{phase}] not_applicable: {data['problems']}")
        _stop_not_applicable(run, Budget(phase, cap_for(phase)), phase, data["problems"], head)
    ids, cpu = list(data["ids"]), j_cpu(data)
    local = os.path.join(RESULTS_GATE, phase)
    digest = code_digest(head)
    before = local_rows(local, ids)
    split = g3_split(before, ids, head, digest, dev=args.dev)
    to_run = split["rerun"] + split["current"] + split["fresh"]
    plan = g3_plan(to_run, cpu, rp)
    paths, cap_h = cell_paths(short, phase), cap_for(phase)
    if args.dry_run:
        print(f"[{phase}] reused from the pilot at code digest {digest[:12]}: {split['reused']}; re-run (another "
              f"digest): {split['rerun']}; re-priced cell {rp['repriced_cpu_h']:.1f} CPU-h "
              f"(x{rp['per_cohort_factor']:.3f} of J's CPU), waves of at most {plan['limit_s'] / 3600:.2f} CPU-h")
        print_plan(phase, plan, paths, short, cap_h, " (medium pure 85 less the reused, by J's stored CPU)")
        sys.exit(0)
    budget = Budget(phase, cap_h)
    os.makedirs(local, exist_ok=True)
    aside = set_aside(local, split["rerun"], before)
    need = split["rerun"] + split["fresh"]
    cell = {"waves": [], "stopped": False, "unsubmitted": [], "packed": None}
    if need:                                   # else every row is here (this head's or reused): nothing to submit
        try:
            root, entries = library_root("v6"), g3_entries(to_run, data, phase=phase, digest=digest, dev=args.dev)
        except (OSError, KeyError, ValueError) as ex:
            _stop_not_applicable(run, budget, phase, [f"library v6: {type(ex).__name__}: {ex}"], head)
        with tempfile.TemporaryDirectory(prefix="sraging006b_g3_") as tmp:
            probs = deploy_cell(tmp, head, paths, cell=phase, mode="g3", library="v6", library_root=root,
                                cohorts={c: {**entries[c], "expected_cpu_s": plan["expected_s"][c]} for c in to_run},
                                arrays=_g3_arrays(root, to_run))
            if probs:
                sys.exit(f"[{phase}] REFUSED: WEXAC's copy differs from {short}: {probs[:5]}")
            pins = node_pin_problems()
            if pins:
                _stop_not_applicable(run, budget, phase, pins, head)
            cell = g3_cell(plan, head, paths, local, budget, rules, rundir=os.path.join(tmp, "run"), resume=resume)
    rows = g3_rows(local, ids, head, digest, dev=args.dev)
    budget.remote_cpu_s = ledger_spent_h(CELL_OF[phase]) * 3600.0     # the cell's spend, the pilot's included
    out = g3_verdict(rows, data, rules, ids)
    tol = float(rules["rules"]["R-E"]["tolerance_dex"])
    report = g3_report(out["pairs"], rows, data, tolerance_dex=tol) if out["pairs"] else None
    print(f"[{phase}] {out['status']}: {out['n_rows']} of {out['n_cohorts']} rows ({len(split['reused'])} reused from "
          f"the pilot); {out['why'] or 'all eight rules pass'}", flush=True)
    finish(run, {**out, "report": report, "head": head, "code_digest": digest, "reused": split["reused"],
                 "reused_heads": {c: before[c].get("head") for c in split["reused"]}, "rerun": split["rerun"],
                 "set_aside": aside, "fresh": split["fresh"], "reprice": rp, "plan": plan["waves"],
                 "expected_cpu_h": sum(plan["expected_s"].values()) / 3600.0, "waves": cell["waves"],
                 "stopped": cell["stopped"], "unsubmitted": cell["unsubmitted"], "packed": cell["packed"],
                 "rows_dir": os.path.relpath(local, REPO), "ledger": os.path.relpath(ledger_path(phase), REPO),
                 "rules_frozen": bool(rules.get("frozen")), "naveh_ok": rules.get("naveh_ok")}, budget)
    if out["status"] != "pass":
        sys.exit(1)


# ---------------------------------------------------------------------------------------------- unchanged (T050)
def unchanged_groups() -> dict:
    """The suites `unchanged` runs, each by pytest in its own process (FR-031): the unit and parity suites, every
    earlier spec's results test (006's bounded at 894eb0c by release 0.1.0), never 006b's own (it reads this phase's
    record), and 006b's closure-edit and engine-file checks."""
    import glob
    results = sorted(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(REPO, "tests", "acceptance",
                                                                               "test_results*.py"))
                     if not p.endswith("test_results_006b.py"))
    return {"unit": ["tests/unit"], "parity": ["tests/parity"], "results": results,
            "closure": ["tests/acceptance/test_results_006b.py::test_closure_edits_are_listed",
                        "tests/acceptance/test_results_006b.py::test_the_listed_engine_files_are_the_engine_files_edited"]}


def phase_unchanged(args):
    """T050 (FR-031), in the MAIN checkout: the unit suite, the parity suite, every earlier results test and 006b's
    closure checks, each by pytest in its own process (003e's rule: 0 failures and 0 errors, every skip on its lists),
    and spec 001's claims re-run 40/40 with no closure change since its head and no untouched violation (spec 006's
    `claims_reading`, on claims-001_003.json). unchanged_006b.json; pass iff both."""
    import tempfile
    import acceptance_003e as E
    run = start("unchanged", dev=args.dev)
    budget = Budget("unchanged", cap_for("unchanged"))
    reading = A6.claims_reading()
    groups_def = unchanged_groups()
    with tempfile.TemporaryDirectory(prefix="sraging006b_unchanged_") as tmp:
        rows = run_capped(budget, list(groups_def),
                          lambda g: {"group": g, **A4.unchanged_group(g, groups_def[g], tmp)})
    groups = {r.pop("group"): r for r in rows}
    groups_ok, unlisted = E.unchanged_verdict(groups) if len(groups) == len(groups_def) else (False, [])
    for g in groups.values():
        g.pop("cases", None)
    status = "pass" if groups_ok and reading["ok"] else "fail"
    print(f"[unchanged] groups ok {groups_ok}; claims re-run {reading['checks_40_of_40']} at "
          f"{reading['claims_head'][:7]}, closure changed since {reading['closure_changed_since']}", flush=True)
    finish(run, {"status": status, "groups": groups, "groups_ok": groups_ok, "skips_unlisted": unlisted,
                 "claims": reading}, budget)


PHASE_FUNCS = {p: _todo(p) for p in PHASES}
PHASE_FUNCS["census"] = phase_census
PHASE_FUNCS["pilot"] = phase_pilot
PHASE_FUNCS["g3"] = phase_g3
PHASE_FUNCS["ids"] = phase_ids
PHASE_FUNCS["shim"] = phase_shim
PHASE_FUNCS["g1"] = phase_g1
PHASE_FUNCS["stored"] = phase_stored
PHASE_FUNCS["pc1"] = phase_pc1
PHASE_FUNCS["pc2"] = phase_pc2
PHASE_FUNCS["g2a"] = phase_g2a
PHASE_FUNCS["g2b"] = phase_g2b
PHASE_FUNCS["unchanged"] = phase_unchanged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--dev", action="store_true", help="development run (a pilot): never counts")
    ap.add_argument("--dry-run", action="store_true", help="the WEXAC phases: print the exact commands; contact nothing")
    ap.add_argument("--resume", metavar="JOBID", help="a WEXAC phase: collect this already-submitted LSF job and the "
                                                      "cell's other rows at --job-head, counting any uncounted job; "
                                                      "never submits")
    ap.add_argument("--job-head", metavar="SHA", help="--resume: the commit the job was submitted from (not HEAD: "
                                                      "--dev only)")
    ap.add_argument("--rerun", action="store_true", help="g1 only: FR-018's re-run at the close, as the cell g1-rerun "
                                                         "(cap 20; its own ledger, rows and g1_rerun_006b.json)")
    args = ap.parse_args(argv)
    if args.rerun and args.phase != "g1":
        ap.error("--rerun is g1's (FR-018's conditional re-run)")
    if (args.dry_run or args.resume) and WHERE[args.phase] != "wexac":
        ap.error("--dry-run and --resume are the WEXAC phases'")
    if bool(args.resume) != bool(args.job_head):
        ap.error("--resume and --job-head go together")
    PHASE_FUNCS[args.phase](args)


if __name__ == "__main__":
    main()
