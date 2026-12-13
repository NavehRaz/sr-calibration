"""Spec 006b's committed results (tests/acceptance/results/*_006b.json; contracts/acceptance.md; tasks T001, T048).

- **Bounded at 006b's merge (FR-001 of spec 007, T001):** staleness and the closure edits read the repository at
  CLOSED_AT (c6f9ed9, PR #15), not HEAD, as test_results_006.py reads 894eb0c: later commits (spec 007) must not stale,
  or fail, what 006b measured.
- **The closure edits are listed (C16, T001):** spec 006b changes spec 001's claims closure by design (the registry,
  the engine's grid policy and messages, and release 0.1.0's adapter, merged from main). Every closure file that
  differs from 006's merge is a key of CLOSURE_EDITS_006B with the task that edits it; any other closure change fails.
  Spec 001's claims re-run at the close (T049) then stands for them.
- **The engine files are listed (T001, T011, T018):** every engine file changed since 006's merge is in spec 003's
  SPEC_ENGINE_CHANGES["006b"], so `unchanged` records it as spec-exempt and owes the claims re-run.
- **The records are pinned (research R10, T001):** every stored file 006b reads -- the v6 manifest, J's, v0.3.3's and
  the null's run manifests and their records for the 688 main+bign pure cohorts, and those cohorts' arrays -- matches
  tests/acceptance/pins_003g.json (the arrays through the pinned manifest's own checksums), with no new pins. Without
  the tester's data the check is not_applicable, never a pass.
"""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

import acceptance_003 as A3
from conftest import not_applicable
from test_results_006 import cohort_digest
from window_003g import file_sha, store_path

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLOSED_AT_006 = "894eb0c"                          # 006's merge (PR #12): 006b's base
CLOSED_AT = "c6f9ed9"                              # 006b's merge (PR #15): staleness and the closure edits read here
PINS = os.path.join(REPO, "tests", "acceptance", "pins_003g.json")


def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True)


# ======================================================================================= the closure edits (T001)
#: spec 001's claims-closure files spec 006b may change, each with its task (tasks.md); nothing else may change
CLOSURE_EDITS_006B = {
    "src/sraging/adapters/srbench.py": "release 0.1.0 (269e01b, PR #13, merged from main)",
    "src/sraging/registry.py": "T043",
    "src/sraging/engine/grid.py": "T018",
    "src/sraging/engine/evaluator.py": "T011",
    "tools/oracle_v033.py": "T049 (Naveh 2026-11-23: macOS 26.7.3 accepted by check, ACCEPTED_HOSTS); release 0.1.1's "
                            "SRAGING_CODE5 default (merged from main, 89d1ac0)",
}


def closure_edits(base=CLOSED_AT_006, rev=CLOSED_AT) -> list:
    """The files of spec 001's claims closure (walked on the working tree) that differ between `base` and `rev`."""
    return git("diff", "--name-only", base, rev, "--", *A3.import_closure()).stdout.split()


def unlisted(changed) -> list:
    return [f for f in changed if f not in CLOSURE_EDITS_006B]


def test_the_base_is_006s_merge():
    """CLOSED_AT_006 is PR #12's merge commit, on this branch's history."""
    assert git("log", "-1", "--format=%s", CLOSED_AT_006).stdout.startswith("Merge pull request #12 ")
    assert git("merge-base", "--is-ancestor", CLOSED_AT_006, "HEAD").returncode == 0


def test_the_bound_is_006bs_merge():
    """CLOSED_AT is PR #15's merge commit, on this branch's history (spec 007's T001)."""
    assert git("log", "-1", "--format=%s", CLOSED_AT).stdout.startswith("Merge pull request #15 ")
    assert git("merge-base", "--is-ancestor", CLOSED_AT, "HEAD").returncode == 0


def test_closure_edits_are_listed():
    """C16: every closure change since 006's merge is on CLOSURE_EDITS_006B. Planted twin: an unlisted closure file
    (cohort.py, which 006b does not edit) is named."""
    assert unlisted(closure_edits()) == [], unlisted(closure_edits())
    assert "src/sraging/cohort.py" in A3.import_closure()
    assert unlisted(["src/sraging/cohort.py", "src/sraging/registry.py"]) == ["src/sraging/cohort.py"]


def test_the_listed_engine_files_are_the_engine_files_edited():
    """Every engine file changed since 006's merge is named in spec 003's SPEC_ENGINE_CHANGES["006b"] (T011, T018), so
    spec 003's unchanged records it as spec-exempt and owes the claims re-run, never a silent pass."""
    edited = [f for f in closure_edits() if f.startswith(A3.ENGINE_PREFIX)]
    named = {f for f, _task in A3.SPEC_ENGINE_CHANGES.get("006b", ())}
    assert set(edited) <= named, sorted(set(edited) - named)


# ============================================================================================ the records (T001)
#: the pinned runs 006b reads: J (G3's comparator, G2's census points), v0.3.3 (R-E's real defect, T037) and the null
RUNS = {"J": "jax2-v6-full-bign", "v033": "jax033-v6-full-bign", "null": "null_prior-v6-full-bign"}
PURE_GROUPS = ("main", "bign")                     # the 688 pure cohorts of the census and G3's medium 85 (R10)


def _tester_root() -> str:
    from sraging.adapters.srbench import DEFAULT_TESTER
    return os.environ.get("SRAGING_TESTER_ROOT", DEFAULT_TESTER)


def pure_arm(manifest) -> list:
    return sorted(s["cohort_id"] for s in manifest["specs"] if s["arm"] == "pure" and s["group"] in PURE_GROUPS)


def records_problems(pins: dict, root: str, digest=None) -> list:
    """Every way the files 006b reads differ from their pins: the v6 manifest and the three run manifests by sha256;
    each pure cohort's record in each run by its pinned key and sha256; each pure cohort's arrays by the pinned
    manifest's checksum. [] when all match."""
    out = []
    lib = pins["libraries"]["v6"]
    man_path = os.path.join(root, lib["path"])
    if file_sha(man_path) != lib["sha256"]:
        return [f"{lib['path']}: sha256 differs from its pin"]
    manifest = json.load(open(man_path))
    ids = pure_arm(manifest)
    store = os.path.join(root, "data", "store")
    for run in RUNS.values():
        ent = pins["runs"][run]
        rp = os.path.join(root, ent["path"])
        if file_sha(rp) != ent["sha256"]:
            out.append(f"{ent['path']}: sha256 differs from its pin")
            continue
        keys = json.load(open(rp))["keys"]
        recs = pins["records"][run]
        for cid in ids:
            pin = recs.get(cid)
            if pin is None or keys.get(cid) != pin["key"]:
                out.append(f"{run}/{cid}: no pinned record, or the manifest's key is not the pinned one")
            elif file_sha(store_path(store, pin["key"])) != pin["sha256"]:
                out.append(f"{run}/{cid}: the record's sha256 differs from its pin")
    if digest is not None:
        for cid in ids:
            with np.load(os.path.join(root, lib["path"].rsplit("/", 1)[0], "cohorts", f"{cid}.npz")) as z:
                got = digest(np.asarray(z["ages"], dtype=float), np.asarray(z["events"], dtype=int))
            if got != manifest["checksums"].get(cid):
                out.append(f"{cid}: the cohort's arrays differ from the pinned manifest's checksum")
    return out


@pytest.fixture(scope="module")
def pinned():
    root = _tester_root()
    pins = json.load(open(PINS))
    missing = [p for p in [pins["libraries"]["v6"]["path"], *(pins["runs"][r]["path"] for r in RUNS.values())]
               if not os.path.exists(os.path.join(root, p))]
    if missing:
        not_applicable(f"the tester's data is not here ({root}): {missing}")
    return pins, root


def test_records_match_pins(pinned):
    """R10: the 688 main+bign pure cohorts (166 clusters) -- their records in J's, v0.3.3's and the null's pinned runs,
    and their arrays -- are the pinned bytes; no new pins."""
    pins, root = pinned
    manifest = json.load(open(os.path.join(root, pins["libraries"]["v6"]["path"])))
    ids = pure_arm(manifest)
    assert len(ids) == 688 and len({s["cluster_key"] for s in manifest["specs"] if s["cohort_id"] in ids}) == 166
    assert records_problems(pins, root, cohort_digest()) == []


def test_a_changed_pin_is_named(pinned):
    """Planted: one record's pin altered, the run manifest's pin altered, and a digest that matches nothing, are each
    named (the last on all 688 cohorts)."""
    pins, root = pinned
    cid = pure_arm(json.load(open(os.path.join(root, pins["libraries"]["v6"]["path"]))))[0]
    assert len(records_problems(pins, root, lambda ages, events: "planted")) == 688
    bad = json.loads(json.dumps(pins))
    bad["records"][RUNS["v033"]][cid]["sha256"] = "0" * 64
    assert records_problems(bad, root) == [f"{RUNS['v033']}/{cid}: the record's sha256 differs from its pin"]
    bad["runs"][RUNS["null"]]["sha256"] = "0" * 64
    assert f"{pins['runs'][RUNS['null']]['path']}: sha256 differs from its pin" in records_problems(bad, root)


# ================================================================================ the committed results (T048)
import ast  # noqa: E402
import glob  # noqa: E402
import tomllib  # noqa: E402

import acceptance_006 as A6  # noqa: E402
import acceptance_006b as B  # noqa: E402

BOUND = CLOSED_AT                                  # 006b is closed: staleness reads its merge, not HEAD
FREEZE = "0dbca2f"                                 # rules_006b.toml frozen = true with naveh_ok (T041)
#: each phase's literal status in its committed JSON
EXPECTED = {p: "pass" for p in ("census", "ids", "shim", "g1", "pc1", "pc2", "g2a", "g2b", "stored", "pilot", "g3",
                                 "g1-rerun", "unchanged")}
#: the cells that are not phases (acceptance_006b.EXTRA_CAPS) with a record: G1's re-run at the close (T049, FR-018)
EXTRA_RECORDS = ("g1-rerun",)
#: phases whose result lands later, with the task that writes it
PENDING = {}
#: the pilot and g3 are one cap cell (CELL_OF): the pilot's rows are g3's wave 0
CELL_ROWS = {"pilot": "g3"}
#: the collector's own Mac CPU (scoring, ssh and rsync), counted by the cap on top of the ledger: at most 9.5 CPU-s
#: measured on 006b's cells; 006's bound
COLLECTOR_CPU_H = 0.05


def name(phase):
    return f"tests/acceptance/results/{phase.replace('-', '_')}_006b.json"


def load(phase) -> dict:
    return json.load(open(os.path.join(REPO, name(phase))))


def ran_at(phase) -> str:
    """The commit whose code computed the result: a WEXAC cell's job head, else the run's HEAD. G3's rows ran at two
    job heads with one code digest (`acceptance_006b.code_digest`: src/, gate_006b.py and gate_006.py); its record's
    `head` is the commit that scored them, at that digest."""
    d = load(phase)
    return d.get("head") or d["repo_head"]


def ancestor(a, b) -> bool:
    return git("merge-base", "--is-ancestor", a, b).returncode == 0


def toml_at(rev, path):
    r = git("show", f"{rev}:{path}")
    return tomllib.loads(r.stdout) if r.returncode == 0 else None


def committed_with(phase) -> str:
    """The commit that last wrote the phase's record (its ledger as of then is the one the record counted)."""
    return git("log", "-1", "--format=%H", "--", name(phase)).stdout.strip()


def test_every_phase_is_expected_or_pending():
    assert set(EXPECTED) | set(PENDING) == set(B.PHASES) | set(EXTRA_RECORDS) and not set(EXPECTED) & set(PENDING)


@pytest.mark.parametrize("phase", sorted(EXPECTED))
def test_each_phase_has_a_committed_result_from_a_clean_acceptance_run(phase):
    """Tracked, from a clean tree that did not change during the run, an acceptance run with its expected status. The
    rule-gated phases (stored, g3) ran at or after the freeze on the frozen rules; G1, G2, the controls and the pilot
    ran under rules committed before their own runs (spec 006b, Pre-registered rules), which their manifests pin."""
    assert git("ls-files", "--error-unmatch", name(phase)).returncode == 0, phase
    d = load(phase)
    assert not d["tree_dirty"] and not d["tree_changed_during_run"] and not d["manifests_uncommitted"], phase
    assert d["status_for_acceptance"] == "acceptance" and d["status"] == EXPECTED[phase], (phase, d["status"])
    assert ancestor(d["repo_head"], BOUND) and ancestor(ran_at(phase), d["repo_head"]), phase
    rules_rev = d["manifests"][B.RULES_REL]
    assert ancestor(rules_rev, d["repo_head"]), phase
    if phase in B.RULE_GATED:
        assert ancestor(FREEZE, ran_at(phase)) and toml_at(rules_rev, B.RULES_REL)["frozen"] is True, phase
    else:
        assert toml_at(rules_rev, B.RULES_REL) is not None, phase


def test_the_freeze_is_the_commit_that_set_navehs_ok():
    before, after = toml_at(f"{FREEZE}^", B.RULES_REL), toml_at(FREEZE, B.RULES_REL)
    assert before["frozen"] is False and not before.get("naveh_ok")
    assert after["frozen"] is True and after.get("naveh_ok")


@pytest.mark.parametrize("phase", sorted(EXPECTED))
def test_each_result_records_its_cap_and_stayed_under_it(phase):
    """FR-027: the cap is the phase's (the pilot's is g3's cell), as rules_006b.toml [caps] repeats it; the CPU stayed
    under it and the record is never `capped`."""
    d = load(phase)
    cap = d["cap"]
    assert cap["cap_cpu_h"] == B.cap_for(phase) == toml_at(BOUND, B.RULES_REL)["caps"][phase], phase
    assert cap["where"] == B.where_of(phase), phase
    assert cap["cpu_spent_h"] < cap["cap_cpu_h"] and cap["capped"] is False, (phase, cap)


@pytest.mark.parametrize("phase", sorted(p for p in EXPECTED if B.where_of(p) == "wexac"))
def test_each_cells_rows_and_its_ledger(phase):
    """Every committed row of a WEXAC cell ran at the record's job head (G3's at its code digest, at the heads the
    record names); the record's waves are the tail of the cell's ledger as committed with it (a resumed collection
    submits none), and its spend is that ledger's CPU plus at most the collector's own."""
    d = load(phase)
    cell = B.CELL_OF.get(phase, phase)
    rows = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(B.RESULTS_GATE,
                                                                                       CELL_ROWS.get(phase, phase),
                                                                                       "*.json"))}
    if phase == "pilot":
        assert all(rows[c]["head"] == d["head"] and rows[c]["code_digest"] == d["code_digest"] for c in d["ids"])
    elif phase == "g3":
        assert len(rows) == d["n_rows"] == d["n_cohorts"] and set(d["reused"]) == set(rows)
        assert {r["code_digest"] for r in rows.values()} == {d["code_digest"]}
        assert {c: r["head"] for c, r in rows.items()} == d["reused_heads"]
        assert d["code_digest"] == load("pilot")["code_digest"]
    else:
        assert {r["head"] for r in rows.values()} == {d["head"]}, phase
        assert len(rows) == d.get("n_rows", d.get("n_pairs", 1)), phase
    led = json.loads(git("show", f"{committed_with(phase)}:{os.path.relpath(B.ledger_path(cell), REPO)}").stdout)
    jobs, mine = [str(w["job_id"]) for w in led["waves"]], [str(w["job_id"]) for w in d["waves"]]
    assert mine == jobs[len(jobs) - len(mine):], (phase, mine, jobs)
    assert mine or d.get("reused") or phase == "g3", phase
    counted = sum(w["element_cpu_s"] for w in led["waves"]) / 3600.0
    assert counted <= d["cap"]["cpu_spent_h"] <= counted + COLLECTOR_CPU_H, (phase, d["cap"], counted)


def test_g1_is_recounted_from_its_rows():
    """G1's verdict from its 40 committed rows (each row both arms, side by side in one process): 40 of 40 equal."""
    d = load("g1")
    ids = B.g1_ids()
    rows = A6.read_rows(os.path.join(B.RESULTS_GATE, "g1"), ids, d["head"])
    got = json.loads(json.dumps(B.g1_verdict(rows, ids, B.mac_fit_cpu())))
    for k in ("status", "n_cohorts", "n_rows", "n_equal", "unequal", "errors", "missing", "identity_view_equal"):
        assert got[k] == d[k], k
    assert (d["status"], d["n_equal"], d["n_cohorts"]) == ("pass", 40, 40)


def test_g3s_rules_are_recomputed_from_its_rows():
    """The eight rules, the status and the pairs, recomputed here by tools/rules_006b.py (through `g3_verdict`) from
    the 85 committed rows and J's pinned records under the frozen rules the record names, equal the record."""
    d = load("g3")
    data = B.load_stored()
    if data["problems"]:
        not_applicable(f"J's stored records are not here: {data['problems'][:3]}")
    rules = toml_at(d["manifests"][B.RULES_REL], B.RULES_REL)
    assert rules["frozen"] is True
    ids = list(data["ids"])
    rows = B.g3_rows(os.path.join(B.RESULTS_GATE, "g3"), ids, d["head"], d["code_digest"], dev=False)
    got = json.loads(json.dumps(B.g3_verdict(rows, data, rules, ids)))
    for k in ("status", "score", "failed_rules", "why", "n_rows", "n_cohorts", "pairs"):
        assert got[k] == d[k], k
    assert d["score"]["passed"] is True and d["failed_rules"] == []


# ------------------------------------------------------------------------------------------------------ staleness
# 005's rule (test_results_005.py:117-317, as test_results_006.py copies it), read at BOUND: a result is stale when
# something it depends on changed since the commit that computed it, unless the change is REVIEWED: in tools/, a
# module-level name reachable from its phase's entries; in src/, any file of the import closure of the sraging
# modules that code uses (both as syntax, docstrings and comments removed); the rules sections it reads.
#: commits checked not to change what an earlier result measured: sha -> (the files it may touch, reason). T048,
#: each read as a diff of the names it changed (2026-11-23).
_IDENTITY_PATH = ("the joint path (T027 fixes), after G1, PC1 and the shim (d929700). Every change to a name the "
                  "identity map runs is gated so that the identity path keeps V's code on the same floats: _triggers, "
                  "_kappa_corner_starts and basin_refit branch on `fr.roles is None` (the identity map's frame has no "
                  "roles) and keep the old body there; _walk_side and _polish_edges take `scale`, 1 on the identity map, "
                  "where the deviance and the rejection budget are V's; _profile_ll_core is the old _profile_ll_at "
                  "verbatim, which _profile_ll_at calls unless the map has roles; fit's profile_stage and refit pass "
                  "`z_hat`, read only on a joint map; _walk_side's `stats` only records. The identity path's slow byte "
                  "tests pass, and G1 re-runs at the close (T049, FR-018)")
REVIEWED = {
    "4e013a7": (("src/sraging/inference/walker.py", "src/sraging/inference/stages.py"), _IDENTITY_PATH),
    "524b065": (("src/sraging/inference/walker.py", "src/sraging/inference/stages.py"), _IDENTITY_PATH),
    "b245d55": (("src/sraging/registry.py", "src/sraging/calibrators/profile_engine.py"),
                "T043, after G3: the registry lists profile_engine, whose module registers its SPEC when imported "
                "(register() removed). One more name; every other calibrator's spec and fit are unchanged, the import "
                "has no side effect beyond the registration, and profile_engine.fit and fit_v033 are untouched"),
    "a15e6c3": (("src/sraging/inference/walker.py", "src/sraging/calibrators/profile_engine.py"),
                "T044, after G3: walker._refuse loses a branch no caller reaches (fit and mle_stage send any other map "
                "away first; the order check's dropped clause was always False there); profile_engine passes "
                "LEVERAGE_CAVEAT = None, leverage_warnings' default, and rewords NO_COMBINATIONS, a message no gate "
                "reads. Docstrings otherwise"),
}
_COLLECTOR = ("the Mac-side collector and the WEXAC bookkeeping, not the element's rows or the scoring: the rows are "
              "WEXAC's at the job head and the spend is the ledger's (test_each_cells_rows_and_its_ledger)")
_G3_ELEMENT = ("822be50 adds G3's element mode (g3_row and its helpers, new names) and its entries in the dispatch "
               "tables; a4bef92 adds PC2's mode the same way. Each earlier mode maps to the same row function, "
               "unchanged; _said gains a print line per new mode")
#: tools/ names changed after a result, each checked: "tools/<file>.py:<name>" -> ((shas), reason)
REVIEWED_FUNCTIONS = {
    **{f"tools/acceptance_006.py:{n}": (("9e89227",), "LSF's history read from every event log (bhist -n 0), "
                                                      "T042: " + _COLLECTOR) for n in ("BHIST", "lsf_cpu", "poll_array")},
    "tools/acceptance_006b.py:CAPS": (("a4bef92", "7726566"),
                                      "other phases' caps (ids 1.5, pc2 6, stored 0.4); each record's own cap is the "
                                      "table's (test_each_result_records_its_cap_and_stayed_under_it)"),
    "tools/acceptance_006b.py:EXTRA_CAPS": (("7726566",), "the G1 re-run's cap 9.6 (Naveh 2026-11-22), not a phase"),
    "tools/acceptance_006b.py:PRICE": (("a4bef92",), "printed estimates only"),
    "tools/acceptance_006b.py:WHERE": (("a4bef92",), "PC2 moved to WEXAC before its run; each record's `where` is the "
                                                     "table's (the cap test)"),
    "tools/acceptance_006b.py:pack": (("822be50",), "per-wave log archive names: " + _COLLECTOR),
    "tools/acceptance_006b.py:pack_command": (("a4bef92",), "the logs archive named 'logs': " + _COLLECTOR),
    "tools/acceptance_006b.py:run_waves": (("822be50",), "G3's per-wave pack hook and the cell's ledger (CELL_OF: the "
                                                         "pilot's waves in g3's); cell == phase for every other "
                                                         "phase: " + _COLLECTOR),
    **{f"tools/gate_006b.py:{n}": (("a4bef92", "822be50"), _G3_ELEMENT) for n in ("MODES", "ROW_FUNCS", "_said")},
    "tools/gate_006b.py:pc2_row": (("a4bef92",), "PC2's element mode, before PC2's own run: " + _G3_ELEMENT),
    **{f"tools/gate_006b.py:{n}": (("822be50",), _G3_ELEMENT)
       for n in ("G3_CLAIM_KEYS", "_g3_claims", "_g3_leverage", "_g3_stages", "g3_row", "_jsonable", "_plain",
                 "ll_at_truth", "truth_theta")},
}
REVIEWED_FUNCTIONS.update({f"tools/oracle_v033.py:{n}": (("5a0e76c",), (
    "Naveh 2026-11-23 (T049): the oracle's host check also accepts macOS 26.7.3 (ACCEPTED_HOSTS, by check). It only "
    "widens which hosts pass: on the snapshot's host, where census and shim ran (26.5.2), preflight returns what it "
    "did; the WEXAC cells check the node with oracle_pin_problems (packages and Python), never the host. The records "
    "are unchanged")) for n in ("ACCEPTED_HOSTS", "host_problems", "preflight")})
REVIEWED_FUNCTIONS.update({f"tools/acceptance_006b.py:{n}": (("7752cc6",), (
    "T049: `g1 --rerun`, FR-018's re-run as its own cell (g1-rerun). For every existing phase nothing changes: "
    "where_of and price_of read WHERE and PRICE as before; start and finish call them; the spec's WEXAC spend adds the "
    "g1-rerun cell's ledger, empty before the re-run, and only decides whether a later wave may start; main's --rerun is "
    "g1's and opt-in; phase_g1 without it is G1 as it ran; _g1_head is new (the re-run's provenance)"))
    for n in ("EXTRA_PRICE", "EXTRA_WHERE", "_g1_head", "finish", "main", "phase_g1", "price_of", "spec_spent_wexac_h",
              "start", "where_of")})
for _n in ("EXTRA_CAPS", "EXTRA_PRICE", "main"):                  # f790d71 (Naveh 2026-11-25): the g1-rerun cell's cap 20
    _k = f"tools/acceptance_006b.py:{_n}"
    REVIEWED_FUNCTIONS[_k] = (REVIEWED_FUNCTIONS[_k][0] + ("f790d71",),
                              REVIEWED_FUNCTIONS[_k][1] + "; f790d71: the g1-rerun cell's cap (9.6 -> 20), its price "
                              "string and the --rerun help text, read by no existing phase")
_CODE5 = ("release 0.1.1 (Naveh 2026-11-25; PR #14 merged from main, 89d1ac0): the default path of a lab checkout reads "
          "SRAGING_CODE5. With it set to the lab folder it is the path every record ran with "
          "(test_release_011s_defaults_resolve_to_the_paths_the_records_ran_with), and v0.1.1 ran the same 2,496 tests "
          "as v0.1.0, 532 skipped, on this Mac. No numerics, no row, no score")
REVIEWED_FUNCTIONS.update({"tools/oracle_jax2.py:J2": (("b08da16",), _CODE5),
                           "tools/oracle_v033.py:CODE5": (("b08da16", "89d1ac0"), _CODE5),
                           "tools/oracle_v033.py:TESTER": (("b08da16", "89d1ac0"), _CODE5)})
#: rules sections changed after a result, each checked: (phase or "*", section) -> ((shas), reason)
_G2_PRECONDITION = ("7726566 adds `population = \"pure synthetic\"` (Naveh, T041: G2a's equal case is the 33 pure "
                    "synthetic cohorts, stale included). G3's precondition is read under it at the freeze by stored "
                    "(stored_006b.json: 2/132, upper 0.042) from G2a's committed rows. The G2 records' own "
                    "`precondition` block is the earlier reading on the attributable cohorts, kept as their record; "
                    "nothing gates on it")
_G2_RULES = ("7726566 and 0dbca2f change G3's gate lines (R-C, R-W and R-E's parameters, R-E's beta line, R-S's "
             "fraction, the equal-case and real-defect texts). G2 reads R-E's tolerance_dex and its optional "
             "bootstrap overrides, unchanged (test_g2_reads_r_e_lines_that_did_not_change)")
REVIEWED_SECTIONS = {("g2a", "precondition"): (("7726566",), _G2_PRECONDITION),
                     ("g2b", "precondition"): (("7726566",), _G2_PRECONDITION),
                     ("g2a", "rules"): (("7726566", "0dbca2f"), _G2_RULES),
                     ("g2b", "rules"): (("7726566", "0dbca2f"), _G2_RULES)}
_GATE_ELEMENT = (("tools/gate_006b.py", "element_main"),)
#: each phase's entry functions: the driver's, and on WEXAC the array element (tools/gate_006b.py element)
ENTRIES = {p: (("tools/acceptance_006b.py", B.PHASE_FUNCS[p].__name__),)
              + (_GATE_ELEMENT if B.where_of(p) == "wexac" else ()) for p in EXPECTED if p in B.PHASES}
ENTRIES["g1-rerun"] = ENTRIES["g1"]                                 # `g1 --rerun`: the same entry and element
#: the rules_006b.toml sections each phase's reachable code reads (derived from the literal subscripts of the names
#: `reach_code` finds, T048), with `frozen` for the rule-gated phases (`start`)
FREEZE_READS = {"census": ("g2",), "ids": (), "shim": (), "g1": ("budget",), "pc1": ("budget", "panel"),
                "pc2": ("budget",), "g2a": ("budget", "precondition", "rules"),
                "g2b": ("budget", "precondition", "rules"), "stored": ("frozen", "precondition", "rules"),
                "pilot": ("budget", "panel"), "g3": ("budget", "frozen", "naveh_ok", "rules"), "g1-rerun": ("budget",),
                "unchanged": ()}


def _exists_at(rev, path) -> bool:
    return git("cat-file", "-e", f"{rev}:{path}").returncode == 0


def _module_file_at(rev, mod):
    if mod == "sraging" or mod.startswith("sraging."):
        base = "/".join(["src", *mod.split(".")])
        return next((p for p in (base + ".py", base + "/__init__.py") if _exists_at(rev, p)), None)
    p = f"tools/{mod}.py"
    return p if "." not in mod and _exists_at(rev, p) else None


def _walk_at(rev, roots, follow) -> list:
    seen, todo = {}, [r for r in roots if follow(r)]
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        f = seen[mod] = _module_file_at(rev, mod)
        if f is None:
            continue
        parts = mod.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts)) if parts[0] == "sraging"]
        pkg = parts if f.endswith("__init__.py") else parts[:-1]
        for node in ast.walk(ast.parse(git("show", f"{rev}:{f}").stdout, f)):
            if isinstance(node, ast.Import):
                todo += [a.name for a in node.names if follow(a.name)]
            elif isinstance(node, ast.ImportFrom):
                base = (pkg[:len(pkg) - node.level + 1] if node.level else []) + (node.module.split(".")
                                                                                  if node.module else [])
                todo += [m for m in [".".join(base)] + [".".join(base + [a.name]) for a in node.names] if follow(m)]
    return sorted(f for f in seen.values() if f is not None)


def _aliases(nodes) -> dict:
    out = {}
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Import):
                for a in n.names:
                    out[a.asname or a.name.split(".")[0]] = ("mod", a.name if a.asname else a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                for a in n.names:
                    out[a.asname or a.name] = ("from", n.module, a.name)
    return out


def _top(rev, path) -> tuple:
    r = git("show", f"{rev}:{path}")
    tree = ast.parse(r.stdout) if r.returncode == 0 else ast.Module(body=[], type_ignores=[])
    top, alias = {}, {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        top.setdefault(n.id, node)
        else:
            alias.update(_aliases([node]))
    return top, alias


def _defs(rev, path) -> dict:
    return {k: A3.without_docstrings(ast.unparse(v)) for k, v in _top(rev, path)[0].items()}


def _tool(mod):
    return f"tools/{mod}.py" if "." not in mod and os.path.exists(os.path.join(REPO, "tools", f"{mod}.py")) else None


def _sraging(mod):
    return mod == "sraging" or mod.startswith("sraging.")


def reach_code(phase) -> tuple:
    """(the (tools file, module-level name) pairs reachable from the phase's entries at BOUND, the sraging modules they
    use): 004's rule, a static over-approximation (test_results_006.py's)."""
    todo = list(ENTRIES[phase])
    seen, src, info = set(), set(), {}
    while todo:
        path, nm = todo.pop()
        if (path, nm) in seen:
            continue
        seen.add((path, nm))
        top, mod_alias = info.setdefault(path, _top(BOUND, path))
        node = top.get(nm)
        if node is None:
            continue
        alias = {**mod_alias, **_aliases([node])}
        for n in ast.walk(node):
            hit = None
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
                hit = (alias[n.value.id], n.attr)
            elif isinstance(n, ast.Name) and n.id in top:
                todo.append((path, n.id))
            elif isinstance(n, ast.Name) and n.id in alias:
                hit = (alias[n.id], None)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in top:
                todo.append((path, n.value))
            if hit:
                kind, attr = hit
                m, nm2 = (kind[1], attr) if kind[0] == "mod" else (kind[1], kind[2])
                if nm2 is not None and _tool(m):
                    todo.append((_tool(m), nm2))
                elif _sraging(m):
                    src.update({m} | ({f"{m}.{nm2}"} if nm2 else set()))
    return seen, src


def src_closure(mods, rev=BOUND) -> list:
    return _walk_at(rev, sorted(mods), _sraging)


def _file_syntax(rev, path):
    r = git("show", f"{rev}:{path}")
    return None if r.returncode != 0 else (A3.without_docstrings(r.stdout) if path.endswith(".py") else r.stdout)


def _commits(base, path) -> list:
    return git("rev-list", "--reverse", f"{base}..{BOUND}", "--", path).stdout.split()


def name_changes(path, nm, base) -> list:
    return [s[:7] for s in _commits(base, path) if _defs(f"{s}^", path).get(nm) != _defs(s, path).get(nm)]


def file_changes(path, base) -> list:
    return [s[:7] for s in _commits(base, path) if _file_syntax(f"{s}^", path) != _file_syntax(s, path)]


def section(doc, dotted):
    for part in dotted.split("."):
        if not isinstance(doc, dict) or part not in doc:
            return None
        doc = doc[part]
    return doc


def section_changes(sec, base) -> list:
    return [s[:7] for s in _commits(base, B.RULES_REL)
            if section(toml_at(f"{s}^", B.RULES_REL), sec) != section(toml_at(s, B.RULES_REL), sec)]


def stale_items(phase) -> list:
    """What `phase`'s result depends on and that changed between the commit that computed it and BOUND, unreviewed:
    (file, the reachable name, or a rules section, or None for a whole src/ file, the commits)."""
    base, out = ran_at(phase), []
    names, mods = reach_code(phase)
    for path, nm in sorted(names):
        if _defs(base, path).get(nm) != _defs(BOUND, path).get(nm):
            shas = name_changes(path, nm, base)
            key = f"{path}:{nm}"
            if not (key in REVIEWED_FUNCTIONS and set(shas) <= set(REVIEWED_FUNCTIONS[key][0])):
                out.append((path, nm, shas))
    for f in [f for f in src_closure(sorted(mods)) if f.startswith("src/")]:
        if _file_syntax(base, f) != _file_syntax(BOUND, f):
            unreviewed = [x for x in file_changes(f, base) if not (x in REVIEWED and f in REVIEWED[x][0])]
            if unreviewed:
                out.append((f, None, unreviewed))
    a, b = toml_at(base, B.RULES_REL), toml_at(BOUND, B.RULES_REL)
    for sec in FREEZE_READS[phase]:
        if section(a, sec) != section(b, sec):
            shas = section_changes(sec, base)
            rv = REVIEWED_SECTIONS.get((phase, sec)) or REVIEWED_SECTIONS.get(("*", sec))
            if not (rv and set(shas) <= set(rv[0])):
                out.append((B.RULES_REL, f"[{sec}]", shas))
    return out


def stale_reasons(phase) -> list:
    return [f"{f}{'' if what is None else ' ' + what if what.startswith('[') else ':' + what} changed in {shas}"
            for f, what, shas in stale_items(phase)]


@pytest.mark.parametrize("phase", sorted(EXPECTED))
def test_each_result_ran_at_the_code_and_rules_it_reads_now(phase):
    reasons = stale_reasons(phase)
    assert reasons == [], f"{phase} is stale: re-run it, or add a REVIEWED entry with its reason: {reasons}"


def test_g2_reads_r_e_lines_that_did_not_change():
    """REVIEWED_SECTIONS' G2 rules entry: the R-E fields G2 reads are the same at G2's head and at BOUND, and stored
    read the precondition under the new population."""
    for phase in ("g2a", "g2b"):
        a, b = toml_at(ran_at(phase), B.RULES_REL), toml_at(BOUND, B.RULES_REL)
        assert a["rules"]["R-E"]["tolerance_dex"] == b["rules"]["R-E"]["tolerance_dex"] == 0.0049, phase
        for k in ("bootstrap_draws", "bootstrap_seed"):                # optional overrides: unset at both
            assert a["rules"]["R-E"].get(k) == b["rules"]["R-E"].get(k), (phase, k)
    st = load("stored")["precondition"]
    assert st["population"] == "pure synthetic" and st["n_cohorts"] == 33 and st["passed"] is True


def test_staleness_sees_a_code_change_and_a_rules_change_and_not_a_comment():
    """Planted: 822be50 rewrote run_waves after G1's head, and G1 reaches it; T041's precondition change (7726566) is
    the first after G2's head. Twin: a comment or a docstring is not content (cb4929b rewrapped a docstring)."""
    assert ("tools/acceptance_006b.py", "run_waves") in reach_code("g1")[0]
    assert "822be50" in name_changes("tools/acceptance_006b.py", "run_waves", "d929700")
    assert section_changes("precondition", "1c27b62")[0] == "7726566" and section_changes("g2", "1c27b62") == []
    assert "cb4929b" not in file_changes("src/sraging/inference/stages.py", "d929700")
    assert A3.without_docstrings('def f():\n    """a"""\n    return 1  # b\n') == \
        A3.without_docstrings("def f():\n    return 1\n")


def test_the_readme_evidence_is_rebuilt_from_the_records():
    """T047 (sr-naveh_006b.md M4): the counts README, the tex and the register cite from
    specs/006b-profile-1-0/review/evidence/readme_006b.json are tools/evidence_006b.py's, recomputed here from the
    committed records."""
    import evidence_006b as E
    stored = json.load(open(os.path.join(REPO, E.OUT_REL)))
    assert json.loads(json.dumps(E.build())) == stored
    g2b, g3 = stored["g2b"], stored["g3"]
    assert g2b["basin"]["n"] == 7 and g2b["basin"]["v033_stale_on_all"] and g2b["all_human"]
    assert stored["census"]["above_cut_all_human"] and g3["scope"]["all_pure"] and g3["refit_fired"] == 0


def test_g1s_rerun_at_the_close_is_forty_equal_at_the_final_src_head():
    """T049 (FR-018): G1 re-run on WEXAC at the final src/ head (both sides side by side, cap 20, Naveh 2026-11-25):
    40 of 40 equal, recounted from its rows; no src file changed since its head; G1's own record stays as it ran."""
    d = load("g1-rerun")
    ids = B.g1_ids()
    rows = A6.read_rows(os.path.join(B.RESULTS_GATE, "g1-rerun"), ids, d["head"])
    got = json.loads(json.dumps(B.g1_verdict(rows, ids, B.mac_fit_cpu())))
    for k in ("status", "n_cohorts", "n_rows", "n_equal", "unequal", "errors", "missing", "identity_view_equal"):
        assert got[k] == d[k], k
    assert (d["status"], d["n_equal"], d["n_cohorts"]) == ("pass", 40, 40)
    assert git("diff", "--name-only", d["head"], CLOSED_AT, "--", "src").stdout.split() == []
    assert d["rerun_of"] == {"record": name("g1"), "head": load("g1")["head"]}


def test_unchanged_passed_every_group_and_read_spec_001s_claims_ok():
    """T050 (FR-031): the unit and parity suites, every earlier results test and 006b's closure checks with 0 failures
    and 0 errors and no unlisted skip, and spec 001's claims reading ok (40/40 at bf9465d, no closure change since)."""
    d = load("unchanged")
    assert d["status"] == "pass" and d["groups_ok"] and d["skips_unlisted"] == []
    assert set(d["groups"]) == {"unit", "parity", "results", "closure"}
    assert all(g["failures"] == 0 and g["errors"] == 0 for g in d["groups"].values())
    assert d["claims"]["ok"] and d["claims"]["checks_40_of_40"] and d["claims"]["closure_changed_since"] == []

# ---- the accepted host (Naveh 2026-11-23: macOS 26.7.3 by check; sr-manager_close.md C3) -----------------------------
#: release 0.1.0's claims record (3485a7e), made on the oracle's snapshot host, macOS 26.5.2
CLAIMS_ON_SNAPSHOT_HOST = "3485a7e"
#: the per-cohort fields a run owns (its worker's pid and memory, its timings); every other field is a measurement
RUN_FIELDS = ("worker", "cpu_s", "wall_s")


def claims_host_differences(new, old) -> list:
    """(cohort, field) for every per-cohort field of `new` that differs from `old`'s, run fields aside; a cohort
    missing from either side is a difference too."""
    on = {r["cohort_id"]: r for r in old["results"]}
    out = []
    for r in new["results"]:
        o = on.get(r["cohort_id"])
        if o is None:
            out.append((r["cohort_id"], "missing at the snapshot host"))
            continue
        out += [(r["cohort_id"], k) for k in sorted(set(r) | set(o)) if k not in RUN_FIELDS and r.get(k) != o.get(k)]
    return out + [(c, "missing on the accepted host") for c in sorted(set(on) - {r["cohort_id"] for r in new["results"]})]


def test_the_claims_record_on_the_accepted_host_equals_the_snapshot_hosts_but_its_run_fields():
    """The check Naveh's host decision names ("any byte change fails it"): spec 001's claims record made on macOS 26.7.3
    equals release 0.1.0's, made on 26.5.2, on every per-cohort field but the run's own. Planted twin: a changed
    measurement is named."""
    import copy
    new = json.load(open(os.path.join(REPO, "tests", "acceptance", "results", "claims-001_003.json")))
    old = json.loads(git("show", f"{CLAIMS_ON_SNAPSHOT_HOST}:tests/acceptance/results/claims-001_003.json").stdout)
    assert old["host"]["platform"] == "macOS-26.5.2-arm64-arm-64bit-Mach-O"
    assert new["host"]["platform"] == "macOS-26.7.3-arm64-arm-64bit-Mach-O"
    assert len(new["results"]) == len(old["results"]) == 40
    assert claims_host_differences(new, old) == []
    planted = copy.deepcopy(new)
    planted["results"][0]["point_values"] = "planted"
    assert claims_host_differences(planted, old) == [(planted["results"][0]["cohort_id"], "point_values")]



#: the lab folder every 006b record read its checkouts from (v0.1.0's built-in default), read from the records' own
#: provenance (each names its jax2 tester checkout under it), not written here (the rc2 path scan, 2026-12-10)
LAB_CODE5 = os.path.dirname(json.load(open(os.path.join(REPO, "tests", "acceptance", "results",
                                                       "census_006b.json")))["tester"]["root"])


def test_release_011s_defaults_resolve_to_the_paths_the_records_ran_with():
    """REVIEWED's release 0.1.1 entry: with SRAGING_CODE5 set to the lab folder (and no per-checkout override), the
    oracle tools' defaults are the paths the records ran with; unset, they name that it is unset."""
    import sys
    code = ("import sys; sys.path[:0] = ['tools']; import oracle_v033 as O, oracle_jax2 as J; "
            "print(O.TESTER); print(J.J2)")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SRAGING_")}
    got = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         env={**env, "SRAGING_CODE5": LAB_CODE5}).stdout.split("\n")
    assert got[:2] == [f"{LAB_CODE5}/sr_calibration_tester", f"{LAB_CODE5}/sr_calibration_tester_jax2"]
    unset = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, env=env).stdout
    assert unset.split("\n")[0] == "/SRAGING_CODE5-is-unset/sr_calibration_tester"