"""Spec 008's committed results (tests/acceptance/results/*_008.json; contracts/acceptance.md; tasks T001, T076).

- **One claims-closure edit (C4, FR-014, T001, T011):** spec 008 may change exactly one file of spec 001's claims closure
  (70 files at 007's merge, d641944): `src/sraging/__init__.py`, and there only the `__version__` line and the
  `importlib.metadata` import it needs. CLOSURE_EDITS_008 lists it; any other closure change fails. No engine file
  changes, so SPEC_ENGINE_CHANGES["008"] is (). The closure as it stood at the spec's start is recorded, with each
  file's sha256, in results/closure_008_start.json; it is checked again after the claims re-run (T012) and at the close
  (T077).
- **New code lives outside the closure (R1, R12):** `cli.py`, `plots/`, `compare/` and `src/sraging/data/` are not in
  it, so the report, `check`, the fingerprint and the cost data cannot move a claims or byte-identity test.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess

import acceptance_003 as A3

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLOSED_AT_007 = "d641944"                          # 007's merge (PR #16): 008's base
START_REL = "tests/acceptance/results/closure_008_start.json"
INIT = "src/sraging/__init__.py"

#: spec 001's claims-closure files spec 008 may change, each with its task (C4; Naveh's Di)
CLOSURE_EDITS_008 = {INIT: "T011: __version__ read from installed metadata (R3)"}
#: the paths R1 and R12 place outside the closure on purpose
OUTSIDE = ("src/sraging/cli.py", "src/sraging/plots/", "src/sraging/compare/", "src/sraging/data/")


def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True)


def closure_changes(base=CLOSED_AT_007, rev="HEAD") -> list:
    """The files of spec 001's claims closure (walked on the working tree) that differ between `base` and `rev`."""
    return git("diff", "--name-only", base, rev, "--", *A3.import_closure()).stdout.split()


def unlisted(changed) -> list:
    return [f for f in changed if f not in CLOSURE_EDITS_008]


def sha_at(rev, path) -> str:
    r = subprocess.run(["git", "-C", REPO, "show", f"{rev}:{path}"], capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else ""


def closure_record(rev=CLOSED_AT_007) -> dict:
    """The closure as walked on the working tree, with each file's sha256 at `rev` (T001's record)."""
    files = sorted(A3.import_closure())
    return {"spec": "008", "base": rev, "n": len(files), "files": {f: sha_at(rev, f) for f in files},
            "allowed_edits": sorted(CLOSURE_EDITS_008), "made_by": "specs/008-interface-release/tasks.md T001"}


def init_diff_lines(base=CLOSED_AT_007, rev="HEAD") -> list:
    """The added and removed lines of `__init__.py` between `base` and `rev` (no context), without the diff headers."""
    out = git("diff", "-U0", base, rev, "--", INIT).stdout.splitlines()
    return [ln for ln in out if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]


_VERSION_LINE = re.compile(r"""^[+-](\s*__version__\s*=.*|\s*(import importlib\.metadata|from importlib import metadata|"""
                           r"""from importlib\.metadata import .*)|\s*(try|except .*):\s*|\s*$|\s*#.*)$""")


def version_only(lines) -> bool:
    """True when every changed line is the `__version__` assignment, its importlib.metadata import, a try/except around
    it, a comment or a blank line (T011's edit and nothing else)."""
    return all(_VERSION_LINE.match(ln) for ln in lines)


def test_the_base_is_007s_merge():
    """CLOSED_AT_007 is PR #16's merge commit, on this branch's history."""
    assert git("log", "-1", "--format=%s", CLOSED_AT_007).stdout.startswith("Merge pull request #16 ")
    assert git("merge-base", "--is-ancestor", CLOSED_AT_007, "HEAD").returncode == 0


def test_closure_only_the_allowed_edit():
    """C4: the closure files that differ from 007's merge are a subset of CLOSURE_EDITS_008. Planted twin: a change to
    registry.py, a closure file 008 does not edit, is named."""
    assert set(CLOSURE_EDITS_008) == {INIT} and INIT in A3.import_closure()
    assert unlisted(closure_changes()) == [], unlisted(closure_changes())
    assert "src/sraging/registry.py" in A3.import_closure()
    assert unlisted(["src/sraging/registry.py", INIT]) == ["src/sraging/registry.py"]


def test_init_edit_is_the_version_only():
    """T011 changes `__version__` and the import it needs, nothing else; before T011 there is no diff. Planted twin: a
    new public name added beside the version is refused."""
    assert version_only(init_diff_lines()), init_diff_lines()
    assert version_only(['-__version__ = "0.1.0"', '+import importlib.metadata', '+try:',
                         '+    __version__ = importlib.metadata.version("sraging")'])
    assert not version_only(['+from sraging.check import check'])


def test_engine_unchanged():
    """SPEC_ENGINE_CHANGES["008"] is empty and no engine file differs from 007's merge, so no file is spec-exempt."""
    assert A3.SPEC_ENGINE_CHANGES["008"] == ()
    assert git("diff", "--name-only", CLOSED_AT_007, "HEAD", "--", A3.ENGINE_PREFIX).stdout.split() == []


def test_the_start_record_is_the_closure_at_the_base():
    """T001's record names the closure's 70 files with their sha256 at d641944; at HEAD each file still has that
    content, except the allowed edit."""
    stored = json.load(open(os.path.join(REPO, START_REL)))
    assert stored == closure_record()
    assert stored["n"] == 70
    moved = sorted(f for f in stored["files"] if sha_at("HEAD", f) != stored["files"][f])
    assert unlisted(moved) == [], moved


def test_new_code_is_outside_the_closure():
    """R1, R12: the CLI, the plots, compare and the package data are not closure files."""
    closure = set(A3.import_closure())
    assert not [f for f in closure if f.startswith(OUTSIDE)], sorted(f for f in closure if f.startswith(OUTSIDE))


# ================================================================== T076: the records (increment 1, 2026-12-10)
# Each phase's committed record, recomputed from what it read; the pins; the freeze chain; the budget. The staleness
# rule (005's, with REVIEWED entries) and the rehearsal's and sessions' checks land with those records (T068, T074).
import functools  # noqa: E402
import tomllib  # noqa: E402

import pytest  # noqa: E402

import acceptance_008 as B  # noqa: E402
import ledger_008 as L  # noqa: E402

#: each phase's literal status in its committed JSON
EXPECTED = {"t001": "pass", "claims": "pass", "f0": "pass", "census": "pass", "refs": "pass", "tau": "pass",
            "plants": "pass", "compare_cli": "pass",
            "rehearsal": "fail"}                 # T068: fail while its 22 DOCS/CODE fixes are pending; T069 re-runs it
#: phases whose record lands later, with the task that writes it
PENDING = {"sessions": "T074", "unchanged": "T077"}
#: records re-judged on Naveh's word without a new run: the rule each names (rc2's refs record was re-judged, Naveh
#: 2026-12-10 'Re-judge, no refit'; rc3's is a new acceptance run, T069, so refs is no longer here)
REJUDGED = {"compare_cli": "R11 as amended 2026-12-10 (Naveh)"}
FREEZE = "7b98504"                               # rules_008.toml [exit] frozen = true (T064, Naveh "Freeze it")
FREEZE_REL = "tests/acceptance/results/freeze_008.json"
RULES_REL = B.RULES_REL
#: each release candidate's tag and the commit it names (local tags; v0.2.0rc2 moved to its ship commit, Naveh
#: 2026-12-10; v0.2.0rc3 names the commit P2's fits ran at until it moves to rc3's ship commit, T069); the commits
#: where P2's fits ran for rc2 and rc3
CANDIDATES = {"v0.2.0rc1": "d426da1", "v0.2.0rc2": "b74c0c5", "v0.2.0rc3": "2fb4bb0"}
RC2_FITS_AT = "73896a1"
RC3_FITS_AT = "2fb4bb0"


def rname(phase):
    return f"tests/acceptance/results/{phase}_008.json"


@functools.lru_cache(maxsize=None)
def load(phase) -> dict:
    return json.load(open(os.path.join(REPO, rname(phase))))


def rules_at(rev):
    r = git("show", f"{rev}:{RULES_REL}")
    return tomllib.loads(r.stdout) if r.returncode == 0 else None


def ancestor(a, b) -> bool:
    return git("merge-base", "--is-ancestor", a, b).returncode == 0


def file_sha(rel) -> str:
    return hashlib.sha256(open(os.path.join(REPO, rel), "rb").read()).hexdigest()


def test_every_phase_is_expected_or_pending():
    assert set(EXPECTED) | set(PENDING) == set(B.PHASES) and not set(EXPECTED) & set(PENDING)
    for p in PENDING:
        assert not os.path.exists(os.path.join(REPO, rname(p))), f"{p} has a record: move it to EXPECTED"


@pytest.mark.parametrize("phase", sorted(EXPECTED))
def test_each_phase_has_a_committed_result_from_a_clean_acceptance_run(phase):
    """Tracked, from a clean tree that did not change during the run, an acceptance run with its expected status, on
    this branch's history, with the rules file committed as the run read it."""
    assert git("ls-files", "--error-unmatch", rname(phase)).returncode == 0, phase
    d = load(phase)
    assert not d["tree_dirty"] and not d["tree_changed_during_run"] and not d["manifests_uncommitted"], phase
    assert d["status_for_acceptance"] == "acceptance" and d["status"] == EXPECTED[phase], (phase, d["status"])
    assert ancestor(d["repo_head"], "HEAD"), phase
    rules_rev = d["manifests"][RULES_REL]
    assert ancestor(rules_rev, d["repo_head"]) and rules_at(rules_rev) is not None, phase


@pytest.mark.parametrize("phase", sorted(EXPECTED))
def test_each_result_records_its_cap_and_stayed_under_it(phase):
    """FR-002: the record's cap is its cell's cap in the rules it ran with; it stayed under it, not `capped`. Caps
    only rise (re-registration 1 raised E and T)."""
    d, cell = load(phase), B.CELL_OF[phase]
    cap = d["cap"]
    assert cap["cell"] == cell and cap["where"] == B.WHERE[phase], phase
    assert cap["cap_cpu_h"] == rules_at(d["manifests"][RULES_REL])["caps"][cell], phase
    assert rules_at("HEAD")["caps"][cell] >= cap["cap_cpu_h"], phase
    assert cap["cpu_spent_h"] < cap["cap_cpu_h"] and cap["capped"] is False, (phase, cap)


@pytest.mark.parametrize("phase", sorted(REJUDGED))
def test_a_rejudged_record_names_the_record_it_replaced(phase):
    """The re-judged record carries the rule it was re-judged under and the sha256 of the record it replaced, which is
    that file in the commit before the re-judge's."""
    d = load(phase)
    rj = d["rejudged"]
    assert rj["rule"].startswith(REJUDGED[phase]), (phase, rj["rule"])
    shas = git("log", "--format=%H", "--", rname(phase)).stdout.split()
    prev = next(s for s in shas if sha_at(s, rname(phase)) != file_sha(rname(phase)))
    assert sha_at(prev, rname(phase)) == rj["previous_record_sha256"], phase


# --------------------------------------------------------------------------------- each verdict recomputed
def test_t001_claims_and_f0_are_recomputed_from_their_fields():
    t = load("t001")
    assert B.t001_verdict(t["results_007_bounded"], t["closure"]["problems"], t["rules"]["problems"],
                          t["ledger_plant_refused"]) == t["status"]
    c = load("claims")
    v = B.claims_verdict({"status": c["inner_status"]}, c["trees_before"], c["trees_after"], c["closure_changed"])
    assert v["status"] == c["status"] and c["closure_changed"] == [INIT]
    f = load("f0")
    assert B.f0_verdict(f["groups"], f["closure"]) == f["status"] and set(f["groups"]) == set(B.F0_GROUPS)


def test_the_census_is_recomputed_from_its_stored_rows():
    import release_008 as RL
    d = load("census")
    stored = json.load(open(os.path.join(RL.RELEASE_DIR, "census_008.json")))
    v = B.census_verdict(stored, RL.expand_decisions(stored))
    assert {k: v[k] for k in ("status", "n_flagged_i", "undecided_i", "open_ii_v")} == \
           {k: d[k] for k in ("status", "n_flagged_i", "undecided_i", "open_ii_v")}


def _refs_fits():
    return {k: json.load(open(os.path.join(REPO, rel))) for k, rel, *_ in B.REF_FITS}


def test_refs_is_recomputed_from_the_committed_references_and_costs_from_its_runs():
    """P2: refs_verdict on the two committed references gives the record's checks; each reference is the bytes the
    run wrote; costs_008.json is costs_entries of the record's runs (R12)."""
    d = load("refs")
    v = B.refs_verdict(_refs_fits())
    assert v["status"] == d["status"] and v["checks"] == d["checks"]
    for k, rel, *_ in B.REF_FITS:
        assert file_sha(rel) == d["references"][k]["sha256"] == d["runs"][k]["sha256"], k
    entries = B.costs_entries(d["runs"], d["host"], 304)
    assert entries == d["costs"] == json.load(open(os.path.join(REPO, B.COSTS_REL)))["entries"]


def test_tau_is_recomputed_from_the_hosts_fits():
    """P1: tau_compute on the Mac's reference and each WEXAC model's committed row gives the record's d, tau and
    reference condition; the Mac fit is the nocomb reference the record pins."""
    d = load("tau")
    assert file_sha(d["mac"]["fit"]) == d["mac"]["sha256"] == load("refs")["references"]["nocomb"]["sha256"]
    fits = {"mac": json.load(open(os.path.join(REPO, d["mac"]["fit"])))}
    for m in d["wexac"]:
        fits[m] = json.load(open(os.path.join(B.GATE, "tau", f"{m}.json")))["result"]
    v = B.tau_compute(fits)
    for k in ("hosts", "ends_compared", "d_dex", "d_loglik", "tau_dex", "tau_loglik", "categorical_differences",
              "reference_condition"):
        assert v[k] == d[k], k
    assert d["status"] == ("pass" if v["reference_condition"] else "fail")


def test_the_plants_are_recomputed_on_the_reference_and_tau():
    """P3: plants_008.build and run_plants on the pinned reference at the recorded tau give the record's rows (id,
    verdict, fields, ok), the protocol plants likewise, and plants_verdict its status."""
    import sraging.check as SC
    from sraging.cohort import Cohort
    import plants_008 as P
    d, tau = load("plants"), load("tau")
    assert (d["tau_dex"], d["tau_loglik"]) == (tau["tau_dex"], tau["tau_loglik"])
    ref = json.load(open(os.path.join(REPO, B.REF_NOCOMB_REL)))
    v033 = json.load(open(os.path.join(REPO, B.V033_RESULT_REL)))
    hosts = {m: json.load(open(os.path.join(B.GATE, "tau", f"{m}.json")))["result"] for m in tau["wexac"]}
    plants = P.build(ref, v033, tau["tau_dex"], tau["tau_loglik"], hosts=hosts)
    rows = P.run_plants(plants, ref, check=SC.check, tau=tau["tau_dex"], tau_loglik=tau["tau_loglik"])
    c = Cohort.from_csv(os.path.join(REPO, B.PUBLIC_CSV_REL), delta=1.0)
    prot = [B._protocol_row(p, SC.check) for p in P.build_protocol(ref, c.ages, c.events, 1.0)]
    keys = ("id", "verdict", "fields", "ok")
    assert [{k: r[k] for k in keys} for r in rows] == [{k: r[k] for k in keys} for r in d["plants"]]
    assert [{k: r[k] for k in keys} for r in prot] == [{k: r[k] for k in keys} for r in d["protocol"]]
    assert B.plants_verdict(rows, prot)["status"] == d["status"]


def test_the_compare_call_is_recomputed_from_its_archived_row():
    """T061 under R11 as amended: compare_cli_verdict on the archived row and e2e_007's row gives the record's checks
    (both rows are held back from the release, so this runs only in the repository)."""
    d = load("compare_cli")
    row = json.load(open(os.path.join(B.GATE, "compare_cli", f"{d['arm']}.json")))
    assert file_sha(os.path.relpath(os.path.join(B.GATE, "compare_cli", f"{d['arm']}.json"), REPO)) == \
           d["rejudged"]["row_sha256"]
    e2e = json.load(open(os.path.join(REPO, B.E2E_ROW_REL)))["result"]
    v = B.compare_cli_verdict(row, e2e)
    assert v["status"] == d["status"] and v["checks"] == d["checks"]



def test_the_rehearsal_is_recomputed_from_its_record_check_and_findings():
    """T068: the session record validates and its S1-S5 recompute to the stored ones; the protocol check, blind
    reference, keys and findings are the committed bytes; rehearsal_verdict on them gives the record's verdict."""
    import sessions_008 as S
    d = load("rehearsal")
    for row in [d["session"], d["protocol_check"], d["blind_reference"], d["findings"], *d["keys"]]:
        assert file_sha(row["path"]) == row["sha256"], row["path"]
    rec = json.load(open(os.path.join(REPO, d["session"]["path"])))
    S.validate_record(rec)
    s = S.recompute_s(rec)
    assert {k: s[k] for k in ("S1", "S2", "S3", "S4", "S5")} == d["session"]["s"]
    prot = json.load(open(os.path.join(REPO, d["protocol_check"]["path"])))
    blind = json.load(open(os.path.join(REPO, d["blind_reference"]["path"])))
    findings = json.load(open(os.path.join(REPO, d["findings"]["path"])))
    v = B.rehearsal_verdict([], {**prot, "reference_data_sha256": blind["cohort"]["data_sha256"]}, rec, findings)
    assert {k: v[k] for k in ("status", "reasons", "fixes_pending", "findings_by_class")} == \
           {k: d[k] for k in ("status", "reasons", "fixes_pending", "findings_by_class")}
    assert rec["fingerprints"]["reference"] == blind["cohort"]["data_sha256"] == d["blind_reference"]["data_sha256"]

# ------------------------------------------------------------------------------------------------- the pins
def test_the_pins():
    """The references in [exit.references], refs_008.json and on disk agree; the public fingerprint is each
    reference's; the sidecar names the nocomb reference and carries [exit.tau]'s tau and the tau record's hosts;
    [exit.tau] names the tau record by sha256; the tolerances are the code's; the scoring files are the frozen ones."""
    import sessions_008 as S
    from sraging.check import PROTOCOL_TAU_DEX, tau_sidecar_path
    ex = rules_at("HEAD")["exit"]
    refs = load("refs")
    for k, rel, *_ in B.REF_FITS:
        assert ex["references"][k] == {"path": rel, "sha256": refs["references"][k]["sha256"]} and \
               file_sha(rel) == ex["references"][k]["sha256"], k
        assert json.load(open(os.path.join(REPO, rel)))["cohort"]["data_sha256"] == B.PUBLIC_SHA256, k
    side = json.load(open(tau_sidecar_path(os.path.join(REPO, B.REF_NOCOMB_REL))))
    tau = load("tau")
    assert side["schema"] == "sraging.tau/1" and side["reference_sha256"] == ex["references"]["nocomb"]["sha256"]
    for k in ("tau_dex", "tau_loglik", "d_dex", "d_loglik"):
        assert side[k] == ex["tau"][k] == tau[k], k
    assert side["record"] == ex["tau"]["record"] == B.TAU_RECORD_REL and ex["tau"]["record_sha256"] == file_sha(B.TAU_RECORD_REL)
    assert [h.split(" (")[0] for h in side["hosts"]] == [h.split(" (")[0] for h in ex["tau"]["hosts"]]
    tol = ex["tolerances"]
    assert tol["protocol_dex"] == PROTOCOL_TAU_DEX and tol["env_dex"] == S.TAU_ENV
    for name, f in ex["scoring"].items():
        assert file_sha(f["path"]) == f["sha256"], name


def test_the_freeze_is_the_commit_that_set_frozen_and_the_re_registrations_chain_to_head():
    """T064 froze [exit] at FREEZE; each later change of rules_008.toml is a re-registration in freeze_008.json with
    Naveh's words, chained by sha256 from the frozen file to the file at HEAD."""
    assert rules_at(f"{FREEZE}^")["exit"]["frozen"] is False and rules_at(FREEZE)["exit"]["frozen"] is True
    fz = json.load(open(os.path.join(REPO, FREEZE_REL)))
    sha = lambda rev: sha_at(rev, RULES_REL)                          # noqa: E731
    assert fz["frozen_rules_sha256"] == sha(FREEZE)
    chain = [sha(FREEZE)] + [r["rules_sha256_after"] for r in fz["re_registrations"]]
    assert [r["rules_sha256_before"] for r in fz["re_registrations"]] == chain[:-1]
    assert chain[-1] == fz["rules_sha256"] == file_sha(RULES_REL) == sha("HEAD")
    assert all(r["naveh_ok"].startswith("Naveh ") for r in fz["re_registrations"])
    last = [r for r in fz["re_registrations"] if "references" in r][-1]       # the last that changed [exit]
    assert last["references"] == {k: v["sha256"] for k, v in rules_at("HEAD")["exit"]["references"].items()}


def test_each_candidate_tag_names_its_commit_and_the_references_stand():
    """rc1, rc2 and rc3 are local tags on their recorded commits. The references stand: src at the last candidate
    equals src where P2's fits ran, but costs_008.json (T057; the re-registration names them). rc2's record was
    re-judged after its fits (fit_head); rc3's fits ran at the record's own repo_head."""
    for tag, commit in CANDIDATES.items():
        assert git("rev-parse", f"{tag}^{{commit}}").stdout.startswith(commit), tag
    last = max(CANDIDATES, key=lambda t: t.split("rc")[1])
    assert last == B.CANDIDATE_TAG
    refs = load("refs")
    fits_at = refs.get("fit_head") or refs["repo_head"]
    assert fits_at.startswith(RC3_FITS_AT) and refs["candidate"]["tag"] == B.CANDIDATE_TAG
    moved = git("diff", "--name-only", fits_at, B.CANDIDATE_TAG, "--", "src").stdout.split()
    assert [f for f in moved if f != B.COSTS_REL] == [], moved


# ------------------------------------------------------------------------------------------------ the budget
def test_the_spend_is_within_the_totals_and_every_cap_and_the_ledger_has_no_dead_entry():
    """The Mac and WEXAC totals against [budget] as re-registered; each cell against its cap; no Mac ledger entry
    died without closing (an entry still running is this test's own wrapper)."""
    r = rules_at("HEAD")
    assert L.mac_spent_h() <= r["budget"]["mac"] and L.wexac_spent_h() <= r["budget"]["wexac"]
    for cell in ("B", "R", "E", "L", "U", "T", "C"):
        assert L.cell_spent_h(cell) <= r["caps"][cell], cell
    assert [e["id"] for e in L.mac_entries() if e.get("charged_from") == "wall"] == []


# ================================================================ T076: the staleness rule (increment 2, 2026-12-10)
# 005's rule as 007 wrote it: a result is stale when code it reaches, or a rules section it reads, changed between the
# commit that computed it and BOUND, unless a REVIEWED entry names that change and says why the result still stands.
# The reach is static (test_results_006b's walker): a phase that runs pytest groups (f0, unchanged) is re-run instead
# of reviewed when the code under test moves (f0 re-ran at ceddac4 after T063's report fixes).
import ast  # noqa: E402

from test_results_006b import _aliases, _sraging, _tool, _walk_at  # noqa: E402

BOUND = "HEAD"                                    # 008 is open: staleness reads HEAD (T081 pins the close)
FREEZE_READS = {p: ("budget", "caps") for p in EXPECTED}
#: each WEXAC phase's array element, and refs' fits (the record was re-judged later; the fits' code ran at fit_head)
ELEMENT_FUNCS = {"tau": ("tools/gate_008.py", ("tau_element",)),
                 "compare_cli": ("tools/gate_008.py", ("compare_cli_element",)),
                 "refs": ("tools/acceptance_008.py", ("phase_refs",))}
_ROW = (("tools/gate_008.py", "element_row"), ("tools/gate_008.py", "write_row"))
DRIVER = {p: (("tools/acceptance_008.py", B.PHASE_FUNCS[p].__name__),) for p in EXPECTED}
ELEMENT = {p: tuple((ELEMENT_FUNCS[p][0], f) for f in ELEMENT_FUNCS[p][1])
           + (_ROW if p in ELEMENT_FUNCS and ELEMENT_FUNCS[p][0] == "tools/gate_008.py" else ()) if p in ELEMENT_FUNCS
           else () for p in EXPECTED}

_REJUDGE = ("cdf42e1 (Naveh 2026-12-10, 'Re-judge, no refit'): refs --rejudge, a path reached only with --rejudge; "
            "the fits ran without it, and the re-judge itself ran at cdf42e1 (refs_008.json's repo_head)")
_TAG = ("19720a6 (Naveh 2026-12-10, 'Move the tag to the ship commit'): check (a) reads the run's commit from the record "
        "instead of the tag; the replaced record passes the new (a)-(e) (tests/unit/test_acceptance_008.py, "
        "test_the_rc2_refs_record_may_be_rejudged_and_each_check_refuses_its_plant)")
_ORDER = ("bb0a191: the references and costs_008.json are moved into place after the record instead of before it; the "
          "fits, their sha256 and the verdict are computed as before (the order is why the record read development)")
_RC3_CLI = ("af63f74 (rc3's code fixes, Naveh 2026-12-14 'Fix all 22'): compare_cli's element calls `sraging.cli.main` "
            "with `compare`, which runs _main_compare; it prints and writes through none of the names af63f74 changed. "
            "In cli.py those are help and description strings (build_parser, _add_compare, _add_fit_set, _add_clean: "
            "argparse parses the same argv to the same namespace) and _print_result, _shape_column, provenance_line, "
            "cost_line and window_refused, which fit-cohort and fit-set call; in check.py, add_parser's help strings "
            "and box_flags, shape_reading and _protocol, which check and report call")
#: src/ commits after a result, each checked: sha -> ((files), reason)
REVIEWED: dict = {"af63f74": (("src/sraging/check.py", "src/sraging/cli.py"), _RC3_CLI)}
#: tools/ names changed after a result, each checked: "tools/<file>.py:<name>" -> ((shas), reason)
REVIEWED_FUNCTIONS: dict = {
    "tools/acceptance_008.py:phase_refs": (("bb0a191", "cdf42e1"), _ORDER + "; " + _REJUDGE),
    **{f"tools/acceptance_008.py:{n}": (("cdf42e1",), _REJUDGE)
       for n in ("phase_refs_rejudge", "_show_bytes", "REFS_LEDGER_NOTE")},
    "tools/acceptance_008.py:refs_rejudge_problems": (("cdf42e1", "19720a6"), _REJUDGE + "; " + _TAG),
}
_RE1 = ("579be45, re-registration 1 (Naveh 2026-12-10, 'Yes: E 4.8, T 5.9, WEXAC 8', freeze_008.json): caps E and T "
        "and the WEXAC total rose for the strict re-run; a cap decides only when a cell stops, and each record's own "
        "cap is read from the rules it ran with (test_each_result_records_its_cap_and_stayed_under_it)")
_RE3 = ("626bef4, re-registration 3 (Naveh 2026-12-13, 'Raise L to 4.0, Mac to 18', freeze_008.json): cap L and the "
        "Mac total rose for the rehearsal's fits with combinations; no committed record ran in cell L, and the Mac "
        "total decides only when a run would start past it")
_RE4 = ("d887cbb, re-registration 4 (Naveh 2026-12-14, 'Fix all 22, re-run P1-P3', freeze_008.json): caps E, T and B and "
        "both totals rose for rc3; a cap decides only when a cell stops, and each record's own cap is read from the rules "
        "it ran with")
_RE5 = ("8b7b871, re-registration 5 (Naveh 2026-12-14, 'E 7.2, B 5.0, Mac 21.5' and 'H 2.8, A 5.2; totals per "
        "session', freeze_008.json): caps E, B, H and A and the Mac total rose; a cap decides only when a cell stops, "
        "and each record's own cap is read from the rules it ran with")
_RE_ALL = ("579be45", "626bef4", "d887cbb", "8b7b871"), "; ".join((_RE1, _RE3, _RE4, _RE5))
#: rules sections changed after a result, each checked: (phase or "*", section) -> ((shas), reason)
REVIEWED_SECTIONS: dict = {("*", "caps"): _RE_ALL, ("*", "budget"): _RE_ALL}


def ran_at(phase) -> str:
    """The commit whose code computed the result: a WEXAC cell's job head, refs' fits' head, else the run's HEAD."""
    d = load(phase)
    return d.get("head") or d.get("fit_head") or d["repo_head"]


@functools.lru_cache(maxsize=None)
def _show(rev, path) -> tuple:
    r = git("show", f"{rev}:{path}")
    return r.returncode, r.stdout


@functools.lru_cache(maxsize=None)
def _top_all(rev, path) -> tuple:
    """Every module-level def, class and assignment of `path` at `rev`, by name, and the module's import aliases."""
    code, text = _show(rev, path)
    tree = ast.parse(text) if code == 0 else ast.Module(body=[], type_ignores=[])
    nodes, alias = {}, {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.setdefault(node.name, []).append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for n in ast.walk(t):
                    if isinstance(n, ast.Name) and node not in nodes.setdefault(n.id, []):
                        nodes[n.id].append(node)
        else:
            alias.update(_aliases([node]))
    return {k: ast.Module(body=v, type_ignores=[]) for k, v in nodes.items()}, alias


@functools.lru_cache(maxsize=None)
def _defs(rev, path) -> dict:
    return {k: A3.without_docstrings(ast.unparse(v)) for k, v in _top_all(rev, path)[0].items()}


@functools.lru_cache(maxsize=None)
def _file_syntax(rev, path):
    code, text = _show(rev, path)
    return None if code != 0 else (A3.without_docstrings(text) if path.endswith(".py") else text)


@functools.lru_cache(maxsize=None)
def _commits(base, path) -> tuple:
    return tuple(git("rev-list", "--reverse", f"{base}..{BOUND}", "--", path).stdout.split())


def name_changes(path, nm, base) -> list:
    return [s[:7] for s in _commits(base, path) if _defs(f"{s}^", path).get(nm) != _defs(s, path).get(nm)]


def file_changes(path, base) -> list:
    return [s[:7] for s in _commits(base, path) if _file_syntax(f"{s}^", path) != _file_syntax(s, path)]


@functools.lru_cache(maxsize=None)
def reach_code(entries) -> tuple:
    """(the (tools file, module-level name) pairs reachable from `entries` at BOUND, the sraging modules they use):
    test_results_007's walk."""
    todo = list(entries)
    seen, src, info = set(), set(), {}
    while todo:
        path, nm = todo.pop()
        if (path, nm) in seen:
            continue
        seen.add((path, nm))
        top, mod_alias = info.setdefault(path, _top_all(BOUND, path))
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
    return frozenset(seen), frozenset(src)


@functools.lru_cache(maxsize=None)
def src_closure(mods) -> tuple:
    return tuple(_walk_at(BOUND, sorted(mods), _sraging))


def stale_items(phase) -> list:
    """What `phase`'s result depends on and that changed between the commit that computed it and BOUND, unreviewed:
    (file, the reachable name, or a rules section, or None for a whole src/ file, the commits)."""
    d, out = load(phase), []
    el_head, drv_head = ran_at(phase), d["repo_head"]
    el_names, el_mods = reach_code(ELEMENT[phase])
    drv_names, drv_mods = reach_code(DRIVER[phase])
    todo = [(x, el_head) for x in sorted(el_names)] + [(x, drv_head) for x in sorted(drv_names - el_names)]
    for (path, nm), base in todo:
        if _defs(base, path).get(nm) != _defs(BOUND, path).get(nm):
            shas = name_changes(path, nm, base)
            key = f"{path}:{nm}"
            if not (key in REVIEWED_FUNCTIONS and set(shas) <= set(REVIEWED_FUNCTIONS[key][0])):
                out.append((path, nm, shas))
    el_files = set(src_closure(el_mods))
    files = [(f, el_head) for f in sorted(el_files)] + [(f, drv_head) for f in src_closure(drv_mods)
                                                        if f not in el_files]
    for f, base in [(f, b) for f, b in files if f.startswith("src/")]:
        if _file_syntax(base, f) != _file_syntax(BOUND, f):
            unreviewed = [x for x in file_changes(f, base) if not (x in REVIEWED and f in REVIEWED[x][0])]
            if unreviewed:
                out.append((f, None, unreviewed))
    a, b = rules_at(drv_head), rules_at(BOUND)
    for sec in FREEZE_READS[phase]:
        if a.get(sec) != b.get(sec):
            shas = [s[:7] for s in _commits(drv_head, RULES_REL)
                    if (rules_at(f"{s}^") or {}).get(sec) != (rules_at(s) or {}).get(sec)]
            rv = REVIEWED_SECTIONS.get((phase, sec)) or REVIEWED_SECTIONS.get(("*", sec))
            if not (rv and set(shas) <= set(rv[0])):
                out.append((RULES_REL, f"[{sec}]", shas))
    return out


@pytest.mark.parametrize("phase", sorted(EXPECTED))
def test_each_result_ran_at_the_code_and_rules_it_reads_now(phase):
    reasons = [f"{f}{'' if w is None else ' ' + w if w.startswith('[') else ':' + w} changed in {s}"
               for f, w, s in stale_items(phase)]
    assert reasons == [], f"{phase} is stale: re-run it, or add a REVIEWED entry with its reason: {reasons}"


def test_staleness_sees_a_code_change_and_a_rules_change_and_not_a_comment():
    """Planted: bb0a191 rewrote phase_refs after rc2's fits' head, and refs' fits reach it; without its REVIEWED entry,
    af63f74's check.py is a stale item of compare_cli (code), and re-registration 5 (8b7b871) a stale [caps] of rc3's
    refs (rules); re-registration 1 changed [caps] after f0's first head. Twin: a docstring-only change is not
    content."""
    assert ("tools/acceptance_008.py", "phase_refs") in reach_code(ELEMENT["refs"])[0]
    assert "bb0a191" in name_changes("tools/acceptance_008.py", "phase_refs", RC2_FITS_AT)
    for table, phase, item in ((REVIEWED, "compare_cli", ("src/sraging/check.py", None, ["af63f74"])),
                               (REVIEWED_SECTIONS, "refs", (RULES_REL, "[caps]", ["8b7b871"]))):
        saved = dict(table)
        try:
            table.clear()
            assert item in stale_items(phase), phase
        finally:
            table.update(saved)
        assert item not in stale_items(phase), phase
    assert "579be45" in [s[:7] for s in _commits("e27dc21", RULES_REL)]
    assert A3.without_docstrings('def f():\n    """a"""\n    return 1  # b\n') == \
        A3.without_docstrings("def f():\n    return 1\n")
