"""tools/acceptance_008.py's skeleton (contracts/acceptance.md; tasks T003). No test runs a real phase or spawns pytest
(the 006b lesson): PHASE_FUNCS and the ledger are patched."""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import acceptance_008 as B  # noqa: E402

RULES = {"budget": {"mac": 16.0, "wexac": 6.0},
         "caps": {"B": 3.5, "R": 8.2, "E": 3.4, "L": 1.5, "U": 1.25, "T": 4.0, "C": 1.25, "H": 2.6, "A": 1.3}}


def test_the_phase_table_is_complete_and_matches_the_contract():
    assert B.PHASES == ("t001", "claims", "f0", "census", "refs", "tau", "plants", "compare_cli", "rehearsal",
                        "sessions", "unchanged")
    for table in (B.WHERE, B.CELL_OF, B.PRICE, B.TASK, B.PHASE_FUNCS):
        assert set(table) == set(B.PHASES)
    assert {p for p, w in B.WHERE.items() if w == "wexac"} == {"tau", "compare_cli"}
    assert B.CELL_OF["claims"] == "R" and B.CELL_OF["refs"] == "E" and B.CELL_OF["rehearsal"] == "L"
    assert B.CELL_OF["unchanged"] == "U" and B.CELL_OF["tau"] == "T" and B.CELL_OF["compare_cli"] == "C"


def test_caps_come_from_the_rules_file():
    for p in B.PHASES:
        assert B.cap_for(p) == B.read_rules()["caps"][B.CELL_OF[p]]


def test_an_unbuilt_phase_exits_naming_its_task():
    with pytest.raises(SystemExit, match="T057"):
        B._todo("refs")(SimpleNamespace(dev=False))


def test_dispatch_charges_the_phase_cell_and_dev_to_b(monkeypatch):
    seen = []

    class FakeCharged:
        def __init__(self, cell, **kw):
            seen.append((cell, kw["dev"]))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(B.L, "charged", FakeCharged)
    ran = []
    monkeypatch.setitem(B.PHASE_FUNCS, "refs", lambda a: ran.append("refs"))
    monkeypatch.setitem(B.PHASE_FUNCS, "tau", lambda a: ran.append("tau"))
    B.dispatch(SimpleNamespace(phase="refs", dev=False))
    B.dispatch(SimpleNamespace(phase="refs", dev=True))
    B.dispatch(SimpleNamespace(phase="tau", dev=False))
    assert seen == [("E", False), ("B", True), ("B", False)] and ran == ["refs", "refs", "tau"]


def test_dispatch_refuses_when_the_ledger_does(monkeypatch):
    class Refusing:
        def __init__(self, cell, **kw):
            pass

        def __enter__(self):
            raise B.L.BudgetExceeded("mac total 16.00 CPU-h is at its bound 16.0; ask Naveh")

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(B.L, "charged", Refusing)
    with pytest.raises(SystemExit, match="REFUSED.*ask Naveh"):
        B.dispatch(SimpleNamespace(phase="claims", dev=False))


def test_t001_checks_and_their_plants():
    """The bound is read from the file's text (an unbounded file fails); the closure record needs 70 files with sha256
    at d641944; the rules need every cell; the ledger plant is refused."""
    assert B.results_007_bounded('CLOSED_AT = "d641944"\nBOUND = CLOSED_AT    # closed\n')
    assert not B.results_007_bounded('CLOSED_AT = "d641944"\nBOUND = "HEAD"\n')
    closure = [f"src/f{i}.py" for i in range(70)]
    rec = {"base": "d641944", "n": 70, "files": {f: "a" * 64 for f in closure}}
    assert B.closure_start_ok(rec, closure) == []
    assert B.closure_start_ok({**rec, "files": {**rec["files"], closure[0]: ""}}, closure)
    assert B.closure_start_ok(rec, closure[:-1] + ["src/other.py"])
    assert B.rules_ok(RULES) == []
    assert B.rules_ok({"budget": {"mac": 16.0}, "caps": {"B": 3.5}})
    assert B.ledger_plant_refused(RULES)
    assert B.t001_verdict(True, [], [], True) == "pass"
    assert B.t001_verdict(False, [], [], True) == B.t001_verdict(True, [], [], False) == "fail"


def test_the_committed_007_results_test_is_bounded():
    assert B.results_007_bounded(open(os.path.join(B.REPO, B.RESULTS_007_REL)).read())


def test_the_claims_verdict_and_its_plants():
    """T012: pass only with the inner re-run passing, the lab trees unchanged and present, and the closure changed in
    __init__.py alone."""
    trees = {"sr_calibration_tester": {"head": "ecb5963", "status": []}}
    ok = B.claims_verdict({"status": "pass"}, trees, trees, ["src/sraging/__init__.py"])
    assert ok["status"] == "pass" and ok["closure_unlisted"] == []
    assert B.claims_verdict({"status": "fail"}, trees, trees, [])["status"] == "fail"
    moved = {"sr_calibration_tester": {"head": "ecb5963", "status": [" M srbench/x.py"]}}
    assert B.claims_verdict({"status": "pass"}, trees, moved, [])["status"] == "fail"
    gone = {"sr_calibration_tester": {"missing": "/nowhere"}}
    assert B.claims_verdict({"status": "pass"}, gone, gone, [])["status"] == "fail"
    bad = B.claims_verdict({"status": "pass"}, trees, trees, ["src/sraging/registry.py"])
    assert bad["status"] == "fail" and bad["closure_unlisted"] == ["src/sraging/registry.py"]


def test_the_closure_edit_list_matches_the_results_test():
    sys.path.insert(0, os.path.join(B.REPO, "tests", "acceptance"))
    import test_results_008 as T
    assert set(B.CLOSURE_EDITS_008) == set(T.CLOSURE_EDITS_008)


def test_the_compare_cli_verdict_and_its_plants():
    """T040: pass only when the call ran, printed 'experimental' first, validates, round-trips and equals e2e's
    content except timing; a changed number or a missing result fails."""
    import json as _json
    from sraging.compare.scope import EXPERIMENTAL_LINE
    e2e = _json.load(open(os.path.join(B.REPO, "tests", "data", "comparison_fixture_008.json")))["result"]  # synthetic
    row = {"status": "ok", "returncode": 0, "stdout": [EXPERIMENTAL_LINE, "decision: ..."],
           "result": _json.loads(_json.dumps(e2e))}
    assert B.compare_cli_verdict(row, e2e)["status"] == "pass"
    moved = _json.loads(_json.dumps(row))
    moved["result"]["decision"]["omnibus"]["p"] = 0.05
    v = B.compare_cli_verdict(moved, e2e)
    assert v["status"] == "fail" and not v["checks"]["equals_e2e_007"] and "omnibus.p" in v["notes"]["first_difference"]
    assert B.compare_cli_verdict({**row, "stdout": ["decision: ..."]}, e2e)["status"] == "fail"
    assert B.compare_cli_verdict(None, e2e)["status"] == "fail"
    assert B.compare_cli_verdict({**row, "result": {"schema": "nope"}}, e2e)["checks"]["validates"] is False


def test_the_census_verdict_needs_every_decision_and_ii_to_v_fixed():
    res = {"flagged": {"i": [{"file": "a.json"}, {"file": "b.tex"}, {"file": "a.json"}], "ii": [], "iii": [],
                       "iv": [], "v": []}}
    assert B.census_verdict(res, {"a.json": "exclude", "b.tex": "release"})["status"] == "pass"
    v = B.census_verdict(res, {"a.json": "exclude"})
    assert v["status"] == "fail" and v["undecided_i"] == ["b.tex"] and v["n_flagged_i"] == 2
    res["flagged"]["ii"] = [{"file": "README.md"}]
    assert B.census_verdict(res, {"a.json": "exclude", "b.tex": "release"})["open_ii_v"] == {"ii": 1}
    assert B.census_verdict(res, {"a.json": "maybe", "b.tex": "release"})["undecided_i"] == ["a.json"]


def test_the_f0_groups_exist_and_the_verdict_needs_zero_skips():
    for paths in B.F0_GROUPS.values():
        for p in paths:
            assert os.path.exists(os.path.join(B.REPO, p)), p
    ok = {g: {"tests": 3, "failures": 0, "errors": 0, "skipped": 0} for g in B.F0_GROUPS}
    clo = {"n": 70, "same_files": True, "changed": ["src/sraging/__init__.py"], "unlisted": []}
    assert B.f0_verdict(ok, clo) == "pass"
    skip = {**ok, "check": {"tests": 3, "failures": 0, "errors": 0, "skipped": 1}}
    assert B.f0_verdict(skip, clo) == "fail"
    assert B.f0_verdict(ok, {**clo, "unlisted": ["src/sraging/result.py"]}) == "fail"
    assert B.f0_verdict({k: v for k, v in ok.items() if k != "docs"}, clo) == "fail"


def test_hosts_are_grouped_by_their_recorded_cpu_model(tmp_path):
    import json as _json
    d = tmp_path / "gate_007" / "k1"
    d.mkdir(parents=True)
    (d / "a.json").write_text(_json.dumps({"host": "cn800.wexac.weizmann.ac.il", "cpu_model": "AMD EPYC 9754"}))
    (d / "b.json").write_text(_json.dumps({"host": "cn111.wexac.weizmann.ac.il", "cpu_model": "AMD EPYC 9634"}))
    (d / "c.json").write_text(_json.dumps({"host": "cn801", "cpu_model": "AMD EPYC 9754"}))
    (d / "d.json").write_text("not json")
    assert B.hosts_by_cpu_model(str(tmp_path)) == {"AMD EPYC 9754": ["cn800", "cn801"], "AMD EPYC 9634": ["cn111"]}


def test_the_refs_verdict_and_the_costs_entries():
    """T057: both fits ok with kappa_ends, leverage and the public fingerprint, and per-parameter claims byte-equal;
    a changed claim or a missing kappa_ends fails. Costs carry the calibrator, mode, CPU, wall, host and n."""
    import copy
    import json as _json
    base = _json.load(open(os.path.join(B.REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")))
    base["diagnostics"]["kappa_ends"] = {"kappa_lo": 0.001}
    base["cohort"]["data_sha256"] = B.PUBLIC_SHA256
    nocomb = copy.deepcopy(base)
    for q in ("eta_over_eps", "rbar_over_eta"):
        nocomb["claims"].pop(q)
    assert B.refs_verdict({"nocomb": nocomb, "lead": base})["status"] == "pass"
    moved = copy.deepcopy(base)
    moved["claims"]["epsilon"]["upper"] *= 1.0000001
    v = B.refs_verdict({"nocomb": nocomb, "lead": moved})
    assert v["status"] == "fail" and v["claims_equal"]["epsilon"] is False
    bare = copy.deepcopy(nocomb)
    del bare["diagnostics"]["kappa_ends"]
    assert B.refs_verdict({"nocomb": bare, "lead": base})["checks"]["nocomb.kappa_ends"] is False
    e = B.costs_entries({"nocomb": {"calibrator": "profile_jax2@1.0.1", "mode": "none", "cpu_s": 2084.04,
                                    "wall_s": 2100.0}}, "Apple M5 Pro", 304)
    assert e == [{"calibrator": "profile_jax2@1.0.1", "combinations": "none", "cpu_s": 2084.0, "wall_s": 2100.0,
                  "host": "Apple M5 Pro", "n": 304, "cohort": "the public example",
                  "record": "tests/acceptance/results/refs_008.json"}]


# ------------------------------------------------------------------------------------------------- tau (T058)
def _ref_nocomb():
    import copy
    import json
    return copy.deepcopy(json.load(open(os.path.join(B.REPO, B.REF_NOCOMB_REL))))


def test_tau_compares_only_the_data_determined_ends():
    ends = B.data_determined_ends(_ref_nocomb())
    assert set(ends) == {"eta.lo", "epsilon.lo", "epsilon.hi"}        # eta's upper end is the box's; beta, kappa raw
    assert all(v > 0 for v in ends.values())


def test_tau_on_equal_fits_is_its_floor_and_the_condition_holds():
    t = B.tau_compute({"mac": _ref_nocomb(), "a": _ref_nocomb(), "b": _ref_nocomb()})
    assert t["d_dex"] == 0.0 and t["d_loglik"] == 0.0
    assert t["tau_dex"] == 1e-3 and t["tau_loglik"] == 1e-4
    assert t["reference_condition"] is True and t["categorical_differences"] == {}
    assert t["ends_compared"] == ["epsilon.hi", "epsilon.lo", "eta.lo"]


def test_tau_is_five_times_the_largest_pairwise_difference():
    a, b = _ref_nocomb(), _ref_nocomb()
    a["claims"]["epsilon"]["upper"] *= 10 ** 0.002
    b["claims"]["eta"]["lower"] *= 10 ** -0.001
    b["loglik"] += 0.003
    t = B.tau_compute({"mac": _ref_nocomb(), "a": a, "b": b})
    assert t["d_dex"] == pytest.approx(0.002, rel=1e-9)               # the largest pair: a~mac (or a~b) on epsilon.hi
    assert t["tau_dex"] == pytest.approx(0.01, rel=1e-9)
    assert t["d_loglik"] == pytest.approx(0.003, rel=1e-6) and t["tau_loglik"] == pytest.approx(0.015, rel=1e-6)
    assert t["reference_condition"] is True


def test_tau_above_the_ceiling_fails_the_reference_condition():
    a = _ref_nocomb()
    a["claims"]["epsilon"]["lower"] *= 10 ** 0.007                    # 5 x 0.007 = 0.035 > 0.03 dex
    t = B.tau_compute({"mac": _ref_nocomb(), "a": a, "b": _ref_nocomb()})
    assert t["tau_dex"] > B.TAU_CEILING_DEX and t["reference_condition"] is False


def test_a_categorical_difference_fails_the_condition_and_is_named():
    a = _ref_nocomb()
    a["claims"]["eta"]["label"] = "two-sided 95% profile-likelihood interval"   # eta's upper end no longer the box's
    a["claims"]["eta"]["label_info"] = None
    t = B.tau_compute({"mac": _ref_nocomb(), "a": a, "b": _ref_nocomb()})
    assert t["reference_condition"] is False
    assert "eta.hi" not in t["ends_compared"]                         # not on every host: d never reads it
    assert any("eta.hi.box_limited" in f for f in t["categorical_differences"]["a~mac"])


def test_tau_runs_r9s_two_cpu_models():
    assert B.TAU_N_MODELS == 2
    assert list(B.TAU_MODELS)[:2] == ["epyc9634", "epyc7702"]
    assert B.TAU_OPTIONS == ["--delta", "1", "--time-unit", "days", "--no-combinations"]
    assert "tau" in B.PHASE_FUNCS and B.PHASE_FUNCS["tau"] is B.phase_tau


def test_only_p2s_costs_file_may_differ_from_rc1_under_src():
    assert B.code_moved_since_rc1([B.COSTS_REL]) == []
    assert B.code_moved_since_rc1([B.COSTS_REL, "src/sraging/check.py"]) == ["src/sraging/check.py"]


# ---------------------------------------------------------------------------------------------- plants (T060)
def test_the_plants_verdict_needs_every_plant_ok_and_names_code():
    ok = [{"id": "P-b", "expected": "FAIL", "verdict": "FAIL", "ok": True},
          {"id": "self", "expected": "PASS", "verdict": "PASS", "ok": True}]
    prot = [{"id": "Q2 shift", "expected": "FAIL", "verdict": "FAIL", "ok": True}]
    v = B.plants_verdict(ok, prot)
    assert v["status"] == "pass" and v["not_ok"] == [] and v["code"] == [] and (v["n_plants"], v["n_protocol"]) == (2, 1)
    passed_a_must_fail = ok + [{"id": "P-h", "expected": "FAIL", "verdict": "PASS", "ok": False}]
    v = B.plants_verdict(passed_a_must_fail, prot)
    assert v["status"] == "fail" and v["code"] == ["P-h"] and v["not_ok"] == ["P-h"]
    wrong_fields = ok + [{"id": "P-k", "expected": "FAIL", "verdict": "FAIL", "ok": False}]
    v = B.plants_verdict(wrong_fields, prot)
    assert v["status"] == "fail" and v["code"] == [] and v["not_ok"] == ["P-k"]


def test_plants_is_wired_and_refuses_without_an_accepted_tau(monkeypatch, tmp_path):
    assert B.PHASE_FUNCS["plants"] is B.phase_plants
    import json
    fake = tmp_path / "tau.json"
    fake.write_text(json.dumps({"status": "fail", "status_for_acceptance": "acceptance"}))
    monkeypatch.setattr(B, "TAU_RECORD_REL", str(fake))
    with pytest.raises(SystemExit, match="not an accepted pass"):
        B.phase_plants(SimpleNamespace(dev=False))


# ------------------------------------------------------------------------------------- compare_cli, R11 (T061)
def _cmp_row_and_e2e():
    import json
    rec = json.load(open(os.path.join(B.REPO, B.COMPARE_RECORD_REL)))
    row = json.load(open(os.path.join(B.GATE, "compare_cli", f"{rec['arm']}.json")))
    return rec, row, json.load(open(os.path.join(B.REPO, B.E2E_ROW_REL)))["result"]


def test_r11_as_amended_ignores_the_runs_identity_and_nothing_else():
    """Naveh 2026-12-10: the CLI compare result equals e2e_007's except timing and the run's identity (the node's name
    and the reason the git sha is unknown); the CPU model, libraries and every statistic are still compared."""
    import copy
    import gate_008 as G
    _, row, e2e = _cmp_row_and_e2e()
    assert G.same_content(row["result"], e2e) is None
    assert B.compare_cli_verdict(row, e2e)["status"] == "pass"
    for path, value in ((("provenance", "host", "cpu_model"), "AMD EPYC 7702"),
                        (("provenance", "libraries", "jax"), "0.11.0")):
        r = copy.deepcopy(row["result"])
        node = r
        for k in path[:-1]:
            node = node[k]
        if path[-1] in node:
            node[path[-1]] = value
            assert G.same_content(r, e2e) is not None, path
    r = copy.deepcopy(row["result"])
    r["decision"] = "planted"
    assert G.same_content(r, e2e) is not None


def test_the_rejudge_is_refused_when_src_moved_since_the_rows_head():
    assert B.rejudge_problems("b9c21173f9fa4d9018a109258c51bc5da12607a2", "b9c21173f9fa4d9018a109258c51bc5da12607a2") == []
    probs = B.rejudge_problems("d641944", "b9c21173f9fa4d9018a109258c51bc5da12607a2")      # 008's src changes
    assert probs and "src changed" in probs[0]


# ------------------------------------------------------------------------- refs at rc2: clean provenance (T063)
def test_refs_verdict_needs_a_clean_checkout_in_each_references_provenance():
    """The references ship: rc1's two were marked dirty by the run's own tracked writes (the ledger, the first
    reference). The re-run at rc2 fits into a scratch directory with the ledger hidden, and the verdict checks it."""
    import copy
    import json
    fits = {k: json.load(open(os.path.join(B.REPO, rel))) for k, rel, *_ in B.REF_FITS}
    for d in fits.values():
        d["provenance"]["package"]["dirty"] = False
    assert B.refs_verdict(fits)["status"] == "pass"
    bad = copy.deepcopy(fits)
    bad["lead"]["provenance"]["package"]["dirty"] = True
    v = B.refs_verdict(bad)
    assert v["status"] == "fail" and v["checks"]["lead.provenance_clean"] is False
    assert B.CANDIDATE_TAG == "v0.2.0rc3"


def test_phase_refs_writes_its_record_before_any_tracked_output(tmp_path, monkeypatch):
    """rc2's P2 record read development: the references (tracked since rc1) were copied into place before the record
    was written, so the envelope saw the run's own outputs as a dirty tree. The record comes first; the references and
    costs_008.json are written after it."""
    import json
    import subprocess
    for rel in (B.REF_NOCOMB_REL, B.COSTS_REL, os.path.relpath(B.L.MAC_LEDGER, B.REPO)):
        os.makedirs(tmp_path / os.path.dirname(rel), exist_ok=True)
    calls, seen = [], {}

    def git(*a):
        calls.append(a)
        return "abc" if a[0] == "rev-parse" else ""

    def run(cmd, **kw):
        with open(cmd[-1], "w") as f:
            json.dump({"provenance": {"calibrator": {"name": "profile_jax2", "version": "1.0.1"}}}, f)
        return SimpleNamespace(returncode=0, stderr="cost: a planted fit\n")

    def finish(run_, payload, budget=None):
        seen["on_disk_at_record"] = [os.path.exists(tmp_path / rel) for rel in (B.REF_NOCOMB_REL, B.REF_LEAD_REL,
                                                                                B.COSTS_REL)]
        return {**payload, "status": "pass"}

    class Budget:
        capped = False

        def __init__(self, *a):
            pass

        def reached(self):
            return False

    monkeypatch.setattr(B, "REPO", str(tmp_path))
    monkeypatch.setattr(B.L, "MAC_LEDGER", str(tmp_path / os.path.relpath(B.L.MAC_LEDGER, B.REPO)))
    monkeypatch.setattr(B.A3, "git", git)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(B, "start", lambda phase, dev: SimpleNamespace(phase=phase))
    monkeypatch.setattr(B, "finish", finish)
    monkeypatch.setattr(B, "Budget", Budget)
    monkeypatch.setattr(B, "cap_for", lambda phase: 4.8)
    monkeypatch.setattr(B, "refs_verdict", lambda fits: {"status": "pass", "checks": {}})
    monkeypatch.setattr(B, "host_label", lambda: "Apple M5 Pro")
    B.phase_refs(SimpleNamespace(dev=False))
    assert seen["on_disk_at_record"] == [False, False, False]
    assert all(os.path.exists(tmp_path / rel) for rel in (B.REF_NOCOMB_REL, B.REF_LEAD_REL, B.COSTS_REL))
    hide = [a for a in calls if a[0] == "update-index"]
    assert [a[1] for a in hide] == ["--skip-worktree", "--no-skip-worktree"]


# ------------------------------------------------------------------- refs re-judge at rc2 (Naveh 2026-12-10)
#: the commit holding rc2's P2 record as the run wrote it (status pass, labelled development by bb0a191's bug)
RC2_REFS_COMMIT = "bd3f54f"


def _rc2_refs():
    import json
    return json.loads(B.A3.git("show", f"{RC2_REFS_COMMIT}:{B.REFS_RECORD_REL}")), B.A3.git("rev-parse", RC2_REFS_COMMIT)


def test_the_rc2_refs_record_may_be_rejudged_and_each_check_refuses_its_plant():
    """Naveh 2026-12-10, "Re-judge, no refit": (a)-(e) hold for the record at bd3f54f; each planted fault is named."""
    import copy
    prev, rc = _rc2_refs()
    assert prev["status"] == "pass" and prev["status_for_acceptance"] == "development"
    assert B.refs_rejudge_problems(prev, rc, head=RC2_REFS_COMMIT, tag="v0.2.0rc2") == []
    bad = copy.deepcopy(prev)
    bad["references"]["lead"]["sha256"] = "0" * 64
    assert [p[:3] for p in B.refs_rejudge_problems(bad, rc, head=RC2_REFS_COMMIT, tag="v0.2.0rc2")] == ["(b)"]
    bad = copy.deepcopy(prev)
    bad["candidate"]["tag"] = "v0.2.0rc1"
    assert [p[:3] for p in B.refs_rejudge_problems(bad, rc, head=RC2_REFS_COMMIT, tag="v0.2.0rc2")] == ["(a)"]
    bad = copy.deepcopy(prev)
    bad["candidate"]["commit"] = B.A3.git("rev-parse", "bb0a191")          # not where the run started
    assert "(a)" in [p[:3] for p in B.refs_rejudge_problems(bad, rc, head=RC2_REFS_COMMIT, tag="v0.2.0rc2")]
    dev = [dict(e, dev=True) if e.get("note") == B.REFS_LEDGER_NOTE else e for e in B.L.mac_entries()]
    assert [p[:3] for p in B.refs_rejudge_problems(prev, rc, head=RC2_REFS_COMMIT, tag="v0.2.0rc2", entries=dev)] == ["(d)"]
    later = B.A3.git("rev-parse", "bb0a191")
    assert [p[:3] for p in B.refs_rejudge_problems(prev, later, head=RC2_REFS_COMMIT, tag="v0.2.0rc2")] == ["(e)"]
    before = B.refs_rejudge_problems(prev, rc, head="73896a1", tag="v0.2.0rc2")            # the tag: neither the references nor costs yet
    assert [p[:3] for p in before] == ["(b)", "(b)", "(c)"]


def test_refs_rejudge_is_its_own_path(monkeypatch):
    seen = []
    monkeypatch.setattr(B, "phase_refs_rejudge", lambda args: seen.append(args))
    B.phase_refs(SimpleNamespace(dev=False, rejudge=True))
    assert len(seen) == 1


# ------------------------------------------------------------------------------------------- rehearsal (T068)
def test_the_rehearsal_verdict_needs_a_valid_record_a_classified_protocol_and_every_fix_shipped():
    rec = {"fingerprints": {"tester": "a" * 64, "reference": "a" * 64}}
    prot = {"verdict": "PASS", "differences": [], "reference_data_sha256": "a" * 64}
    fixed = {"findings": [{"id": "R01", "class": "DOCS", "fixed_in": "rc3"},
                          {"id": "R02", "class": "CODE", "fixed_in": "rc3"},
                          {"id": "R03", "class": "MODEL"}]}
    v = B.rehearsal_verdict([], prot, rec, fixed)
    assert v["status"] == "pass" and v["findings_by_class"] == {"MODEL": 1, "CODE": 1, "DOCS": 1}
    # plants, each alone: a pending fix, an invalid record, an unclassified protocol difference, a finding without a
    # rules class, a repeated id, a record naming another reference
    pend = {"findings": [{"id": "R01", "class": "DOCS", "fixed_in": None}, {"id": "R02", "class": "MODEL"}]}
    v = B.rehearsal_verdict([], prot, rec, pend)
    assert v["status"] == "fail" and v["fixes_pending"] == ["R01"]
    assert B.rehearsal_verdict(["schema"], prot, rec, fixed)["status"] == "fail"
    bad_prot = {**prot, "verdict": "FAIL", "differences": [{"field": "data_sha256", "layer": "preparation"}]}
    assert B.rehearsal_verdict([], bad_prot, rec, fixed)["status"] == "fail"
    ok_prot = {**bad_prot, "differences": [{"field": "data_sha256", "layer": "preparation", "class": "USER"}]}
    assert B.rehearsal_verdict([], ok_prot, rec, fixed)["status"] == "pass"
    assert B.rehearsal_verdict([], prot, rec, {"findings": [{"id": "R01", "class": "TYPO"}]})["status"] == "fail"
    assert B.rehearsal_verdict([], prot, rec, {"findings": [{"id": "R01", "class": "MODEL"},
                                                            {"id": "R01", "class": "MODEL"}]})["status"] == "fail"
    other = {"fingerprints": {"tester": "a" * 64, "reference": "b" * 64}}
    assert B.rehearsal_verdict([], prot, other, fixed)["status"] == "fail"
    assert B.PHASE_FUNCS["rehearsal"] is B.phase_rehearsal
