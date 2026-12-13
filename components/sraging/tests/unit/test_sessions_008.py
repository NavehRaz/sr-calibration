"""Spec 008's session records, S1-S5 and exit_008.json (tasks T033, T036; FR-024; R17;
contracts/session-record.schema.json). Fixture records only."""
import copy
import json
import os
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import sessions_008 as SS  # noqa: E402

SHA = "a" * 64
T = {f"T{i}": f"2027-01-12T{9 + i:02d}:00:00Z" for i in range(7)}


def rec(pseudonym="bio1", role="biologist", docs="abc1234", **kw):
    r = {
        "schema": "sraging.session/1", "pseudonym": pseudonym, "kind": "human", "role": role, "prior_exposure": "none",
        "os": "macOS 26", "cpu": "Apple M2", "sr_calibration_commit": "1234567", "sraging_commit": "7654321",
        "docs_commit": docs, "t": dict(T), "active_min": 95.0, "wall_min": 140.0,
        "fits": [{"command": "sraging fit-cohort ...", "cpu_s": 2100.0, "wall_s": 2200.0}],
        "questions": [], "checks": {"install": {"verdict": "PASS", "max_dex": 0.0004},
                                    "protocol": {"verdict": "PASS", "max_dex": 0.0007}},
        "reading": {"sentences": "three sentences", "answers": {"q1": "a", "q2": "b", "q3": "c", "q4": "d"},
                    "key_sha256": SHA, "misreadings": []},
        "fingerprints": {"tester": SHA, "reference": SHA}, "observer": "obs", "answerer": "ans"}
    r.update(kw)
    return r


def q(step="install", blocking=False, cls="DOCS", **kw):
    d = {"minute": 12.0, "verbatim": "where is the install line?", "step": step, "to_whom": "answerer", "answered": True,
         "blocking": blocking, "class": cls}
    d.update(kw)
    return d


def s_of(r):
    return SS.recompute_s(r)


# ---------------------------------------------------------------------------------------------- validation
def test_a_fixture_record_validates():
    SS.validate_record(rec())


def test_the_schema_file_is_the_contract_one():
    assert SS.SCHEMA_PATH.endswith("specs/008-interface-release/contracts/session-record.schema.json")
    assert SS.load_schema()["$id"] == "sraging.session/1"


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r.update(age_at_death=12), "age_at_death"),                                   # unknown field
    (lambda r: r["questions"].append(q(cls="USER")), "docs_sentence"),                        # USER needs its sentence
    (lambda r: r["questions"].append(q(cls="BUG")), "BUG"),                                   # class outside the six
    (lambda r: r.update(schema="sraging.session/2"), "sraging.session/2"),
    (lambda r: r["reading"].update(key_sha256="xyz"), "key_sha256"),
    (lambda r: r["reading"].update(misreadings=["r8"]), "r8"),
    (lambda r: r["questions"].append(q(step="other", blocking=True)), "other"),                 # T062 B5
    (lambda r: r["checks"].update(install={"verdict": "FAIL", "max_dex": 0.002, "class": "ENV"}), "fields"),  # B1
    (lambda r: r.update(role="agent2"), "agent2"),
])
def test_invalid_records_are_refused_naming_the_problem(mutate, needle):
    r = rec()
    mutate(r)
    with pytest.raises(SS.SessionRecordError) as e:
        SS.validate_record(r)
    assert needle in str(e.value)


def test_user_question_with_its_docs_sentence_validates():
    SS.validate_record(rec(questions=[q(cls="USER", docs_sentence="Step 2 says: pass --time-unit days.")]))


def test_forbidden_field_rule_numbers_only_in_the_listed_fields():
    """No age, birth or death date, or claim value of the tester's cohort: a number anywhere else is refused."""
    r = rec()
    r["checks"]["protocol"]["adjudication"] = {"median_age": 812.0}
    with pytest.raises(SS.SessionRecordError, match=r"checks\.protocol\.adjudication\.median_age"):
        SS.validate_record(r)
    r2 = rec()
    r2["checks"]["protocol"]["adjudication"] = {"verdict_on_equal_fields": "PASS", "max_dex": 0.01}
    SS.validate_record(r2)                                    # |dex| differences are allowed, values are not


@pytest.mark.parametrize("where", ["notes", "reading.sentences"])
def test_a_date_of_birth_or_death_in_free_text_is_refused(where):
    r = rec()
    text = "the oldest animal was born 2021-03-04"
    if where == "notes":
        r["notes"] = text
    else:
        r["reading"]["sentences"] = text
    with pytest.raises(SS.SessionRecordError, match="date"):
        SS.validate_record(r)


def test_timestamps_are_iso_or_null():
    r = rec()
    r["t"]["T3"] = None
    SS.validate_record(r)
    r["t"]["T3"] = "yesterday"
    with pytest.raises(SS.SessionRecordError, match="T3"):
        SS.validate_record(r)


# ---------------------------------------------------------------------------------------------- S1-S5
def test_all_pass_on_a_clean_session():
    s = s_of(rec())
    assert [s[k] for k in ("S1", "S2", "S3", "S4", "S5")] == ["pass"] * 5
    assert SS.session_passes(rec())


def test_S1_fails_on_a_blocking_assist_at_install_and_not_on_a_nonblocking_question():
    assert s_of(rec(questions=[q("install", blocking=False)]))["S1"] == "pass"
    s = s_of(rec(questions=[q("install", blocking=True)]))
    assert s["S1"] == "fail" and s["S3"] == "pass" and "install" in s["why"]["S1"]
    assert not SS.session_passes(rec(questions=[q("install", blocking=True)]))


def test_S3_fails_on_a_blocking_assist_in_prepare_fit_or_report():
    for step in ("prepare", "fit", "report"):
        s = s_of(rec(questions=[q(step, blocking=True)]))
        assert s["S3"] == "fail" and s["S1"] == "pass", step


def _env(fields, max_dex, host_in_p1=False, cls="ENV"):
    return {"verdict": "FAIL", "max_dex": max_dex, "class": cls, "fields": fields, "host_in_p1": host_in_p1}


def test_S2_install_check_pass_or_an_env_miss_within_003_dex():
    r = rec()
    r["checks"]["install"] = _env(["epsilon.hi"], 0.02)
    SS.validate_record(r)
    s = s_of(r)
    assert s["S2"] == "pass" and "ENV" in s["why"]["S2"] and "0.03" in s["why"]["S2"]    # passes, reported
    r["checks"]["install"]["max_dex"] = 0.05
    assert s_of(r)["S2"] == "fail"
    r["checks"]["install"] = _env(["epsilon.hi"], 0.02, cls="CODE")
    assert s_of(r)["S2"] == "fail"
    r["checks"]["install"] = {"verdict": "NOT RUN", "max_dex": None}
    assert s_of(r)["S2"] == "fail"


def test_S4_pass_or_pass_on_the_equal_fields_after_a_model_adjudication():
    r = rec()
    r["checks"]["protocol"] = {"verdict": "FAIL", "max_dex": 0.2, "class": "MODEL", "preparation_fields_differing": [],
                               "adjudication": {"verdict_on_equal_fields": "PASS"}}
    s = s_of(r)
    assert s["S4"] == "pass" and "MODEL" in s["why"]["S4"]
    r["checks"]["protocol"]["adjudication"] = {"verdict_on_equal_fields": "FAIL"}
    assert s_of(r)["S4"] == "fail"
    r["checks"]["protocol"] = {"verdict": "FAIL", "max_dex": 0.2, "class": "CODE", "adjudication": None}
    assert s_of(r)["S4"] == "fail"
    r["checks"]["protocol"] = {"verdict": "FAIL", "max_dex": 0.2, "preparation_fields_differing": ["delta"],
                               "class": "USER"}
    assert s_of(r)["S4"] == "fail"


@pytest.mark.parametrize("probe,why", [
    (_env(["libraries.jax"], 0.0), "a library outside the lock classed ENV"),
    (_env(["epsilon.hi", "eta.hi.box_limited"], 0.02), "an end within 0.03 dex plus a differing box flag"),
    (_env(["loglik"], None), "a log-likelihood beyond tau_l"),
    (_env(["epsilon.hi"], 0.002, host_in_p1=True), "an end beyond tau on one of P1's own hosts"),
    (_env(["epsilon.hi", "loglik"], 0.002), "an end within 0.03 dex with the log-likelihood beyond tau_l"),
])
def test_S2_env_clause_passes_only_interval_ends_on_a_host_outside_p1(probe, why):
    """sr-naveh T062 B1's probes: each passed S2 before the fix; the ENV clause is interval ends in the numeric layer
    only, each within 0.03 dex, on a host outside P1."""
    r = rec()
    r["checks"]["install"] = probe
    SS.validate_record(r)
    assert s_of(r)["S2"] == "fail", why


@pytest.mark.parametrize("rn", ["r1", "r2", "r3", "r4", "r5", "r6", "r7"])
def test_S5_fails_on_any_misreading(rn):
    r = rec()
    r["reading"]["misreadings"] = [rn]
    s = s_of(r)
    assert s["S5"] == "fail" and rn in s["why"]["S5"] and s["S1"] == "pass"


def test_S5_fails_on_an_empty_answer():
    r = rec()
    r["reading"]["answers"]["q3"] = ""
    assert s_of(r)["S5"] == "fail"


def test_unreached_steps_fail_their_s():
    r = rec()
    r["t"]["T5"] = None
    assert s_of(r)["S3"] == "fail"
    r = rec()
    r["t"]["T1"] = None
    assert s_of(r)["S1"] == "fail"


def test_recorded_s_that_disagrees_with_the_fields_is_refused():
    r = rec(questions=[q("install", blocking=True)], s={"S1": "pass"})
    with pytest.raises(SS.SessionRecordError, match="S1"):
        SS.validate_record(r)


# ---------------------------------------------------------------------------------------------- exit_008.json
def failing(pseudonym, role="computational", docs="abc1234", **kw):
    return rec(pseudonym, role, docs, reading={**rec()["reading"], "misreadings": ["r2"]}, **kw)


def test_exit_met_at_two_passes_within_four():
    ex = SS.exit_record([rec("b1"), rec("c1", "computational")])
    assert ex["status"] == "met" and ex["k"] == 2 and ex["n"] == 2 and ex["denominator"] == "2 of 2"
    assert [s["pass"] for s in ex["sessions"]] == [True, True]
    assert "biologist" in ex["claim"] and "computational" in ex["claim"] and "not a rate" in ex["claim"]
    assert ex["failure_bound_95"] == pytest.approx(1 - 0.05 ** 0.5) and "0.78" in ex["claim"]
    ex = SS.exit_record([failing("b1", "biologist"), rec("c1", "computational"), rec("c2", "computational")])
    assert ex["status"] == "met" and ex["denominator"] == "2 of 3"


def test_exit_not_met_with_fewer_than_two_passes_in_four_and_open_while_still_reachable():
    ex = SS.exit_record([rec("b1"), failing("c1"), failing("c2"), failing("c3")])
    assert ex["status"] == "not met" and ex["k"] == 1 and ex["denominator"] == "1 of 4"
    assert SS.exit_record([failing("b1", "biologist"), failing("c1"), failing("c2")])["status"] == "not met"
    assert SS.exit_record([rec("b1"), failing("c1")])["status"] == "open"


def test_exit_refuses_more_than_four_human_sessions():
    with pytest.raises(SS.SessionRecordError, match="at most 4"):
        SS.exit_record([rec(f"s{i}", "computational") if i else rec("s0") for i in range(5)])


def test_the_first_session_must_be_a_biologist():
    ex = SS.exit_record([rec("c1", "computational"), rec("c2", "computational")])
    assert ex["status"] != "met" and any("first session" in v and "biologist" in v for v in ex["violations"])


def test_no_biologist_passing_claims_two_computational_users_and_reports_the_gui_count():
    ex = SS.exit_record([failing("b1", "biologist", questions=[q("install", blocking=True, cls="MODALITY")]),
                         rec("c1", "computational"), rec("c2", "computational")])
    assert ex["status"] == "met"
    assert ex["claim"].startswith("two computational users") and "GUI question stays open" in ex["claim"]
    g = ex["gui_trigger"]
    assert g["count"] == "1 of 1" and g["fired"] is True and g["biologists_passing"] == 0


def test_gui_trigger_does_not_fire_on_docs_or_code_blocks_or_when_a_biologist_passes():
    ex = SS.exit_record([failing("b1", "biologist", questions=[q("install", blocking=True, cls="DOCS")])])
    assert ex["gui_trigger"]["fired"] is False and ex["gui_trigger"]["count"] == "0 of 1"
    mixed = SS.exit_record([rec("b1"), failing("b2", "biologist", questions=[q("fit", blocking=True, cls="MODALITY")])])
    assert mixed["gui_trigger"]["fired"] is False and mixed["gui_trigger"]["biologists_passing"] == 1


def test_every_session_is_reported_with_its_s_and_classes_and_rehearsals_are_not_counted():
    reh = rec("agent1", "agent", kind="rehearsal")
    ex = SS.exit_record([reh, rec("b1", questions=[q("fit", cls="DOCS"), q("report", cls="MODALITY")]),
                         rec("c1", "computational")])
    assert ex["n"] == 2 and [s["pseudonym"] for s in ex["sessions"]] == ["b1", "c1"]
    assert [s["pseudonym"] for s in ex["rehearsals"]] == ["agent1"]
    s0 = ex["sessions"][0]
    assert s0["S"]["S1"] == "pass" and s0["classes"] == {"DOCS": 1, "MODALITY": 1} and s0["docs_commit"] == "abc1234"
    assert ex["classes"] == {"DOCS": 1, "MODALITY": 1}


def test_two_passes_on_different_docs_commits_report_the_docs_diff_between_them():
    ex = SS.exit_record([rec("b1", docs="aaaaaaa"), rec("c1", "computational", docs="bbbbbbb")])
    d = ex["docs_diffs"]
    assert len(d) == 1 and d[0]["docs_commits"] == ["aaaaaaa", "bbbbbbb"]
    assert d[0]["command"] == "git diff aaaaaaa bbbbbbb -- docs/user README.md"
    same = SS.exit_record([rec("b1"), rec("c1", "computational")])
    assert same["docs_diffs"] == []


def test_exit_is_recomputed_not_read_from_the_recorded_s():
    r = rec("b1", questions=[q("install", blocking=True)])
    r2 = rec("c1", "computational")
    ex = SS.exit_record([r, r2])
    assert ex["sessions"][0]["S"]["S1"] == "fail" and ex["k"] == 1


def test_files_and_cli(tmp_path, capsys):
    d = tmp_path / "sessions"
    d.mkdir()
    for r in (rec("b1"), rec("c1", "computational")):
        (d / f"{r['pseudonym']}.json").write_text(json.dumps(r))
    out = tmp_path / "exit_008.json"
    assert SS.main(["exit", str(d), "--out", str(out)]) == 0
    assert json.load(open(out))["status"] == "met"
    assert SS.main(["validate", str(d / "b1.json")]) == 0
    bad = copy.deepcopy(rec("x1"))
    bad["extra"] = 1
    (d / "x1.json").write_text(json.dumps(bad))
    assert SS.main(["validate", str(d / "x1.json")] ) == 1
    assert "extra" in capsys.readouterr().err


def test_the_failure_bound_is_for_the_actual_k_of_n_and_two_biologists_are_claimed_as_such():
    """T062 S5: 0.78 at 2 of 2, 0.86 at 2 of 3, 0.90 at 2 of 4; two passes of one kind are claimed as that kind."""
    assert [round(SS.failure_bound(2, n), 2) for n in (2, 3, 4)] == [0.78, 0.86, 0.90]
    ex = SS.exit_record([rec("bio1"), rec("bio2")])
    assert ex["status"] == "met" and ex["claim"].startswith("two biologists ran the protocol")
    bad = rec("bio3")
    bad["reading"]["misreadings"] = ["r5"]
    ex = SS.exit_record([rec("bio1"), bad, rec("comp1", role="computational")])
    assert ex["denominator"] == "2 of 3" and "0.86" in ex["claim"]
