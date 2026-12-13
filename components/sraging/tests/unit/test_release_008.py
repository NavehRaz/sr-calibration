"""Spec 008's release tooling (tasks T041, T042 code; FR-017, FR-018; R14, R15): the census, the path scan, the
candidate's manifest diff and the from-release commands. Fixture trees only: a temporary git repository and a fake
VERSIONS.toml. Never the real sr-calibration; nothing runs a build."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import release_008 as RL  # noqa: E402

MANIFEST = '''[release]
name = "sr-calibration"
version = "0.1.0"

[[component]]
id = "sraging"
kind = "code"
repo = "~/code/sraging"
ref = "v0.1.1"
paths = ["src", "pyproject.toml", "README.md", "docs/algorithms", "examples", "tests", "tools"]
exclude = ["tests/acceptance/results/exit_005.json", "**/__pycache__/**"]
dest = "components/sraging"

[[component]]
id = "paper"
kind = "code"
paths = ["paper"]
exclude = []
dest = "components/paper"
'''


def git(cwd, *a):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True,
                   capture_output=True)


def commit(repo, msg="more"):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write(root, rel, text, mode="w"):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, mode) as f:
        f.write(text)


@pytest.fixture
def tree(tmp_path):
    """A repository tagged v0.1.1, then a commit adding one file per flagged category."""
    repo = tmp_path / "sraging"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    write(repo, "README.md", "# sraging\nsee [docs](docs/user/install.md)\n")
    write(repo, "src/a.py", "x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "v0.1.1")
    git(repo, "tag", "v0.1.1")
    write(repo, "README.md", "# sraging\nsee [docs](docs/user/install.md) and [gone](docs/user/missing.md)\n"
                             "internal: specs/008-interface-release/spec.md\n")
    write(repo, "docs/user/install.md", "Install it.\n")
    write(repo, "src/study.py", "# fitted on the ITP R2 release\n")
    write(repo, "src/jpath.py", "P = '2026-11-11_J100_C2021'\n")
    write(repo, "src/it.py", "root = 'itp_analysis'\n")
    write(repo, "src/rc.py", "d = 'recal/out'\n")
    write(repo, "src/rapa.py", "g = 'C2009_M_Rapa_mid'\n")
    write(repo, "tests/acceptance/results/e2e_007.json", "{}\n")
    write(repo, "tests/acceptance/results/gate_007/rec.json", "{}\n")
    write(repo, "tests/acceptance/results/gate_006b/g3/row.json", "{}\n")
    write(repo, "tests/acceptance/results/x_006b.json", "{}\n")
    write(repo, "docs/algorithms/interventions.tex", "text\n")
    write(repo, "docs/algorithms/main.pdf", b"%PDF-1.4 \x00\x01 R2", "wb")
    write(repo, "tests/acceptance/results/exit_005.json", "R2 study\n")          # excluded: not flagged
    write(repo, "specs/x.md", "R2 study\n")                                      # not on the allow-list
    write(repo, "src/clean.py", "y = 2\n")
    write(repo, "tests/data/itp_plus_age0.csv", "age,event\n1,1\n")
    write(repo, "src/sraging/data/presets_legacy.json", "{}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "work")
    manifest = tmp_path / "code5" / "sr_methods_release" / "VERSIONS.toml"
    os.makedirs(manifest.parent)
    manifest.write_text(MANIFEST)
    return repo, str(manifest)


def flagged(res, cat):
    return {f["file"]: f for f in res["flagged"][cat]}


# --------------------------------------------------------------------------------------------------- the census
def test_file_set_is_git_diff_on_the_allow_list_minus_the_excludes(tree):
    repo, man = tree
    files = RL.census_files(str(repo), man, base="v0.1.1", head="HEAD")
    assert "src/study.py" in files and "README.md" in files
    assert "docs/user/install.md" in files      # the planned allow-list: the candidate adds docs/user (main session)
    assert "specs/x.md" not in files                                                 # outside the allow-list
    assert "tests/acceptance/results/exit_005.json" not in files                      # excluded
    assert files == sorted(files)


def test_each_category_is_flagged_with_the_pattern_that_flagged_it(tree):
    repo, man = tree
    res = RL.census(str(repo), man)
    i = flagged(res, "i")
    assert i["src/study.py"]["pattern"] == "R2" and i["src/study.py"]["where"] == "content"
    assert i["src/jpath.py"]["pattern"] == "2026-11-11_J100"
    assert i["src/it.py"]["pattern"] == "itp_analysis"
    assert i["src/rc.py"]["pattern"] == "recal/"
    assert i["src/rapa.py"]["pattern"] in ("Rapa", "C2009")
    assert {f["pattern"] for f in res["flagged"]["i"] if f["file"] == "src/rapa.py"} == {"Rapa", "C2009"}
    assert i["tests/acceptance/results/e2e_007.json"]["where"] == "path"
    assert i["tests/acceptance/results/gate_007/rec.json"]["pattern"] == "gate_007/"
    assert i["tests/acceptance/results/gate_006b/g3/row.json"]["pattern"] == "006b records"
    assert i["tests/acceptance/results/x_006b.json"]["pattern"] == "006b records"
    assert i["docs/algorithms/interventions.tex"]["pattern"] == "interventions.tex"
    assert i["docs/algorithms/main.pdf"]["pattern"] == "docs/algorithms/main.pdf"
    assert "src/clean.py" not in i and "tests/acceptance/results/exit_005.json" not in i and "specs/x.md" not in i
    ii = {(f["file"], f["pattern"]) for f in res["flagged"]["ii"]}
    assert ("README.md", "dead link: docs/user/missing.md") in ii and ("README.md", "specs/ in the visible text") in ii
    assert not any("install.md" in p for _, p in ii)                                   # a live link is not flagged
    assert [f["pattern"] for f in res["flagged"]["iii"]] == ["no NOTICE"]
    assert [f["file"] for f in res["flagged"]["iv"]] == ["tests/data/itp_plus_age0.csv"]
    assert [f["file"] for f in res["flagged"]["v"]] == ["src/sraging/data/presets_legacy.json"]


def test_notice_source_line_and_terms_clear_iii_iv_v(tree):
    repo, man = tree
    write(repo, "NOTICE", "sraging\nitp_plus_age0.csv source: NIA ITP, public MPD record.\n"
                          "presets_legacy terms: public values from published tables.\n")
    commit(repo)
    res = RL.census(str(repo), man)
    assert res["flagged"]["iii"] == [] and res["flagged"]["iv"] == [] and res["flagged"]["v"] == []
    write(repo, "NOTICE", "sraging\n")
    commit(repo)
    res = RL.census(str(repo), man)
    assert res["flagged"]["iii"] == [] and len(res["flagged"]["iv"]) == 1 and len(res["flagged"]["v"]) == 1


def test_census_writes_the_json_and_a_decision_table_with_an_empty_decision_column(tree, tmp_path):
    repo, man = tree
    out = tmp_path / "out"
    res = RL.census(str(repo), man)
    jp, mp = RL.write_census(res, str(out))
    assert os.path.basename(jp) == "census_008.json" and os.path.basename(mp) == "census_008.md"
    j = json.load(open(jp))
    assert j["schema"] == "sraging.census/1" and j["manifest_sha256"] == sha(man) and j["base"] == "v0.1.1"
    assert j["decisions"] == {f["file"]: "" for f in j["flagged"]["i"]}
    md = open(mp).read()
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and "src/study.py" in ln]
    assert len(rows) == 1 and rows[0].rstrip().endswith("|  |")                         # Decision cell empty
    assert "| File | Category | Pattern | Decision |" in md


def test_the_manifest_is_unchanged_after_every_command(tree, tmp_path):
    repo, man = tree
    before = sha(man)
    res = RL.census(str(repo), man)
    RL.write_census(res, str(tmp_path / "o"))
    comp = tmp_path / "components"
    write(comp, "sraging/a.py", "x\n")
    RL.scan(str(comp))
    RL.candidate(1, man, census=res, tag_prefix="v0.2.0rc")
    assert sha(man) == before
    assert RL.main(["census", "--repo", str(repo), "--manifest", man, "--out", str(tmp_path / "o2")]) == 0
    assert RL.main(["candidate", "1", "--manifest", man, "--census", str(tmp_path / "o2" / "census_008.json")]) == 0
    assert sha(man) == before


def test_census_refuses_a_missing_manifest_and_an_unset_code5_by_name(tree, monkeypatch):
    repo, man = tree
    with pytest.raises(RL.ReleaseError, match="VERSIONS.toml"):
        RL.census(str(repo), man + ".nope")
    monkeypatch.delenv("SRAGING_CODE5", raising=False)
    with pytest.raises(RL.ReleaseError, match="SRAGING_CODE5"):
        RL.default_manifest()


def test_the_tool_has_no_write_to_the_manifest_a_static_check():
    src = open(os.path.join(REPO, "tools", "release_008.py")).read()
    assert "VERSIONS.toml" in src
    for bad in ('"w"', "'w'", '"a"', "'a'", "write_text", "os.replace", "shutil.move"):
        for ln in src.splitlines():
            if "manifest" in ln.lower() and bad in ln:
                pytest.fail(f"possible manifest write: {ln}")


# --------------------------------------------------------------------------------------------------- the path scan
def test_scan_flags_absolute_paths_internal_files_and_dead_links(tmp_path):
    comp = tmp_path / "components"
    write(comp, "sraging/ok.py", "x = 1\n")
    write(comp, "sraging/abs.py", "P = '/Users/someone/code/x'\n")
    write(comp, "sraging/lab.py", "P = '/home/labs/alon/x'\n")
    write(comp, "sraging/specs/008/spec.md", "internal\n")
    write(comp, "sraging/.claude/settings.json", "{}\n")
    write(comp, "sraging/review/r.json", "{}\n")
    write(comp, "sraging/docs/a.md", "[x](b.md) [y](nope.md) [z](https://example.org) [w](#top)\n")
    write(comp, "sraging/docs/b.md", "ok\n")
    write(comp, "sraging/bin.dat", b"\x00\xff/Users/x", "wb")                            # binary: not read
    res = RL.scan(str(comp))
    got = {(f["file"], f["kind"]) for f in res["findings"]}
    assert ("sraging/abs.py", "absolute path") in got and ("sraging/lab.py", "absolute path") in got
    assert ("sraging/specs/008/spec.md", "internal file") in got
    assert ("sraging/.claude/settings.json", "internal file") in got
    assert ("sraging/review/r.json", "internal file") in got
    assert ("sraging/docs/a.md", "dead link") in got
    assert not any(f["file"] in ("sraging/ok.py", "sraging/docs/b.md", "sraging/bin.dat") for f in res["findings"])
    assert sum(1 for f in res["findings"] if f["kind"] == "dead link") == 1             # only nope.md
    assert res["clean"] is False


def test_scan_exceptions_are_named_and_a_clean_tree_is_clean(tmp_path):
    comp = tmp_path / "components"
    write(comp, "sraging/abs.py", "P = '/Users/someone/code/x'\n")
    res = RL.scan(str(comp), exceptions={"sraging/abs.py": "a test of the scan itself"})
    assert res["clean"] is True and res["findings"][0]["exception"] == "a test of the scan itself"
    write(comp, "t/ok.py", "x\n")
    assert RL.scan(str(tmp_path / "components" / "t"))["clean"] is True


def test_a_scan_exception_may_be_a_pattern_and_names_only_what_it_matches(tmp_path):
    """rc2 (2026-12-10): one provenance rule for every stored result. A pattern key excepts the files it matches; a code
    file beside them is still a finding; an exact key still wins."""
    comp = tmp_path / "sraging"
    write(comp, "tests/acceptance/results/a_008.json", '{"root": "/Users/someone/x"}\n')
    write(comp, "tests/acceptance/results/gate_008/b.json", '{"root": "/home/labs/x"}\n')
    write(comp, "tools/c.py", "P = '/Users/someone/x'\n")
    exc = {"tests/acceptance/results/*": "provenance", "tools/d.py": "exact"}
    res = RL.scan(str(comp), exceptions=exc)
    assert [(f["file"], f.get("exception")) for f in res["findings"]] == [
        ("tests/acceptance/results/a_008.json", "provenance"), ("tests/acceptance/results/gate_008/b.json", "provenance"),
        ("tools/c.py", None)]
    assert res["clean"] is False
    assert RL.excepted("tools/d.py", exc) == "exact" and RL.excepted("tools/e.py", exc) is None


# --------------------------------------------------------------------------------------------------- the candidate
def test_candidate_prints_the_manifest_diff_and_applies_nothing(tree, capsys):
    repo, man = tree
    res = RL.census(str(repo), man)
    res["decisions"] = {"src/study.py": "exclude", "src/jpath.py": "release", "src/rc.py": "exclude"}
    before = open(man).read()
    d = RL.candidate(2, man, census=res)
    assert d["tag"] == "v0.2.0rc2"
    assert d["ref"] == {"from": "v0.1.1", "to": "v0.2.0rc2"}
    assert d["paths_added"] == ["docs/user", "NOTICE"]
    assert d["exclude_added"] == sorted(["src/rc.py", "src/study.py", *RL.FOLLOW_ON_EXCLUDES])
    assert "ref" in d["text"] and "v0.2.0rc2" in d["text"] and "docs/user" in d["text"]
    RL.print_candidate(d)
    out = capsys.readouterr().out
    assert "v0.1.1" in out and "v0.2.0rc2" in out and "docs/user" in out and "src/study.py" in out
    assert open(man).read() == before


def test_candidate_does_not_re_add_paths_and_refuses_a_bad_number(tree):
    repo, man = tree
    with pytest.raises(RL.ReleaseError, match="candidate"):
        RL.candidate(0, man, census={"decisions": {}})
    text = open(man).read().replace('"README.md", "docs/algorithms"',
                                    '"README.md", "docs/user", "NOTICE", "docs/algorithms"')
    open(man, "w").write(text)
    assert RL.candidate(1, man, census={"decisions": {}})["paths_added"] == []


# --------------------------------------------------------------------------------------------------- from-release
def test_from_release_builds_its_commands_with_a_fresh_uv_cache_and_a_frozen_sync(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append((list(cmd), kw))
        return subprocess.CompletedProcess(cmd, 0, stdout="12 passed, 2 skipped in 5.0s\n", stderr="")

    monkeypatch.setattr(RL.subprocess, "run", fake_run)
    src = tmp_path / "candidate"
    write(src, "pyproject.toml", "[project]\nname='x'\n")
    plan = RL.from_release(str(src), str(tmp_path / "work"), run=True)
    cmds = [c for c, _ in calls]
    assert ["uv", "sync", "--frozen", "--extra", "plots"] in cmds
    sync_kw = [kw for c, kw in calls if c[:2] == ["uv", "sync"]][0]
    cache = sync_kw["env"]["UV_CACHE_DIR"]
    assert cache.startswith(str(tmp_path / "work")) and os.listdir(cache) == []         # fresh and empty
    assert sync_kw["cwd"] == plan["workdir"] and os.path.exists(os.path.join(plan["workdir"], "pyproject.toml"))
    assert any(c[:3] == ["uv", "run", "--frozen"] and "pytest" in c for c in cmds)
    pyt_kw = [kw for c, kw in calls if "pytest" in c][0]
    assert pyt_kw["env"]["UV_CACHE_DIR"] == cache                                       # the same fresh cache
    assert "--continue-on-collection-errors" in [c for c in cmds if "pytest" in c][0]   # a module that cannot load
    assert pyt_kw["env"]["COLUMNS"] == "400"                                            # is listed; reasons whole
    assert plan["result"]["passed"] == 12 and plan["result"]["skipped"] == 2


def test_from_release_without_run_builds_but_executes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(RL.subprocess, "run", lambda *a, **k: pytest.fail("nothing may run"))
    src = tmp_path / "candidate"
    write(src, "pyproject.toml", "x\n")
    plan = RL.from_release(str(src), str(tmp_path / "work"), run=False)
    assert plan["commands"][0] == ["uv", "sync", "--frozen", "--extra", "plots"]
    assert plan["env"]["UV_CACHE_DIR"].startswith(str(tmp_path / "work"))


def test_pytest_summary_lists_each_skip_and_failure_with_its_reason():
    out = ("SKIPPED [1] tests/unit/test_a.py:12: needs the lab share\n"
           "SKIPPED [2] tests/unit/test_b.py:3: no WEXAC\n"
           "FAILED tests/unit/test_c.py::test_x - AssertionError: nope\n"
           "ERROR tests/unit/test_d.py - ModuleNotFoundError: no module named 'jax'\n"
           "== 1 failed, 40 passed, 3 skipped, 1 error in 9.0s ==\n")
    r = RL.parse_pytest(out)
    assert (r["passed"], r["skipped"], r["failed"], r["errors"]) == (40, 3, 1, 1)
    reasons = {x["test"]: x["reason"] for x in r["not_passing"]}
    assert reasons["tests/unit/test_a.py:12"] == "needs the lab share"
    assert reasons["tests/unit/test_c.py::test_x"].startswith("AssertionError")
    assert "ModuleNotFoundError" in reasons["tests/unit/test_d.py"]


# --------------------------------------------------------------------------------------------------- record rcN
def test_record_writes_rcN_json_with_the_data_model_fields(tmp_path):
    rec = RL.record(3, out_dir=str(tmp_path), sraging_tag="v0.2.0rc3", sraging_commit="abc1234",
                    sr_calibration_commit="def5678", manifest_diff={"paths_added": ["docs/user"]},
                    census_sha256="0" * 64, path_scan={"findings": [], "clean": True},
                    from_release={"passed": 10, "skipped": 1, "not_passing": [], "cpu_s": 12.0},
                    pushed={"pushed": False, "date": None})
    p = tmp_path / "rc3.json"
    j = json.load(open(p))
    assert j == rec and j["schema"] == "sraging.release-candidate/1" and j["name"] == "rc3"
    assert {"sraging_tag", "sraging_commit", "sr_calibration_commit", "manifest_diff", "census_sha256", "path_scan",
            "from_release", "pushed"} <= set(j)


def test_record_refuses_a_missing_field_a_bad_name_and_unknown_pushed_keys(tmp_path):
    ok = dict(sraging_tag="v0.2.0rc1", sraging_commit="abc1234", sr_calibration_commit="def5678", manifest_diff={},
              census_sha256="0" * 64, path_scan={}, from_release={}, pushed={"pushed": True, "date": "2027-01-02"})
    with pytest.raises(RL.ReleaseError, match="rc"):
        RL.record("two", out_dir=str(tmp_path), **ok)
    with pytest.raises(RL.ReleaseError, match="census_sha256"):
        RL.record(1, out_dir=str(tmp_path), **{**ok, "census_sha256": "short"})
    with pytest.raises(RL.ReleaseError, match="pushed"):
        RL.record(1, out_dir=str(tmp_path), **{**ok, "pushed": {"pushed": True}})       # a push needs Naveh's date
    with pytest.raises(TypeError):
        RL.record(1, out_dir=str(tmp_path), **ok, extra=1)


def test_a_note_under_its_heading_clears_iv_and_v(tree):
    """The repository's own layout: NOTICE names presets_legacy in a heading and states its terms in the paragraph
    below; tests/data/SOURCE.md names itp_plus_age0.csv in a heading and its source below. A heading far from any
    terms line still flags."""
    repo, man = tree
    write(repo, "NOTICE", "sraging\n\n2. Legacy presets: src/sraging/data/presets_legacy/\n\n"
                          "   Byte copies of SRK's tables. SRK is MIT-licensed. The terms of the datasets are not "
                          "recorded.\n")
    write(repo, "tests/data/SOURCE.md", "# Source of the test data\n\n## `itp_plus_age0.csv`\n\n"
                                        "The public example plus one planted row.\n- **Origin:** MPD, as in "
                                        "examples/data/SOURCE.md.\n")
    commit(repo)
    res = RL.census(str(repo), man)
    assert res["flagged"]["iv"] == [] and res["flagged"]["v"] == []
    write(repo, "NOTICE", "sraging\n\n2. Legacy presets: src/sraging/data/presets_legacy/\n" + "\n" * 12 +
                          "terms elsewhere\n")
    commit(repo)
    assert len(RL.census(str(repo), man)["flagged"]["v"]) == 1


def test_the_candidate_adds_the_user_pages_and_the_notice_and_the_census_covers_them(tree):
    """The NOTICE ships only if the allow-list names it: the candidate's diff adds docs/user and NOTICE, and the census
    reads the planned allow-list, so a flagged pattern in a user page or the NOTICE is seen."""
    repo, man = tree
    d = RL.candidate(1, man)
    assert d["paths_added"] == ["docs/user", "NOTICE"] and '+ paths  += ["NOTICE"]' in d["text"]
    write(repo, "NOTICE", "sraging\nfitted on the R2 release\n")
    commit(repo)
    assert "NOTICE" in RL.census_files(str(repo), man)
    assert "NOTICE" in flagged(RL.census(str(repo), man), "i")


def test_r2_citations_do_not_flag_and_groups_hold_the_real_ones(tree):
    """'research R2', 'PREREG_C R2' and 'Appendix A R2' cite plan sections; 'R2's arm' names ITP's run."""
    repo, man = tree
    write(repo, "src/cite.py", '"""Spec 006b T005 (research R2; data-model)."""\n# jax2 PREREG_C R2\n# Appendix A R2\n')
    commit(repo)
    assert "src/cite.py" not in flagged(RL.census(str(repo), man), "i")
    assert RL.group_of("tests/acceptance/results/gate_007/parity/C2009_M_Rapa_mid.json") == "r2-results"
    assert RL.group_of("tests/acceptance/results/closure_007_start.json") == "007-synthetic"
    assert RL.group_of("tests/acceptance/results/gate_006b/g3/x.json") == "006b-records"
    assert RL.group_of("tools/census_007.py") == "007-tools" and RL.group_of("tools/release_008.py") == "008-code"
    assert RL.group_of("tools/unknown.py") == "other"
    res = {"flagged": {"i": [{"file": "tools/census_007.py"}, {"file": "tools/x.py"}]},
           "group_decisions": {"007-tools": "exclude"}, "decisions": {"tools/x.py": "release"}}
    assert RL.expand_decisions(res) == {"tools/census_007.py": "exclude", "tools/x.py": "release"}


def test_a_link_into_specs_is_dead_in_the_release_and_a_comment_marker_is_kept(tree):
    """specs/ exists in the repository but never ships: a link into it is dead in the release; a verify marker inside
    an HTML comment (kept and disclosed, FR-017 ii) is not flagged."""
    repo, man = tree
    write(repo, "specs/001/spec.md", "# spec\n")
    write(repo, "README.md", "# sraging\n([spec 001](specs/001/spec.md))\n"
                             "n <!-- verify:specs/001/x.json:n:d -->3<!-- /verify --> cohorts\n")
    commit(repo)
    ii = {(f["pattern"], f["line"]) for f in RL.census(str(repo), man)["flagged"]["ii"]}
    assert ("dead link: specs/001/spec.md", 2) in ii
    assert not any(line == 3 for _, line in ii)


def test_008s_own_records_go_with_its_code_and_the_cli_compare_record_is_held_back():
    """The census record lists the held-back files' names (so it matches the patterns): it is one of 008's records,
    released with its code; the CLI compare record reruns R2's arm and stays with the R2 results (Naveh 2026-12-09)."""
    assert RL.group_of("tests/acceptance/results/census_008.json") == "008-code"
    assert RL.group_of("tests/acceptance/results/f0_008.json") == "008-code"
    assert RL.group_of("tests/acceptance/results/compare_cli_008.json") == "r2-results"
    assert RL.group_of("tests/acceptance/results/gate_008/compare_cli/arm.json") == "r2-results"


def test_the_candidate_excludes_every_file_its_group_decision_excludes(tree):
    """Naveh decides per group (T043): the manifest diff's excludes are the expanded decisions, a file's own decision
    winning over its group's."""
    repo, man = tree
    census = {"flagged": {"i": [{"file": "tests/acceptance/results/gate_007/rec.json"}, {"file": "tools/census_007.py"},
                                {"file": "tests/acceptance/results/x_006b.json"}]},
              "group_decisions": {"007-synthetic": "exclude", "007-tools": "exclude", "006b-records": "release"},
              "decisions": {"tools/census_007.py": "release"}}
    d = RL.candidate(1, man, census=census)
    assert d["exclude_added"] == sorted(["tests/acceptance/results/gate_007/rec.json", *RL.FOLLOW_ON_EXCLUDES])


# ---------------------------------------------------------------------------------------- the tau sidecar (T065)
def _exit_rules(frozen):
    import tomllib
    rules = tomllib.load(open(os.path.join(REPO, "specs", "008-interface-release", "review", "exit_draft_008.toml"),
                              "rb"))
    rules["exit"]["frozen"] = frozen
    return rules


def test_the_tau_sidecar_is_refused_until_exit_is_frozen():
    rec = json.load(open(os.path.join(REPO, RL.TAU_REL)))
    with pytest.raises(RL.ReleaseError, match="not frozen"):
        RL.tau_sidecar(_exit_rules(False), rec, os.path.join(REPO, RL.REF_NOCOMB_REL))


def test_the_tau_sidecar_from_the_frozen_exit_is_read_by_check(tmp_path):
    import shutil
    from sraging.check import tau_sidecar_path, tau_source
    rec = json.load(open(os.path.join(REPO, RL.TAU_REL)))
    ref = tmp_path / "ref.json"
    shutil.copy2(os.path.join(REPO, RL.REF_NOCOMB_REL), ref)
    side = RL.tau_sidecar(_exit_rules(True), rec, str(ref))
    assert side["schema"] == "sraging.tau/1" and side["record"] == "tests/acceptance/results/tau_008.json"
    assert (side["tau_dex"], side["tau_loglik"]) == (rec["tau_dex"], rec["tau_loglik"]) and len(side["hosts"]) == 3
    open(tau_sidecar_path(str(ref)), "w").write(json.dumps(side))
    t = tau_source(str(ref))
    assert t["source"] == "sidecar" and (t["tau_dex"], t["tau_loglik"]) == (rec["tau_dex"], rec["tau_loglik"])


def test_the_tau_sidecar_refuses_another_tau_or_another_reference(tmp_path):
    rec = json.load(open(os.path.join(REPO, RL.TAU_REL)))
    rules = _exit_rules(True)
    rules["exit"]["tau"]["tau_dex"] = 0.002
    with pytest.raises(RL.ReleaseError, match="tau_dex"):
        RL.tau_sidecar(rules, rec, os.path.join(REPO, RL.REF_NOCOMB_REL))
    other = tmp_path / "other.json"
    other.write_text("{}")
    with pytest.raises(RL.ReleaseError, match="is not the reference"):
        RL.tau_sidecar(_exit_rules(True), rec, str(other))
