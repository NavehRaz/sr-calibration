"""Spec 008's release tooling (tasks T042; FR-017, FR-018; research R14, R15).

    census   the files `git diff v0.1.1..HEAD` adds on sr-calibration's allow-list, flagged in five categories
             (i) unpublished results, (ii) dead links and specs/ markers, (iii) no NOTICE, (iv) no source line for
             tests/data/itp_plus_age0.csv, (v) no terms for presets_legacy; writes census_008.json and census_008.md
    scan     the path scan of an assembled components/ tree: absolute paths, internal files, dead links
    candidate  prints the manifest diff of release candidate N and applies nothing
    from-release  a fresh copy, `uv sync --frozen --extra plots` with an empty UV_CACHE_DIR, then pytest
    record   writes review/release/rcN.json (data-model "Release candidate record")
    sidecar  writes the tau sidecar beside the --no-combinations reference from the frozen [exit] (T065)

sr-calibration's VERSIONS.toml (`$SRAGING_CODE5/sr_methods_release/VERSIONS.toml`) is read, never written: that
repository belongs to the methods session, so every edit of it is theirs (or this session's after Naveh's OK).
Nothing here fits. The census reads file contents from the git object database at `head`, not the working tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RELEASE_DIR = os.path.join(ROOT, "specs", "008-interface-release", "review", "release")
BASE = "v0.1.1"                       # the last released tag
TAG_PREFIX = "v0.2.0rc"
CATEGORIES = ("i", "ii", "iii", "iv", "v")
#: "R2" as ITP's recalibration run, not a citation of a research decision or a prereg item (main session's change:
#: "research R2", "PREREG_C R2" and "Appendix A R2" name plan sections, not results)
CONTENT_PATTERNS = (("R2", r"(?<!research )(?<!PREREG_C )(?<!Appendix A )\bR2\b"), ("2026-11-11_J100", r"2026-11-11_J100"), ("itp_analysis", r"itp_analysis"),
                    ("recal/", r"recal/"), ("Rapa", r"Rapa"), ("C2009", r"C2009"))
#: category (i) by path; the first matching pattern names the file
PATH_PATTERNS = (("gate_007/", r"(^|/)gate_007/"),
                 ("007 records", r"^tests/acceptance/results/(.*/)?[^/]*_007[^/]*(/|$)"),
                 ("006b records", r"^tests/acceptance/results/(.*/)?[^/]*006b[^/]*(/|$)"),
                 ("interventions.tex", r"(^|/)interventions\.tex$"),
                 ("docs/algorithms/main.pdf", r"^docs/algorithms/main\.pdf$"))
NOTICE_NAMES = ("NOTICE", "NOTICE.md", "NOTICE.txt")
ABS_PATH = re.compile(r"/Users/|/home/labs/")
INTERNAL_DIRS = ("specs", ".claude", "review")
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
ARCHIVE = "tests/data/itp_plus_age0.csv"
LEGACY = "src/sraging/data/presets_legacy"
#: files held back because a held-back file is what they test or read (Naveh 2026-12-09, T043: 007's tools are held
#: back; a unit test of a held-back tool, or a tool that only reads held-back records, cannot run from the release)
FOLLOW_ON_EXCLUDES = {
    "tests/unit/test_acceptance_007.py": "imports tools/acceptance_007.py (held back)",
    "tests/unit/test_e2e_007.py": "imports tools/e2e_007.py (held back)",
    "tests/unit/test_gate_007.py": "imports tools/gate_007.py (held back)",
    "tests/unit/test_nullcell_007.py": "imports tools/nullcell_007.py (held back)",
    "tools/evidence_007.py": "reads only 007's held-back records",
}
#: the candidate's exclude globs for whole held-back record sets (checked to match exactly the census's files)
EXCLUDE_GLOBS = ("tests/acceptance/results/gate_007/**", "tests/acceptance/results/*_007.json",
                 "tests/acceptance/results/*_007_*.json", "tests/acceptance/rules_007.toml",
                 "tests/acceptance/test_results_007.py")
#: what spec 008 adds to sraging's allow-list in sr-calibration: the user pages and the NOTICE (FR-015, FR-017 iii)
RELEASE_PATHS_ADDED = ("docs/user", "NOTICE")


class ReleaseError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ the manifest
def default_manifest():
    root = os.environ.get("SRAGING_CODE5")
    if not root:
        raise ReleaseError("SRAGING_CODE5 is not set; it names the lab folder holding sr_methods_release/VERSIONS.toml")
    return os.path.join(root, "sr_methods_release", "VERSIONS.toml")


def load_manifest(path):
    """The parsed VERSIONS.toml and its sha256. Opened read-only; nothing in this module writes it."""
    if not os.path.isfile(path):
        raise ReleaseError(f"VERSIONS.toml not found at {path}")
    with open(path, "rb") as f:
        raw = f.read()
    return tomllib.loads(raw.decode()), hashlib.sha256(raw).hexdigest()


def _component(manifest, cid="sraging"):
    for c in manifest.get("component", []):
        if c.get("id") == cid:
            return c
    raise ReleaseError(f"VERSIONS.toml has no component {cid!r}")


def _glob_re(g):
    out, i = "", 0
    while i < len(g):
        if g.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif g.startswith("**", i):
            out, i = out + ".*", i + 2
        elif g[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif g[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(g[i]), i + 1
    return re.compile("^" + out + "$")


def _allowed(path, comp):
    if not any(path == p or path.startswith(p.rstrip("/") + "/") for p in comp.get("paths", [])):
        return False
    return not any(_glob_re(g).match(path) for g in comp.get("exclude", []))


# ------------------------------------------------------------------------------------------------ git
def _git(repo, *args, text=True):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=text)
    if r.returncode != 0:
        err = r.stderr if text else r.stderr.decode(errors="replace")
        raise ReleaseError(f"git {' '.join(args)} failed in {repo}: {err.strip()}")
    return r.stdout


def planned(comp):
    """The component as the candidate will ship it: the manifest's paths plus RELEASE_PATHS_ADDED (the census covers
    what will ship, not only what shipped at v0.1.1)."""
    paths = list(comp.get("paths", []))
    return {**comp, "paths": paths + [p for p in RELEASE_PATHS_ADDED if p not in paths]}


def census_files(repo, manifest_path, base=BASE, head="HEAD"):
    manifest, _ = load_manifest(manifest_path)
    comp = planned(_component(manifest))
    names = _git(repo, "diff", "--name-only", "--diff-filter=d", f"{base}..{head}").splitlines()
    return sorted(n for n in names if _allowed(n, comp))


def _tree(repo, head):
    return set(_git(repo, "ls-tree", "-r", "--name-only", head).splitlines())


def _show(repo, head, path):
    raw = subprocess.run(["git", "-C", repo, "show", f"{head}:{path}"], capture_output=True).stdout
    if b"\0" in raw:
        return None
    try:
        return raw.decode()
    except UnicodeDecodeError:
        return None


_COMMENT = re.compile(r"<!--.*?-->")


def _strip_comments(line: str) -> str:
    return _COMMENT.sub("", line)


def _dead_links(text, here, tree):
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        for target in LINK.findall(line):
            if re.match(r"^(?:[a-z][a-z0-9+.-]*:|#)", target, re.I):
                continue
            t = os.path.normpath(os.path.join(os.path.dirname(here), target.split("#")[0])).replace(os.sep, "/")
            if t not in tree and not any(x.startswith(t.rstrip("/") + "/") for x in tree):
                out.append((target, n))
    return out


#: how many lines after the one naming the file still belong to its note (a NOTICE paragraph under its heading, a
#: SOURCE.md section under its heading)
NOTE_SPAN = 8


def _has_line(repo, head, tree, candidates, needle, words):
    """A note naming `needle` with one of `words` in its own line or the NOTE_SPAN lines after it (main session's
    change: NOTICE and tests/data/SOURCE.md put the terms in the paragraph under the heading that names the file)."""
    for c in candidates:
        if c in tree:
            lines = (_show(repo, head, c) or "").splitlines()
            for i, ln in enumerate(lines):
                if needle in ln and any(w in " ".join(lines[i:i + 1 + NOTE_SPAN]).lower() for w in words):
                    return True
    return False


# ------------------------------------------------------------------------------------------- (i)'s decision groups
#: Category (i) flags hundreds of files; Naveh decides per group (T043), each group's decision applying to its files.
#: The first group whose pattern matches a file holds it.
GROUPS = (
    ("r2-results", "results computed on ITP R2's arms or fits (the unpublished ITP recalibration study): parity "
                   "against R2, the e2e Rapamycin arm, the R2 pins and theta_C from R2's C2010_M fit, and the README, "
                   "LaTeX and PDF text quoting them",
     r"(^|/)gate_007/(parity|e2e)(/|_)|(^|/)(parity|e2e|census|nullgen)_007\.json$|(^|/)gate_007/nullcell_design\.json$"
     r"|^README\.md$|^docs/algorithms/(main\.pdf|sections/interventions\.tex)$|^divergences/register\.toml$"
     r"|(^|/)compare_cli_008\.json$|(^|/)gate_008/compare_cli(/|_)"),
    ("007-synthetic", "spec 007's other records: the null cell (cohorts drawn from theta_C) and the K1-K3 controls, "
                      "their ledgers and rules, and 007's results test",
     r"(^|/)gate_007/|(^|/)[a-z0-9_]+_007(_[a-z]+)?\.(json|png)$|(^|/)rules_007\.toml$|(^|/)test_results_007\.py$"),
    ("006b-records", "spec 006b's records: G1 (spec 001's panel), G2 (ITP J100 references), G3 (synthetic cohorts), "
                     "the pilots, and their ledgers",
     r"(^|/)gate_006b/|_006b\.json$"),
    ("007-tools", "spec 007's tools and unit tests that name R2 arms or read R2's records",
     r"^tools/[a-z0-9_]+_007\.py$|^tests/unit/test_[a-z0-9_]+_007\.py$"),
    ("008-code", "spec 008's own tools, tests and records (the census names its patterns and the held-back files; "
                 "the CLI compare call names its arm)",
     r"^tools/[a-z0-9_]+_008\.py$|^tests/unit/test_[a-z0-9_]*(008|cli_compare|gate_008)[a-z0-9_]*\.py$"
     r"|^tests/acceptance/results/[a-z0-9_]+_008\.json$"),
    ("citations", "source and register lines that only cite a research decision named R2 or a code path (no result)",
     r"^src/"),
)


def group_of(path) -> str:
    for gid, _desc, rx in GROUPS:
        if re.search(rx, path):
            return gid
    return "other"


def expand_decisions(res) -> dict:
    """{file: decision} for (i): a per-file decision wins over its group's (census_008.json `group_decisions`)."""
    by_group = res.get("group_decisions") or {}
    per_file = res.get("decisions") or {}
    files = sorted({x["file"] for x in res["flagged"]["i"]})
    return {f: per_file.get(f) or by_group.get(group_of(f)) for f in files}


# ------------------------------------------------------------------------------------------------ the census
def census(repo, manifest_path, base=BASE, head="HEAD"):
    manifest, msha = load_manifest(manifest_path)
    comp = planned(_component(manifest))
    files = census_files(repo, manifest_path, base, head)
    tree = _tree(repo, head)
    flagged = {c: [] for c in CATEGORIES}
    for f in files:
        for name, rx in PATH_PATTERNS:
            if re.search(rx, f):
                flagged["i"].append({"file": f, "pattern": name, "where": "path", "line": None})
                break
        text = _show(repo, head, f)
        if text is None:
            continue
        for name, rx in CONTENT_PATTERNS:
            for n, ln in enumerate(text.splitlines(), 1):
                if re.search(rx, ln):
                    flagged["i"].append({"file": f, "pattern": name, "where": "content", "line": n})
                    break
    # (ii) README's and the user docs' dead links and specs/ references (at head, whether or not changed). A link is
    # dead when its target will not ship (main session's change: specs/ exists in the repository, never in the
    # release); a specs/ path in the visible text is flagged, while one inside an HTML comment (a verify marker, kept
    # and disclosed in TESTS.md, FR-017 ii) is not.
    shipped = {t for t in tree if _allowed(t, comp)}
    for f in sorted(t for t in tree if t == "README.md" or (t.startswith("docs/user/") and t.endswith(".md"))):
        text = _show(repo, head, f) or ""
        for target, n in _dead_links(text, f, shipped):
            flagged["ii"].append({"file": f, "pattern": f"dead link: {target}", "where": "content", "line": n})
        for n, ln in enumerate(text.splitlines(), 1):
            visible = _strip_comments(ln)
            if "specs/" in visible and not LINK.search(visible):
                flagged["ii"].append({"file": f, "pattern": "specs/ in the visible text", "where": "content", "line": n})
    # (iii) the NOTICE
    if not any(n in tree for n in NOTICE_NAMES):
        flagged["iii"].append({"file": "NOTICE", "pattern": "no NOTICE", "where": "tree", "line": None})
    # (iv) the source line of the archive CSV
    docs = NOTICE_NAMES + ("README.md", "tests/data/README.md", "tests/data/SOURCE.md", "tests/data/SOURCES.md")
    if ARCHIVE in tree and _allowed(ARCHIVE, comp) and not _has_line(repo, head, tree, docs, "itp_plus_age0.csv", ("source",)):
        flagged["iv"].append({"file": ARCHIVE, "pattern": "no source line", "where": "tree", "line": None})
    # (v) the terms of presets_legacy
    legacy_docs = NOTICE_NAMES + ("README.md", "src/sraging/data/README.md")
    for f in sorted(t for t in tree if t.startswith(LEGACY) and _allowed(t, comp)):
        if not _has_line(repo, head, tree, legacy_docs, "presets_legacy", ("terms", "licen")):
            flagged["v"].append({"file": f, "pattern": "no terms", "where": "tree", "line": None})
    return {"schema": "sraging.census/1", "base": base, "head": head, "head_commit": _git(repo, "rev-parse", head).strip(),
            "manifest": "VERSIONS.toml", "manifest_sha256": msha, "n_files": len(files), "files": files,
            "flagged": flagged, "decisions": {f: "" for f in sorted({x["file"] for x in flagged["i"]})}}


def write_census(res, out_dir):
    """census_008.json and census_008.md (a decision table, decision column empty for Naveh)."""
    os.makedirs(out_dir, exist_ok=True)
    jp, mp = os.path.join(out_dir, "census_008.json"), os.path.join(out_dir, "census_008.md")
    with open(jp, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    lines = ["# Release census (spec 008, FR-017)", "",
             f"Files: `git diff {res['base']}..{res['head']}` ({res['head_commit'][:12]}) on the allow-list minus the "
             f"excludes: {res['n_files']}. Category (i) needs a decision per file: exclude or release.", "",
             "## Category (i) by decision group", "",
             "| Group | Files | What it holds | Examples | Decision |", "|---|---|---|---|---|"]
    groups = {}
    for x in res["flagged"]["i"]:
        groups.setdefault(group_of(x["file"]), set()).add(x["file"])
    desc = {g: d for g, d, _ in GROUPS} | {"other": "not matched by any group: decide per file"}
    gd = res.get("group_decisions") or {}
    for g in [g for g, *_ in GROUPS] + ["other"]:
        if g in groups:
            ex = ", ".join(sorted(groups[g])[:3]) + (", ..." if len(groups[g]) > 3 else "")
            lines.append(f"| {g} | {len(groups[g])} | {desc[g]} | {ex} | {gd.get(g) or ''} |")
    lines += ["", "## Every flagged file", "", "| File | Category | Pattern | Decision |", "|---|---|---|---|"]
    for cat in CATEGORIES:
        by_file = {}
        for x in res["flagged"][cat]:
            by_file.setdefault(x["file"], []).append(x["pattern"])
        for file, pats in by_file.items():
            lines.append(f"| {file} | {cat} | {'; '.join(pats)} |  |")
    with open(mp, "w") as f:
        f.write("\n".join(lines) + "\n")
    return jp, mp


# ------------------------------------------------------------------------------------------------ the path scan
def excepted(rel, exceptions) -> str | None:
    """The reason `rel` is excepted: its exact path's entry, else the first fnmatch pattern (a key with *, ? or [) that
    matches it (rc2's scan, 2026-12-10: every stored result under one provenance rule); None if it is not."""
    import fnmatch
    if rel in exceptions:
        return exceptions[rel]
    return next((why for pat, why in exceptions.items() if any(c in pat for c in "*?[") and fnmatch.fnmatch(rel, pat)),
                None)


def scan(components_dir, exceptions=None):
    exceptions = exceptions or {}
    findings = []
    base = os.path.abspath(components_dir)
    for dirpath, dirs, names in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git"))
        for n in sorted(names):
            full = os.path.join(dirpath, n)
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            found = []
            if any(part in INTERNAL_DIRS for part in rel.split("/")[:-1]):
                found.append(("internal file", "under specs/, .claude/ or review/", None))
            try:
                raw = open(full, "rb").read()
            except OSError:
                continue
            if b"\0" not in raw:
                try:
                    text = raw.decode()
                except UnicodeDecodeError:
                    text = ""
                for i, ln in enumerate(text.splitlines(), 1):
                    if ABS_PATH.search(ln):
                        found.append(("absolute path", ln.strip()[:120], i))
                        break
                if rel.endswith(".md"):
                    for i, ln in enumerate(text.splitlines(), 1):
                        for target in LINK.findall(ln):
                            if re.match(r"^(?:[a-z][a-z0-9+.-]*:|#)", target, re.I):
                                continue
                            if not os.path.exists(os.path.join(dirpath, target.split("#")[0])):
                                found.append(("dead link", target, i))
            for kind, detail, line in found:
                f = {"file": rel, "kind": kind, "detail": detail, "line": line}
                why = excepted(rel, exceptions)
                if why is not None:
                    f["exception"] = why
                findings.append(f)
    return {"findings": findings, "clean": not [f for f in findings if "exception" not in f]}


# ------------------------------------------------------------------------------------------------ the candidate
def candidate(n, manifest_path, census=None, tag_prefix=TAG_PREFIX):
    """The manifest diff of release candidate `n` (a dict, with its printable `text`); applies nothing."""
    if isinstance(census, (str, os.PathLike)):
        census = json.load(open(census))
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ReleaseError(f"candidate number must be a positive integer, got {n!r}")
    manifest, _ = load_manifest(manifest_path)
    comp = _component(manifest)
    tag = f"{tag_prefix}{n}"
    paths_added = [p for p in RELEASE_PATHS_ADDED if p not in comp.get("paths", [])]
    decisions = expand_decisions(census) if census and census.get("flagged") else (census or {}).get("decisions", {})
    exclude_added = sorted({f for f, d in decisions.items() if d == "exclude"} | set(FOLLOW_ON_EXCLUDES)
                           - set(comp.get("exclude", [])))
    text = ["[[component]] id = \"sraging\"", f"- ref = \"{comp.get('ref')}\"", f"+ ref = \"{tag}\""]
    text += [f"+ paths  += [\"{p}\"]" for p in paths_added]
    text += [f"+ exclude += [\"{e}\"]" for e in exclude_added]
    return {"tag": tag, "ref": {"from": comp.get("ref"), "to": tag}, "paths_added": paths_added,
            "exclude_added": exclude_added, "text": "\n".join(text)}


def print_candidate(d):
    print(d["text"])
    print("\nNothing is applied. The methods session (or this one after Naveh's OK) then runs, in sr-calibration:")
    print(f"  git -C <sraging> tag {d['tag']}; edit VERSIONS.toml as above; python assemble.py code; "
          "tools/release_008.py scan components/; git commit (local; Naveh pushes)")


# ------------------------------------------------------------------------------------------------ from-release
def parse_pytest(out):
    r = {"passed": 0, "skipped": 0, "failed": 0, "errors": 0, "not_passing": []}
    for ln in out.splitlines():
        m = re.match(r"^SKIPPED \[\d+\] (\S+): (.*)$", ln)
        if m:
            r["not_passing"].append({"test": m.group(1), "status": "skipped", "reason": m.group(2)})
        m = re.match(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$", ln)
        if m:
            r["not_passing"].append({"test": m.group(2), "status": m.group(1).lower(), "reason": m.group(3) or ""})
    summary = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed|skipped|errors?)\b", ln)]
    if summary:
        for k, word in re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", summary[-1]):
            key = {"passed": "passed", "failed": "failed", "skipped": "skipped"}.get(word, "errors")
            r[key] = int(k)
    return r


def from_release(candidate_dir, work_dir, run=False):
    """A fresh copy of the candidate, a fresh UV_CACHE_DIR, `uv sync --frozen --extra plots`, then pytest.
    `run=False` only builds and returns the plan."""
    work = os.path.abspath(work_dir)
    if os.path.exists(work) and os.listdir(work):
        raise ReleaseError(f"from-release: {work} is not empty; the run needs a fresh directory and an empty uv cache")
    os.makedirs(work, exist_ok=True)
    cache = os.path.join(work, "uv-cache")
    os.makedirs(cache)
    workdir = os.path.join(work, "candidate")
    shutil.copytree(candidate_dir, workdir, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv"))
    # COLUMNS: pytest's summary keeps each reason whole; --continue-on-collection-errors: one module that cannot load
    # in a release copy is listed, not the end of the run (sr-calibration's TESTS.md does the same; rc2, 2026-12-10)
    env = {"UV_CACHE_DIR": cache, "COLUMNS": "400"}
    commands = [["uv", "sync", "--frozen", "--extra", "plots"],
                ["uv", "run", "--frozen", "--extra", "plots", "pytest", "-q", "-rsfE", "-p", "no:cacheprovider",
                 "--continue-on-collection-errors"]]
    plan = {"workdir": workdir, "env": env, "commands": commands}
    if not run:
        return plan
    import resource
    full_env = {**os.environ, **env}
    cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    out = ""
    for c in commands:
        p = subprocess.run(c, cwd=workdir, env=full_env, capture_output=True, text=True)
        out = p.stdout
        if p.returncode != 0 and c[1] == "sync":
            raise ReleaseError(f"from-release: `{' '.join(c)}` failed: {(p.stderr or '')[-400:]}")
    cpu1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    plan["result"] = {**parse_pytest(out), "cpu_s": (cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime)}
    return plan


# ------------------------------------------------------------------------------------------------ record rcN
def record(n, out_dir=RELEASE_DIR, *, sraging_tag, sraging_commit, sr_calibration_commit, manifest_diff, census_sha256,
           path_scan, from_release, pushed):
    name = n if isinstance(n, str) else f"rc{n}"
    if not re.fullmatch(r"rc[0-9]+", str(name)):
        raise ReleaseError(f"release candidate name must be rcN (rc1, rc2, ...), got {n!r}")
    if not isinstance(census_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", census_sha256):
        raise ReleaseError("release candidate record: census_sha256 must be 64 hex characters")
    if not isinstance(pushed, dict) or not isinstance(pushed.get("pushed"), bool) or \
            (pushed["pushed"] and not pushed.get("date")):
        raise ReleaseError("release candidate record: pushed must be {pushed: bool, date: Naveh's date when pushed}")
    rec = {"schema": "sraging.release-candidate/1", "name": name, "sraging_tag": sraging_tag,
           "sraging_commit": sraging_commit, "sr_calibration_commit": sr_calibration_commit,
           "manifest_diff": manifest_diff, "census_sha256": census_sha256, "path_scan": path_scan,
           "from_release": from_release, "pushed": pushed}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    return rec


# ---------------------------------------------------------------------------------------- the tau sidecar (T065)
RULES_REL = os.path.join("tests", "acceptance", "rules_008.toml")
TAU_REL = os.path.join("tests", "acceptance", "results", "tau_008.json")
REF_NOCOMB_REL = os.path.join("examples", "results", "itp_c2016_het3_control_female_ref_nocomb.json")
TAU_RULE = "tau = max(1e-3 dex, 5 d), tau_l = max(1e-4 nats, 5 d_l), over P1's hosts (spec 008 R9)"


def tau_sidecar(rules: dict, tau_record: dict, ref_path: str) -> dict:
    """T065: the install check's tolerance beside the reference (`<stem>.tau.json`, schema sraging.tau/1, read by
    sraging.check.tau_source). From the frozen [exit] only: refused unless [exit] is frozen, tau_008.json is an accepted
    pass whose tau and tau_l equal [exit.tau]'s, and the reference is the one [exit.references] pins and P1 measured."""
    from sraging.check import TAU_SCHEMA
    ex = rules.get("exit") or {}
    if ex.get("frozen") is not True:
        raise ReleaseError("tau sidecar: rules_008.toml [exit] is not frozen (T064, Naveh's OK, first)")
    if tau_record.get("status") != "pass" or tau_record.get("status_for_acceptance") != "acceptance":
        raise ReleaseError("tau sidecar: tau_008.json is not an accepted pass")
    t = ex.get("tau") or {}
    for k in ("tau_dex", "tau_loglik"):
        if t.get(k) != tau_record.get(k):
            raise ReleaseError(f"tau sidecar: [exit.tau].{k} {t.get(k)!r} is not tau_008.json's {tau_record.get(k)!r}")
    with open(ref_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    pinned = ((ex.get("references") or {}).get("nocomb") or {}).get("sha256")
    if sha != pinned:
        raise ReleaseError(f"tau sidecar: {ref_path} (sha256 {sha[:12]}) is not the reference [exit.references] pins "
                           f"({str(pinned)[:12]})")
    if (tau_record.get("mac") or {}).get("sha256") != sha:
        raise ReleaseError("tau sidecar: P1 measured tau against another reference than this one")
    hosts = [f"mac: {tau_record['mac']['host']}"] + [
        f"{m}: {v['cpu_model']} ({str(v['host']).split('.')[0]})" for m, v in (tau_record.get("wexac") or {}).items()]
    return {"schema": TAU_SCHEMA, "reference_sha256": sha, "tau_dex": t["tau_dex"], "tau_loglik": t["tau_loglik"],
            "d_dex": tau_record["d_dex"], "d_loglik": tau_record["d_loglik"], "hosts": hosts, "rule": TAU_RULE,
            "record": TAU_REL.replace(os.sep, "/")}


def write_tau_sidecar(repo=ROOT, ref_rel=REF_NOCOMB_REL, rules_rel=RULES_REL, tau_rel=TAU_REL) -> str:
    """Writes the sidecar beside the reference (T065) and returns its path."""
    from sraging.check import tau_sidecar_path
    with open(os.path.join(repo, rules_rel), "rb") as f:
        rules = tomllib.load(f)
    with open(os.path.join(repo, tau_rel)) as f:
        rec = json.load(f)
    ref = os.path.join(repo, ref_rel)
    side = tau_sidecar(rules, rec, ref)
    out = tau_sidecar_path(ref)
    with open(out, "w") as f:
        json.dump(side, f, indent=1)
        f.write("\n")
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("--repo", default=ROOT)
    c.add_argument("--manifest")
    c.add_argument("--out", default=RELEASE_DIR)
    s = sub.add_parser("scan")
    s.add_argument("dir")
    s.add_argument("--exceptions", help="JSON file {file: reason}")
    k = sub.add_parser("candidate")
    k.add_argument("n", type=int)
    k.add_argument("--manifest")
    k.add_argument("--census")
    f = sub.add_parser("from-release")
    f.add_argument("candidate_dir")
    f.add_argument("work_dir")
    f.add_argument("--run", action="store_true")
    r = sub.add_parser("record")
    r.add_argument("n")
    r.add_argument("fields", help="JSON file with the record's fields")
    r.add_argument("--out", default=RELEASE_DIR)
    sub.add_parser("sidecar", help="T065: the tau sidecar beside the --no-combinations reference, from the frozen [exit]")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "census":
            res = census(a.repo, a.manifest or default_manifest())
            jp, mp = write_census(res, a.out)
            print(f"census: {res['n_files']} files; " + ", ".join(f"({c}) {len(res['flagged'][c])}" for c in CATEGORIES)
                  + f"\nwrote {jp}\nwrote {mp}")
        elif a.cmd == "scan":
            res = scan(a.dir, json.load(open(a.exceptions)) if a.exceptions else None)
            for x in res["findings"]:
                print(f"{x['file']}: {x['kind']}: {x['detail']}" + (f" [exception: {x['exception']}]" if "exception" in x else ""))
            print("scan clean" if res["clean"] else "scan FAILED")
            return 0 if res["clean"] else 1
        elif a.cmd == "candidate":
            print_candidate(candidate(a.n, a.manifest or default_manifest(), census=a.census))
        elif a.cmd == "from-release":
            plan = from_release(a.candidate_dir, a.work_dir, run=a.run)
            print(json.dumps(plan, indent=1))
        elif a.cmd == "record":
            n = a.n if a.n.startswith("rc") else int(a.n)
            record(n, a.out, **json.load(open(a.fields)))
        elif a.cmd == "sidecar":
            print(f"wrote {write_tau_sidecar()}")
    except ReleaseError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
