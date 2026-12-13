"""Spec 008's session records, S1-S5 and `exit_008.json` (tasks T036; FR-024; research R17; data-model "Session record").

    validate_record(rec)         # schema + forbidden-field rule + recorded S agreeing with the fields; raises
    recompute_s(rec)             # {"S1".."S5": "pass"|"fail", "why": {...}} from the fields alone
    exit_record(records)         # exit_008.json's content from a list of records, in session order

Pure functions over dicts. The pre-registered rules (spec.md "Pre-registered rules") are encoded here:
- S1 no blocking assist at `install` and `sraging --help` reached (T1); S2 the install check passes, or (on a host
  outside P1, `host_in_p1` false) fails only on interval ends in the numeric layer, each within 0.03 dex, classed ENV
  and reported (sr-naveh T062 B1: a log-likelihood beyond tau_l, a categorical field or a library fails S2); S3 no
  blocking assist at prepare, fit or report, and the report made (T4, T5);
  S4 the protocol check passes, or passes on the fields equal across hosts after a MODEL adjudication
  (`checks.protocol.class == "MODEL"` and `adjudication.verdict_on_equal_fields == "PASS"`); S5 no misreading r1-r7 and
  the four answers written. A blocking question at step `check` fails S2 and at step `reading` fails S5; the schema
  refuses a blocking question at step `other` (T062 B5), so every blocking assist lands on an S.
- The exit passes at 2 passing human sessions within at most 4 (rehearsals are not counted); the first human session
  must be a biologist (else the exit is not met and the violation is listed).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import sys

import jsonschema

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCHEMA_PATH = os.path.join(ROOT, "specs", "008-interface-release", "contracts", "session-record.schema.json")
SCHEMA = "sraging.exit/1"
TAU_ENV = 0.03
#: an interval end as check names it (eta.lo, epsilon.hi, rbar_over_eta.lo); not *.box_limited, *.shape or loglik
_END = re.compile(r"^[a-z_]+\.(lo|hi)$")
MAX_SESSIONS, NEEDED = 4, 2
STEP_S = {"install": "S1", "check": "S2", "prepare": "S3", "fit": "S3", "report": "S3", "reading": "S5"}
#: numbers are allowed only at these paths (the forbidden-field rule); an adjudication may carry |dex| differences
NUMERIC_OK = re.compile(r"^(active_min|wall_min|fits\.\d+\.(cpu_s|wall_s)|questions\.\d+\.minute|"
                        r"checks\.(install|protocol)\.max_dex|checks\.protocol\.adjudication\..*dex)$")
DATE_IN_TEXT = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


class SessionRecordError(ValueError):
    pass


def load_schema():
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def _walk(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _walk(v, f"{path}.{i}" if path else str(i))
    else:
        yield path, x


def validate_record(rec) -> None:
    """Raise SessionRecordError listing every problem; return None when the record is valid."""
    problems = []
    v = jsonschema.Draft202012Validator(load_schema())
    for e in sorted(v.iter_errors(rec), key=lambda e: list(map(str, e.absolute_path))):
        where = ".".join(map(str, e.absolute_path)) or "(record)"
        problems.append(f"{where}: {e.message}")
    if isinstance(rec, dict) and rec.get("schema") != "sraging.session/1":
        problems.append(f"unknown schema {rec.get('schema')!r}; this reads sraging.session/1")
    if isinstance(rec, dict):
        for path, val in _walk(rec):
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not NUMERIC_OK.match(path):
                problems.append(f"forbidden number at {path}: only the listed numeric fields may hold numbers "
                                f"(no age, date or claim value of the tester's cohort)")
            if isinstance(val, str) and not path.startswith("t.") and DATE_IN_TEXT.search(val) \
                    and path.split(".")[0] in ("notes", "reading", "questions", "checks", "s"):
                problems.append(f"forbidden date at {path}: a birth or death date of the tester's cohort may not be recorded")
        for k, tv in (rec.get("t") or {}).items():
            if isinstance(tv, str):
                try:
                    dt.datetime.fromisoformat(tv.replace("Z", "+00:00"))
                except ValueError:
                    problems.append(f"t.{k}: {tv!r} is not an ISO time")
    if not problems and isinstance(rec.get("s"), dict):
        want = recompute_s(rec)
        for k in ("S1", "S2", "S3", "S4", "S5"):
            if rec["s"].get(k) is not None and rec["s"][k] != want[k]:
                problems.append(f"s.{k}: recorded {rec['s'][k]!r} but the fields give {want[k]!r}")
    if problems:
        raise SessionRecordError(f"session record {rec.get('pseudonym', '?') if isinstance(rec, dict) else '?'}: "
                                 + "; ".join(problems))


def recompute_s(rec) -> dict:
    s, why = {}, {}
    blocking = {}
    for q in rec.get("questions", []):
        if q.get("blocking") and q.get("step") in STEP_S:
            blocking.setdefault(STEP_S[q["step"]], []).append(q["step"])
    t = rec.get("t", {})
    # S1
    if blocking.get("S1"):
        s["S1"], why["S1"] = "fail", "blocking assist at install"
    elif t.get("T1") is None:
        s["S1"], why["S1"] = "fail", "install not reached (T1 not set)"
    else:
        s["S1"], why["S1"] = "pass", "installed from the docs, no blocking assist at install"
    # S2
    ins = rec["checks"]["install"]
    if blocking.get("S2"):
        s["S2"], why["S2"] = "fail", "blocking assist at check"
    elif ins["verdict"] == "PASS":
        s["S2"], why["S2"] = "pass", "install check PASS"
    elif (ins["verdict"] == "FAIL" and ins.get("class") == "ENV" and ins.get("host_in_p1") is False
          and ins.get("fields") and all(_END.match(f) for f in ins["fields"])
          and ins.get("max_dex") is not None and ins["max_dex"] <= TAU_ENV):
        s["S2"], why["S2"] = "pass", (f"ENV miss on interval ends only ({', '.join(ins['fields'])}), each within "
                                      f"{TAU_ENV} dex, on a CPU outside P1's hosts (reported)")
    else:
        s["S2"], why["S2"] = "fail", f"install check {ins['verdict']}" + (f" ({ins.get('class')})" if ins.get("class") else "")
    # S3
    if blocking.get("S3"):
        s["S3"], why["S3"] = "fail", f"blocking assist at {', '.join(sorted(set(blocking['S3'])))}"
    elif t.get("T4") is None or t.get("T5") is None:
        s["S3"], why["S3"] = "fail", "own fit or report not reached (T4 or T5 not set)"
    else:
        s["S3"], why["S3"] = "pass", "own cohort fitted and its report made, no blocking assist"
    # S4
    pr = rec["checks"]["protocol"]
    adj = pr.get("adjudication") or {}
    if pr["verdict"] == "PASS":
        s["S4"], why["S4"] = "pass", "protocol check PASS"
    elif pr["verdict"] == "FAIL" and pr.get("class") == "MODEL" and adj.get("verdict_on_equal_fields") == "PASS":
        s["S4"], why["S4"] = "pass", "MODEL adjudication: passes on the fields equal across hosts"
    else:
        s["S4"], why["S4"] = "fail", f"protocol check {pr['verdict']}" + (f" ({pr.get('class')})" if pr.get("class") else "")
    # S5
    rd = rec["reading"]
    empty = [q for q, a in rd["answers"].items() if not str(a).strip()]
    if blocking.get("S5"):
        s["S5"], why["S5"] = "fail", "blocking assist at reading"
    elif rd["misreadings"]:
        s["S5"], why["S5"] = "fail", "misreadings " + ", ".join(rd["misreadings"])
    elif empty or not rd["sentences"].strip():
        s["S5"], why["S5"] = "fail", "the reading is not written: " + (", ".join(empty) or "sentences")
    else:
        s["S5"], why["S5"] = "pass", "no misreading r1-r7"
    s["why"] = why
    return s


def session_passes(rec) -> bool:
    s = recompute_s(rec)
    return all(s[k] == "pass" for k in ("S1", "S2", "S3", "S4", "S5"))


def _classes(rec):
    c = {}
    for q in rec.get("questions", []):
        c[q["class"]] = c.get(q["class"], 0) + 1
    for k in ("install", "protocol"):
        cl = rec["checks"][k].get("class")
        if cl:
            c[cl] = c.get(cl, 0) + 1
    return dict(sorted(c.items()))


def _modality_blocked(rec):
    return any(q.get("blocking") and q["class"] == "MODALITY" for q in rec.get("questions", [])) \
        or any(rec["checks"][k].get("class") == "MODALITY" for k in ("install", "protocol"))


def _summary(rec):
    s = recompute_s(rec)
    return {"pseudonym": rec["pseudonym"], "role": rec["role"], "prior_exposure": rec["prior_exposure"],
            "docs_commit": rec["docs_commit"], "sraging_commit": rec["sraging_commit"],
            "S": {k: s[k] for k in ("S1", "S2", "S3", "S4", "S5")}, "why": s["why"],
            "pass": all(s[k] == "pass" for k in ("S1", "S2", "S3", "S4", "S5")), "classes": _classes(rec),
            "active_min": rec["active_min"], "wall_min": rec["wall_min"]}


def failure_bound(k, n, level=0.95) -> float | None:
    """The one-sided Clopper-Pearson upper bound on the failure rate after k passes in n sessions (T062 S5a: 0.78 at 2
    of 2, 0.86 at 2 of 3, 0.90 at 2 of 4)."""
    from scipy.stats import beta
    f = n - k
    return None if n == 0 else (1.0 if k == 0 else float(beta.ppf(level, f + 1, k)))


def exit_record(records) -> dict:
    """The content of exit_008.json from records in session order (validated here)."""
    for r in records:
        validate_record(r)
    human = [r for r in records if r["kind"] == "human"]
    rehearsals = [r for r in records if r["kind"] == "rehearsal"]
    if len(human) > MAX_SESSIONS:
        raise SessionRecordError(f"exit: {len(human)} human sessions; the rule allows at most {MAX_SESSIONS}")
    sess = [_summary(r) for r in human]
    k, n = sum(s["pass"] for s in sess), len(sess)
    violations = []
    if human and human[0]["role"] != "biologist":
        violations.append("the first session must be a biologist (a wet-lab biologist who does not program daily)")
    if human and not any(r["role"] == "computational" for r in human):
        violations.append("no computational lab member has run a session yet (mix rule; reported, not gating)")
    gating = [v for v in violations if v.startswith("the first")]
    if k >= NEEDED and not gating:
        status = "met"
    elif k + (MAX_SESSIONS - n) < NEEDED:
        status = "not met"
    else:
        status = "open" if not gating else "not met"
    bios = [(r, s) for r, s in zip(human, sess) if r["role"] == "biologist"]
    blocked = sum(1 for r, _ in bios if _modality_blocked(r))
    bio_pass = sum(1 for _, s in bios if s["pass"])
    gui = {"biologists": len(bios), "blocked_by_modality": blocked, "count": f"{blocked} of {len(bios)}",
           "biologists_passing": bio_pass, "fired": blocked >= 1 and bio_pass == 0}
    passers = [r for r, s in zip(human, sess) if s["pass"]]
    diffs = []
    for a, b in zip(passers, passers[1:]):
        if a["docs_commit"] != b["docs_commit"]:
            diffs.append({"between": [a["pseudonym"], b["pseudonym"]], "docs_commits": [a["docs_commit"], b["docs_commit"]],
                          "command": f"git diff {a['docs_commit']} {b['docs_commit']} -- docs/user README.md"})
    classes = {}
    for s in sess:
        for c, v in s["classes"].items():
            classes[c] = classes.get(c, 0) + v
    denominator = f"{k} of {n}"
    bound = failure_bound(k, n)
    rate = (f"{denominator} sessions; not a rate: the one-sided 95 % failure bound for {denominator} is "
            f"{bound:.2f}" if bound is not None else f"{denominator} sessions")
    if status == "met":
        roles = {r["role"] for r in passers}
        if "biologist" not in roles:
            claim = (f"two computational users ran the protocol from the docs alone ({rate}); "
                     f"no biologist passed, so the GUI question stays open (biologists blocked by MODALITY: {gui['count']})")
        elif roles == {"biologist"}:
            claim = f"two biologists ran the protocol from the docs alone ({rate})"
        else:
            claim = (f"two named kinds of user ran the protocol from the docs alone: a {' and a '.join(sorted(roles))} "
                     f"({rate})")
    elif status == "not met":
        claim = f"not met: {denominator} sessions passed; the classified record is reported and Naveh decides"
    else:
        claim = f"open: {denominator} sessions so far"
    return {"schema": SCHEMA, "status": status, "k": k, "n": n, "denominator": denominator, "failure_bound_95": bound,
            "rule": f"{NEEDED} passing sessions within at most {MAX_SESSIONS}", "sessions": sess,
            "rehearsals": [_summary(r) for r in rehearsals], "classes": dict(sorted(classes.items())),
            "gui_trigger": gui, "docs_diffs": diffs, "violations": violations, "claim": claim}


def load_dir(path):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(path, "*.json")))]

    def first_t(r):
        ts = [v for v in (r.get("t") or {}).values() if isinstance(v, str)]
        return min(ts) if ts else "~"
    return sorted(recs, key=first_t)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate session records and write exit_008.json.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("files", nargs="+")
    e = sub.add_parser("exit")
    e.add_argument("dir")
    e.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "validate":
            bad = 0
            for f in a.files:
                try:
                    validate_record(json.load(open(f)))
                    print(f"ok {f}")
                except SessionRecordError as ex:
                    bad += 1
                    print(f"refused {f}: {ex}", file=sys.stderr)
            return 1 if bad else 0
        ex = exit_record(load_dir(a.dir))
    except SessionRecordError as err:
        print(f"refused: {err}", file=sys.stderr)
        return 1
    text = json.dumps(ex, indent=1)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(f"exit {ex['status']}: {ex['denominator']}; {ex['claim']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
