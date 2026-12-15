"""The report's content: every displayed number, with its value, its text and its source (spec 008 FR-004 to FR-007;
research R5, R6; contracts/report.md; data-model "Report", "Numbers file").

    prep = prepare("fit.json", ["data.csv"])       # reads the result and its CSV(s); the CSV check refuses a mismatch
    content = build(prep, created_at=..., report_sraging=...)

`content["numbers"]` maps each dotted key (`cohort.n`, `claims.eta.lo`, `leverage.top.id`, `kappa_ends.lo`,
`cmp.lambda`, ...) to `{value, text, source}`; `value` is None for a categorical (a name, a label, a version), so that
any text holding a digit sits in a span and verify can check that no other digit is shown. `content["sections"]` lists
the sections in the contract's order, each a list of blocks whose parts are plain strings or `{"k": KEY}` (a number's
span): the HTML (render.py) and the numbers file are both written from this one structure, so they agree by
construction.

No matplotlib here: verify rebuilds this content without drawing anything. Never refits: the result is read, never
recomputed. The box-limited reader is `sraging.check.box_flags`, shared with `check` and the reading key.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass

from sraging.errors import SRAgingError, UnsupportedOptionError

NUMBERS_SCHEMA = "sraging.report-numbers/1"
RIDGE = "representative point on a ridge, not an estimate"
NOT_DETERMINED = "not determined by the data inside the prior box"
KAPPA_ENDS_MISSING = "κ ends not available: this result was written before spec 006; refit with a 1.0.1+ calibrator"
LEVERAGE_NOT_RUN = "leverage not run"
COMBINATIONS_NOT_RUN = "combinations not run: the data-determined removal quantity r̄/η is not reported"
NO_FINGERPRINT = "not recorded in this result"
GIT_UNKNOWN = "unknown: installed outside the sraging checkout"
READING_PAGE = "docs/user/reading-the-report.md"
HOW_TO_READ = (
    "This report shows what the stored result and its data say; nothing in it was refitted. Read it with "
    f"{READING_PAGE} (in the sraging repository and its release), which explains each section: why κ̂ and raw β̂ are "
    "representative points on a ridge and not estimates; why an end set by the box is the prior's limit, not a "
    "measurement, so an interval open above is a lower bound only; why a quantity not determined by the data is not "
    "evidence that it is absent; what the leverage label says about one animal's weight; and what each \"not "
    "available\" box means. Every number in this file is listed, with its place in the result or the CSV, in the "
    "numbers file written beside it, and sraging report --verify recomputes them from the result and the CSV.")
SHAPES = ("closed", "lower_bound", "upper_bound", "none", "failed")
RIDGE_QUANTITIES = ("beta", "kappa")
#: the value-at-theta-hat cell of a quantity open on one side (spec 008 T063: a value there invites quoting one)
OPEN_POINT = {"above": "not a value to quote: open above", "below": "not a value to quote: open below"}
#: the leverage label, glossed where the header's verdict names it (spec 008 T063)
LEVERAGE_GLOSS = {
    "no_flag": "no claim moved by more than the rule's factor when the most influential animal was dropped",
    "flat_valley_slide": "dropping the most influential animal moved a point value along a flat valley of almost "
                         "equally good fits, within the intervals: quote the intervals, not the points",
}
PARAM_ORDER = ("eta", "epsilon", "beta", "kappa")               # contracts §3: η, ε, β, κ, then each combination
SYMBOL = {"eta": "η", "beta": "β", "epsilon": "ε", "kappa": "κ", "h": "h", "xc": "xc", "A": "A",
          "eta_over_eps": "η/ε", "rbar_over_eta": "r̄/η", "sqrt_eta_over_eps": "√η/ε",
          "beta_over_eta_kp1": "β/(η(κ+1))", "rbar": "r̄", "beta_over_kp1": "β/(1+κ)"}
FIT_SECTIONS = (("header", "Header"), ("data", "Data against the fit"), ("claims", "Claims"),
                ("combinations", "Combinations"), ("warnings", "Warnings and checks"), ("leverage", "Leverage"),
                ("provenance", "Provenance"), ("reading", "How to read this report"))
CMP_SECTIONS = (("header", "Header"), ("decision", "Decision"), ("effects", "Effects"), ("coverage", "Coverage"),
                ("leverage", "Leverage"), ("figure", "Figure"), ("provenance", "Provenance"))


class ReportDataError(SRAgingError):
    """A CSV the report refuses (CLI code 3): unreadable, or not the data the result was fitted on. `fields` names each
    differing field; `diffs` holds (field, CSV value, result value)."""

    def __init__(self, message: str, fields=(), diffs=()):
        self.fields = list(fields)
        self.diffs = list(diffs)
        super().__init__(message)


class ReportUsageError(SRAgingError):
    """A call the report cannot make (CLI code 2), e.g. the wrong number of --csv for the result's kind."""


def fmt(x) -> str:
    """The displayed text of a number: an int as is; a float to three significant digits, exponents without padding
    ("1.54e-5", "1.21e3")."""
    if isinstance(x, bool):
        raise TypeError(f"a number is not a bool: {x!r}")
    if isinstance(x, int):
        return str(x)
    x = float(x)
    if x == 0.0:
        return "0"
    s = f"{x:.3g}"
    if "e" in s:
        m, e = s.split("e")
        s = f"{m}e{int(e)}"
    return s


def fmt_loglik(x) -> str:
    return f"{float(x):.2f}"


def hazard_bins(n_deaths: int) -> int:
    """Figure 2's number of age bins: one per fifteen deaths, from five to twenty."""
    return max(5, min(20, int(n_deaths) // 15))


def hazard_edges(ages, events, n_bins: int):
    """Figure 2's bin edges (T069 R18): from 0 to the oldest age, the inner edges at the deaths' age quantiles, so each
    bin holds about the same number of deaths (equal-width bins put every death of a sharp cohort in one bin). Edges
    that coincide are merged; with fewer than two deaths the bins are equal-width."""
    import numpy as np
    ages, events = np.asarray(ages, float), np.asarray(events, int)
    top = float(np.max(ages)) * (1 + 1e-9)
    d = np.sort(ages[events == 1])
    if d.size < 2:
        return np.linspace(0.0, top, int(n_bins) + 1)
    inner = np.quantile(d, np.arange(1, int(n_bins)) / int(n_bins))
    edges = np.unique(np.concatenate(([0.0], inner[(inner > 0.0) & (inner < top)], [top])))
    return edges


#: diagnostics.kappa_ends.definition in words (T069 R19); an unknown definition is shown as stored
KAPPA_ENDS_WORDS = {"archive points within 1.92 nats of ll_best":
                    "smallest and largest κ among the parameter points the fit evaluated whose log-likelihood is within "
                    "1.92 nats (the 95 % threshold) of the best one; they are drawn to show the curves' spread and "
                    "can differ from the κ claim, which is a profile-likelihood interval"}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================================ reading the inputs
@dataclass(frozen=True)
class Prepared:
    """A result and its data, read and checked: `kind` "fit" or "comparison"; `result` the result's dict (a FitResult
    upgraded to /4 by `FitResult.from_dict`); `cohorts` (cohort,) or (control, arm), read with the result's own δ or
    continuous flag and its time unit; `inputs` the numbers file's inputs block."""

    kind: str
    result: dict
    cohorts: tuple
    time_unit: str
    inputs: dict


def load_result(result_path) -> tuple[str, dict]:
    """(kind, dict) of a stored result; an unknown schema is refused by name."""
    from sraging.compare.result import SCHEMA as CMP_SCHEMA
    from sraging.compare.result import ComparisonResult
    from sraging.result import READABLE, FitResult
    with open(result_path) as fh:
        text = fh.read()
    try:
        d = json.loads(text)
    except ValueError as ex:
        raise UnsupportedOptionError("RESULT", f"{result_path} is not a JSON result: {ex}") from None
    schema = d.get("schema") if isinstance(d, dict) else None
    try:
        if schema in READABLE:
            return "fit", FitResult.from_dict(d).to_dict()
        if schema == CMP_SCHEMA:
            return "comparison", ComparisonResult.from_dict(d).to_dict()
    except (KeyError, TypeError) as ex:
        raise UnsupportedOptionError("RESULT", f"{result_path}: a {schema} result missing {ex}") from None
    raise UnsupportedOptionError("schema", f"unknown result schema {schema!r}: sraging report reads a FitResult "
                                           f"({', '.join(READABLE)}) or a ComparisonResult ({CMP_SCHEMA})")


def _read_cohort(path, *, delta, continuous, time_unit, name):
    from sraging.cohort import Cohort
    from sraging.errors import CohortDataError, CohortSpecError
    if isinstance(delta, (list, tuple)):
        raise UnsupportedOptionError("cohort.delta", "the result has a per-row delta, which a CSV cannot carry: "
                                                     "the report cannot re-read its data")
    try:
        return Cohort.from_csv(path, delta=None if continuous else delta, continuous=bool(continuous),
                               time_unit=time_unit, name=name)
    except (CohortDataError, CohortSpecError, OSError) as ex:
        raise ReportDataError(f"{path}: {ex}") from None


def _delta_diff(result: dict, cohort):
    """The δ check: the CSV's ages off the result's δ grid, against what the result's DELTA_GRID check recorded (the
    CSV is re-read with the result's δ, so a CSV recorded at another resolution shows here). None when they agree or
    the result recorded no DELTA_GRID check."""
    import numpy as np
    from sraging.warnings import _delta_grid
    delta = result["cohort"].get("delta")
    rec = next((c for c in result.get("checks") or () if c.get("code") == "DELTA_GRID"), None)
    if result["cohort"].get("continuous") or not delta or rec is None or not rec.get("ran"):
        return None
    ages = np.asarray(cohort.ages, float)
    win = (result.get("diagnostics") or {}).get("window") or {}
    if win.get("window_given"):                    # T069 R04: a windowed fit's checks ran on the window's rows
        from sraging.compat.tester_f94ec2b.observation import apply_window
        hi = win.get("hi_used")
        ages, _ = apply_window(ages, np.asarray(cohort.events, int),
                               (float(win["window_given"][0]), math.inf if hi is None else float(hi)))
    found = _delta_grid(ages, float(delta))
    frac_csv = float(found[0].data["fraction"]) if found else 0.0
    w = next((w for w in result.get("warnings") or () if w.get("code") == "DELTA_GRID"), None)
    frac_res = float((w.get("data") or {}).get("fraction", math.nan)) if w else (math.nan if rec.get("fired") else 0.0)
    if bool(found) == bool(rec.get("fired")) and (math.isnan(frac_res) or frac_csv == frac_res):
        return None
    shown = "unknown" if math.isnan(frac_res) else f"{frac_res:.1%}"
    return ("delta", f"{frac_csv:.1%} of ages off the δ = {float(delta):g} grid", f"{shown} recorded by DELTA_GRID")


def _check_fit_csv(result: dict, cohort, time_unit):
    c = result["cohort"]
    diffs = [(f, getattr(cohort, f), c.get(f)) for f in ("n", "n_deaths", "n_censored")
             if getattr(cohort, f) != c.get(f)]
    d = _delta_diff(result, cohort)
    if d:
        diffs.append(d)
    if c.get("data_sha256") is not None:
        from sraging.fingerprint import data_sha256
        sha, unit = data_sha256(cohort.ages, cohort.events, time_unit)
        if sha != c.get("data_sha256"):
            diffs.append(("data_sha256", sha, c.get("data_sha256")))
        if unit != c.get("data_unit"):
            diffs.append(("data_unit", unit, c.get("data_unit")))
    return diffs


def _check_cmp_csv(design: dict, cohorts):
    diffs = []
    for role, co in zip(("control", "arm"), cohorts):
        d = design.get(role) or {}
        want = {"n": d.get("n"), "n_deaths": None if d.get("n") is None or d.get("n_censored") is None
                else d["n"] - d["n_censored"], "n_censored": d.get("n_censored")}
        diffs += [(f"{role}.{f}", getattr(co, f), want[f]) for f in ("n", "n_deaths", "n_censored")
                  if getattr(co, f) != want[f]]
    return diffs


def _refuse(diffs):
    if diffs:
        raise ReportDataError("the CSV does not match the result: " +
                              "; ".join(f"{f}: CSV {a}, result {b}" for f, a, b in diffs),
                              fields=[f for f, _, _ in diffs], diffs=diffs)


def prepare(result_path, csv_paths) -> Prepared:
    """Read the result and its CSV(s) and run the CSV check (contracts/report.md "The CSV check"), before anything is
    built or drawn. A FitResult takes one CSV; a ComparisonResult two, control then arm."""
    kind, d = load_result(result_path)
    csv_paths = list(csv_paths)
    need = 1 if kind == "fit" else 2
    if len(csv_paths) != need:
        raise ReportUsageError(
            f"a FitResult takes one --csv, got {len(csv_paths)}" if kind == "fit" else
            f"a ComparisonResult needs --csv twice, control then arm (--csv control.csv --csv arm.csv); got "
            f"{len(csv_paths)}")
    if kind == "fit":
        c = d["cohort"]
        unit = (d.get("theta_hat") or {}).get("time_unit") or "input units"
        co = _read_cohort(csv_paths[0], delta=c.get("delta"), continuous=c.get("continuous"), time_unit=unit,
                          name=c.get("name"))
        _refuse(_check_fit_csv(d, co, unit))
        cohorts = (co,)
        inputs = {"result": {"path": str(result_path), "sha256": file_sha256(result_path)},
                  "csv": {"path": str(csv_paths[0]), "sha256": file_sha256(csv_paths[0])}}
    else:
        design = d["design"]
        unit = design.get("time_unit") or "input units"
        cohorts = tuple(_read_cohort(p, delta=(design.get(role) or {}).get("delta", design.get("delta")),
                                     continuous=(design.get(role) or {}).get("continuous", False), time_unit=unit,
                                     name=(design.get(role) or {}).get("name"))
                        for role, p in zip(("control", "arm"), csv_paths))
        _refuse(_check_cmp_csv(design, cohorts))
        inputs = {"result": {"path": str(result_path), "sha256": file_sha256(result_path)},
                  "csv": {role: {"path": str(p), "sha256": file_sha256(p)}
                          for role, p in zip(("control", "arm"), csv_paths)}}
    return Prepared(kind, d, cohorts, unit, inputs)


# ============================================================================================ the numbers
class _Numbers:
    """The numbers file's entries, each registered once; a key given twice with another entry is a bug."""

    def __init__(self):
        self.d: dict = {}

    def _put(self, key, entry):
        old = self.d.get(key)
        if old is not None and old != entry:
            raise ValueError(f"report: key {key!r} registered twice with different entries: {old} and {entry}")
        self.d[key] = entry
        return {"k": key}

    def num(self, key, value, source, text=None):
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"report: number {key!r} has no numeric value ({value!r})")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"report: number {key!r} is not finite ({value!r})")
        return self._put(key, {"value": value, "text": fmt(value) if text is None else text, "source": source})

    def cat(self, key, text, source):
        return self._put(key, {"value": None, "text": "" if text is None else str(text), "source": source})


def _p(*parts, cls=None):
    b = {"kind": "p", "parts": list(parts)}
    if cls:
        b["cls"] = cls
    return b


def _marker(mid, *parts):
    return {"kind": "marker", "id": mid, "parts": list(parts)}


def _table(name, head, rows):
    return {"kind": "table", "name": name, "head": list(head), "rows": [[_cell(c) for c in r] for r in rows]}


def _cell(c):
    if isinstance(c, list):
        return c
    return [c]


def _figure(name, caption, alt):
    return {"kind": "figure", "name": name, "caption": list(caption), "alt": alt}


def _list(items):
    return {"kind": "list", "items": [list(i) for i in items]}


def _join(groups, sep=", "):
    out = []
    for i, g in enumerate(groups):
        if i:
            out.append(sep)
        out += g if isinstance(g, list) else [g]
    return out


# ============================================================================================ wording by shape
def _wording(claim: dict, num, edge) -> list:
    """contracts/report.md §3 and R6: the interval or bound of one claim, its box-limited ends read by
    `check.box_flags`. `num(side, value)` and `edge(side, text)` give the parts of an end's number and edge."""
    from sraging.check import box_flags
    shape = claim.get("shape")
    if shape not in SHAPES:
        raise UnsupportedOptionError("shape", f"unknown claim shape {shape!r} for {claim.get('parameter')!r}; the "
                                              f"report reads {', '.join(SHAPES)}")
    if shape == "failed":
        return ["the profile failed: no interval"]
    if shape == "none":
        return [NOT_DETERMINED]
    f = box_flags(claim)
    lo_box, hi_box = f["lo"]["box_limited"], f["hi"]["box_limited"]
    lo, hi = claim.get("lower"), claim.get("upper")
    needs = {"closed": (lo, hi), "lower_bound": (lo,), "upper_bound": (hi,)}[shape]
    if any(v is None for v in needs):
        raise UnsupportedOptionError("claims", f"claim {claim.get('parameter')!r} is {shape} but lacks an end")

    def lo_set():
        return ["lower end set by the box, ", edge("lo", f["lo"]["edge"])]

    def hi_set():
        return ["upper end set by the box, ", edge("hi", f["hi"]["edge"])]
    if shape == "closed":
        if lo_box and hi_box:
            return [NOT_DETERMINED, " (", *lo_set(), "; ", *hi_set(), ")"]
        if hi_box:
            return ["≥ ", num("lo", lo), " (", *hi_set(), ")"]
        if lo_box:
            return ["≤ ", num("hi", hi), " (", *lo_set(), ")"]
        return [num("lo", lo), " to ", num("hi", hi)]
    if shape == "lower_bound":
        if lo_box:
            return [NOT_DETERMINED, " (", *lo_set(), ")"]
        return ["≥ ", num("lo", lo)] + ([" (", *hi_set(), ")"] if hi_box else [])
    if hi_box:                                                     # upper_bound whose only end is the box's
        return [NOT_DETERMINED, " (open above: ", *hi_set(), ")"]
    return ["≤ ", num("hi", hi)] + ([" (", *lo_set(), ")"] if lo_box else [])


def claim_wording(claim: dict) -> str:
    """The displayed interval or bound of one claim dict (contracts/report.md §3; R6), as plain text."""
    return "".join(_wording(claim, lambda side, v: fmt(v), lambda side, t: t))


def _claim_parts(B: _Numbers, q: str, claim: dict, src: str) -> list:
    def num(side, v):
        return B.num(f"claims.{q}.{side}", v, f"{src}.{'lower' if side == 'lo' else 'upper'}")

    def edge(side, t):
        from_info = bool((claim.get("label_info") or {}).get("kind"))
        return B.cat(f"claims.{q}.{side}_edge", t, f"{src}.label_info.edge" if from_info else f"{src}.label (text)")
    return _wording(claim, num, edge)


# =========================================================================================== text views (tests, verify)
def text_of(parts, numbers: dict) -> str:
    return "".join(p if isinstance(p, str) else numbers[p["k"]]["text"] for p in parts)


def _block_text(b, numbers) -> str:
    if b["kind"] in ("p", "marker"):
        return text_of(b["parts"], numbers)
    if b["kind"] == "figure":
        return text_of(b["caption"], numbers)
    if b["kind"] == "list":
        return "\n".join(text_of(i, numbers) for i in b["items"])
    rows = [" | ".join(b["head"])] + [" | ".join(text_of(c, numbers) for c in r) for r in b["rows"]]
    return "\n".join(rows)


def section_text(content: dict, sid: str) -> str:
    s = next(s for s in content["sections"] if s["id"] == sid)
    return "\n".join(_block_text(b, content["numbers"]) for b in s["blocks"])


def all_text(content: dict) -> str:
    return "\n".join(section_text(content, s["id"]) for s in content["sections"])


def marker_texts(content: dict) -> list:
    return [text_of(b["parts"], content["numbers"]) for s in content["sections"] for b in s["blocks"]
            if b["kind"] == "marker"]


def table_rows(content: dict, sid: str, head_word: str):
    """(head, rows of cell texts) of the first table in section `sid` whose head names `head_word`."""
    s = next(s for s in content["sections"] if s["id"] == sid)
    b = next(b for b in s["blocks"] if b["kind"] == "table" and head_word in b["head"])
    return b["head"], [[text_of(c, content["numbers"]) for c in r] for r in b["rows"]]


# ============================================================================================ a FitResult
def kappa_ends(fit: dict):
    """diagnostics.kappa_ends, checked for the keys the figures read, or None."""
    ends = (fit.get("diagnostics") or {}).get("kappa_ends")
    if ends is None:
        return None
    need = ("definition", "kappa_lo", "kappa_hi", "theta_lo", "theta_hi")
    if not isinstance(ends, dict) or any(k not in ends for k in need):
        raise UnsupportedOptionError("kappa_ends", f"diagnostics.kappa_ends needs {', '.join(need)}")
    return ends


def _sup(n: int) -> str:
    """n in superscript digits (not [0-9]: a unit's power is not a number the verify step looks for)."""
    return "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(ch)] for ch in str(n))


def _unit_parts(q, U):
    """A quantity's unit in theta-hat's time unit: g * L^power is dimensionless (claims.combinations.LSR_POWER)."""
    from sraging.claims.combinations import LSR_POWER
    p = LSR_POWER.get(q)
    if p is None:
        return ["—"]
    if p == 0:
        return ["dimensionless"]
    if p < 0:
        return [U] if p == -1 else [U, _sup(-p)]
    return [U, "⁻" + _sup(p)]


def _box_parts(B, q, diag):
    from sraging.claims.combinations import LSR_POWER
    lsr = (diag.get("box_lsr") or {}).get(q)
    L = (diag.get("L_SR") or {}).get("L_SR")
    p = LSR_POWER.get(q)
    if not lsr or not L or p is None:
        return ["not recorded in this result"]
    src = f"derived:diagnostics.box_lsr.{q}[{{i}}] / diagnostics.L_SR.L_SR^{p}"
    lo, hi = float(lsr[0]) / float(L) ** p, float(lsr[1]) / float(L) ** p
    return [B.num(f"claims.{q}.box_lo", lo, src.format(i=0)), " to ", B.num(f"claims.{q}.box_hi", hi, src.format(i=1))]


def _verdict(fit: dict) -> str:
    from sraging.result import FitResult
    fr = FitResult.from_dict(fit)
    if fr.status != "ok":
        return f"the fit failed: {fr.status}"
    if fr.all_starts_failed:
        return "the fit failed: every optimiser start failed, so nothing here is an estimate"
    warn = list(dict.fromkeys(w.code for w in fr.warnings))
    fired = [c.code for c in fr.checks if c.ran and c.fired and c.code not in warn]
    not_run = [c.code for c in fr.checks if not c.ran]
    lev = (fit.get("diagnostics") or {}).get("leverage")
    parts = []
    if warn:
        parts.append("warnings fired: " + ", ".join(warn))
    if fired:
        parts.append("checks fired: " + ", ".join(fired))
    if not fr.checks:
        parts.append("no check recorded")
    if not_run:
        parts.append("checks NOT RUN: " + ", ".join(not_run))
    if lev is None:
        parts.append("the leverage check NOT RUN")
    elif lev.get("label") in ("flag", "failed", "not_assessed"):
        parts.append(f"leverage {lev.get('label')}")
    if parts:
        return "; ".join(parts)
    gloss = LEVERAGE_GLOSS.get(lev.get("label"))
    return (f"clean: every check ran and none fired, no warning; leverage {lev.get('label')}"
            + (f" ({gloss})" if gloss else ""))


def _fit_header(B, d, U, report_sraging):
    c = d["cohort"]
    prov = d.get("provenance") or {}
    cal = prov.get("calibrator") or {}
    name = B.cat("cohort.name", c.get("name") or "unnamed", "cohort.name")
    if c.get("continuous"):
        res = ["continuous times (no recording resolution)"]
    else:
        res = ["recording resolution δ = ", B.num("cohort.delta", c["delta"], "cohort.delta"), " ", U]
    blocks = [
        _p("Cohort ", name, ": n ", B.num("cohort.n", c["n"], "cohort.n"), ", ",
           B.num("cohort.n_deaths", c["n_deaths"], "cohort.n_deaths"), " deaths, ",
           B.num("cohort.n_censored", c["n_censored"], "cohort.n_censored"), " censored; ", *res, "."),
        _p("Time unit: ", U, ", read from θ̂ and used throughout this report."),
        _p("Calibrator ", B.cat("calibrator", f"{cal.get('name')}@{cal.get('version')}", "provenance.calibrator"),
           "; fitted with sraging ", B.cat("provenance.package.version", (prov.get("package") or {}).get("version"),
                                           "provenance.package.version"),
           "; this report made by sraging ", B.cat("report.sraging", report_sraging, "report:sraging"), "."),
        _p("Verdict: ", B.cat("verdict", _verdict(d), "derived:verdict (status, checks, warnings, leverage)"), "."),
    ]
    w = (d.get("diagnostics") or {}).get("window")
    if w and w.get("window_eff"):
        lo, hi = float(w["window_eff"][0]), float(w["window_eff"][1])
        src = "diagnostics.window.window_eff"
        end = [B.num("window.hi", hi, f"{src}[1]", f"{hi:g}"), " ", U] if math.isfinite(hi) else \
            ["the end of follow-up"]
        blocks.append(_p("Window: the fit used the ages from ", B.num("window.lo", lo, f"{src}[0]", f"{lo:g}"), " ", U,
                         " to ", *end, "."))
    return blocks


def _fit_data(B, d, prep, U, markers):
    ends = kappa_ends(d)
    bins = B.num("figures.hazard.bins", hazard_bins(prep.cohorts[0].n_deaths), "derived:hazard.bins (deaths / 15, "
                                                                                 "from 5 to 20)")
    blocks = []
    if ends is None:
        why = ((d.get("diagnostics") or {}).get("not_run") or {}).get("kappa_ends")
        markers.append("kappa_ends")
        blocks.append(_marker("kappa_ends", "κ ends not available: ",
                              B.cat("markers.kappa_ends.why", why, "diagnostics.not_run.kappa_ends"))
                      if why else _marker("kappa_ends", KAPPA_ENDS_MISSING))
        blocks.append(_figure("figure1", ["Figure 1. Kaplan–Meier survival with its 95 % band (log(-log) Greenwood). "
                                          "The FP survival curves are not drawn: κ ends not available."],
                              "Kaplan–Meier survival with its band"))
        blocks.append(_figure("figure2", ["Figure 2. The binned hazard (deaths over person-time in ", bins,
                                          " age bins holding about equal numbers of deaths; empty bins are not drawn) on a log axis. The model "
                                          "hazard is not drawn: κ ends not available."], "the binned hazard"))
        return blocks

    def end(e):
        k = B.num(f"kappa_ends.{e}", ends[f"kappa_{e}"], f"diagnostics.kappa_ends.kappa_{e}")
        return [k, " (box-limited)"] if ends.get(f"box_limited_{e}") else [k]
    definition = B.cat("kappa_ends.definition", KAPPA_ENDS_WORDS.get(ends["definition"], ends["definition"]),
                       "diagnostics.kappa_ends.definition")
    blocks.append(_figure("figure1", ["Figure 1. Kaplan–Meier survival with its 95 % band (log(-log) Greenwood), and "
                                      "the FP survival curve at both κ ends: κ = ", *end("lo"), " and κ = ",
                                      *end("hi"), "; the ends are the ", definition, "."],
                          "Kaplan–Meier survival and the FP curve at both kappa ends"))
    blocks.append(_figure("figure2", ["Figure 2. The binned hazard (deaths over person-time in ", bins,
                                      " age bins holding about equal numbers of deaths; empty bins are not drawn) on a log axis, with the model "
                                      "hazard at both κ ends."], "the binned hazard and the model hazard"))
    return blocks


def _open_side(claim: dict, flags: dict):
    """'above' or 'below' when the claim is open on that side (a one-sided bound, or a closed claim one of whose ends
    the box set), else None."""
    shape = claim.get("shape")
    if shape == "lower_bound" or (shape == "closed" and flags["hi"]["box_limited"]):
        return "above"
    if shape == "upper_bound" or (shape == "closed" and flags["lo"]["box_limited"]):
        return "below"
    return None


def _shape_reading(claim: dict, flags: dict) -> str:
    """The shape column as it reads: `sraging.check.shape_reading`, shared with the terminal table (T063; T069 R05)."""
    from sraging.check import shape_reading
    return shape_reading(claim, flags)


def _fit_claims(B, d, U):
    claims = d.get("claims") or {}
    diag = d.get("diagnostics") or {}
    from sraging.check import box_flags
    order = [q for q in PARAM_ORDER if q in claims] + [q for q in claims if q not in PARAM_ORDER]
    rows = []
    for q in order:
        cl = claims[q]
        src = f"claims.{q}"
        f = box_flags(cl)
        side = _open_side(cl, f)
        if q in RIDGE_QUANTITIES:
            point = [RIDGE]
        elif side is not None:
            point = [OPEN_POINT[side]]
        elif cl.get("point") is not None:
            point = [B.num(f"claims.{q}.point", cl["point"], f"{src}.point")]
        else:
            point = ["—"]
        info = cl.get("label_info") or {}
        if info.get("kind"):
            kind = [B.cat(f"claims.{q}.label_kind", info["kind"], f"{src}.label_info.kind")]
        elif f["lo"]["box_limited"] or f["hi"]["box_limited"]:
            kind = ["box-limited (read from the label text)"]
        else:
            kind = ["none"]
        label = [B.cat(f"claims.{q}.label", cl["label"], f"{src}.label")] if cl.get("label") else ["—"]
        rows.append([[B.cat(f"claims.{q}.name", SYMBOL.get(q, q), f"{src}.parameter")], _unit_parts(q, U),
                     _shape_reading(cl, f), _claim_parts(B, q, cl, src), point, _box_parts(B, q, diag), label, kind])
    blocks = []
    if d.get("loglik") is not None and math.isfinite(float(d["loglik"])):
        blocks.append(_p("Log-likelihood at θ̂: ", B.num("loglik", d["loglik"], "loglik", fmt_loglik(d["loglik"])),
                         " nats."))
    blocks.append(_table("claims", ["quantity", "unit", "shape", "interval or bound (95 %)", "value at θ̂", "box",
                                    "label", "label kind"], rows))
    blocks.append(_p("κ̂ and raw β̂ are one point on a flat ridge of equally good fits: the point depends on the start "
                     "and the box, so the table gives none. An end set by the box is the prior's limit, not a "
                     "measurement."))
    return blocks


def _fit_combinations(B, d, markers):
    co = d.get("combinations") or {}
    if not co.get("on"):
        markers.append("combinations")
        return [_marker("combinations", COMBINATIONS_NOT_RUN), _p("Mode: not run.")]
    blocks = [_p("Mode: ", B.cat("combinations.mode", co.get("mode"), "combinations.mode"),
                 "; the combinations' claims are the last rows of the claims table.")]
    lead = co.get("lead_group") or []
    if co.get("mode") == "lead" and lead:
        blocks.append(_p("Lead group: ", *_join([[B.cat(f"claims.{q}.name", SYMBOL.get(q, q), f"claims.{q}.parameter")]
                                                 for q in lead]), "."))
    for k, what in (("param_claims_contradicted", "per-parameter"), ("combination_claims_contradicted", "lead")):
        xs = co.get(k) or []
        if xs:
            blocks.append(_p("Note: the combination walks evaluated points beyond ",
                             B.num(f"combinations.{k}", len(xs), f"len(combinations.{k})"),
                             f" {what} claim end(s) within the threshold; those claims are unchanged."))
    return blocks


def _fit_warnings(B, d):
    blocks = []
    ws = d.get("warnings") or []
    if ws:
        blocks.append(_table("warnings", ["warning", "message"],
                             [[[B.cat(f"warnings.{i}.code", w.get("code"), f"warnings[{i}].code")],
                               [B.cat(f"warnings.{i}.message", w.get("message"), f"warnings[{i}].message")]]
                              for i, w in enumerate(ws)]))
    else:
        blocks.append(_p("No warning fired."))
    rows = []
    for i, c in enumerate(d.get("checks") or []):
        ran = bool(c.get("ran"))
        rows.append([[B.cat(f"checks.{c.get('code')}.code", c.get("code"), f"checks[{i}].code")],
                     "yes" if ran else "NOT RUN", ("yes" if c.get("fired") else "no") if ran else "—"])
    if rows:
        blocks.append(_table("checks", ["check", "ran", "fired"], rows))
    else:
        blocks.append(_p("No check recorded: NOT RUN."))
    return blocks


def _rule_text(B, rule, prefix, src):
    from sraging.leverage import QUANTITY_SETS
    qs = QUANTITY_SETS.get(rule.get("quantities"), ())
    names = ", ".join(SYMBOL.get(q, q) for q in qs) or "the flag quantities"
    return _p("The rule: the most influential animal is dropped and the cohort refitted; the label is flag when the "
              f"largest move of {names} exceeds a factor ",
              B.num(f"{prefix}.rule.ratio", rule["ratio"], f"{src}.rule.ratio"), " and the refit gains more than ",
              B.num(f"{prefix}.rule.delta_total_nats", rule["delta_total_nats"], f"{src}.rule.delta_total_nats"),
              " nats; flat_valley_slide when the move exceeds that factor at a smaller gain (the fit slides along a "
              "flat valley of equally good fits); no_flag otherwise; failed or not_assessed when no refit could be "
              "compared.")


def _fit_leverage(B, d, markers):
    lev = (d.get("diagnostics") or {}).get("leverage")
    if lev is None:
        markers.append("leverage")
        return [_marker("leverage", LEVERAGE_NOT_RUN)]
    src = "diagnostics.leverage"
    label = B.cat("leverage.label", lev.get("label"), f"{src}.label")
    blocks = [_p("Label: ", label, ".")]
    dropped, ratios = lev.get("dropped"), lev.get("ratios")
    if not dropped or not ratios:
        reason = B.cat("leverage.reason", lev.get("reason"), f"{src}.reason") if lev.get("reason") else \
            "no reason recorded"
        blocks.append(_p("No animal was dropped and refitted: ", reason, "."))
    else:
        tie = []
        n_tied = lev.get("n_tied_top") or 1
        if n_tied > 1:
            tie = [", tied with ", B.num("leverage.n_tied_others", n_tied - 1, f"{src}.n_tied_top - 1"), " more"]
        top = B.num("leverage.top.id", dropped["row"], f"{src}.dropped.row")
        blocks.append(_p("Most influential animal: row ", top,
                         " of the CSV (its data row, counting from the first row after the header)", *tie, "."))
        moves = _join([[SYMBOL.get(q, q), " by a factor ",
                        B.num(f"leverage.ratio.{q}", r["ratio"], f"{src}.ratios.{q}.ratio")]
                       for q, r in ratios.items() if r.get("ratio") is not None])
        rule = lev.get("rule") or {}
        R = (lev.get("R") or {}).get(rule.get("quantities"))
        tail = []
        if R is not None:
            tail += ["; the largest move is a factor ",
                     B.num("leverage.top.shift", R, f"{src}.R.{rule.get('quantities')}"), " (either way)"]
        if lev.get("delta_total") is not None:
            tail += [" and the refit gains ", B.num("leverage.delta_total", lev["delta_total"], f"{src}.delta_total"),
                     " nats"]
        blocks.append(_p("Dropping it and refitting moves ", *moves, *tail, "."))
    if lev.get("rule"):
        blocks.append(_rule_text(B, lev["rule"], "leverage", src))
    return blocks


def _provenance_rows(B, prov, what):
    pk = prov.get("package") or {}
    sha = pk.get("git_sha")
    git = [B.cat("provenance.package.git_sha", sha, "provenance.package.git_sha")] if sha else [GIT_UNKNOWN]
    rows = [[f"sraging ({what})", [B.cat("provenance.package.version", pk.get("version"), "provenance.package.version"),
                                   " @ ", *git] + ([" (dirty)"] if pk.get("dirty") else [])]]
    return rows


def _libraries(B, prov):
    libs = prov.get("libraries") or {}
    if not libs:
        return ["not recorded"]
    return _join([[B.cat(f"provenance.libraries.{k}", f"{k} {v}", f"provenance.libraries.{k}")]
                  for k, v in libs.items()])


def _host(B, prov):
    h = prov.get("host") or {}
    if not h:
        return ["not recorded"]
    out = [B.cat("provenance.host.node", h.get("node"), "provenance.host.node")]
    if h.get("platform"):
        out += [" (", B.cat("provenance.host.platform", h["platform"], "provenance.host.platform"), ")"]
    return out


def _hash_rows(B, prep, created_at):
    algo = B.cat("report.hash", "sha256", "report:hash algorithm")
    rows = [["report created", [B.cat("report.created_at", created_at, "report:created_at")]],
            [["result file hash (", algo, ")"], [B.cat("inputs.result.sha256", prep.inputs["result"]["sha256"],
                                                       "inputs.result.sha256")]]]
    csv = prep.inputs["csv"]
    if "sha256" in csv:
        rows.append([["CSV file hash (", algo, ")"], [B.cat("inputs.csv.sha256", csv["sha256"], "inputs.csv.sha256")]])
    else:
        for role in ("control", "arm"):
            rows.append([[f"{role} CSV file hash (", algo, ")"],
                         [B.cat(f"inputs.csv.{role}.sha256", csv[role]["sha256"], f"inputs.csv.{role}.sha256")]])
    return rows


def _fit_provenance(B, d, prep, created_at):
    prov = d.get("provenance") or {}
    cal = prov.get("calibrator") or {}
    c = d["cohort"]
    rows = _provenance_rows(B, prov, "the fit")
    rows.append(["calibrator", [B.cat("calibrator", f"{cal.get('name')}@{cal.get('version')}",
                                      "provenance.calibrator")]])
    if prov.get("numerics") or prov.get("engine"):
        rows.append(["numerics, engine", [B.cat("provenance.numerics", prov.get("numerics"), "provenance.numerics"),
                                          ", ",
                                          B.cat("provenance.engine", prov.get("engine"), "provenance.engine")]])
    rows.append(["libraries", _libraries(B, prov)])
    rows.append(["host", _host(B, prov)])
    rows.append(["fitted at", [B.cat("provenance.created_at", prov.get("created_at"), "provenance.created_at")]
                 if prov.get("created_at") else ["not recorded"]])
    if c.get("data_sha256"):
        algo = B.cat("report.hash", "sha256", "report:hash algorithm")
        rows.append([["data fingerprint (", algo, ")"],
                     [B.cat("cohort.data_sha256", c["data_sha256"], "cohort.data_sha256"), " (ages in ",
                      B.cat("cohort.data_unit", c.get("data_unit"), "cohort.data_unit"), ")"]])
    else:
        rows.append(["data fingerprint", [NO_FINGERPRINT]])
    rows += _hash_rows(B, prep, created_at)
    return [_table("provenance", ["item", "value"], rows)]


def _build_fit(prep, created_at, report_sraging):
    B, d, markers = _Numbers(), prep.result, []
    U = B.cat("time_unit", prep.time_unit, "theta_hat.time_unit")
    blocks = {
        "header": _fit_header(B, d, U, report_sraging),
        "data": _fit_data(B, d, prep, U, markers),
        "claims": _fit_claims(B, d, U),
        "combinations": _fit_combinations(B, d, markers),
        "warnings": _fit_warnings(B, d),
        "leverage": _fit_leverage(B, d, markers),
        "provenance": _fit_provenance(B, d, prep, created_at),
        "reading": [_p(HOW_TO_READ)],
    }
    return B, markers, [{"id": sid, "title": title, "blocks": blocks[sid]} for sid, title in FIT_SECTIONS], \
        ["figure1", "figure2"]


# ============================================================================================ a ComparisonResult
def control_model(cmp: dict):
    """(model name, θ_C) of the decision's selected model, the control's unsegmented curve; (None, None) without a
    decision or a fitted model."""
    from sraging.compare import decide as D
    dec = cmp.get("decision") or {}
    if "selected" not in dec:
        return None, None
    dirs = tuple((cmp.get("design") or {}).get("directions") or D.DIRECTIONS)
    name = D.name(frozenset(dec.get("selected") or ()), dirs)
    h = (cmp.get("hypotheses") or {}).get(name) or {}
    th = h.get("theta_C")
    if h.get("status") != "ok" or not th:
        return name, None
    return name, th


def _cmp_header(B, r, U):
    from sraging.compare.scope import EXPERIMENTAL_LINE
    de = r["design"]
    blocks = [_p(EXPERIMENTAL_LINE, cls="experimental")]
    for role in ("control", "arm"):
        c = de.get(role) or {}
        blocks.append(_p(role.capitalize(), " ", B.cat(f"cmp.{role}.name", c.get("name"), f"design.{role}.name"),
                         ": n ", B.num(f"cmp.{role}.n", c["n"], f"design.{role}.n"), ", ",
                         B.num(f"cmp.{role}.n_deaths", c["n"] - c["n_censored"],
                               f"derived:design.{role}.n - design.{role}.n_censored"), " deaths, ",
                         B.num(f"cmp.{role}.n_censored", c["n_censored"], f"design.{role}.n_censored"), " censored."))
    w = de.get("window") or [None, None]
    lo, hi = w[0], (w[1] if len(w) > 1 else None)
    end = [B.num("cmp.window.hi", float(hi), "design.window[1]", f"{float(hi):g}"), " ", U] \
        if hi is not None and math.isfinite(float(hi)) else ["the end of follow-up (open)"]
    res = ["; recording resolution δ = ", B.num("cmp.design.delta", de["delta"], "design.delta"), " ", U] \
        if de.get("delta") is not None else ["; continuous times"]
    blocks.append(_p("Window: from ", B.num("cmp.window.lo", float(lo), "design.window[0]", f"{float(lo):g}"), " ", U,
                     " to ", *end, *res,
                     "; time unit ", U, ", used throughout."))
    comp = (r.get("provenance") or {}).get("comparator") or {}
    blocks.append(_p("Mode: ", B.cat("cmp.mode", de.get("mode"), "design.mode"), "; comparator ",
                     B.cat("cmp.comparator", f"{comp.get('name')}@{comp.get('version')}", "provenance.comparator"),
                     "."))
    return blocks


def _cmp_decision(B, r, markers):
    from sraging.compare import decide as D
    dec = r.get("decision") or {}
    if not dec:
        markers.append("decision")
        return [_marker("decision", "decision not available: the family's search did not complete (status ",
                        B.cat("cmp.status", r.get("status"), "status"), ")")]
    om = dec.get("omnibus") or {}
    sel = dec.get("selected") or []
    blocks = [
        _p("Verdict: ", B.cat("cmp.verdict", dec.get("verdict"), "decision.verdict"), "."),
        _p("Selected change set: ", B.cat("cmp.selected", "+".join(sel) if sel else "none (the null)",
                                          "decision.selected"),
           "; its equivalence group, the models within ", B.num("cmp.margin_nats", dec["margin_nats"],
                                                               "decision.margin_nats"),
           " nats of it: ", B.cat("cmp.equivalence_group", ", ".join(dec.get("equivalence_group") or []),
                                  "decision.equivalence_group"), "."),
        _p("Omnibus test of every change against the null: Λ = ", B.num("cmp.lambda", om["Lambda"],
                                                                       "decision.omnibus.Lambda"),
           ", df ", B.num("cmp.df_omnibus", om["df"], "decision.omnibus.df"), ", p = ",
           B.num("cmp.p_omnibus", om["p"], "decision.omnibus.p"), " at α = ",
           B.num("cmp.alpha", dec["alpha"], "decision.alpha"), " (calibration: ",
           B.cat("cmp.calibration_source", om.get("calibration_source"), "decision.omnibus.calibration_source"), ")."),
    ]
    dirs = tuple((r.get("design") or {}).get("directions") or D.DIRECTIONS)
    rows = []
    for m, h in (r.get("hypotheses") or {}).items():
        src = f"hypotheses.{m}"
        ll = [B.num(f"cmp.hyp.{m}.loglik", h["loglik"], f"{src}.loglik", fmt_loglik(h["loglik"]))] \
            if h.get("loglik") is not None else ["—"]
        lam = [B.num(f"cmp.hyp.{m}.lambda", h["Lambda"], f"{src}.Lambda")] if h.get("Lambda") is not None else ["—"]
        df = B.num(f"cmp.hyp.{m}.df", len(D.from_name(m, dirs)), f"derived:len(model {m}'s directions)")
        rows.append([[B.cat(f"cmp.hyp.{m}.name", m, f"hypotheses.{m}")], ll, lam, [df]])
    blocks.append(_table("hypotheses", ["model", "ℓ̂", "Λ against H_∅", "df"], rows))
    return blocks


def _effect_parts(B, e, p, src):
    shape = e.get("shape")
    if shape not in ("closed", "lower_bound", "upper_bound", "none"):
        raise UnsupportedOptionError("shape", f"unknown effect shape {shape!r} for {p!r}")

    def n(side):
        v = e.get(side)
        if v is None:
            raise UnsupportedOptionError("effects", f"effect {p!r} is {shape} but lacks its {side} end")
        return B.num(f"cmp.delta.{p}.{side}", v, f"{src}.{side}")
    if shape == "closed":
        return [n("lo"), " to ", n("hi")]
    if shape == "lower_bound":
        return ["≥ ", n("lo")]
    if shape == "upper_bound":
        return ["≤ ", n("hi")]
    return [NOT_DETERMINED]


def _cmp_effects(B, r):
    from sraging.compare.scope import COVERAGE_SCOPE, is_measured
    effects = r.get("effects") or []
    if not effects:
        verdict = (r.get("decision") or {}).get("verdict")
        why = "the decision selected no change" if verdict == "no change detected" else "no interval was profiled"
        return [_p(f"There is no effect interval in this result: {why}.")]
    rows = []
    for i, e in enumerate(effects):
        p, src = e.get("direction"), f"effects[{i}]"
        label = [B.cat(f"cmp.delta.{p}.label", e.get("label"), f"{src}.label")]
        if is_measured(e.get("label")):
            label += [" (", COVERAGE_SCOPE, ")"]
        if e.get("note"):
            label += ["; ", B.cat(f"cmp.delta.{p}.note", e["note"], f"{src}.note")]
        nb = e.get("null_box") or [None, None]
        rows.append([[B.cat(f"cmp.delta.{p}.direction", p, f"{src}.direction")],
                     [B.cat(f"cmp.delta.{p}.profiled_in", e.get("profiled_in"), f"{src}.profiled_in")],
                     [B.num(f"cmp.delta.{p}.hat", e["delta_hat"], f"{src}.delta_hat")],
                     _effect_parts(B, e, p, src),
                     [B.num(f"cmp.delta.{p}.null_lo", nb[0], f"{src}.null_box[0]"), " to ",
                      B.num(f"cmp.delta.{p}.null_hi", nb[1], f"{src}.null_box[1]")], label])
    return [_p("δ̂ is the log of the arm's multiplier on a parameter from the window's start (no change reads δ = "
               "zero); the box null is the prior box of δ, the range a claim would span if the data said nothing."),
            _table("effects", ["direction", "profiled in", "δ̂", "interval or bound (95 %)", "box null", "label"],
                   rows)]


def _cmp_coverage(B, r):
    from sraging.compare.scope import COVERAGE_SCOPE, is_measured
    cov = r.get("coverage")
    parts = ["Coverage: ", B.cat("cmp.coverage", cov, "coverage")]
    if is_measured(cov):
        parts += [" — ", COVERAGE_SCOPE]
    blocks = [_p(*parts, ".")]
    labels = r.get("labels") or []
    if labels:
        blocks.append(_p("Label lines:"))
        blocks.append(_list([[B.cat(f"cmp.labels.{i}.kind", lb.get("kind"), f"labels[{i}].kind"), ": ",
                              B.cat(f"cmp.labels.{i}.text", lb.get("text"), f"labels[{i}].text")]
                             for i, lb in enumerate(labels)]))
    return blocks


def _cmp_leverage(B, r, markers):
    rows, rule = [], None
    blocks = []
    for role in ("control", "arm"):
        b = (r.get("leverage") or {}).get(role) or {}
        src = f"leverage.{role}"
        pre = f"cmp.leverage.{role}"
        if b.get("status") != "ok":
            markers.append(f"leverage.{role}")
            reason = [B.cat(f"{pre}.reason", b.get("reason"), f"{src}.reason")] if b.get("reason") else \
                ["no reason recorded"]
            blocks.append(_marker(f"leverage.{role}", f"leverage not run on the {role}: ", *reason))
            rows.append([role, [B.cat(f"{pre}.status", b.get("status"), f"{src}.status")], "—", "—", "—"])
            continue
        rule = rule or b.get("rule")
        q = (b.get("rule") or {}).get("quantities")
        R = ((b.get("moved") or {}).get("R") or {}).get(q)
        rows.append([role, [B.cat(f"{pre}.label", b.get("label"), f"{src}.label")],
                     ["row ", B.num(f"{pre}.top.id", b["row"], f"{src}.row")],
                     [B.num(f"{pre}.top.shift", R, f"{src}.moved.R.{q}")] if R is not None else ["—"],
                     [B.num(f"{pre}.gain", b["gain_nats"], f"{src}.gain_nats")] if b.get("gain_nats") is not None
                     else ["—"]])
    blocks.append(_table("leverage", ["cohort", "label", "most influential animal", "largest move (factor)",
                                      "refit gain (nats)"], rows))
    blocks.append(_p("The animal is named by its data row in its own CSV, counting from the first row after the "
                     "header; the move is the largest factor change of θ_C or θ_T when it is dropped and the reported "
                     "model refitted."))
    if rule:
        blocks.append(_rule_text(B, rule, "cmp.leverage", "leverage.control"))
    return blocks


def _cmp_figure(B, r, U):
    model, th = control_model(r)
    if th is not None:
        curve = [", and the control's model curve under ", B.cat("cmp.figure.model", model,
                                                                 "decision.selected (model name)"),
                 " (its θ_C, unsegmented)"]
    else:
        curve = ["; the control's model curve is not drawn: no fitted model for the decision"]
    w = (r.get("design") or {}).get("window") or [None]
    return [_figure("figure1", ["Figure 1. Kaplan–Meier survival of the control (n ",
                                B.num("cmp.control.n", r["design"]["control"]["n"], "design.control.n"),
                                ") and the arm (n ", B.num("cmp.arm.n", r["design"]["arm"]["n"], "design.arm.n"),
                                "), each with its 95 % band", *curve, ". The dotted line marks the window's start, ",
                                B.num("cmp.window.lo", float(w[0]), "design.window[0]", f"{float(w[0]):g}"),
                                " ", U, "."],
                    "Kaplan–Meier survival of both cohorts and the control's model curve"),
            _p("The arm's windowed model curve is not drawn (spec 007's decision De): sraging draws no survival curve "
               "under segments.")]


def _cmp_provenance(B, r, prep, created_at):
    prov = r.get("provenance") or {}
    comp = prov.get("comparator") or {}
    conf = prov.get("configuration") or {}
    stages = prov.get("stages") or {}
    rows = _provenance_rows(B, prov, "the comparison")
    rows.append(["comparator", [B.cat("cmp.comparator", f"{comp.get('name')}@{comp.get('version')}",
                                      "provenance.comparator")]])
    rows.append(["configuration", [B.cat("provenance.configuration", conf.get("name"), "provenance.configuration.name"),
                                   "; numerics ", B.cat("provenance.numerics", prov.get("numerics"),
                                                        "provenance.numerics"),
                                   "; grid policy ", B.cat("provenance.grid_policy", prov.get("grid_policy"),
                                                           "provenance.grid_policy")]])
    if stages:
        on = ", ".join(k for k, v in stages.items() if v) or "none"
        off = ", ".join(k for k, v in stages.items() if not v) or "none"
        rows.append(["stages", [B.cat("provenance.stages", f"on: {on}; off: {off}", "provenance.stages")]])
    if prov.get("deviation_from_J"):
        rows.append(["deviation from J", [B.cat("provenance.deviation_from_J", prov["deviation_from_J"],
                                                "provenance.deviation_from_J")]])
    rows.append(["libraries", _libraries(B, prov)])
    rows.append(["host", _host(B, prov)])
    rows += _hash_rows(B, prep, created_at)
    return [_table("provenance", ["item", "value"], rows)]


def _build_cmp(prep, created_at, report_sraging):
    B, r, markers = _Numbers(), prep.result, []
    U = B.cat("time_unit", prep.time_unit, "design.time_unit")
    blocks = {
        "header": _cmp_header(B, r, U) + [_p("This report made by sraging ",
                                             B.cat("report.sraging", report_sraging, "report:sraging"), ".")],
        "decision": _cmp_decision(B, r, markers),
        "effects": _cmp_effects(B, r),
        "coverage": _cmp_coverage(B, r),
        "leverage": _cmp_leverage(B, r, markers),
        "figure": _cmp_figure(B, r, U),
        "provenance": _cmp_provenance(B, r, prep, created_at),
    }
    return B, markers, [{"id": sid, "title": title, "blocks": blocks[sid]} for sid, title in CMP_SECTIONS], \
        ["figure1"]


def build(prep: Prepared, *, created_at: str, report_sraging: str) -> dict:
    """The report's content from a prepared result: kind, numbers, markers (the not-available sections), sections and
    the figure names. `created_at` and `report_sraging` are the report's own creation facts (verify passes the numbers
    file's)."""
    if not isinstance(created_at, str) or not created_at:
        raise ValueError("report: created_at is required (the report's own creation time)")
    B, markers, sections, figures = (_build_fit if prep.kind == "fit" else _build_cmp)(prep, created_at,
                                                                                       report_sraging)
    return {"kind": prep.kind, "numbers": B.d, "markers": markers, "sections": sections, "figures": figures}


def default_stem(result_path) -> str:
    return os.path.splitext(os.path.basename(str(result_path)))[0]
