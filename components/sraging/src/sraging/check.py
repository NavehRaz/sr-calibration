"""Compare two FitResults: does my install (or my preparation) compute what the reference computes? (spec 008 FR-005,
FR-008, FR-009; research R6, R7; contracts/check.md).

Internal, not stable API (FR-012): the CLI (`sraging check`) is the interface. This module also holds the box-limited
reader the report and the reading key share, so the three agree by construction.

- **box_flags(claim)** reads whether each end of a claim is set by the prior box: from `label_info.kind ==
  "box_limited"` (with its side and edge), or, when `label_info` is empty ([T-ENGINE-LABELINFO]), from the label text
  ("box-limited", "set by the box", "set by the kappa box"; the side from "upper end"/"open above" or "lower end"; the
  edge from `kappa<=N` or `kappa_max = N`, else "unknown edge"). A closed shape alone does not mean two
  data-determined ends: the public example's eta is closed with a box-limited upper end.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import sys

from sraging.errors import UnsupportedOptionError

_BOX_TEXT = re.compile(r"box-limited|set by the (?:kappa )?box")
_EDGE_LE = re.compile(r"\b([A-Za-z][A-Za-z_]*)\s*<=\s*([0-9][0-9.eE+-]*)")
_EDGE_MAX = re.compile(r"\b([A-Za-z]+)_max\s*=\s*([0-9][0-9.eE+-]*)")
_LOWER_SIDE = re.compile(r"lower end (?:is )?set by the")
_UPPER_SIDE = re.compile(r"upper end (?:is )?set by the|open above")
UNKNOWN_EDGE = "unknown edge"


def _edge_from_text(text: str) -> str:
    m = _EDGE_LE.search(text)
    if m:
        return f"{m.group(1)}<={m.group(2).rstrip('.')}"
    m = _EDGE_MAX.search(text)
    if m:
        return f"{m.group(1)}<={m.group(2).rstrip('.')}"
    return UNKNOWN_EDGE


def box_flags(claim: dict) -> dict:
    """{"lo": {"box_limited", "edge"}, "hi": {...}} for one claim given as its JSON dict (R6)."""
    out = {"lo": {"box_limited": False, "edge": None}, "hi": {"box_limited": False, "edge": None}}
    info = claim.get("label_info") or {}
    if info:
        if info.get("kind") == "box_limited":
            side = "lo" if info.get("side") == "lower" else "hi"
            out[side] = {"box_limited": True, "edge": info.get("edge") or UNKNOWN_EDGE}
        return out
    text = claim.get("label") or ""
    if not _BOX_TEXT.search(text):
        return out
    # R6 (T069, Naveh "Fix both"): each side from its own words, so a label naming both ends marks both; a box-limited
    # label naming no side is the upper end's, as before
    lo, hi = bool(_LOWER_SIDE.search(text)), bool(_UPPER_SIDE.search(text))
    for side in (("lo",) if lo else ()) + (("hi",) if hi or not lo else ()):
        out[side] = {"box_limited": True, "edge": _edge_from_text(text)}
    return out


def shape_reading(claim: dict, flags: dict | None = None) -> str:
    """A claim's shape as the report's and the terminal's shape column print it (T063; T069 R05, R06): an end the box
    set is never read as the data's, so a closed claim with a box end is one-sided, and a one-sided claim whose only
    end is the box's is not determined."""
    f = box_flags(claim) if flags is None else flags
    shape = claim.get("shape")
    lo, hi = f["lo"]["box_limited"], f["hi"]["box_limited"]
    if shape == "closed":
        if lo and hi:
            return "both ends set by the box"
        if hi:
            return "lower end only (upper end set by the box)"
        if lo:
            return "upper end only (lower end set by the box)"
    if (shape == "upper_bound" and hi) or (shape == "lower_bound" and lo):
        return "not determined (its only end is the box's)"
    return shape


# ================================================================================ check (FR-008, FR-009; R7; T019)
# Everything below works on a FitResult's JSON dict (a FitResult object is read through `.to_dict()`).
#
#   res = check(mine, ref, tau=1e-3, tau_loglik=1e-4)            # install mode, tau given
#   res = check(mine, ref, ref_path="examples/results/x_ref_nocomb.json")   # install mode, tau from the sidecar
#   res = check(mine, ref, protocol=True)                         # protocol mode: 0.03 dex, no log-likelihood
#   res.verdict, res.pass_line, res.lines(), res.to_json(path)
#
# Plan-time choice (R7, the brief's option): `check` takes the reference's path as `ref_path=` and reads its sidecar
# through `tau_source(ref_path, tau, tau_loglik)`, which the CLI reaches through `check` (one code path). `mine_path=`
# only fills the result's `mine` record. Neither is in contracts/check.md's signature; both are keywords.

SCHEMA = "sraging.check/1"
TAU_SCHEMA = "sraging.tau/1"
#: FR-009 and spec.md's pre-registered rules: protocol mode's fixed tolerance on the data-determined ends, in dex (the
#: reference condition's ceiling on tau). The install tolerance is never written here: it is the reference's sidecar
#: or --tau (R7 rejects a tau hardcoded in check.py).
PROTOCOL_TAU_DEX = 0.03
COMPARISON_PREFIX = "sraging.comparisonresult/"
PARAMS = ("eta", "beta", "epsilon", "kappa")
RAW = ("beta", "kappa")
LIBRARIES = ("numpy", "scipy", "jax", "jaxlib")
NOT_RUN = "not run"
#: FR-009's preparation fields, in the order a preparation FAIL names them
PREPARATION = ("data_sha256", "n", "n_deaths", "n_censored", "delta", "window", "time_unit", "calibrator",
               "combinations")
SIDES = (("lo", "lower"), ("hi", "upper"))
LAYER_ORDER = {"preparation": 0, "categorical": 1, "numeric": 2}
WHY_BETA = "raw: a representative point on a flat ridge and its ends, never compared (X)"
WHY_KAPPA = "raw: a representative point, its ends and kappa_ends, never compared (X)"
WHY_POINTS = "theta-hat and every claim's point are representative points, never compared (X)"


class TauSourceError(UnsupportedOptionError):
    """A usage error about tau's source (CLI exit 2): two sources in one call, half of the --tau/--tau-loglik pair, or
    --tau with --protocol."""


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """data-model.md "Check result"; `to_dict()` has exactly its keys, in its order."""

    verdict: str
    mode: str
    mine: dict
    reference: dict
    tolerance: dict
    compared: dict
    differences: list
    reported: list
    pass_line: str
    schema: str = SCHEMA

    def to_dict(self) -> dict:
        d = {"schema": self.schema, "verdict": self.verdict, "mode": self.mode, "mine": self.mine,
             "reference": self.reference, "tolerance": self.tolerance, "compared": self.compared,
             "differences": self.differences, "reported": self.reported, "pass_line": self.pass_line}
        return json.loads(json.dumps(d, allow_nan=True))

    def to_json(self, path=None) -> str:
        text = json.dumps(self.to_dict(), indent=1, allow_nan=True)
        if path is not None:
            with open(path, "w") as fh:
                fh.write(text + "\n")
        return text

    def lines(self) -> list:
        """The CLI's output: the verdict line, one line per difference, then one per compared group."""
        out = [self.pass_line, *(_say_diff(d) for d in self.differences)]
        cat, num = self.compared["categorical"], self.compared["numeric"]
        out.append(f"categorical: {len(cat)} field(s) compared: {', '.join(cat) or 'none'}")
        tl = self.tolerance["tau_loglik"]
        out.append(f"numeric: {', '.join(num) or 'none'} (tau {self.tolerance['tau_dex']:g} dex"
                   + (f", log-likelihood {tl:g} nats" if tl is not None else "") + ")")
        out.append("not compared: " + ("; ".join(f"{e['field']} ({e['why']})" for e in self.compared["excluded"])
                                       or "nothing"))
        if self.reported:
            out.append("reported: " + "; ".join(f"{r['field']} (mine {_fmt(r['mine'])}, reference "
                                                f"{_fmt(r['reference'])})" for r in self.reported))
        return out


# ---------------------------------------------------------------------------------------- tau's source (R7)
def tau_sidecar_path(ref_path) -> str:
    """`<reference stem>.tau.json` beside the reference file."""
    d, base = os.path.split(os.fspath(ref_path))
    stem = base[: -len(".json")] if base.endswith(".json") else os.path.splitext(base)[0]
    return os.path.join(d, stem + ".tau.json")


def _sha256_file(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _tolerance_value(x, option):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
        raise UnsupportedOptionError(option, f"{option} must be a finite number >= 0, got {x!r}")
    return float(x)


def tau_source(ref_path=None, tau=None, tau_loglik=None) -> dict:
    """{tau_dex, tau_loglik, source ("sidecar" | "option"), sidecar} for install mode (R7). The sidecar
    `<reference stem>.tau.json` (schema sraging.tau/1) is used only if its `reference_sha256` is the reference file's
    sha256; a mismatched one is ignored, and then tau and tau_loglik are needed. Refused: half the pair or two sources
    (TauSourceError, CLI exit 2); no source, an unreadable sidecar or one of unknown schema (UnsupportedOptionError)."""
    if (tau is None) != (tau_loglik is None):
        given, missing = ("--tau", "--tau-loglik") if tau is not None else ("--tau-loglik", "--tau")
        raise TauSourceError(missing, f"{given} was given without {missing}: give both or neither (one tau source "
                                      f"per call: the reference's sidecar, or --tau DEX and --tau-loglik NATS)")
    if tau is not None:
        tau, tau_loglik = _tolerance_value(tau, "--tau"), _tolerance_value(tau_loglik, "--tau-loglik")
    why = "no reference path was given, so no sidecar was read"
    if ref_path is not None:
        sp = tau_sidecar_path(ref_path)
        if not os.path.exists(sp):
            why = f"there is no sidecar {sp} beside the reference"
        else:
            try:
                with open(sp) as fh:
                    side = json.load(fh)
            except (OSError, ValueError) as ex:
                raise UnsupportedOptionError("sidecar", f"the tau sidecar {sp} is not readable JSON: {ex}") from ex
            if not isinstance(side, dict) or side.get("schema") != TAU_SCHEMA:
                got = side.get("schema") if isinstance(side, dict) else type(side).__name__
                raise UnsupportedOptionError("sidecar", f"the tau sidecar {sp} has schema {got!r}; check reads "
                                                        f"{TAU_SCHEMA!r}")
            sha = _sha256_file(ref_path)
            if side.get("reference_sha256") == sha:
                if tau is not None:
                    raise TauSourceError("--tau", f"the reference's sidecar {sp} matches it (tau {side.get('tau_dex')} "
                                                  f"dex, {side.get('tau_loglik')} nats) and --tau/--tau-loglik were "
                                                  f"given too: one tau source per call; drop --tau and --tau-loglik")
                return {"tau_dex": _tolerance_value(side.get("tau_dex"), f"{sp}: tau_dex"),
                        "tau_loglik": _tolerance_value(side.get("tau_loglik"), f"{sp}: tau_loglik"),
                        "source": "sidecar", "sidecar": sp}
            why = (f"the sidecar {sp} is ignored: its reference_sha256 {side.get('reference_sha256')!r} is not the "
                   f"reference's sha256 {sha}")
    if tau is None:
        raise UnsupportedOptionError("--tau", f"no tau for install mode: {why}; give --tau DEX and --tau-loglik NATS "
                                              f"(the tolerance measured for this reference across hosts, R7)")
    return {"tau_dex": tau, "tau_loglik": tau_loglik, "source": "option", "sidecar": None}


# ---------------------------------------------------------------------------------------- reading a FitResult dict
def _as_dict(x, who) -> dict:
    if isinstance(x, dict):
        return x
    to_dict = getattr(x, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise UnsupportedOptionError(who, f"{who}: check reads a FitResult (its JSON dict or the object), got "
                                      f"{type(x).__name__}")


def _claims(d) -> dict:
    raw = d.get("claims") or {}
    return dict(raw) if isinstance(raw, dict) else {c["parameter"]: c for c in raw}     # /4 keyed; /1-/3 a list


def _refuse(d, who):
    """Refusals by name before anything is compared (VIII)."""
    from sraging.claims.combinations import KEYS
    from sraging.result import READABLE
    s = d.get("schema")
    if isinstance(s, str) and s.startswith(COMPARISON_PREFIX):
        raise UnsupportedOptionError("schema", f"{who} is a ComparisonResult ({s}): check compares fits, not "
                                               f"comparisons")
    if s not in READABLE:
        raise UnsupportedOptionError("schema", f"{who} has unknown schema {s!r}: check reads FitResults "
                                               f"({', '.join(READABLE)})")
    co = d.get("cohort") or {}
    has = {k: co.get(k) is not None for k in ("data_sha256", "data_unit")}
    if has["data_sha256"] != has["data_unit"]:
        present, missing = ("data_sha256", "data_unit") if has["data_sha256"] else ("data_unit", "data_sha256")
        raise UnsupportedOptionError(missing, f"{who}'s cohort has {present} but no {missing}: the data fingerprint "
                                              f"is written as a pair by sraging fit-cohort (data-model.md)")
    bad = [q for q in _claims(d) if q not in PARAMS + KEYS]
    if bad:
        raise UnsupportedOptionError("claims", f"{who} has claim quantities check does not know: {', '.join(bad)}; it "
                                               f"compares {', '.join(PARAMS + KEYS)}")


def _calibrator(d):
    c = (d.get("provenance") or {}).get("calibrator")
    return f"{c.get('name')}@{c.get('version')}" if isinstance(c, dict) else None


def _x64(d):
    return ((d.get("provenance") or {}).get("runtime") or {}).get("x64")


def _delta(d):
    co = d.get("cohort") or {}
    return "continuous" if co.get("continuous") else co.get("delta")


def _window(d):
    """`cohort.window` if the key is there (contracts/check.md); a windowed fit's FitResult carries its window in
    `diagnostics.window` (profile_jax2's record, `window_given`), so that is read next; else none."""
    co = d.get("cohort") or {}
    if "window" in co:
        return None if co["window"] is None else list(co["window"])
    w = (d.get("diagnostics") or {}).get("window")
    if isinstance(w, dict) and w.get("window_given") is not None:
        return list(w["window_given"])
    return None


def _time_unit(d):
    return (d.get("theta_hat") or {}).get("time_unit")


def _combinations(d):
    """"not run" when `combinations` is absent, null (profile_v033) or off (`on` false, as --no-combinations writes
    it); else its mode and order source."""
    co = d.get("combinations")
    if not isinstance(co, dict) or not co.get("on"):
        return NOT_RUN
    return f"{co.get('mode')} (order {co.get('order_source')})"


def _leverage(d):
    lev = (d.get("diagnostics") or {}).get("leverage")
    label = lev.get("label") if isinstance(lev, dict) else None
    return NOT_RUN if label is None else label


def _libraries(d) -> dict:
    return (d.get("provenance") or {}).get("libraries") or {}


def _major_minor(v):
    return None if v is None else ".".join(str(v).split(".")[:2])


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _dex(a, b):
    return math.log10(a / b) if _finite(a) and _finite(b) and a > 0 and b > 0 else None


def _numeric_quantity(q) -> bool:
    from sraging.claims.combinations import KEYS
    return q in ("eta", "epsilon") or q in KEYS


# ---------------------------------------------------------------------------------------- the layers
class _Acc:
    def __init__(self):
        self.categorical, self.numeric, self.excluded, self.differences, self.reported = [], [], [], [], []

    def diff(self, layer, field, m, r, dex=None):
        self.differences.append({"layer": layer, "field": field, "mine": m, "reference": r, "dex": dex})

    def cat(self, field, m, r, layer="categorical") -> bool:
        self.categorical.append(field)
        if m != r:
            self.diff(layer, field, m, r)
            return False
        return True

    def exclude(self, field, why):
        self.excluded.append({"field": field, "why": why})

    def report(self, field, m, r):
        self.reported.append({"field": field, "mine": m, "reference": r})


def _claims_layer(acc, cm, cr, tau):
    """The claim set, each shape, each end's box flag (and edge, when both are box-limited), then the data-determined
    ends of eta, epsilon and each combination in both within tau. An end whose shape or box flag differs is already a
    categorical difference and is not compared numerically; an end present in one and missing in the other, shapes
    equal, is a categorical difference (never a numeric skip)."""
    acc.cat("claims", sorted(cm), sorted(cr))
    for q in [q for q in cr if q in cm]:
        a, b = cm[q], cr[q]
        same_shape = acc.cat(f"{q}.shape", a.get("shape"), b.get("shape"))
        fa, fb = box_flags(a), box_flags(b)
        same_flag = {}
        for side, _ in SIDES:
            same_flag[side] = acc.cat(f"{q}.{side}.box_limited", fa[side]["box_limited"], fb[side]["box_limited"])
            if same_flag[side] and fb[side]["box_limited"]:
                acc.cat(f"{q}.{side}.edge", fa[side]["edge"], fb[side]["edge"])
        if not _numeric_quantity(q):
            continue
        for side, key in SIDES:
            f = f"{q}.{side}"
            if not same_shape:
                acc.exclude(f, "shape differs (categorical)")
            elif not same_flag[side]:
                acc.exclude(f, "box flag differs (categorical)")
            elif fb[side]["box_limited"]:
                acc.exclude(f, f"box-limited, {fb[side]['edge']}")
            elif a.get(key) is None and b.get(key) is None:
                acc.exclude(f, f"no {key} end (shape {b.get('shape')})")
            elif a.get(key) is None or b.get(key) is None:
                acc.diff("categorical", f, a.get(key), b.get(key))
            else:
                acc.numeric.append(f)
                dex = _dex(a[key], b[key])
                if dex is None or abs(dex) > tau:
                    acc.diff("numeric", f, a[key], b[key], dex)


def _checks_warnings_leverage(acc, m, r):
    ck_m = {c.get("code"): c for c in m.get("checks") or []}
    ck_r = {c.get("code"): c for c in r.get("checks") or []}
    for code in list(ck_r) + [c for c in ck_m if c not in ck_r]:
        a, b = ck_m.get(code), ck_r.get(code)
        if a is None or b is None:
            acc.categorical.append(f"checks.{code}")
            acc.diff("categorical", f"checks.{code}", "absent" if a is None else {"ran": a.get("ran"), "fired": a.get(
                "fired")}, "absent" if b is None else {"ran": b.get("ran"), "fired": b.get("fired")})
            continue
        acc.cat(f"checks.{code}.ran", a.get("ran"), b.get("ran"))
        acc.cat(f"checks.{code}.fired", a.get("fired"), b.get("fired"))
    acc.cat("warnings", sorted({w.get("code") for w in m.get("warnings") or []}),
            sorted({w.get("code") for w in r.get("warnings") or []}))
    acc.cat("leverage.label", _leverage(m), _leverage(r))


def _raw_and_points(acc, cm, cr):
    for q, why in (("beta", WHY_BETA), ("kappa", WHY_KAPPA)):
        if q in cm or q in cr:
            acc.exclude(q, why)
    acc.exclude("points", WHY_POINTS)


def _install(m, r, tol) -> _Acc:
    acc = _Acc()
    acc.cat("schema", m.get("schema"), r.get("schema"))
    acc.cat("status", m.get("status"), r.get("status"))
    acc.cat("calibrator", _calibrator(m), _calibrator(r))
    acc.cat("runtime.x64", _x64(m), _x64(r))
    com, cor = m.get("cohort") or {}, r.get("cohort") or {}
    for k in ("n", "n_deaths", "n_censored"):
        acc.cat(k, com.get(k), cor.get(k))
    acc.cat("delta", _delta(m), _delta(r))
    acc.cat("window", _window(m), _window(r))
    acc.cat("time_unit", _time_unit(m), _time_unit(r))
    acc.cat("combinations", _combinations(m), _combinations(r))
    cm, cr = _claims(m), _claims(r)
    _claims_layer(acc, cm, cr, tol["tau_dex"])
    _checks_warnings_leverage(acc, m, r)
    lm, lr = _libraries(m), _libraries(r)
    for lib in LIBRARIES:
        acc.cat(f"libraries.{lib}", lm.get(lib), lr.get(lib))
    acc.cat("libraries.python", _major_minor(lm.get("python")), _major_minor(lr.get("python")))
    acc.report("python.patch", lm.get("python"), lr.get("python"))
    acc.numeric.append("loglik")
    a, b = m.get("loglik"), r.get("loglik")
    if not (_finite(a) and _finite(b)) or abs(a - b) > tol["tau_loglik"]:
        acc.diff("numeric", "loglik", a, b)
    _raw_and_points(acc, cm, cr)
    if _combinations(m) == NOT_RUN == _combinations(r):
        acc.exclude("combinations", NOT_RUN)
    return acc


def _preparation(d) -> dict:
    """FR-009's preparation fields. delta and window are compared in days when the time unit converts
    (`sraging.units`), rounded to 1e-6 day as the fingerprint is: the same animals held in days and in weeks have
    equal preparations, and differ only in the time unit."""
    from sraging.units import UNITS
    co, unit = d.get("cohort") or {}, _time_unit(d)
    per = UNITS.get(unit) if isinstance(unit, str) else None

    def days(x):
        return x if per is None or not _finite(x) else round(float(x) * per, 6)
    shown = "days" if per is not None else unit
    delta = "continuous" if co.get("continuous") else f"{days(co.get('delta'))!r} {shown}"
    w = _window(d)
    window = None if w is None else f"[{', '.join(str(days(x)) for x in w)}] {shown}"
    return {"data_sha256": f"{co.get('data_sha256')} in {co.get('data_unit')}", "n": co.get("n"),
            "n_deaths": co.get("n_deaths"), "n_censored": co.get("n_censored"), "delta": delta, "window": window,
            "time_unit": unit, "calibrator": _calibrator(d), "combinations": _combinations(d)}


def _convert_claims(cm, frm, to) -> dict:
    """The claims in unit `to`: each end and point times `units.factor(frm, to)` to its time power (eta 2, a rate 1,
    kappa 0; `claims.combinations.LSR_POWER`)."""
    from sraging.claims.combinations import LSR_POWER
    from sraging.units import factor
    s = factor(frm, to)
    out = {}
    for q, c in cm.items():
        c = dict(c)
        for k in ("lower", "upper", "point"):
            if _finite(c.get(k)):
                c[k] = c[k] * s ** LSR_POWER[q]
        out[q] = c
    return out


def _protocol(m, r) -> _Acc:
    acc = _Acc()
    # T069 (Naveh "Fix both"): a fit that did not finish is not a preparation the protocol can pass on, so status is
    # gated (categorical) in protocol mode; schema and runtime.x64 stay reported
    acc.cat("status", m.get("status"), r.get("status"))
    pm, pr = _preparation(m), _preparation(r)
    differing = [k for k in PREPARATION if pm[k] != pr[k]]
    units_only = (differing == ["time_unit"] and (m.get("cohort") or {}).get("data_unit") == "days"
                  == (r.get("cohort") or {}).get("data_unit"))
    cm, cr = _claims(m), _claims(r)
    if units_only:
        acc.categorical.extend(k for k in PREPARATION if k != "time_unit")     # time_unit: reported below
        acc.report("time_unit", pm["time_unit"], pr["time_unit"])
        cm = _convert_claims(cm, pm["time_unit"], pr["time_unit"])
    else:
        for k in PREPARATION:
            acc.cat(k, pm[k], pr[k], layer="preparation")
        if differing:
            acc.exclude("claims", "not compared: a preparation field differs (FR-009)")
            return acc
    _claims_layer(acc, cm, cr, PROTOCOL_TAU_DEX)
    _checks_warnings_leverage(acc, m, r)
    acc.exclude("loglik", "not compared in protocol mode")
    _raw_and_points(acc, cm, cr)
    if _combinations(m) == NOT_RUN == _combinations(r):
        acc.exclude("combinations", NOT_RUN)
    acc.exclude("libraries", "reported, not gated: the tester's machine is theirs")
    acc.report("schema", m.get("schema"), r.get("schema"))
    acc.report("runtime.x64", _x64(m), _x64(r))
    lm, lr = _libraries(m), _libraries(r)
    for lib in (*LIBRARIES, "python"):
        acc.report(f"libraries.{lib}", lm.get(lib), lr.get(lib))
    return acc


# ---------------------------------------------------------------------------------------- the lines
def _fmt(x) -> str:
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_fmt(v) for v in x) + "]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k} {_fmt(v)}" for k, v in x.items()) + "}"
    return str(x)


def _say_diff(d) -> str:
    dex = f", dex {d['dex']:.3g}" if d.get("dex") is not None else ""
    return f"{d['layer']} {d['field']} (mine {_fmt(d['mine'])}, reference {_fmt(d['reference'])}{dex})"


def _say(field) -> str:
    if field == "loglik":
        return "log-likelihood"
    if field.endswith(".lo"):
        return field[:-3] + " lower"
    if field.endswith(".hi"):
        return field[:-3] + " upper"
    return field


def _join(items) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _ends_text(numeric) -> str:
    by_q = {}
    for f in numeric:
        if f != "loglik":
            q, side = f.rsplit(".", 1)
            by_q.setdefault(q, []).append("lower" if side == "lo" else "upper")
    if not by_q:
        return "no data-determined end"
    return ", ".join(f"{q} {' and '.join(sides)}" for q, sides in by_q.items())


def _pass_line(mode, tol, acc) -> str:
    if tol["source"] == "sidecar":
        how = f"tau {tol['tau_dex']:g} dex and {tol['tau_loglik']:g} nats from the reference's sidecar"
    elif tol["source"] == "option":
        how = f"tau {tol['tau_dex']:g} dex and {tol['tau_loglik']:g} nats from --tau and --tau-loglik"
    else:
        how = f"tau {tol['tau_dex']:g} dex, the protocol's fixed tolerance"
    compared = f"categorical {len(acc.categorical)} fields equal; {_ends_text(acc.numeric)} within tau"
    if "loglik" in acc.numeric:
        compared += f"; log-likelihood within {tol['tau_loglik']:g} nats"
    groups = {}
    for e in acc.excluded:
        groups.setdefault(e["why"], []).append(_say(e["field"]))
    nots = [f"{_join(fs)} ({why})" for why, fs in groups.items()]
    for r in acc.reported:
        extra = f", mine's claims converted to {r['reference']}" if r["field"] == "time_unit" else ""
        nots.append(f"{r['field']} (reported: mine {_fmt(r['mine'])}, reference {_fmt(r['reference'])}{extra})")
    return f"PASS ({mode}, {how}): {compared}; not compared: {', '.join(nots) or 'nothing'}."


def _fail_line(mode, differences) -> str:
    return (f"FAIL ({mode}): {len(differences)} difference(s): " + "; ".join(_say_diff(d) for d in differences))


# ---------------------------------------------------------------------------------------- check
def _source(path) -> dict:
    if path is None:
        return {"path": None, "sha256": None}
    p = os.fspath(path)
    return {"path": p, "sha256": _sha256_file(p) if os.path.isfile(p) else None}


def check(mine, ref, *, protocol=False, tau=None, tau_loglik=None, ref_path=None, mine_path=None) -> CheckResult:
    """Compare MINE with the reference (contracts/check.md). Install mode: the categorical layer, then the
    data-determined ends within tau and the log-likelihood within tau_loglik, tau from the reference's sidecar (given
    `ref_path`) or from `tau`/`tau_loglik`. Protocol mode: the refusals, the preparation fields, then shapes, flags,
    checks, warnings, the leverage label and the ends within 0.03 dex. Refused by name (UnsupportedOptionError): a
    ComparisonResult, an unknown schema, half a fingerprint, an unknown claim quantity, no tau; in protocol mode
    "input units" or no fingerprint. TauSourceError (a subclass) is a usage error: two tau sources, half a pair, tau
    with protocol."""
    who_m = "MINE" + (f" ({os.fspath(mine_path)})" if mine_path is not None else "")
    who_r = "REFERENCE" + (f" ({os.fspath(ref_path)})" if ref_path is not None else "")
    m, r = _as_dict(mine, who_m), _as_dict(ref, who_r)
    _refuse(m, who_m)
    _refuse(r, who_r)
    if protocol:
        if tau is not None or tau_loglik is not None:
            raise TauSourceError("--tau", "--tau and --tau-loglik do not apply with --protocol: protocol mode's "
                                          f"tolerance is the fixed {PROTOCOL_TAU_DEX:g} dex and it compares no "
                                          "log-likelihood (FR-009)")
        for d, who in ((m, who_m), (r, who_r)):
            if _time_unit(d) == "input units":
                raise UnsupportedOptionError("--protocol", f"{who}'s time unit is 'input units': --protocol compares "
                                                           f"preparations in a named unit; fit again with --time-unit")
            if (d.get("cohort") or {}).get("data_sha256") is None:
                raise UnsupportedOptionError("--protocol", f"{who} has no cohort.data_sha256: --protocol compares the "
                                                           f"data fingerprint (cohort.data_sha256 and data_unit), "
                                                           f"which sraging fit-cohort writes; a result fitted through "
                                                           f"the Python API carries none")
        tol = {"tau_dex": PROTOCOL_TAU_DEX, "tau_loglik": None, "source": "protocol 0.03"}
        acc, mode = _protocol(m, r), "protocol"
    else:
        src = tau_source(ref_path, tau, tau_loglik)
        tol = {"tau_dex": src["tau_dex"], "tau_loglik": src["tau_loglik"], "source": src["source"]}
        acc, mode = _install(m, r, tol), "install"
    acc.differences.sort(key=lambda d: LAYER_ORDER[d["layer"]])
    verdict = "FAIL" if acc.differences else "PASS"
    line = _fail_line(mode, acc.differences) if acc.differences else _pass_line(mode, tol, acc)
    return CheckResult(verdict=verdict, mode=mode, mine=_source(mine_path), reference=_source(ref_path),
                       tolerance=tol, compared={"categorical": acc.categorical, "numeric": acc.numeric,
                                                "excluded": acc.excluded},
                       differences=acc.differences, reported=acc.reported, pass_line=line)


# ---------------------------------------------------------------------------------------- the CLI (T021)
def add_parser(subparsers):
    """`sraging check MINE.json REFERENCE.json [--protocol] [--tau DEX --tau-loglik NATS] [--json OUT]`."""
    q = subparsers.add_parser(
        "check", help="compare two fits: does my install (or my preparation) compute what the reference does?",
        description="Compare MINE (a FitResult JSON) with REFERENCE. Install mode (the default): every categorical "
                    "field equal, the data-determined ends within tau and the log-likelihood within tau_loglik, tau "
                    "from the reference's sidecar <stem>.tau.json or from --tau and --tau-loglik. --protocol: the "
                    "fit's status and the preparation fields first (the data fingerprint, n, deaths, censored, delta, "
                    "window, time unit, calibrator, combinations), then shapes, box flags, checks, warnings and the leverage label, and "
                    "the ends within 0.03 dex. Exit 0 PASS, 1 FAIL, 2 usage, 4 refused by name, 5 other.")
    q.add_argument("mine", metavar="MINE.json", help="your FitResult (sraging fit-cohort --json)")
    q.add_argument("reference", metavar="REFERENCE.json", help="the reference FitResult")
    q.add_argument("--protocol", action="store_true",
                   help="compare how two people prepared the same cohort: 0.03 dex (dex: log10 units) on the "
                        "ends, no log-likelihood; both results need a data fingerprint and a named time unit")
    q.add_argument("--tau", type=float, metavar="DEX",
                   help="the tolerance on the data-determined ends, in dex (log10 units; only without a matching sidecar)")
    q.add_argument("--tau-loglik", type=float, metavar="NATS",
                   help="the tolerance on the maximised log-likelihood, in nats (natural-log units; given with --tau)")
    q.add_argument("--json", metavar="OUT", help="also write the check result (sraging.check/1) here")
    return q


def main(args) -> int:
    loaded = {}
    for path in (args.mine, args.reference):
        try:
            with open(path) as fh:
                loaded[path] = json.load(fh)
        except (OSError, ValueError) as ex:
            print(f"sraging check: cannot read {path}: {type(ex).__name__}: {ex}", file=sys.stderr)
            return 5
    mine, ref = loaded[args.mine], loaded[args.reference]
    try:
        res = check(mine, ref, protocol=args.protocol, tau=args.tau, tau_loglik=args.tau_loglik,
                    ref_path=args.reference, mine_path=args.mine)
    except TauSourceError as ex:
        print(f"sraging check: refused ({ex.option}): {ex}", file=sys.stderr)
        return 2
    except UnsupportedOptionError as ex:
        print(f"sraging check: refused ({ex.option}): {ex}", file=sys.stderr)
        return 4
    except Exception as ex:  # noqa: BLE001 -- exit 5 names it; the traceback is not the user's
        print(f"sraging check: failed: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 5
    for line in res.lines():
        print(line)
    if args.json:
        try:
            res.to_json(args.json)
        except OSError as ex:
            print(f"sraging check: cannot write --json {args.json}: {ex}", file=sys.stderr)
            return 5
        print(f"-> {args.json}")
    return 0 if res.verdict == "PASS" else 1
