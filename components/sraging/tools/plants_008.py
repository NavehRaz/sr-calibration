"""Spec 008's plants for `sraging check` (P3; tasks T020, T060; research R8; FR-022; contracts/check.md "The plants").

    plants = build(reference, v033_result, tau, tau_loglik)            # [{id, change, json, expected, fields, ...}]
    rows = run_plants(plants, reference, check=sraging.check.check, tau=tau, tau_loglik=tau_loglik)
    protocol = build_protocol(reference, ages, events, delta)           # [{id, mine, reference, expected, ...}]

**Each plant** is a JSON copy of the P2 `--no-combinations` reference with one change, except P-a′, which starts from
the stored v033 result (`examples/results/itp_c2016_het3_control_female.json`) with its calibrator set to the
reference's. `expected` is "FAIL", "PASS" or "reported" (check cannot see the change: it passes, and Not covered says
so). `fields` are the differing fields the plant must produce, exactly (B2): a plant passes its test only if `check`
gives the expected verdict with exactly these fields (`judge`). The fields are written from the table, not read from
`check`; where a plant's change is numeric, its fields are computed from the stored values against tau:
- **P-a** (η and ε ends and the log-likelihood replaced by the stored v033 values): every data-determined end the v033
  value moves by more than tau, and the log-likelihood if it moves by more than tau_loglik. None: "reported".
  On the stored J result the v033 values sit 7.1e-3 dex away on ε's upper end and 2.3e-4 nats away on the
  log-likelihood, so P-a fails on the log-likelihood at tau_loglik's floor (1e-4) even when tau >= 7.1e-3.
- **P-a′**: the table's three (η's and β's box flag at the end the reference marks box-limited, and the leverage
  label), plus the v033 shifts above tau as for P-a (the plant is the whole v033 result).
- the other rows as the table: P-b n and n_censored; P-c delta; P-d epsilon.shape; P-e warnings; P-f libraries.jax;
  P-h epsilon.lo; P-i loglik; P-k each end carrying `kappa<=300`; self, each P1 host (`hosts=`), P-g (eta.hi listed
  as excluded) and P-j pass.
A plant that cannot be built on this reference (no censored row, a continuous cohort, no `kappa<=300` edge, ...) is
refused by name (ValueError), never skipped. The P3 run on the real reference is T060; this module only builds and
judges. No fit runs.
"""
from __future__ import annotations

import copy
import math
import re

from sraging.check import box_flags
from sraging.errors import UnsupportedOptionError

PLANT_IDS = ("P-a", "P-a′", "P-b", "P-c", "P-d", "P-e", "P-f", "P-h", "P-i", "P-k", "self", "P-g", "P-j")
EDGE_FROM, EDGE_TO = "kappa<=300", "kappa<=3000"
_EDGE_TEXT = (re.compile(r"kappa<=300(?![0-9.])"), re.compile(r"kappa_max = 300(?![0-9.])"))
_EDGE_TEXT_TO = ("kappa<=3000", "kappa_max = 3000")
SIDES = (("lo", "lower"), ("hi", "upper"))
_JAX_FROM, _JAX_TO = "0.11.1", "0.11.0"         # P-f: jax 0.11.1 -> 0.11.0 (or back, if the reference has 0.11.0)


def _plain(x) -> dict:
    return copy.deepcopy(x if isinstance(x, dict) else x.to_dict())


def _refuse(pid, why):
    raise ValueError(f"plant {pid} cannot be built on this reference: {why}")


def _dex(a, b):
    return abs(math.log10(a / b))


def _plant(pid, change, d, expected, fields, **extra) -> dict:
    return {"id": pid, "change": change, "json": d, "expected": expected, "fields": list(fields), **extra}


def _v033_shifts(ref, v, tau, tau_loglik) -> list:
    """The ends of eta and epsilon data-determined in both (R6) that v's values move by more than tau, then the
    log-likelihood if it moves by more than tau_loglik."""
    out = []
    for q in ("eta", "epsilon"):
        a, b = ref["claims"][q], v["claims"][q]
        fa, fb = box_flags(a), box_flags(b)
        for side, key in SIDES:
            if fa[side]["box_limited"] or fb[side]["box_limited"] or a.get(key) is None or b.get(key) is None:
                continue
            if _dex(b[key], a[key]) > tau:
                out.append(f"{q}.{side}")
    if abs(v["loglik"] - ref["loglik"]) > tau_loglik:
        out.append("loglik")
    return out


def build(reference, v033_result, tau, tau_loglik, *, hosts=None) -> list:
    """The plants of contracts/check.md's table, in its order (`hosts`: {label: that host's fit} adds a must-pass
    plant per P1 host, after self)."""
    for name, x in (("tau", tau), ("tau_loglik", tau_loglik)):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
            raise ValueError(f"{name} must be a finite number > 0, got {x!r}")
    ref, v = _plain(reference), _plain(v033_result)
    rc = ref["claims"]
    plants = []

    pa = copy.deepcopy(ref)
    for q in ("eta", "epsilon"):
        for _, key in SIDES:
            pa["claims"][q][key] = v["claims"][q][key]
    pa["loglik"] = v["loglik"]
    fa = _v033_shifts(ref, v, tau, tau_loglik)
    plants.append(_plant("P-a", "eta and epsilon ends and the log-likelihood replaced by the stored v033 values", pa,
                         "FAIL" if fa else "reported", fa))

    pa2 = copy.deepcopy(v)
    pa2["provenance"]["calibrator"] = copy.deepcopy(ref["provenance"]["calibrator"])
    flags = []
    for q in ("eta", "beta"):
        mine = [f"{q}.{side}.box_limited" for side, _ in SIDES
                if box_flags(rc[q])[side]["box_limited"] and not box_flags(v["claims"][q])[side]["box_limited"]]
        if not mine:
            _refuse("P-a′", f"the reference marks no end of {q} box-limited that the v033 result does not")
        flags += mine
    if ((ref.get("diagnostics") or {}).get("leverage") or {}).get("label") is None:
        _refuse("P-a′", "the reference carries no leverage label")
    plants.append(_plant("P-a′", "the stored v033 result, calibrator set to the reference's", pa2, "FAIL",
                         flags + ["leverage.label"] + _v033_shifts(ref, v, tau, tau_loglik)))

    pb = copy.deepcopy(ref)
    if not pb["cohort"].get("n_censored"):
        _refuse("P-b", "the reference has no censored row to drop")
    pb["cohort"]["n"] -= 1
    pb["cohort"]["n_censored"] -= 1
    plants.append(_plant("P-b", "one censored row dropped", pb, "FAIL", ["n", "n_censored"]))

    pc = copy.deepcopy(ref)
    if pc["cohort"].get("continuous") or not pc["cohort"].get("delta"):
        _refuse("P-c", "the reference is continuous: there is no delta to multiply by 7")
    pc["cohort"]["delta"] = pc["cohort"]["delta"] * 7
    plants.append(_plant("P-c", "delta x 7 (1 -> 7)", pc, "FAIL", ["delta"]))

    pd = copy.deepcopy(ref)
    if rc["epsilon"].get("shape") != "closed":
        _refuse("P-d", f"epsilon's shape is {rc['epsilon'].get('shape')!r}, not closed")
    pd["claims"]["epsilon"]["shape"] = "upper_bound"
    plants.append(_plant("P-d", "epsilon's shape closed -> upper_bound", pd, "FAIL", ["epsilon.shape"]))

    from sraging.result import CHECK_CODES
    pe = copy.deepcopy(ref)
    have = {w.get("code") for w in pe.get("warnings") or []}
    code = next(c for c in CHECK_CODES if c not in have)
    pe["warnings"] = list(pe.get("warnings") or []) + [{"code": code, "message": "planted by tools/plants_008.py (P-e)",
                                                        "data": {}}]
    plants.append(_plant("P-e", f"a warning added ({code})", pe, "FAIL", ["warnings"]))

    pf = copy.deepcopy(ref)
    libs = pf["provenance"]["libraries"]
    libs["jax"] = _JAX_TO if libs.get("jax") != _JAX_TO else _JAX_FROM
    plants.append(_plant("P-f", f"jax {ref['provenance']['libraries'].get('jax')} -> {libs['jax']}", pf, "FAIL",
                         ["libraries.jax"]))

    ph = copy.deepcopy(ref)
    if box_flags(rc["epsilon"])["lo"]["box_limited"] or rc["epsilon"].get("lower") is None:
        _refuse("P-h", "epsilon's lower end is not data-determined")
    ph["claims"]["epsilon"]["lower"] *= 10 ** (2 * tau)
    plants.append(_plant("P-h", "epsilon's lower end moved by 2 tau", ph, "FAIL", ["epsilon.lo"]))

    pi = copy.deepcopy(ref)
    pi["loglik"] += 2 * tau_loglik
    plants.append(_plant("P-i", "the log-likelihood moved by 2 tau_loglik", pi, "FAIL", ["loglik"]))

    pk = copy.deepcopy(ref)
    carrying = [f"{q}.{side}.edge" for q, c in rc.items() for side, _ in SIDES
                if box_flags(c)[side]["box_limited"] and box_flags(c)[side]["edge"] == EDGE_FROM]
    if not carrying:
        _refuse("P-k", f"no claim end carries the box edge {EDGE_FROM}")
    for c in pk["claims"].values():
        info = c.get("label_info") or {}
        if info.get("edge") == EDGE_FROM:
            info["edge"] = EDGE_TO
        text = c.get("label") or ""
        for rx, to in zip(_EDGE_TEXT, _EDGE_TEXT_TO):
            text = rx.sub(to, text)
        c["label"] = text
    plants.append(_plant("P-k", f"the box edge {EDGE_FROM} -> {EDGE_TO} on each end carrying it", pk, "FAIL",
                         carrying))

    plants.append(_plant("self", "the reference against itself", copy.deepcopy(ref), "PASS", []))
    for label, fit in (hosts or {}).items():
        plants.append(_plant(f"hosts:{label}", f"the P1 fit on {label}", _plain(fit), "PASS", []))

    pg = copy.deepcopy(ref)
    if not box_flags(rc["eta"])["hi"]["box_limited"]:
        _refuse("P-g", "eta's upper end is not box-limited")
    pg["claims"]["eta"]["upper"] *= 10 ** 0.5
    plants.append(_plant("P-g", "eta's box-limited upper end moved by 0.5 dex", pg, "PASS", [], listed=["eta.hi"]))

    pj = copy.deepcopy(ref)
    pj["claims"]["epsilon"]["lower"] *= 10 ** (tau / 2)
    pj["loglik"] += tau_loglik / 2
    plants.append(_plant("P-j", "epsilon's lower end moved by tau/2 and the log-likelihood by tau_loglik/2", pj,
                         "PASS", []))
    return plants


def _get(res, key):
    return res[key] if isinstance(res, dict) else getattr(res, key)


def judge(plant, outcome) -> bool:
    """True when `outcome` (a CheckResult, its dict, or the exception check raised) is the plant's expectation:
    FAIL with exactly its fields (and its layer, if it names one); PASS or "reported" with no difference, every
    `listed` field among the excluded and every `reported` field among the reported; "refused" an
    UnsupportedOptionError naming `refused_for`."""
    exp = plant["expected"]
    if exp == "refused":
        return isinstance(outcome, UnsupportedOptionError) and plant["refused_for"] in str(outcome)
    if isinstance(outcome, BaseException):
        return False
    diffs = _get(outcome, "differences")
    got = sorted(d["field"] for d in diffs)
    if exp == "FAIL":
        layer_ok = plant.get("layer") is None or all(d["layer"] == plant["layer"] for d in diffs)
        return _get(outcome, "verdict") == "FAIL" and got == sorted(plant["fields"]) and layer_ok
    excluded = {e["field"] for e in _get(outcome, "compared")["excluded"]}
    reported = {r["field"] for r in _get(outcome, "reported")}
    return (_get(outcome, "verdict") == "PASS" and not got and set(plant.get("listed") or ()) <= excluded
            and set(plant.get("reported") or ()) <= reported)


def run_plants(plants, reference, *, check, tau, tau_loglik) -> list:
    """One row per plant: {id, expected, verdict, fields, ok} (the record plants_008.json lists, R8)."""
    rows = []
    for p in plants:
        res = check(p["json"], reference, tau=tau, tau_loglik=tau_loglik)
        rows.append({"id": p["id"], "expected": p["expected"], "verdict": _get(res, "verdict"),
                     "fields": [d["field"] for d in _get(res, "differences")], "ok": judge(p, res)})
    return rows


# ------------------------------------------------------------------------------------------------ protocol plants
def _in_unit(d, to):
    """`d` written in unit `to`: claims, theta-hat, delta and window converted with sraging.units' factor (each
    quantity to its time power, claims.combinations.LSR_POWER), the fingerprint untouched (it is in days)."""
    from sraging.claims.combinations import LSR_POWER
    from sraging.units import factor
    d = copy.deepcopy(d)
    frm = d["theta_hat"]["time_unit"]
    s = factor(frm, to)
    for q, c in d["claims"].items():
        for k in ("lower", "upper", "point"):
            if c.get(k) is not None:
                c[k] = c[k] * s ** LSR_POWER[q]
    th = d["theta_hat"]
    for k, p in (("eta", 2), ("beta", 1), ("epsilon", 1), ("h_ext", 1)):
        th[k] = th[k] * s ** p
    th["time_unit"] = to
    co = d["cohort"]
    if co.get("delta") is not None:
        co["delta"] = co["delta"] / s
    if co.get("window") is not None:
        co["window"] = [w if isinstance(w, str) else w / s for w in co["window"]]
    return d


def build_protocol(reference, ages, events, delta) -> list:
    """contracts/check.md's protocol plants on two copies of `reference` with the fingerprint of (`ages`, `events`)
    set, in the reference's time unit: the Q2 shift (deaths moved by `delta`: equal counts, another fingerprint) must
    give a `preparation` FAIL naming data_sha256 only; the same fit written in weeks (or days) with an equal
    fingerprint must pass with the time unit reported; "input units" must be refused."""
    import numpy as np

    from sraging.fingerprint import data_sha256
    ref = _plain(reference)
    unit = ref["theta_hat"]["time_unit"]
    a, e = np.asarray(ages, float), np.asarray(events)
    sha, data_unit = data_sha256(a, e, unit)
    base = copy.deepcopy(ref)
    base["cohort"].update(data_sha256=sha, data_unit=data_unit)
    shifted, _ = data_sha256(np.where(e == 1, a + delta, a), e, unit)
    q2 = copy.deepcopy(base)
    q2["cohort"]["data_sha256"] = shifted
    other = "weeks" if unit != "weeks" else "days"
    raw = copy.deepcopy(base)
    raw["theta_hat"]["time_unit"] = "input units"
    raw["cohort"]["data_sha256"], raw["cohort"]["data_unit"] = data_sha256(a, e, "input units")
    return [
        {"id": "Q2 shift", "change": f"deaths moved by delta {delta!r}: equal counts, another fingerprint",
         "mine": q2, "reference": copy.deepcopy(base), "expected": "FAIL", "fields": ["data_sha256"],
         "layer": "preparation"},
        {"id": f"{other} vs {unit}", "change": f"the same fit written in {other}, equal fingerprints",
         "mine": _in_unit(base, other), "reference": copy.deepcopy(base), "expected": "PASS", "fields": [],
         "reported": ["time_unit"]},
        {"id": "input units", "change": "the tester's time unit is 'input units'", "mine": raw,
         "reference": copy.deepcopy(base), "expected": "refused", "fields": [], "refused_for": "input units"},
    ]
