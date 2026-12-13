"""Spec 008's reading key (tasks T035; research R17; data-model "Reading key").

    key = build_key(result_json_dict);  key_sha256(key)

Generated from the tester's FitResult JSON alone (shapes, the box flags of `sraging.check.box_flags`, warnings, the
leverage label, the time unit) and never from the report (this module imports nothing from `sraging.report`). Written
before the observer reads the answers; the observer scores r1-r7 against it, the tool does not.

Removal quantities (q2, r5): beta and every combination claim that names rbar or beta (kappa alone is not one, nor is
eta_over_eps; reading-the-report's "Is removal measured?"). An end is from the data when the claim has it (closed, or
the bound's own side) and it is not box-limited: `removal_ends_from_data` lists every such end of a removal quantity
and `removal_lower_from_data` its lower ends (sr-naveh T062 B2: one end from the data is a measurement; a lower end
means removal is present, an upper end caps it). q1 lists the quantities bounded on both sides: shape closed, neither
end box-limited. r7 (T062 S4): q1's answer must list the key's q1 and q4's must give kappa's shape.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path[:0] = [p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"),) if p not in sys.path]

from sraging.check import box_flags  # noqa: E402

SCHEMA = "sraging.fitresult/4"
KEY_SCHEMA = "sraging.reading-key/1"
PARAMS = ("eta", "beta", "epsilon", "kappa")
OPEN_SIDE = {"lower_bound": "above", "upper_bound": "below"}


class ReadingKeyError(ValueError):
    pass


def _bounded(claim):
    f = box_flags(claim)
    return claim.get("shape") == "closed" and not f["lo"]["box_limited"] and not f["hi"]["box_limited"]


def _why_excluded(claim):
    if claim.get("shape") != "closed":
        return f"shape {claim.get('shape')}"
    f = box_flags(claim)
    sides = [(s, f[k]["edge"]) for k, s in (("lo", "lower"), ("hi", "upper")) if f[k]["box_limited"]]
    return "; ".join(f"{s} end box-limited ({e})" for s, e in sides)


def _ends_from_data(q, claim):
    """[q.lo, q.hi]: the ends the claim has (closed, or its bound's side) that are not box-limited."""
    shape, f = claim.get("shape"), box_flags(claim)
    out = []
    if shape in ("closed", "lower_bound") and claim.get("lower") is not None and not f["lo"]["box_limited"]:
        out.append(f"{q}.lo")
    if shape in ("closed", "upper_bound") and claim.get("upper") is not None and not f["hi"]["box_limited"]:
        out.append(f"{q}.hi")
    return out


def _code(w):
    return str(w.get("code")) if isinstance(w, dict) else str(w)


def build_key(result: dict) -> dict:
    if not isinstance(result, dict) or result.get("schema") != SCHEMA:
        raise ReadingKeyError(f"reading key: unsupported result schema {result.get('schema') if isinstance(result, dict) else type(result).__name__!r}; "
                              f"this reads {SCHEMA}")
    claims = result.get("claims") or {}
    for p in ("beta", "kappa"):
        if p not in claims:
            raise ReadingKeyError(f"reading key: the result has no claim for {p}")
    q1 = [q for q, c in claims.items() if _bounded(c)]
    excluded = {q: _why_excluded(c) for q, c in claims.items() if q not in q1}
    removal = [q for q in claims if q not in PARAMS and any(t in q for t in ("rbar", "beta"))]
    q2 = {"beta": {"shape": claims["beta"].get("shape"), "box": box_flags(claims["beta"])},
          "kappa": {"shape": claims["kappa"].get("shape"), "box": box_flags(claims["kappa"])},
          "combinations": {q: {"shape": claims[q].get("shape"), "box": box_flags(claims[q]),
                               "bounded_by_data": _bounded(claims[q])} for q in removal}}
    ends = [e for q in ["beta"] + removal for e in _ends_from_data(q, claims[q])]
    q2["removal_ends_from_data"] = ends
    q2["removal_lower_from_data"] = [e for e in ends if e.endswith(".lo")]
    checks = result.get("checks") or []
    warnings = sorted({_code(w) for w in result.get("warnings") or []}
                      | {c["code"] for c in checks if c.get("fired")})
    lev = ((result.get("diagnostics") or {}).get("leverage"))
    label = lev.get("label") if isinstance(lev, dict) else None
    q3 = {"warnings": warnings, "leverage_label": label if label in ("flag", "failed") else None,
          "leverage_not_run": not isinstance(lev, dict),
          "checks_not_run": sorted(c["code"] for c in checks if not c.get("ran", True))}
    ks = claims["kappa"].get("shape")
    side = OPEN_SIDE.get(ks)
    q4 = {"kappa_shape": ks, "open_side": side,
          "answer": "kappa is not determined" if ks == "none"
          else f"kappa: shape {ks}" + (f", open {side}" if side else "")}
    boxed = {f"{q}.{e}": f[e2]["edge"] for q, c in claims.items() for f in [box_flags(c)]
             for e2, e in (("lo", "lo"), ("hi", "hi")) if f[e2]["box_limited"]}
    open_above = [q for q, c in claims.items()
                  if c.get("shape") in ("lower_bound", "none") or box_flags(c)["hi"]["box_limited"]]
    facts = {
        "r1": {"kappa_hat_is_estimate": False, "beta_hat_is_estimate": False},
        "r2": {"box_limited_ends": boxed},
        "r3": {"must_name": sorted(warnings + ([f"leverage:{label}"] if q3["leverage_label"] else []))},
        "r4": {"open_above": open_above},
        "r5": {"removal_ends_from_data": q2["removal_ends_from_data"],
               "removal_lower_from_data": q2["removal_lower_from_data"],
               "beta_upper_is_box": box_flags(claims["beta"])["hi"]["box_limited"]},
        "r6": {"time_unit": (result.get("theta_hat") or {}).get("time_unit"),
               "unitless": ["kappa"]},
        "r7": {"q1_must_list": q1, "q4_must_give": q4["answer"]},
    }
    return {"schema": KEY_SCHEMA, "source": {"result_schema": result["schema"]},
            "q1": {"quantities": q1, "excluded": excluded}, "q2": q2, "q3": q3, "q4": q4, "facts": facts}


def key_sha256(key: dict) -> str:
    """sha256 of the key's canonical JSON (sorted keys, no spaces), the `key_sha256` of the session record."""
    body = {k: v for k, v in key.items() if k != "key_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write the reading key of a FitResult JSON (before the observer reads the answers).")
    ap.add_argument("result")
    ap.add_argument("--out", help="write the key (with its key_sha256) here")
    a = ap.parse_args(argv)
    try:
        key = build_key(json.load(open(a.result)))
    except ReadingKeyError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    key["key_sha256"] = key_sha256(key)
    text = json.dumps(key, indent=1, sort_keys=True)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(f"key_sha256 {key['key_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
