"""A synthetic ComparisonResult for spec 008's unit tests (tasks T043 follow-up): tests/data/comparison_fixture_008.json.

Spec 007's only stored ComparisonResult is the e2e call on an arm of ITP's recalibration run R2, and Naveh held 007's
evidence back from the release (2026-12-09, T043). 008's tests need a ComparisonResult that ships, so this tool keeps
the stored result's structure (its keys, model family, label kinds, provenance fields) and design (window, sizes,
mode, directions), and replaces every result number: each float outside `design` becomes a value drawn from a hash of
its JSON path, the omnibus is set to fixed readable values, and the cohorts get generic names. Nothing in the fixture
is a number of R2's arm.

    .venv/bin/python tools/make_comparison_fixture_008.py     # needs 007's e2e row (the lab's repository only)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO, "tests", "acceptance", "results", "gate_007", "e2e", "C2009_M_Rapa_mid.json")
OUT = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")
NAMES = {"itp_C2009_M_Control": "control_fixture", "C2009_M_Rapa_mid": "arm_fixture"}
#: method constants, not results: kept as they are
KEEP = ("margin_nats", "threshold", "null_box", "critical", "alpha", "level", "box")
#: fixed, readable omnibus values (synthetic)
OMNIBUS = {"Lambda": 9.5, "p": 0.0904}


def synthetic(x: float, path: str) -> float:
    """A value of x's sign and order of magnitude, drawn from the hash of its path (0, inf and nan kept)."""
    if x == 0 or not math.isfinite(x):
        return x
    h = int(hashlib.sha256(path.encode()).hexdigest()[:8], 16)
    mant = 1.0 + (h % 9000) / 1000.0                          # 1.000 .. 9.999
    return math.copysign(float(f"{mant * 10 ** math.floor(math.log10(abs(x))):.4g}"), x)


def scrub(o, path=""):
    if isinstance(o, dict):
        return {NAMES.get(k, k): (v if (path == "" and k == "design") or k in KEEP else scrub(v, f"{path}.{k}"))
                for k, v in o.items()}
    if isinstance(o, list):
        return [scrub(v, f"{path}[{i}]") for i, v in enumerate(o)]
    if isinstance(o, bool) or isinstance(o, int):
        return o
    if isinstance(o, float):
        return synthetic(o, path)
    if isinstance(o, str):
        for a, b in NAMES.items():
            o = o.replace(a, b)
        return o
    return o


def make(source=SOURCE) -> dict:
    res = json.load(open(source))["result"]
    out = scrub(res)
    d = json.loads(json.dumps(res["design"]))
    for role in ("control", "arm"):
        d[role]["name"] = NAMES.get(d[role]["name"], d[role]["name"])
    out["design"] = d
    out["decision"]["omnibus"].update(OMNIBUS)
    return {"note": "synthetic ComparisonResult for spec 008's unit tests (tools/make_comparison_fixture_008.py): the "
                    "structure and design of a real comparison, every result number replaced; not data",
            "result": out}


def main() -> int:
    if not os.path.exists(SOURCE):
        sys.exit(f"make_comparison_fixture_008: {SOURCE} is not here (the lab's repository only)")
    fx = make()
    from sraging.compare.result import ComparisonResult
    ComparisonResult.from_dict(fx["result"])                 # it validates as a ComparisonResult
    with open(OUT, "w") as f:
        json.dump(fx, f, indent=1, allow_nan=True)
        f.write("\n")
    print(f"wrote {os.path.relpath(OUT, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
