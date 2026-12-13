"""ComparisonResult: what a comparison of one treated arm with its own control returns (spec 007 FR-020, FR-034; research
R10; data-model "ComparisonResult").

A new versioned schema beside FitResult (which stays at /4 for spec 008's CLI and report; Df). It is built like
FitResult: a frozen dataclass whose `to_dict` is bit-preserving (`sraging.result.plain`), with `canon` exact for floats
(float.hex) and a read-only `from_dict`. It is validated at construction:

- an "ok" result holds every model of its family (17 windowed, 12 chronic; the design's `directions`; a failed search
  returns what it has, under its own status);
- every label line is MODEL, CODE or METHOD (C3: a conservative omnibus is MODEL, a negative Λ is CODE, the fixed
  mode's inflation is METHOD);
- the coverage line reads "coverage measured at: <design, δ = 0>" or "experimental" (FR-018; XI);
- provenance names the comparator, the configuration, the numerics, the grid policy and every stage switch.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from sraging.compare import decide as _D
from sraging.result import canon as _canon
from sraging.result import plain as _plain

SCHEMA = "sraging.comparisonresult/1"
READABLE = (SCHEMA,)
LABEL_KINDS = ("MODEL", "CODE", "METHOD")
COVERAGE_MEASURED = "coverage measured at:"
EXPERIMENTAL = "experimental"
PROVENANCE_KEYS = ("comparator", "configuration", "numerics", "grid_policy", "stages")


@dataclass(frozen=True)
class ComparisonResult:
    status: str
    design: dict
    hypotheses: dict
    control_alone: dict
    decision: dict
    effects: list
    fixed: dict | None
    leverage: dict
    coverage: str
    labels: list
    provenance: dict
    schema: str = SCHEMA

    def __post_init__(self):
        if self.status == "ok":
            dirs = tuple(self.design.get("directions") or _D.DIRECTIONS)
            missing = [_D.name(S, dirs) for S in _D.family(dirs) if _D.name(S, dirs) not in self.hypotheses]
            if missing:
                raise ValueError(f"an ok ComparisonResult holds every model of the family; missing: "
                                 f"{', '.join(missing)}")
        bad = [lb for lb in self.labels if lb.get("kind") not in LABEL_KINDS]
        if bad:
            raise ValueError(f"every label line is MODEL, CODE or METHOD (C3); got {bad}")
        if not (self.coverage == EXPERIMENTAL or self.coverage.startswith(COVERAGE_MEASURED)):
            raise ValueError(f"the coverage line reads {COVERAGE_MEASURED!r} <design> or {EXPERIMENTAL!r} (FR-018); "
                             f"got {self.coverage!r}")
        missing = [k for k in PROVENANCE_KEYS if k not in self.provenance]
        if missing:
            raise ValueError(f"provenance must name {', '.join(missing)} (FR-020)")

    def to_dict(self) -> dict:
        return _plain({"schema": self.schema, "status": self.status, "design": self.design,
                       "hypotheses": self.hypotheses, "control_alone": self.control_alone,
                       "decision": self.decision, "effects": self.effects, "fixed": self.fixed,
                       "leverage": self.leverage, "coverage": self.coverage, "labels": self.labels,
                       "provenance": self.provenance})

    def to_json(self, path=None) -> str:
        text = json.dumps(self.to_dict(), indent=1, allow_nan=True)
        if path is not None:
            with open(path, "w") as fh:
                fh.write(text + "\n")
        return text

    def canon(self):
        return _canon(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "ComparisonResult":
        if d.get("schema") not in READABLE:
            raise ValueError(f"unknown ComparisonResult schema {d.get('schema')!r}; this sraging reads {READABLE}")
        return cls(status=d["status"], design=d["design"], hypotheses=d["hypotheses"],
                   control_alone=d["control_alone"], decision=d["decision"], effects=d["effects"], fixed=d["fixed"],
                   leverage=d["leverage"], coverage=d["coverage"], labels=d["labels"], provenance=d["provenance"],
                   schema=d["schema"])

    @classmethod
    def from_json(cls, text_or_path) -> "ComparisonResult":
        s = str(text_or_path)
        if not s.lstrip().startswith("{") and os.path.exists(s):
            with open(s) as fh:
                s = fh.read()
        return cls.from_dict(json.loads(s))
