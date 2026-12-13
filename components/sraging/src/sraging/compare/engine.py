"""`compare_engine@1.0.0`: the comparator's configurations and its registration (spec 007 FR-008, FR-020; research R5,
R10, R13).

- **"J minus widen"** (registered): profile_engine's J configuration (numerics v1, `GridPolicy("jax2-1.0.1")`, the
  re-fit trigger, inner polish, bracket bisection and re-centring) with widening to the archive's extents off. 006b
  refuses widening on joint maps; on G3 widening changed 12 of 85 claims and no shape (gate6b M6). The deviation from J
  is stated in provenance. The η ladder steps θ's η only, never an effect coordinate (R5; the walker's rule, not a
  switch).
- **The ITP configuration** (T039; test only, never registered) is added with the census.
"""
from __future__ import annotations

import dataclasses
import math

from sraging.compare import registry as _REG
from sraging.engine.grid import GridPolicy
from sraging.inference import walker as _W

NAME = "compare_engine"
VERSION = "1.0.0"
#: the deviation from J, named wherever the configuration is (FR-008)
DEVIATION_FROM_J = ("widening to the archive's extents is off: 006b refuses it on joint maps, and on G3 it changed 12 "
                    "of 85 claims and no shape (gate6b M6)")

J_MINUS_WIDEN = _W.Configuration(name="J minus widen", numerics="v1", grid=GridPolicy("jax2-1.0.1"),
                                 stages={s: s != "widen" for s in _W.STAGES}, exceptions="raise", ll_source="memo")

SETTINGS = {"configuration": J_MINUS_WIDEN.summary(), "deviation_from_J": DEVIATION_FROM_J,
            "eta_ladder": "theta's eta only; never an effect coordinate (research R5)",
            "effect_box": "ln[0.05, 20] = +-2.9957 unless the comparison states another",
            "alpha": 0.05, "margin_nats": 2.0, "claims_threshold": 3.8415}


def _run(*args, **kwargs):
    from sraging.compare import compare
    return compare(*args, **kwargs)


SPEC = _REG.ComparisonSpec(name=NAME, version=VERSION, configuration=J_MINUS_WIDEN.name, settings=SETTINGS, run=_run)
_REG.register(SPEC)


# --------------------------------------------------------------------------------------------------------------------
# The ITP test configuration (T039; research R13). A test configuration, never registered, like 006b's v033 one: it is
# what ITP's recal engine call (recal/src/engine_adapter.py, effects.py) does, rebuilt from a stored B0 record.

ITP_NSTART = 20          # early_schedule's nstart (J's value; the stored grid_kw does not carry it)
ITP_BASE_H_EXT = 1e-15   # "no hazard": the log layout cannot hold 0 (effects.py H_OFF)


@dataclasses.dataclass(frozen=True)
class ItpConfiguration:
    """numerics v1, scheme bdf2, `GridPolicy("fixed", N, nodes, tau_max, Gtol, L_stored)`, the window at the stored
    snapped edges (raw ones with exact_edges), base h_ext 1e-15. L and the grid are the STORED ones: the Mac's KM mean
    differs on death/censoring ties ([T-KM-TIE-ORDER])."""
    name: str
    numerics: str
    scheme: str
    grid: GridPolicy
    window: tuple
    base_h_ext: float
    exact_edges: bool


def itp_nodes(grid_kw: dict) -> tuple:
    """The graded node schedule ITP marches on, dimensionless (tau = t / L), from the stored grid keywords."""
    from sraging.compat.jax2 import fp_jax
    e = grid_kw["early"]
    _, tau, *_ = fp_jax.early_schedule(grid_kw["dt"], grid_kw["tau_max"], e.get("nstart", ITP_NSTART), e["dt0"],
                                       e["ratio"])
    return tuple(float(x) for x in tau)


def itp_configuration(record: dict, exact_edges: bool = False) -> ItpConfiguration:
    """The ITP test configuration of one stored B0 record (never registered)."""
    a = record["arm"]
    kw = a["grid_kw"]
    grid = GridPolicy("fixed", N=int(kw["N"]), nodes=itp_nodes(kw), tau_max=float(kw["tau_max"]),
                      Gtol=float(kw["Gtol"]), L=float(a["L"]))
    if exact_edges:
        t0, t1 = float(a["start_day_raw"]), a.get("stop_day_raw")
    else:
        t0, t1 = float(a["t0_snapped"]), a.get("t1_snapped")
    return ItpConfiguration(name="ITP", numerics="v1", scheme=str(kw.get("scheme", "bdf2")), grid=grid,
                            window=(t0, math.inf if t1 is None else float(t1)), base_h_ext=ITP_BASE_H_EXT,
                            exact_edges=bool(exact_edges))
