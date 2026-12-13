"""A comparison's design: its refusals, its maps and the arm's segments (spec 007 T011; FR-006, FR-009, FR-019;
contracts/python-api.md; data-model "ParameterMap.comparison").

`design(control, arm, window=..., ...)` checks a comparison request completely before anything is built or compiled and
returns a `ComparisonDesign`; `compare(...)` is the entry point (`sraging.compare.compare`), which later tasks extend
past the design: the family's fits (T019), fixed mode (T021) and the result (T022).

Refused by name (`UnsupportedOptionError`, its message naming the task or spec that takes the case):
- more than one arm per control ([T-INTERV-MULTIARM]);
- heterogeneity (PHASE_PLAN row 007b);
- entry ages and fit windows ([T-ENGINE-WINDOW]), a per-row delta, mismatched time units
  (`inference.coords.check_comparison_cohorts`; each cohort keeps its own delta);
- several windows ([T-INTERV-INTERMITTENT]), a malformed window, t1 <= t0 (`inference.coords.comparison_window`);
- xc and h_ext effects ([T-ENGINE-XC-PROGRAM-CACHE], [T-ENGINE-XC-WINDOWS-DT], 007b), chronic A (A with t0 = 0), an
  unknown or repeated direction (`inference.coords.comparison_directions`), in `directions` or in `intervals`;
- an unknown mode, intervals or comparator;
- an arm with no deaths at or after t0 (its effects would be unidentified).

The family's directions: `directions=None` gives all five, (eta, beta, epsilon, kappa, A), when t0 > 0, and the four SR
directions when t0 = 0: there A is eta's direction (FR-006: A is windowed only), so a chronic comparison's family leaves
it out rather than refuse the comparison; naming A with t0 = 0 is refused. Every model's map carries the arm's five
slots on the one window (one mesh, research R3), whatever its free effects.

FR-019: nothing in sraging.compare draws a survival curve under segments through the engine's curve routine, which is
off by up to 2.5e-3 in S near the beta box ([T-CURVES-SEGMENT-GRID]); tests/unit/test_compare_refusals.py checks this
package statically.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sraging.cohort import Cohort
from sraging.errors import UnsupportedOptionError
from sraging.inference.coords import (DIRECTIONS, MODES, SLOTS, ParameterMap, check_comparison_cohorts,
                                      comparison_directions, comparison_window)
from sraging.inference.objective import window_segments

#: the comparator `compare` runs by default (compare/registry.py; compare/engine.py registers it)
DEFAULT_COMPARATOR = "compare_engine@1.0.0"
#: `intervals` by keyword: the selected set's effects (the default, FR-016) or none; or a list of directions
INTERVALS = ("selected", "none")
MULTIARM = ("more than one arm per control in one fit is refused (FR-009): a comparison is one treated arm against its "
            "own control; [T-INTERV-MULTIARM] takes multi-arm designs")
HETEROGENEITY = ("heterogeneity is refused in spec 007 (FR-009): a comparison of heterogeneous cohorts is PHASE_PLAN "
                 "row 007b's")
#: what `compare` reaches today, and the tasks that take it further
NOT_YET = ("compare(): the design is checked and its maps and segments are built (sraging.compare.effects.design); "
           "fitting the family is spec 007 T019 (compare/family.py), fixed mode T021 (compare/fixed.py) and the "
           "ComparisonResult T022")


@dataclass(frozen=True, eq=False)
class ComparisonDesign:
    """A checked comparison request: the two cohorts, the window (t0, t1) with t1 = inf when open, the mode, the
    family's directions (canonical order), `intervals` ("selected", "none" or a tuple of directions) and the
    comparator's name@version."""

    control: Cohort
    arm: Cohort
    window: tuple
    mode: str
    directions: tuple
    intervals: object
    comparator: str

    def map(self, free, *, theta_C=None, theta_role=None) -> ParameterMap:
        """One model's map: `free`, the model's effects (a subset of the family's directions; () is the null), as
        `ParameterMap.comparison` builds it on this design's window and mode. Every model carries the arm's five
        slots, so every model of the design shares one mesh (R3)."""
        fr = comparison_directions(free, self.window[0], what="free")
        out = [p for p in fr if p not in self.directions]
        if out:
            raise UnsupportedOptionError(out[0], f"{out[0]!r} is not a direction of this design's family "
                                         f"{self.directions}")
        return ParameterMap.comparison(self.control, self.arm, directions=fr, window=self.window, mode=self.mode,
                                       theta_C=theta_C, theta_role=theta_role)

    def segments(self):
        """The arm's engine segments: one multiplier Segment per slot of SLOTS on the window, value 1."""
        return window_segments(self.window, SLOTS)


def _comparator(comparator) -> str:
    if not isinstance(comparator, str):
        raise UnsupportedOptionError("comparator", f"the comparator is a name (\"{DEFAULT_COMPARATOR}\"), got "
                                     f"{comparator!r}")
    from sraging.compare import registry as _REG          # loaded on call: the package stays light at import
    try:
        spec = _REG.get(comparator)
    except KeyError as ex:
        raise UnsupportedOptionError("comparator", f"unknown comparator {comparator!r} ({ex.args[0]}); spec 007 "
                                     f"registers {DEFAULT_COMPARATOR}") from None
    return f"{spec.name}@{spec.version}"


def _intervals(intervals, t0, directions):
    if isinstance(intervals, str):
        if intervals not in INTERVALS:
            raise UnsupportedOptionError("intervals", f"intervals is one of {INTERVALS} or a list of directions, got "
                                         f"{intervals!r}")
        return intervals
    if isinstance(intervals, (bytes, Mapping)) or not hasattr(intervals, "__iter__"):
        raise UnsupportedOptionError("intervals", f"intervals is one of {INTERVALS} or a list of directions, got "
                                     f"{intervals!r}")
    iv = comparison_directions(intervals, t0, what="intervals")
    out = [p for p in iv if p not in directions]
    if out:
        raise UnsupportedOptionError("intervals", f"an interval on {out[0]!r} was asked for, but {out[0]!r} is not a "
                                     f"direction of the family {directions}")
    return iv


def design(control, arm, *more_arms, window, mode="joint", intervals="selected", comparator=DEFAULT_COMPARATOR,
           directions=None, heterogeneity=None) -> ComparisonDesign:
    """Every refusal of a comparison request (module docstring), then the ComparisonDesign. Builds nothing."""
    if more_arms or isinstance(arm, (list, tuple, set, frozenset, Mapping)):
        raise UnsupportedOptionError("arms", MULTIARM)
    if heterogeneity is not None:
        raise UnsupportedOptionError("heterogeneity", HETEROGENEITY)
    check_comparison_cohorts(control, arm)
    t0, t1 = comparison_window(window)
    if mode not in MODES:
        raise UnsupportedOptionError("mode", f"unknown mode {mode!r}; modes are {MODES}: 'joint' is the default and "
                                     f"the reported mode, 'fixed' runs only on request (FR-012)")
    default = tuple(p for p in DIRECTIONS if not (p == "A" and t0 == 0.0))
    if directions is None:
        dirs = default
    else:
        dirs = comparison_directions(directions, t0)
        if set(dirs) != set(default):
            raise UnsupportedOptionError("directions", f"the family's directions are fixed (FR-010; D8, Naveh "
                                         f"2026-11-26): {default} for this window; a subset {dirs} would change the "
                                         f"hypotheses the omnibus and closed testing run over")
    iv = _intervals(intervals, t0, dirs)
    name = _comparator(comparator)
    if not np.any((np.asarray(arm.events) == 1) & (np.asarray(arm.ages) >= t0)):
        raise UnsupportedOptionError("arm", f"the arm has no deaths at or after t0 = {t0!r}: its effects, which act "
                                     f"from t0, would be unidentified (FR-009)")
    return ComparisonDesign(control=control, arm=arm, window=(t0, t1), mode=mode, directions=dirs, intervals=iv,
                            comparator=name)


def compare(control, arm, *more_arms, window, mode="joint", intervals="selected", comparator=DEFAULT_COMPARATOR,
            directions=None, heterogeneity=None):
    """Compare one treated arm with its own control (contracts/python-api.md): the design's checks, then
    sraging.compare.run.run_comparison (the family or fixed mode, the decision, the intervals, leverage, the result)."""
    d = design(control, arm, *more_arms, window=window, mode=mode, intervals=intervals, comparator=comparator,
               directions=directions, heterogeneity=heterogeneity)
    from sraging.compare.run import run_comparison         # loaded on call: the package stays light at import
    return run_comparison(d)
