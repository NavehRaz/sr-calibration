"""CohortObjective: v0.3.3's likelihood contract on an engine Evaluator (spec 006b T007; research R2, R4; data-model
"CohortObjective", "Archive").

G1 asks the walker on this objective to equal `profile_v033` byte for byte, so the objective is v0.3.3's `_Objective`
(`compat/v033/estimator.py`, "V", :72-141) request for request, with the engine's programs in place of `fp_jax`'s:

- one `Evaluator(cohort, numerics=..., grid=..., scheme="bdf2")` with the SR four free in v0.3.3's order and nothing
  compiled in as fixed beyond the engine's own defaults (xc = 1, h_ext = 0); its `objective()` gives the value program
  `f` and the value-and-gradient program `vg`, two separate jitted programs (T0: at numerics "v033" on
  `GridPolicy("v033")` they are `make_loglik`'s, program text and bytes);
- two memos, keyed on `np.asarray(z, float).tobytes()`, never answering one from the other (the two programs can differ
  in the last ulp);
- `nll`: V's vectorised clip `np.exp(np.clip(z, ln 1e-14, ln 1e6))` over the full vector, then V's inclusive box check
  in coordinate order, returning +inf BEFORE any counter or memo moves; then the memo, or the value program on the
  UNCLIPPED z;
- `nll_grad`: no clip and no box check; the memo, or the gradient program;
- the compile calls at z = 0 (value, then value-and-gradient, V:566-567) outside both memos and every counter, timed
  with the construction as `compile_s` (as V's `fit` times them);
- V's counter names. The objective owns `n_f`, `n_g`, `n_f_calls` and `n_g_calls`; the walker's counters, `pending`
  and `seed_theta` sit on it as on V's object, so the walker (T010) reads and writes them where V's does.

Exceptions. V's `_Objective` never catches: a failing program propagates out of `nll` / `nll_grad` after the counters
moved, and v0.3.3 swallows it at its WALKER's `except Exception` sites (V:168, :179, :308, :364, :588). J re-raises at
the same sites (`_strict()`, `compat/jax2_101/estimator.py`:278-295). So the objective propagates exactly as V's does,
and its `exceptions` setting is what those sites consult through `note_exception`: "swallow" (v033) goes on as V does,
"raise" (J) re-raises. Answering +inf inside the objective would not be V: L-BFGS-B would see +inf where V abandons the
run (V:164-169).

The one addition to V: a z that is not a 4-vector is refused (ValueError) before anything moves. The engine's program
would read the first four entries of a longer z silently (VIII); V's callers never pass one.

`trace=True` records every request as (kind "f" | "vg", z bytes) before the box check, so a G1 miss names the first
diverging call (research R2). `archive()` is jax2's `_sc_archive` read (E:2193-2212) of the two memos (research R4).

JointObjective (spec 006b T026; research R7; data-model "JointObjective"; FR-014, FR-015): the objective over a
`ParameterMap`'s z. On the one-cohort identity map it IS the single CohortObjective (built with the map's box): every
request, counter, memo and attribute goes to it, so its bytes are the single objective's by construction. On any other
map it holds one CohortObjective per cohort (the SR four free, nothing of the map compiled in, an inert box) and:
- `nll(z)`: V's clip-and-check on z in each coordinate's own units (a log coordinate's exp(clip(z)), an identity
  coordinate's z itself, inclusive), +inf before any counter or memo moves; then its own value memo (on the full z
  bytes), or sum_c of each cohort's `nll` at A_c z + b_c (stopping at the first non-finite part);
- `nll_grad(z)`: no clip and no box check; its own value-and-gradient memo, or sum_c of each cohort's `nll_grad` and
  sum_c A_c^T g_c, in z's units (a log coordinate's derivative is in its log, an identity coordinate's in its value:
  z is the value);
- A_c z + b_c and A_c^T g_c are summed term by term over A's nonzeros (`ParameterMap.cohort_log_theta`), so a column
  never touches a row it does not feed, and a shared coordinate read with coefficient 1 passes z's exact bytes to every
  cohort (a duplicated cohort evaluates the same bytes twice);
- the counters, `trace`, `archive()` (its two memos, rows over the full z), `note_exception` and the walker's
  attributes (`seed_theta`, `pending`, the walk counters) are its own, under V's names; `L` is the largest cohort's
  (the walker's beta * L trigger on a joint map reads each cohort's own L from `objectives`, by role:
  `walker.JOINT_ROLE_RULE`).

SegmentedCohortObjective (spec 007 T010; FR-007; research R3; data-model "SegmentedCohortObjective"): a NEW class
beside CohortObjective, which is untouched (G1's bytes). One Evaluator with the SR four AND the cohort's segment slots
`seg:<p>` free, the slots on one window [t0, t1) (`window_segments`: one multiplier Segment per slot, value 1), so each
slot's z enters as exp(z) through the engine's `_seg_value` (the engine is not edited). Its request, box, memo and
counter code IS CohortObjective's (the methods are borrowed, not copied, so the two cannot drift): two memos keyed on
the exact z bytes, the clip-and-check in the value path only, the compile calls at z = 0 outside everything. z is the SR
four's logs, then each slot's log m.

A JointObjective over a map whose cohorts carry slots (`ParameterMap.comparison`'s arm) builds a SegmentedCohortObjective
for each such cohort, a CohortObjective for the others, and reads each slot cohort's inputs and gradient over its SR and
slot rows (`ParameterMap.cohort_inputs`, `cohort_rows`); a slot-free cohort's path is 006b's, statement for statement.
`objectives={label: objective}` hands it objectives already compiled, so a comparison's 17 models compile each cohort
once (R3's cost; they differ only in the map's columns). Each must be the kind its cohort needs, on that cohort, with the
JointObjective's numerics and grid, an inert box and, for a slot cohort, the map's slots and window. Shared objectives
share their memos and counters across the JointObjectives that hold them; each JointObjective's own counters and memos
are its own.
"""
from __future__ import annotations

import math
import sys
import time
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from sraging.engine.evaluator import Evaluator
from sraging.engine.grid import GridPolicy
from sraging.engine.inputs import AgeSegments, Segment
from sraging.engine.layout import DEFAULT_FREE
from sraging.errors import UnsupportedOptionError
from sraging.inference.coords import SLOTS, ParameterMap, comparison_window

#: the free names and z order: v0.3.3's PARAMS (V:33), the engine's default layout
SR_NAMES = DEFAULT_FREE
#: V's scheme (`solver_grid`'s kw["scheme"]); the engine's T0 equality holds for it
SCHEME = "bdf2"
#: V's clip before the box check (V:118): z is clipped to [ln 1e-14, ln 1e6] for the check only
CLIP_LO = math.log(1e-14)
CLIP_HI = math.log(1e6)
#: "swallow": v0.3.3 (V's walker's `except Exception` sites go on); "raise": jax2 1.0.1 (`_strict()` re-raises)
EXCEPTIONS = ("swallow", "raise")
#: the objective's own counters: real evaluations (`n_f`, `n_g`) and requests past the box check (`n_f_calls`,
#: `n_g_calls`), per program (V:90-93)
EVAL_COUNTERS = ("n_f", "n_g", "n_f_calls", "n_g_calls")
#: the walker's counters, held on the objective under V's names (V:94-108) so the walker writes them where V's does
WALK_COUNTERS = ("n_fallback", "n_fallback_improved", "n_alt_start", "n_restart", "n_restart_won", "n_restart_skipped",
                 "n_restart_deferred", "n_restart_plateau", "n_polish", "n_polish_improved", "n_polish_moved",
                 "n_polish_extend", "p1_rejections")
#: every counter, in the order V's `fit` reports them (V:648-651)
COUNTERS = EVAL_COUNTERS + WALK_COUNTERS


class ArchiveRow(NamedTuple):
    """One evaluated point (research R4): its exact z bytes, the log-likelihood the program returned there (not its
    negative), and which program: "f" (value) or "vg" (value and gradient)."""

    z: bytes
    ll: float
    program: str


def _box(box) -> dict:
    """The box by name, in z order, as V's `box_for` gives it ({name: (lo, hi)}, lo > 0 for log coordinates)."""
    if not isinstance(box, Mapping):
        raise UnsupportedOptionError("positional", f"the box is by name ({{name: (lo, hi)}}, constitution VIII), not a "
                                     f"positional sequence: got {type(box).__name__}")
    extra = [k for k in box if k not in SR_NAMES]
    if extra:
        raise UnsupportedOptionError(str(extra[0]), f"a box for {extra}: the objective's coordinates are {SR_NAMES}")
    out = {}
    for p in SR_NAMES:
        if p not in box:
            raise UnsupportedOptionError(p, f"the box has no {p!r}; it needs one per coordinate {SR_NAMES}")
        try:
            lo, hi = box[p]
            lo, hi = float(lo), float(hi)
        except (TypeError, ValueError):
            raise ValueError(f"the box for {p!r} must be a pair (lo, hi) of numbers, got {box[p]!r}") from None
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
            raise ValueError(f"the box for {p!r} must be finite with 0 < lo < hi (z is its log), got {(lo, hi)!r}")
        out[p] = (lo, hi)
    return out


class CohortObjective:
    """-loglik and its gradient over z = log(theta) for one cohort, with v0.3.3's box rule, memos and counters.

    `cohort`: a Cohort. `numerics`, `grid` (a GridPolicy): the Evaluator's settings ("v033" and `GridPolicy("v033")`
    are v0.3.3). `box`: {name: (lo, hi)} for the SR four. `exceptions`: "swallow" or "raise" (module docstring).
    `trace`: record every request in `self.trace`.
    """

    def __init__(self, cohort, *, numerics, grid, box, exceptions="swallow", trace=False):
        if exceptions not in EXCEPTIONS:
            raise UnsupportedOptionError("exceptions", f"exceptions must be one of {EXCEPTIONS}, got {exceptions!r}")
        if not isinstance(grid, GridPolicy):
            raise UnsupportedOptionError("grid", f"grid must be a sraging.engine.GridPolicy (named, no default here), "
                                         f"got {grid!r}")
        self.box = _box(box)
        self.exceptions = exceptions
        self.names = SR_NAMES
        tc = time.perf_counter()
        self.evaluator = Evaluator(cohort, free=SR_NAMES, numerics=numerics, grid=grid, scheme=SCHEME)
        self.f, self.vg = self.evaluator.objective()
        self.L = float(self.evaluator.grid.L)   # the grid's time scale: the walker's beta * L trigger (V:204)
        self.seed_theta = None    # set by the walker; the second start for degenerate nodes (V:88)
        self.pending = None       # a restart the walker's adaptive rule skipped at the node just solved (V:91)
        self._f_cache = {}
        self._vg_cache = {}
        for k in COUNTERS:
            setattr(self, k, 0)
        self.exc_counts = {}      # exceptions a walker site noted (`note_exception`), by type name
        self.trace = [] if trace else None
        self.compile()
        self.compile_s = time.perf_counter() - tc

    def compile(self) -> None:
        """V:566-567: each program once at z = 0, value first; outside both memos, every counter and the trace."""
        self.f(np.zeros(4)).block_until_ready()
        self.vg(np.zeros(4))[0].block_until_ready()

    def counters(self) -> dict:
        """Every counter by name, in V's `fit` order."""
        return {k: getattr(self, k) for k in COUNTERS}

    def inside(self, th):
        """V:113-114, verbatim: the inclusive box check, in coordinate order."""
        return all(self.box[p][0] <= v <= self.box[p][1] for p, v in zip(self.names, th))

    def _request(self, kind, z):
        zz = np.asarray(z, float)
        if zz.shape != (len(self.names),):
            raise ValueError(f"z must be a vector of {len(self.names)} log-parameters {self.names}, "
                             f"got shape {zz.shape}")
        if self.trace is not None:
            self.trace.append((kind, zz.tobytes()))
        return zz

    def nll(self, z):
        """Value only, box-checked exactly as V's `nll` (V:116-128): +inf outside the box."""
        zz = self._request("f", z)
        th = np.exp(np.clip(zz, CLIP_LO, CLIP_HI))
        if not self.inside(th):
            return np.inf
        self.n_f_calls += 1
        key = zz.tobytes()
        v = self._f_cache.get(key)
        if v is None:
            self.n_f += 1
            v = float(self.f(zz))
            self._f_cache[key] = v
        return np.inf if not np.isfinite(v) else -v

    def nll_grad(self, z):
        """Value and gradient, V's `nll_grad` (V:130-141): no clip and no box check."""
        zz = self._request("vg", z)
        self.n_g_calls += 1
        key = zz.tobytes()
        hit = self._vg_cache.get(key)
        if hit is None:
            self.n_g += 1
            v, g = self.vg(zz)
            hit = (float(v), np.asarray(g, float))
            self._vg_cache[key] = hit
        v, g = hit
        if not np.isfinite(v):
            return np.inf, np.zeros_like(g)
        return -v, -g                    # a fresh array: the cached one is never handed out

    def note_exception(self, ex) -> bool:
        """Called by a walker's `except Exception` site with what it caught; True = the site must re-raise it.

        "swallow" never re-raises (v0.3.3); "raise" always does (jax2 1.0.1's `_strict()`). Each exception object is
        counted once, by type name, in `exc_counts` (jax2's `_note_exc`, E:282-295)."""
        if not getattr(ex, "_sraging_counted", False):
            k = type(ex).__name__
            self.exc_counts[k] = self.exc_counts.get(k, 0) + 1
            try:
                ex._sraging_counted = True
            except Exception:  # noqa: BLE001 - an exception type that refuses attributes: counted again later
                pass
        return self.exceptions == "raise"

    def archive(self) -> list[ArchiveRow]:
        """Every point the two memos hold, the gradient memo first, each in insertion order (jax2's `_sc_archive`).

        The values are true evaluations at their exact key z: every start, iterate, line-search trial and node lands in
        a memo; the compile calls do not."""
        rows = [ArchiveRow(key, float(hit[0]), "vg") for key, hit in self._vg_cache.items()]
        rows += [ArchiveRow(key, float(v), "f") for key, v in self._f_cache.items()]
        return rows


#: each cohort's CohortObjective box under a joint map: inert (any clipped theta is inside it), so the map's box, in
#: each coordinate's own units, is checked once, by the JointObjective, on z
INERT_BOX = (sys.float_info.min, sys.float_info.max)
#: what an identity-map JointObjective writes through to its single CohortObjective (the walker's attributes)
_FORWARD = frozenset(COUNTERS) | {"seed_theta", "pending"}


def _slots(slots) -> tuple:
    """A cohort's segment slots by name: non-empty, each one of SLOTS, none twice (xc and h_ext are refused, FR-009)."""
    if isinstance(slots, (str, bytes, Mapping)) or not hasattr(slots, "__iter__"):
        raise UnsupportedOptionError("slots", f"slots are a sequence of slot names from {SLOTS}, got {slots!r}")
    ss = tuple(slots)
    if not ss:
        raise UnsupportedOptionError("slots", f"a segmented objective needs at least one slot from {SLOTS}; a cohort "
                                     f"without slots is a CohortObjective")
    for i, s_ in enumerate(ss):
        if s_ not in SLOTS:
            raise UnsupportedOptionError(str(s_), f"unknown segment slot {s_!r}; slots are {SLOTS} (xc and h_ext "
                                         f"effects are refused, FR-009)")
        if s_ in ss[:i]:
            raise UnsupportedOptionError(s_, f"the slot {s_!r} appears twice in {ss}")
    return ss


def window_segments(window, slots=SLOTS) -> AgeSegments:
    """The engine's segments for `slots` on one window: one multiplier Segment per slot `seg:<p>`, id and parameter p,
    value 1 (m = 1 until the slot is set), window (t0, t1) with t1 = inf for an open window (`Segment` accepts it)."""
    t0, t1 = comparison_window(window)
    return AgeSegments(*(Segment(id=s_[4:], parameter=s_[4:], value=1.0, window=(t0, t1)) for s_ in _slots(slots)))


def _named_box(box, names) -> dict:
    """The box by name over `names` ({name: (lo, hi)}, 0 < lo < hi: z is the log), as `_box` reads the SR four's."""
    if not isinstance(box, Mapping):
        raise UnsupportedOptionError("positional", f"the box is by name ({{name: (lo, hi)}}, constitution VIII), not a "
                                     f"positional sequence: got {type(box).__name__}")
    extra = [k for k in box if k not in names]
    if extra:
        raise UnsupportedOptionError(str(extra[0]), f"a box for {extra}: the objective's coordinates are {names}")
    out = {}
    for p in names:
        if p not in box:
            raise UnsupportedOptionError(p, f"the box has no {p!r}; it needs one per coordinate {names}")
        try:
            lo, hi = box[p]
            lo, hi = float(lo), float(hi)
        except (TypeError, ValueError):
            raise ValueError(f"the box for {p!r} must be a pair (lo, hi) of numbers, got {box[p]!r}") from None
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
            raise ValueError(f"the box for {p!r} must be finite with 0 < lo < hi (z is its log), got {(lo, hi)!r}")
        out[p] = (lo, hi)
    return out


class SegmentedCohortObjective:
    """-loglik and its gradient over z = (log theta, log m of each slot) for one cohort on one window's segment slots,
    with CohortObjective's box rule, memos and counters (module docstring; spec 007 T010).

    `cohort`: a Cohort. `numerics`, `grid` (a GridPolicy), `scheme`: the Evaluator's settings. `window`: (t0, t1), t1
    None or inf for an open window. `slots`: the segment slots (default all five, SLOTS: the comparison's one mesh).
    `box`: {name: (lo, hi)} for the SR four and every slot (m's units for a slot). `exceptions`, `trace`: as
    CohortObjective's."""

    def __init__(self, cohort, *, numerics, grid, window, slots=SLOTS, box, scheme=SCHEME, exceptions="swallow",
                 trace=False):
        if exceptions not in EXCEPTIONS:
            raise UnsupportedOptionError("exceptions", f"exceptions must be one of {EXCEPTIONS}, got {exceptions!r}")
        if not isinstance(grid, GridPolicy):
            raise UnsupportedOptionError("grid", f"grid must be a sraging.engine.GridPolicy (named, no default here), "
                                         f"got {grid!r}")
        self.slots = _slots(slots)
        self.window = comparison_window(window)
        self.names = SR_NAMES + self.slots
        self.box = _named_box(box, self.names)
        self.exceptions = exceptions
        self.scheme = scheme
        self.segments = window_segments(self.window, self.slots)
        tc = time.perf_counter()
        self.evaluator = Evaluator(cohort, free=self.names, numerics=numerics, grid=grid, scheme=scheme,
                                   segments=self.segments)
        self.f, self.vg = self.evaluator.objective()
        self.L = float(self.evaluator.grid.L)
        self.seed_theta = None
        self.pending = None
        self._f_cache = {}
        self._vg_cache = {}
        for k in COUNTERS:
            setattr(self, k, 0)
        self.exc_counts = {}
        self.trace = [] if trace else None
        self.compile()
        self.compile_s = time.perf_counter() - tc

    def compile(self) -> None:
        """Each program once at z = 0 (every value 1), value first; outside both memos, every counter and the trace."""
        z = np.zeros(len(self.names))
        self.f(z).block_until_ready()
        self.vg(z)[0].block_until_ready()

    # CohortObjective's request, box, memo and counter code, borrowed: the same functions over `self.names`
    counters = CohortObjective.counters
    inside = CohortObjective.inside
    _request = CohortObjective._request
    nll = CohortObjective.nll
    nll_grad = CohortObjective.nll_grad
    note_exception = CohortObjective.note_exception
    archive = CohortObjective.archive


def _shared_objectives(pmap, objectives, *, numerics, grid) -> tuple:
    """`objectives` ({label: objective}) checked against the map, in the map's order (module docstring)."""
    if pmap.is_identity:
        raise UnsupportedOptionError("objectives", "the identity map's objective is the single CohortObjective itself "
                                     "(FR-015's bytes): objectives= is for a joint map")
    if not isinstance(objectives, Mapping):
        raise UnsupportedOptionError("positional", f"objectives are by label ({{label: objective}}, constitution "
                                     f"VIII), not a positional {type(objectives).__name__}; labels {pmap.labels}")
    for lab in objectives:
        if lab not in pmap.labels:
            raise UnsupportedOptionError(str(lab), f"an objective for {lab!r}, which is not a cohort of the map "
                                         f"{pmap.labels}")
    out = []
    for j, lab in enumerate(pmap.labels):
        if lab not in objectives:
            raise UnsupportedOptionError(lab, f"no objective for cohort {lab!r}; objectives= gives one per cohort "
                                         f"{pmap.labels}")
        o, slots = objectives[lab], pmap.slots[j]
        want = SegmentedCohortObjective if slots else CohortObjective
        if type(o) is not want:
            what = f"carries the slots {slots}" if slots else "carries no segment slot"
            raise UnsupportedOptionError(lab, f"cohort {lab!r} {what}: its objective is a {want.__name__}, got "
                                         f"{type(o).__name__}")
        if o.evaluator.cohort is not pmap.cohorts[j]:
            raise UnsupportedOptionError(lab, f"cohort {lab!r}: the objective given was built on another cohort")
        if o.evaluator.numerics != numerics:
            raise UnsupportedOptionError("numerics", f"cohort {lab!r}: the objective's numerics "
                                         f"{o.evaluator.numerics!r} are not the JointObjective's {numerics!r}")
        if o.evaluator.construction()["grid"] != grid:
            raise UnsupportedOptionError("grid", f"cohort {lab!r}: the objective's grid policy is not the "
                                         f"JointObjective's {grid!r}")
        if any(o.box[p] != INERT_BOX for p in o.names):
            raise UnsupportedOptionError(lab, f"cohort {lab!r}: a shared objective's box must be inert (INERT_BOX): "
                                         f"the map's box is checked once, on z, by the JointObjective")
        if slots and o.slots != slots:
            raise UnsupportedOptionError(lab, f"cohort {lab!r}: the objective's slots {o.slots} are not the map's "
                                         f"{slots}")
        if slots and o.window != pmap.window:
            raise UnsupportedOptionError("window", f"cohort {lab!r}: the objective's window {o.window} is not the "
                                         f"map's {pmap.window} (one mesh per comparison, R3)")
        out.append(o)
    return tuple(out)


class JointObjective:
    """-loglik and its gradient over a ParameterMap's z: sum_c f_c(A_c z + b_c) and sum_c A_c^T g_c (module docstring).

    `pmap`: a ParameterMap. `numerics`, `grid`: each cohort's Evaluator's settings. `exceptions`: "swallow" or "raise"
    (`note_exception`). `trace`: record every request (kind, full z bytes) in `self.trace`. `objectives`: given, the
    per-cohort objectives by label, already compiled (spec 007; module docstring); afterwards the attribute is the
    objectives, one per cohort in the map's order (a SegmentedCohortObjective for a cohort with slots, else a
    CohortObjective); `single`: the one CohortObjective when the map is the one-cohort identity (everything goes to
    it), else None."""

    def __init__(self, pmap, *, numerics, grid, exceptions="swallow", trace=False, objectives=None):
        if not isinstance(pmap, ParameterMap):
            raise UnsupportedOptionError("positional", f"a JointObjective takes a ParameterMap (named coordinates, "
                                         f"constitution VIII), not a positional {type(pmap).__name__}")
        if exceptions not in EXCEPTIONS:
            raise UnsupportedOptionError("exceptions", f"exceptions must be one of {EXCEPTIONS}, got {exceptions!r}")
        if not isinstance(grid, GridPolicy):
            raise UnsupportedOptionError("grid", f"grid must be a sraging.engine.GridPolicy (named, no default here), "
                                         f"got {grid!r}")
        d = self.__dict__
        d["pmap"] = pmap
        d["names"] = pmap.names
        d["single"] = None
        if objectives is not None:                       # spec 007: compiled per-cohort objectives, shared by label
            objectives = _shared_objectives(pmap, objectives, numerics=numerics, grid=grid)
        if pmap.is_identity:                             # FR-015: the single objective itself, by construction
            one = CohortObjective(pmap.cohorts[0], numerics=numerics, grid=grid,
                                  box={c.name: c.box for c in pmap.coords}, exceptions=exceptions, trace=trace)
            d["objectives"] = (one,)
            d["single"] = one
            return
        self.exceptions = exceptions
        self.box = {c.name: c.box for c in pmap.coords}
        tc = time.perf_counter()
        if objectives is not None:
            self.objectives = objectives
        elif not any(pmap.slots):
            self.objectives = tuple(CohortObjective(co, numerics=numerics, grid=grid,
                                                    box={p: INERT_BOX for p in SR_NAMES}, exceptions=exceptions,
                                                    trace=False) for co in pmap.cohorts)
        else:                                            # spec 007: a slot cohort runs on its segment slots
            self.objectives = tuple(
                SegmentedCohortObjective(co, numerics=numerics, grid=grid, window=pmap.window, slots=ss,
                                         box={p: INERT_BOX for p in SR_NAMES + ss}, exceptions=exceptions, trace=False)
                if ss else
                CohortObjective(co, numerics=numerics, grid=grid, box={p: INERT_BOX for p in SR_NAMES},
                                exceptions=exceptions, trace=False)
                for co, ss in zip(pmap.cohorts, pmap.slots))
        self.compile_s = time.perf_counter() - tc
        self.L = max(float(o.L) for o in self.objectives)
        self._logs = np.array([c.transform == "log" for c in pmap.coords], bool)
        self.seed_theta = None
        self.pending = None
        self._f_cache = {}
        self._vg_cache = {}
        for k in COUNTERS:
            setattr(self, k, 0)
        self.exc_counts = {}
        self.trace = [] if trace else None

    # ---- the identity map: everything is the single objective's
    def __getattr__(self, name):
        one = self.__dict__.get("single")
        if one is None:
            raise AttributeError(name)
        return getattr(one, name)

    def __setattr__(self, name, value):
        one = self.__dict__.get("single")
        if one is not None and name in _FORWARD:
            setattr(one, name, value)
        else:
            object.__setattr__(self, name, value)

    @property
    def evaluators(self) -> tuple:
        """Each cohort's Evaluator, in the map's order (one per cohort; the SR four free)."""
        return tuple(o.evaluator for o in self.objectives)

    def compile(self) -> None:
        """Each cohort's compile calls (V:566-567), outside every memo and counter. They ran at construction."""
        for o in self.objectives:
            o.compile()

    def counters(self) -> dict:
        """Every counter by name, in V's `fit` order (the joint requests'; each cohort's are on `objectives`)."""
        if self.single is not None:
            return self.single.counters()
        return {k: getattr(self, k) for k in COUNTERS}

    def inside(self, zz) -> bool:
        """V's inclusive box check on z in each coordinate's own units: exp(clip(z)) for a log coordinate (V:118, the
        vectorised clip over the full vector), z itself for an identity one; in coordinate order."""
        th = np.exp(np.clip(zz, CLIP_LO, CLIP_HI))
        for k, c in enumerate(self.pmap.coords):
            v = th[k] if self._logs[k] else zz[k]
            if not c.box[0] <= v <= c.box[1]:
                return False
        return True

    def _request(self, kind, z):
        zz = np.asarray(z, float)
        if zz.shape != (len(self.names),):
            raise ValueError(f"z must be a vector of {len(self.names)} coordinates {self.names}, got shape {zz.shape}")
        if self.trace is not None:
            self.trace.append((kind, zz.tobytes()))
        return zz

    def _ll(self, zz) -> float:
        """sum_c ll_c(A_c z + b_c) through each cohort's `nll` (its value memo and program); -inf at the first
        non-finite part."""
        ll = 0.0
        for j, o in enumerate(self.objectives):
            if self.pmap.slots[j]:                       # spec 007: its SR log theta, then its slots' log m
                v = o.nll(self.pmap.cohort_inputs(zz, j))
            else:
                v = o.nll(self.pmap.cohort_log_theta(zz, j))
            if not np.isfinite(v):
                return float("-inf")
            ll -= v
        return ll

    def _ll_grad(self, zz):
        """(sum_c ll_c, sum_c A_c^T grad_c) through each cohort's `nll_grad`, term by term over A's nonzeros."""
        n = len(self.names)
        nr = len(SR_NAMES)
        ll, g = 0.0, np.zeros(n)
        for j, o in enumerate(self.objectives):
            if self.pmap.slots[j]:                       # spec 007: over its SR rows, then its slot rows
                v, gc = o.nll_grad(self.pmap.cohort_inputs(zz, j))
                if not np.isfinite(v):
                    return float("-inf"), np.zeros(n)
                ll -= v
                for i, r in enumerate(self.pmap.cohort_rows(j)):
                    for k, a in self.pmap.terms[r]:
                        g[k] -= gc[i] if a == 1.0 else a * gc[i]
                continue
            v, gc = o.nll_grad(self.pmap.cohort_log_theta(zz, j))
            if not np.isfinite(v):
                return float("-inf"), np.zeros(n)
            ll -= v
            for r in range(nr):
                for k, a in self.pmap.terms[nr * j + r]:
                    g[k] -= gc[r] if a == 1.0 else a * gc[r]
        return ll, g

    def nll(self, z):
        """Value only, box-checked as V's `nll` in each coordinate's own units: +inf outside the box."""
        if self.single is not None:
            return self.single.nll(z)
        zz = self._request("f", z)
        if not self.inside(zz):
            return np.inf
        self.n_f_calls += 1
        key = zz.tobytes()
        v = self._f_cache.get(key)
        if v is None:
            self.n_f += 1
            v = self._ll(zz)
            self._f_cache[key] = v
        return np.inf if not np.isfinite(v) else -v

    def nll_grad(self, z):
        """Value and gradient (in z's units), V's `nll_grad`: no clip and no box check."""
        if self.single is not None:
            return self.single.nll_grad(z)
        zz = self._request("vg", z)
        self.n_g_calls += 1
        key = zz.tobytes()
        hit = self._vg_cache.get(key)
        if hit is None:
            self.n_g += 1
            hit = self._ll_grad(zz)
            self._vg_cache[key] = hit
        v, g = hit
        if not np.isfinite(v):
            return np.inf, np.zeros_like(g)
        return -v, -g                    # a fresh array: the cached one is never handed out

    def note_exception(self, ex) -> bool:
        """CohortObjective's rule: count once by type; True (re-raise) under "raise"."""
        if self.single is not None:
            return self.single.note_exception(ex)
        return CohortObjective.note_exception(self, ex)

    def archive(self) -> list[ArchiveRow]:
        """The joint memos as CohortObjective's `archive` reads them: rows (full z bytes, ll, "f" | "vg"), the
        gradient memo first, each in insertion order. Each cohort's own archive is on `objectives`."""
        if self.single is not None:
            return self.single.archive()
        rows = [ArchiveRow(key, float(hit[0]), "vg") for key, hit in self._vg_cache.items()]
        rows += [ArchiveRow(key, float(v), "f") for key, v in self._f_cache.items()]
        return rows
