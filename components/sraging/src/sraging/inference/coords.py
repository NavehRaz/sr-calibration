"""Named coordinates and the parameter map (spec 006b T008; data-model "Coordinate", "ParameterMap"; research R7;
FR-013, FR-014; constitution VIII).

z is a tuple of named coordinates. Each has a transform ("log": z is the log of the value; "identity": z is the value),
a box in its own units, and a role: "claimed" (walked and reported), "nuisance" (profiled over), "fixed" (masked by
the walker at its value, never compiled into a program, FR-005) or, since spec 007, "effect" (below). Sharing is not a
role: it is the map's structure (one column of A feeding several cohorts' rows).

Effects (spec 007 T009; FR-005, FR-006; data-model "Coordinate", "ParameterMap.comparison"; research R2, R3). 006b
reserved the role "effect"; 007 lifts the reservation. An effect coordinate is a log fold-change on m = exp(delta):
transform "log" only (its own units are m, so z = delta), named `delta_<p>` for p in DIRECTIONS (eta, beta, epsilon,
kappa, A), with the box ln[0.05, 20] = +-2.995732273553991 in z (EFFECT_BOX = (0.05, 20) in m) unless one is stated.
xc and h_ext directions are refused by name (FR-009). An effect is estimated and carries no value; a pinned effect is a
FIXED coordinate named `delta_<p>`, which takes the same rules (log only, EFFECT_BOX by default, its value in its box).

Segment slots. A cohort may carry segment slots `seg:<p>` (SLOTS: the engine's free segment values, each entering its
Evaluator as exp(z) on the map's one window [t0, t1)). A slot is a row of the map like an SR row, but it may read no
coordinate: then it sits at its offset b (0 from `comparison`: m = 1, the direction absent). The rows are each cohort's
SR four in cohort order, then each cohort's slots in cohort order (so an SR row keeps its index 4j + r).
`ParameterMap.comparison(control, arm, directions=..., window=..., mode=...)` builds the comparison map: theta_C's four
log coordinates, then one `delta_<p>` per listed direction; the control's and the arm's SR rows read theta_C; the arm
carries all five slots on the window in every model, a listed direction's slot reading its delta and an unlisted one
pinned at delta = 0, never left out (R3: on J's grid a windowed edge at m = 1 moves l by about 1e-3 nats, so every model
of a comparison shares one mesh). The kappa-corner logic is unchanged and inert for delta_kappa (R2, a stated
limitation).

The map is affine: log theta_{c,s} = A_{c,s} . z + b_{c,s}, one row per cohort and SR name, rows in v0.3.3's order
(eta, beta, epsilon, kappa). Only the SR four are mappable in 006b; xc, h_ext and het_v are refused by name (FR-011).

`ParameterMap.identity(cohort)` (T008) is the one-cohort map with A = I, b = 0 and v0.3.3's boxes (`box_for(300)`),
which G1's v033 configuration runs on; the walker and the JointObjective short-circuit it to the single CohortObjective
(FR-015's bytes, by construction).

The general map (T026): `ParameterMap.joint(cohorts, coords, rows)`, with `cohorts` {name: Cohort}, `coords` the ordered
Coordinates (this is z) and `rows` {cohort name: {SR name: coordinate name}}, builds the dense A (one row per cohort and
SR name in v0.3.3's order; a 1 where the row reads its coordinate) and b. A hand-built `ParameterMap(coords, cohorts,
rows, A, b, labels)` may carry any coefficients and offsets. Either way the map is validated: every row reads at least
one coordinate (covered); the free (claimed and nuisance) columns are linearly independent (the exactly degenerate free
set is refused, naming a coordinate); every Coordinate has a box; only the SR four are mappable (a row or coordinate
named xc, h_ext or het_v is refused by name).

A fixed coordinate is MASKED IN z, never folded into b: it stays a column of A, z carries it at its value through its
transform (`pack` fills it in), and the walker never moves it. So `joint` gives b = 0, `pack`/`unpack` go by name over
every coordinate, and a fixed value is never compiled into an Evaluator (each cohort's Evaluator has the SR four free).

Defaults (the contract's `Coordinate("eta", role="claimed")`): the transform is "log"; a coordinate without a box gets,
from `joint`, v0.3.3's box for the one SR name it feeds (`box_for(300)`), and is refused by name if it is not a log
coordinate feeding exactly one SR name.

Positional vectors exist only at the optimiser and compile boundary (VIII): `pack` takes values by name and refuses a
sequence; `unpack` turns an optimiser's z back into names; `joint` takes the cohorts and rows by name.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sraging.cohort import Cohort
from sraging.compat.v033.estimator import box_for
from sraging.errors import UnsupportedOptionError

#: z = log(value), or z = value
TRANSFORMS = ("log", "identity")
#: walked and reported; profiled over; masked at its value; a treatment effect between cohorts (spec 007)
ROLES = ("claimed", "nuisance", "fixed", "effect")
#: roles reserved for a later spec, refused by name with the spec that brings them (007 lifted "effect")
RESERVED_ROLES: dict = {}
#: an effect's directions (spec 007 FR-006), in canonical order: the four SR names and the clock's rate A
DIRECTIONS = ("eta", "beta", "epsilon", "kappa", "A")
#: the segment slots a cohort's Evaluator can carry free, one per direction, in DIRECTIONS' order
SLOTS = tuple(f"seg:{p}" for p in DIRECTIONS)
#: an effect coordinate's name is EFFECT_PREFIX + its direction
EFFECT_PREFIX = "delta_"
#: an effect's default box in its own units (m = exp(delta)): ln[0.05, 20] = +-2.995732273553991 in z (FR-016)
EFFECT_BOX = (0.05, 20.0)
#: the comparison map's cohort labels
COMPARISON_LABELS = ("control", "arm")
#: the comparison's control modes (FR-012)
MODES = ("joint", "fixed")
_XC_TASKS = ("waits for [T-ENGINE-XC-PROGRAM-CACHE] and [T-ENGINE-XC-WINDOWS-DT] and PHASE_PLAN row 007b")
#: directions refused by name, with the tasks that take them (FR-009)
REFUSED_DIRECTIONS = {
    "xc": f"an effect on xc is refused in spec 007 (FR-009): an xc effect {_XC_TASKS}",
    "h_ext": f"an effect on h_ext is refused in spec 007 (FR-009): an h_ext effect {_XC_TASKS} (with xc)",
}
CHRONIC_A = ("chronic A (an A effect with t0 = 0) is refused (FR-009): from age 0 a change in the clock's rate A is "
             "eta's direction (a full-life clock is eta scaled), so delta_A and delta_eta would be one direction; A is "
             "windowed only (t0 > 0, FR-006)")
#: the names a map row can carry in 006b, in v0.3.3's order (V's PARAMS; each cohort's Evaluator has them free)
SR_NAMES = ("eta", "beta", "epsilon", "kappa")
#: model inputs that exist in the engine but are not mappable in 006b (FR-011)
UNMAPPABLE = ("xc", "h_ext", "het_v")
#: v0.3.3's kappa box top (`fit`'s kappa_max default; profile_v033's KAPPA_MAX); the identity map's box is box_for(it)
KAPPA_MAX = 300.0


def _number(what, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
        raise ValueError(f"{what} must be a number, got {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {v!r}")
    return v


@dataclass(frozen=True)
class Coordinate:
    """One named coordinate of z: `name`, `transform` ("log" | "identity"), `box` ((lo, hi) in its own units), `role`
    ("claimed" | "nuisance" | "fixed" | "effect") and `value` (a fixed coordinate's, inside its box; None otherwise).

    Defaults (contracts/python-api.md's `Coordinate("eta", role="claimed")`): the transform "log"; no box (None), which
    `ParameterMap.joint` fills with v0.3.3's box for the one SR name the coordinate feeds; the role has none and is
    refused when missing. An effect (role "effect", or a fixed coordinate named `delta_<p>`) gets EFFECT_BOX when no box
    is given (module docstring)."""

    name: str
    transform: str = "log"
    box: tuple[float, float] | None = None
    role: str | None = None
    value: float | None = None

    def __post_init__(self):
        if self.role == "effect" or (self.role == "fixed"
                                     and _effect_direction(self.name) in (*DIRECTIONS, *REFUSED_DIRECTIONS)):
            self._effect_rules()
        if isinstance(self.role, str) and self.role in RESERVED_ROLES:
            raise UnsupportedOptionError(self.role, f"the role {self.role!r} (a treatment effect between cohorts) is "
                                         f"reserved for spec {RESERVED_ROLES[self.role]} (PHASE_PLAN row "
                                         f"007-interventions); 006b's roles are {ROLES}")
        if not isinstance(self.role, str) or self.role not in ROLES:
            raise UnsupportedOptionError(self.role, f"unknown role {self.role!r} for coordinate {self.name!r}; roles "
                                         f"are {ROLES} (sharing is the map's structure, not a role)")
        if not isinstance(self.transform, str) or self.transform not in TRANSFORMS:
            raise UnsupportedOptionError(self.transform, f"unknown transform {self.transform!r} for coordinate "
                                         f"{self.name!r}; transforms are {TRANSFORMS}")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"a coordinate's name must be a non-empty string, got {self.name!r}")
        if self.box is not None:
            if isinstance(self.box, Mapping):
                raise UnsupportedOptionError("box", f"coordinate {self.name!r}: the box is the pair (lo, hi) in its "
                                             f"own units, got a mapping {dict(self.box)!r}")
            if isinstance(self.box, (str, bytes)) or not hasattr(self.box, "__len__") or len(self.box) != 2:
                raise ValueError(f"coordinate {self.name!r}: the box must be a pair (lo, hi), got {self.box!r}")
            lo = _number(f"coordinate {self.name!r}'s box lo", self.box[0])
            hi = _number(f"coordinate {self.name!r}'s box hi", self.box[1])
            if not lo < hi:
                raise ValueError(f"coordinate {self.name!r}: the box needs lo < hi, got {(lo, hi)!r}")
            if self.transform == "log" and not lo > 0:
                raise ValueError(f"coordinate {self.name!r} is a log coordinate: its box needs lo > 0, got "
                                 f"{(lo, hi)!r}")
            object.__setattr__(self, "box", (lo, hi))
        if self.role == "fixed":
            if self.value is None:
                raise UnsupportedOptionError("value", f"coordinate {self.name!r} is fixed: it needs its value")
            v = _number(f"fixed coordinate {self.name!r}'s value", self.value)
            if self.box is not None and not lo <= v <= hi:
                raise ValueError(f"fixed coordinate {self.name!r}: its value {v!r} is outside its box {(lo, hi)!r}")
            if self.box is None and self.transform == "log" and not v > 0:
                raise ValueError(f"fixed coordinate {self.name!r} is a log coordinate: its value must be > 0 (its "
                                 f"box comes from the map), got {v!r}")
            object.__setattr__(self, "value", v)
        elif self.value is not None:
            raise UnsupportedOptionError("value", f"coordinate {self.name!r} is {self.role}: only a fixed coordinate "
                                         f"carries a value (a {self.role} one is estimated)")

    def _effect_rules(self):
        """Spec 007's effect coordinate (FR-005; data-model "Coordinate"): named delta_<p> for p in DIRECTIONS (xc and
        h_ext refused naming their tasks), transform "log" (on m = exp(delta)), EFFECT_BOX when no box is given. A
        fixed effect's value is then checked against that box by the fixed rule."""
        p = _effect_direction(self.name)
        if p in REFUSED_DIRECTIONS:
            raise UnsupportedOptionError(p, f"coordinate {self.name!r}: {REFUSED_DIRECTIONS[p]}")
        if p not in DIRECTIONS:
            raise UnsupportedOptionError("effect", f"coordinate {self.name!r}: an effect coordinate (spec 007's role, "
                                         f"FR-005) is named {EFFECT_PREFIX}<p> for p in {DIRECTIONS}")
        if self.transform != "log":
            raise UnsupportedOptionError("effect", f"coordinate {self.name!r} is an effect (spec 007, FR-005): a log "
                                         f"fold-change on m = exp(delta), so its transform is 'log'; "
                                         f"{self.transform!r} is refused")
        if self.box is None:
            object.__setattr__(self, "box", EFFECT_BOX)

    @property
    def is_effect(self) -> bool:
        """An effect coordinate: role "effect", or a fixed (pinned) one named delta_<p>."""
        return self.role == "effect" or (self.role == "fixed" and _effect_direction(self.name) in DIRECTIONS)


def _effect_direction(name):
    """The direction an effect's name carries (`delta_<p>` -> p), or None for any other name."""
    if isinstance(name, str) and name.startswith(EFFECT_PREFIX):
        return name[len(EFFECT_PREFIX):]
    return None


def effect_name(p: str) -> str:
    """The effect coordinate's name for direction p."""
    return EFFECT_PREFIX + p


def _window_number(what, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
        raise UnsupportedOptionError("window", f"the window's {what} must be a number, got {v!r}")
    return float(v)


def comparison_window(window) -> tuple:
    """The comparison's one window [t0, t1) as floats, t1 = inf for None (FR-006; data-model "Window").

    Refused by name: several windows (a sequence of pairs; intermittent dosing, [T-INTERV-INTERMITTENT]); anything but a
    pair (t0, t1); t0 not finite or below 0; t1 <= t0 (FR-009). Chronic is (0, None)."""
    if (window is None or isinstance(window, (str, bytes, Mapping)) or not hasattr(window, "__len__")
            or not hasattr(window, "__getitem__")):
        raise UnsupportedOptionError("window", f"the window is one pair (t0, t1) in the cohorts' time unit, t1 None "
                                     f"for an open window and (0, None) for chronic; got {window!r}")
    w = list(window)
    nested = [x for x in w if not isinstance(x, (str, bytes)) and hasattr(x, "__len__")]
    if nested and len(w) >= 2:
        raise UnsupportedOptionError("windows", f"several windows {window!r} (intermittent dosing) are refused: one "
                                     f"window per comparison, the same for every effect (FR-006, FR-009); "
                                     f"[T-INTERV-INTERMITTENT] takes them")
    if len(w) != 2 or nested:
        raise UnsupportedOptionError("window", f"the window is one pair (t0, t1), got {window!r}")
    t0 = _window_number("t0", w[0])
    if not (math.isfinite(t0) and t0 >= 0.0):
        raise UnsupportedOptionError("window", f"the window's t0 must be finite and >= 0, got {w[0]!r}")
    t1 = math.inf if w[1] is None else _window_number("t1", w[1])
    if math.isnan(t1) or not t1 > t0:
        raise UnsupportedOptionError("window", f"the window's t1 = {w[1]!r} must be after t0 = {w[0]!r}: t1 <= t0 is "
                                     f"refused (FR-009); t1 None means an open window [t0, inf)")
    return (t0, t1)


def comparison_directions(directions, t0, what="directions") -> tuple:
    """Directions by name, validated and in canonical order (DIRECTIONS'). Refused by name: a bare string or a mapping
    (VIII); xc and h_ext (FR-009, with their tasks); an unknown name; A with t0 = 0 (chronic A); a repeated direction
    (its two columns would be exactly dependent, VIII)."""
    if isinstance(directions, (str, bytes, Mapping)) or not hasattr(directions, "__iter__"):
        raise UnsupportedOptionError("positional", f"{what} are a sequence of direction names from {DIRECTIONS}, "
                                     f"got {directions!r}")
    ds = tuple(directions)
    for p in ds:
        if p in REFUSED_DIRECTIONS:
            raise UnsupportedOptionError(p, REFUSED_DIRECTIONS[p])
        if not isinstance(p, str) or p not in DIRECTIONS:
            raise UnsupportedOptionError(str(p), f"unknown direction {p!r} in {what}; directions are {DIRECTIONS}")
        if p == "A" and t0 == 0.0:
            raise UnsupportedOptionError("A", CHRONIC_A)
    if len(set(ds)) != len(ds):
        raise UnsupportedOptionError(what, f"a direction appears twice in {what} {ds}: its two effect columns would be "
                                     f"exactly dependent (VIII)")
    return tuple(p for p in DIRECTIONS if p in ds)


def check_comparison_cohorts(control, arm) -> None:
    """The two cohorts of a comparison (FR-009; data-model "ParameterMap.comparison"): sraging Cohorts in one time unit,
    each keeping its own delta. Refused by name: entry ages and fit windows ([T-ENGINE-WINDOW]); a per-row delta;
    mismatched time units."""
    for lab, co in zip(COMPARISON_LABELS, (control, arm)):
        if not isinstance(co, Cohort):
            raise UnsupportedOptionError(lab, f"the {lab} is one sraging Cohort, got {type(co).__name__}")
    for lab, co in zip(COMPARISON_LABELS, (control, arm)):
        if co.entry is not None:
            raise UnsupportedOptionError("entry", f"the {lab} has entry ages: a comparison on J's grid has no rule for "
                                         f"them (FR-009); [T-ENGINE-WINDOW] takes entry ages and fit windows")
        if co.window is not None:
            raise UnsupportedOptionError("fit window", f"the {lab} has a fit window {co.window!r}: a comparison on J's "
                                         f"grid has no rule for it (FR-009); [T-ENGINE-WINDOW] takes entry ages and "
                                         f"fit windows")
        if np.ndim(co.delta) == 1:
            raise UnsupportedOptionError("delta", f"the {lab} has a per-row delta: per-row delta is refused (FR-009; "
                                         f"J's grid takes one delta per cohort, and each cohort keeps its own)")
    if control.time_unit != arm.time_unit:
        raise UnsupportedOptionError("time_unit", f"the cohorts' time units differ (control {control.time_unit!r}, "
                                     f"arm {arm.time_unit!r}): mismatched units are refused (FR-009); a comparison "
                                     f"has one time unit, its window's (each cohort keeps its own delta)")


@dataclass(frozen=True, eq=False)
class ParameterMap:
    """z (`coords`, ordered) -> each cohort's SR log-parameters: log theta = A z + b.

    `cohorts`: one Cohort per block of rows. `rows`: per cohort, the SR names its rows carry, in v0.3.3's order.
    `A`: dense, (total rows) x len(coords). `b`: one entry per row. `labels`: each cohort's name (the keys `joint`
    took; "cohort0", "cohort1", ... when not given). `slots` (spec 007): per cohort, the segment slots its Evaluator
    carries free (names from SLOTS; none when not given), and `window` their one window (t0, t1), given exactly when
    some cohort has slots. The rows are every cohort's SR four, then every cohort's slots, in cohort order. Built by
    `identity`, by `joint` (T026), by `comparison` (spec 007), or by hand with any coefficients and offsets; validated
    either way (module docstring)."""

    coords: tuple[Coordinate, ...]
    cohorts: tuple
    rows: tuple[tuple[str, ...], ...]
    A: np.ndarray
    b: np.ndarray
    labels: tuple[str, ...] | None = None
    slots: tuple[tuple[str, ...], ...] | None = None
    window: tuple | None = None

    def __post_init__(self):
        if isinstance(self.coords, (str, bytes, Mapping)) or not all(isinstance(c, Coordinate) for c in self.coords):
            raise UnsupportedOptionError("positional", "a map's coordinates are Coordinate objects, each by name "
                                         "(constitution VIII), not a positional vector of values or names")
        coords = tuple(self.coords)
        seen = set()
        for c in coords:
            if c.name in seen:
                raise UnsupportedOptionError(c.name, f"coordinate {c.name!r} appears twice; names are unique in a map")
            seen.add(c.name)
            if c.name in UNMAPPABLE:
                raise UnsupportedOptionError(c.name, f"a coordinate named {c.name!r} would read as the engine's input "
                                             f"{c.name!r}, which is not mappable in 006b (FR-011); a map carries the "
                                             f"SR four {SR_NAMES}")
            if c.box is None:
                raise UnsupportedOptionError("box", f"coordinate {c.name!r} has no box: ParameterMap.joint gives a "
                                             f"log coordinate that feeds one SR name v0.3.3's box for it; otherwise "
                                             f"give it a box (lo, hi) in its own units")
        cohorts = tuple(self.cohorts)
        for co in cohorts:
            if not isinstance(co, Cohort):
                raise UnsupportedOptionError("cohort", f"a map's cohorts are sraging Cohorts, got {type(co).__name__}")
        rows = tuple(tuple(r) for r in self.rows)
        if len(rows) != len(cohorts):
            raise ValueError(f"one row block per cohort: {len(cohorts)} cohorts, {len(rows)} row blocks")
        for r in rows:
            for n in r:
                if n in UNMAPPABLE:
                    raise UnsupportedOptionError(n, f"{n!r} is not mappable in 006b (FR-011): a map's rows carry only "
                                                 f"the SR four {SR_NAMES}")
                if n not in SR_NAMES:
                    raise UnsupportedOptionError(n, f"unknown row name {n!r}; rows carry the SR four {SR_NAMES}")
            if r != SR_NAMES:
                raise UnsupportedOptionError("rows", f"each cohort's rows are its four SR names in v0.3.3's order "
                                             f"{SR_NAMES} (its Evaluator has them free), got {r}")
        labels = (tuple(f"cohort{j}" for j in range(len(cohorts))) if self.labels is None
                  else tuple(self.labels))
        if (len(labels) != len(cohorts) or len(set(labels)) != len(labels)
                or not all(isinstance(x, str) and x for x in labels)):
            raise UnsupportedOptionError("labels", f"one unique non-empty label (a name) per cohort: {len(cohorts)} "
                                         f"cohorts, labels {labels!r}")
        slots = tuple(() for _ in cohorts) if self.slots is None else self.slots
        if isinstance(slots, (str, bytes, Mapping)) or not hasattr(slots, "__iter__"):
            raise UnsupportedOptionError("slots", f"slots are one tuple of slot names per cohort, got {slots!r}")
        slots = tuple(tuple(s) for s in slots)
        if len(slots) != len(cohorts):
            raise ValueError(f"one slot tuple per cohort: {len(cohorts)} cohorts, {len(slots)} slot tuples")
        for lab, ss in zip(labels, slots):
            for i, s_ in enumerate(ss):
                if s_ not in SLOTS:
                    raise UnsupportedOptionError(str(s_), f"cohort {lab!r}: unknown segment slot {s_!r}; slots are "
                                                 f"{SLOTS} (xc and h_ext effects are refused, FR-009)")
                if s_ in ss[:i]:
                    raise UnsupportedOptionError(s_, f"cohort {lab!r}: the slot {s_!r} appears twice")
        if any(slots):
            if self.window is None:
                raise UnsupportedOptionError("window", "a map whose cohorts carry segment slots needs their window "
                                             "(t0, t1)")
            window = comparison_window(self.window)
        elif self.window is not None:
            raise UnsupportedOptionError("window", f"a window {self.window!r} but no cohort carries a segment slot: "
                                         f"it would change nothing (refused, not ignored)")
        else:
            window = None
        n_rows = sum(len(r) for r in rows) + sum(len(ss) for ss in slots)
        A = np.array(self.A, dtype=np.float64)
        b = np.array(self.b, dtype=np.float64)
        if A.shape != (n_rows, len(coords)) or b.shape != (n_rows,):
            raise ValueError(f"A must be {n_rows} x {len(coords)} and b of length {n_rows}; got A {A.shape}, "
                             f"b {b.shape}")
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
            raise ValueError("A and b must be finite")
        for j, lab in enumerate(labels):                        # every row covered: it reads some coordinate
            for r, s_ in enumerate(SR_NAMES):
                if not np.any(A[len(SR_NAMES) * j + r]):
                    raise UnsupportedOptionError(s_, f"cohort {lab!r}'s {s_!r} row reads no coordinate: every row "
                                                 f"must be covered (a pinned value is a fixed coordinate)")
        free = [k for k, c in enumerate(coords) if c.role != "fixed"]
        for k in free:                                          # the exactly degenerate free set
            if not np.any(A[:, k]):
                raise UnsupportedOptionError(coords[k].name, f"coordinate {coords[k].name!r} feeds no row: the free "
                                             f"set is exactly degenerate (the likelihood is flat along it)")
        if free and np.linalg.matrix_rank(A[:, free]) < len(free):
            raise UnsupportedOptionError("degenerate", f"the free coordinates' columns of A are linearly dependent: "
                                         f"the free set {tuple(coords[k].name for k in free)} is exactly degenerate "
                                         f"(some direction of z leaves every theta unchanged)")
        nsr = len(SR_NAMES) * len(cohorts)              # the slot rows follow every SR row, cohort by cohort
        offs = np.cumsum([0] + [len(ss) for ss in slots]).tolist()
        slot_rows = tuple(tuple(range(nsr + offs[j], nsr + offs[j + 1])) for j in range(len(cohorts)))
        if window is not None and window[0] == 0.0:
            for ss, rr in zip(slots, slot_rows):
                for s_, r in zip(ss, rr):
                    if s_ == "seg:A" and np.any(A[r]):
                        raise UnsupportedOptionError("A", CHRONIC_A)
        A.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, "coords", coords)
        object.__setattr__(self, "cohorts", cohorts)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "window", window)
        object.__setattr__(self, "slot_rows", slot_rows)
        # each row's terms (column, coefficient), columns ascending: log theta is summed term by term, so a column
        # that does not feed a row never touches it and a lone coefficient-1 term with b = 0 passes z's bytes through
        terms = tuple(tuple((int(k), float(A[r, k])) for k in np.flatnonzero(A[r])) for r in range(n_rows))
        object.__setattr__(self, "terms", terms)

    @classmethod
    def joint(cls, cohorts, coords, rows) -> "ParameterMap":
        """The general map (spec 006b T026; data-model "ParameterMap"; FR-013, FR-014).

        `cohorts`: {name: Cohort}, by name (VIII); a Cohort may appear under two names (a duplicate). `coords`: the
        ordered Coordinates (this is z). `rows`: {cohort name: {SR name: coordinate name}}, each cohort's four SR
        names each read from one coordinate (coefficient 1). A is dense with rows (cohort, SR name) in the cohorts'
        order and v0.3.3's order; b = 0 (a fixed coordinate is masked in z, never folded into b). A box-less
        coordinate gets v0.3.3's box for the one SR name it feeds. Refused by name: a cohort or rows given by
        position; a rows entry for no cohort, or a cohort without rows; a row naming xc, h_ext, het_v or any non-SR
        name; an uncovered SR name; an unknown coordinate; a coordinate feeding no row; a box-less coordinate that is
        not a log coordinate feeding exactly one SR name; and every check of the constructor."""
        if not isinstance(cohorts, Mapping):
            raise UnsupportedOptionError("positional", f"joint takes the cohorts by name ({{name: Cohort}}, "
                                         f"constitution VIII), not a positional {type(cohorts).__name__}")
        if not cohorts:
            raise UnsupportedOptionError("cohorts", "a map needs at least one cohort")
        if isinstance(coords, (str, bytes, Mapping)) or not hasattr(coords, "__iter__"):
            raise UnsupportedOptionError("positional", "joint takes the coordinates as an ordered sequence of "
                                         "Coordinate objects (this is z)")
        coords = tuple(coords)
        if not all(isinstance(c, Coordinate) for c in coords):
            raise UnsupportedOptionError("positional", "a map's coordinates are Coordinate objects, each by name "
                                         "(constitution VIII), not a positional vector of values or names")
        for c in coords:
            if c.is_effect:
                raise UnsupportedOptionError(c.name, f"coordinate {c.name!r} is an effect: it is added to the "
                                             f"control's theta through the arm's segment slot, and `joint` builds "
                                             f"selection rows only; ParameterMap.comparison builds it (spec 007)")
        if not isinstance(rows, Mapping):
            raise UnsupportedOptionError("positional", f"joint takes the rows by name ({{cohort: {{SR name: "
                                         f"coordinate}}}}), not a positional {type(rows).__name__}")
        labels = tuple(cohorts)
        for lab in rows:
            if lab not in cohorts:
                raise UnsupportedOptionError(str(lab), f"rows for {lab!r}, which is not a cohort of the map "
                                             f"{labels}")
        index = {}
        for k, c in enumerate(coords):
            index.setdefault(c.name, k)                       # a repeated name is refused by the constructor
        A = np.zeros((len(SR_NAMES) * len(labels), len(coords)))
        for j, lab in enumerate(labels):
            if lab not in rows:
                raise UnsupportedOptionError(str(lab), f"cohort {lab!r} has no rows: each cohort maps its four SR "
                                             f"names {SR_NAMES}")
            r = rows[lab]
            if not isinstance(r, Mapping):
                raise UnsupportedOptionError("positional", f"cohort {lab!r}'s rows are {{SR name: coordinate name}}, "
                                             f"not a positional {type(r).__name__}")
            for s_ in r:
                if s_ in UNMAPPABLE:
                    raise UnsupportedOptionError(s_, f"cohort {lab!r}: {s_!r} is not mappable in 006b (FR-011); a "
                                                 f"row is one of the SR four {SR_NAMES}")
                if s_ not in SR_NAMES:
                    raise UnsupportedOptionError(str(s_), f"cohort {lab!r}: unknown row name {s_!r}; rows are the "
                                                 f"SR four {SR_NAMES}")
            for i, s_ in enumerate(SR_NAMES):
                if s_ not in r:
                    raise UnsupportedOptionError(s_, f"cohort {lab!r}'s {s_!r} row is not covered: each cohort maps "
                                                 f"all four SR names {SR_NAMES} (pin one with a fixed coordinate)")
                name = r[s_]
                if not isinstance(name, str) or name not in index:
                    raise UnsupportedOptionError(str(name), f"cohort {lab!r}'s {s_!r} row reads {name!r}, which is "
                                                 f"not a coordinate of the map {tuple(c.name for c in coords)}")
                A[len(SR_NAMES) * j + i, index[name]] = 1.0
        box_v = box_for(KAPPA_MAX)
        resolved = []
        for k, c in enumerate(coords):
            fed = np.flatnonzero(A[:, k])
            if not fed.size:
                raise UnsupportedOptionError(c.name, f"coordinate {c.name!r} feeds no row of any cohort")
            if c.box is None:
                srs = sorted({SR_NAMES[int(r) % len(SR_NAMES)] for r in fed})
                if c.transform != "log" or len(srs) != 1:
                    raise UnsupportedOptionError(c.name, f"coordinate {c.name!r} has no box, and only a log "
                                                 f"coordinate feeding one SR name takes v0.3.3's box for it (it "
                                                 f"feeds {srs}, transform {c.transform!r}): give it a box (lo, hi)")
                c = dataclasses.replace(c, box=box_v[srs[0]])
            resolved.append(c)
        return cls(coords=tuple(resolved), cohorts=tuple(cohorts.values()), rows=(SR_NAMES,) * len(labels), A=A,
                   b=np.zeros(A.shape[0]), labels=labels)

    @classmethod
    def identity(cls, cohort) -> "ParameterMap":
        """The one-cohort map: eta, beta, epsilon, kappa, log, claimed, v0.3.3's boxes; A = I, b = 0."""
        if not isinstance(cohort, Cohort):
            raise UnsupportedOptionError("cohort", f"ParameterMap.identity takes a cohort (sraging.Cohort), got "
                                         f"{type(cohort).__name__}")
        box = box_for(KAPPA_MAX)
        coords = tuple(Coordinate(p, "log", box[p], "claimed") for p in SR_NAMES)
        return cls(coords=coords, cohorts=(cohort,), rows=(SR_NAMES,), A=np.eye(len(SR_NAMES)),
                   b=np.zeros(len(SR_NAMES)))

    @classmethod
    def comparison(cls, control, arm, *, directions, window, mode="joint", theta_C=None, theta_role=None,
                   effect_box=None) -> "ParameterMap":
        """One model of a comparison (spec 007 T009; data-model "ParameterMap.comparison"; FR-005, FR-006; R2, R3).

        Columns: theta_C's four log coordinates "eta", "beta", "epsilon", "kappa" (v0.3.3's boxes), then one effect
        `delta_<p>` (role "effect", log, `effect_box` or EFFECT_BOX) per listed direction, in DIRECTIONS' order. Rows:
        the control's SR four and the arm's SR four each read theta_C; the arm carries all five slots SLOTS on the one
        `window`, the slot of a listed direction reading its delta (coefficient 1) and every other slot reading
        nothing, pinned at delta = 0 (m = 1). Labels "control" and "arm". `directions=()` is the null model, on the same
        mesh.

        `mode`: "joint" (theta_C estimated, role `theta_role`: "nuisance" by default, or "claimed") or "fixed" (theta_C
        fixed at `theta_C`, {SR name: value} in own units, e.g. the control-alone theta-hat or a kappa end; FR-012).
        Refused by name: the cohorts' refusals (`check_comparison_cohorts`), the window's (`comparison_window`), the
        directions' (`comparison_directions`: xc, h_ext, unknown, repeated, chronic A), an unknown mode, theta_C in
        joint mode or missing in fixed mode, theta_role in fixed mode, and every check of the constructor."""
        check_comparison_cohorts(control, arm)
        t0, t1 = comparison_window(window)
        dirs = comparison_directions(directions, t0)
        if mode not in MODES:
            raise UnsupportedOptionError("mode", f"unknown mode {mode!r}; modes are {MODES} (FR-012)")
        box = box_for(KAPPA_MAX)
        if mode == "joint":
            if theta_C is not None:
                raise UnsupportedOptionError("theta_C", "theta_C is fixed mode's (mode='fixed'); in joint mode theta_C "
                                             "is estimated with the arm")
            role = "nuisance" if theta_role is None else theta_role
            if role not in ("nuisance", "claimed"):
                raise UnsupportedOptionError("theta_role", f"theta_C's role in joint mode is 'nuisance' or 'claimed', "
                                             f"got {theta_role!r}")
            theta = [Coordinate(p, "log", box[p], role) for p in SR_NAMES]
        else:
            if theta_role is not None:
                raise UnsupportedOptionError("theta_role", "fixed mode fixes theta_C; theta_role is joint mode's")
            if theta_C is None:
                raise UnsupportedOptionError("theta_C", f"mode='fixed' needs theta_C, {{name: value}} for {SR_NAMES} "
                                             f"(the control-alone theta-hat or a kappa end, FR-012)")
            if not isinstance(theta_C, Mapping):
                raise UnsupportedOptionError("positional", f"theta_C is by name ({{name: value}}, VIII), not a "
                                             f"positional {type(theta_C).__name__}")
            for k in theta_C:
                if k not in SR_NAMES:
                    raise UnsupportedOptionError(str(k), f"theta_C names {k!r}; its names are {SR_NAMES}")
            for p in SR_NAMES:
                if p not in theta_C:
                    raise UnsupportedOptionError(p, f"theta_C has no {p!r}; fixed mode fixes all of {SR_NAMES}")
            theta = [Coordinate(p, "log", box[p], "fixed", value=theta_C[p]) for p in SR_NAMES]
        ebox = EFFECT_BOX if effect_box is None else effect_box
        coords = tuple(theta + [Coordinate(effect_name(p), "log", ebox, "effect") for p in dirs])
        n = len(SR_NAMES)
        A = np.zeros((2 * n + len(SLOTS), len(coords)))
        for r in range(n):
            A[r, r] = 1.0                                  # the control's row reads theta_C
            A[n + r, r] = 1.0                              # the arm's SR row reads theta_C
        for i, p in enumerate(dirs):
            A[2 * n + SLOTS.index(f"seg:{p}"), n + i] = 1.0   # the arm's slot reads its delta; the others pinned at 0
        return cls(coords=coords, cohorts=(control, arm), rows=(SR_NAMES, SR_NAMES), A=A, b=np.zeros(A.shape[0]),
                   labels=COMPARISON_LABELS, slots=((), SLOTS), window=(t0, t1))

    @property
    def is_identity(self) -> bool:
        """The identity SHAPE: one cohort, its SR four as the coordinates in v0.3.3's order, each log, A = I and b = 0.
        Roles and boxes are not part of it. The walker's identity path reads them from the map as the joint path does
        (`walker._Frame`): a fixed coordinate is masked at its value, a nuisance one is profiled and not walked, every
        box is the coordinate's own. The joint start's one-cohort MLE stages rely on this (JOINT_START_RULE). FR-015's
        bytes are v0.3.3's for `identity(cohort)`, whose four are claimed in v0.3.3's boxes (spec 006b T044: checked
        after G3, a reviewer's question)."""
        return (len(self.cohorts) == 1 and self.rows == (SR_NAMES,) and self.names == SR_NAMES and not any(self.slots)
                and all(c.transform == "log" for c in self.coords)
                and np.array_equal(self.A, np.eye(len(SR_NAMES))) and not np.any(self.b))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.coords)

    def coordinate(self, name: str) -> Coordinate:
        if not isinstance(name, str):
            raise UnsupportedOptionError("positional", f"coordinates are looked up by name (constitution VIII), got "
                                         f"{name!r}")
        for c in self.coords:
            if c.name == name:
                return c
        raise UnsupportedOptionError(name, f"no coordinate {name!r}; the map's coordinates are {self.names}")

    def pack(self, values: Mapping) -> np.ndarray:
        """Values by name (own units) -> z, in coordinate order. A fixed coordinate takes its own value when absent;
        a different value for it is refused, never used."""
        if not isinstance(values, Mapping):
            raise UnsupportedOptionError("positional", f"pack takes values by name ({{name: value}}, constitution "
                                         f"VIII), not a positional {type(values).__name__}; names: {self.names}")
        unknown = [k for k in values if k not in self.names]
        if unknown:
            raise UnsupportedOptionError(str(unknown[0]), f"no coordinate {unknown[0]!r}; the map's coordinates are "
                                         f"{self.names}")
        vals = []
        for c in self.coords:
            if c.name not in values:
                if c.role != "fixed":
                    raise UnsupportedOptionError(c.name, f"no value for coordinate {c.name!r}")
                vals.append(c.value)
                continue
            v = _number(f"coordinate {c.name!r}'s value", values[c.name])
            if c.role == "fixed" and v != c.value:
                raise UnsupportedOptionError(c.name, f"coordinate {c.name!r} is fixed at {c.value!r}; got {v!r}")
            if c.transform == "log" and not v > 0:
                raise ValueError(f"coordinate {c.name!r} is a log coordinate: its value must be > 0, got {v!r}")
            vals.append(v)
        z = np.asarray(vals, dtype=np.float64)
        logs = np.array([c.transform == "log" for c in self.coords], bool)
        z[logs] = np.log(z[logs])
        return z

    def unpack(self, z) -> dict:
        """An optimiser's z -> values by name, in each coordinate's own units."""
        z = np.asarray(z, dtype=np.float64)
        if z.shape != (len(self.coords),):
            raise ValueError(f"z must be a vector of {len(self.coords)} coordinates {self.names}, got shape {z.shape}")
        return {c.name: (math.exp(float(x)) if c.transform == "log" else float(x)) for c, x in zip(self.coords, z)}

    def z_bounds(self) -> dict:
        """Each coordinate's box in z's units, by name: (log lo, log hi) for a log coordinate, (lo, hi) for an identity
        one (the box itself is always in the coordinate's own units)."""
        return {c.name: ((math.log(c.box[0]), math.log(c.box[1])) if c.transform == "log" else tuple(c.box))
                for c in self.coords}

    def _check_z(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if z.shape != (len(self.coords),):
            raise ValueError(f"z must be a vector of {len(self.coords)} coordinates {self.names}, got shape {z.shape}")
        return z

    def _row(self, z, r) -> float:
        """log theta of row r: its terms summed in column order, then b (added only when nonzero), so that a lone
        coefficient-1 term with b = 0 is z's own bytes. A slot row that reads no coordinate is its b (0: m = 1)."""
        acc = None
        for k, a in self.terms[r]:
            t = z[k] if a == 1.0 else a * z[k]
            acc = t if acc is None else acc + t
        if acc is None:                                         # a pinned slot (SR rows are always covered)
            return float(self.b[r])
        return float(acc + self.b[r]) if self.b[r] != 0.0 else float(acc)

    def cohort_log_theta(self, z, j) -> np.ndarray:
        """Cohort j's SR log-parameters A_j z + b_j (v0.3.3's order), term by term (`_row`)."""
        z = self._check_z(z)
        n = len(SR_NAMES)
        return np.array([self._row(z, n * j + r) for r in range(n)], dtype=np.float64)

    def log_theta(self, z) -> np.ndarray:
        """Every row's value, A z + b (rows: each cohort's SR four in v0.3.3's order, then each cohort's slots, whose
        values are log m)."""
        z = self._check_z(z)
        return np.array([self._row(z, r) for r in range(len(self.terms))], dtype=np.float64)

    def cohort_rows(self, j) -> tuple:
        """Cohort j's row indices: its SR four (4j .. 4j + 3), then its slots' rows."""
        n = len(SR_NAMES)
        return tuple(range(n * j, n * j + n)) + self.slot_rows[j]

    def cohort_inputs(self, z, j) -> np.ndarray:
        """Cohort j's Evaluator inputs at z, in its layout's order: its SR log-parameters, then each slot's log m (term
        by term, `_row`). Without slots, `cohort_log_theta`'s bytes."""
        z = self._check_z(z)
        return np.array([self._row(z, r) for r in self.cohort_rows(j)], dtype=np.float64)

    def slot_values(self, z) -> dict:
        """Each slot-carrying cohort's slot multipliers m at z: {label: {slot: m}}."""
        z = self._check_z(z)
        return {lab: {s_: math.exp(self._row(z, r)) for s_, r in zip(self.slots[j], self.slot_rows[j])}
                for j, lab in enumerate(self.labels) if self.slots[j]}

    def thetas(self, z) -> dict:
        """Each cohort's SR parameters at z, by label and SR name: {label: {name: theta}}."""
        lt = self.log_theta(z)
        n = len(SR_NAMES)
        return {lab: {s_: math.exp(float(lt[n * j + r])) for r, s_ in enumerate(SR_NAMES)}
                for j, lab in enumerate(self.labels)}
