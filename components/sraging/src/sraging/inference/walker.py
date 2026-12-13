"""The profile walker: v0.3.3's top level over named coordinates (spec 006b T010; research R2, R3, R5; data-model
"Configuration", "Archive").

Copied from `compat/v033/estimator.py` ("V") and generalised over the coordinates of a `ParameterMap`:

- the grid is the configuration's policy (`GridPolicy("v033")` is V's `solver_grid`, by construction), read through the
  `CohortObjective`'s Evaluator; `obj.L` is the grid's L (V:88);
- the seed is `fp_curvefit_seed` (V:572), mapped by name ("kappa" is the seed's "k");
- the two MLE starts (the seed; the seed with epsilon x 4, V:577-579), then per claimed coordinate `_walk_side` down and
  up, `_repair`, `_polish_edges`, `_repair` again when the polish moved, the re-centring diagnostic and `profile_ci`
  (`compat/v033/fp_gof.py`), exactly as V:600-646;
- the nuisance set of a walked coordinate (V's `fidx`) is every free coordinate except it; a fixed coordinate is masked
  at its value, never optimised and never walked (none in the identity map);
- the SR-indexed rules go by name and are inert when the coordinate is absent: the kappa corner starts on "kappa" and
  "beta" (keeping beta/(1+kappa)), the removal trigger beta*L < 1e-3 on "beta", the epsilon x 4 start on "epsilon"
  (a joint map's go by role instead: JOINT_ROLE_RULE).

V's constants are kept verbatim: the walk's step rules, the L-BFGS-B and Nelder-Mead options, the restart and polish
tolerances, and the two thresholds -- the polish places an edge at `chi2.ppf(0.95, 1)` = 3.841458820694 while
`profile_ci` uses its own table's 3.8415 (register D14; T013 swaps one to show G1 failing).

Positional arrays exist only at the scipy and jit boundary (constitution VIII): theta and the seed are dicts by name,
and the optimiser's vectors are the free coordinates' z in coordinate order. The returned `res` is V's shape (its theta
a list in coordinate order, for `compat.v033.claims.build`), plus `profiles`, `exc_counts` and, when asked, `trace`.

Exceptions: V's five `except Exception` sites (V:168, :179, :308, :364, :588) call `obj.note_exception(ex)` and re-raise
only when it says so ("raise", J's `_strict()`); "swallow" goes on as V does.

The stages (spec 006b T022; research R3; `sraging.inference.stages`) are named switches, each called only when on: inner
polish at the end of each side of `_polish_edges`; bracket bisection after the post-polish `_repair`; then, after every
coordinate's profile, the re-fit loop (which redoes the profile stage), re-centring, the archive's extents
(`sc_extents`, no likelihood call, in every configuration) and the widening. With every stage off and ll_source
"scipy" the requests, counters and result are v0.3.3's (the v033 configuration; G1). `ll_source="memo"` reports the
value at theta-hat's exact z (the value memo or one value call), never scipy's `fun` (research R3).

Besides V's `res`, every fit returns `z_hat` (theta-hat's exact z), `stages` (each stage's record; {"enabled": False}
when off), `self_consistency` (the extents of the final archive), `claims` (jax2 1.0.1's claim mapping of the
intervals, widened when `widen` is on) and `archive_points`.

`mle_stage(pmap, config)` (T029) runs the MLE stage alone (the seed, the two starts and their L-BFGS-B, `_mle`, the code
`fit` runs) and stops before the profiles: the leverage check's drop-one refit.

The joint path (T026; FR-013-FR-015; research R7). `fit` takes any `ParameterMap`. The one-cohort identity map takes
the path above, unchanged (its bytes are v0.3.3's; the dispatch reads `pmap.is_identity` and nothing else). Every other
map goes to `_fit_joint`, beside it: a `JointObjective` (one CohortObjective per cohort, the SR four free, nothing of
the map compiled in), the start of JOINT_START_RULE (each cohort's single `mle_stage`, mapped into z), one bounded
L-BFGS-B over the free coordinates from it, then V's profile stage per claimed coordinate (walks, repair, edge polish,
`profile_ci`) with the nuisance set every other free coordinate and every fixed coordinate masked at its value. It
reuses V's primitives as they are (`_Frame`, `_lbfgs`, `_walk_side`, `_profile_ll_at`, `_repair`, `_polish_edges`,
`_nodes_full_z`), so its free coordinates are log coordinates: an identity-transform coordinate is refused by name. The
SR-specific rules go by ROLE on a joint map (JOINT_ROLE_RULE; `_Roles`): by the SR name each coordinate feeds through
the map's rows, so a renamed coordinate ("beta_A") gets its cohort's rules -- the beta * L trigger with that cohort's
L, the kappa corners holding beta/(1+kappa) through that cohort's beta coordinate, the eta ladder of `refit` on each eta
coordinate (the epsilon x 4 start is not used: the single fits ran it). The walk is scale-aware (WALK_SCALE_RULE): its
step, jump and stop rules read the joint deviance divided by the walked coordinate's multiplicity m and its budgets are
m x v0.3.3's, while the crossing reads the joint deviance. Each node solve runs on the walked coordinate's block (the
free coordinates linked to it through shared cohorts), the other blocks held at theta-hat's exact z (JOINT_BLOCK_RULE),
so a disjoint pair's block walks as its single fit does. The stages `refit`, `inner_polish`, `bisect` and `recentre`
run; `widen` (the claims mapping over one cohort's SR four) is refused, as are the v033 configuration's order
assertion and a kappa_max other than the map's. A joint result is an internal dict (contracts/python-api.md: "Joint
outputs are internal objects in 006b"), its theta, intervals and profiles by coordinate name.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from sraging.compat.v033 import fp_gof as GOF
from sraging.compat.v033.estimator import PARAMS as _V_PARAMS
from sraging.compat.v033.fp_curvefit import fp_curvefit_seed
from sraging.engine.grid import GridPolicy
from sraging.errors import UnsupportedOptionError
from sraging.inference import stages as S
from sraging.inference.coords import ParameterMap
from sraging.inference.objective import EXCEPTIONS, CohortObjective
from sraging.inference.coords import KAPPA_MAX as _MAP_KAPPA_MAX, SR_NAMES as _MAP_SR, Coordinate
from sraging.inference.objective import JointObjective

# Walk constants, verbatim from V:41-46 (SRK/benchmark/methods.py)
_DEV_STOP = 10.0
_DEV_MAX_STEP = 4.0
_STEP0_DEX = 0.05
_STEP_MIN_DEX = 1e-4
_STEP_MAX_DEX = 2.0
_REPAIR_MIN_NATS = 0.2

# L-BFGS-B stopping rules, V:51-52; the MLE's Nelder-Mead fallback, V:587
_LBFGS_MLE = dict(maxiter=1000, maxfun=2000, ftol=1e-13, gtol=1e-6)
_LBFGS_NODE = dict(maxiter=400, maxfun=800, ftol=1e-13, gtol=1e-6)
_NM_MLE = dict(maxiter=1200, xatol=1e-5, fatol=1e-4)

# adaptive corner restarts, V:55-56
_RESTART_GAIN_TOL = 1e-3
_RESTART_BACKOFF_N = 2

# edge polish, V:59-60
_POLISH_GAIN_TOL = 1e-3
_POLISH_MAX_MOVES = 12

# v0.3.3 (P1) walk budget, V:64
_MAX_REJECTIONS = 24

#: V's `fit(n_profile=11)`, recorded in its diagnostics and inert (register D-012): per side, max(24, 5 + 3) = 24 nodes
_N_PROFILE = 11
#: the floor V puts under theta and the seed before taking logs (V:283, :289, :577)
_THETA_FLOOR = 1e-12
#: the seed's key for each coordinate name (`fp_curvefit_seed` returns "k" for kappa, V:573)
_SEED_KEYS = {"eta": "eta", "beta": "beta", "epsilon": "epsilon", "kappa": "k"}

#: the stage switches (research R3; `sraging.inference.stages`)
STAGES = ("refit", "inner_polish", "bisect", "widen", "recentre")
#: each switch's record key in `res["stages"]` (jax2's diagnostics names)
STAGE_RECORDS = {"refit": "refit", "inner_polish": "inner_polish", "bisect": "bracket_bisect", "widen": "widening",
                 "recentre": "recentre"}
NUMERICS = ("v033", "v1")
#: the reported loglik: scipy's returned `fun` (V) or the value at theta-hat's exact z (research R3)
LL_SOURCES = ("scipy", "memo")
#: v0.3.3's coordinate order, asserted by the v033 configuration
V033_ORDER = ("eta", "beta", "epsilon", "kappa")


@dataclass(frozen=True)
class Configuration:
    """What the walker runs (data-model "Configuration"): `numerics` ("v033" | "v1"), `grid` (a GridPolicy), `stages`
    ({refit, inner_polish, bisect, widen, recentre} -> bool), `exceptions` ("swallow" | "raise"), `ll_source`
    ("scipy" | "memo"). `name` labels it in provenance; `order`, when set, is the coordinate order the map must have,
    with the identity index map (the v033 configuration's assertion)."""

    name: str
    numerics: str
    grid: GridPolicy
    stages: Mapping
    exceptions: str
    ll_source: str
    order: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise UnsupportedOptionError("name", f"a configuration needs a name, got {self.name!r}")
        if self.numerics not in NUMERICS:
            raise UnsupportedOptionError("numerics", f"numerics must be one of {NUMERICS}, got {self.numerics!r}")
        if not isinstance(self.grid, GridPolicy):
            raise UnsupportedOptionError("grid", f"grid must be a sraging.engine.GridPolicy, got {self.grid!r}")
        if not isinstance(self.stages, Mapping) or set(self.stages) != set(STAGES):
            raise UnsupportedOptionError("stages", f"stages must give each of {STAGES} a bool, got "
                                         f"{dict(self.stages) if isinstance(self.stages, Mapping) else self.stages!r}")
        if not all(isinstance(self.stages[s], bool) for s in STAGES):
            raise UnsupportedOptionError("stages", f"each stage switch is a bool, got {dict(self.stages)!r}")
        object.__setattr__(self, "stages", MappingProxyType({s: self.stages[s] for s in STAGES}))
        if self.exceptions not in EXCEPTIONS:
            raise UnsupportedOptionError("exceptions", f"exceptions must be one of {EXCEPTIONS}, got "
                                         f"{self.exceptions!r}")
        if self.ll_source not in LL_SOURCES:
            raise UnsupportedOptionError("ll_source", f"ll_source must be one of {LL_SOURCES}, got {self.ll_source!r}")
        if self.order is not None:
            order = tuple(self.order)
            if order != V033_ORDER:
                raise UnsupportedOptionError("order", f"the only asserted order is v0.3.3's {V033_ORDER}, got {order}")
            object.__setattr__(self, "order", order)

    def summary(self) -> dict:
        """The configuration as plain data, for provenance."""
        return {"name": self.name, "numerics": self.numerics,
                "grid": {"policy": self.grid.name, "version": self.grid.version},
                "stages": dict(self.stages), "exceptions": self.exceptions, "ll_source": self.ll_source,
                "order": None if self.order is None else list(self.order)}


def v033_configuration() -> Configuration:
    """v0.3.3's estimator (G1's target): numerics "v033", `GridPolicy("v033")`, every stage off, exceptions "swallow",
    ll_source "scipy", and the coordinate order eta, beta, epsilon, kappa (V's PARAMS) on the identity index map,
    asserted at fit time. Never registered."""
    if V033_ORDER != tuple(_V_PARAMS):
        raise UnsupportedOptionError("order", f"v0.3.3's order is {tuple(_V_PARAMS)}, not {V033_ORDER}")
    return Configuration(name="v033", numerics="v033", grid=GridPolicy("v033"), stages={s: False for s in STAGES},
                         exceptions="swallow", ll_source="scipy", order=V033_ORDER)


def first_diverging_request(a, b):
    """The index of the first request at which two traces ([(kind, z bytes)]) differ, len of the shorter when one is a
    prefix of the other, None when they are equal (FR-018's "first diverging call")."""
    for j, (x, y) in enumerate(zip(a, b)):
        if tuple(x) != tuple(y):
            return j
    return None if len(a) == len(b) else min(len(a), len(b))


class _Roles:
    """A joint map's SR roles, multiplicities and blocks (the joint path only; the identity map has none and keeps V's
    by-name rules):

    - `row(j, s)`: the row index of cohort j's SR name s; `sel(j, s)`: the coordinate that row reads when it is a
      selection (one coefficient-1 term, b = 0, which is what `ParameterMap.joint` builds), else None;
    - `feeding(s)`: the coordinates that feed some cohort's s row (any term), ascending;
    - `m[k]`: coordinate k's multiplicity, the number of distinct cohorts whose rows read it (WALK_SCALE_RULE);
    - `block[k]`: free coordinate k's block, the free coordinates linked to it through shared cohorts (two free
      coordinates are linked when one cohort's rows read both); `blocks`, every block in coordinate order. A walked
      coordinate's node solve runs on its own block (JOINT_BLOCK_RULE)."""

    def __init__(self, pmap: ParameterMap):
        nr = len(_MAP_SR)
        self.nr = nr
        self.pmap = pmap
        self.n_cohorts = len(pmap.cohorts)
        n = len(pmap.coords)
        # spec 007 T025: a cohort reads its SR rows and its slot rows (`cohort_rows`), so an effect coordinate, read
        # through the arm's slots, has multiplicity 1 and shares theta_C's block; without slots these are the SR rows
        reads = [sorted({k for r in pmap.cohort_rows(j) for k, _a in pmap.terms[r]})
                 for j in range(self.n_cohorts)]
        self.m = {k: sum(1 for j in range(self.n_cohorts) if k in reads[j]) for k in range(n)}
        free = [k for k, c in enumerate(pmap.coords) if c.role != "fixed"]
        parent = {k: k for k in free}

        def root(k):
            while parent[k] != k:
                k = parent[k]
            return k
        for j in range(self.n_cohorts):
            fj = [k for k in reads[j] if k in parent]
            for k in fj[1:]:
                a, b = root(fj[0]), root(k)
                if a != b:
                    parent[max(a, b)] = min(a, b)
        groups = {}
        for k in free:
            groups.setdefault(root(k), []).append(k)
        self.block = {k: frozenset(groups[root(k)]) for k in free}
        self.blocks = [sorted(g) for _r, g in sorted(groups.items())]

    def outside(self, i, fidx):
        """The positions in `fidx` of the coordinates outside i's block; None when there are none (one block)."""
        blk = self.block.get(i)
        if blk is None:
            return None
        out = [q for q, k in enumerate(fidx) if k not in blk]
        return out or None

    def row(self, j, s) -> int:
        return self.nr * j + _MAP_SR.index(s)

    def sel(self, j, s):
        r = self.row(j, s)
        t = self.pmap.terms[r]
        if len(t) == 1 and t[0][1] == 1.0 and self.pmap.b[r] == 0.0:
            return t[0][0]
        return None

    def feeding(self, s) -> list:
        return sorted({k for j in range(self.n_cohorts) for k, _a in self.pmap.terms[self.row(j, s)]})


class _Frame:
    """The coordinates at the optimiser boundary: names in z order, the free positions, the walked (claimed) ones, the
    boxes by name, and z's base (each fixed coordinate's z; 0 elsewhere, always overwritten). A joint map's frame also
    carries its `roles` (`_Roles`; None on the identity map, whose rules stay by name) and `hold`, theta-hat's exact z
    while a profile stage runs (the other blocks' values, JOINT_BLOCK_RULE)."""

    def __init__(self, pmap: ParameterMap):
        self.names = pmap.names
        self.n = len(self.names)
        self.index = {p: k for k, p in enumerate(self.names)}
        self.box = {c.name: c.box for c in pmap.coords}
        self.free = [k for k, c in enumerate(pmap.coords) if c.role != "fixed"]
        self.walked = [k for k in self.free if pmap.coords[k].role == "claimed"]
        self.fixed = {c.name: c.value for c in pmap.coords if c.role == "fixed"}
        self.base = np.zeros(self.n)
        for k, c in enumerate(pmap.coords):
            if c.role == "fixed":
                self.base[k] = math.log(c.value)
        self.roles = None if pmap.is_identity else _Roles(pmap)
        self.hold = None

    def full(self, k_vals):
        """z in coordinate order from {position: z} over the free coordinates."""
        z = self.base.copy()
        for k, v in k_vals.items():
            z[k] = v
        return z

    def view(self, base):
        """This frame with another base: a block's node solve, the other blocks written in at their held z."""
        v = object.__new__(_Frame)
        v.__dict__.update(self.__dict__)
        v.base = base
        return v


def _refuse(pmap, config, kappa_max):
    """Every refusal of the identity path, before anything is built. `fit` sends any other map to `_fit_joint` first and
    `mle_stage` refuses it first, so `pmap` here has the identity shape."""
    if not isinstance(config, Configuration):
        raise UnsupportedOptionError("config", f"config must be a walker Configuration (e.g. v033_configuration()), "
                                     f"got {type(config).__name__}")
    if not isinstance(pmap, ParameterMap):
        raise UnsupportedOptionError("positional", f"the walker takes a ParameterMap (named coordinates, constitution "
                                     f"VIII), got {type(pmap).__name__}")
    if config.order is not None and pmap.names != config.order:
        raise UnsupportedOptionError("order", f"the {config.name} configuration asserts the coordinate order "
                                     f"{config.order} on the identity index map; the map's order is {pmap.names}")
    co = pmap.cohorts[0]
    if co.has_features:
        what = ("entry ages" if co.entry is not None else "a fit window" if co.window is not None
                else "a per-row delta")
        raise UnsupportedOptionError(what, f"the walker's grids (v0.3.3's, J's) have no rule for {what}")
    if "kappa" in pmap.names and float(kappa_max) != pmap.coordinate("kappa").box[1]:
        raise UnsupportedOptionError("kappa_max", f"the box is the map's: kappa's is {pmap.coordinate('kappa').box}, "
                                     f"and kappa_max={kappa_max!r} disagrees")


def _edge_threshold(levels) -> float:
    """The deviance that places an edge in the polish (V:598): chi2.ppf, not `profile_ci`'s table (D14)."""
    return float(chi2.ppf(max(levels), 1))


def _solver_kw(grid, delta) -> dict:
    """V's `solver` diagnostic (`solver_grid`'s kw, V:541-543) from the configuration's grid; a graded mesh (J) adds its
    summary."""
    kw = dict(N=grid.N, dt=grid.dt, tau_max=grid.tau_max, Gtol=grid.Gtol, scheme=grid.scheme)
    if delta:
        kw["sampling_dt"] = float(delta)
    if grid.policy != "v033":
        kw.update(policy=grid.policy, policy_version=grid.policy_version, mesh=grid.summary()["mesh"])
    return kw


def _lbfgs(obj, fun_grad, fun_val, z0, bounds, opts, nm_opts, z_alt=None, no_nm=False):
    """V:145-188: bounded L-BFGS-B from z0, with the counted fallbacks. Returns (nll, z, plateau)."""
    lo_b = [b[0] for b in bounds]
    hi_b = [b[1] for b in bounds]

    def run(z):
        r = minimize(fun_grad, z, jac=True, method="L-BFGS-B", bounds=bounds, options=opts)
        return float(r.fun), np.asarray(r.x, float)

    z0 = np.clip(np.asarray(z0, float), lo_b, hi_b)
    v0, g0 = fun_grad(z0)
    plateau = (not np.isfinite(v0)) or (not np.any(g0))
    if not plateau:
        try:
            v, z = run(z0)
            if np.isfinite(v):
                return v, z, False
        except Exception as ex:  # noqa: BLE001 - V:168
            if obj.note_exception(ex):
                raise
    if z_alt is not None:
        za = np.clip(np.asarray(z_alt, float), lo_b, hi_b)
        va, ga = fun_grad(za)
        if np.isfinite(va) and np.any(ga):
            obj.n_alt_start += 1
            try:
                v, z = run(za)
                if np.isfinite(v) and (not np.isfinite(v0) or v <= v0):
                    return v, z, True
            except Exception as ex:  # noqa: BLE001 - V:179
                if obj.note_exception(ex):
                    raise
    if no_nm:
        obj.n_restart_plateau += 1
        return (float(v0) if np.isfinite(v0) else float("inf")), z0, True
    obj.n_fallback += 1
    r = minimize(fun_val, z0, method="Nelder-Mead", options=nm_opts)
    if np.isfinite(r.fun) and (not np.isfinite(v0) or r.fun < v0 - 1e-6):
        obj.n_fallback_improved += 1
    return float(r.fun), np.asarray(r.x, float), True


def _triggers(obj, fr, z_full, fidx, bounds):
    """V:191-212, by name: which degenerate-corner rules fire (empty iff none). On a joint map the removal trigger goes
    by role (`_rho_beta_roles`): any cohort whose "beta" row a nuisance coordinate feeds, with that cohort's L."""
    trig = []
    if fr.roles is None:
        b = fr.index.get("beta")
        if b is not None and b in fidx and math.exp(z_full[b]) * obj.L < 1e-3:
            trig.append("rho_beta<1e-3")
    elif _rho_beta_roles(obj, fr, z_full, fidx):
        trig.append("rho_beta<1e-3")
    for j, k in enumerate(fidx):
        lo, hi = bounds[j]
        if z_full[k] <= lo + 1e-6:
            trig.append(f"{fr.names[k]}@lo")
        elif z_full[k] >= hi - 1e-6:
            trig.append(f"{fr.names[k]}@hi")
    return tuple(trig)


def _rho_beta_roles(obj, fr, z_full, fidx) -> bool:
    """V:204's removal trigger by role (a joint map): some cohort j whose "beta" row reads a nuisance coordinate (in
    `fidx`) has beta_j * L_j < 1e-3, beta_j its row's value at `z_full` and L_j its own grid's L."""
    ro = fr.roles
    fset = set(fidx)
    for j, o in enumerate(obj.objectives):
        r = ro.row(j, "beta")
        if not any(k in fset for k, _a in ro.pmap.terms[r]):
            continue
        if math.exp(ro.pmap._row(z_full, r)) * o.L < 1e-3:
            return True
    return False


def _want_restart(trig, side):
    """V:215-236, verbatim: (run the restart?, does its gain feed the back-off counter?)."""
    if "rho_beta<1e-3" in trig:
        return True, False
    if trig != side["last_trig"]:
        side["n_zero"] = 0
    side["last_trig"] = trig
    if side["n_zero"] >= _RESTART_BACKOFF_N:
        return False, True
    return True, True


def _restart(obj, fg, fv, z_alt, bounds, opts, nm, v, z, side, ruled):
    """V:239-254, verbatim: the second start from the seed; the better (v, z)."""
    obj.n_restart += 1
    v2, z2, _ = _lbfgs(obj, fg, fv, z_alt, bounds, opts, nm, no_nm=side is not None)
    gain = float(v - v2) if np.isfinite(v2) else float("-inf")
    if np.isfinite(v2) and v2 < v:
        obj.n_restart_won += 1
        v, z = v2, z2
    if ruled and side is not None:
        side["n_zero"] = 0 if gain >= _RESTART_GAIN_TOL else side["n_zero"] + 1
    return v, z


def _profile_ll_at(obj, fr, theta, i, value, fidx, z0=None, maxiter=400, side=None, hold=None):
    """V:257-309: maximise the nuisance coordinates `fidx` with coordinate `i` pinned at `value`. Returns (logL, z).

    On a joint map whose `fidx` reaches outside i's block, the solve runs on the block (`_profile_ll_block`,
    JOINT_BLOCK_RULE), the other blocks held at `hold` (a full z; the frame's `hold`, theta-hat's exact z, when None).
    Everywhere else it is V's solve (`_profile_ll_core`). With no nuisance coordinate (fixed mode's single: the walked
    δ is the map's only free coordinate) the node is evaluated, not solved, as the block rule's own "the walked
    coordinate is its block" case; V's solve would hand Nelder–Mead an empty simplex (T051's dev run)."""
    if len(fidx) == 0:
        z = fr.base.copy()
        z[i] = math.log(float(value))
        obj.pending = None
        v, _g = obj.nll_grad(z)
        return (float(-v) if np.isfinite(v) else float("nan")), np.empty(0)
    if fr.roles is not None:
        out = fr.roles.outside(i, fidx)
        if out is not None:
            return _profile_ll_block(obj, fr, theta, i, value, fidx, out, z0, maxiter, side, hold)
    return _profile_ll_core(obj, fr, theta, i, value, fidx, z0=z0, maxiter=maxiter, side=side)


def _profile_ll_block(obj, fr, theta, i, value, fidx, out, z0, maxiter, side, hold):
    """JOINT_BLOCK_RULE: V's node solve (`_profile_ll_core`) over the nuisance coordinates of i's block only, each
    coordinate of another block (positions `out` in `fidx`) held at `hold` (theta-hat's exact z): that block's
    likelihood does not depend on i's value, so the profile is the block's plus a constant. The returned z (and a
    deferred restart's) is over all of `fidx`, the held coordinates written in, so node storage and the stages are
    unchanged."""
    hz = fr.hold if hold is None else hold
    if hz is None:                                       # no profile stage set it: theta's z
        hz = np.log([max(float(theta[p]), _THETA_FLOOR) for p in fr.names])
    hz = np.asarray(hz, float)
    so = set(out)
    inb = [q for q in range(len(fidx)) if q not in so]
    ko = [fidx[q] for q in out]
    held = hz[ko]
    base = fr.base.copy()
    base[ko] = held
    sub = fr.view(base)
    fb = [fidx[q] for q in inb]

    def expand(zb):
        if zb is None:
            return None
        zz = np.empty(len(fidx))
        zz[inb] = np.asarray(zb, float)
        zz[out] = held
        return zz
    if not fb:                                           # the walked coordinate is its block: no solve
        z = base.copy()
        z[i] = math.log(float(value))
        obj.pending = None
        v, _g = obj.nll_grad(z)
        return (float(-v) if np.isfinite(v) else float("nan")), expand(np.empty(0))
    z0b = None if z0 is None else np.asarray(z0, float)[inb]
    llv, zb = _profile_ll_core(obj, sub, theta, i, value, fb, z0=z0b, maxiter=maxiter, side=side)
    pend = obj.pending
    if pend is not None:
        def deferred():
            v_, z_ = pend()
            return v_, expand(z_)
        obj.pending = deferred
    return llv, expand(zb)


def _profile_ll_core(obj, fr, theta, i, value, fidx, z0=None, maxiter=400, side=None):
    """V:257-309, verbatim (by name): the node solve over `fidx`. Returns (logL, z)."""
    zi = math.log(float(value))
    fl = list(fidx)

    def full(zf):
        z = fr.base.copy()               # V: np.empty(4); every entry is set unless a coordinate is fixed
        z[i] = zi
        z[fl] = zf
        return z

    def fg(zf):
        v, g = obj.nll_grad(full(zf))
        return v, g[fl]

    def fv(zf):
        return obj.nll(full(zf))

    if z0 is None:
        z0 = np.log([max(theta[fr.names[k]], _THETA_FLOOR) for k in fidx])
    bounds = [(math.log(fr.box[fr.names[k]][0]), math.log(fr.box[fr.names[k]][1])) for k in fidx]
    opts = dict(_LBFGS_NODE, maxiter=int(maxiter))
    nm = dict(maxiter=maxiter, xatol=1e-4, fatol=1e-3)
    z_alt = None
    if obj.seed_theta is not None:
        z_alt = np.log([max(obj.seed_theta[fr.names[k]], _THETA_FLOOR) for k in fidx])
    obj.pending = None
    try:
        v, z, plateau = _lbfgs(obj, fg, fv, z0, bounds, opts, nm, z_alt=z_alt)
        if z_alt is not None and not plateau:
            trig = _triggers(obj, fr, full(z), fidx, bounds)
            if trig:
                if side is None:
                    v, z = _restart(obj, fg, fv, z_alt, bounds, opts, nm, v, z, None, False)
                else:
                    do, ruled = _want_restart(trig, side)
                    if do:
                        v, z = _restart(obj, fg, fv, z_alt, bounds, opts, nm, v, z, side, ruled)
                    else:
                        obj.n_restart_skipped += 1
                        vv, zz_ = v, z
                        obj.pending = lambda: _restart(obj, fg, fv, z_alt, bounds, opts, nm,
                                                       vv, zz_, side, ruled)
        return float(-v), z
    except Exception as ex:  # noqa: BLE001 - V:308
        if obj.note_exception(ex):
            raise
        return float("nan"), None


def _walk_side(obj, fr, theta, i, p, sgn, ll_ref, fidx, z_start, max_nodes=12, step=_STEP0_DEX, start_value=None,
               scale=1, stats=None):
    """V:312-394, by name: one side of coordinate `p`'s profile walk; `max_nodes` counts accepted nodes (P1).

    `scale` (a joint map, WALK_SCALE_RULE): the walked coordinate's multiplicity m. The step, jump and stop rules read
    the deviance divided by m and the rejection budget is m x V's (the caller passes m x V's node budget); the nodes
    keep the joint log-likelihood, so the crossing is the joint deviance's. With m = 1 every rule is V's, on the same
    floats. `stats`, when a dict, receives the side's accepted and rejected counts and its last step and deviance."""
    lo, hi = fr.box[p]
    cur = float(start_value if start_value is not None else theta[p])
    z = z_start
    nodes = []
    dev_prev = 0.0
    reason = "max_nodes"
    side = dict(n_zero=0, last_trig=None)
    n_accepted, n_rejected = 0, 0
    max_rejections = _MAX_REJECTIONS if scale == 1 else _MAX_REJECTIONS * scale
    while n_accepted < max_nodes and n_rejected < max_rejections:
        nxt = cur * (10.0 ** (sgn * step))
        if nxt <= lo * 1.01 or nxt >= hi * 0.99:
            nxt = lo * 1.01 if sgn < 0 else hi * 0.99
            if abs(math.log10(max(nxt, 1e-300) / max(cur, 1e-300))) < 1e-9:
                reason = "box_edge"
                break
        th_mid = dict(theta)
        th_mid[p] = cur
        llv, zz = _profile_ll_at(obj, fr, th_mid, i, nxt, fidx, z0=z, maxiter=400, side=side)
        dev = 2.0 * (ll_ref - llv) if np.isfinite(llv) else float("inf")
        if scale != 1:
            dev = dev / scale                      # the rules' deviance, in one cohort's units
        jump = (not np.isfinite(dev)) or (dev - dev_prev) > _DEV_MAX_STEP
        if jump:
            side["n_zero"] = 0                     # re-arm the adaptive restart rule
            if obj.pending is not None:
                obj.n_restart_deferred += 1
                obj.n_restart_skipped -= 1
                try:
                    v_, z_ = obj.pending()
                    llv, zz = float(-v_), z_
                except Exception as ex:  # noqa: BLE001 - V:364
                    if obj.note_exception(ex):
                        raise
                dev = 2.0 * (ll_ref - llv) if np.isfinite(llv) else float("inf")
                if scale != 1:
                    dev = dev / scale
                jump = (not np.isfinite(dev)) or (dev - dev_prev) > _DEV_MAX_STEP
        obj.pending = None
        if jump:
            if step > _STEP_MIN_DEX:
                step = max(step / 3.0, _STEP_MIN_DEX)
                n_rejected += 1                    # v0.3.3: a rejection is not a node
                obj.p1_rejections += 1
                continue
            nodes.append((float(nxt), float(llv), None))
            reason = "cliff"
            break
        n_accepted += 1
        nodes.append((float(nxt), float(llv), None if zz is None else [float(x) for x in zz]))
        if zz is not None:
            z = zz
        if dev >= _DEV_STOP:
            reason = "dev_stop"
            break
        if dev < 1.0:
            step = min(step * 3.0, _STEP_MAX_DEX)
        elif (dev - dev_prev) < 0.3:
            step = min(step * 2.0, _STEP_MAX_DEX)
        dev_prev = dev
        cur = float(nxt)
        if nxt <= lo * 1.02 or nxt >= hi * 0.98:
            reason = "box_edge"
            break
    if stats is not None:
        stats.update(reason=reason, n_accepted=n_accepted, n_rejected=n_rejected, max_nodes=int(max_nodes),
                     max_rejections=int(max_rejections), step_dex=float(step), scale=scale,
                     last_value=float(nodes[-1][0]) if nodes else None,
                     last_deviance=float(2.0 * (ll_ref - nodes[-1][1])) if nodes else None)
    return nodes, z, step, reason


def _repair(obj, fr, theta, i, fidx, pts):
    """V:397-424, verbatim: the monotonicity repair. Returns (n_violations, n_repaired)."""
    n_repaired, n_violations = 0, 0
    for _pass in range(3):
        lls = [p_[1] for p_ in pts]
        jmax = int(np.nanargmax(lls))
        fixed_any = False
        for rng_ in (range(jmax - 1, -1, -1), range(jmax + 1, len(pts))):
            idxs = list(rng_)
            for k_pos, j in enumerate(idxs):
                outer = idxs[k_pos + 1:]
                if not outer:
                    continue
                jb = max(outer, key=lambda q: pts[q][1])
                if pts[jb][1] > pts[j][1] + _REPAIR_MIN_NATS:
                    n_violations += 1
                    llv, zz = _profile_ll_at(obj, fr, theta, i, pts[j][0], fidx,
                                             z0=(np.asarray(pts[jb][2], float)
                                                 if pts[jb][2] is not None else None),
                                             maxiter=600)
                    if np.isfinite(llv) and llv > pts[j][1]:
                        pts[j][1] = float(llv)
                        pts[j][2] = None if zz is None else [float(x) for x in zz]
                        n_repaired += 1
                        fixed_any = True
        if not fixed_any:
            break
    return n_violations, n_repaired


def _kappa_corner_starts(fr, fidx, zf):
    """V:427-457, by name: starts for the same node in the other kappa basin (kappa at its floor, 1, its ceiling), with
    beta rescaled to keep beta/(1+kappa). Inert without a free "kappa"; without a free "beta" nothing is rescaled.
    On a joint map they go by role (`_kappa_corner_starts_roles`)."""
    if fr.roles is not None:
        return _kappa_corner_starts_roles(fr, fidx, zf)
    k = fr.index.get("kappa")
    if k is None or k not in fidx or zf is None:
        return []
    zf = np.asarray(zf, float)
    k_pos = fidx.index(k)
    b = fr.index.get("beta")
    b_pos = fidx.index(b) if (b is not None and b in fidx) else None
    kap = math.exp(zf[k_pos])
    klo, khi = fr.box["kappa"]
    out = []
    for kv in (klo, 1.0, khi):
        if abs(math.log(kv / kap)) < 1e-6:
            continue                                     # that corner IS the current solution
        z = zf.copy()
        z[k_pos] = math.log(kv)
        if b_pos is not None:
            blo, bhi = fr.box["beta"]
            r1 = math.exp(zf[b_pos]) / (1.0 + kap)
            z[b_pos] = math.log(min(max(r1 * (1.0 + kv), blo), bhi))
        out.append(z)
    return out


def _kappa_corner_starts_roles(fr, fidx, zf):
    """V:427-457 by role (a joint map): for each nuisance coordinate that is some cohort's "kappa" row (a selection
    row: one coefficient-1 term, b = 0), in coordinate order, starts with it at its own box's floor, 1 and ceiling
    (a corner equal to the current value skipped), and with each nuisance coordinate that is the "beta" row of a
    cohort whose kappa it is rescaled to keep beta/(1+kappa), clipped into its own box. A kappa or beta row that is
    not a selection row gets no corner (inert). Only the walked coordinate's block gets corners (JOINT_BLOCK_RULE:
    another block's coordinates are held in its node solves)."""
    if zf is None:
        return []
    ro = fr.roles
    zf = np.asarray(zf, float)
    pos = {k: q for q, k in enumerate(fidx)}
    walked = [k for k in fr.free if k not in pos]
    blk = ro.block[walked[0]] if len(walked) == 1 else None
    out = []
    for kk in ro.feeding("kappa"):
        if kk not in pos or (blk is not None and kk not in blk):
            continue
        cohorts = [j for j in range(ro.n_cohorts) if ro.sel(j, "kappa") == kk]
        if not cohorts:
            continue
        k_pos = pos[kk]
        betas = []
        for j in cohorts:
            kb = ro.sel(j, "beta")
            if kb is not None and kb != kk and kb in pos and pos[kb] not in betas:
                betas.append(pos[kb])
        kap = math.exp(zf[k_pos])
        klo, khi = fr.box[fr.names[kk]]
        for kv in (klo, 1.0, khi):
            if abs(math.log(kv / kap)) < 1e-6:
                continue                                 # that corner IS the current solution
            z = zf.copy()
            z[k_pos] = math.log(kv)
            for b_pos in betas:
                blo, bhi = fr.box[fr.names[fidx[b_pos]]]
                r1 = math.exp(zf[b_pos]) / (1.0 + kap)
                z[b_pos] = math.log(min(max(r1 * (1.0 + kv), blo), bhi))
            out.append(z)
    return out


def _polish_edges(obj, fr, theta, i, p, fidx, pts, ll_ref, thr, z_mle, sides, per_side, library=None, inner=None,
                  scale=1):
    """V:460-527, by name: re-solve the node that places each interval edge from fresh starts; move outward while it
    keeps improving past the threshold. jax2 1.0.1's additions (E:1278-1371), each absent unless its stage is on: the
    re-fit's `library` starts (after an accepted re-fit) and, with `inner` (the StageState of `inner_polish`), the inner
    node's polish at the end of each side. `scale` (a joint map): the walked coordinate's multiplicity, passed to the
    extension walk (WALK_SCALE_RULE); `per_side` is then already m x V's."""
    seed = obj.seed_theta
    z_seed = None if seed is None else np.log([max(seed[fr.names[k]], _THETA_FLOOR) for k in fidx])
    for side_name, sgn in (("down", -1.0), ("up", +1.0)):
        moves = 0
        extended = False
        while moves <= _POLISH_MAX_MOVES:
            pts.sort(key=lambda x: x[0])
            jmax = int(np.nanargmax([q[1] for q in pts]))
            order = list(range(jmax - 1, -1, -1)) if sgn < 0 else list(range(jmax + 1, len(pts)))
            j_out = next((j for j in order if 2.0 * (ll_ref - pts[j][1]) >= thr), None)
            if j_out is None:
                if (moves == 0 or extended or not order
                        or sides[side_name]["reason"] == "box_edge"):
                    break
                last = pts[order[-1]]
                if last[2] is None:
                    break
                nodes, _zl, _st, reason = _walk_side(obj, fr, theta, i, p, sgn, ll_ref, fidx,
                                                     np.asarray(last[2], float), max_nodes=per_side,
                                                     start_value=last[0], scale=scale)
                obj.n_polish_extend += 1
                extended = True
                sides[side_name]["reason"] = reason
                for v, l_, zz in nodes:
                    pts.append([float(v), float(l_), zz])
                continue
            k_pos = order.index(j_out)
            starts = [z_mle] + ([z_seed] if z_seed is not None else [])
            if k_pos + 1 < len(order) and pts[order[k_pos + 1]][2] is not None:
                starts.append(np.asarray(pts[order[k_pos + 1]][2], float))
            starts += _kappa_corner_starts(fr, fidx, pts[j_out][2])   # v0.3.2: the other basin
            if library is not None:                                     # E:1343: only after a re-fit
                starts += S.library_starts(library, i, fidx, pts[j_out][0], ll_ref)
            best_ll, best_z = pts[j_out][1], pts[j_out][2]
            for z0 in starts:
                obj.n_polish += 1
                llv, zz = _profile_ll_at(obj, fr, theta, i, pts[j_out][0], fidx, z0=z0, maxiter=600)
                if np.isfinite(llv) and llv > best_ll + _POLISH_GAIN_TOL:
                    best_ll, best_z = float(llv), [float(x) for x in zz]
            if best_ll <= pts[j_out][1] + _POLISH_GAIN_TOL:
                break                                   # the edge node holds: done on this side
            obj.n_polish_improved += 1
            pts[j_out][1], pts[j_out][2] = best_ll, best_z
            if 2.0 * (ll_ref - best_ll) >= thr:
                break                                   # improved, but still places the edge
            obj.n_polish_moved += 1
            moves += 1
        if inner is not None:                                   # E:1369-1371, INNER_POLISH_J
            S.inner_polish(obj, fr, inner, theta, i, fidx, pts, ll_ref, thr, z_mle, z_seed, sgn, library)


def _nodes_full_z(fr, i, fidx, pts) -> list:
    """The final nodes as [value, loglik, full z in coordinate order | None]: z[i] = log(value) (the pinned z the node
    was solved at), the nuisance z as stored, each fixed coordinate at its value."""
    out = []
    for v, ll, zz in pts:
        z = None
        if zz is not None:
            zf = fr.base.copy()
            zf[i] = math.log(float(v))
            zf[list(fidx)] = zz
            z = [float(x) for x in zf]
        out.append([float(v), float(ll), z])
    return out


def _mle(obj, fr, cohort) -> dict:
    """V:569-595, the MLE stage, shared by `fit` and `mle_stage` (one copy, so the two cannot drift): the seed
    (`fp_curvefit_seed`, mapped by name; a fixed coordinate at its value), the two starts (the seed; epsilon x 4) and
    the bounded L-BFGS-B from each (`_lbfgs`, V's options and fallbacks), keeping the lower finite -loglik. A start's
    exception goes to `obj.note_exception` (V:588), which re-raises under "raise". `best` is None when every start
    failed."""
    t = np.asarray(cohort.ages, float)
    e = np.asarray(cohort.events, int)
    ts = time.perf_counter()
    s = fp_curvefit_seed(t, e, xc=1.0)
    seed = {p: (fr.fixed[p] if p in fr.fixed else s[_SEED_KEYS[p]]) for p in fr.names}
    seed_s = time.perf_counter() - ts
    obj.seed_theta = dict(seed)

    fl = fr.free
    free_names = [fr.names[k] for k in fl]
    if len(fl) == fr.n:                                  # V: the objective itself (no coordinate fixed)
        fg, fv = obj.nll_grad, obj.nll
    else:
        def fg(zf):
            v, g = obj.nll_grad(fr.full(dict(zip(fl, zf))))
            return v, g[fl]

        def fv(zf):
            return obj.nll(fr.full(dict(zip(fl, zf))))
    starts = [np.log(np.clip([seed[p] for p in free_names], _THETA_FLOOR, None))]
    if "epsilon" in free_names:
        starts.append(np.log(np.clip([seed[p] * 4.0 if p == "epsilon" else seed[p] for p in free_names],
                                     _THETA_FLOOR, None)))
    bounds = [(math.log(fr.box[p][0]), math.log(fr.box[p][1])) for p in free_names]
    best, best_v = None, np.inf
    tm_ = time.perf_counter()
    for z0 in starts:
        try:
            v, z, _ = _lbfgs(obj, fg, fv, z0, bounds, _LBFGS_MLE, dict(_NM_MLE))
        except Exception as ex:  # noqa: BLE001 - V:588
            if obj.note_exception(ex):
                raise
            continue
        if np.isfinite(v) and v < best_v:
            best, best_v = z, v
    mle_s = time.perf_counter() - tm_
    return dict(seed=seed, seed_s=seed_s, fl=fl, free_names=free_names, fg=fg, fv=fv, bounds=bounds, best=best,
                best_v=best_v, mle_s=mle_s)


def mle_stage(pmap, config, *, kappa_max=300.0, trace=False) -> dict:
    """The walker's MLE stage alone (spec 006b T029): `fit` up to and including its two MLE starts, stopping before the
    profiles -- the same objective (the configuration's numerics, grid policy, box and exceptions), seed, starts and
    L-BFGS-B, in the same order (`_mle`). The leverage check's drop-one refit (`sraging.inference.leverage`); in the
    v033 configuration it is `sraging.v033_mle.mle_stage` (v0.3.3's MLE stage replayed), byte for byte.

    Returns {status ("ok" | "all starts failed"), names (coordinate order), theta ({name: value}), z ({name: z}; None
    when every start failed), loglik, loglik_program, seed ({name: value}), solver, L, dt_ceiling, compile_s, seed_s,
    mle_s, wall_s, counters, exc_counts} and, with `trace`, `trace`. `loglik` follows the configuration's ll_source:
    scipy's `fun` ("scipy", as v0.3.3) or the value at the exact z ("memo", `stages.ll_at`). When every start failed:
    the seed as theta and loglik NaN, as `fit` and v0.3.3 report it."""
    if isinstance(pmap, ParameterMap) and not pmap.is_identity:       # T026: a joint map's MLE stage is in `fit`
        raise UnsupportedOptionError("ParameterMap", "mle_stage takes the one-cohort identity map (the leverage "
                                     "check's drop-one refit); a joint map's MLE stage runs inside fit, from each "
                                     "cohort's single mle_stage (JOINT_START_RULE)")
    _refuse(pmap, config, kappa_max)
    fr = _Frame(pmap)
    cohort = pmap.cohorts[0]
    delta = cohort.delta if cohort.delta else None
    t0 = time.perf_counter()
    obj = CohortObjective(cohort, numerics=config.numerics, grid=config.grid, box=fr.box,
                          exceptions=config.exceptions, trace=trace)
    grid = obj.evaluator.grid
    m = _mle(obj, fr, cohort)
    out = dict(names=fr.names, seed=dict(m["seed"]), solver=_solver_kw(grid, delta), L=obj.L,
               dt_ceiling=grid.dt_ceiling, compile_s=obj.compile_s, seed_s=m["seed_s"], mle_s=m["mle_s"])
    if m["best"] is None:
        out.update(status="all starts failed", theta=dict(m["seed"]), z=None, loglik=float("nan"),
                   loglik_program=None)
    else:
        fl, best = m["fl"], m["best"]
        if len(fl) == fr.n:
            theta = dict(zip(fr.names, np.exp(best)))
            z_hat = np.asarray(best, float)
        else:
            theta = dict(fr.fixed)
            theta.update(zip(m["free_names"], np.exp(best)))
            z_hat = fr.full(dict(zip(fl, best)))
        if config.ll_source == "memo":
            ll, program = S.ll_at(obj, z_hat)
        else:
            ll, program = float(-m["best_v"]), "scipy"
        out.update(status="ok", theta={p: float(theta[p]) for p in fr.names},
                   z={p: float(x) for p, x in zip(fr.names, z_hat)}, loglik=ll, loglik_program=program)
    out.update(wall_s=time.perf_counter() - t0, counters=obj.counters(), exc_counts=dict(obj.exc_counts))
    if trace:
        out["trace"] = obj.trace
    return out


def profile_value_solver(pmap, config, name, *, z_hat):
    """Spec 007 T031 (Naveh 2026-11-27): the walker's own node solve for coordinate `name` of `pmap`, as a function
    `solve(value, z_start) -> (logL, full z)`: `_profile_ll_at` over the other free coordinates, a joint map's other
    blocks held at `z_hat` (theta-hat's exact z, JOINT_BLOCK_RULE), warm-started from `z_start` (a full z; z_hat when
    None). It builds and compiles the map's objective once. compare.run uses it to refine an interval end on the
    profile itself after a walk (profile_ci's interpolant reads a box-edge maximum's ends early)."""
    fr = _Frame(pmap)
    if name not in fr.index or fr.index[name] not in fr.free:
        raise UnsupportedOptionError(name, f"{name!r} is not a free coordinate of the map {fr.names}")
    i = fr.index[name]
    fidx = [k for k in fr.free if k != i]
    zh = np.asarray(z_hat, float)
    fr.hold = zh.copy()
    theta = {p: math.exp(float(zh[k])) for k, p in enumerate(fr.names)}
    obj = JointObjective(pmap, numerics=config.numerics, grid=config.grid, exceptions=config.exceptions)

    def solve(value, z_start=None):
        zs = zh if z_start is None else np.asarray(z_start, float)
        ll, zf = _profile_ll_at(obj, fr, theta, i, float(value), fidx, z0=zs[fidx] if fidx else None, hold=zh)
        z = zh.copy()
        z[i] = math.log(float(value))
        if fidx and zf is not None:
            z[fidx] = np.asarray(zf, float)
        return float(ll), z
    return solve


def fit(pmap, config, *, levels=(0.95,), kappa_max=300.0, trace=False, start_z=None, mle_z=None) -> dict:
    """Fit one cohort's map with the walker in `config`: V's `fit` (V:547-656) over named coordinates, with the
    configuration's stages (module docstring).

    Returns V's `res` (theta, ci, loglik, wall_s, dt_ceiling, diagnostics with verdicts, profiles' rows, grid, solver
    and every counter), plus `profiles` ({coordinate: {coords, walked, nuisance, nodes: [[value, loglik, full z]]}},
    the final repaired nodes), `exc_counts` (exceptions the sites noted, by type), `z_hat`, `stages`,
    `self_consistency`, `claims`, `archive_points`, `archive_best`, `loglik_program` and, with `trace`, `trace`
    (every objective request, (kind, z bytes)). When every MLE start fails: V's result (the seed as theta, ci {},
    loglik NaN, diagnostics {"error": "all starts failed"}), `profiles` {}, and every stage "not run" with the reason
    (research R5).

    A map that is not the one-cohort identity goes to `_fit_joint` (T026; module docstring), never through the path
    above. `start_z` ({name: z} over the free coordinates; spec 007 K2) replaces the joint start rule with a planted
    start on that path; `mle_z` (the same shape; spec 007 K2, Naveh 2026-11-26) plants the MLE itself: the point is
    taken as the reported MLE with no optimisation, so the profile stage and the re-fit start from it. The identity
    path refuses both."""
    if isinstance(pmap, ParameterMap) and not pmap.is_identity:
        return _fit_joint(pmap, config, levels=levels, kappa_max=kappa_max, trace=trace, start_z=start_z, mle_z=mle_z)
    if start_z is not None or mle_z is not None:
        raise UnsupportedOptionError("start_z", "a planted start is the joint path's (spec 007 K2); the identity path "
                                     "keeps v0.3.3's seed and starts")
    _refuse(pmap, config, kappa_max)
    on = dict(config.stages)
    fr = _Frame(pmap)
    cohort = pmap.cohorts[0]
    delta = cohort.delta if cohort.delta else None
    t0 = time.perf_counter()
    obj = CohortObjective(cohort, numerics=config.numerics, grid=config.grid, box=fr.box,
                          exceptions=config.exceptions, trace=trace)
    grid = obj.evaluator.grid
    kw, ceiling = _solver_kw(grid, delta), grid.dt_ceiling

    m = _mle(obj, fr, cohort)
    seed, seed_s, fl, free_names = m["seed"], m["seed_s"], m["fl"], m["free_names"]
    fg, fv, bounds, best, best_v, mle_s = m["fg"], m["fv"], m["bounds"], m["best"], m["best_v"], m["mle_s"]

    def extra(walked):
        out = {"profiles": walked, "exc_counts": dict(obj.exc_counts)}
        if trace:
            out["trace"] = obj.trace
        return out
    if best is None:
        not_run = {"enabled": True, "status": "not run", "reason": "all starts failed"}
        stages = {"switches": on, **{STAGE_RECORDS[k]: (dict(not_run) if on[k] else {"enabled": False})
                                     for k in STAGES}}
        return dict(theta=[seed[p] for p in fr.names], ci={}, loglik=float("nan"), wall_s=time.perf_counter() - t0,
                    diagnostics=dict(error="all starts failed"), dt_ceiling=ceiling, **extra({}),
                    z_hat=None, stages=stages, self_consistency=None, claims=None, archive_points=len(obj.archive()),
                    archive_best=None, loglik_program=None)
    if len(fl) == fr.n:
        theta = dict(zip(fr.names, np.exp(best)))          # V: list(np.exp(best))
        z_hat = np.asarray(best, float)
    else:
        theta = dict(fr.fixed)
        theta.update(zip(free_names, np.exp(best)))
        z_hat = fr.full(dict(zip(fl, best)))
    ll = -best_v
    thr = _edge_threshold(levels)
    per_side = max(24, (int(_N_PROFILE) - 1) // 2 + 3)
    st = S.StageState()
    inner = st if on["inner_polish"] else None

    def profile_stage(theta, ll, library=None, z_hat=None):
        """V:600-646 per walked coordinate, as a function of the MLE (theta, ll), so that the re-fit can redo it
        (E:2476-2556): walk down and up, `_repair`, the edge polish (and inner polish), `_repair` again when a polish
        moved, the bracket bisection, the rows, the re-centring diagnostic and `profile_ci`. With `library` (after an
        accepted re-fit) each profile's nodes join it for the next profiles (E:2549-2550). `z_hat` (the re-fit passes
        the new MLE's z) is read only on a joint map (JOINT_BLOCK_RULE)."""
        ci, verdicts, profiles, grid_diag, walked, pts_all, bisect_rec = {}, {}, {}, {}, {}, {}, {}
        for i in fr.walked:
            p = fr.names[i]
            fidx = [k for k in fl if k != i]
            centre = float(theta[p])
            ll_ref = ll
            z_mle = np.log([max(theta[fr.names[k]], _THETA_FLOOR) for k in fidx])
            sides = {}
            for side, sgn in (("down", -1.0), ("up", +1.0)):
                nodes, zl, st_, reason = _walk_side(obj, fr, theta, i, p, sgn, ll_ref, fidx, z_mle,
                                                    max_nodes=per_side)
                sides[side] = dict(nodes=[[v, l_, zz] for v, l_, zz in nodes], reason=reason)
            pts = [[centre, ll_ref, list(np.asarray(z_mle, float))]]
            for side in ("down", "up"):
                for v, l_, zz in sides[side]["nodes"]:
                    if l_ is not None:
                        pts.append([float(v), float(l_), zz])
            pts.sort(key=lambda x: x[0])

            n_violations, n_repaired = _repair(obj, fr, theta, i, fidx, pts)
            p0 = (obj.n_polish_improved, obj.n_polish_moved, st.n_inner_polish_improved)
            _polish_edges(obj, fr, theta, i, p, fidx, pts, ll_ref, thr, z_mle, sides, per_side, library=library,
                          inner=inner)
            pts.sort(key=lambda x: x[0])
            if (obj.n_polish_improved, obj.n_polish_moved, st.n_inner_polish_improved) != p0:
                v2, r2 = _repair(obj, fr, theta, i, fidx, pts)   # a raised node can expose a stall inward
                n_violations += v2
                n_repaired += r2
            if on["bisect"]:                                      # E:2510-2522, BRACKET_BISECT
                nb0 = st.n_bisect
                brec = S.bisect_brackets(obj, fr, st, theta, i, fidx, pts, ll_ref, thr, z_mle, library)
                if st.n_bisect != nb0:                            # a new node can expose a stall inward
                    pts.sort(key=lambda x: x[0])
                    v3, r3 = _repair(obj, fr, theta, i, fidx, pts)
                    n_violations += v3
                    n_repaired += r3
                    brec["repair"] = [v3, r3]
                    brs = S.ci_brackets(pts, thr)
                    for sd in ("lower", "upper"):
                        brec[sd]["width_dex_final"] = S.bracket_dex(pts, brs[sd])
                bisect_rec[p] = brec
            walked[p] = {"coords": fr.names, "walked": p, "nuisance": tuple(fr.names[k] for k in fidx),
                         "nodes": _nodes_full_z(fr, i, fidx, pts)}
            rows = [dict(value=float(v), loglik=float(l_)) for v, l_, _z in pts]
            lls_arr = np.array([r["loglik"] for r in rows], float)
            if np.isfinite(lls_arr).any() and np.nanmax(lls_arr) > ll_ref + 0.01:
                jbest = int(np.nanargmax(lls_arr))
                grid_diag[p] = dict(recentred=True, old_centre=centre, new_centre=rows[jbest]["value"],
                                    gain_nats=float(np.nanmax(lls_arr) - ll_ref),
                                    down=sides["down"]["reason"], up=sides["up"]["reason"],
                                    n_nodes=len(rows), n_violations=n_violations, n_repaired=n_repaired)
            else:
                grid_diag[p] = dict(recentred=False, down=sides["down"]["reason"],
                                    up=sides["up"]["reason"], n_nodes=len(rows),
                                    n_violations=n_violations, n_repaired=n_repaired)
            profiles[p] = rows
            pts_all[p] = pts
            if library is not None:
                library.extend(S.full_points(fr, {p: pts}))
            for lv in levels:
                c = GOF.profile_ci(rows, level=lv)
                ci[f"{p}@{lv}"] = (c["ci_lo"], c["ci_hi"])
                if lv == max(levels):
                    verdicts[p] = c["verdict"]
        return dict(ci=ci, verdicts=verdicts, profiles=profiles, grid=grid_diag, walked=walked, pts_all=pts_all,
                    bisect=bisect_rec)

    stage = profile_stage(theta, ll)
    records = {"switches": on}
    if on["refit"]:                                              # E:2644-2687
        theta, ll, z_hat, stage, records["refit"] = S.refit(obj, fr, theta, ll, z_hat, stage, profile_stage, fg, fv,
                                                            bounds, thr, dict(_NM_MLE))
    if on["recentre"]:                                           # FR-008: before the extents
        z_new, records["recentre"] = S.recentre(obj, fr, z_hat, fg, fv, bounds)
        if records["recentre"]["moved"]:
            z_hat = z_new
            theta = S.theta_of(fr, z_hat)
            ll = records["recentre"]["ll_after"]
    if config.ll_source == "memo":                               # the value at theta-hat's exact z (research R3)
        ll_report, ll_program = S.ll_at(obj, z_hat)
    else:
        ll_report, ll_program = ll, ("scipy" if not records.get("recentre", {}).get("moved") else "recentre")
    ci, verdicts = stage["ci"], stage["verdicts"]
    sc = S.extents(obj, fr, ll_report, thr)                      # the final archive (after re-centring)
    best_row = S.best_row(fr, *S.archive_matrix(obj, fr.n))       # its best in-box row, exact z (research R4)
    archive_best = None if best_row is None else dict(z=[float(x) for x in best_row[1]], ll=best_row[2],
                                                       program=best_row[3], row=best_row[0])
    if on["recentre"]:
        records["recentre"]["gap_after"] = float(sc["gap_nats"])
    claims = S.claims_profile(theta, ci, verdicts)
    if on["widen"]:
        claims, records["widening"] = S.widen(claims, sc, fr.box)
    if on["inner_polish"]:                                       # E:2701-2704
        records["inner_polish"] = dict(enabled=True, n_solves=int(st.n_inner_polish),
                                       n_improved=int(st.n_inner_polish_improved))
    if on["bisect"]:                                             # E:2705-2707: the last profile stage's brackets
        records["bracket_bisect"] = dict(enabled=True, dex=S._BISECT_DEX, max_per_side=S._BISECT_MAX, thr=thr,
                                         n_nodes=int(st.n_bisect), n_solves=int(st.n_bisect_solves),
                                         params=dict(stage["bisect"]))
    for k in STAGES:
        records.setdefault(STAGE_RECORDS[k], {"enabled": False})
    wall = time.perf_counter() - t0
    counters = obj.counters()
    return dict(theta=[theta[p] for p in fr.names], ci=ci, loglik=ll_report, wall_s=wall, dt_ceiling=ceiling,
                diagnostics=dict(verdicts=verdicts, n_profile=_N_PROFILE, profiles=stage["profiles"],
                                 grid=stage["grid"], n_eval=obj.n_f, n_grad=obj.n_g,
                                 compile_s=obj.compile_s, seed_s=seed_s, mle_s=mle_s, solver=dict(kw),
                                 polish=True, **counters),
                **extra(stage["walked"]), z_hat=[float(x) for x in z_hat], stages=records, self_consistency=sc,
                claims=claims, archive_points=int(sc["n_points"]), archive_best=archive_best,
                loglik_program=ll_program)


# ---- the joint path (spec 006b T026; FR-013-FR-015; research R7) ---------------------------------------------------

#: how a joint fit starts (stated in every joint result's `start`)
JOINT_START_RULE = (
    "each cohort's single MLE stage (mle_stage on its identity map, an SR name pinned where its row reads one fixed log "
    "coordinate with coefficient 1, b = 0 and a value inside v0.3.3's box), mapped into z by least squares on log "
    "theta: A_free z_free = log theta-hat - b - A_fixed z_fixed over every row that reads a free coordinate. For a "
    "selection map (each row reads one free coordinate) that is, per column, sum(a y) / sum(a^2) over its rows: the "
    "mean of its rows' log theta-hat at coefficient 1. A single fit's exact z is used (its seed's log when every start "
    "failed); the result is clipped into the box. The cohorts' curve-fit seeds mapped by the same rule are the "
    "walker's second start (V's seed_theta) and L-BFGS-B's alternative start; one L-BFGS-B runs (the single fits ran "
    "V's two starts each).")
#: the stages a joint map refuses, and why: they read one cohort's SR four by position
JOINT_REFUSED_STAGES = {
    "widen": "the widening maps the claims of one cohort's SR four (stages.CLAIMED, jax2's claim_kwargs); a joint fit's "
             "outputs are internal objects in 006b, not FitResults (contracts/python-api.md; PHASE_PLAN row 007)"}
#: how a joint map's walk reads its deviance (stated in every joint result's `walk_rule`)
WALK_SCALE_RULE = (
    "a walked coordinate's multiplicity m is the number of distinct cohorts whose rows read it (a duplicate pair's "
    "shared coordinate: 2; a disjoint block's: 1). The joint deviance of a coordinate m cohorts read is the sum of m "
    "cohort deviances, about m times one cohort's (exactly m times for m copies of one cohort), so the walk's step, "
    "jump and stop rules (v0.3.3's x3 while the deviance is below 1, x2 while its increment is below 0.3, a jump above "
    "4 rejected, a stop at 10) read the joint deviance divided by m, and the side's node and rejection budgets are m "
    "times v0.3.3's 24. The nodes keep the joint log-likelihood: the edge polish, profile_ci and the crossing read the "
    "joint deviance against the claims' threshold. m = 1 is v0.3.3's walk.")
#: the SR-specific defences on a joint map (by role, not by coordinate name)
JOINT_ROLE_RULE = (
    "v0.3.3's SR-specific defences act on the coordinates by the SR name each one FEEDS through the map's rows, not by "
    "its own name: the removal trigger beta * L < 1e-3 on any cohort whose 'beta' row a nuisance coordinate feeds, "
    "with that cohort's own L; the kappa corners on a nuisance coordinate that is a cohort's 'kappa' row (a selection "
    "row), at its own box's floor, 1 and ceiling, holding beta/(1+kappa) through the coordinate that is that cohort's "
    "'beta' row; the eta ladder of the re-fit on each free coordinate that feeds an 'eta' row. The identity map keeps "
    "v0.3.3's rules by name.")
#: which coordinates a joint profile's node solve moves (stated in every joint result's `block_rule`)
JOINT_BLOCK_RULE = (
    "the free coordinates fall into blocks: two are linked when one cohort's rows read both, and a block is a linked "
    "set. A walked coordinate's node solves (the walk, repair, edge polish, inner polish, bisection; the re-fit's eta "
    "ladder) run v0.3.3's solve over the nuisance coordinates of its own block only, every other block held at "
    "theta-hat's exact z (the ladder: at its start node's). Another block's likelihood does not depend on the walked "
    "value, so this is the same profile, plus a constant, and the solve, its restarts (from the block's seed), its "
    "triggers and its kappa corners are the block's alone. Nodes store the full nuisance z, the held coordinates "
    "written in. A map whose free coordinates form one block (a duplicate, any shared coordinate linking all cohorts) "
    "solves over every free coordinate, as v0.3.3.")


def _refuse_joint(pmap, config, kappa_max):
    """Every refusal of a joint fit, before anything is built (module docstring)."""
    if not isinstance(config, Configuration):
        raise UnsupportedOptionError("config", f"config must be a walker Configuration, got {type(config).__name__}")
    if config.order is not None:
        raise UnsupportedOptionError("order", f"the {config.name} configuration asserts the coordinate order "
                                     f"{config.order} on the identity index map; this map ({len(pmap.cohorts)} "
                                     f"cohort(s), coordinates {pmap.names}) is not the identity")
    for s_, why in JOINT_REFUSED_STAGES.items():
        if config.stages[s_]:
            raise UnsupportedOptionError(s_, f"the stage {s_!r} is refused on a joint map: {why}")
    if float(kappa_max) != _MAP_KAPPA_MAX:
        raise UnsupportedOptionError("kappa_max", f"a joint map's boxes are its coordinates' own; kappa_max="
                                     f"{kappa_max!r} would change only the single fits' box (v0.3.3's, "
                                     f"{_MAP_KAPPA_MAX})")
    for c in pmap.coords:
        if c.transform != "log":
            raise UnsupportedOptionError(c.name, f"coordinate {c.name!r} has the identity transform: the map and the "
                                         f"JointObjective take it, but the walker's steps, boxes and starts are in "
                                         f"log units (V's dex steps, x1.01 box margins, log seeds), so in 006b it "
                                         f"walks, profiles and masks log coordinates only (an effect coordinate is "
                                         f"PHASE_PLAN row 007's)")
    if not any(c.role != "fixed" for c in pmap.coords):
        raise UnsupportedOptionError("fixed", f"every coordinate of the map {pmap.names} is fixed: nothing to fit")
    for lab, co in zip(pmap.labels, pmap.cohorts):
        if co.has_features:
            what = ("entry ages" if co.entry is not None else "a fit window" if co.window is not None
                    else "a per-row delta")
            raise UnsupportedOptionError(what, f"cohort {lab!r}: the walker's grids (v0.3.3's, J's) have no rule for "
                                         f"{what}")


def _single_map(pmap, j):
    """Cohort j's identity map for its single MLE stage, and the SR names pinned in it (JOINT_START_RULE)."""
    co = pmap.cohorts[j]
    base = ParameterMap.identity(co)
    coords, fixed = list(base.coords), []
    nr = len(_MAP_SR)
    for r, p in enumerate(_MAP_SR):
        terms = pmap.terms[nr * j + r]
        if len(terms) != 1 or pmap.b[nr * j + r] != 0.0:
            continue
        k, a = terms[0]
        c = pmap.coords[k]
        if c.role != "fixed" or a != 1.0 or c.transform != "log":
            continue
        lo, hi = coords[r].box
        if lo <= c.value <= hi:
            coords[r] = Coordinate(p, "log", (lo, hi), "fixed", value=c.value)
            fixed.append(p)
    if not fixed:
        return base, []
    return ParameterMap(coords=tuple(coords), cohorts=(co,), rows=(_MAP_SR,), A=np.eye(nr), b=np.zeros(nr),
                        labels=(pmap.labels[j],)), fixed


def _map_rows_into_z(pmap, fr, y) -> np.ndarray:
    """JOINT_START_RULE's map: each row's log theta `y` -> the free coordinates' z, in `fr.free`'s order (NaN where no
    row with a finite y reads a column)."""
    pos = {k: i for i, k in enumerate(fr.free)}
    used, single_term = [], True
    for r, terms in enumerate(pmap.terms):
        ft = [(k, a) for k, a in terms if k in pos]
        if not ft or not np.isfinite(y[r]):
            continue
        rest = float(pmap.b[r])
        for k, a in terms:
            if k not in pos:
                rest += a * fr.base[k]                     # a fixed coordinate, at its z
        used.append((ft, float(y[r]) - rest if rest != 0.0 else float(y[r])))
        single_term = single_term and len(ft) == 1
    nf = len(fr.free)
    if single_term:
        num, den = np.zeros(nf), np.zeros(nf)
        for ft, t in used:
            k, a = ft[0]
            num[pos[k]] += t if a == 1.0 else a * t
            den[pos[k]] += a * a
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den
    M = np.zeros((len(used), nf))
    for i, (ft, _t) in enumerate(used):
        for k, a in ft:
            M[i, pos[k]] = a
    return np.linalg.lstsq(M, np.array([t for _f, t in used]), rcond=None)[0]


def _joint_start(pmap, fr, config) -> dict:
    """JOINT_START_RULE: each cohort's single MLE stage (one per distinct cohort and pinning), mapped into z."""
    t0 = time.perf_counter()
    singles, done = {}, {}
    nr = len(_MAP_SR)
    y_hat = np.full(len(pmap.terms), np.nan)
    y_seed = np.full(len(pmap.terms), np.nan)
    for j, lab in enumerate(pmap.labels):
        smap, fixed = _single_map(pmap, j)
        if len(fixed) == nr:
            singles[lab] = dict(status="all fixed", fixed=fixed, theta=None, z=None, seed=None, loglik=None)
            continue
        key = (id(pmap.cohorts[j]), tuple((p, smap.coordinate(p).value) for p in fixed))
        if key not in done:
            done[key] = mle_stage(smap, config)
        m = done[key]
        singles[lab] = dict(status=m["status"], fixed=fixed, theta=dict(m["theta"]),
                            z=None if m["z"] is None else dict(m["z"]), seed=dict(m["seed"]), loglik=m["loglik"],
                            wall_s=m["wall_s"], counters=dict(m["counters"]))
        sd = np.log(np.maximum(np.array([m["seed"][p] for p in _MAP_SR], float), _THETA_FLOOR))
        if m["z"] is not None:
            yh = np.array([m["z"][p] for p in _MAP_SR], float)
        else:
            yh = np.log(np.maximum(np.array([m["theta"][p] for p in _MAP_SR], float), _THETA_FLOOR))
        y_hat[nr * j:nr * j + nr] = yh
        y_seed[nr * j:nr * j + nr] = sd
    bounds = [(math.log(fr.box[fr.names[k]][0]), math.log(fr.box[fr.names[k]][1])) for k in fr.free]
    lo_b = np.array([b[0] for b in bounds])
    hi_b = np.array([b[1] for b in bounds])
    mid = 0.5 * (lo_b + hi_b)

    def into(y):
        zf = _map_rows_into_z(pmap, fr, y)
        zf = np.where(np.isfinite(zf), zf, mid)            # a column no usable row reads: its box's middle
        return np.clip(zf, lo_b, hi_b)
    z0, zs = into(y_hat), into(y_seed)
    names = [fr.names[k] for k in fr.free]
    return dict(rule=JOINT_START_RULE, singles=singles, n_single_fits=len(done),
                z0={p: float(x) for p, x in zip(names, z0)}, z_seed={p: float(x) for p, x in zip(names, zs)},
                z0_vec=z0, zs_vec=zs, wall_s=time.perf_counter() - t0)


def _joint_profiles(obj, fr, fl, theta, ll, levels, thr, per_side, on, st, library=None, z_hat=None) -> dict:
    """`fit`'s profile stage (V:600-646 with the stages' hooks), as a function for the joint path: per claimed
    coordinate, walk down and up, `_repair`, the edge polish (and inner polish), `_repair` again when a polish moved,
    the bracket bisection, the rows, the re-centring diagnostic and `profile_ci`. The nuisance set is every free
    coordinate but the walked one; fixed coordinates stay at their values. The walk is scale-aware
    (WALK_SCALE_RULE): the walked coordinate's multiplicity m scales its rules' deviance and its budget. Each
    coordinate's `grid` row records m and, per side, the walk's stop reason, counts and last node (`walk`), and the
    final reason after any polish extension (`down`, `up`, as the identity path's). Each node solve runs on the walked
    coordinate's block, the other blocks held at `z_hat`, theta-hat's exact z (JOINT_BLOCK_RULE; `fr.hold`)."""
    fr.hold = (np.log([max(float(theta[p]), _THETA_FLOOR) for p in fr.names]) if z_hat is None
               else np.asarray(z_hat, float).copy())
    inner = st if on["inner_polish"] else None
    ci, verdicts, profiles, grid_diag, walked, pts_all, bisect_rec = {}, {}, {}, {}, {}, {}, {}
    for i in fr.walked:
        p = fr.names[i]
        fidx = [k for k in fl if k != i]
        centre = float(theta[p])
        ll_ref = ll
        z_mle = np.log([max(theta[fr.names[k]], _THETA_FLOOR) for k in fidx])
        m = int(fr.roles.m[i])
        per_side_i = per_side * m
        sides, walk = {}, {}
        for side, sgn in (("down", -1.0), ("up", +1.0)):
            walk[side] = {}
            nodes, _zl, _st, reason = _walk_side(obj, fr, theta, i, p, sgn, ll_ref, fidx, z_mle, max_nodes=per_side_i,
                                                 scale=m, stats=walk[side])
            sides[side] = dict(nodes=[[v, l_, zz] for v, l_, zz in nodes], reason=reason)
        pts = [[centre, ll_ref, list(np.asarray(z_mle, float))]]
        for side in ("down", "up"):
            for v, l_, zz in sides[side]["nodes"]:
                if l_ is not None:
                    pts.append([float(v), float(l_), zz])
        pts.sort(key=lambda x: x[0])
        n_violations, n_repaired = _repair(obj, fr, theta, i, fidx, pts)
        p0 = (obj.n_polish_improved, obj.n_polish_moved, st.n_inner_polish_improved)
        _polish_edges(obj, fr, theta, i, p, fidx, pts, ll_ref, thr, z_mle, sides, per_side_i, library=library,
                      inner=inner, scale=m)
        pts.sort(key=lambda x: x[0])
        if (obj.n_polish_improved, obj.n_polish_moved, st.n_inner_polish_improved) != p0:
            v2, r2 = _repair(obj, fr, theta, i, fidx, pts)
            n_violations += v2
            n_repaired += r2
        if on["bisect"]:
            nb0 = st.n_bisect
            brec = S.bisect_brackets(obj, fr, st, theta, i, fidx, pts, ll_ref, thr, z_mle, library)
            if st.n_bisect != nb0:
                pts.sort(key=lambda x: x[0])
                v3, r3 = _repair(obj, fr, theta, i, fidx, pts)
                n_violations += v3
                n_repaired += r3
                brec["repair"] = [v3, r3]
                brs = S.ci_brackets(pts, thr)
                for sd in ("lower", "upper"):
                    brec[sd]["width_dex_final"] = S.bracket_dex(pts, brs[sd])
            bisect_rec[p] = brec
        walked[p] = {"coords": fr.names, "walked": p, "nuisance": tuple(fr.names[k] for k in fidx),
                     "nodes": _nodes_full_z(fr, i, fidx, pts)}
        rows = [dict(value=float(v), loglik=float(l_)) for v, l_, _z in pts]
        lls_arr = np.array([r["loglik"] for r in rows], float)
        if np.isfinite(lls_arr).any() and np.nanmax(lls_arr) > ll_ref + 0.01:
            jbest = int(np.nanargmax(lls_arr))
            grid_diag[p] = dict(recentred=True, old_centre=centre, new_centre=rows[jbest]["value"],
                                gain_nats=float(np.nanmax(lls_arr) - ll_ref), down=sides["down"]["reason"],
                                up=sides["up"]["reason"], n_nodes=len(rows), n_violations=n_violations,
                                n_repaired=n_repaired)
        else:
            grid_diag[p] = dict(recentred=False, down=sides["down"]["reason"], up=sides["up"]["reason"],
                                n_nodes=len(rows), n_violations=n_violations, n_repaired=n_repaired)
        grid_diag[p].update(scale=m, walk=walk, block=[fr.names[k] for k in sorted(fr.roles.block[i])])
        profiles[p] = rows
        pts_all[p] = pts
        if library is not None:
            library.extend(S.full_points(fr, {p: pts}))
        for lv in levels:
            c = GOF.profile_ci(rows, level=lv)
            ci[f"{p}@{lv}"] = (c["ci_lo"], c["ci_hi"])
            if lv == max(levels):
                verdicts[p] = c["verdict"]
    return dict(ci=ci, verdicts=verdicts, profiles=profiles, grid=grid_diag, walked=walked, pts_all=pts_all,
                bisect=bisect_rec)


def joint_mle_stage(pmap, config, *, z0, z_alt=None, obj=None, kappa_max=300.0, trace=False) -> dict:
    """The joint MLE alone (spec 007 T017; research R4), as `_fit_joint` runs it, from a start the caller gives.

    One bounded L-BFGS-B over `pmap`'s free coordinates from `z0`, through `_lbfgs` with the MLE stage's options;
    `z_alt` is its fallback when `z0` plateaus or fails (V:145-188). `obj` is a JointObjective over a map with the same
    columns, built once by the caller, so the 17 models of a comparison share one compiled objective and differ only in
    which coordinates are free (a fixed coordinate sits at its value, an absent effect at δ = 0); without it a new one is
    built. `z0` and `z_alt` are {name: z} over the free coordinates, or a full-z vector. The joint path's refusals apply
    (`_refuse_joint`: widening, identity transforms, cohort features). `_fit_joint` itself is unchanged (006b's bytes).

    Returns status ("ok" | "all starts failed"), z_hat (the full z vector, or None), z and theta (by name), loglik
    (-nll at z_hat, or nan), plateau, and mle_s."""
    _refuse_joint(pmap, config, kappa_max)
    fr = _Frame(pmap)
    if obj is None:
        obj = JointObjective(pmap, numerics=config.numerics, grid=config.grid, exceptions=config.exceptions,
                             trace=trace)
    fl = fr.free
    free_names = [fr.names[k] for k in fl]

    def vec(z):
        if z is None:
            return None
        if isinstance(z, dict):
            return np.array([float(z[p]) for p in free_names])
        return np.asarray(z, float)[fl]
    if len(fl) == fr.n:
        fg, fv = obj.nll_grad, obj.nll
    else:
        def fg(zf):
            v, g = obj.nll_grad(fr.full(dict(zip(fl, zf))))
            return v, np.asarray(g)[fl]

        def fv(zf):
            return obj.nll(fr.full(dict(zip(fl, zf))))
    bounds = [(math.log(fr.box[p][0]), math.log(fr.box[p][1])) for p in free_names]
    tm = time.perf_counter()
    try:
        best_v, best, plateau = _lbfgs(obj, fg, fv, vec(z0), bounds, _LBFGS_MLE, dict(_NM_MLE), z_alt=vec(z_alt))
    except Exception as ex:  # noqa: BLE001 - as V:588
        if obj.note_exception(ex):
            raise
        best_v, best, plateau = float("inf"), None, True
    mle_s = time.perf_counter() - tm
    if best is None or not np.isfinite(best_v):
        return dict(status="all starts failed", z_hat=None, z=None, theta=None, loglik=float("nan"),
                    plateau=bool(plateau), mle_s=mle_s)
    z_hat = fr.full(dict(zip(fl, best)))
    return dict(status="ok", z_hat=z_hat, z={p: float(z_hat[k]) for k, p in enumerate(fr.names)},
                theta={p: float(math.exp(z_hat[k])) for k, p in enumerate(fr.names)}, loglik=float(-best_v),
                plateau=bool(plateau), mle_s=mle_s)


def _fit_joint(pmap, config, *, levels=(0.95,), kappa_max=300.0, trace=False, start_z=None, mle_z=None) -> dict:
    """A joint map's fit (module docstring; T026): the JointObjective, the start of JOINT_START_RULE, one bounded
    L-BFGS-B over the free coordinates, the profile stage per claimed coordinate, the accepted stages, the archive's
    extents. Returns an internal dict, by coordinate name: kind "joint", status ("ok" | "all starts failed"), names,
    labels, roles, theta, z_hat, loglik (per ll_source) and loglik_scipy, ci ({"<name>@<level>": (lo, hi)}),
    verdicts, profiles ({name: [{value, loglik}]}), walked ({name: {coords, walked, nuisance, nodes (full z)}}), grid
    (V's re-centring diagnostic per coordinate with each side's stop reason, `down` and `up`, the multiplicity
    `scale` and each side's walk record `walk`), start (the rule, each cohort's single fit, z0, z_seed), cohorts (each
    cohort's solver, compile and real evaluation counts: n_f, n_g after the MLE; n_f_total, n_g_total over the fit),
    configuration, multiplicity ({name: m}), walk_rule, role_rule,
    blocks (the free coordinates' blocks, by name), block_rule, counters, stages, self_consistency, archive_points,
    archive_best, exc_counts, timings and, with `trace`, every joint request (kind, full z bytes)."""
    _refuse_joint(pmap, config, kappa_max)
    on = dict(config.stages)
    fr = _Frame(pmap)
    t0 = time.perf_counter()
    if mle_z is not None and start_z is None:
        start_z = mle_z
    if start_z is None:
        start = _joint_start(pmap, fr, config)
        z0, zs = start.pop("z0_vec"), start.pop("zs_vec")
    else:                                                # spec 007 K2: a planted start replaces JOINT_START_RULE
        names_f = [fr.names[k] for k in fr.free]
        z0 = np.array([float(start_z[p]) for p in names_f])
        zs = z0.copy()
        start = dict(rule="planted start (spec 007 K2; start_z)", planted=True, singles={}, n_single_fits=0,
                     z0={p: float(x) for p, x in zip(names_f, z0)}, z_seed={p: float(x) for p, x in zip(names_f, zs)},
                     wall_s=0.0)
    obj = JointObjective(pmap, numerics=config.numerics, grid=config.grid, exceptions=config.exceptions, trace=trace)
    fl = fr.free
    free_names = [fr.names[k] for k in fl]
    zs_full = fr.full(dict(zip(fl, zs)))
    obj.seed_theta = {p: (fr.fixed[p] if p in fr.fixed else math.exp(zs_full[k])) for k, p in enumerate(fr.names)}
    if len(fl) == fr.n:
        fg, fv = obj.nll_grad, obj.nll
    else:
        def fg(zf):
            v, g = obj.nll_grad(fr.full(dict(zip(fl, zf))))
            return v, g[fl]

        def fv(zf):
            return obj.nll(fr.full(dict(zip(fl, zf))))
    bounds = [(math.log(fr.box[p][0]), math.log(fr.box[p][1])) for p in free_names]
    tm = time.perf_counter()
    try:
        if mle_z is not None:                            # spec 007 K2: the planted MLE, no optimisation
            best = np.asarray(z0, float)
            best_v, plateau = float(fv(best)), False
            start["planted_mle"] = True
        else:
            best_v, best, plateau = _lbfgs(obj, fg, fv, z0, bounds, _LBFGS_MLE, dict(_NM_MLE), z_alt=zs)
    except Exception as ex:  # noqa: BLE001 - as V:588
        if obj.note_exception(ex):
            raise
        best_v, best, plateau = float("inf"), None, True
    mle_s = time.perf_counter() - tm
    start["plateau"] = bool(plateau)
    cohorts = {}
    for lab, co, o in zip(pmap.labels, pmap.cohorts, obj.objectives):
        g_ = o.evaluator.grid
        cohorts[lab] = dict(name=co.name, n=int(np.asarray(co.ages).size),
                            solver=_solver_kw(g_, co.delta if co.delta else None), dt_ceiling=g_.dt_ceiling,
                            compile_s=o.compile_s, n_f=o.n_f, n_g=o.n_g)
    base = dict(kind="joint", names=fr.names, labels=pmap.labels, roles={c.name: c.role for c in pmap.coords},
                levels=list(levels), start=start, cohorts=cohorts, configuration=config.summary(),
                multiplicity={fr.names[k]: int(fr.roles.m[k]) for k in fl}, walk_rule=WALK_SCALE_RULE,
                role_rule=JOINT_ROLE_RULE, blocks=[[fr.names[k] for k in b] for b in fr.roles.blocks],
                block_rule=JOINT_BLOCK_RULE)

    def tail(out):
        for lab, o in zip(pmap.labels, obj.objectives):  # each cohort's real evaluations over the whole fit
            cohorts[lab].update(n_f_total=o.n_f, n_g_total=o.n_g)
        out.update(counters=obj.counters(), n_eval=obj.n_f, n_grad=obj.n_g, compile_s=obj.compile_s, mle_s=mle_s,
                   wall_s=time.perf_counter() - t0, exc_counts=dict(obj.exc_counts))
        if trace:
            out["trace"] = obj.trace
        return out
    if best is None or not np.isfinite(best_v):
        not_run = {"enabled": True, "status": "not run", "reason": "all starts failed"}
        stages = {"switches": on, **{STAGE_RECORDS[k]: (dict(not_run) if on[k] else {"enabled": False})
                                     for k in STAGES}}
        return tail(dict(base, status="all starts failed", theta=dict(obj.seed_theta), z_hat=None,
                         loglik=float("nan"), loglik_program=None, loglik_scipy=float("nan"), ci={}, verdicts={},
                         profiles={}, walked={}, grid={}, stages=stages, self_consistency=None,
                         archive_points=len(obj.archive()), archive_best=None))
    theta = dict(fr.fixed)
    theta.update(zip(free_names, np.exp(best)))
    z_hat = fr.full(dict(zip(fl, best)))
    ll = -best_v
    thr = _edge_threshold(levels)
    per_side = max(24, (int(_N_PROFILE) - 1) // 2 + 3)
    st = S.StageState()

    def profile_stage(theta, ll, library=None, z_hat=None):
        return _joint_profiles(obj, fr, fl, theta, ll, levels, thr, per_side, on, st, library, z_hat=z_hat)

    stage = profile_stage(theta, ll, z_hat=z_hat)
    records = {"switches": on}
    if on["refit"]:
        theta, ll, z_hat, stage, records["refit"] = S.refit(obj, fr, theta, ll, z_hat, stage, profile_stage, fg, fv,
                                                            bounds, thr, dict(_NM_MLE))
    if on["recentre"]:
        z_new, records["recentre"] = S.recentre(obj, fr, z_hat, fg, fv, bounds)
        if records["recentre"]["moved"]:
            z_hat = z_new
            theta = S.theta_of(fr, z_hat)
            ll = records["recentre"]["ll_after"]
    if config.ll_source == "memo":
        ll_report, ll_program = S.ll_at(obj, z_hat)
    else:
        ll_report, ll_program = ll, ("scipy" if not records.get("recentre", {}).get("moved") else "recentre")
    sc = S.extents(obj, fr, ll_report, thr)
    best_row = S.best_row(fr, *S.archive_matrix(obj, fr.n))
    archive_best = None if best_row is None else dict(z=[float(x) for x in best_row[1]], ll=best_row[2],
                                                       program=best_row[3], row=best_row[0])
    if on["recentre"]:
        records["recentre"]["gap_after"] = float(sc["gap_nats"])
    if on["inner_polish"]:
        records["inner_polish"] = dict(enabled=True, n_solves=int(st.n_inner_polish),
                                       n_improved=int(st.n_inner_polish_improved))
    if on["bisect"]:
        records["bracket_bisect"] = dict(enabled=True, dex=S._BISECT_DEX, max_per_side=S._BISECT_MAX, thr=thr,
                                         n_nodes=int(st.n_bisect), n_solves=int(st.n_bisect_solves),
                                         params=dict(stage["bisect"]))
    for k in STAGES:
        records.setdefault(STAGE_RECORDS[k], {"enabled": False})
    return tail(dict(base, status="ok", theta={p: float(theta[p]) for p in fr.names},
                     z_hat=[float(x) for x in z_hat], loglik=ll_report, loglik_program=ll_program,
                     loglik_scipy=float(-best_v), thr=thr, ci=stage["ci"], verdicts=stage["verdicts"],
                     profiles=stage["profiles"], walked=stage["walked"], grid=stage["grid"], stages=records,
                     self_consistency=sc, archive_points=int(sc["n_points"]), archive_best=archive_best))
