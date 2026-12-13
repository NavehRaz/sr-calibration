"""jax2 1.0.1's stages and re-centring, as named switches on the walker (spec 006b T022; FR-007, FR-008; research R3,
R4, R5).

Each function is jax2 1.0.1's ("E" = `compat/jax2_101/estimator.py`, "JC" = `compat/jax2_101/claims.py`), copied and
generalised over the walker's named coordinates (`walker._Frame`): the parameter index is a coordinate's position in z,
the nuisance set `fidx` is every free coordinate but the walked one, and a full z is `fr.base` with the pinned and
nuisance entries written in (fixed coordinates at their values; E's `obj.zfull`). The SR-indexed parts go by name and
are inert when the coordinate is absent or fixed: the eta ladder on "eta"; the kappa corners on "kappa" and "beta",
keeping beta/(1+kappa) (`walker._kappa_corner_starts`). On a joint map they go by role, by the SR name each coordinate
feeds (`walker.JOINT_ROLE_RULE`): the ladder on each free coordinate feeding an "eta" row; and every node solve runs
on the walked coordinate's block (`walker.JOINT_BLOCK_RULE`, inside `walker._profile_ll_at`; the re-fit passes the new
MLE's z to the profile stage, the ladder holds the other blocks at its start node's z). Cut by C1: `_kfix_map_seed`,
`_removal_on_starts`, the hazard starts, the shadow chains and h's `_step0`.

The walker calls each stage only when its switch is on (research R3's table), at its hook:
- `inner_polish`: at the end of each side of `_polish_edges` -> `inner_polish` (E:1374-1415);
- `bisect`: after the post-polish `_repair` -> `bisect_brackets`, `cross_polish` (E:1418-1543);
- `refit`: after every coordinate's profile -> `refit` (the loop, E:2644-2687), `basin_refit` (E:1619-1707);
- `recentre` (new): after the re-fit, before the extents -> `recentre`;
- `widen`: the claims mapping, over the final archive -> `extents` (always; E:2215-2306), `widen` (JC:217-308).

Off means not called: no solve, no state, no counter (the walker's own counters are v0.3.3's; the stage counters live
on `StageState`). `extents` and `claims_profile` make no likelihood call and run in every configuration.

The re-fit's library (BASIN-FIX v2, E:1221-1251) exists only after an accepted re-fit, so the edge polish's library
starts (`library_starts`) run only with `refit` on.

Re-centring (FR-008; research R3, R4): when the archive's best in-box row beats the value at theta-hat's exact z by
more than RECENTRE_NATS, theta-hat moves to that row's exact z bytes (never exp/log of theta), then one bounded
L-BFGS-B with the MLE's options runs from it, kept only if the value at its result's exact z is higher. Both moves are
recorded. The profiles are not redone: `profile_ci`'s intervals do not change, and the widening, which runs after, reads
the final archive.

Thresholds (D14): the bisection and inner polish read the fit's `chi2.ppf(0.95, 1)` (the walker's `_edge_threshold`),
as jax2 does, not `profile_ci`'s 3.8415; the re-fit's tolerance is half of it, 1.9207 nats.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize

from sraging.compat.jax2_101 import claims as _JC
from sraging.compat.jax2_101 import estimator as _JE
from sraging.inference import walker as _W     # the walker's primitives, read at call time (it imports this module)

# BASIN-FIX (E:324-328), verbatim
_REFIT_MAX = 3               # re-fits per cohort (each one redoes all profiles)
_REFIT_RESEED = True         # after a re-fit the seed's second-start role passes to the re-fitted MLE
_LADDER_DEX = 1.0            # eta ladder above the best node: rung spacing ...
_LADDER_RUNGS = 3            # ... and at most this many rungs (it stops at the first rung that does not climb)
_LIB_K = 3                   # v2: library starts per polished edge node, after a re-fit only (`library_starts`)

# BRACKET_BISECT (E:335-336), verbatim
_BISECT_DEX = 0.3            # a crossing bracket wider than this (dex) gets a midpoint node ...
_BISECT_MAX = 6              # ... at most this many per side

# E:316 and E:296 (= the walker's, v0.3.3's)
_POLISH_GAIN_TOL = 1e-3      # nats: smaller improvements are optimiser noise, not a stall
_DEV_STOP = 10.0             # the library keeps points within deviance 2 * _DEV_STOP of the MLE (E:1238)

#: re-centring's trigger: `sc_extents`' stale_nats (E:2215), "more than 0.01 nats" (FR-008)
RECENTRE_NATS = 0.01
#: `sc_extents`' in-box relative tolerance (E:2215), used to pick the archive's best in-box row as the extents do
RTOL_BOX = 1e-9
#: the widening's box-edge distance (JC SC_EDGE_DEX)
SC_EDGE_DEX = _JC.SC_EDGE_DEX
#: the claimed parameters of the claim mapping (JC `claim_kwargs`), by name
CLAIMED = ("eta", "beta", "epsilon", "kappa")
#: what a FitResult's provenance records of the stages
CONSTANTS = {"refit_max": _REFIT_MAX, "refit_reseed": _REFIT_RESEED, "ladder_dex": _LADDER_DEX,
             "ladder_rungs": _LADDER_RUNGS, "lib_k": _LIB_K, "bisect_dex": _BISECT_DEX, "bisect_max": _BISECT_MAX,
             "polish_gain_tol": _POLISH_GAIN_TOL, "recentre_nats": RECENTRE_NATS, "sc_edge_dex": SC_EDGE_DEX,
             "refit_tol": "chi2.ppf(0.95, 1) / 2", "bisect_thr": "chi2.ppf(0.95, 1) (D14)"}


class StageState:
    """The stages' counters (E's `obj.n_inner_polish`, ...), kept off the objective so v0.3.3's counters stay V's."""

    def __init__(self):
        self.n_inner_polish = 0           # inner-node solves (every start counts)
        self.n_inner_polish_improved = 0  # inner nodes raised
        self.n_bisect = 0                 # midpoint nodes added
        self.n_bisect_solves = 0          # their solves and the cross-polish's (every start counts)


# ---- helpers ------------------------------------------------------------------------------------------------------

def full_z(fr, i, value, fidx, zz) -> np.ndarray:
    """A node's full z in coordinate order (E's `obj.zfull`): z[i] = log(value), the nuisance as solved, each fixed
    coordinate at its value."""
    z = fr.base.copy()
    z[i] = math.log(float(value))
    z[list(fidx)] = np.asarray(zz, float)
    return z


def full_points(fr, pts_all) -> list:
    """E:1253-1276 (`_full_points`): [(ll, full z)] of every profile node that carries its nuisance z."""
    out = []
    for p, pts in pts_all.items():
        i = fr.index[p]
        fidx = [k for k in fr.free if k != i]
        for v, l_, zz in pts:
            if zz is None or not np.isfinite(l_):
                continue
            out.append((float(l_), full_z(fr, i, v, fidx, zz)))
    return out


def library_starts(library, i, fidx, value, ll_ref, k=None) -> list:
    """E:1221-1251 (`_library_starts`), verbatim: nuisance starts for a node of coordinate `i` at `value` from the
    library (every full-z point found so far, all profiles, all rounds), the `k` nearest in log value among those
    within deviance 2 * _DEV_STOP of the current MLE."""
    k = _LIB_K if k is None else k
    if not library:
        return []
    zi = math.log(float(value))
    library = [q for q in library if q[0] >= ll_ref - _DEV_STOP]
    order = sorted(range(len(library)), key=lambda j: (abs(library[j][1][i] - zi), -library[j][0]))
    out, seen = [], set()
    for j in order:
        zf = np.asarray(library[j][1], float)[fidx]
        key = zf.tobytes()
        if key in seen:
            continue
        seen.add(key)
        out.append(zf)
        if len(out) >= k:
            break
    return out


def theta_of(fr, z) -> dict:
    """theta by name from a full z: exp of the free coordinates (vectorised, as V's `np.exp(best)`), each fixed
    coordinate at its value exactly (E's `_theta_of`)."""
    ex = np.exp(np.asarray(z, float))
    return {p: (fr.fixed[p] if p in fr.fixed else ex[k]) for k, p in enumerate(fr.names)}


def ll_at(obj, z):
    """(loglik, program) at z's exact bytes: the value memo or one value call (research R3, "J configuration's ll");
    the value-and-gradient program only where the value path's box check refuses z (a point an ulp outside the box,
    which the bounded searches can return). Never scipy's `fun`."""
    v = obj.nll(np.asarray(z, float))
    if np.isfinite(v):
        return float(-v), "f"
    v, _ = obj.nll_grad(np.asarray(z, float))
    return (float(-v), "vg") if np.isfinite(v) else (float("nan"), "none")


def archive_matrix(obj, n):
    """(Z, LL, programs): the objective's archive (E's `_sc_archive` read, `CohortObjective.archive`) as arrays."""
    rows = obj.archive()
    if not rows:
        return np.empty((0, n)), np.empty(0), []
    Z = np.frombuffer(b"".join(r.z for r in rows), dtype=np.float64).reshape(-1, n).copy()
    return Z, np.asarray([r.ll for r in rows], float), [r.program for r in rows]


def best_row(fr, Z, LL, programs):
    """The archive's best in-box row as `sc_extents` picks it (E:2266-2272, 2276): finite ll, every coordinate inside
    its box within RTOL_BOX, the first maximum in archive order. (index, z, ll, program) or None."""
    if not LL.size:
        return None
    ok = np.isfinite(LL)
    TH = np.exp(Z)
    for k, p in enumerate(fr.names):
        lo, hi = fr.box[p]
        ok &= (TH[:, k] >= lo * (1.0 - RTOL_BOX)) & (TH[:, k] <= hi * (1.0 + RTOL_BOX))
    if not ok.any():
        return None
    jb = int(np.flatnonzero(ok)[np.argmax(LL[ok])])
    return jb, Z[jb].copy(), float(LL[jb]), programs[jb]


def _zlist(z):
    return None if z is None else [float(x) for x in np.asarray(z, float)]


# ---- inner polish (E:1374-1415) ---------------------------------------------------------------------------------

def inner_polish(obj, fr, st, theta, i, fidx, pts, ll_ref, thr, z_mle, z_seed, sgn, library):
    """E:1374-1415 (`_polish_inner`): re-solve the node just INSIDE this side's edge -- the last node whose deviance is
    below `thr` -- from the MLE's nuisance, the seed's, the edge node's solution, the inner node's kappa corners and,
    after a re-fit, the library. Kept if it gains more than _POLISH_GAIN_TOL; it can only raise the node."""
    pts.sort(key=lambda x: x[0])
    jmax = int(np.nanargmax([q[1] for q in pts]))
    order = list(range(jmax - 1, -1, -1)) if sgn < 0 else list(range(jmax + 1, len(pts)))
    j_out = next((j for j in order if 2.0 * (ll_ref - pts[j][1]) >= thr), None)
    if j_out is None:
        return
    k_pos = order.index(j_out)
    if k_pos == 0 or pts[order[k_pos - 1]][2] is None:
        return                                          # the inner bracket is the MLE row / has no nuisance
    j_in = order[k_pos - 1]
    starts = [z_mle] + ([z_seed] if z_seed is not None else [])
    if pts[j_out][2] is not None:
        starts.append(np.asarray(pts[j_out][2], float))
    starts += _W._kappa_corner_starts(fr, fidx, pts[j_in][2])
    if library is not None:
        starts += library_starts(library, i, fidx, pts[j_in][0], ll_ref)
    best_ll, best_z = pts[j_in][1], pts[j_in][2]
    for z0 in starts:
        st.n_inner_polish += 1
        llv, zz = _W._profile_ll_at(obj, fr, theta, i, pts[j_in][0], fidx, z0=z0, maxiter=600)
        if np.isfinite(llv) and llv > best_ll + _POLISH_GAIN_TOL:
            best_ll, best_z = float(llv), [float(x) for x in zz]
    if best_ll > pts[j_in][1] + _POLISH_GAIN_TOL:
        st.n_inner_polish_improved += 1
        pts[j_in][1], pts[j_in][2] = best_ll, best_z


# ---- bracket bisection (E:1418-1543) -----------------------------------------------------------------------------

def ci_brackets(pts, thr):
    """E:1418-1443 (`_ci_brackets`), verbatim: the two node pairs `profile_ci` interpolates its edges between, as
    indices into `pts` ({'lower': (j_in, j_out) | None, 'upper': ...}), with the deviance measured from the profile's
    own maximum against `thr`."""
    idx = [j for j in range(len(pts)) if np.isfinite(pts[j][1])]
    out = {"lower": None, "upper": None}
    if len(idx) < 3:
        return out
    v = np.array([pts[j][0] for j in idx], float)
    ll = np.array([pts[j][1] for j in idx], float)
    order = np.argsort(v)
    ll = ll[order]
    jj = [idx[k] for k in order]
    imax = int(np.argmax(ll))
    d = 2.0 * (ll[imax] - ll)
    acc = np.flatnonzero(d <= thr)
    iL, iR = (int(acc[0]), int(acc[-1])) if acc.size else (imax, imax)
    if iL > 0:
        out["lower"] = (jj[iL], jj[iL - 1])
    if iR < len(jj) - 1:
        out["upper"] = (jj[iR], jj[iR + 1])
    return out


def bracket_dex(pts, br):
    """E:1446-1450 (`_bracket_dex`): the width (dex) of a `ci_brackets` pair, None for no pair."""
    if br is None:
        return None
    return abs(math.log10(float(pts[br[1]][0]) / float(pts[br[0]][0])))


def cross_polish(obj, fr, st, theta, i, fidx, pts, br):
    """E:1453-1472 (`_cross_polish`): re-solve the bracket's two nodes each from the other's nuisance (outer first),
    keeping a value only when it is higher by more than _POLISH_GAIN_TOL. Returns the changes."""
    out = []
    j_in, j_out = br
    for ja, jb, role in ((j_out, j_in, "outer"), (j_in, j_out, "inner")):
        if pts[jb][2] is None:
            continue
        st.n_bisect_solves += 1
        llv, zz = _W._profile_ll_at(obj, fr, theta, i, pts[ja][0], fidx, z0=np.asarray(pts[jb][2], float),
                                    maxiter=600)
        if zz is not None and np.isfinite(llv) and llv > pts[ja][1] + _POLISH_GAIN_TOL:
            out.append(dict(role=role, value=float(pts[ja][0]), ll_before=float(pts[ja][1]), ll=float(llv)))
            pts[ja][1], pts[ja][2] = float(llv), [float(x) for x in zz]
    return out


def bisect_brackets(obj, fr, st, theta, i, fidx, pts, ll_ref, thr, z_mle, library):
    """E:1475-1543 (`_bisect_brackets`): while a crossing bracket of `profile_ci` is wider than _BISECT_DEX, solve a
    node at its geometric midpoint (the best of the two bracket nodes' nuisance, their mean, the MLE's, the seed's,
    the inner node's kappa corners and, after a re-fit, the library) and add it, at most _BISECT_MAX per side; then
    cross-polish the final bracket and resume if that moved it. `thr` is the fit's chi2.ppf, as jax2's (D14).
    Returns {lower, upper: {steps, polish, capped, width_dex_before, width_dex}}."""
    seed = obj.seed_theta
    z_seed = None if seed is None else np.log([max(seed[fr.names[k]], 1e-12) for k in fidx])
    rec = {}
    for side in ("lower", "upper"):
        steps, polish, capped, done = [], [], False, set()
        w0 = bracket_dex(pts, ci_brackets(pts, thr)[side])
        for _guard in range(4 * (_BISECT_MAX + 1)):
            br = ci_brackets(pts, thr)[side]
            w = bracket_dex(pts, br)
            if w is None or not w > _BISECT_DEX:
                if not steps or br is None:
                    break                            # never bisected: the walk's bracket and its polish stand
                key = (float(pts[br[0]][0]), float(pts[br[1]][0]))
                if key in done:
                    break
                done.add(key)
                ch = cross_polish(obj, fr, st, theta, i, fidx, pts, br)
                polish += ch
                if not ch:
                    break
                continue                             # a raised node can move the bracket: look again
            if len(steps) >= _BISECT_MAX:
                capped = True
                break
            j_in, j_out = br
            vm = math.exp(0.5 * (math.log(float(pts[j_in][0])) + math.log(float(pts[j_out][0]))))
            starts = [np.asarray(pts[j][2], float) for j in (j_in, j_out) if pts[j][2] is not None]
            if len(starts) == 2:
                starts.append(0.5 * (starts[0] + starts[1]))     # the secant start (inside the box: it is convex)
            starts.append(z_mle)
            if z_seed is not None:
                starts.append(z_seed)
            zc = pts[j_in][2] if pts[j_in][2] is not None else pts[j_out][2]
            starts += _W._kappa_corner_starts(fr, fidx, zc)
            if library is not None:
                starts += library_starts(library, i, fidx, vm, ll_ref)
            best_ll, best_z = float("-inf"), None
            for z0 in starts:
                st.n_bisect_solves += 1
                llv, zz = _W._profile_ll_at(obj, fr, theta, i, vm, fidx, z0=z0, maxiter=600)
                if zz is not None and np.isfinite(llv) and llv > best_ll:
                    best_ll, best_z = float(llv), [float(x) for x in zz]
            if best_z is None:
                steps.append(dict(value=float(vm), width_dex=w, failed=True))
                break
            pts.append([float(vm), best_ll, best_z])
            pts.sort(key=lambda x: x[0])
            st.n_bisect += 1
            steps.append(dict(value=float(vm), ll=best_ll, width_dex=w, n_starts=len(starts)))
        rec[side] = dict(steps=steps, polish=polish, capped=capped, width_dex_before=w0,
                         width_dex=bracket_dex(pts, ci_brackets(pts, thr)[side]))
    return rec


# ---- the re-fit (E:1619-1707, :2644-2687) ----------------------------------------------------------------------

def ladder_coordinates(fr) -> list:
    """The coordinates the eta ladder steps: "eta" by name on the identity map; on a joint map, by role, each free
    coordinate feeding some cohort's "eta" row -- except effect coordinates (spec 007 T018; research R5): the ladder's
    x10 rung is for theta's eta, and on delta_eta it would break the effect's +-3.0 box after one rung."""
    if fr.roles is None:
        e = fr.index.get("eta")
        return [e] if (e is not None and e in fr.free) else []
    coords = fr.roles.pmap.coords
    return [k for k in fr.roles.feeding("eta") if k in fr.free and coords[k].role != "effect"]


def basin_refit(obj, fr, pts_all, ll, fg, fv, bounds, nm_opts, tol):
    """E:1619-1707 (`_basin_refit`): a new MLE after a profile stage witnessed a node more than `tol` above `ll`.

    Starts, each run through the MLE stage's `_lbfgs` with its options over the free coordinates (`fg`, `fv`,
    `bounds`): the best node over all profiles (full z), the best node of every other profile above `ll + tol`, and the
    eta LADDER above the best node (eta x 10^(_LADDER_DEX k), k = 1.._LADDER_RUNGS, nuisance warm-chained rung to
    rung, stopping at the first rung that does not climb; inert without a free "eta"). A start runs only if it already
    beats `ll`; a result is never worse than its own start. Returns (nll, full z | None, info)."""
    nodes = []
    for p, pts in pts_all.items():
        i = fr.index[p]
        fidx = [k for k in fr.free if k != i]
        for v, l_, zz in pts:
            if zz is None or not np.isfinite(l_):
                continue
            nodes.append((float(l_), full_z(fr, i, v, fidx, zz), p))
    nodes.sort(key=lambda q: -q[0])
    starts, seen = [], set()

    def add(lab, z, l0):
        key = np.asarray(z, float).tobytes()
        if key not in seen and np.isfinite(l0) and l0 > ll:
            seen.add(key)
            starts.append((lab, np.asarray(z, float), float(l0)))

    info = dict(n_nodes=len(nodes), starts=[], ladder=[])
    if not nodes:
        return float("inf"), None, info
    add(f"node:{nodes[0][2]}", nodes[0][1], nodes[0][0])
    for p in fr.names:
        bp = next((q for q in nodes if q[2] == p), None)
        if bp is not None and bp[0] > ll + tol:
            add(f"node:{p}", bp[1], bp[0])
    for e in ladder_coordinates(fr):
        zb = nodes[0][1]
        thb = theta_of(fr, zb)
        fidx0 = [k for k in fr.free if k != e]
        chain, l_prev = zb[fidx0].copy(), nodes[0][0]
        for k in range(1, _LADDER_RUNGS + 1):
            val = math.exp(zb[e]) * 10.0 ** (_LADDER_DEX * k)
            if val >= fr.box[fr.names[e]][1] * 0.99:
                break
            if fr.roles is None:
                llv, zz = _W._profile_ll_at(obj, fr, thb, e, val, fidx0, z0=chain, maxiter=400)
            else:                                          # other blocks held at the start node's z (JOINT_BLOCK_RULE)
                llv, zz = _W._profile_ll_at(obj, fr, thb, e, val, fidx0, z0=chain, maxiter=400, hold=zb)
            rung = dict(k=k, eta=val, ll=float(llv))
            if fr.roles is not None:
                rung["coordinate"] = fr.names[e]
            info["ladder"].append(rung)
            if zz is None or not np.isfinite(llv) or llv <= l_prev:
                break
            add(f"ladder:{k}" if fr.roles is None else f"ladder:{fr.names[e]}:{k}", full_z(fr, e, val, fidx0, zz),
                llv)
            chain, l_prev = np.asarray(zz, float), float(llv)
    free = list(fr.free)
    best_v, best_z, best_lab = float("inf"), None, None
    for lab, z0, l0 in starts:
        try:
            v, zf, plat = _W._lbfgs(obj, fg, fv, z0[free], bounds, _W._LBFGS_MLE, nm_opts)
            z = fr.full(dict(zip(free, zf)))
        except Exception as ex:  # noqa: BLE001 - E:1693 (`_note_exc`)
            if obj.note_exception(ex):
                raise
            v, z, plat = float("inf"), z0, True
        if not (np.isfinite(v) and v <= -l0):
            v, z = -l0, z0                                   # never worse than its own start
        info["starts"].append(dict(label=lab, ll0=l0, ll=float(-v), plateau=bool(plat),
                                   theta={p: float(x) for p, x in theta_of(fr, z).items()}))
        if v < best_v:
            best_v, best_z, best_lab = float(v), np.asarray(z, float), lab
    info["chosen"] = best_lab
    return best_v, best_z, info


def refit(obj, fr, theta, ll, z_hat, stage, profile_stage, fg, fv, bounds, thr, nm_opts):
    """E:2644-2687: re-fit while a profile node beats the reported MLE by more than thr / 2 (at most _REFIT_MAX
    accepted rounds). Each accepted re-fit passes the seed's role to the new MLE (_REFIT_RESEED), keeps every node so
    far as the library, and redoes every profile from the new MLE. `stage` is the profile stage's output (its
    `grid_diag` and `pts_all` are read); `profile_stage(theta, ll, library)` redoes it.
    Returns (theta, ll, z_hat, stage, record), the record jax2's `basin_fix` (fired, n_refit, stop, tol, rounds, stock,
    ...)."""
    tol = 0.5 * thr
    c0, w0 = time.process_time(), time.perf_counter()
    stock = dict(theta={p: float(v) for p, v in theta.items()}, loglik=float(ll), ci=dict(stage["ci"]),
                 verdicts=dict(stage["verdicts"]), grid={p: dict(g) for p, g in stage["grid"].items()},
                 n_g=obj.n_g)
    rounds, stop = [], "no_signature"
    lib_hist = []
    while True:
        gains = {p: float(g.get("gain_nats", 0.0)) for p, g in stage["grid"].items() if g.get("recentred")}
        gmax = max(gains.values(), default=0.0)
        if not gmax > tol:
            stop = "no_signature" if not rounds else "converged"
            break
        if len(rounds) >= _REFIT_MAX:
            stop = "cap"
            break
        c_r, w_r, g_r = time.process_time(), time.perf_counter(), obj.n_g
        v_new, z_new, info = basin_refit(obj, fr, stage["pts_all"], ll, fg, fv, bounds, nm_opts, tol)
        info.update(round=len(rounds) + 1, ll_before=float(ll), trigger_gain=gmax,
                    trigger_param=max(gains, key=gains.get))
        info["refit_cpu_s"] = time.process_time() - c_r
        if not (z_new is not None and np.isfinite(v_new) and -v_new > ll + tol):
            info.update(accepted=False, cpu_s=time.process_time() - c_r, wall_s=time.perf_counter() - w_r,
                        n_g=obj.n_g - g_r)
            rounds.append(info)
            stop = "no_gain"
            break
        theta, ll, z_hat = theta_of(fr, z_new), float(-v_new), np.asarray(z_new, float)
        if _REFIT_RESEED:
            obj.seed_theta = dict(theta)
        lib_hist.extend(full_points(fr, stage["pts_all"]))
        lib_hist.extend((float(q["ll"]), np.log(np.array([q["theta"][p] for p in fr.names], float)))
                        for q in info["starts"])
        stage = profile_stage(theta, ll, library=list(lib_hist), z_hat=z_hat)
        info.update(accepted=True, ll_after=float(ll), theta_after={p: float(v) for p, v in theta.items()},
                    cpu_s=time.process_time() - c_r, wall_s=time.perf_counter() - w_r, n_g=obj.n_g - g_r)
        rounds.append(info)
    rec = dict(enabled=True, fired=bool(rounds), n_refit=sum(1 for r in rounds if r["accepted"]), stop=stop, tol=tol,
               rounds=rounds, stock=stock if rounds else None, reseed=bool(_REFIT_RESEED), ladder_dex=_LADDER_DEX,
               ladder_rungs=_LADDER_RUNGS, lib_k=_LIB_K, refit_max=_REFIT_MAX,
               cpu_s=time.process_time() - c0, wall_s=time.perf_counter() - w0)
    return theta, ll, z_hat, stage, rec


# ---- re-centring (new; FR-008) -------------------------------------------------------------------------------------

def recentre(obj, fr, z_hat, fg, fv, bounds):
    """FR-008: theta-hat to the archive's best in-box row when it beats the value at theta-hat's exact z by more than
    RECENTRE_NATS, then one bounded L-BFGS-B (the MLE's options) from its exact z over the free coordinates, kept
    only if the value at the result's exact z is higher than the value at the row's.

    Returns (z, record): z = theta-hat's new exact z (the row's bytes, or the polish's result), the record {enabled,
    threshold_nats, z_before, ll_before, gap_before, best {z, ll, program, row}, moved, polish {z, ll, gain, kept,
    nit, status, message, fun} | None, polish_gain, z_after, ll_after}. `gap_after` is set by the walker from the
    final extents."""
    n = len(fr.names)
    ll0, src0 = ll_at(obj, z_hat)
    Z, LL, prog = archive_matrix(obj, n)
    best = best_row(fr, Z, LL, prog)
    rec = dict(enabled=True, threshold_nats=RECENTRE_NATS, z_before=_zlist(z_hat), ll_before=ll0,
               ll_before_program=src0, gap_before=None, best=None, moved=False, polish=None, polish_gain=None,
               z_after=_zlist(z_hat), ll_after=ll0)
    if best is None:
        return np.asarray(z_hat, float), rec
    jb, zb, llb, pb = best
    gap = llb - ll0 if np.isfinite(ll0) else float("inf")
    rec.update(gap_before=float(gap), best=dict(z=_zlist(zb), ll=llb, program=pb, row=jb))
    if not gap > RECENTRE_NATS:
        return np.asarray(z_hat, float), rec
    rec["moved"] = True
    llb_f, srcb = ll_at(obj, zb)                       # the row's value on the value path, to compare like with like
    free = list(fr.free)
    lo_b, hi_b = [b[0] for b in bounds], [b[1] for b in bounds]
    pol = dict(start_ll=llb_f, start_program=srcb, z=None, ll=float("nan"), gain=float("nan"), kept=False,
               nit=None, status=None, message=None, fun=None)
    try:
        r = minimize(fg, np.clip(zb[free], lo_b, hi_b), jac=True, method="L-BFGS-B", bounds=bounds,
                     options=_W._LBFGS_MLE)
        zp = fr.full(dict(zip(free, np.asarray(r.x, float))))
        llp, srcp = ll_at(obj, zp)
        pol.update(z=_zlist(zp), ll=llp, ll_program=srcp, gain=float(llp - llb_f), nit=int(r.nit),
                   status=int(r.status), message=str(r.message), fun=float(r.fun))
    except Exception as ex:  # noqa: BLE001 - as the walker's sites: counted; re-raised under "raise"
        if obj.note_exception(ex):
            raise
        pol.update(message=f"{type(ex).__name__}: {str(ex)[:300]}")
        zp = None
    pol["kept"] = bool(zp is not None and np.isfinite(pol["gain"]) and pol["gain"] > 0.0)
    z_new = zp if pol["kept"] else zb
    rec.update(polish=pol, polish_gain=pol["gain"], z_after=_zlist(z_new),
               ll_after=pol["ll"] if pol["kept"] else llb_f)
    return np.asarray(z_new, float), rec


# ---- the archive's extents and the widening (E:2215-2306; JC:217-308) -----------------------------------------

def extents(obj, fr, ll_hat, thr):
    """The frozen `sc_extents` (E:2215-2306) with `store_z=True` over the objective's whole archive, the coordinates by
    name and the map's box: ll_best, the gap, its class, the best point and, per coordinate, the extents of the points
    within thr/2 of ll_best with their exact z. No likelihood call."""
    n = len(fr.names)
    Z, LL, _ = archive_matrix(obj, n)
    return _JE.sc_extents(Z, LL, list(fr.names), {p: tuple(fr.box[p]) for p in fr.names}, float(ll_hat), float(thr),
                          store_z=True)


def claims_profile(theta, ci, verdicts) -> list:
    """The per-parameter claims of the profile intervals: jax2 1.0.1's `claim_kwargs` (v0.3.3's mapping, verbatim),
    theta passed by name at the compat boundary."""
    return _JC.claim_kwargs([float(theta[p]) for p in CLAIMED], ci, verdicts)


def widen(claim_kw, sc, box):
    """JC:288-308 (`sc_widen_claims`, each claim through the frozen `sc_widen_claim`) over the final archive's extents
    `sc`: each claim becomes the union with [qmin, qmax]; an edge within SC_EDGE_DEX of the box opens; the point never
    moves. Returns (claims, block): block as JC's `final_claim_kwargs` (enabled, edge_dex, widening records,
    claims_profile, n_changed, n_shape_changes), without the extents (reported apart)."""
    new, recs = _JC.sc_widen_claims(claim_kw, sc, bounds={p: tuple(box[p]) for p in CLAIMED})
    block = dict(enabled=True, edge_dex=SC_EDGE_DEX, widening=recs, claims_profile=claim_kw,
                 n_changed=sum(1 for r in recs if r["changed"]),
                 n_shape_changes=sum(1 for r in recs if r["shape_after"] != r["shape_before"]))
    return new, block
