"""K1 and K4's fitted part (spec 007 User Story 3 as corrected at T029, Naveh 2026-11-26; tasks T028-T030).

Control A = sraging-gen-1 K01_P00, n 1,000 (006b's ids cohort A); treated = A with every individual repeated (n 2,000).
- **Chronic effects (η, β, ε, κ): exact answers.** ℓ_A(θ) + 2ℓ_A(θ·m) is maximised at θ = θ̂_A and m = 1 together, so
  |δ̂| ≤ 1e-4 and Λ = 0 (within 2e-6). On J's grid the doubled cohort is not an exact numerical duplicate (its grid's L
  differs: ℓ_A2 = 2ℓ_A + 5.7e-3 nats at θ̂_A; K1's first run), so the ℓ identity is read on the actual meshes: ℓ̂_null ≥
  ℓ_C(θ̂_A) + ℓ_A2(θ̂_A) − 1e-6 and within 1e-3 per cohort-equivalent (006b's ids tolerance), the grid offset recorded
  (Naveh 2026-11-27, T031).
- **Windowed effects (all five; [t0, ∞) and [t0, t1)): the same objective's own optimum.** A windowed effect gives the
  treated cohort a parameter the control lacks, so δ̂ is the windowed refit of A's own data, not 0. The joint δ̂ must be
  the argmax of an independent profile of the same objective on 9 grid points centred on it (spacing 0.01 in δ, the
  inner θ maximised from warm starts), and ℓ̂ must be at or above the grid's maximum less 1e-3 nats.
- **Intervals:** δ_ε (chronic; δ_β is flat here, β̂_A being negligible) and δ_A ([t0, ∞)) walked by the walker
  against a brute-force 21-point profile concentrated at each finite end; ends within max(0.01, 5 % of the
  half-width) in δ. The plant: the brute force read at half the threshold must fail on every interval with a finite
  end. A tied argmax passes on a flat windowed profile.
- **Where:** five WEXAC elements (`gate_007.py element k1`: the three window kinds and the two intervals); the verdict
  is assembled on the Mac (Naveh 2026-11-27: re-run on WEXAC).
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DELTA_TOL = 1e-4
LL_TOL = 1e-6
LAMBDA_TOL = 2e-6
GRID_H = 0.01
GRID_HALF = 4                                           # 9 points
GRID_LL_TOL = 1e-3
BRUTE_N = 21
END_TOL_ABS = 0.01
BOX_LO, BOX_HI = math.log(0.05) - 1e-12, math.log(20.0) + 1e-12   # the edge itself is in
END_TOL_REL = 0.05


# ---------------------------------------------------------------------------------------------------- the checks
LL_TOL_PER_COHORT = 1e-3                                # 006b's ids tolerance, per cohort-equivalent
N_EQUIV = 3                                             # the duplicated pair: A plus A twice


def check_chronic(*, delta_hat, ll_null, ll_ref, lam) -> dict:
    """ll_ref = l_C(theta_A-hat) + l_A2(theta_A-hat) on the actual meshes: the joint maximum is at least that (search)
    and within LL_TOL_PER_COHORT per cohort-equivalent of it (the arm's own grid moves its optimum a little)."""
    gap = ll_null - ll_ref
    d = {"delta_abs": abs(delta_hat), "ll_gap_nats": gap, "lambda": lam,
         "ll_tolerance_nats": LL_TOL_PER_COHORT * N_EQUIV}
    d["pass"] = bool(d["delta_abs"] <= DELTA_TOL and abs(lam) <= LAMBDA_TOL and gap >= -LL_TOL
                     and gap <= LL_TOL_PER_COHORT * N_EQUIV)
    return d


def check_grid(delta_hat, ll_hat, rows, *, h=GRID_H, tol=GRID_LL_TOL) -> dict:
    """rows: [(δ, ℓ̂ with δ fixed)]. The joint δ̂ within h of the grid's argmax, and ℓ̂ not beaten by more than tol."""
    vs = np.array([v for v, _ in rows], float)
    ll = np.array([l for _, l in rows], float)
    ok = np.isfinite(ll)
    k = int(np.argmax(np.where(ok, ll, -np.inf)))
    gain = float(np.max(ll[ok]) - ll_hat) if ok.any() else float("inf")
    d = {"argmax_delta": float(vs[k]), "argmax_offset": float(vs[k] - delta_hat), "max_gain_nats": gain,
         "n_finite": int(ok.sum())}
    near = int(np.argmin(np.abs(vs - delta_hat)))
    tied = bool(ok[near] and ll[near] >= np.max(ll[ok]) - tol)        # a flat profile: every point an argmax
    d["tied_argmax"] = tied
    d["pass"] = bool(ok.all() and gain <= tol and (abs(d["argmax_offset"]) <= h * (1 + 1e-9) or tied))
    return d


def compare_intervals(walk, brute) -> dict:
    """Walked against brute-force ends (in δ): NaN where not crossed, which must match; else within
    max(END_TOL_ABS, END_TOL_REL x the half-width)."""
    lo_w, hi_w = walk
    lo_b, hi_b = brute
    fin = [x for x in (lo_w, hi_w) if math.isfinite(x)]
    half = (max(fin) - min(fin)) / 2 if len(fin) == 2 else 0.0
    tol = max(END_TOL_ABS, END_TOL_REL * half)
    out, ok = {"tolerance": tol}, True
    for side, a, b in (("lo", lo_w, lo_b), ("hi", hi_w, hi_b)):
        if math.isfinite(a) != math.isfinite(b):
            ok = False
            out[side] = {"walk": a, "brute": b, "diff": None}
            continue
        diff = abs(a - b) if math.isfinite(a) else 0.0
        out[side] = {"walk": a, "brute": b, "diff": diff}
        ok = ok and diff <= tol
    out["pass"] = bool(ok)
    return out


def grid_in_box(delta_hat, h=GRID_H, half=GRID_HALF) -> np.ndarray:
    """The 9-point grid centred on δ̂, kept inside the effect's box: an effect at its edge gets a one-sided grid whose
    argmax is the edge (the mini dev run met a windowed δ_κ at m = 0.05)."""
    vs = delta_hat + h * np.arange(-half, half + 1)
    return vs[(vs >= BOX_LO) & (vs <= BOX_HI)]


BRUTE_HALF = 0.2                                       # each finite end's window, +-0.2 in delta


def brute_grid(walk_ci, delta_hat, n=BRUTE_N) -> np.ndarray:
    """n points concentrated at the walked interval's finite ends (each end's window +-0.2 in delta, plus delta-hat so the
    profile's maximum is on the grid); K1's first run spread 21 points over 3.5 in delta, coarser than the tolerance.
    A flat walk (no finite end) gets n points over the box."""
    ends = [x for x in walk_ci if x is not None and math.isfinite(x)]
    if not ends:
        return np.linspace(BOX_LO + 1e-6, BOX_HI - 1e-6, n)
    k = (n - 1) // len(ends)
    pts = [delta_hat]
    for e in ends:
        pts += list(np.linspace(e - BRUTE_HALF, e + BRUTE_HALF, k))
    v = np.unique(np.clip(np.array(pts, float), BOX_LO + 1e-9, BOX_HI - 1e-9))
    return v


# ------------------------------------------------------------------------------------------------------- the run
#: 006b's ids cohort A (tools/acceptance_006b.py IDS_SPECS["A"]), copied so a WEXAC node needs no 006b tooling
IDS_A = dict(name="ids-A-K01_P00-n1000-s20261117", rho_eta=2.2434680350647502, rho_beta=0.22189823414589713,
             rho_eps=0.001995262314968879, kappa=0.1, n=1000, L_phys=100.0, seed=20261117, delta=1.0, censor_frac=0.0)
ITEMS = ("chronic", "open", "finite", "iv_epsilon_chronic", "iv_A_open")


def cohorts():
    """(A, A doubled, A's record): sraging-gen-1's draw of 006b's ids cohort A, every individual of A repeated."""
    import hashlib
    from sraging import Cohort
    from sraging import generator as GEN
    spec = GEN.CohortSpec(**IDS_A)
    g = GEN.materialize(spec)
    ages, ev = np.asarray(g.death_times, float), np.asarray(g.events, int)
    rec = {"spec": dict(IDS_A), "generator_version": GEN.GENERATOR_VERSION, "n": int(ages.size),
           "sha256_ages_events": hashlib.sha256(ages.tobytes() + ev.astype(np.int64).tobytes()).hexdigest()}
    a = Cohort.from_arrays(ages, ev, delta=1.0, name=spec.name)
    a2 = Cohort.from_arrays(np.repeat(ages, 2), np.repeat(ev, 2), delta=1.0, name=f"{spec.name}-x2")
    return a, a2, rec


def _fixed_effect_map(d, p, value):
    pm = d.map((p,))
    m = min(max(math.exp(value), 0.05), 20.0)               # exp(log 0.05) can round one ulp below the box
    coords = tuple(dataclasses.replace(c, role="fixed", value=float(m)) if c.name == f"delta_{p}" else c
                   for c in pm.coords)
    return dataclasses.replace(pm, coords=coords)


def _profile_at(d, cfg, p, values, theta_z, shared):
    """ℓ̂ with δ_p fixed at each value, θ_C maximised from warm starts (each from the previous point's θ)."""
    from sraging.inference import walker as W
    from sraging.inference.objective import JointObjective
    rows, z_prev = [], dict(theta_z)
    for v in values:
        pm = _fixed_effect_map(d, p, v)
        obj = JointObjective(pm, numerics=cfg.numerics, grid=cfg.grid, exceptions=cfg.exceptions, objectives=shared)
        out = W.joint_mle_stage(pm, cfg, z0={k: z_prev[k] for k in ("eta", "beta", "epsilon", "kappa")}, obj=obj)
        rows.append((float(v), float(out["loglik"]) if out["status"] == "ok" else float("nan")))
        if out["status"] == "ok":
            z_prev = out["z"]
    return rows


def _setup(kind, cfg):
    from sraging.compare.effects import design
    from sraging.inference import walker as W
    from sraging.inference.coords import ParameterMap
    from sraging.inference.objective import JointObjective
    a, a2, rec = cohorts()
    ages = np.asarray(a.ages, float)
    t0, t1 = float(np.floor(np.percentile(ages, 25))), float(np.floor(np.percentile(ages, 75)))
    windows = {"chronic": (0.0, None), "open": (t0, None), "finite": (t0, t1)}
    ca = W.mle_stage(ParameterMap.identity(a), cfg)
    d = design(a, a2, window=windows[kind])
    jo = JointObjective(d.map(d.directions), numerics=cfg.numerics, grid=cfg.grid, exceptions=cfg.exceptions)
    shared = {"control": jo.objectives[0], "arm": jo.objectives[1]}
    return d, shared, dict(ca["theta"]), rec, t0, t1


def run_item(item, cfg=None) -> dict:
    """One K1 element: a window kind ("chronic", "open", "finite": the family's null and singles, and each case's check)
    or an interval ("iv_epsilon_chronic", "iv_A_open": the walk, the brute force, the plant)."""
    from sraging.compare import family as F
    from sraging.compare import run as RUN
    from sraging.compare.engine import J_MINUS_WIDEN
    from sraging.compat.v033.fp_gof import profile_ci
    cfg = cfg or J_MINUS_WIDEN
    c0 = time.process_time()
    if item in ("chronic", "open", "finite"):
        d, shared, theta_a, rec, t0, t1 = _setup(item, cfg)
        models = [frozenset()] + [frozenset({p}) for p in d.directions]
        fam = F.fit_family(d, cfg, models=models, shared=shared, control_alone={"theta": theta_a})
        z_a = np.log([theta_a[q] for q in ("eta", "beta", "epsilon", "kappa")])
        l_c = -float(shared["control"].nll(z_a))
        l_t = -float(shared["arm"].nll(np.concatenate([z_a, np.zeros(5)])))
        out = {"item": item, "t0": t0, "t1": t1, "theta_A": theta_a, "cohort": rec, "ll_ref": l_c + l_t,
               "grid_offset_nats": l_t - 2.0 * l_c, "null_loglik": fam["models"]["null"]["loglik"], "cases": {}}
        for p in d.directions:
            r = fam["models"][p]
            dh = float(r["z"][f"delta_{p}"])
            case = {"direction": p, "delta_hat": dh, "loglik": r["loglik"], "Lambda": r["Lambda"],
                    "rt_violation": r["rt_violation"]}
            if item == "chronic":
                case["check"] = check_chronic(delta_hat=dh, ll_null=out["null_loglik"], ll_ref=out["ll_ref"],
                                              lam=r["Lambda"])
            else:
                rows = _profile_at(d, cfg, p, grid_in_box(dh), r["z"], shared)
                case["grid"] = rows
                case["check"] = check_grid(dh, r["loglik"], rows)
            out["cases"][f"{p}@{item}"] = case
    elif item in ("iv_epsilon_chronic", "iv_A_open"):
        p, kind = ("epsilon", "chronic") if item == "iv_epsilon_chronic" else ("A", "open")
        d, shared, theta_a, rec, t0, t1 = _setup(kind, cfg)
        fam = F.fit_family(d, cfg, models=[frozenset(), frozenset({p})], shared=shared,
                           control_alone={"theta": theta_a})
        r = fam["models"][p]
        pe = RUN.profile_effect(d, cfg, p, p)
        pr = pe["pr"]
        walk = tuple(math.log(x) if (x is not None and math.isfinite(x) and x > 0) else math.nan
                     for x in (pr.get("ci_lo"), pr.get("ci_hi")))
        rows = _profile_at(d, cfg, p, brute_grid(walk, float(r["z"][f"delta_{p}"])), r["z"], shared)
        prof = [{"value": math.exp(v), "loglik": l} for v, l in rows]
        bp = profile_ci(prof)
        brute = tuple(math.log(x) if math.isfinite(x) else math.nan for x in (bp["ci_lo"], bp["ci_hi"]))
        planted = profile_ci([{"value": q["value"], "loglik": 2.0 * q["loglik"]} for q in prof])
        half = tuple(math.log(x) if math.isfinite(x) else math.nan for x in (planted["ci_lo"], planted["ci_hi"]))
        out = {"item": item, "direction": p, "window": kind, "delta_hat": float(r["z"][f"delta_{p}"]),
               "walk": list(walk), "walk_verdict": pr.get("verdict"), "brute": list(brute),
               "brute_verdict": bp["verdict"], "rows": rows, "compare": compare_intervals(walk, brute),
               "plant": compare_intervals(walk, half),
               "has_finite_end": any(math.isfinite(x) for x in walk)}
    else:
        raise ValueError(f"K1's items are {ITEMS}, got {item!r}")
    out["cpu_s"] = time.process_time() - c0
    return out


def known_verdict(rows: dict) -> dict:
    """K1's verdict from its five elements' rows: every case passes, both interval comparisons pass, and the plant
    fails on every interval with a finite end (at least one)."""
    missing = [i for i in ITEMS if i not in rows]
    if missing:
        return {"status": "incomplete", "missing": missing}
    cases = {k: c for i in ("chronic", "open", "finite") for k, c in rows[i]["cases"].items()}
    ivs = {i: rows[i] for i in ("iv_epsilon_chronic", "iv_A_open")}
    finite = [x for x in ivs.values() if x["has_finite_end"]]
    plant_failed = bool(finite) and all(not x["plant"]["pass"] for x in finite)
    ok = all(c["check"]["pass"] for c in cases.values()) and all(x["compare"]["pass"] for x in ivs.values())
    first = next((k for k, c in cases.items() if not c["check"]["pass"]), None) or next(
        (k for k, x in ivs.items() if not x["compare"]["pass"]), None)
    return {"status": "pass" if (ok and plant_failed) else "fail", "first_failing": first,
            "plant_failed_first": plant_failed, "n_cases": len(cases),
            "grid_offset_nats": rows["chronic"]["grid_offset_nats"],
            "cases": {k: c["check"] for k, c in cases.items()},
            "intervals": {k: {kk: x[kk] for kk in ("walk", "walk_verdict", "brute", "brute_verdict", "compare", "plant",
                                                 "cpu_s")} for k, x in ivs.items()}}
