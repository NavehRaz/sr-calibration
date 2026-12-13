"""Fixed mode of a comparison, on request only (spec 007 FR-012; research R8; clarify Q4).

Fixed mode holds θ_C at the control-alone fit and fits the arm's effects alone, as downstream projects did. At ITP's
design its intervals are about √(1 + n_arm/n_C) too narrow and its null inflated (gate M2), so it never stands alone:
X forbids resting a conclusion on β̂_C or κ̂_C, so every fixed result comes with the control's κ-end sensitivity: the
arm's models refitted at θ_C from both κ ends, the lowest- and highest-κ nodes of a walk of κ on the control within
1.92 nats of its best (profile_v033's rule, `kappa_ends_v033`). It carries a METHOD label naming the narrowing at the
comparison's n ratio.

The κ walk runs on an identity-shaped map with κ claimed and η, β, ε nuisance: the identity path honours roles (006b
T044), so only κ is walked.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from sraging.calibrators import profile_engine as _PE
from sraging.calibrators import profile_v033 as _PV
from sraging.compare import decide as D
from sraging.compare import family as F
from sraging.inference import walker as W
from sraging.inference.coords import KAPPA_MAX, SR_NAMES, Coordinate, ParameterMap, box_for
from sraging.inference.objective import JointObjective

END_KEYS = ("kappa_lo", "kappa_hi", "theta_lo", "theta_hi")


def kappa_walk_map(cohort) -> ParameterMap:
    """The control's map for its κ walk: the identity shape, κ claimed, η, β, ε nuisance."""
    base = ParameterMap.identity(cohort)
    box = box_for(KAPPA_MAX)
    coords = tuple(Coordinate(p, "log", box[p], "claimed" if p == "kappa" else "nuisance") for p in SR_NAMES)
    return dataclasses.replace(base, coords=coords)


def kappa_ends(control, config, *, kappa_max=300.0) -> dict:
    """θ at both κ ends of the control (FR-012): {kappa_lo, kappa_hi, theta_lo, theta_hi (by name), box_limited_lo,
    box_limited_hi, definition}."""
    res = W.fit(kappa_walk_map(control), config, kappa_max=kappa_max)
    if res.get("status") != "ok":
        raise RuntimeError(f"the control's κ walk failed ({res.get('status')}): fixed mode needs its κ ends (FR-012)")
    ends = _PV.kappa_ends_v033(_PE.kappa_walk(res), _PE.BOX)
    if ends is None:
        raise RuntimeError("the control's κ walk gave no nodes: fixed mode needs its κ ends (FR-012)")
    out = dict(ends)
    out["theta_lo"] = dict(zip(W.V033_ORDER, ends["theta_lo"]))
    out["theta_hi"] = dict(zip(W.V033_ORDER, ends["theta_hi"]))
    return out


def method_label(n_arm: int, n_c: int) -> dict:
    x = math.sqrt(1.0 + n_arm / n_c)
    return {"kind": "METHOD", "factor": x,
            "text": (f"fixed mode holds θ_C at the control-alone fit: its intervals are about √(1 + n_arm/n_C) = {x:.3f}× "
                     f"too narrow and its null inflated (chronic, equal-information approximation; seed gate M2)")}


def fit_fixed(design, config, *, theta_hat: dict, kappa_ends: dict | None, models=None, shared=None,
              make_objective=None, kappa_max=300.0) -> dict:
    """The arm's models at θ̂_C and at both κ ends (module docstring). Returns {runs {theta_C_hat, kappa_lo, kappa_hi}:
    fit_family's output, decisions {same keys}: the decision on each run (full family only), kappa_ends,
    method_label}."""
    if not kappa_ends or any(k not in kappa_ends for k in END_KEYS):
        raise ValueError("no fixed-mode result without its κ-end sensitivity (FR-012, constitution X): pass the "
                         "control's kappa_ends")
    d = dataclasses.replace(design, mode="fixed")
    if shared is None:
        pm = d.map(D.ordered(frozenset(d.directions)), theta_C=theta_hat)
        jo = JointObjective(pm, numerics=config.numerics, grid=config.grid, exceptions=config.exceptions)
        shared = {"control": jo.objectives[0], "arm": jo.objectives[1]}
    thetas = {"theta_C_hat": dict(theta_hat), "kappa_lo": dict(kappa_ends["theta_lo"]),
              "kappa_hi": dict(kappa_ends["theta_hi"])}
    runs, decisions = {}, {}
    for k, th in thetas.items():
        runs[k] = F.fit_family(d, config, models=models, theta_C=th, shared=shared, make_objective=make_objective,
                               control_alone={"theta": th}, kappa_max=kappa_max)
        if models is None:
            ll = {D.from_name(n, d.directions): r["loglik"] for n, r in runs[k]["models"].items()}
            decisions[k] = D.decide(ll, directions=d.directions).to_dict()
    return {"runs": runs, "decisions": decisions, "kappa_ends": dict(kappa_ends),
            "method_label": method_label(int(np.asarray(design.arm.ages).size),
                                         int(np.asarray(design.control.ages).size))}
