"""δ claims of a comparison (spec 007 FR-016, FR-017, FR-018; research R7).

An effect's interval is a profile of δ_p = log m_p, with θ_C maximised (joint) or fixed and the set's other effects
maximised, read by `profile_ci` at the claims' threshold, 3.8415 (D14, as profile_engine). Its verdict maps to IV's
shapes through jax2 1.0.1's `VERDICT_TO_SHAPE` (imported, not edited): closed, upper_bound, lower_bound or none. An end
the profile does not cross inside the box is reported as the box edge, a bound, never a value. Each claim is printed
beside the data-ignoring null, the δ box ln [0.05, 20] (±2.9957; ITP's), and names the model it was profiled in.

Which intervals run (clarify Q3): by default the selected change set's effects, profiled in that set's model; any
single on request, profiled in its own single-effect model; none when no change is detected. A single's interval in
its own model is the one the null cell's R-C calibrates (0 ∈ CI ⇔ Λ_{p|∅} ≤ 3.8415); a pair's intervals, and any
finite window, are "experimental".

"β negligible in control" (FR-017, narrowed at the plan): J's rule needs combination claims, which 007 does not have
(Dk), so the trigger is fit-level: the control-alone β̂_C at its lower box edge.
"""
from __future__ import annotations

import math

from sraging.compare import decide as _D
from sraging.compat.jax2_101.claims import VERDICT_TO_SHAPE

THRESHOLD = 3.8415                                       # profile_ci's chi2_1(0.95) (D14), as profile_engine
M_BOX = (0.05, 20.0)
DELTA_BOX = (math.log(M_BOX[0]), math.log(M_BOX[1]))     # +-2.9957
EXPERIMENTAL = "experimental"
COVERAGE_KEYS = ("n_C", "n_arm", "window", "delta", "time_unit")


def effect_claim(direction, profiled_in, delta_hat, pr: dict, *, label, note=None, box=M_BOX) -> dict:
    """One δ claim from `profile_ci`'s output `pr` over m (its ci_lo/ci_hi are in m, nan where not crossed)."""
    shape = VERDICT_TO_SHAPE[pr["verdict"]]

    def end(x):
        return math.log(x) if (x is not None and math.isfinite(x) and x > 0) else None
    lo, hi = end(pr.get("ci_lo")), end(pr.get("ci_hi"))
    if shape in ("upper_bound", "none"):
        lo = None
    if shape in ("lower_bound", "none"):
        hi = None
    return {"direction": direction, "profiled_in": profiled_in, "delta_hat": float(delta_hat),
            "m_hat": float(math.exp(delta_hat)), "shape": shape, "verdict": pr["verdict"], "lo": lo, "hi": hi,
            "lo_edge": "value" if lo is not None else "box", "hi_edge": "value" if hi is not None else "box",
            "null_box": [math.log(box[0]), math.log(box[1])], "threshold": THRESHOLD, "label": label, "note": note}


def contains_zero(claim) -> bool:
    """Whether δ = 0 (m = 1) lies inside the claim: an end at the box edge is open on that side."""
    lo = claim["lo"] if claim["lo"] is not None else -math.inf
    hi = claim["hi"] if claim["hi"] is not None else math.inf
    return lo <= 0.0 <= hi


def design_matches(design: dict, null_design: dict | None) -> bool:
    """A comparison's design is the null cell's when n_C, n_arm, the window, δ and the time unit are equal."""
    if not null_design:
        return False
    return all(_same(design.get(k), null_design.get(k)) for k in COVERAGE_KEYS)


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isinf(a) and math.isinf(b) and (a > 0) == (b > 0))
    return a == b


def coverage_label(design: dict, null_design: dict | None) -> str:
    """"coverage measured at: <design, δ = 0>" when the design is the null cell's, else "experimental" (FR-018)."""
    if not design_matches(design, null_design):
        return EXPERIMENTAL
    w = null_design["window"]
    return (f"coverage measured at: control {null_design.get('control', '?')}, n_C {null_design['n_C']}, n_arm "
            f"{null_design['n_arm']}, window [{w[0]:g}, {w[1]:g}), delta {null_design['delta']:g} "
            f"{null_design['time_unit']}, δ = 0")


def claim_label(design: dict, profiled_in: str, null_design: dict | None) -> str:
    """A pair's or the ceiling's interval, or any finite window, is experimental; a single's carries the coverage
    label."""
    if profiled_in in ("ceiling",) or "+" in profiled_in:
        return EXPERIMENTAL
    w = design.get("window") or [0.0, math.inf]
    if not (isinstance(w[1], float) and math.isinf(w[1])):
        return EXPERIMENTAL
    return coverage_label(design, null_design)


def beta_negligible_note(*, beta_C_hat, beta_floor, delta_hi, rel_tol=1e-6) -> str | None:
    """The fit-level β-negligible line: the control-alone β̂_C at its lower box edge; the cap is the treated β at δ_β's
    upper end (the box edge when the claim has no upper end)."""
    if beta_C_hat > beta_floor * (1.0 + rel_tol):
        return None
    hi = DELTA_BOX[1] if delta_hi is None else delta_hi
    cap = beta_C_hat * math.exp(hi)
    return (f"β negligible in control (β̂_C at its floor {beta_floor:g}, the trigger used until combination profiles "
            f"exist); treated β ≤ {cap:g}")


def intervals_to_run(decision, intervals="selected", directions=_D.DIRECTIONS) -> list[tuple[str, str]]:
    """(direction, model to profile it in): the selected set's effects in its model by default, named singles in their
    own models on request, none for "none" or when no change was detected."""
    if intervals == "none":
        return []
    if intervals == "selected":
        if decision.verdict != "change":
            return []
        model = _D.name(frozenset(decision.selected), tuple(directions))
        return [(p, model) for p in decision.selected]
    bad = [p for p in intervals if p not in _D.DIRECTIONS]
    if bad:
        raise ValueError(f"intervals on {bad}: the directions are {_D.DIRECTIONS}")
    return [(p, p) for p in intervals]
