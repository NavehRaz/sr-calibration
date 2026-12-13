"""The decision procedure of a comparison (spec 007 FR-011, FR-014; research R6; sec15_interventions.tex).

The family is 17 models for a windowed comparison (D8, ratified by Naveh 2026-11-26): the null (θ shared), the 5
singles and the 10 pairs of {η, β, ε, κ, A}, and the ceiling (all 5 effects). A chronic comparison (t0 = 0) leaves A
out, since there A is η's direction (A windowed only, Da): 12 models over {η, β, ε, κ} and the omnibus against χ²₄.
Every function takes the family's `directions` (default all five). The procedure:

1. **The omnibus first:** Λ = 2(ℓ̂_ceiling − ℓ̂_null) against χ² with df = the number of directions, at α. If it does not reject, the answer is "no change
   detected" and nothing is selected.
2. **Closed testing:** a model S is rejected when some superset T in the family has 2(ℓ̂_T − ℓ̂_S) above the χ² point at
   1 − α with df = |T| − |S|.
3. **The answer:** the smallest size among the models not rejected; its best model is selected, and its equivalence
   group is every non-rejected model of that size within `margin` nats of the best (2 nats: the preprint's condition 4
   and ITP D21's "within 2 nats"; C7). Akaike weights and Vuong tests are not computed (C1).

The omnibus p is asymptotic and carries its calibration source (FR-014): where its size was measured, or "not measured
at this design". The χ² points come from scipy and are recorded.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations

from scipy.stats import chi2

DIRECTIONS = ("eta", "beta", "epsilon", "kappa", "A")
ALPHA = 0.05
MARGIN_NATS = 2.0
NOT_MEASURED = "not measured at this design"


def family(directions=DIRECTIONS) -> list[frozenset]:
    """The models, in order: the null, the singles, the pairs, the ceiling (17 for five directions, 12 for four)."""
    out = ([frozenset()] + [frozenset({p}) for p in directions]
           + [frozenset(c) for c in combinations(directions, 2)] + [frozenset(directions)])
    seen, uniq = set(), []
    for S in out:
        if S not in seen:
            seen.add(S)
            uniq.append(S)
    return uniq


def name(S, directions=DIRECTIONS) -> str:
    """"null", "ceiling" (every direction of the family, when there are at least three), or the directions in canonical
    order joined by "+" ("beta+A")."""
    S = frozenset(S)
    if not S:
        return "null"
    if S == frozenset(directions) and len(directions) >= 3:
        return "ceiling"
    return "+".join(p for p in DIRECTIONS if p in S)


def from_name(s: str, directions=DIRECTIONS) -> frozenset:
    if s == "null":
        return frozenset()
    if s == "ceiling":
        return frozenset(directions)
    parts = frozenset(s.split("+"))
    unknown = parts - set(DIRECTIONS)
    if unknown:
        raise ValueError(f"unknown direction(s) {sorted(unknown)} in model name {s!r}; directions are {DIRECTIONS}")
    return parts


def ordered(S) -> tuple:
    return tuple(p for p in DIRECTIONS if p in S)


def quantiles(alpha=ALPHA, k_max=len(DIRECTIONS)) -> dict[int, float]:
    """The χ² points at 1 − α for df 1..k_max (scipy), recorded in every decision."""
    return {k: float(chi2.ppf(1.0 - alpha, k)) for k in range(1, k_max + 1)}


def rejects(ll_big: float, ll_small: float, df: int, alpha=ALPHA) -> bool:
    return 2.0 * (ll_big - ll_small) > chi2.ppf(1.0 - alpha, df)


@dataclass(frozen=True)
class Decision:
    omnibus: dict
    verdict: str
    selected: tuple
    equivalence_group: list
    rejected: dict
    alpha: float = ALPHA
    margin_nats: float = MARGIN_NATS
    quantiles: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["selected"] = list(self.selected)
        out["quantiles"] = {str(k): v for k, v in self.quantiles.items()}
        return out


def decide(ll: dict, *, directions=DIRECTIONS, alpha=ALPHA, margin=MARGIN_NATS,
           calibration_source=NOT_MEASURED) -> Decision:
    """The decision from {model (frozenset of directions): ℓ̂}. Every model of the family must be present."""
    directions = tuple(directions)
    fam = family(directions)

    def nm(S):
        return name(S, directions)
    missing = [nm(S) for S in fam if S not in ll]
    if missing:
        raise ValueError(f"the decision needs every model of the family; missing: {', '.join(missing)}")
    null, ceil = frozenset(), frozenset(directions)
    k = len(directions)
    lam = 2.0 * (ll[ceil] - ll[null])
    omnibus = {"Lambda": lam, "df": k, "p": float(chi2.sf(lam, k)), "calibration_source": calibration_source}
    q = quantiles(alpha, k)
    rejected = {}
    for S in fam:
        best = None
        for T in fam:
            if T > S:
                df = len(T) - len(S)
                L_ = 2.0 * (ll[T] - ll[S])
                if L_ > q[df] and (best is None or L_ > best["Lambda"]):
                    best = {"by": nm(T), "Lambda": L_, "df": df, "critical": q[df]}
        if best is not None:
            rejected[nm(S)] = best
    if omnibus["p"] >= alpha:
        return Decision(omnibus, "no change detected", (), ["null"], rejected, alpha, margin, q)
    alive = [S for S in fam if nm(S) not in rejected and S != null]
    size = min(len(S) for S in alive)
    size_k = sorted((S for S in alive if len(S) == size), key=lambda S: (-ll[S], fam.index(S)))
    top = ll[size_k[0]]
    group = [nm(S) for S in size_k if top - ll[S] <= margin]
    return Decision(omnibus, "change", ordered(size_k[0]), group, rejected, alpha, margin, q)
