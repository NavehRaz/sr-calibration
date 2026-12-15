"""The report's figures (spec 008 FR-004, FR-007; contracts/report.md §2 and the comparison's §6; research R5).

- **A fit:** figure 1, the KM with its band and the FP survival curve at both κ ends (`sraging.plots.overlay`);
  figure 2, the binned hazard on a log axis with the model hazard at both κ ends. Without `kappa_ends` both show the
  data alone (the content carries the "κ ends not available" marker).
- **A comparison:** figure 1, both cohorts' KMs with their bands and the control's unsegmented model curve under the
  decision's model. The arm's windowed curve is not drawn (De; FR-019): the figure says so.

`arrays(prep)` computes what each figure plots (numpy and the FP curves; no matplotlib), and `digest` gives each
figure's `arrays_sha256` by the plots' `data_sha256` pattern (`plots.style.sha`), so verify recomputes them without
drawing. `draw(prep, arrays)` needs the `plots` extra and returns PNG bytes, drawn from those same arrays (figure 1 of a
fit by `plots.overlay`, whose own arrays must hash the same). Lab style (`plots.style.lab_style`). Never refits.
"""
from __future__ import annotations

import io

import numpy as np

from sraging.plots.cohort import _unit_label, binned_hazard, km_steps
from sraging.plots.style import DPI, LEGEND, sha
from sraging.report.content import control_model, hazard_bins, hazard_edges, kappa_ends
from sraging.survival import km

GRID = 200                     # ages per model curve, as plots.overlay draws them (0 to the last age)


def _km_arrays(cohort, prefix):
    k = km(cohort)
    x, y = km_steps(k)
    _, lo = km_steps(k, k.S_lo)
    _, hi = km_steps(k, k.S_hi)
    return k, {prefix: (x, y), f"{prefix}_lo": (x, lo), f"{prefix}_hi": (x, hi)}


def fit_arrays(prep) -> dict:
    """{"figure1": {name: (x, y)}, "figure2": {...}} of a fit, in plots.overlay's order for figure 1."""
    from sraging.plots.overlay import GRID as OVERLAY_GRID
    from sraging.plots.overlay import _params
    fit, cohort = prep.result, prep.cohorts[0]
    k, f1 = _km_arrays(cohort, "km")
    mid, h, _, _ = binned_hazard(cohort, hazard_edges(cohort.ages, cohort.events, hazard_bins(cohort.n_deaths)))
    f2 = {"hazard": (mid, h)}
    ends = kappa_ends(fit)
    if ends is not None:
        from sraging.population import population
        ages = np.linspace(0.0, float(max(k.last_age, np.max(cohort.ages))), OVERLAY_GRID)
        pops = {e: population(_params([float(v) for v in ends[f"theta_{e}"]], cohort.time_unit), ages)
                for e in ("lo", "hi")}
        for e in ("lo", "hi"):
            f1[f"fp_kappa_{e}"] = (ages, np.asarray(pops[e].S, float))
        for e in ("lo", "hi"):
            f2[f"hazard_kappa_{e}"] = (ages, np.asarray(pops[e].hazard, float))
    return {"figure1": f1, "figure2": f2}


def comparison_arrays(prep) -> dict:
    """{"figure1": {...}}: both KMs with their bands and the control's model curve (its θ_C, unsegmented)."""
    from sraging.params import SRParams
    ctl, arm = prep.cohorts
    kc, f = _km_arrays(ctl, "km_control")
    ka, fa = _km_arrays(arm, "km_arm")
    f.update(fa)
    _, th = control_model(prep.result)
    if th is not None:
        from sraging.population import population
        top = float(max(kc.last_age, ka.last_age, np.max(ctl.ages), np.max(arm.ages)))
        ages = np.linspace(0.0, top, GRID)
        params = SRParams(eta=th["eta"], beta=th["beta"], epsilon=th["epsilon"], kappa=th["kappa"],
                          time_unit=prep.time_unit)
        f["model_control"] = (ages, np.asarray(population(params, ages).S, float))
    return {"figure1": f}


def arrays(prep) -> dict:
    return fit_arrays(prep) if prep.kind == "fit" else comparison_arrays(prep)


def _sha(arrs: dict) -> str:
    return sha(*[v for xy in arrs.values() for v in xy])


def digest(all_arrays: dict) -> dict:
    """The numbers file's "figures": {figure: {arrays_sha256, n_arrays}} (n_arrays counts the plotted (x, y) pairs)."""
    return {name: {"arrays_sha256": _sha(a), "n_arrays": len(a)} for name, a in all_arrays.items()}


# ============================================================================================ drawing (plots extra)
def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, metadata={"Software": None})
    return buf.getvalue()


def _end_label(ends, e):
    label = f"κ = {ends[f'kappa_{e}']:.4g}"
    return label + " (box-limited)" if ends.get(f"box_limited_{e}") else label


def _km_on(a, arrs, prefix, color, label):
    x, y = arrs[prefix]
    _, lo = arrs[f"{prefix}_lo"]
    _, hi = arrs[f"{prefix}_hi"]
    a.fill_between(x, lo, hi, step="post", alpha=0.22, color=color, linewidth=0)
    a.step(x, y, where="post", color=color, linewidth=2.0, label=label)


def _figure1_fit(prep, arrs):
    from sraging.plots.style import axes, finish, lab_style
    fit, cohort = prep.result, prep.cohorts[0]
    if kappa_ends(fit) is not None:
        from sraging.plots.overlay import overlay
        from sraging.result import FitResult
        fig, data = overlay(FitResult.from_dict(fit), cohort)
        drawn = {k: (v["x"], v["y"]) for k, v in data["arrays"].items()}
        if list(drawn) != list(arrs) or _sha(drawn) != _sha(arrs):
            raise RuntimeError("report: plots.overlay drew other arrays than figure 1 records")
        return _png(fig)
    with lab_style():
        fig, (a,) = axes(figsize=(7.2, 6.0))
        _km_on(a, arrs, "km", "C0", f"KM (n = {cohort.n}) with its 95 % band")
        a.set_ylim(-0.02, 1.02)
        finish(a, xlabel=_unit_label(cohort.time_unit), ylabel="survival")
        fig.legend(*a.get_legend_handles_labels(), fontsize=LEGEND, frameon=False, loc="outside lower center")
        return _png(fig)


def _figure2_fit(prep, arrs):
    from sraging.plots.style import axes, finish, lab_style
    fit, cohort = prep.result, prep.cohorts[0]
    ends = kappa_ends(fit)
    mid, h = arrs["hazard"]
    pos = h > 0
    unit = cohort.time_unit
    with lab_style():
        fig, (a,) = axes(figsize=(7.2, 6.2))
        a.plot(mid[pos], h[pos], "o", color="C0", markersize=7, label="binned hazard (data)")
        tops = [float(np.max(h[pos]))] if pos.any() else [1.0]
        if ends is not None:
            for i, e in enumerate(("lo", "hi")):
                x, y = arrs[f"hazard_kappa_{e}"]
                ok = (x > 0) & (y > 0) & np.isfinite(y)
                a.plot(x[ok], y[ok], color=f"C{i + 1}", linewidth=2.0, linestyle="-" if e == "lo" else "--",
                       label=f"model, {_end_label(ends, e)}")
                if ok.any():
                    tops.append(float(np.max(y[ok])))
        finish(a, xlabel=_unit_label(unit), ylabel=f"hazard ({unit}⁻¹)" if unit != "input units" else "hazard",
               log_y=bool(pos.any()))
        if pos.any():                    # the data set the scale: model hazards near age zero are many decades lower
            a.set_ylim(float(np.min(h[pos])) / 5.0, max(tops) * 2.0)
        fig.legend(*a.get_legend_handles_labels(), fontsize=LEGEND, frameon=False, loc="outside lower center")
        return _png(fig)


def _figure1_cmp(prep, arrs):
    from sraging.plots.style import axes, finish, lab_style
    ctl, arm = prep.cohorts
    r = prep.result
    model, _ = control_model(r)
    t0 = float(((r.get("design") or {}).get("window") or [0.0])[0])
    with lab_style():
        fig, (a,) = axes(figsize=(7.6, 6.6))
        _km_on(a, arrs, "km_control", "C0", f"control KM (n = {ctl.n})")
        _km_on(a, arrs, "km_arm", "C1", f"arm KM (n = {arm.n})")
        if "model_control" in arrs:
            x, y = arrs["model_control"]
            a.plot(x, y, color="C2", linewidth=2.2, linestyle="--", label=f"control model ({model}, θ_C)")
        a.axvline(t0, color="0.4", linestyle=":", linewidth=1.6, label="window start")
        a.set_ylim(-0.02, 1.02)
        finish(a, xlabel=_unit_label(prep.time_unit), ylabel="survival")
        fig.legend(*a.get_legend_handles_labels(), fontsize=LEGEND, frameon=False, loc="outside lower center",
                   ncols=2, title="the arm's windowed model curve is not drawn", title_fontsize=LEGEND)
        return _png(fig)


def draw(prep, all_arrays: dict) -> dict:
    """{figure: PNG bytes}, drawn from `all_arrays` (needs the plots extra)."""
    if prep.kind == "fit":
        return {"figure1": _figure1_fit(prep, all_arrays["figure1"]),
                "figure2": _figure2_fit(prep, all_arrays["figure2"])}
    return {"figure1": _figure1_cmp(prep, all_arrays["figure1"])}
