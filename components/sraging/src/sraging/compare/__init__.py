"""sraging.compare: one treated arm against its own control under the SR model (spec 007; layer above sraging.inference).

`from sraging.compare import compare`. It is not re-exported from `sraging/__init__`, which belongs to spec 001's claims
closure (C4), and no closure file imports this package.

The package stays light at import: `compare` loads `sraging.compare.effects` (the design's refusals, its maps and the
arm's segments) when called, and the other modules (decide, claims, result, registry, engine) are imported by name.
"""
from __future__ import annotations


def compare(control, arm, *more_arms, window, **options):
    """Compare one treated arm with its own control (contracts/python-api.md): `window` = (t0, t1), t1 None for an open
    window and (0, None) for chronic; options `mode` ("joint" | "fixed"), `intervals` ("selected" | "none" | a list of
    directions), `comparator` ("compare_engine@1.0.0"), `directions` (the family's; all five by default, A left out
    when t0 = 0). See sraging.compare.effects for every refusal."""
    from sraging.compare.effects import compare as _compare
    return _compare(control, arm, *more_arms, window=window, **options)


__all__ = ["compare"]
