"""The scope texts a comparison is printed with (spec 008 FR-007, FR-011; spec 007's close C2a; README "The
'experimental' label").

Shared by `sraging compare` and the comparison report, so the two say the same thing. Outside the claims closure.
"""
from __future__ import annotations

#: the first line of `sraging compare` and the report's comparison header (FR-011; close7 [G-e])
EXPERIMENTAL_LINE = "experimental: the comparison's statistics are measured at one design only (spec 007)"
#: printed beside any "measured" label (close7 C2a: the match rule's scope, stated)
COVERAGE_SCOPE = ("measured only for a joint comparison whose n_C, n_arm, window, δ and time unit equal the null "
                  "cell's (a male-control ITP design, spec 007); every other comparison is experimental")


def is_measured(label: str) -> bool:
    """A coverage or calibration label that claims a measurement ("coverage measured at: …", "measured at …")."""
    return isinstance(label, str) and label.lstrip().startswith(("coverage measured at", "measured at"))


def scoped(label: str) -> str:
    """The label with its scope text when it claims a measurement (C2a), else the label alone."""
    return f"{label} ({COVERAGE_SCOPE})" if is_measured(label) else label
