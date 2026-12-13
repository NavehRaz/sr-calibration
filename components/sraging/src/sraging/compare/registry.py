"""The comparison registry (spec 007 FR-020, Do; research R10): comparators chosen by name (and version) here.

It lives outside spec 001's claims closure on purpose (Naveh's Do, 2026-11-26): registering a comparator in
`sraging.registry` would be a closure edit and a claims re-run. It follows that registry's rules: a name may carry
several versions, a bare name means its first registered version, and a different spec under a registered
name@version is refused. `compare_engine@1.0.0` is registered by `sraging.compare.engine` when imported.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

COMPARATOR_MODULES = ("sraging.compare.engine",)


@dataclass(frozen=True)
class ComparisonSpec:
    """name, version, the configuration's name, explicit read-only settings, and the comparison callable."""

    name: str
    version: str
    configuration: str
    settings: Mapping
    run: Callable

    def __post_init__(self):
        object.__setattr__(self, "settings", MappingProxyType(dict(self.settings)))


_REGISTRY: dict[str, dict[str, ComparisonSpec]] = {}
_CURRENT: dict[str, str] = {}


def register(spec: ComparisonSpec, *, current: bool = False) -> None:
    versions = _REGISTRY.setdefault(spec.name, {})
    if spec.version in versions and versions[spec.version] is not spec:
        raise ValueError(f"a different comparator is already registered as {spec.name}@{spec.version}")
    versions[spec.version] = spec
    if current or spec.name not in _CURRENT:
        _CURRENT[spec.name] = spec.version


def _ensure_loaded() -> None:
    import importlib
    for mod in COMPARATOR_MODULES:
        importlib.import_module(mod)


def get(name: str) -> ComparisonSpec:
    """The spec for "name" (its current version) or "name@version"."""
    _ensure_loaded()
    base, _, version = name.partition("@")
    if base not in _REGISTRY:
        raise KeyError(f"no comparator named {base!r}; registered: {sorted(_REGISTRY)}")
    version = version or _CURRENT[base]
    if version not in _REGISTRY[base]:
        raise KeyError(f"{base!r} has no version {version!r}; registered: {sorted(_REGISTRY[base])}")
    return _REGISTRY[base][version]


def names() -> list[str]:
    _ensure_loaded()
    return sorted(f"{n}@{v}" for n, vs in _REGISTRY.items() for v in vs)
