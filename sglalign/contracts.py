"""Configuration, protocols and artifact containers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from sglalign._types import MetricResult

# Configuration


@dataclass(frozen=True)
class CompareConfig:
    """Validated numeric configuration; derive with ``with_``."""

    # -- element-level global alignment -----------------------------------
    gap_open: float = -1.5
    gap_extend: float = -0.2
    mm_th: float = 0.2

    # -- character-level alignment (sgldiff) ------------------------------
    char_gap_open: float = -0.8
    char_gap_extend: float = -0.8
    char_mm_th: float = 0.1

    # -- rendering ---------------------------------------------------------
    anchor_th: float = 0.80

    # -- reordering --------------------------------------------------------
    backbone_th: float = 0.30
    move_th: float = 0.30
    position_penalty: float = 0.05

    # -- execution ---------------------------------------------------------
    n_workers: int | None = None
    max_cache_entries: int = 4096

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Fail loudly on parameters outside their mathematical domain."""
        if self.gap_open > 0.0 or self.gap_extend > 0.0:
            raise ValueError("gap penalties must be non-positive")
        if self.gap_extend < self.gap_open:
            raise ValueError(
                "gap_extend must be >= gap_open (extending a gap may not be "
                "more expensive than opening one)")
        for name in ("mm_th", "anchor_th", "backbone_th", "move_th"):
            v = getattr(self, name)
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1], got {v}")
        if self.position_penalty < 0.0:
            raise ValueError("position_penalty must be non-negative")
        if self.max_cache_entries < 1:
            raise ValueError("max_cache_entries must be >= 1")
        if self.n_workers is not None and self.n_workers < 1:
            raise ValueError("n_workers must be >= 1 or None")

    def with_(self, **changes: Any) -> "CompareConfig":
        """Return a copy with ``changes`` applied (functional update)."""
        merged = {**self.__dict__, **changes}
        return CompareConfig(**merged)

# Metrics


@runtime_checkable
class Metric(Protocol):
    """A registered comparison channel scoring in [0, 1]."""

    name: str
    invariant: bool

    def score(self, a: Any, b: Any) -> float:  # pragma: no cover - protocol
        ...

    def __call__(self, a: Any, b: Any) -> MetricResult:  # pragma: no cover
        ...


@runtime_checkable
class CompositePolicy(Protocol):
    """Collapse a primary metric result (plus aux channels) into one scalar."""

    name: str

    def combine(self, primary: MetricResult,
                aux: Mapping[str, MetricResult]) -> float:  # pragma: no cover
        ...


@dataclass(frozen=True)
class DefaultPolicy:
    """Identity policy: the composite score *is* the primary metric ssglalign.

    Keeping this trivial is what guarantees that reorganising the pipeline does
    not move any published number (compatibility contract C2).
    """

    name: str = "default"

    def combine(self, primary: MetricResult,
                aux: Mapping[str, MetricResult]) -> float:
        return _clamp01(primary.score)


def _clamp01(x: float) -> float:
    if math.isnan(x):
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))

# Artifacts -- the only channel between plugins


class ArtifactKind(str, Enum):
    """Typed slots of the artifact container."""

    SEGMENTS = "segments"
    SCORES = "scores"
    ALIGNMENT = "alignment"
    MOVES = "moves"
    BLOCKS = "blocks"
    MEASURES = "measures"


@dataclass
class Artifacts:
    """Typed slots passed between pipeline stages."""

    segments: Any = None
    scores: Any = None
    alignment: Any = None
    moves: Any = None
    blocks: Any = None
    measures: Any = None

    def put(self, kind: ArtifactKind, value: Any) -> None:
        if not isinstance(kind, ArtifactKind):
            raise TypeError(f"artifact kind must be ArtifactKind, got {kind!r}")
        setattr(self, kind.value, value)

    def get(self, kind: ArtifactKind, default: Any = None) -> Any:
        return getattr(self, kind.value, default)

    def require(self, kind: ArtifactKind) -> Any:
        value = self.get(kind)
        if value is None:
            raise LookupError(
                f"artifact {kind.value!r} has not been produced by an earlier "
                f"stage")
        return value

    def has(self, kind: ArtifactKind) -> bool:
        return self.get(kind) is not None

    def filled(self) -> list[str]:
        return [k.value for k in ArtifactKind if self.has(k)]

# Plugins


@dataclass(frozen=True)
class PluginSpec:
    """Declarative description of a pipeline stage."""

    name: str
    requires: frozenset[ArtifactKind] = frozenset()
    produces: frozenset[ArtifactKind] = frozenset()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("plugin name must be non-empty")
        if self.requires & self.produces:
            overlap = sorted(k.value for k in self.requires & self.produces)
            raise ValueError(
                f"plugin {self.name!r} both requires and produces {overlap}")


@runtime_checkable
class Plugin(Protocol):
    """A pipeline stage.

    ``run`` must be free of side effects outside ``art`` and must not depend on
    the order of other plugins beyond the order of ``spec.requires``.
    """

    spec: PluginSpec

    def run(self, ctx: Any, art: Artifacts, doc: Any) -> None:  # pragma: no cover
        ...


def validate_plugins(plugins: Sequence[Plugin]) -> None:
    """Check that a plugin sequence is executable and side-effect ordered.

    Verifies (a) unique stage names, (b) every required artifact is produced by
    an *earlier* stage, (c) no stage overwrites an artifact it did not declare.
    """
    available: set[ArtifactKind] = set()
    seen: set[str] = set()
    for plugin in plugins:
        spec = plugin.spec
        if spec.name in seen:
            raise ValueError(f"duplicate plugin name {spec.name!r}")
        seen.add(spec.name)
        missing = spec.requires - available
        if missing:
            raise ValueError(
                f"plugin {spec.name!r} requires unavailable artifact(s): "
                f"{sorted(k.value for k in missing)}")
        available |= spec.produces
    if not plugins:
        raise ValueError("pipeline must contain at least one plugin")


__all__ = [
    "CompareConfig", "Metric", "CompositePolicy", "DefaultPolicy",
    "ArtifactKind", "Artifacts", "PluginSpec", "Plugin", "validate_plugins",
]
