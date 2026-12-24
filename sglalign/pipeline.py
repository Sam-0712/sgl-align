"""Document, RunContext and the validated plugin runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sglalign.contracts import (
    Artifacts, CompareConfig, Plugin, PluginSpec, validate_plugins,
)
from sglalign.kernel import CompareEngine


@dataclass(frozen=True)
class Document:
    """Raw input pair.  ``mode`` selects the segmentation granularity."""

    source: str
    target: str
    mode: str = "sentence"

    def __post_init__(self) -> None:
        if self.mode not in ("sentence", "word"):
            raise ValueError(f"unknown mode {self.mode!r}")


@dataclass
class RunContext:
    """Everything a plugin may read: engine, config, optional segmenter."""

    engine: CompareEngine
    config: CompareConfig | None = None
    segmenter: Callable[[str], list[str]] | None = None

    def __post_init__(self) -> None:
        if self.config is None:
            self.config = self.engine.config

    def cfg(self) -> CompareConfig:
        assert self.config is not None
        return self.config


@dataclass
class Pipeline:
    """An executable, validated sequence of plugins."""

    plugins: list[Plugin]
    name: str = "pipeline"

    def __post_init__(self) -> None:
        validate_plugins(self.plugins)

    def specs(self) -> list[PluginSpec]:
        return [p.spec for p in self.plugins]

    def describe(self) -> list[dict[str, list[str]]]:
        return [
            {"name": s.name,
             "requires": sorted(k.value for k in s.requires),
             "produces": sorted(k.value for k in s.produces)}
            for s in self.specs()
        ]

    def run(self, doc: Document, ctx: RunContext) -> Artifacts:
        art = Artifacts()
        for plugin in self.plugins:
            plugin.run(ctx, art, doc)
        return art

    def __call__(self, doc: Document, ctx: RunContext) -> Artifacts:
        return self.run(doc, ctx)


__all__ = ["Document", "RunContext", "Pipeline"]
