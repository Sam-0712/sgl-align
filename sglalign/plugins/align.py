"""Monotone global alignment stage."""

from __future__ import annotations

from typing import Any

from sglalign.contracts import ArtifactKind, PluginSpec


class AlignPlugin:
    """Needleman-Wunsch over the segmented sequences."""

    def __init__(self, metric: str = "hybrid", linear: bool | None = None,
                 **overrides: Any) -> None:
        self.metric = metric
        self.linear = linear
        self.overrides = overrides
        self.spec = PluginSpec(
            name="align",
            requires=frozenset({ArtifactKind.SEGMENTS}),
            produces=frozenset({ArtifactKind.ALIGNMENT}),
        )

    def run(self, ctx, art, doc) -> None:
        segments = art.require(ArtifactKind.SEGMENTS)
        cfg = ctx.cfg()
        if self.overrides:
            cfg = cfg.with_(**self.overrides)
        art.alignment = ctx.engine.align(
            segments.source, segments.target,
            metric=self.metric, linear=self.linear, config=cfg)


__all__ = ["AlignPlugin"]
