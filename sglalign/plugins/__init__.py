"""Pipeline stages and preset pipelines."""

from __future__ import annotations

from sglalign.contracts import Artifacts, CompareConfig
from sglalign.kernel import CompareEngine
from sglalign.pipeline import Document, Pipeline, RunContext

from sglalign.plugins.align import AlignPlugin
from sglalign.plugins.measure import MeasurePlugin
from sglalign.plugins.reorder import ReorderPlugin
from sglalign.plugins.render import SentenceRenderPlugin, WordRenderPlugin
from sglalign.plugins.segment import (
    SentenceSegmentPlugin, WordSegmentPlugin, default_word_segmenter,
)


def sentence_pipeline(*, anchor_th: float | None = None,
                      with_measure: bool = False) -> Pipeline:
    """segment.sentence -> align -> render.sentence."""
    plugins = [SentenceSegmentPlugin(), AlignPlugin()]
    overrides = {} if anchor_th is None else {"anchor_th": anchor_th}
    plugins.append(SentenceRenderPlugin(**overrides))
    if with_measure:
        plugins.append(MeasurePlugin())
    return Pipeline(plugins, name="sentence")


def reorder_pipeline(*, with_measure: bool = False) -> Pipeline:
    """segment.sentence -> reorder -> render.sentence."""
    plugins = [SentenceSegmentPlugin(), ReorderPlugin(), SentenceRenderPlugin()]
    if with_measure:
        plugins.append(MeasurePlugin())
    return Pipeline(plugins, name="reorder")


def word_pipeline(*, detect_moves: bool = False, move_mode: str = "exact",
                  mm_th: float = 0.5, with_measure: bool = False) -> Pipeline:
    """segment.word -> align -> render.word."""
    plugins = [WordSegmentPlugin(), AlignPlugin(linear=False, mm_th=mm_th),
               WordRenderPlugin(detect_moves=detect_moves, move_mode=move_mode)]
    if with_measure:
        plugins.append(MeasurePlugin())
    return Pipeline(plugins, name="word")


def run(pipeline: Pipeline, source: str, target: str, *,
        engine: CompareEngine | None = None,
        config: CompareConfig | None = None,
        mode: str = "sentence",
        segmenter=None) -> Artifacts:
    """Build a run context and execute the pipeline."""
    engine = engine or CompareEngine(config=config)
    ctx = RunContext(engine=engine, config=config or engine.config,
                     segmenter=segmenter)
    return pipeline.run(Document(source, target, mode), ctx)


__all__ = [
    "AlignPlugin", "MeasurePlugin", "ReorderPlugin",
    "SentenceRenderPlugin", "WordRenderPlugin",
    "SentenceSegmentPlugin", "WordSegmentPlugin", "default_word_segmenter",
    "sentence_pipeline", "reorder_pipeline", "word_pipeline", "run",
    "Document", "Pipeline", "RunContext",
]
