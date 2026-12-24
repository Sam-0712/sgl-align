"""Structure-gated lexical similarity: kernel, metrics, plugins."""

from sglalign._types import (
    SimilarityResult, MetricResult, Segments, AlignedPair, AlignmentResult,
    ShuffleGroup, MoveEvent, MoveGroup, MovesResult,
    CharDiff, DiffBlock, RichDiffResult,
    WordDiffBlock, WordDiffResult, CMIResult,
)
from sglalign.contracts import (
    ArtifactKind, Artifacts, CompareConfig, CompositePolicy, DefaultPolicy,
    Metric, Plugin, PluginSpec, validate_plugins,
)
from sglalign.metrics import (
    BagMetric, CharEqMetric, FunctionMetric, HybridMetric, default_metrics,
)
from sglalign.kernel import CompareEngine, similarity_matrix
from sglalign.pipeline import Document, Pipeline, RunContext

from sglalign import (  # noqa: F401
    chardiff, contracts, kernel, metrics, pipeline, plugins,
    similarity, aligner, diff, segmentation, worddiff, magnitude,
)
from sglalign.similarity import hybrid_similarity, hybriddetail
from sglalign.aligner import Aligner
from sglalign.segmentation import splitsents, splitparas, countparas
from sglalign.magnitude import compute_cmi, merged_cmi, build_para_sent_map

__version__ = "6.0.0"

__all__ = [
    "chardiff", "contracts", "kernel", "metrics", "pipeline", "plugins",
    "similarity", "aligner", "diff", "segmentation", "worddiff", "magnitude",
    "SimilarityResult", "MetricResult", "Segments", "AlignedPair",
    "AlignmentResult", "ShuffleGroup", "MoveEvent", "MoveGroup",
    "MovesResult", "CharDiff", "DiffBlock", "RichDiffResult",
    "WordDiffBlock", "WordDiffResult", "CMIResult",
    "ArtifactKind", "Artifacts", "CompareConfig", "CompositePolicy",
    "DefaultPolicy", "Metric", "Plugin", "PluginSpec", "validate_plugins",
    "CompareEngine", "similarity_matrix",
    "HybridMetric", "BagMetric", "CharEqMetric", "FunctionMetric",
    "default_metrics",
    "Document", "Pipeline", "RunContext",
    "hybrid_similarity", "hybriddetail", "Aligner",
    "splitsents", "splitparas", "countparas",
    "compute_cmi", "merged_cmi", "build_para_sent_map",
    "__version__",
]
