"""Change Magnitude Index facade over the measure plugin."""

from __future__ import annotations

from sglalign.plugins.measure import build_para_sent_map, compute_cmi, merged_cmi

__all__ = ["compute_cmi", "merged_cmi", "build_para_sent_map"]
