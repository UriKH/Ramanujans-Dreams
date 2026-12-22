"""
Analysis stage: samples trajectories in every shard, records their Tier-1 attributes and keeps/ranks the shards
(:class:`AnalyzerModV1`, exported lazily on first access).
"""
from dreamer._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "AnalyzerModV1": ".analyzers.serial_scan.analyzer_mod:AnalyzerModV1",
})
