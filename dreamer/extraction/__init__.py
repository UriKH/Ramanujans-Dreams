"""
Shard extraction stage: finds the hyperplanes of a CMF, its shards (sign regions of the hyperplane arrangement)
and samples trajectories inside them.
"""
from dreamer._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "ShardExtractorMod": ".extractor:ShardExtractorMod",
    "extractor": ".extractor",
})
