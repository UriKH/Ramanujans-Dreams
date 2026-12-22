"""
Search methods: the per-shard algorithms the searcher modules run (annealing, SPSA, gradient
ascent, small-angle, genetic, hedgehog scan) and their shared flatland helpers.
"""
from dreamer._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "GeneticSearchMethod": "dreamer.search.methods.genetic:GeneticSearchMethod",
})
