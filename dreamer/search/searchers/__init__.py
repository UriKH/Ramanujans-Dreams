"""
Searcher modules: pipeline stages that run one search method over every searchable and export the
results.
"""
from dreamer._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "GeneticSearchMod": "dreamer.search.searchers.genetic_mod:GeneticSearchMod",
})
