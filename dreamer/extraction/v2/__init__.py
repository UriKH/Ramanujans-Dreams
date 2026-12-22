"""
v2 shard extraction module.

Strategy-pattern reimplementation of the shard-finding stage that
replaces the brute-force lattice scan in
:mod:`dreamer.extraction.utils.initial_points`.  See
``context/shard_extraction/SHARD_EXTRACTION_PLAN.md`` for the motivating design.

:class:`dreamer.extraction.extractor.ShardExtractor` routes here through
:class:`ExtractionManager` when ``extraction.STRATEGY`` is ``"auto"``,
``"exact"`` or ``"heuristic"``; ``"legacy"`` keeps the lattice scan.
"""

from .base import BaseExtractor, ShardMapping, SignEncoding
from .lrs_extractor import LrslibExtractor
from .manager import ExtractionManager, Strategy
from .ray_extractor import RayShootingExtractor
from .symmetry import (
    BlockSortSymmetry,
    SymmetryStrategy,
    symmetry_for_cmf,
    verify_symmetry_groups,
)

__all__ = [
    "BaseExtractor",
    "BlockSortSymmetry",
    "ExtractionManager",
    "LrslibExtractor",
    "RayShootingExtractor",
    "ShardMapping",
    "SignEncoding",
    "Strategy",
    "SymmetryStrategy",
    "symmetry_for_cmf",
    "verify_symmetry_groups",
]
