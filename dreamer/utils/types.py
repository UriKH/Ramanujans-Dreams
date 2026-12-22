"""
Shared data types.
"""
import sympy as sp
from typing import List, Tuple, Optional
from ramanujantools.cmf import CMF
from ramanujantools import Position
from dataclasses import dataclass


@dataclass(frozen=True)
class CMFData:
    """
    A loaded CMF with everything the pipeline needs to extract and walk it (produced by the formatters / loaders).

    :ivar cmf: The ramanujantools CMF.
    :ivar shift: Offset of the CMF's variables (the shifted lattice the shards live in).
    :ivar selected_points: Optional user-given start points.
    :ivar only_selected: When True, extraction uses only ``selected_points`` (raises if none) instead of
        enumerating every shard.
    :ivar use_inv_t: Per-CMF walk type: True = type 1, False = type 2, None = follow ``search.DEFAULT_USES_INV_T``
        at walk time (see :mod:`dreamer.utils.walk_type`).
    :ivar cmf_name: Name used in ids and export file names.
    :ivar selected_trajectories: Optional trajectories paired 1:1 with ``selected_points``.
    :ivar selected_shard_rays: Optional shard rays paired 1:1 with ``selected_points`` (R62).
    :ivar type2_source: Set when this CMF is the type-1 formal adjoint of a type-2 request.

    Equality compares every field; the hash uses only ``cmf`` and ``shift``.
    """
    cmf: CMF
    shift: Position
    selected_points: Optional[List[Tuple[int | sp.Rational, ...]]] = None
    only_selected: bool = False
    # Per-CMF walk type: True = type 1, False = type 2, None = follow the global
    # ``search.DEFAULT_USES_INV_T`` at walk time (see ``dreamer.utils.walk_type``).
    use_inv_t: Optional[bool] = None
    cmf_name: str = 'UnknownCMF'
    # Optional trajectories paired 1:1 with ``selected_points``.  When a point's
    # trajectory is not None, the shard encoding is derived from one step along it
    # (``point + trajectory``) so a point lying on a shard border still resolves to
    # the correct shard.  ``None`` for a point ⇒ behave as if no trajectory was given.
    selected_trajectories: Optional[List[Tuple[int | sp.Rational, ...]]] = None
    # Optional shard rays paired 1:1 with ``selected_points`` (R62): when a point AND its trajectory lie inside a
    # hyperplane the shard is undetermined; the shard ray (a direction from the point into the intended shard)
    # picks it.  ``None`` entries = not given.
    selected_shard_rays: Optional[List[Optional[Tuple[int | sp.Rational, ...]]]] = None
    # Set when this CMF is the type-1 formal adjoint of a type-2 request
    # (``dreamer.loading.funcs.walk_type_conversion.Type2Source``): maps walked rays back.
    type2_source: Optional[object] = None

    def __hash__(self):
        """
        Hash of ``(cmf, shift)`` (consistent with the field-wise equality).
        :return: The hash.
        """
        return hash((self.cmf, self.shift))
