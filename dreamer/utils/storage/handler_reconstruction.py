"""
Reconstruct trajectory handlers from stored JSONL records.

Both the Tier-3 post-process stage and the graphing stage need to turn a stored
trajectory record (a plain dict from a per-shard JSONL) back into a live
:class:`TrajectoryAttributesHandler` so attributes can be (re)computed.  That
requires the owning CMF and the ``(start, direction)`` ``Position`` objects.
These helpers are factored out here so both stages share one implementation and
neither has to import the other.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import sympy as sp
from ramanujantools import Position

from dreamer.configs.system import sys_config
from dreamer.utils.storage import Importer


def build_cmf_lookup_from_priorities(priorities) -> Dict[str, object]:
    """
    Returns ``{cmf_name: CMF}`` from in-memory search priorities (the first CMF seen per name wins).
    Falls back to :func:`load_cmfs_from_disk` when priorities carry no usable CMF objects (e.g. a stage run
    standalone).
    :param priorities: ``{constant: searchables}``; each searchable may carry ``cmf_name`` and ``cmf``.
    :return: The CMF lookup.
    """
    lookup: Dict[str, object] = {}
    for searchables in priorities.values():
        for s in searchables:
            cmf_name = getattr(s, "cmf_name", None)
            cmf = getattr(s, "cmf", None)
            if cmf_name and cmf is not None and cmf_name not in lookup:
                lookup[cmf_name] = cmf
    if lookup:
        return lookup
    return load_cmfs_from_disk()


def _iter_cmf_data(data):
    """
    Yields CMFData-shaped objects (having ``cmf`` and ``cmf_name``) from a (possibly nested) imported payload.
    :param data: Imported payload: an object, dict, list, tuple or set.
    :return: Generator of the CMFData-shaped objects found.
    """
    if data is None:
        return
    if hasattr(data, "cmf") and hasattr(data, "cmf_name"):
        yield data
        return
    if isinstance(data, dict):
        for v in data.values():
            yield from _iter_cmf_data(v)
    elif isinstance(data, (list, tuple, set)):
        for v in data:
            yield from _iter_cmf_data(v)


def load_cmfs_from_disk() -> Dict[str, object]:
    """
    Best-effort load of CMFs from the per-constant sub-directories of ``sys_config.EXPORT_CMFS``; files that fail
    to import are skipped.
    :return: ``{cmf_name: CMF}``; ``{}`` when the path is not configured or no usable files are found.
    """
    root = sys_config.EXPORT_CMFS
    if not root or not os.path.isdir(root):
        return {}
    lookup: Dict[str, object] = {}
    for const_dir in os.listdir(root):
        const_path = os.path.join(root, const_dir)
        if not os.path.isdir(const_path):
            continue
        for f_name in os.listdir(const_path):
            file_path = os.path.join(const_path, f_name)
            try:
                data = Importer.imprt(file_path)
            except Exception:
                continue
            for item in _iter_cmf_data(data):
                cmf_name = getattr(item, "cmf_name", None)
                cmf = getattr(item, "cmf", None)
                if cmf_name and cmf is not None:
                    lookup.setdefault(cmf_name, cmf)
    return lookup


def reconstruct_positions(cmf, record: dict):
    """
    Rebuilds ``(start, direction)`` ``Position`` objects from the ``start_point`` and ``direction`` fields of a
    JSONL record.
    Tuples in the record are stored in ``cmf.matrices.keys()`` order, matching ``_position_to_tuple`` at write
    time. Integers stored as Python ``int`` are wrapped back into ``sp.Integer``; any other slot is parsed via
    ``sp.sympify`` so rational and symbolic shifts survive the round-trip.
    :param cmf: The CMF the record belongs to.
    :param record: Stored trajectory record.
    :raises ValueError: When a field is missing or its length differs from the CMF's dimension.
    :return: Tuple ``(start, direction)``.
    """
    symbols = list(cmf.matrices.keys())

    def _to_position(values) -> Position:
        """
        Converts one stored tuple to a ``Position`` over the CMF's symbols.
        :param values: Stored coordinates (or None).
        :raises ValueError: When ``values`` is None or its length differs from the CMF's dimension.
        :return: The position.
        """
        if values is None or len(values) != len(symbols):
            raise ValueError(
                f"Position has {len(values) if values is not None else 0} entries; "
                f"CMF expects {len(symbols)}."
            )
        mapping: Dict[object, object] = {}
        for sym, v in zip(symbols, values):
            mapping[sym] = sp.Integer(v) if isinstance(v, int) else sp.sympify(v)
        return Position(mapping)

    return _to_position(record.get("start_point")), _to_position(record.get("direction"))
