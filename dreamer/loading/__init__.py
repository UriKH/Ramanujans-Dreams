"""
Loading stage: turns CMF descriptions (formatters, the inspiration-function database) into ``CMFData``.

A :class:`Formatter` subclass (``pFq``, ``MeijerG``, ``BaseCMF``) describes one CMF with its constants, shifts and
selected seeds, round-trips to JSON, and builds the ramanujantools CMF with ``to_cmf()``. :class:`DB` stores formatters
per constant in SQLite; :class:`BasicDBMod` is the pipeline module that reads them.
"""
from .databases.db_v1.db_mod import BasicDBMod, DBModScheme
from .databases.db_v1.db import DB
from .funcs.formatter import Formatter
from .funcs.pFq_fmt import pFq
from .funcs.meijerG_fmt import MeijerG
from .funcs.base_cmf import BaseCMF
from . import errors
from . import funcs


__all__ = [
    'DBModScheme',
    'BasicDBMod',
    'DB',
    'Formatter',
    'pFq',
    'BaseCMF',
    'MeijerG',
    'errors',
    'funcs'
]
