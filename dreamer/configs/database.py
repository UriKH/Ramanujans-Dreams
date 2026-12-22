"""
Configuration of the database loading modules (``config.database``).
"""
from dataclasses import dataclass, field
from enum import Enum, auto
from .configurable import Configurable


class DBUsages(Enum):
    """
    How a database module may be used across runs: only read stored data, only store data, or store and then read.
    Each database module accepts only its own subset (e.g. ``db_v1``'s ``ALLOWED_USAGES``).
    """
    RETRIEVE_DATA = auto()
    STORE_DATA = auto()
    STORE_THEN_RETRIEVE = auto()


@dataclass
class DBConfig(Configurable):
    """
    Database configuration (the module-level instance is ``db_config``, also ``config.database``).
    """
    USAGE: DBUsages = field(
        default=DBUsages.STORE_THEN_RETRIEVE,
        metadata={"description": "Database access mode controlling retrieve/store behavior across pipeline runs."},
    )


db_config: DBConfig = DBConfig()
