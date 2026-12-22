"""
Global configuration of RD. Each stage has one dataclass instance (``sys_config``, ``search_config``, ...); ``config``
(a :class:`ConfigManager`) groups them by section name so a run can override several at once with
``config.configure(search={...}, system={...})``.
"""
from .system import sys_config
from .database import db_config, DBUsages
from .analysis import analysis_config
from .search import search_config
from .post_process import post_process_config
from .graph import graph_config
from .extraction import extraction_config
from .logging import logging_config
from .monitor import monitor_config
from .identification import identification_config
from .config_manager import ConfigManager


config = ConfigManager()

__all__ = [
    'config',
    'sys_config',
    'db_config',
    'extraction_config',
    'DBUsages',
    'analysis_config',
    'search_config',
    'post_process_config',
    'graph_config',
    'logging_config',
    'monitor_config',
    'identification_config',
]
