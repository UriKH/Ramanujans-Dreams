"""Pipeline module of the ``db_v1`` SQLite inspiration-function database."""
from .db import DB
from dreamer.utils.schemes.db_scheme import DBModScheme
from dreamer.utils.constants.constant import Constant
from dreamer.utils.schemes.module import CatchErrorInModule
from ...errors import MissingPath
from . import config as v1_config

from dreamer.configs import (
    db_config,
    sys_config,
    DBUsages
)
from typing import Optional, List, Dict
from dreamer.utils.types import CMFData


class BasicDBMod(DBModScheme):
    """
    A module for maintaining the inspiration function database: imports a JSON command file and/or retrieves the
    CMFs stored for the run's constants, as ``db_config.USAGE`` says.
    """

    def __init__(self, path: Optional[str] = v1_config.DEFAULT_PATH, json_path: Optional[str] = None):
        """
        :param path: Path to the SQLite database file (default ``./families_v1.db``).
        :param json_path: Path to the JSON command file (see ``DB.from_json``); needed when ``db_config.USAGE``
            stores data.
        """
        super().__init__(
            description='Database module for inspiration function management',
            version='1'
        )
        self.db = DB(path)
        self.json_path = json_path

    @CatchErrorInModule(with_trace=sys_config.MODULE_ERROR_SHOW_TRACE, fatal=True)
    def execute(self, constants: Optional[List[Constant] | Constant] = None) -> Dict[Constant, List[CMFData]] | None:
        """
        Runs the configured database usage (``db_config.USAGE``).
        :param constants: The constants whose CMFs are retrieved; ``None`` = ``sys_config.CONSTANTS``.
        :raises ValueError: When ``db_config.USAGE`` is not one of ``ALLOWED_USAGES``.
        :raises NotImplementedError: When the usage is ``STORE_DATA`` alone (only ``RETRIEVE_DATA`` and
            ``STORE_THEN_RETRIEVE`` are handled here).
        :return: ``{constant: [CMFData, ...]}`` of the CMFs stored for each constant.
        """
        def classify_usage(usage: DBUsages) -> Optional[dict]:
            """
            Runs one basic usage.
            :param usage: ``RETRIEVE_DATA`` (returns ``{constant: [CMFData]}``) or ``STORE_DATA``
                (imports ``json_path``).
            :raises MissingPath: When storing without ``json_path``.
            :raises ValueError: For any other usage.
            """
            match usage:
                case DBUsages.RETRIEVE_DATA:
                    return {constant: self.db.select(constant) for constant in constants}
                case DBUsages.STORE_DATA:
                    try:
                        if not self.json_path:
                            raise MissingPath(MissingPath.default_msg)
                        self.db.from_json(self.json_path)
                    except Exception as e:
                        raise e
                case _:
                    raise ValueError(f"Invalid usage: {usage.name} ")

        if not (usage := db_config.USAGE) in v1_config.ALLOWED_USAGES:
            raise ValueError(f"Invalid usage: {usage.name} "
                             f"usages are: {[usage.name for usage in v1_config.ALLOWED_USAGES]}")
        if constants is None:
            constants = sys_config.CONSTANTS
        elif isinstance(constants, Constant):
            constants = [constants]
        match usage:
            case DBUsages.STORE_THEN_RETRIEVE:
                classify_usage(DBUsages.STORE_DATA)
                return classify_usage(DBUsages.RETRIEVE_DATA)
            case DBUsages.RETRIEVE_DATA:
                return classify_usage(usage)
            case _:
                raise NotImplementedError(f"Invalid usage: {usage.name} ")
