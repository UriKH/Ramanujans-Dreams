"""SQLite storage of inspiration functions (formatters as JSON), one row per constant."""
import os.path
from peewee import SqliteDatabase, Model, CharField
import json

from dreamer.utils.schemes.db_scheme import DBScheme
from dreamer.utils.constants.constant import Constant
from dreamer.loading.funcs.formatter import Formatter
from ...errors import ConstantAlreadyExists, ConstantDoesNotExist, NoSuchInspirationFunction, FormattingError
from dreamer.loading.config import COMMAND_ANNOTATE, DATA_ANNOTATE, TYPE_ANNOTATE, CONST_ANNOTATE
from .config import DEFAULT_PATH
from typing import Optional, List, Dict
from dreamer.utils.types import CMFData


class DB(DBScheme):
    """
    Local sqlite database manager.

    Given a constant, the manager is in charge of storing and retrieving CMFs of the corresponding
    inspiration funcs.

    The important data of each inspiration function is stored in the database as a JSON string.
        * type: The name of the class of the inspiration function.
        * data: The data of the inspiration function.
        In the data section are also stored the shifts in starting point in the CMF (None if not specified)
    """

    class Table(Model):
        """The single table: the constant's name and a JSON list of its formatters (``to_json_obj`` dicts)."""
        constant = CharField(primary_key=True)
        family = CharField(null=False, default="[]")

    def __init__(self, path: Optional[str] = DEFAULT_PATH) -> None:
        """
        Initialize the connection to the database.
        :param path: Path to the database file.
        """
        self.db = SqliteDatabase(path)
        self.db.bind([DB.Table])
        self.db.connect()
        self.db.create_tables([DB.Table], safe=True)

    def __del__(self) -> None:
        """
        Make sure the connection is closed when the object is destroyed.
        """
        self.db.close()

    def select(self, constant: Constant) -> List[CMFData]:
        """
        Retrieve the CMFs of the inspiration funcs corresponding to the given constant.
        :param constant: The constant for which to retrieve the CMFs.
        :raises ConstantDoesNotExist: If the constant has no row.
        :raises NoSuchInspirationFunction: If a stored formatter type cannot be built.
        :return: The ``CMFData`` of each stored inspiration function (``Formatter.to_cmf()``).
        """
        data = self.__get_as_json(constant)
        cmfs = []
        for func_json in (data if data else []):
            try:
                cmfs.append(Formatter.from_json_obj(func_json).to_cmf())
            except AttributeError:
                raise NoSuchInspirationFunction(NoSuchInspirationFunction.default_msg + func_json[TYPE_ANNOTATE])
        return cmfs

    def update(self,
               constant: Constant,
               funcs: List[Formatter] | Formatter,
               override=False) -> None:
        """
        Updates the inspiration funcs stored for an existing constant.
        :param constant: The constant whose row is updated.
        :param funcs: The inspiration function(s) to store.
        :param override: If true, replace the stored inspiration funcs; otherwise add the new ones to them
            (stored funcs not in ``funcs`` are kept, duplicates are not repeated).
        :raises ConstantDoesNotExist: If the constant has no row.
        """
        if isinstance(funcs, Formatter):
            funcs = [funcs]
        if not self.Table.select().where(self.Table.constant == constant.name).exists():
            raise ConstantDoesNotExist()
        data = [func.to_json_obj() for func in funcs]
        if not override:
            for fun in self.__get_as_json(constant):
                if fun not in data:
                    data.append(fun)
        self.Table.update({self.Table.family.name: json.dumps(data)}).where(
            self.Table.constant == constant.name
        ).execute()

    def replace(self, constant: Constant, funcs: List[Formatter] | Formatter) -> None:
        """
        Sets the constant's inspiration funcs to ``funcs`` (creates the row if missing).
        :param constant: The constant.
        :param funcs: The inspiration function(s) to store.
        """
        if not self.Table.select().where(self.Table.constant == constant.name).exists():
            self.insert(constant, funcs)
        else:
            self.update(constant, funcs, override=True)

    def append(self, constant: Constant, funcs: List[Formatter] | Formatter) -> None:
        """
        Adds ``funcs`` to the constant's inspiration funcs (creates the row if missing).
        :param constant: The constant.
        :param funcs: The inspiration function(s) to add.
        """
        if not self.Table.select().where(self.Table.constant == constant.name).exists():
            self.insert(constant, funcs)
        else:
            self.update(constant, funcs, override=False)

    def insert(self, constant: Constant, funcs: List[Formatter] | Formatter) -> None:
        """
        Creates the constant's row with ``funcs``.
        :param constant: The new constant.
        :param funcs: The inspiration function(s) to store.
        :raises ConstantAlreadyExists: If the constant already has a row.
        """
        if isinstance(funcs, Formatter):
            funcs = [funcs]
        if self.Table.select().where(self.Table.constant == constant.name).exists():
            raise ConstantAlreadyExists(ConstantAlreadyExists.default_msg + constant.name)
        self.Table.insert(constant=constant.name, family=json.dumps([func.to_json_obj() for func in funcs])).execute()

    def delete(self,
               constants: Constant | List[Constant],
               funcs: Optional[List[Formatter] | Formatter] = None,
               delete_const: bool = False) -> List[Constant] | None:
        """
        Deletes inspiration funcs, or whole constants.
        :param constants: The constant(s) to delete from.
        :param funcs: The inspiration function(s) to remove from each constant (ones not stored are ignored);
            ``None`` = all of them.
        :param delete_const: With ``funcs=None``: if true, delete the constants' rows; otherwise empty them.
        :raises ConstantDoesNotExist: If a constant has no row (except when deleting the row itself).
        :return: The constants whose rows were deleted (empty unless ``delete_const``).
        """
        deleted = []
        constants = [constants] if isinstance(constants, Constant) else constants
        funcs = [funcs] if isinstance(funcs, Formatter) else funcs

        for constant in constants:
            if funcs is None:
                if not delete_const:
                    self.update(constant, [], override=True)
                else:
                    self.Table.delete().where(self.Table.constant == constant.name).execute()
                    deleted.append(constant)
                continue
            data = self.__get_as_json(constant)
            for func in funcs:
                try:
                    data.remove(func.to_json_obj())
                except ValueError:
                    continue
            (self.Table.update({self.Table.family.name: json.dumps(data)})
             .where(self.Table.constant == constant.name).execute())
        return deleted

    def clear(self) -> None:
        """
        Cleans the database.
        """
        self.Table.update({self.Table.family.name: '[]'}).execute()

    def __get_as_json(self, constant: Constant) -> List[Dict]:
        """
        The stored formatter dicts of a constant.
        :raises ConstantDoesNotExist: If the constant has no row.
        """
        query = self.Table.select().where(self.Table.constant == constant.name)
        data = query.first()
        if not data:
            raise ConstantDoesNotExist(ConstantDoesNotExist.message_prefix + constant.name)
        return json.loads(data.family)

    @staticmethod
    def __check_if_defined(func: Formatter, data: List[Dict]) -> bool:
        """``True`` when ``data`` is empty or contains ``func``'s JSON object (currently unused)."""
        if not data:
            return True

        for func_json in data:
            if func.to_json_obj() == func_json:
                return True
        return False

    def from_json(self, path) -> None:
        """
        Runs one DB command from a JSON file: ``{"command": <DB method name, e.g. "insert", "append", "replace",
        "update">, "data": [{"type": <formatter class>, "data": {<formatter JSON>, "const": <constant name>},
        "kwargs": <optional JSON string of extra keyword arguments>}, ...]}``. Each entry calls
        ``command(constant, formatter, **kwargs)``.
        :param path: The path to the JSON file.
        :raises FormattingError: If the file is missing or an entry does not have this layout.
        """
        data = None
        if not os.path.exists(path):
            raise FormattingError(f"File not found: {path}")

        try:
            with open(path, "r") as f:
                data = json.load(f)
            func = getattr(self, data[COMMAND_ANNOTATE])
            for d in data[DATA_ANNOTATE]:
                for key in d:
                    if key not in [TYPE_ANNOTATE, DATA_ANNOTATE, "kwargs"]:
                        raise FormattingError(FormattingError.bad_format_msg)

                formatter = Formatter.fetch_from_registry(d[TYPE_ANNOTATE])

                if 'kwargs' in d.keys():
                    func(
                        Constant.get_constant(d[DATA_ANNOTATE][CONST_ANNOTATE]),
                        formatter.from_json_obj(d),
                        **json.loads(d['kwargs'])
                    )
                else:
                    func(
                        Constant.get_constant(d[DATA_ANNOTATE][CONST_ANNOTATE]),
                        formatter.from_json_obj(d),
                    )
        except TypeError as e:
            raise e
        except Exception:
            raise FormattingError(FormattingError.bad_format_msg)
