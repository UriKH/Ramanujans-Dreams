"""Errors raised by the loading stage (database and JSON import)."""


# --------------------------- Database Errors ---------------------------
class DBError(Exception):
    """Base class of the inspiration-function database errors."""
    pass


class ConstantDoesNotExist(DBError):
    """The constant has no row in the database."""
    default_msg = 'Constant does not exist: '
    pass


class ConstantAlreadyExists(DBError):
    """The constant already has a row in the database (raised by ``DB.insert``)."""
    default_msg = 'Constant already exists: '
    pass


class NoSuchInspirationFunction(DBError):
    """A stored row names a formatter type that cannot be built (raised by ``DB.select``)."""
    default_msg = 'No such inspiration function: '
    pass


# --------------------------- JSON Errors ---------------------------
class JSONError(Exception):
    """Base class of the JSON import errors."""
    pass


class FormattingError(JSONError):
    """The DB command file is missing or does not have the expected layout (raised by ``DB.from_json``)."""
    bad_format_msg = """Invalid JSON file, please check the syntax of the file:
    {
        "command": <"insert" or "append" or "replace" or "update">,
        "data":
        [
            {
                "type": <formatter class name>,
                "data": {<formatter JSON>, "consts": [<constant name>, ...]},
                <<<optional>>> "kwargs": "<JSON string of extra keyword arguments>"
            },
            {...}
        ]
    }

    (or create an example manually by exporting a formatter to JSON)
    """
    pass


class MissingPath(JSONError):
    """A JSON import was requested without a path to the JSON file."""
    default_msg = 'Missing path to JSON file'
