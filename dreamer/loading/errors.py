"""Errors raised by the loading stage (database and JSON import)."""


# --------------------------- Database Errors ---------------------------
class DBError(Exception):
    """Base class of the inspiration-function database errors."""
    pass


class ConstantDoesNotExist(DBError):
    """The constant has no row in the database."""
    message_prefix = 'Constant does not exist: '
    pass


class FunctionAlreadyExists(DBError):
    """The inspiration function is already stored for the constant."""
    default_msg = 'Function already exists: '
    pass


class FunctionDoesNotExist(DBError):
    """The inspiration function is not stored for the constant."""
    default_msg = 'Function does not exist: '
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
        "command": <"update" or "replace" or "insert"">,
        "data":
        [
            {
                "constant": <constant>,
                "data": {
                    "<type config>": <type class>,
                    "<data config>": <data>,
                    <<<optional>>> "kwargs": {<kwargs>}
                },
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
