from enum import Enum


class Formats(Enum):
    """
    File formats the exporter and importer support; each value is the file extension.
    """
    JSON = 'json'
    PICKLE = 'pkl'
    JSONL = 'jsonl'
