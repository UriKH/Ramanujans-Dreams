"""Errors of the analysis stage."""


class AnalysisError(Exception):
    """Base class of the analysis-stage errors."""
    pass


class MissingStartPoints(AnalysisError):
    """A shard has no start point to analyze from."""
    pass
