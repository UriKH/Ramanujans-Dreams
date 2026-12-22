"""Errors of the analysis stage."""


class AnalysisError(Exception):
    """Base class of the analysis-stage errors."""
    pass


class MissingStartPoints(AnalysisError):
    """A shard has no start point to analyze from."""
    pass


class PreferenceCycleError(AnalysisError):
    """The analyzers' pairwise shard preferences form a cycle, so no consensus priority order exists."""
    pass
