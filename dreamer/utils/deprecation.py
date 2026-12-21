"""
Deprecation warnings for the legacy (pre-DTO) search / δ path, and for search methods with known defects
(small-angle search and gradient ascent, paper finalization 2026-12-21).

The legacy path — ``Searchable.calc_delta`` / ``compute_trajectory_data``, ``SerialSearcher.search``,
``GeneticSearchMethod`` / ``GeneticSearchMod`` and the ``DataManager``-based analyzer — is superseded by
``TrajectoryAttributesHandler`` and the DTO stage modules, and does not receive their fixes (e.g. the
adaptive LIReC precision for slow-converging walks).  It is kept until dreamer v2 removes it.
"""
import warnings

#: When deprecated code is removed.
REMOVAL = "dreamer v2"


#: Why the legacy δ path is deprecated (the default reason).
LEGACY_REASON = "it is the legacy δ path, which lacks the current identification and precision fixes"


def warn_deprecated(name: str, replacement: str, reason: str = LEGACY_REASON) -> None:
    """
    Emit a ``DeprecationWarning`` for a legacy entry point, attributed to its caller.
    :param name: The deprecated function or class, as users call it.
    :param replacement: What to use instead.
    :param reason: Why it is deprecated.
    :return: None.
    """
    warnings.warn(
        f"{name} is deprecated and will be removed in {REMOVAL}: {reason}. Use {replacement} instead.",
        DeprecationWarning,
        stacklevel=3,
    )
