"""Fixtures of the identification tests (cases in ``identification_cases``)."""
import pytest

from identification_cases import DIR_A, START_A, walk_column


@pytest.fixture(scope="session")
def column_a():
    """Case A's column at depth 1000."""
    return walk_column(START_A, DIR_A, 1000)


@pytest.fixture(scope="session")
def column_a_half():
    """Case A's column at depth 500 (the fit depth d/2)."""
    return walk_column(START_A, DIR_A, 500)
