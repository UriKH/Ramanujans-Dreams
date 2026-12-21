"""The per-CMF walk type (``use_inv_t`` of a formatter / shard) reaches every walk.

Semantics (agreed with the user 2026-11-20, REQUESTS R24):

* ``use_inv_t=None`` (the default) follows the global ``search.DEFAULT_USES_INV_T``
  **at run time** — it is not frozen when the formatter is built, and it is
  saved to JSON as ``null``;
* an explicit ``True`` / ``False`` overrides the global for that CMF only.

The bug these tests pin: every stage built its ``TrajectoryAttributesHandler``
without a walk type, so only the global setting counted and a per-CMF
``use_inv_t`` was silently ignored.

Categories:
  - Formatter / CMFData / Shard keep ``None`` and explicit values (JSON round trip).
  - Handler: the searchable's walk type is used unless a walk type is passed.
  - Known answer: an overridden walk equals the explicitly typed walk.
  - Stage task: the stored row's ``walk_type`` and fingerprint follow the override.
  - Fingerprints: unchanged for rows that follow the global; distinct per walk type.
  - Rebuild from a stored row (Tier-3) uses the row's own walk type.
"""

import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e, log
from dreamer.configs import config
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.loading import BaseCMF, MeijerG, pFq
from dreamer.loading.funcs.formatter import Formatter
from dreamer.utils.stage_pool import StagePool, Tier1Task, run_tier1_task
from dreamer.utils.storage.attribute_fingerprints import (
    attribute_fingerprint,
    stale_attributes,
    tier1_is_fresh,
)
from dreamer.utils.storage.trajectory_attributes import (
    TrajectoryAttributesHandler,
    derive_cmf_and_shard_ids,
    tier1_config_fingerprint,
)
from dreamer.utils.walk_type import resolve_walk_type, searchable_walk_type


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _global_type1(monkeypatch):
    """Every test starts with the global walk type 1 (the default)."""
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", True)


@pytest.fixture
def cmf():
    """1F1(z=1) — a minimal 2-symbol CMF."""
    return rt_pFq(1, 1, sp.Integer(1))


@pytest.fixture
def symbols(cmf):
    return list(cmf.matrices.keys())


def _shard(cmf, symbols, use_inv_t):
    zero = Position({s: sp.Integer(0) for s in symbols})
    hps = [Hyperplane(symbols[0], symbols), Hyperplane(symbols[1], symbols)]
    interior = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    return Shard(cmf, e, hps, [1, 1], zero, interior, use_inv_t=use_inv_t)


def _ray(symbols):
    """A ray of 1F1(1) that walks in both walk types (start (1,1), direction (1,1))."""
    traj = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    start = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    return traj, start


# ---------------------------------------------------------------------------
# Resolution rule
# ---------------------------------------------------------------------------

def test_resolution_rule(monkeypatch):
    """None follows the global at call time; True / False override it; a searchable without the attribute follows it."""
    class _Bare:
        pass

    assert resolve_walk_type(None) == 1 and searchable_walk_type(_Bare()) == 1 and searchable_walk_type(None) == 1
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    assert resolve_walk_type(None) == 2
    for glob in (True, False):
        monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", glob)
        assert resolve_walk_type(True) == 1 and resolve_walk_type(False) == 2


# ---------------------------------------------------------------------------
# Formatter / CMFData / Shard keep the per-CMF value
# ---------------------------------------------------------------------------

class TestFormatterKeepsValue:
    def test_default_is_none_not_frozen(self, monkeypatch):
        """R24: the default None is not frozen at build time — a later global change is followed."""
        # BaseCMF: pFq / MeijerG type-2 requests are converted to type 1 (R1, test_walk_type_conversion).
        f = BaseCMF(log(2), "my2F1", rt_pFq(2, 1, -1))
        assert f.use_inv_t is None
        monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
        assert f.to_cmf().use_inv_t is None
        assert resolve_walk_type(f.to_cmf().use_inv_t) == 2

    def test_json_round_trip(self):
        """None / True / False survive the formatter JSON round trip (None saved as null)."""
        for value in (None, True, False):
            obj = pFq(log(2), 2, 1, -1, use_inv_t=value).to_json_obj()
            assert obj["data"]["use_inv_t"] is value
            assert Formatter.from_json_obj(obj).use_inv_t is value

    def test_value_reaches_cmf_data_and_shard(self, cmf, symbols):
        """The per-CMF value reaches CMFData (BaseCMF, MeijerG type 1) and the Shard built from it."""
        for value in (None, True, False):
            assert BaseCMF(log(2), "my2F1", rt_pFq(2, 1, -1), use_inv_t=value).to_cmf().use_inv_t is value
        assert MeijerG(log(2), 1, 2, 2, 2, -1, use_inv_t=True).to_cmf().use_inv_t is True
        assert _shard(cmf, symbols, None).use_inv_t is None
        cmf_data = BaseCMF(log(2), "my2F1", rt_pFq(2, 1, -1), use_inv_t=False).to_cmf()
        sh = Shard.from_cmf_data(cmf_data, log(2), [], [])
        assert sh.use_inv_t is False and searchable_walk_type(sh) == 2


# ---------------------------------------------------------------------------
# Handler: searchable's walk type unless a walk type is passed
# ---------------------------------------------------------------------------

class TestHandlerWalkType:
    def test_from_searchable_unless_explicit(self, cmf, symbols):
        """R24 bug: the handler takes the searchable's walk type (None -> global 1, False -> 2); explicit wins."""
        traj, start = _ray(symbols)
        for use_inv_t, expected in ((None, 1), (True, 1), (False, 2)):
            h = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, searchable=_shard(cmf, symbols, use_inv_t))
            assert h.walk_type() == expected
        h = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, searchable=_shard(cmf, symbols, False),
                                                 walk_type=1)
        assert h.walk_type() == 1

    def test_override_walk_equals_typed_walk(self, cmf, symbols):
        """Known answer: the overridden walk is exactly the explicitly typed type-2 walk."""
        sh = _shard(cmf, symbols, False)
        traj, start = _ray(symbols)
        h_override = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, walk_depth=50, searchable=sh)
        h_typed = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, walk_depth=50, walk_type=2)
        h_type1 = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, walk_depth=50, walk_type=1)
        assert h_override._walked_matrix(50) is not None
        assert h_override._walked_matrix(50) == h_typed._walked_matrix(50)
        assert h_override._walked_matrix(50) != h_type1._walked_matrix(50)


# ---------------------------------------------------------------------------
# Stage task: stored row follows the override
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_inv_t, expected", [(None, 1), (False, 2)])
def test_stage_row_walk_type_and_fingerprint(cmf, symbols, use_inv_t, expected):
    """R24: the stored Tier-1 row's walk_type and config fingerprint follow the shard's walk type."""
    sh = _shard(cmf, symbols, use_inv_t)
    traj, start = _ray(symbols)
    cmf_id, shard_id, enc = derive_cmf_and_shard_ids(sh)
    task = Tier1Task("k", 0, traj, start, (e,), cmf_id, shard_id, enc)
    with StagePool([sh], workers=1):
        res = run_tier1_task(task)
    (dto,) = res.dtos
    assert dto.walk_type == expected
    assert dto.config_fingerprint == tier1_config_fingerprint(dto.walk_depth, walk_type=expected)


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------

class TestFingerprints:
    def test_walk_type_fingerprints_match_the_global_setting(self, monkeypatch):
        """Rows following the global keep their old fingerprint; a type-2 row's equals the global-type-2 one."""
        assert tier1_config_fingerprint(100, walk_type=1) == tier1_config_fingerprint(100)
        assert attribute_fingerprint("eigenvalues", 100, walk_type=1) == attribute_fingerprint("eigenvalues", 100)
        fp2 = tier1_config_fingerprint(100, walk_type=2)
        eig2 = attribute_fingerprint("eigenvalues", 100, walk_type=2)
        assert fp2 != tier1_config_fingerprint(100)
        monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
        assert tier1_config_fingerprint(100) == fp2
        assert attribute_fingerprint("eigenvalues", 100) == eig2

    def test_freshness_uses_walk_type(self):
        """A type-2 row is fresh for walk type 2 and stale for the (type-1) default."""
        row = {"delta": 0.1, "config_fingerprint": tier1_config_fingerprint(100, walk_type=2),
               "eigenvalues": "[]", "fingerprints": {"eigenvalues": attribute_fingerprint("eigenvalues", 100,
                                                                                         walk_type=2)}}
        assert tier1_is_fresh(row, 100, walk_type=2)
        assert not tier1_is_fresh(row, 100)
        assert stale_attributes(row, ["eigenvalues"], 100, walk_type=2) == []
        assert stale_attributes(row, ["eigenvalues"], 100) == ["eigenvalues"]


# ---------------------------------------------------------------------------
# Rebuild from a stored row (Tier-3) uses the row's walk type
# ---------------------------------------------------------------------------

def test_tier3_task_walks_row_walk_type(cmf, symbols, monkeypatch):
    """Tier-3 rebuilds a stored row's walk with the row's own walk type."""
    from dreamer.post_process import tier3_post_process_mod as t3

    assert "walk_type" in t3._SEED_FIELDS
    seen = {}

    class _Capture:
        @staticmethod
        def from_cmf(*args, **kwargs):
            seen.update(kwargs)
            raise RuntimeError("captured")

    monkeypatch.setattr(t3, "TrajectoryAttributesHandler", _Capture)
    monkeypatch.setattr(t3, "stage_extra", lambda key, default=None: {"c": cmf})
    record = {"start_point": [1, 1], "direction": [1, 1], "walk_depth": 50, "walk_type": 2}
    t3._tier3_task(t3.Tier3Task("p", "c", record, None, (), None))
    assert seen.get("walk_type") == 2
