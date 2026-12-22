"""Tests for the CMF formatter classes (pFq, MeijerG, BaseCMF).

Covers the registry, construction and validation, CMF creation, JSON round-trips, and the walk-type default
resolved at walk time.
"""
import pytest
import sympy as sp

from dreamer.loading.funcs.formatter import Formatter
from dreamer.loading.funcs.pFq_fmt import pFq
from dreamer.loading.funcs.meijerG_fmt import MeijerG
from dreamer.loading.funcs.base_cmf import BaseCMF


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def log2():
    """Return or create the log-2 constant."""
    from dreamer import log
    return log(2)


@pytest.fixture
def const_e():
    from dreamer import e
    return e


# ---------------------------------------------------------------------------
# 1. Formatter registry
# ---------------------------------------------------------------------------
def test_formatter_registry():
    """pFq, MeijerG and BaseCMF register on import and are fetched by name; an unknown name raises KeyError."""
    for name in ("pFq", "MeijerG", "BaseCMF"):
        assert name in Formatter.registry, f"{name} missing from registry"
    assert Formatter.fetch_from_registry("pFq") is pFq
    with pytest.raises(KeyError):
        Formatter.fetch_from_registry("UnknownFormatter")


# ---------------------------------------------------------------------------
# 2. pFq
# ---------------------------------------------------------------------------
class TestpFq:

    def test_creation_and_cmf(self, log2):
        """2F1(-1) for log 2: p, q, constant, zero shifts of length p + q, and a 3-axis CMF."""
        fmt = pFq(log2, 2, 1, -1)
        assert (fmt.p, fmt.q, fmt.const) == (2, 1, "log-2")
        assert fmt.shifts == [0, 0, 0]
        cmf = fmt.to_cmf().cmf
        assert cmf.dim() == 3 and len(cmf.matrices) == 3

    def test_shifts_normalized_to_exact_rationals(self, log2):
        """Integer / Rational shifts become exact SymPy rationals (½ stays ½)."""
        fmt = pFq(log2, 2, 1, -1, shifts=[0, 1, sp.Rational(1, 2)])
        assert all(isinstance(s, sp.Rational) for s in fmt.shifts)
        assert fmt.shifts == [0, 1, sp.Rational(1, 2)]

    @pytest.mark.parametrize("bad", [0.5, sp.sqrt(2)], ids=["float", "irrational"])
    def test_non_rational_shift_raises(self, log2, bad):
        """A float or irrational shift is rejected with a clear error (use sp.Rational)."""
        with pytest.raises(ValueError, match="rational"):
            pFq(log2, 2, 1, -1, shifts=[0, bad, 0])

    def test_invalid_arguments_raise(self, log2):
        """p = 0, q = 0, or a shift list of the wrong length raise ValueError."""
        with pytest.raises(ValueError):
            pFq(log2, 0, 1, -1)
        with pytest.raises(ValueError):
            pFq(log2, 2, 0, -1)
        with pytest.raises(ValueError):
            pFq(log2, 2, 1, -1, shifts=[0, 0])

    def test_json_roundtrip(self, log2):
        """p, q, constant and the selected start points / trajectories survive to_json_obj → from_json_obj."""
        original = pFq(log2, 2, 1, -1, selected_start_points=[(1, 2, 3), (4, 5, 6)],
                       selected_trajectories=[(0, 1, 0), None], only_selected=True)
        restored = Formatter.from_json_obj(original.to_json_obj())
        assert isinstance(restored, pFq)
        assert (restored.p, restored.q, restored.const) == (original.p, original.q, original.const)
        assert restored.selected_trajectories == [(0, 1, 0), None]
        assert restored.selected_start_points == [(1, 2, 3), (4, 5, 6)]

    def test_selected_trajectories(self, log2):
        """Selected trajectories pair with start points and reach the CMF data; a length mismatch or trajectories
        without start points raise."""
        fmt = pFq(log2, 2, 1, -1, selected_start_points=[(1, 2, 3)], selected_trajectories=[(0, 1, 0)],
                  only_selected=True)
        assert fmt.to_cmf().selected_trajectories == [(0, 1, 0)]
        with pytest.raises(ValueError, match="selected_trajectories length"):
            pFq(log2, 2, 1, -1, selected_start_points=[(1, 2, 3)], selected_trajectories=[(0, 1, 0), (1, 0, 0)])
        with pytest.raises(ValueError, match="requires selected_start_points"):
            pFq(log2, 2, 1, -1, selected_trajectories=[(0, 1, 0)])


# ---------------------------------------------------------------------------
# 3. MeijerG
# ---------------------------------------------------------------------------
class TestMeijerG:

    def test_creation_and_cmf(self, const_e):
        """G^{1,1}_{1,2}: m, n, p, q stored; shifts are a list of length p + q (the super().__init__ fix passed a bool);
        the CMF has p + q = 3 axes."""
        fmt = MeijerG(const_e, 1, 1, 1, 2, 1)
        assert (fmt.m, fmt.n, fmt.p, fmt.q) == (1, 1, 1, 2)
        assert isinstance(fmt.shifts, list) and len(fmt.shifts) == 3
        assert fmt.to_cmf().cmf.dim() == 3

    def test_json_roundtrip(self, const_e):
        """m, p, q survive to_json_obj → from_json_obj."""
        original = MeijerG(const_e, 1, 1, 1, 2, 1)
        restored = Formatter.from_json_obj(original.to_json_obj())
        assert isinstance(restored, MeijerG)
        assert (restored.m, restored.p, restored.q) == (original.m, original.p, original.q)

    def test_invalid_pq_raises(self, const_e):
        """p = 0 raises ValueError."""
        with pytest.raises(ValueError):
            MeijerG(const_e, 1, 1, 0, 2, 1)


# ---------------------------------------------------------------------------
# 4. BaseCMF
# ---------------------------------------------------------------------------
class TestBaseCMF:

    def test_json_roundtrip(self, log2):
        """Matrices, axis order, shifts, start points, walk type and name survive to_json_obj → json string →
        from_json_obj."""
        import json
        from ramanujantools.cmf import pFq as rt_pFq
        raw_cmf = rt_pFq(2, 1, -1)
        fmt = BaseCMF(log2, 'UnknownCMF', raw_cmf, shifts=[0, sp.Rational(1, 2), 0],
                      selected_start_points=[(1, sp.Rational(3, 2), 2)], use_inv_t=False)
        assert fmt.cmf is raw_cmf
        back = Formatter.from_json_obj(json.loads(json.dumps(fmt.to_json_obj())))

        assert isinstance(back, BaseCMF)
        assert back.cmf_name == fmt.cmf_name
        assert back.consts == fmt.consts
        assert back.shifts == fmt.shifts
        assert back.use_inv_t is False
        assert back.selected_start_points == fmt.selected_start_points
        assert list(back.cmf.matrices.keys()) == list(raw_cmf.matrices.keys())
        for axis, matrix in raw_cmf.matrices.items():
            assert sp.simplify(sp.Matrix(back.cmf.matrices[axis]) - sp.Matrix(matrix)).is_zero_matrix
        assert back.to_cmf().cmf.dim() == 3

    def test_legacy_layout_without_name_raises_clear_error(self, log2):
        """Old exports (matrices as top-level srepr keys, no cmf_name) cannot be
        reconstructed faithfully: fail loudly instead of guessing an id."""
        from ramanujantools.cmf import pFq as rt_pFq
        raw_cmf = rt_pFq(1, 1, -1)
        legacy = {
            'type': 'BaseCMF',
            'data': {
                'consts': ['log-2'], 'use_inv_t': True, 'shifts': [0, 0],
                'selected_start_points': None, 'selected_trajectories': None,
                'only_selected': False,
                **{sp.srepr(k): sp.srepr(m) for k, m in raw_cmf.matrices.items()},
            },
        }
        with pytest.raises(ValueError, match="cmf_name"):
            Formatter.from_json_obj(legacy)


# ---------------------------------------------------------------------------
# Defaults resolved at construction time, not import time
# ---------------------------------------------------------------------------
class TestUseInvTDefault:

    @pytest.mark.parametrize("make", [
        lambda: MeijerG("log-2", 1, 1, 2, 2, -1),
        lambda: pFq("log-2", 2, 1, -1),
    ], ids=["MeijerG", "pFq"])
    def test_follows_config_changed_after_import(self, monkeypatch, make):
        """``use_inv_t=None`` follows the global at walk time (REQUESTS R24): the formatter keeps ``None`` and the
        resolved walk type is the current global; a type-2 pFq / MeijerG is walked as type 1 on its adjoint (R1)."""
        from dreamer.configs import config
        from dreamer.utils.walk_type import resolve_walk_type
        for value in (True, False):
            monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", value)
            f = make()
            assert f.use_inv_t is None
            assert resolve_walk_type(f.use_inv_t) == (1 if value else 2)
            data = f.to_cmf()
            assert resolve_walk_type(data.use_inv_t) == 1
            assert (data.type2_source is None) == value


def test_formatter_does_not_mutate_passed_name_segments(log2):
    """``Formatter.__init__`` appends the shifts to a copy of ``cmf_name_segments``, not to the caller's list."""
    from ramanujantools.cmf import pFq as rt_pFq
    fmt = BaseCMF.__new__(BaseCMF)
    fmt.cmf = rt_pFq(1, 1, -1)
    segments = [["MyCMF"]]
    Formatter.__init__(fmt, log2, [0, 0], None, False, None, segments)
    assert segments == [["MyCMF"]]
    assert fmt.cmf_name.startswith("MyCMF")
