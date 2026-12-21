"""Shard geometry: membership (strict, shifted, rational shifts), recession directions, the shard of a user start
+ trajectory, the A/b constraint matrices, and JSON round trip."""
import numpy as np
import sympy as sp
import pytest

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.utils.storage import Exporter, Importer, Formats
from dreamer.utils.types import CMFData


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def simple_cmf():
    """A 1F1(z=1) CMF — 2 symbols."""
    return rt_pFq(1, 1, sp.Integer(1))


@pytest.fixture
def const_e():
    from dreamer import e
    return e


@pytest.fixture
def symbols(simple_cmf):
    return list(simple_cmf.matrices.keys())


def _point(symbols, values):
    return Position({sym: sp.sympify(v) for sym, v in zip(symbols, values)})


def _build_shard(simple_cmf, const_e, hyperplanes, shift, interior_point):
    # Match extractor behavior: sign is selected by evaluation at a known interior point.
    encoding = []
    interior_subs = {s: interior_point[s] for s in symbols_from_hyperplanes(hyperplanes, simple_cmf)}
    for hp in hyperplanes:
        value = hp.expr.subs(interior_subs)
        if value == 0:
            raise ValueError("Interior point cannot lie on shard boundary")
        encoding.append(1 if value > 0 else -1)
    return Shard(simple_cmf, const_e, hyperplanes, encoding, shift, interior_point)


def symbols_from_hyperplanes(hyperplanes, cmf):
    if hyperplanes:
        return list(hyperplanes[0].symbols)
    return list(cmf.matrices.keys())


# ---------------------------------------------------------------------------
# Membership
# ---------------------------------------------------------------------------
def test_bounded_shard_membership_is_strict(simple_cmf, const_e, symbols):
    """Inside points are in; outside, on-boundary and sum-violating points are out; key order does not matter."""
    s0, s1 = symbols
    hps = [Hyperplane(s0, symbols), Hyperplane(s1, symbols), Hyperplane(s0 + s1 - 10, symbols)]
    shard = _build_shard(simple_cmf, const_e, hps, _point(symbols, [0, 0]), _point(symbols, [3, 3]))
    assert shard.in_space(_point(symbols, [3, 3]))
    assert not shard.in_space(_point(symbols, [-1, 3]))
    assert not shard.in_space(_point(symbols, [5, 5]))          # on s0 + s1 = 10
    assert not shard.in_space(_point(symbols, [6, 6]))
    assert shard.in_space(Position({s1: sp.Integer(2), s0: sp.Integer(3)}))


def test_integer_shift_membership_uses_absolute_points(simple_cmf, const_e, symbols):
    """With shift (2, -3) membership is decided on absolute points: inside in, boundary and outside out."""
    s0, s1 = symbols
    shift = _point(symbols, [2, -3])
    hps = [Hyperplane(s0, symbols), Hyperplane(s1, symbols), Hyperplane(s0 + s1 - 5, symbols)]
    shard = _build_shard(simple_cmf, const_e, hps, shift, _point(symbols, [3, -2]))
    assert shard.in_space(_point(symbols, [3, -2]))
    assert shard.in_space(Position({s1: sp.Integer(-2), s0: sp.Integer(3)}))
    assert not shard.in_space(_point(symbols, [0, -2]))         # on s0 = 0
    assert not shard.in_space(_point(symbols, [7, 0]))


def test_rational_shift_membership(simple_cmf, const_e, symbols):
    """Rational shifts are exact: inside / boundary / outside are classified without float errors."""
    s0, s1 = symbols
    shift = _point(symbols, [sp.Rational(1, 2), sp.Rational(-1, 3)])
    hps = [Hyperplane(s0 + s1 - 1, symbols), Hyperplane(s0 - s1, symbols)]
    inside = _point(symbols, [sp.Rational(3, 2), sp.Rational(1, 6)])
    shard = _build_shard(simple_cmf, const_e, hps, shift, inside)
    assert shard.in_space(inside)
    assert not shard.in_space(_point(symbols, [sp.Rational(5, 6), sp.Rational(1, 6)]))
    assert not shard.in_space(_point(symbols, [0, 0]))

    shift = _point(symbols, [sp.Rational(3, 7), sp.Rational(-4, 5)])
    shard = _build_shard(simple_cmf, const_e, [Hyperplane(s0 - 1, symbols), Hyperplane(s1 + 1, symbols)], shift,
                         _point(symbols, [2, 0]))
    assert shard.in_space(_point(symbols, [sp.Rational(3, 2), sp.Rational(-1, 2)]))
    assert not shard.in_space(_point(symbols, [1, sp.Rational(-1, 2)]))


def test_whole_space_shard(simple_cmf, const_e, symbols):
    """A shard without hyperplanes is the whole space, in the CMF's symbol order."""
    shard = Shard(simple_cmf, const_e, [], [], _point(symbols, [0, 0]))
    assert shard.is_whole_space and shard.symbols == symbols
    assert shard.in_space(_point(symbols, [1000, -999]))


def test_interior_point_keeps_values_per_symbol(simple_cmf, const_e, symbols):
    """The interior point is returned per symbol whatever the input order; no point given -> zero position."""
    s0, s1 = symbols
    hps = [Hyperplane(s0, symbols), Hyperplane(s1, symbols)]
    shard = _build_shard(simple_cmf, const_e, hps, _point(symbols, [0, 0]),
                         Position({s1: sp.Integer(11), s0: sp.Integer(7)}))
    result = shard.get_interior_point()
    assert result[s0] == 7 and result[s1] == 11
    shard = Shard(simple_cmf, const_e, hps[:1], [1], _point(symbols, [0, 0]), interior_point=None)
    assert all(v == 0 for v in shard.get_interior_point().values())


def test_valid_trajectory_is_a_nonzero_closed_cone_direction(simple_cmf, const_e, symbols):
    """Directions in the closed recession cone (also facet-parallel) are valid; outside or zero are not."""
    s0, s1 = symbols
    hps = [Hyperplane(s0, symbols), Hyperplane(s1, symbols)]
    shard = _build_shard(simple_cmf, const_e, hps, _point(symbols, [0, 0]), _point(symbols, [1, 1]))
    assert shard.is_valid_trajectory(_point(symbols, [1, 2]))
    assert shard.is_valid_trajectory(_point(symbols, [1, 0]))
    assert shard.is_valid_trajectory(_point(symbols, [0, 1]))
    assert not shard.is_valid_trajectory(_point(symbols, [-1, 2]))
    assert not shard.is_valid_trajectory(_point(symbols, [0, 0]))


# ---------------------------------------------------------------------------
# Shard of a user start + trajectory
# ---------------------------------------------------------------------------
class TestFromStartAndTrajectory:
    """Derive a shard's encoding from a user start point + one step along a trajectory."""

    def _encoding_at(self, hyperplanes, point):
        """Reference encoding: sign of each hyperplane evaluated at ``point``."""
        return tuple(
            1 if hp.expr.subs({s: point[s] for s in hp.symbols}) > 0 else -1
            for hp in hyperplanes
        )

    def _hps(self, symbols):
        s0, s1 = symbols
        return [Hyperplane(s0, symbols), Hyperplane(s1, symbols), Hyperplane(s0 + s1 - 10, symbols)]

    def test_interior_start_keeps_start_and_trajectory(self, simple_cmf, const_e, symbols):
        """Encoding is the pointwise sign at start + step; the start and the trajectory are kept verbatim."""
        s0, s1 = symbols
        hps = self._hps(symbols)
        cmf_data = CMFData(cmf=simple_cmf, shift=_point(symbols, [0, 0]))
        start = _point(symbols, [3, 3])
        shard = Shard.from_start_and_trajectory(cmf_data, const_e, start, _point(symbols, [1, 2]), hyperplanes=hps)
        assert shard.encoding == self._encoding_at(hps, _point(symbols, [4, 5]))
        assert (shard.get_interior_point()[s0], shard.get_interior_point()[s1]) == (3, 3)
        assert (shard.selected_trajectory[s0], shard.selected_trajectory[s1]) == (1, 2)
        assert shard.in_space(start)

    def test_boundary_start_steps_into_shard(self, simple_cmf, const_e, symbols):
        """A start on s0 = 0 gets the shard of the stepped point (1, 5); the boundary start is kept."""
        s0, _ = symbols
        hps = self._hps(symbols)
        cmf_data = CMFData(cmf=simple_cmf, shift=_point(symbols, [0, 0]))
        shard = Shard.from_start_and_trajectory(cmf_data, const_e, _point(symbols, [0, 5]), _point(symbols, [1, 0]),
                                                hyperplanes=hps)
        assert shard.encoding == self._encoding_at(hps, _point(symbols, [1, 5]))
        assert shard.get_interior_point()[s0] == 0
        assert shard.in_space(_point(symbols, [3, 3]))

    def test_step_landing_on_hyperplane_raises(self, simple_cmf, const_e, symbols):
        """A step that stays on the boundary hyperplane cannot pick a shard: ValueError."""
        cmf_data = CMFData(cmf=simple_cmf, shift=_point(symbols, [0, 0]))
        with pytest.raises(ValueError, match=r"lies on hyperplane"):
            Shard.from_start_and_trajectory(cmf_data, const_e, _point(symbols, [0, 5]), _point(symbols, [0, 1]),
                                            hyperplanes=self._hps(symbols))

    def test_default_hyperplane_extraction_matches_explicit(self, simple_cmf, const_e, symbols):
        """Without explicit hyperplanes the CMF's own (extract_cmf_hyperplanes) give the same encoding."""
        from dreamer.extraction.extractor import extract_cmf_hyperplanes

        cmf_data = CMFData(cmf=simple_cmf, shift=_point(symbols, [0, 0]))
        hps = extract_cmf_hyperplanes(cmf_data)
        start, traj = _point(symbols, [7, 4]), _point(symbols, [1, 2])
        shard_default = Shard.from_start_and_trajectory(cmf_data, const_e, start, traj)
        shard_explicit = Shard.from_start_and_trajectory(cmf_data, const_e, start, traj, hyperplanes=hps)
        assert shard_default.encoding == shard_explicit.encoding == self._encoding_at(hps, _point(symbols, [8, 6]))


# ---------------------------------------------------------------------------
# generate_matrices / JSON
# ---------------------------------------------------------------------------
def test_generate_matrices_signs_and_rejects_bad_indicator():
    """Above (+1) -> -a.x < -c rows, below (-1) -> a.x < c rows; an indicator of 0 raises."""
    x, y = sp.symbols("x y")
    hps = [Hyperplane(x + y - 2, symbols=[x, y]), Hyperplane(x - y, symbols=[x, y])]
    A, b, syms = Shard.generate_matrices(hps, (1, -1))
    assert syms == [x, y]
    assert np.array_equal(A[0], np.array([-1, -1])) and b[0] == -2
    assert np.array_equal(A[1], np.array([1, -1])) and b[1] == 0
    with pytest.raises(ValueError, match="Indicators vector must be 1"):
        Shard.generate_matrices(hps[:1], (0,))


def test_shard_json_roundtrip_via_exporter_importer(simple_cmf, const_e, symbols, tmp_path):
    """A shard exported to JSON imports back with the same CMF, constant and geometry."""
    s0, s1 = symbols
    hps = [Hyperplane(s0, symbols), Hyperplane(s1, symbols), Hyperplane(s0 + s1 - 10, symbols)]
    inside = _point(symbols, [3, 3])
    shard = _build_shard(simple_cmf, const_e, hps, _point(symbols, [0, 0]), inside)
    Exporter.export(str(tmp_path), "one_shard", data=shard, fmt=Formats.JSON)
    loaded = Importer.imprt(str(tmp_path / "one_shard.json"))
    assert isinstance(loaded, Shard)
    assert loaded.cmf_name == shard.cmf_name and loaded.const.name == shard.const.name
    assert loaded.in_space(inside) and not loaded.in_space(_point(symbols, [6, 6]))
