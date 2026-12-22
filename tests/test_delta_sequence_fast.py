"""R79: the δ sequence (best-δ graph) reads each depth's projection column straight from the FLINT walk product.

The values must be exactly those of the per-depth path (``delta_sequence([d])``: normalised column, sympy δ), for walk
type 1 (exact FLINT column) and walk type 2 (generic path), and no full matrices are inverted per depth.
"""
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

START_A, DIR_A = (1, -1, -1, -2, -2), (1, 0, -1, -3, -1)          # 3F2(1/2), log 2 (identification_cases)


def _handler(walk_type):
    cmf = rt_pFq(3, 2, sp.Rational(1, 2))
    syms = list(cmf.matrices.keys())
    pos = lambda t: Position(dict(zip(syms, map(sp.Rational, t))))
    return TrajectoryAttributesHandler.from_cmf(cmf, pos(DIR_A), pos(START_A), constant=sp.log(2), walk_type=walk_type)


@pytest.mark.parametrize("walk_type", [1, 2])
def test_sequence_equals_the_per_depth_values(walk_type):
    seq_handler, ref_handler = _handler(walk_type), _handler(walk_type)
    depths = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]
    seq = seq_handler.delta_sequence(depths)
    ref = [ref_handler.delta_sequence([d])[0] for d in depths]
    assert seq and seq == ref


def test_type_1_sequence_inverts_no_full_matrix_per_depth(monkeypatch):
    h = _handler(1)
    calls = []
    real = TrajectoryAttributesHandler._inverse_transpose
    monkeypatch.setattr(TrajectoryAttributesHandler, "_inverse_transpose",
                        lambda self, *a, **k: calls.append(a) or real(self, *a, **k))
    assert len(h.delta_sequence(40)) == 40
    assert calls == []
