"""R89 item 3: the identification walk column stays in FLINT (no ``to_rt`` → sympy ``Rational`` → int round trip).

The reference in every test is the previous route, reproduced verbatim: the walk product converted to a sympy matrix
(``_raw_walks`` → ``to_rt``), oriented (walk type 1: ``inv().T``), the projection column chosen on the sympy matrix and
divided by its top entry.  The FLINT column (:meth:`_flint_walk_column`), the sympy values of
:meth:`_effective_walk_values` and the integers the pipeline builds from the column must be EQUAL to it, on both walk
types, several CMFs, many directions and depths, through an exact prefix (pole at the start) and on walk failures.
Failure modes guarded against: another column index chosen (type 2 now chooses on FLINT entries), a different
normalisation, a prefix left out, a failure that no longer returns None, and the identification walking a different
number of steps.
"""
import math

import pytest
import sympy as sp
from flint import fmpq
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.utils.identification.scoring import IntegerColumn
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

R = sp.Rational


def _pos(cmf, values):
    return Position({s: sp.sympify(v) for s, v in zip(cmf.matrices, values)})


def _handler(cmf, start, direction, walk_type, constant=sp.log(2)):
    return TrajectoryAttributesHandler.from_cmf(cmf, _pos(cmf, direction), _pos(cmf, start), constant=constant,
                                                walk_type=walk_type)


def _reference_column(cmf, start, direction, walk_type, depths):
    """
    The previous (sympy) route on a fresh handler: the oriented sympy walk matrix (``_walked_matrix``: ``to_rt`` of
    the walk product, walk type 1 ``W^{-T}``, exact prefix in front), column chosen on the first depth, each column
    divided by its top entry.
    :return: ({depth: [sympy Rational] or None}, column index).
    """
    h = _handler(cmf, start, direction, walk_type)
    out, col_index = {}, None
    for d in depths:
        walked = h._walked_matrix(d)        # sympy (to_rt) walk matrix, oriented, exact prefix in front; None = failed
        if walked is None:
            out[d] = None
            continue
        if col_index is None:
            col_index = h._projection_column_rule([list(walked.col(j)) for j in range(walked.shape[1])])
            if col_index is None:
                out[d] = None
                continue
        top = walked[0, col_index]
        out[d] = None if top.is_zero else [item / top for item in walked.col(col_index)]
    return out, col_index


CASES = [
    # (cmf factory, start, direction, walk type)
    (lambda: rt_pFq(3, 2, R(1, 2)), (1, -1, -1, -2, -2), (1, 0, -1, -3, -1), 1),       # identification case A
    (lambda: rt_pFq(3, 2, R(1, 2)), (1, -1, -1, -2, -2), (1, 0, -1, -3, -1), 2),
    (lambda: rt_pFq(3, 2, R(1, 2)), (1, 1, 1, 2, 1), (7, 5, 6, 2, 1), 2),                # Marcovecchio, type 2
    (lambda: rt_pFq(3, 2, R(1, 2)), (0, 0, 0, 0, 1), (-7, -5, -6, -2, -1), 1),           # pole at n = 0: prefix
    (lambda: rt_pFq(4, 3, 1), (-2, -2, 3, 3, 1, 1, 1), (-1, -1, 1, 1, 0, 0, 0), 2),
    (lambda: rt_pFq(4, 3, 1), (2, 2, -3, -4, 1, 1, -1), (4, 6, -3, -6, 3, 1, -1), 1),
    (lambda: rt_pFq(2, 1, -1), (R(1, 2), 1, R(3, 2)), (1, 1, 2), 2),
    (lambda: rt_pFq(2, 1, -1), (R(1, 2), 1, R(3, 2)), (1, 1, 1), 1),
    (lambda: rt_pFq(3, 2, R(-1, 3)), (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4)), (2, 1, 1, 1, 3), 2),   # pole, type 2
    (lambda: rt_pFq(3, 2, R(-1, 3)), (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4)), (2, 1, 1, 1, 3), 1),   # frozen: fails
]
DEPTHS = [1, 2, 7, 90, 95, 99, 100, 125]


@pytest.mark.timeout(300)
@pytest.mark.parametrize("case", range(len(CASES)))
def test_flint_column_equals_the_sympy_route(case):
    """FLINT column == previous sympy column (values, None pattern and column index) at every depth, asked in the
    same order; ``_effective_walk_values`` returns the same sympy values; the pipeline's integers are equal."""
    factory, start, direction, wt = CASES[case]
    ref, ref_index = _reference_column(factory(), start, direction, wt, DEPTHS)
    h = _handler(factory(), start, direction, wt)
    for d in DEPTHS:
        col, idx = h._flint_walk_column(d)
        if ref[d] is None:
            assert col is None, d
            continue
        assert idx == ref_index
        assert all(isinstance(c, fmpq) for c in col)
        assert [sp.Rational(int(c.p), int(c.q)) for c in col] == ref[d], d
        vals, idx2 = h._effective_walk_values(d)
        assert vals == ref[d] and idx2 == ref_index
        assert all(isinstance(v, sp.Rational) for v in vals)
        a, b = IntegerColumn.from_rationals(col), IntegerColumn.from_rationals(ref[d])
        assert a.a == b.a and a.denominator == b.denominator


def test_from_rationals_accepts_flint_and_int_entries():
    """FLINT rationals, FLINT integers and Python ints give the integers of the sympy path (negative, zero, huge)."""
    big = 10 ** 52_000 + 7
    sym = [R(-3, 4), sp.Integer(0), R(big, 3), sp.Integer(5), R(1, big)]
    fl = [fmpq(-3, 4), fmpq(0), fmpq(big, 3), 5, fmpq(1, big)]
    a, b = IntegerColumn.from_rationals(sym), IntegerColumn.from_rationals(fl)
    assert a.a == b.a and a.denominator == b.denominator
    assert all(type(x) is int for x in b.a) and type(b.denominator) is int
    with pytest.raises(ValueError, match="identically zero"):
        IntegerColumn.from_rationals([fmpq(0), 0])


@pytest.mark.timeout(300)
@pytest.mark.parametrize("case, constant", [(6, sp.pi), (0, sp.log(2)), (4, sp.zeta(3))])
def test_identification_source_hands_flint_columns_and_identifies_the_same(monkeypatch, case, constant):
    """The handler's identification (π 2F1(−1) type 2, log 2 3F2(½) type 1, ζ(3) 4F3(1) type 2): the pipeline gets
    FLINT columns, no walk product is converted to sympy while identifying, and the result equals the previous sympy
    source's (reason, form, depths, δ and digits exactly)."""
    from ramanujantools.flint_core import NumericMatrix
    from dreamer.utils.identification import pipeline as pl

    factory, start, direction, wt = CASES[case]
    seen_types = []
    original = pl.identify

    def spy(source, *a, **k):
        def wrapped(depths):
            out = source(depths)
            seen_types.extend(type(c).__name__ for col in out.values() if col for c in col)
            return out
        return original(wrapped, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(pl, "identify", spy)
        calls = []
        orig_to_rt = NumericMatrix.to_rt
        m.setattr(NumericMatrix, "to_rt", lambda self, *a, **k: calls.append(1) or orig_to_rt(self, *a, **k))
        new = _handler(factory(), start, direction, wt, constant)._identification()
    assert new.reason == pl.Reason.IDENTIFIED
    assert set(seen_types) == {"fmpq"}
    assert not calls, "no walk product may be converted to sympy during identification"

    # previous route: sympy columns from the converted walk matrix (the non-numeric branch of the source)
    with monkeypatch.context() as m:
        m.setattr(TrajectoryAttributesHandler, "_numeric_walk_possible", lambda self: False)
        old = _handler(factory(), start, direction, wt, constant)._identification()
    assert (new.reason, new.form, new.fit_depth, new.delta_depth) == (old.reason, old.form, old.fit_depth,
                                                                      old.delta_depth)
    assert new.delta == old.delta and new.digits_fit == old.digits_fit and new.digits_delta == old.digits_delta


def test_release_clears_the_flint_columns():
    """``release_walks`` drops the FLINT columns too (they share the ``effective_walk_`` cache prefix)."""
    factory, start, direction, wt = CASES[1]
    h = _handler(factory(), start, direction, wt)
    assert h._flint_walk_column(50)[0] is not None
    assert any(k.startswith("effective_walk_flint_") for k in h._utility_cache)
    h.release_walks()
    assert not any(k.startswith("effective_walk_") for k in h._utility_cache)
    assert h._flint_walk_column(50)[0] is not None


def test_failed_walk_returns_none():
    """A walk that fails (frozen far side of a pole wall, type 1) gives (None, None), never raises."""
    factory, start, direction, wt = CASES[-1]
    h = _handler(factory(), start, direction, wt)
    assert h._flint_walk_column(10) == (None, None)
    assert h._effective_walk_values(10) == (None, None)


def test_delta_unchanged_on_case_a_type_1(monkeypatch):
    """Known answer: case A (3F2(½), log 2, walk type 1) keeps δ ≈ −0.2252 at the held-out depth 1250.

    The depth settings the known answer was measured with are pinned here (ladder (1000, 2000, 4000), δ at 1.25 × the
    fit depth, 1000 digits counted at the fit depth), so the test does not follow a change of the defaults (R85).
    """
    from dreamer.configs import config
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (1000, 2000, 4000))
    monkeypatch.setattr(config.identification, "DELTA_DEPTH_FACTOR", 1.25)
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 1000)
    # R85 counts the required digits at the fit or the δ depth; the known answer is from the fit depth
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS_AT", "fit", raising=False)
    factory, start, direction, wt = CASES[0]
    h = _handler(factory(), start, direction, wt)
    r = h._identification()
    assert r.delta == pytest.approx(-0.2252, abs=3e-3) and r.delta_depth == 1250
    assert math.isfinite(r.digits_fit)
