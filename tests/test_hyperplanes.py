"""Hyperplane: validation, normalisation to a primitive integer form, shift application / removal (the walls of a
shifted lattice), and the coefficient / vector views the extractors read."""
import pytest
from dreamer.extraction.hyperplanes import Hyperplane, Position
import sympy as sp
import numpy as np


x, y, z = sp.symbols('x y z')


class TestHyperplanes:

    def test_invalid_expressions_raise(self):
        """Symbols missing from the ordering and non-linear expressions are rejected."""
        with pytest.raises(ValueError, match="Missing symbols in ordering"):
            Hyperplane(x + y + z, symbols=[x, y])
        for bad_expr in (x ** 2 + y, x * y + z):
            with pytest.raises(ValueError, match="Expression is not linear"):
                Hyperplane(bad_expr, symbols=[x, y, z])

    @pytest.mark.parametrize("input_expr, expected_expr", [
        (x / 2 + y / 3 - 1, 3 * x + 2 * y - 6),
        (-2 * x - 3 * y + 1, 2 * x + 3 * y - 1),
        (-x / 2 + y / 4, 2 * x - y),
    ])
    def test_expression_normalization(self, input_expr, expected_expr):
        """Fractional coefficients are scaled to primitive integers and the leading coefficient made positive."""
        hp = Hyperplane(input_expr, symbols=[x, y, z])
        assert hp.expr.equals(expected_expr), f"Expected {expected_expr}, but got {hp.expr}"

    def test_coefficient_and_vector_views(self):
        """free_term, linear_term, sym_coef_map, equation_like and vectors agree with the normalised expression."""
        hp = Hyperplane(2 * x - 4 * y + 5, symbols=[x, y, z])
        assert hp.free_term == 5
        assert hp.linear_term.equals(2 * x - 4 * y)
        assert (hp.sym_coef_map[x], hp.sym_coef_map[y], hp.sym_coef_map.get(z, 0)) == (2, -4, 0)
        lin, f = Hyperplane(2 * x + 2 * y + 1, symbols=[x, y, z]).equation_like
        assert lin.equals(2 * x + 2 * y) and f == -1
        lin, f = Hyperplane(x + sp.Rational(1, 2) * y, symbols=[x, y, z]).vectors
        assert np.all(lin == np.array([2, 1, 0])) and f == 0

    def test_integer_shift_detection(self):
        """A plane through the integer lattice is in integer shift; a half-integer constant is not."""
        assert Hyperplane(x + y, symbols=[x, y, z]).is_in_integer_shift() is True
        assert Hyperplane(-x + y + sp.Rational(1, 2), symbols=[x, y, z]).is_in_integer_shift() is False

    @pytest.mark.parametrize("input_expr, shift, output_expr", [
        (x + y, Position({x: 0, y: sp.Rational(1, 2), z: sp.Rational(1, 2)}), 2 * x + 2 * y + 1),
        (x + y, Position({x: sp.Rational(1, 2), y: -sp.Rational(1, 2), z: 0}), x + y),
        (x + y, Position({x: sp.Rational(1, 2), y: sp.Rational(1, 3), z: 0}), 6 * x + 6 * y + 5),
    ])
    def test_shift_application_and_removal(self, input_expr, shift, output_expr):
        """apply_shift gives the exact shifted primitive plane and remove_shift restores the original."""
        hp = Hyperplane(input_expr, symbols=[x, y, z])
        shifted = hp.apply_shift(shift)
        assert shifted.expr.equals(output_expr), f"Expected {output_expr}, but got {shifted.expr}"
        assert Hyperplane(output_expr, symbols=[x, y, z]).remove_shift(shift).expr.equals(input_expr)

    def test_equality_up_to_scaling(self):
        """Planes equal up to a positive / negative scalar compare equal."""
        assert Hyperplane(2 * x + 2 * y + 2, symbols=[x, y, z]) == Hyperplane(x + y + 1, symbols=[x, y, z])
        assert Hyperplane(0 * x - y, symbols=[x, y, z]) == Hyperplane(y, symbols=[x, y, z])
        assert Hyperplane(x + y, symbols=[x, y, z]) != Hyperplane(x - y, symbols=[x, y, z])


def _primitive_form(expr, symbols):
    """Coefficients (a_1..a_d, b) of the linear form ``expr`` as primitive integers, first non-zero entry positive."""
    poly = sp.Poly(expr, *symbols)
    coeffs = [sp.Rational(poly.coeff_monomial(s)) for s in symbols] + [sp.Rational(poly.coeff_monomial(1))]
    coeffs = [c * sp.ilcm(*[c.q for c in coeffs]) for c in coeffs]
    g = sp.igcd(*[int(c) for c in coeffs])
    sign = 1 if next(c for c in coeffs if c) > 0 else -1
    return tuple(sign * int(c) // g for c in coeffs)


@pytest.mark.parametrize("p, q, z", [(2, 1, -1), (3, 2, 1)])
def test_extracted_walls_equal_independent_factorisation(p, q, z):
    """The walls RD extracts for a real pFq CMF are exactly the linear factors of every matrix entry's denominator
    and of det(M) (numerator and denominator), factored here with sympy independently of RD's code path."""
    from ramanujantools import Position
    from ramanujantools.cmf import pFq
    from dreamer.extraction.extractor import extract_cmf_hyperplanes
    from dreamer.utils.types import CMFData

    cmf = pFq(p, q, z)
    symbols = list(cmf.matrices.keys())
    expected = set()
    for matrix in cmf.matrices.values():
        factored = [sp.fraction(sp.together(v))[1] for v in matrix] + list(sp.fraction(sp.factor(matrix.det())))
        for poly in factored:
            for factor, _ in sp.factor_list(poly)[1]:
                if factor.free_symbols and sp.Poly(factor, *symbols).total_degree() == 1:
                    expected.add(_primitive_form(factor, symbols))

    hps = extract_cmf_hyperplanes(CMFData(cmf=cmf, shift=Position({s: 0 for s in symbols})))
    assert len(hps) == len(expected)
    assert {_primitive_form(hp.expr, symbols) for hp in hps} == expected
