"""
Linear hyperplanes of a CMF (zeros of axis-matrix determinants and poles), kept in a canonical integer form.
"""
from ramanujantools import Position
from dataclasses import dataclass
from dreamer.utils.caching import cached_property

import sympy as sp
from typing import Tuple, Optional, List
from dreamer.utils.rand import np


@dataclass
class Hyperplane:
    """
    Represents a hyperplane ``expr = 0`` as a linear sympy expression.
    The expression might miss some symbols as the space the hyperplane lives in consists of more axes than defined.

    On construction the expression is scaled to coprime integer coefficients with a positive leading coefficient
    (``sp.Poly(expr).coeffs()[0]``), so equal hyperplanes get equal expressions.

    :ivar expr: The canonical linear expression.
    :ivar symbols: The ordered symbols of the space (defaults to the expression's free symbols, in set order).
    """
    expr: sp.Expr
    symbols: Optional[List[sp.Symbol]] = None

    def __post_init__(self):
        """
        Validates and canonicalises ``expr``; sets ``sym_coef_map``, ``free_term`` and ``linear_term``.
        :raises ValueError: If ``expr`` has a symbol outside ``symbols`` or is not linear.
        """
        if self.symbols is None:
            self.symbols = list(self.expr.free_symbols)
        if not self.expr.free_symbols.issubset(self.symbols):
            raise ValueError(
                f'Missing symbols in ordering. Expression contains {self.expr.free_symbols} but given {self.symbols}'
            )

        if not all(sp.diff(self.expr, v).is_Number for v in self.symbols):
            raise ValueError(f'Expression is not linear: {self.expr}')

        raw_coef_map = self.expr.as_coefficients_dict()

        # multiply by LCM if needed
        common_denom = sp.Integer(1)
        for val in raw_coef_map.values():
            common_denom = sp.lcm(common_denom, sp.denom(sp.Rational(val)))
        if common_denom != 1:
            self.expr = sp.expand(self.expr * common_denom)

        gcd = sp.gcd(list(self.expr.as_coefficients_dict().values()))
        if gcd != 1:
            self.expr = sp.expand(self.expr / gcd)

        # Transform to canonical form
        if sp.Poly(self.expr).coeffs()[0] < 1:
            self.expr = -self.expr

        self.sym_coef_map = self.expr.as_coefficients_dict()
        self.free_term = self.sym_coef_map.get(1, 0)
        self.linear_term = self.expr - self.free_term

    def is_in_integer_shift(self) -> bool:
        """
        Checks whether the hyperplane contains integer points (``gcd(coefficients)`` divides the free term), i.e.
        whether it can be met by the integer lattice of start points.
        :return: ``True`` when an integer solution exists.
        """
        coeffs = [self.sym_coef_map.get(s, sp.Integer(0)) for s in self.symbols]

        # if trivial c = 0
        if all(c == 0 for c in coeffs):
            return self.free_term == 0

        coeffs_gcd = sp.gcd(coeffs)
        return self.free_term % coeffs_gcd == 0

    def apply_shift(self, shift: Position) -> 'Hyperplane':
        """
        Applies a shift to this hyperplane: substitutes ``x -> x + shift``, so the result in shifted coordinates
        ``z`` equals the original at ``z + shift``.
        :param shift: a shift in each axis
        :return: The shifted hyperplane
        """
        expr = self.expr.subs({sym: sym + shift[sym] for sym in self.expr.free_symbols})
        return Hyperplane(expr, symbols=self.symbols)

    def remove_shift(self, shift: Position) -> 'Hyperplane':
        """
        Undoes :meth:`apply_shift`: substitutes ``x -> x - shift``.
        :param shift: a shift in each axis
        :return: The unshifted hyperplane
        """
        expr = self.expr.subs({sym: sym - shift[sym] for sym in self.expr.free_symbols})
        return Hyperplane(expr, symbols=self.symbols)

    @cached_property
    def equation_like(self) -> Tuple[sp.Expr, sp.Expr]:
        """
        :return: ``(lhs, rhs)`` of ``lhs = rhs``, where lhs is the linear term and rhs is minus the free term
        """
        return self.linear_term, -self.free_term

    @cached_property
    def vectors(self) -> Tuple[np.ndarray, float]:
        """
        :return: a vector representation of the hyperplane (linear term as a coefficient vector, free term)
        """
        linear = [self.sym_coef_map.get(sym, 0) for sym in self.symbols]
        return np.array(linear), self.free_term

    @property
    def as_below_vector(self) -> Tuple[np.ndarray, float]:
        """
        :return: A vector representation of the hyperplane in the form (linear term, -free term)

        [ linear + free <= 0 ---> linear <= -free ]
        """
        linear, free = self.vectors
        return linear, -free

    @property
    def as_above_vector(self) -> Tuple[np.ndarray, float]:
        """
        :return: A vector representation of the hyperplane in the form (-linear term, free term)

        linear + free >= 0 ---> linear >= -free --> -linear <= free
        """
        linear, free = self.vectors
        return -linear, free

    def __eq__(self, other: "Hyperplane"):
        """
        Equal when both have the same symbol order and the same equation up to sign.
        :param other: Another hyperplane.
        :return: Whether the hyperplanes are equal.
        """
        if len(self.symbols) != len(other.symbols):
            return False
        if self.symbols == other.symbols:   # If symbols in the same order do simple equality
            linear, free = self.equation_like
            linear2, free2 = other.equation_like
            return (linear.equals(linear2) and free == free2) or (linear.equals(-linear2) and free == -free2)
        return False

    def __hash__(self):
        """
        :return: Hash of the equation and the symbol set.
        """
        return hash((self.equation_like, frozenset(self.symbols)))


if __name__ == '__main__':
    x, y, z, a = sp.symbols('x y z a')
    x0, x1, y0 = sp.symbols('x0 x1 y0')
    expr = 2*x+4*z-2*y+5
    hp = Hyperplane(expr, [a, x, y, z])
    hp1 = Hyperplane(-x0 + y0, [x0, x1, y0])
    hp2 = Hyperplane(x0 - y0, [x0, x1, y0])
    print(hp1 == hp2)
    # print(hp.equation_like)
    # print(hp.vectors)
