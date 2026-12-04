"""Unit + numerics: LLL relation lattice (``dreamer.utils.identification.lattice``).

The lattice is built from integers only (the column truncated to the bits the weight needs, the constant as Lint),
so its cost does not grow with the column's size.  It must find the same relations as the full-precision lattice of
the full-precision lattice (``_reference_relations``) and support several constants with one common q (``JointConstant``).
"""
import mpmath as mp
import pytest
import sympy as sp

from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import scoring as sc
from dreamer.utils.identification import significance as sg


def _reference_relations(col, L, weight_digits):
    """Reference: the full-precision relation lattice (rows e_i | round(10^w·x_i), x = [v, L·v]/max|v|), as the
    earlier form search built it — to check that the truncated integer lattice finds the same relations."""
    from fpylll import IntegerMatrix, LLL
    v = [mp.mpf(int(sp.Rational(c).p)) / int(sp.Rational(c).q) for c in col]
    scale = max(abs(t) for t in v)
    x = [t / scale for t in v] + [L * t / scale for t in v]
    n = len(x)
    B = IntegerMatrix(n, n + 1)
    W = mp.mpf(10) ** weight_digits
    for i in range(n):
        B[i, i] = 1
        B[i, n] = int(mp.nint(W * x[i]))
    LLL.reduction(B)
    half, out = n // 2, []
    for r in range(n):
        rel = [int(B[r, j]) for j in range(n)]
        if not any(rel[half:]):
            continue
        out.append((tuple(-c for c in rel[:half]), tuple(rel[half:])))
    return out


def _digits(ic, f, P=4000):
    return sc.form_score(ic, f, sc.scaled_constant(sp.log(2), P), P)


def _canon(form):
    """A form up to sign: (p, q) and (−p, −q) are the same relation."""
    p, q = tuple(int(x) for x in form[0]), tuple(int(x) for x in form[1])
    flat = p + q
    first = next(x for x in flat if x)
    return (p, q) if first > 0 else (tuple(-x for x in p), tuple(-x for x in q))


class TestSingleConstant:
    def test_finds_the_strong_form_at_weight_1000(self, column_a):
        """Case A: at weight 1000 (above the weak form's 535 digits) the shortest relation is the strong form."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        forms = lt.relations(ic, [sc.scaled_constant(sp.log(2), 1100)], 1100, weight=1000)
        best = max((_digits(ic, f).digits for f in forms if _digits(ic, f)), default=0)
        assert best == pytest.approx(1814, abs=3)

    def test_finds_a_form_at_weight_100(self, column_a):
        ic = sc.IntegerColumn.from_rationals(column_a)
        forms = lt.relations(ic, [sc.scaled_constant(sp.log(2), 200)], 200, weight=100)
        assert max(_digits(ic, f).digits for f in forms if _digits(ic, f)) > 500

    @pytest.mark.parametrize("weight", [100, 300, 1000])
    def test_same_significant_relations_as_full_precision(self, column_a, weight):
        """Truncating the input to the weight's bits must not change the *significant* relations.

        The other reduced-basis vectors (coefficients of hundreds of digits) only complete the basis; they change
        with any rounding of the input and are never accepted (their excess is far below the significance bar).
        The reference also returns dependence rows (p, q both multiples of the column dependence, p ∥ q), which
        ``relations`` filters as degenerate; they are excluded here too.
        """
        ic = sc.IntegerColumn.from_rationals(column_a)
        lint = sc.scaled_constant(sp.log(2), 4000)

        def significant(forms):
            return {_canon(f) for f in forms
                    if sc.form_score(ic, f, lint, 4000) and sp.Matrix([list(f[0]), list(f[1])]).rank() == 2
                    and sg.is_significant(ic, f, lint, 4000, 1, 1e-6)}

        ours = significant(lt.relations(ic, [sc.scaled_constant(sp.log(2), weight + 100)], weight + 100,
                                        weight=weight))
        with mp.workdps(4500):
            ref = significant(_reference_relations(column_a, mp.log(2), weight))
        assert ours == ref and ours

    def test_no_degenerate_forms(self, column_a):
        """Every returned form has q·v ≠ 0 and p not parallel to q."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        for f in lt.relations(ic, [sc.scaled_constant(sp.log(2), 400)], 400, weight=300):
            p, q = f
            assert sum(x * y for x, y in zip(q, ic.a)) != 0
            assert sp.Matrix([list(p), list(q)]).rank() == 2


class TestJointConstants:
    def test_recovers_a_common_denominator_relation(self):
        """Column v (k = 4) with p1·v = log2·(q·v) and p2·v = π·(q·v): the joint lattice returns (q; p1, p2)."""
        q, p1, p2 = (1, 2, -1, 3), (2, -1, 0, 1), (0, 3, 1, -2)
        with mp.workdps(1600):
            L1, L2 = mp.log(2), mp.pi
            v1, v2 = mp.mpf(1), mp.sqrt(3)
            # Solve the two constraints for v3, v4 (linear in v).
            rows = [[p1[i] - L1 * q[i] for i in range(4)], [p2[i] - L2 * q[i] for i in range(4)]]
            A = mp.matrix([[rows[0][2], rows[0][3]], [rows[1][2], rows[1][3]]])
            b = mp.matrix([-(rows[0][0] * v1 + rows[0][1] * v2), -(rows[1][0] * v1 + rows[1][1] * v2)])
            v34 = mp.lu_solve(A, b)
            v = [v1, v2, v34[0], v34[1]]
            col = [sp.Rational(int(mp.nint(x * mp.mpf(10) ** 1500)), 10 ** 1500) for x in v]
        ic = sc.IntegerColumn.from_rationals(col)
        consts = [sc.scaled_constant(sp.log(2), 400), sc.scaled_constant(sp.pi, 400)]
        found = lt.joint_relations(ic, consts, 400, weight=300)
        canon = set()
        for qq, ps in found:
            vec = tuple(qq) + tuple(ps[0]) + tuple(ps[1])
            s = next(x for x in vec if x)
            canon.add(tuple(x if s > 0 else -x for x in vec))
        assert q + p1 + p2 in canon


class TestColumnDependences:
    def test_finds_the_near_dependence_of_case_a(self, column_a):
        """17 − 10·c1 + c2 → 0 (532 digits at depth 1000) is the origin of case A's weak forms."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        assert (17, -10, 1) in lt.column_relations(ic, 100)


class TestModularRelations:
    """``relations_modular`` (ledger R2 (z)): the relation lattice plus the congruences p·a ≡ q·a ≡ 0 (mod M)."""

    @pytest.mark.timeout(300)
    def test_every_form_satisfies_the_congruences(self):
        import math
        import sympy as sp
        from ramanujantools.cmf import pFq as rt_pFq
        from identification_cases import walk_column
        from dreamer.utils.identification import lattice as lt
        from dreamer.utils.identification.scoring import IntegerColumn, scaled_constant
        col = walk_column((-10, -4, -10, -6, -2, -8, -2), (-2, -2, -2, -2, -1, -2, 0), 100,
                          cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        ic = IntegerColumn.from_rationals(col)
        M = math.lcm(*range(1, 201))
        w = 380
        forms = lt.relations_modular(ic, [scaled_constant(sp.log(2), w + 1)], w + 1, w, M)
        assert forms
        for p, q in forms:
            P = sum(x * y for x, y in zip(p, ic.a))
            Q = sum(x * y for x, y in zip(q, ic.a))
            assert P % M == 0 and Q % M == 0

    def test_modulus_one_is_the_plain_lattice_constraint_free(self):
        """M = 1 imposes nothing: every vector satisfies the congruences."""
        import sympy as sp
        from dreamer.utils.identification import lattice as lt
        from dreamer.utils.identification.scoring import IntegerColumn, scaled_constant
        ic = IntegerColumn.from_rationals([sp.Integer(1), sp.Rational(2), sp.Rational(3, 7)])
        assert isinstance(lt.relations_modular(ic, [scaled_constant(sp.log(2), 31)], 31, 30, 1), list)
