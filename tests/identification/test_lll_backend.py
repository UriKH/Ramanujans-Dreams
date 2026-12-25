"""Unit + numerics: the LLL backend switch of identification (R89 item 1, ``lattice.lll_reduce``).

python-flint's ``fmpz_mat.lll()`` and fpylll's ``LLL.reduction`` are both run with δ = 0.99, η = 0.51.  Each must
return a (δ, η)-LLL-reduced basis of the SAME lattice (checked exactly, with rational Gram–Schmidt and the Hermite
normal form); the two bases may differ (an LLL basis is not unique), so the pipeline-level tests check that the
identification (form, δ, reason) does not depend on the backend on real walk columns of π, ζ(3) and log 2.
Failure modes guarded against: a backend returning a non-reduced basis (wrong parameters), a basis of another lattice
(lost or invented relations), zero rows of a dependent input mishandled, and the backend knob not reaching every LLL
call of the pipeline.
"""
import random

import pytest
import sympy as sp
from flint import fmpq, fmpz_mat

from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import pipeline as pl
from dreamer.utils.identification import scoring as sc
from identification_cases import DIR_A, START_A, STRONG_A

BACKENDS = ("flint", "fpylll")


def _gram_schmidt(rows):
    """
    Exact Gram–Schmidt of linearly independent integer rows.
    :param rows: Integer vectors.
    :return: (mu, squared norms of b*_i) as FLINT rationals.
    """
    n = len(rows)
    bstar, mu, norms = [], [[fmpq(0)] * n for _ in range(n)], []
    for i in range(n):
        v = [fmpq(int(x)) for x in rows[i]]
        for j in range(i):
            m = sum(fmpq(int(a)) * b for a, b in zip(rows[i], bstar[j])) / norms[j]
            mu[i][j] = m
            v = [a - m * b for a, b in zip(v, bstar[j])]
        bstar.append(v)
        norms.append(sum(a * a for a in v))
    return mu, norms


def _is_lll_reduced(rows, delta=lt.LLL_DELTA, eta=lt.LLL_ETA):
    """
    Exact (δ, η)-LLL test: size reduction |μ_ij| ≤ η and the Lovász condition (δ − μ²_{i,i−1})·|b*_{i−1}|² ≤ |b*_i|².
    :param rows: Linearly independent integer vectors.
    :return: True when the basis is reduced.
    """
    mu, norms = _gram_schmidt(rows)
    d, e = fmpq(int(delta * 100), 100), fmpq(int(eta * 100), 100)
    for i in range(len(rows)):
        if any(abs(mu[i][j]) > e for j in range(i)):
            return False
        if i and (d - mu[i][i - 1] ** 2) * norms[i - 1] > norms[i]:
            return False
    return True


def _same_lattice(a, b):
    """
    Whether two sets of integer rows span the same lattice (equal non-zero rows of the Hermite normal form).
    :param a: Integer rows.
    :param b: Integer rows of the same length.
    :return: True for the same lattice.
    """
    def hnf(rows):
        """The non-zero HNF rows."""
        return [r for r in fmpz_mat([[int(x) for x in r] for r in rows]).hnf().tolist() if any(r)]
    return hnf(a) == hnf(b)


def _random_relation_lattice(rng, k, digits):
    """
    A relation-lattice-like basis: identity | round(10^w·x_i) with random x_i, the shape of ``_reduce``.
    :param rng: Random generator.
    :param k: Rows.
    :param digits: w, decimal digits of the last column.
    :return: k × (k + 1) integer rows.
    """
    rows = []
    for i in range(k):
        r = [1 if j == i else 0 for j in range(k)]
        r.append(rng.randrange(-10 ** digits, 10 ** digits))
        rows.append(r)
    return rows


class TestLllReduce:
    def test_defaults_match_fpylll_and_the_config(self):
        """δ, η are fpylll's defaults (what RD always used) and the module default equals the config default."""
        from fpylll import LLL
        from dreamer.configs import config
        assert (lt.LLL_DELTA, lt.LLL_ETA) == (LLL.DEFAULT_DELTA, LLL.DEFAULT_ETA) == (0.99, 0.51)
        assert config.identification.LLL_BACKEND == lt.DEFAULT_LLL_BACKEND
        assert lt.DEFAULT_LLL_BACKEND in lt.LLL_BACKENDS

    def test_unknown_backend_and_empty_input(self):
        """An unknown backend is refused (no silent fallback); no rows → no rows for both backends."""
        with pytest.raises(ValueError, match="unknown LLL backend"):
            lt.lll_reduce([[1, 0], [0, 1]], backend="ntl")
        for b in BACKENDS:
            assert lt.lll_reduce([], b) == []
            assert lt.reduce_rows([], b) == []

    def test_known_small_basis(self):
        """Known answer (python-flint's doc example): [[11, 17], [13, 19]] reduces to ±[2, 2], ±[−3, 3] (|det| 12 kept)."""
        for b in BACKENDS:
            out = lt.lll_reduce([[11, 17], [13, 19]], b)
            assert sorted(tuple(abs(x) for x in r) for r in out) == [(2, 2), (3, 3)]
            assert abs(fmpz_mat(out).det()) == 12

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_random_relation_lattices_are_reduced_bases_of_the_same_lattice(self, backend):
        """60 random relation-shaped lattices (k 2–8, last column 5–400 digits): the output is exactly (0.99,
        0.51)-reduced and spans the input lattice."""
        rng = random.Random(89)
        for _ in range(60):
            k, digits = rng.randrange(2, 9), rng.choice([5, 30, 120, 400])
            rows = _random_relation_lattice(rng, k, digits)
            out = lt.lll_reduce(rows, backend)
            assert len(out) == k
            assert _is_lll_reduced(out), (k, digits)
            assert _same_lattice(out, rows)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_huge_entries(self, backend):
        """Entries of ~5000 digits (the order of a heavy kite weight is 10^4–10^5 digits; kept smaller for speed):
        reduced, same lattice, and the planted short relation 3·x0 − 2·x1 + x2 ≈ 0 is found as the first row."""
        rng = random.Random(5)
        big = 10 ** 5000
        x0, x1 = rng.randrange(big), rng.randrange(big)
        x2 = -3 * x0 + 2 * x1 + rng.randrange(-5, 6)
        rows = [[1, 0, 0, x0], [0, 1, 0, x1], [0, 0, 1, x2]]
        out = lt.lll_reduce(rows, backend)
        assert _same_lattice(out, rows)
        assert _is_lll_reduced(out)
        assert tuple(abs(c) for c in out[0][:3]) == (3, 2, 1)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_dependent_rows(self, backend):
        """Linearly dependent rows (``reduce_rows`` gets those from the family lattice): n − rank zero rows, and the
        non-zero rows are a reduced basis of the span."""
        rng = random.Random(7)
        for _ in range(20):
            base = [[rng.randrange(-50, 51) for _ in range(5)] for _ in range(3)]
            combos = [[sum(rng.randrange(-3, 4) * b[t] for b in base) for t in range(5)] for _ in range(3)]
            rows = base + combos
            rank = fmpz_mat(rows).rank()
            out = lt.lll_reduce(rows, backend)
            assert sum(1 for r in out if not any(r)) == len(rows) - rank
            nz = lt.reduce_rows(rows, backend)
            assert len(nz) == rank and _is_lll_reduced(nz) and _same_lattice(nz, rows)

    def test_backends_agree_on_the_lattice_and_the_shortest_length(self):
        """Both backends on the same random lattices: same lattice; the first vectors' squared lengths within the LLL
        guarantee of each other (both ≤ (1/(δ − η²))^((n−1)/2)·λ₁) — and, measured, equal in most cases."""
        rng = random.Random(1)
        equal_first = 0
        for _ in range(40):
            rows = _random_relation_lattice(rng, rng.randrange(3, 7), 60)
            a, b = lt.lll_reduce(rows, "flint"), lt.lll_reduce(rows, "fpylll")
            assert _same_lattice(a, b)
            na, nb = sum(x * x for x in a[0]), sum(x * x for x in b[0])
            n = len(rows)
            bound = (1 / (lt.LLL_DELTA - lt.LLL_ETA ** 2)) ** (n - 1)
            assert na <= bound * nb and nb <= bound * na
            equal_first += na == nb
        assert equal_first >= 30


class TestRelationsOnRealColumns:
    """The relation lattices of real walk columns give the same strong form with both backends."""

    def test_log2_case_a_strong_form(self, column_a):
        """3F2(½) case A (log 2): at weight 1000 the strong form (1814 digits) is a candidate for both backends."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        lint = sc.scaled_constant(sp.log(2), 1100)
        for b in BACKENDS:
            forms = lt.relations(ic, [lint], 1100, weight=1000, backend=b)
            canon = {tuple(map(abs, p + q)) for p, q in forms}
            assert tuple(map(abs, STRONG_A[0] + STRONG_A[1])) in canon, b

    def test_column_dependences_identical_sets(self, column_a):
        """Case A's column dependences (the 532-digit near-dependence 17 − 10·c1 + c2) at every ladder weight: the
        same primitive candidate set from both backends."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        weights = [10, 15, 22, 33, 50, 75, 112, 168, 252, 378, 567, 850]
        got = {b: [(w, sorted(r)) for w, r in lt.column_relations_ladder(ic, weights, backend=b)] for b in BACKENDS}
        assert [w for w, _ in got["flint"]] == weights
        found = {b: {d for _, r in got[b] for d in r} for b in BACKENDS}
        assert (17, -10, 1) in found["flint"] or (-17, 10, -1) in found["flint"]
        assert found["flint"] == found["fpylll"]


def _source(start, direction, cmf):
    """A column source from ramanujantools (walk type 1, as the identification tests use)."""
    from test_identification_pipeline import source_for
    return source_for(start, direction, cmf=cmf)


class TestPipelineBackendParity:
    """The whole identification with each backend on real trajectories of π, ζ(3) and log 2: same reason, form, δ,
    digits.  Also proves the knob reaches the pipeline (a bad backend name raises)."""

    CASES = [
        ("pi 2F1(-1)", lambda: __import__("ramanujantools.cmf", fromlist=["pFq"]).pFq(2, 1, -1),
         (sp.Rational(1, 2), 1, sp.Rational(3, 2)), (1, 1, 2), sp.pi),
        ("pi 2F1(-1) b", lambda: __import__("ramanujantools.cmf", fromlist=["pFq"]).pFq(2, 1, -1),
         (sp.Rational(1, 2), 1, sp.Rational(3, 2)), (1, 1, 1), sp.pi),
        ("log2 3F2(1/2) case A", lambda: __import__("ramanujantools.cmf", fromlist=["pFq"]).pFq(3, 2, sp.Rational(1, 2)),
         START_A, DIR_A, sp.log(2)),
        ("zeta3 4F3(1) shard 1838", lambda: __import__("ramanujantools.cmf", fromlist=["pFq"]).pFq(4, 3, 1),
         (2, 2, -3, -4, 1, 1, -1), (4, 6, -3, -6, 3, 1, -1), sp.zeta(3)),
    ]

    @pytest.mark.timeout(600)
    @pytest.mark.parametrize("name,cmf,start,direction,constant", CASES, ids=[c[0] for c in CASES])
    def test_same_identification(self, name, cmf, start, direction, constant):
        """Reason, form, δ (to 1e-12), fit/δ depths and digits agree between the backends."""
        res = {}
        for b in BACKENDS:
            res[b] = pl.identify(_source(start, direction, cmf()), constant, pl.IdentifySettings(lll_backend=b))
        a, f = res["fpylll"], res["flint"]
        assert a.reason == f.reason == pl.Reason.IDENTIFIED, name
        assert a.form == f.form and a.joint_form == f.joint_form
        assert a.delta == pytest.approx(f.delta, abs=1e-12)
        assert (a.fit_depth, a.delta_depth) == (f.fit_depth, f.delta_depth)
        assert a.digits_fit == pytest.approx(f.digits_fit, abs=1e-9)

    def test_bad_backend_reaches_the_pipeline(self):
        """The settings' backend is used by the pipeline's LLL calls: an unknown name raises inside ``identify``."""
        with pytest.raises(ValueError, match="unknown LLL backend"):
            pl.identify(_source(START_A, DIR_A, None), sp.log(2), pl.IdentifySettings(lll_backend="nope"))

    def test_handler_passes_the_config_backend(self, monkeypatch):
        """``identification.LLL_BACKEND`` reaches the handler's settings."""
        from dreamer.configs import config
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        from ramanujantools import Position
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(3, 2, sp.Rational(1, 2))
        keys = list(cmf.matrices.keys())
        h = TrajectoryAttributesHandler.from_cmf(cmf, Position(dict(zip(keys, DIR_A))), Position(dict(zip(keys, START_A))),
                                                 constant=sp.log(2), walk_type=1)
        for b in BACKENDS:
            monkeypatch.setattr(config.identification, "LLL_BACKEND", b)
            assert h._identify_settings().lll_backend == b


def test_default_backend_is_fpylll():
    """The default stays fpylll: on Zeus (python-flint 0.8.0) the FLINT LLL is slower and changed 11 of 24 000 rows
    (r89_parity); fpylll with the FLINT integers gave identical rows and was faster. FLINT LLL is opt-in."""
    from dreamer.configs.identification import identification_config
    assert lt.DEFAULT_LLL_BACKEND == "fpylll"
    assert type(identification_config).__dataclass_fields__["LLL_BACKEND"].default == "fpylll"
