"""Tests for the Constant registry, value computation and arithmetic."""
import mpmath
import sympy as sp
import pytest

from dreamer.utils.constants.constant import Constant


@pytest.fixture(autouse=True)
def _clean_registry():
    """Snapshot and restore the Constant registry between tests."""
    snapshot = dict(Constant.registry)
    yield
    Constant.registry.clear()
    Constant.registry.update(snapshot)


def test_registry():
    """Static constants are registered on import; zeta/log/sqrt register once under their names (the same object
    on re-creation); an unknown name is a KeyError."""
    import dreamer  # noqa: F401 — triggers registration
    from dreamer import log, sqrt, zeta

    for name in ("e", "pi", "euler_gamma", "pi_squared", "catalan", "gompertz"):
        assert Constant.is_registered(name), f"{name} not registered"
    assert zeta(3) is Constant.get_constant("zeta-3") and zeta(3).name == zeta(3).name
    assert log(2) is Constant.get_constant("log-2")
    sqrt(2)
    assert Constant.is_registered("sqrt(2)")
    with pytest.raises(KeyError):
        Constant.get_constant("nonexistent_constant_xyz")


def test_value_mpmath():
    """value_mpmath matches known digits; an explicit mpmath value given at construction is used as is."""
    with mpmath.workdps(50):
        for name, expr, ref in (("e", sp.E, mpmath.e), ("pi", sp.pi, mpmath.pi),
                                ("euler_gamma", sp.EulerGamma, mpmath.euler), ("catalan", sp.Catalan, mpmath.catalan)):
            assert mpmath.almosteq(Constant(f"_test_{name}", expr).value_mpmath, +ref, 1e-40), name
        explicit = mpmath.mpf("3.14")
        assert Constant("_test_explicit", sp.pi, value_mpmath=explicit).value_mpmath == explicit


def test_value_mpmath_no_infinite_recursion():
    """Regression: the old cached_property recursed infinitely."""
    with mpmath.workdps(50):
        assert mpmath.almosteq(Constant("_test_no_recurse", sp.E).value_mpmath, mpmath.e, 1e-30)


def test_arithmetic():
    """*, + and − of constants (and constant × int) give the right value; a float operand is a TypeError."""
    a, b = Constant("_ta", sp.Integer(10)), Constant("_tb", sp.Integer(3))
    assert (a * b).value_sympy == 30
    assert (a * 3).value_sympy == 30
    assert (a + b).value_sympy == 13
    assert (a - b).value_sympy == 7
    with pytest.raises(TypeError):
        a * 3.14


def test_calegary_registered_under_its_name():
    """The ready-made 3F2 form of L(2, χ−3) is registered as 'calegary', its documented name (R72 I8)."""
    from dreamer import calegary
    assert calegary.name == "calegary"
    assert Constant.get_constant("calegary") is calegary


def test_sqrt_and_power_register_once():
    """sqrt() and power() return the registered instance on a repeated call instead of re-registering (R72 I8)."""
    from dreamer import pi, power, sqrt
    assert sqrt(2) is sqrt(2) is Constant.get_constant("sqrt(2)")
    assert sqrt(pi) is sqrt(pi) is Constant.get_constant("sqrt(pi)")
    assert power(pi, 3) is power(pi, 3) is Constant.get_constant("pi^3")
    assert power(pi, 3).value_sympy == sp.pi ** 3


def test_value_mpmath_failed_conversion_raises():
    """A sympy value mpmath cannot evaluate raises a ValueError naming the constant instead of returning 0
    (R72 I9)."""
    c = Constant("_test_unconvertible", sp.Function("f")(1))   # undefined function: lambdify fails
    with pytest.raises(ValueError, match="_test_unconvertible"):
        c.value_mpmath


def test_same_name_constants_are_equal_keys():
    """Two instances with the same name (e.g. one unpickled in a worker) are equal and the same dict key,
    consistent with hashing by name; other names and non-constants are not equal (R72 I10)."""
    import pickle
    a = Constant("_test_eq", sp.pi)
    b = pickle.loads(pickle.dumps(a))
    assert b is not a and a == b and hash(a) == hash(b)
    assert {a: 1}[b] == 1 and len({a, b}) == 1
    assert a != Constant("_test_eq_other", sp.pi)
    assert a != "_test_eq"
