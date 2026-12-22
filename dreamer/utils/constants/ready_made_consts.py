"""
Ready-made constants (registered on import) and helpers that build or look up common constants.
"""
import sympy as sp
from .constant import Constant, JointConstant
from sympy.functions.special.hyper import hyper


e = Constant('e', sp.E)
pi = Constant('pi', sp.pi)
euler_gamma = Constant('euler_gamma', sp.EulerGamma)
pi_squared = Constant('pi_squared', sp.pi ** 2)
catalan = Constant('catalan', sp.Catalan)
gompertz = Constant('gompertz', -sp.exp(1) * sp.Ei(-1))

_ginzburg_num = hyper(
    (sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)),
    (sp.Rational(3, 2), sp.Rational(3, 2)),
    sp.Rational(1,4)
)
_calegary = (sp.Rational(4, 3) / sp.sqrt(3)) * _ginzburg_num
calegary = Constant('calegary', _calegary)


def zeta(n: int):
    """
    The constant ζ(n), named ``zeta-<n>``; returns the registered instance if it exists.
    :param n: The argument of ζ.
    :return: The constant.
    """
    if f'zeta-{n}' not in Constant.registry:
        return Constant(f'zeta-{n}', sp.zeta(n))
    return Constant.registry[f'zeta-{n}']


def sqrt(v: Constant | int | float):
    """
    The constant √v, named ``sqrt(<v>)``; returns the registered instance if it exists.
    :param v: A constant or a number.
    :raises TypeError: When ``v`` is neither a constant nor a number.
    :return: The constant.
    """
    if isinstance(v, Constant):
        name, value = f'sqrt({v.name})', v.value_sympy
    elif isinstance(v, float | int):
        name, value = f'sqrt({v})', v
    else:
        raise TypeError(f"Unsupported operand for sqrt: '{type(v)}'")
    if name not in Constant.registry:
        return Constant(name, sp.sqrt(value))
    return Constant.registry[name]


def power(v: Constant, n: int):
    """
    The constant vⁿ, named ``<v>^<n>``; returns the registered instance if it exists.
    :param v: The base constant.
    :param n: The exponent.
    :return: The constant.
    """
    if f'{v.name}^{n}' not in Constant.registry:
        return Constant(f'{v.name}^{n}', v.value_sympy ** n)
    return Constant.registry[f'{v.name}^{n}']


def log(n: int):
    """
    The constant log(n), named ``log-<n>``; returns the registered instance if it exists.
    :param n: The argument of the logarithm.
    :return: The constant.
    """
    if f'log-{n}' not in Constant.registry:
        return Constant(f'log-{n}', sp.log(n))
    return Constant.registry[f'log-{n}']


def joint(*members: Constant) -> JointConstant:
    """
    Joint (common-denominator) target, e.g. ``joint(zeta(3), zeta(4))``.
    Returns the registered instance when the same member list (in the same order) was built before.
    :param members: Two or more distinct plain constants.
    :raises ValueError: From :class:`JointConstant` for invalid members.
    :return: The joint target.
    """
    from .constant import joint_name
    name = joint_name([m.name for m in members])
    existing = Constant.registry.get(name)
    if isinstance(existing, JointConstant):
        return existing
    return JointConstant(members)
