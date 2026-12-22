import sympy as sp
import mpmath as mp
from typing import Union, Dict, Optional
from dreamer.utils.caching import cached_property


class Constant:
    """
    A named mathematical constant with its sympy value and a lazily computed mpmath value. Every constant created
    is registered by name in the class-level ``registry`` (a later constant with the same name replaces the
    earlier one). Hashing and equality are by name; arithmetic with another constant or an int builds a new
    registered constant.
    """
    registry: Dict[str, "Constant"] = dict()

    def __init__(
            self,
            name: str,
            value_sympy: sp.Expr,
            value_mpmath: Optional[Union[mp.mpf, mp.mpc]] = None
    ):
        """
        Creates the constant and registers it under ``name``.
        :param name: name of the constant
        :param value_sympy: sympy expression representing the constant
        :param value_mpmath: optional - mpmath expression representing the constant
            (it must be equivalent to the sympy one)
        """
        self.name = name
        self.value_sympy = value_sympy

        # Store explicit mpmath value; if not given, the cached_property below
        # will compute it lazily from the sympy expression.
        if value_mpmath is not None:
            self._explicit_mpmath = value_mpmath
        
        Constant.registry[self.name] = self

    @cached_property
    def value_mpmath(self):
        """
        The mpmath value of the constant: the explicit ``value_mpmath`` if one was given, otherwise the sympy value
        evaluated with mpmath at the current precision (computed once and cached).
        :raises ValueError: When the sympy value cannot be evaluated with mpmath.
        :return: The mpmath value of the constant.
        """
        if hasattr(self, '_explicit_mpmath'):
            return self._explicit_mpmath
        try:
            return sp.lambdify([], self.value_sympy, modules=['mpmath'])()
        except Exception as e:
            raise ValueError(f"Could not convert constant {self.name} to mpmath: {e}") from e

    def __mul__(self, other):
        """
        Builds the product constant ``self*other``.
        :param other: A constant or an int.
        :raises TypeError: When ``other`` is neither a constant nor an int.
        :return: The new (registered) constant.
        """
        if isinstance(other, Constant):
            return Constant(f'{self.name}*{other.name}', self.value_sympy * other.value_sympy)
        if isinstance(other, int):
            return Constant(f'{self.name}*{other}', self.value_sympy * other)
        raise TypeError(f"Unsupported operand for __mul__: '{type(other)}'")

    def __rmul__(self, other):
        """
        Builds the product constant ``self*other`` (multiplication is commutative).
        :param other: A constant or an int.
        :return: The new (registered) constant.
        """
        return self * other

    def __add__(self, other):
        """
        Builds the sum constant ``self+other``.
        :param other: A constant or an int.
        :raises TypeError: When ``other`` is neither a constant nor an int.
        :return: The new (registered) constant.
        """
        if isinstance(other, Constant):
            return Constant(f'{self.name}+{other.name}', self.value_sympy + other.value_sympy)
        if isinstance(other, int):
            return Constant(f'{self.name}+{other}', self.value_sympy + other)
        raise TypeError(f"Unsupported operand for __add__: '{type(other)}'")

    def __radd__(self, other):
        """
        Builds the sum constant ``self+other`` (addition is commutative).
        :param other: A constant or an int.
        :return: The new (registered) constant.
        """
        return self + other

    def __sub__(self, other):
        """
        Builds the difference constant ``self-other``.
        :param other: A constant or an int.
        :raises TypeError: When ``other`` is neither a constant nor an int.
        :return: The new (registered) constant.
        """
        if isinstance(other, Constant):
            return Constant(f'{self.name}-{other.name}', self.value_sympy - other.value_sympy)
        if isinstance(other, int):
            return Constant(f'{self.name}-{other}', self.value_sympy - other)
        raise TypeError(f"Unsupported operand for __sub__: '{type(other)}'")

    def __rsub__(self, other):
        """
        Builds the difference constant ``other-self``.
        :param other: A constant or an int.
        :raises TypeError: When ``other`` is neither a constant nor an int.
        :return: The new (registered) constant.
        """
        if isinstance(other, Constant):
            return Constant(f'{other.name}-{self.name}', other.value_sympy - self.value_sympy)
        if isinstance(other, int):
            return Constant(f'{other}-{self.name}', other - self.value_sympy)
        raise TypeError(f"Unsupported operand for __rsub__: '{type(other)}'")

    @staticmethod
    def is_registered(name: str) -> bool:
        """
        Checks if a constant is already defined.
        :param name: Name of constant to check.
        :return: True if constant was already defined, false otherwise.
        """
        return name in Constant.registry

    @staticmethod
    def available_constants():
        """
        Lists the registered constants.
        :return: A list of the names of all constants in the registry
        """
        return list(Constant.registry.keys())

    @staticmethod
    def get_constant(name: str) -> 'Constant':
        """
        Retrieve a constant from the registry.
        :param name: Name of constant to retrieve
        :raises KeyError: When no constant with this name is registered.
        :return: The constant
        """
        return Constant.registry[name]

    def __hash__(self):
        """
        Hashes the constant by its name.
        :return: The hash of the name.
        """
        return hash(self.name)

    def __eq__(self, other):
        """
        Constants are equal when their names are equal (consistent with :meth:`__hash__` and the registry, which
        keeps one constant per name), so a copy (e.g. unpickled in a worker) is the same dict key.
        :param other: The object to compare with.
        :return: True for a constant with the same name; ``NotImplemented`` for a non-constant.
        """
        if not isinstance(other, Constant):
            return NotImplemented
        return self.name == other.name

    def __repr__(self):
        """
        The constant's name, as a stable, content-based representation.
        :return: The name.
        """
        # Stable, content-based identity.  The default ``object.__repr__`` embeds
        # the memory address (``<Constant object at 0x...>``), which differs every
        # process — anything deriving state from ``str(constant)`` (e.g. a
        # reproducible RNG seed) would then be nondeterministic across runs.
        return self.name

    def __str__(self):
        """
        The constant's name.
        :return: The name.
        """
        return self.name


class JointConstant(Constant):
    """
    A *set* of constants targeted jointly (one common denominator).
    Used for simultaneous rational approximation: a trajectory row for a joint
    target is scored by the joint (common-denominator) δ of its members rather
    than by scalar δ. It is keyed like any constant, by a stable composite
    name ``joint[<m1>,<m2>,...]`` (members in the given order), so result rows
    stay flat with the composite key ``(trajectory_id, constant)``.

    ``value_sympy`` is the ``sympy.Tuple`` of the member values — the handler
    recognises a joint target by that type (it must never reach LIReC).
    """

    def __init__(self, members):
        """
        Validates the members and registers the joint target under ``joint[<m1>,<m2>,...]``.
        :param members: Two or more distinct :class:`Constant` objects (an iterable).
        :raises ValueError: For fewer than two members, duplicates, or members that are not plain constants
            (including nested joints).
        """
        members = list(members)
        if len(members) < 2:
            raise ValueError("a joint target needs at least two constants")
        if any(isinstance(m, JointConstant) or not isinstance(m, Constant) for m in members):
            raise ValueError("joint members must be plain Constant objects")
        names = [m.name for m in members]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate joint members: {names}")
        self.members = members
        super().__init__(joint_name(names), sp.Tuple(*[m.value_sympy for m in members]))

    @property
    def member_names(self):
        """
        Member constant names, in order.
        :return: The list of member names.
        """
        return [m.name for m in self.members]

    def member_values(self) -> dict:
        """
        The member values by name.
        :return: ``{member name: sympy value}`` in member order.
        """
        return {m.name: m.value_sympy for m in self.members}

    def __add__(self, other):
        """
        Arithmetic is not defined on a joint target (also bound to the other arithmetic operators).
        :param other: Ignored.
        :raises TypeError: Always.
        """
        raise TypeError("arithmetic is not defined on a joint target")

    __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __add__


def joint_name(names) -> str:
    """
    Stable composite name of a joint target, e.g. ``joint[zeta-3,zeta-4]``.
    :param names: The member names, in order.
    :return: The composite name.
    """
    return "joint[" + ",".join(names) + "]"


def is_joint_value(value) -> bool:
    """
    Whether a handler-level constant value denotes a joint target (a ``sympy.Tuple`` of member values).
    :param value: A constant's ``value_sympy``.
    :return: True for a joint target's value.
    """
    return isinstance(value, sp.Tuple)
