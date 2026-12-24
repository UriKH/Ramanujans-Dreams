"""
:class:`Configurable`: the base class of every configuration dataclass (listing, export, display and validation of
fields), and the ``require_*`` checks a section's :meth:`Configurable.validate` uses.
"""
import math
from numbers import Real
from typing import List, Dict, Any, Iterable, Optional
from dataclasses import fields, is_dataclass, asdict


def _bad(section: str, name: str, value, allowed: str) -> ValueError:
    """
    The error of a bad setting: names the knob, the bad value and what is allowed.
    :param section: Config section name (e.g. ``"search"``).
    :param name: Field name.
    :param value: The rejected value.
    :param allowed: Human-readable description of the allowed values.
    :return: The ``ValueError`` to raise.
    """
    return ValueError(f"bad setting {section}.{name} = {value!r}; allowed: {allowed}")


def require_choice(section: str, name: str, value, allowed: Iterable) -> None:
    """
    Check that ``value`` is one of ``allowed`` (exact match, case-sensitive).
    :raises ValueError: Naming the knob, the value and the allowed values.
    """
    allowed = tuple(allowed)
    if not any(value == a and type(value) is type(a) for a in allowed):
        raise _bad(section, name, value, "one of " + ", ".join(repr(a) for a in allowed))


def require_int(section: str, name: str, value, *, minimum: Optional[int] = None, allow_none: bool = False) -> None:
    """
    Check that ``value`` is an int (not a bool) ``>= minimum``, or None when ``allow_none``.
    :raises ValueError: Naming the knob, the value and the allowed values.
    """
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, int) or (minimum is not None and value < minimum):
        allowed = "an int" + (f" >= {minimum}" if minimum is not None else "") + (" or None" if allow_none else "")
        raise _bad(section, name, value, allowed)


def require_number(section: str, name: str, value, *, minimum: Optional[float] = None,
                   above: Optional[float] = None, below: Optional[float] = None, finite: bool = False) -> None:
    """
    Check that ``value`` is a real number (not a bool, not NaN) ``>= minimum``, ``> above`` and ``< below`` (each
    bound optional), and finite when ``finite``.
    :raises ValueError: Naming the knob, the value and the allowed values.
    """
    ok = not isinstance(value, bool) and isinstance(value, Real) and not math.isnan(float(value))
    ok = ok and (minimum is None or value >= minimum) and (above is None or value > above)
    ok = ok and (below is None or value < below) and (not finite or math.isfinite(float(value)))
    if not ok:
        bounds = [f">= {minimum}" if minimum is not None else "", f"> {above}" if above is not None else "",
                  f"< {below}" if below is not None else ""]
        allowed = ("a finite number" if finite else "a number") + "".join(f" {b}" for b in bounds if b)
        raise _bad(section, name, value, allowed.replace(f"> {above} <", f"> {above} and <"))


def require_increasing_ints(section: str, name: str, value) -> None:
    """
    Check that ``value`` is a non-empty tuple or list of strictly increasing positive ints.
    :raises ValueError: Naming the knob, the value and the allowed values.
    """
    ok = isinstance(value, (tuple, list)) and len(value) > 0 and all(
        isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value
    ) and all(a < b for a, b in zip(value, value[1:]))
    if not ok:
        raise _bad(section, name, value, "a non-empty tuple of strictly increasing positive ints")


class Configurable:
    """
    Mixin for the configuration dataclasses: lists, exports and displays their fields together with the
    ``metadata={"description": ...}`` text of each field. On a non-dataclass every method returns an empty result
    (``display`` returns ``str(self)``).
    """
    def validate(self) -> None:
        """
        Check the field values, so a mistyped or out-of-range setting fails at once (``config.configure`` and the
        start of ``System.run``) instead of deep inside a run. The base class checks nothing; a section overrides
        it with ``require_*`` checks of its own knobs.
        :raises ValueError: Naming the knob, the bad value and the allowed values.
        """

    def config_warnings(self) -> List[str]:
        """
        Settings that are valid but probably not what the user meant (logged once at the start of ``System.run``).
        :return: Warning texts; the base class returns none.
        """
        return []

    def get_configurations(self) -> List[str]:
        """
        List the field names.
        :return: The dataclass field names, in declaration order.
        """
        if is_dataclass(self):
            return [f.name for f in fields(self)]
        return []

    def get_configuration_descriptions(self) -> Dict[str, str]:
        """
        Return description metadata for each dataclass-backed configuration field.
        :return: Mapping from configuration field name to its built-in description text.
        """
        if not is_dataclass(self):
            return {}
        descriptions: Dict[str, str] = {}
        for f in fields(self):
            descriptions[f.name] = str(f.metadata.get("description", ""))
        return descriptions

    def export_configurations(self) -> Dict[str, Any]:
        """
        Export the field values (``dataclasses.asdict``, so nested dataclasses become dicts).
        :return: Mapping from field name to its value.
        """
        if is_dataclass(self):
            return asdict(self)
        return dict()

    def export_configurations_with_metadata(self) -> Dict[str, Dict[str, Any]]:
        """
        Export field values together with description metadata for each configuration entry.
        :return: Mapping from field name to an object containing value and description keys.
        """
        if not is_dataclass(self):
            return {}
        return {
            f.name: {
                "value": getattr(self, f.name),
                "description": str(f.metadata.get("description", "")),
            }
            for f in fields(self)
        }

    def _format_value(self, value) -> str:
        """
        Format a value for :meth:`display`, truncated to 60 characters.
        :param value: Any field value.
        :return: ``str(value)``, cut to 57 characters plus ``...`` when longer than 60.
        """
        s_val = str(value)
        if len(s_val) > 60:
            return s_val[:57] + "..."
        return s_val

    def _simple_table(self, data: list) -> str:
        """
        Render ``(name, value)`` rows as a two-column ASCII table with ``Property`` / ``Value`` headers.
        :param data: Rows of two strings each.
        :return: The table, or ``""`` when there are no rows.
        """
        if not data:
            return ""

        # Calculate column widths
        col1_w = max(len(str(row[0])) for row in data)
        col1_w = max(col1_w, len("Property"))

        col2_w = max(len(str(row[1])) for row in data)
        col2_w = max(col2_w, len("Value"))

        # Build table
        separator = f"+-{'-' * col1_w}-+-{'-' * col2_w}-+"
        header = f"| {'Property':<{col1_w}} | {'Value':<{col2_w}} |"

        lines = [separator, header, separator]
        for name, val in data:
            lines.append(f"| {name:<{col1_w}} | {val:<{col2_w}} |")
        lines.append(separator)

        return "\n".join(lines)

    def display(self) -> str:
        """
        Render the fields and their (truncated) values as an ASCII table.
        :return: The table, or ``str(self)`` for a non-dataclass.
        """
        if not is_dataclass(self):
            return str(self)

        data = []
        for f in fields(self):
            name = f.name
            value = getattr(self, name)

            # Custom formatting for better readability
            display_value = self._format_value(value)
            data.append([name, display_value])

        return self._simple_table(data)
