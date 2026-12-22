"""
:class:`Configurable`: the base class of every configuration dataclass (listing, export and display of fields).
"""
from typing import List, Dict, Any
from dataclasses import fields, is_dataclass, asdict


class Configurable:
    """
    Mixin for the configuration dataclasses: lists, exports and displays their fields together with the
    ``metadata={"description": ...}`` text of each field. On a non-dataclass every method returns an empty result
    (``display`` returns ``str(self)``).
    """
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
