"""
:class:`ConfigManager`: one object that groups every configuration section (``config`` in ``dreamer.configs``).
"""
from .system import sys_config
from .database import db_config
from .analysis import analysis_config
from .search import search_config
from .post_process import post_process_config
from .graph import graph_config
from .extraction import extraction_config
from .logging import logging_config
from .monitor import monitor_config
from .identification import identification_config
from .configurable import Configurable
from dataclasses import is_dataclass
from difflib import get_close_matches
from typing import Dict, List, Any, Iterable


def _did_you_mean(name: str, known: Iterable[str]) -> str:
    """
    The hint of an unknown-name error.
    :param name: The unknown name.
    :param known: The valid names.
    :return: ``"; did you mean A, B?"`` with the closest valid names (case-insensitive), or ``""`` when none is close.
    """
    known = list(known)
    by_upper = {k.upper(): k for k in known}
    close = [by_upper[c] for c in get_close_matches(name.upper(), list(by_upper), n=3, cutoff=0.6)]
    return f"; did you mean {', '.join(close)}?" if close else ""


class ConfigManager:
    """
    Groups every configuration section under one object (the instance ``dreamer.configs.config``).
    Each section is the module-level singleton of its dataclass, so changing ``config.search.X`` changes
    ``search_config.X`` too. ``SECTION_ORDER`` fixes the order used for export and display.
    """
    system = sys_config
    database = db_config
    extraction = extraction_config
    analysis = analysis_config
    search = search_config
    post_process = post_process_config
    graph = graph_config
    logging = logging_config
    monitor = monitor_config
    identification = identification_config

    SECTION_ORDER = (
        "system", "database", "extraction", "analysis",
        "search", "identification", "post_process", "graph", "logging", "monitor",
    )

    def configure(self, **overrides):
        """
        Override fields of several sections at once, e.g.
        ``config.configure(system={"CONSTANTS": ["pi"]}, search={"GLOBAL_SEED": 1})``.
        Every section and field name is checked first, before anything is changed: an unknown one raises (a typo is
        never ignored). Each changed section's values are then checked (``validate``); on a bad value that section's
        fields are restored and the error is raised.
        :param overrides: ``section name -> {field name: value}``.
        :raises ValueError: For an unknown section or field name (with the closest names as a hint), or a value out of
            range (names the knob, the value and the allowed values).
        """
        for section, values in overrides.items():
            cfg = self._section(section)
            known = cfg.get_configurations() if is_dataclass(cfg) else None
            for key in values:
                if known is not None and key not in known:
                    raise ValueError(f"unknown setting {section}.{key}" + _did_you_mean(key, known))
        for section, values in overrides.items():
            cfg = self._section(section)
            before = {key: getattr(cfg, key) for key in values if hasattr(cfg, key)}
            for key, val in values.items():
                setattr(cfg, key, val)
            try:
                cfg.validate()
            except ValueError:
                for key in values:
                    if key in before:
                        setattr(cfg, key, before[key])
                    else:
                        delattr(cfg, key)
                raise

    def _section(self, name: str) -> Configurable:
        """
        The configuration section of this name.
        :param name: Section name (an attribute of the manager holding a :class:`Configurable`).
        :raises ValueError: When there is no such section (with the closest section names as a hint).
        :return: The section.
        """
        cfg = None if name.startswith("_") else getattr(self, name, None)
        if not isinstance(cfg, Configurable):
            sections = [n for n in dir(self) if not n.startswith("_") and isinstance(getattr(self, n), Configurable)]
            raise ValueError(f"unknown configuration section {name!r}" + _did_you_mean(name, sections)
                             + "; sections: " + ", ".join(self.SECTION_ORDER))
        return cfg

    def validate(self) -> List[str]:
        """
        Check every section (``Configurable.validate``); called at the start of ``System.run``, before any stage, so
        a setting changed directly on a section (not through :meth:`configure`) also fails fast.
        :raises ValueError: At the first bad value (names the knob, the value and the allowed values).
        :return: The sections' warnings (``Configurable.config_warnings``), in section order.
        """
        warnings: List[str] = []
        for name in self.SECTION_ORDER:
            section = getattr(self, name)
            section.validate()
            warnings.extend(section.config_warnings())
        return warnings

    def get_configurables(self) -> Dict[str, List[str]]:
        """
        List the field names of every section.
        :return: Mapping from section name to its field names.
        """
        return {name: getattr(self, name).get_configurations() for name in self.SECTION_ORDER}

    def export_configurations(self) -> Dict[str, Dict[str, Any]]:
        """
        Export the current values of every section (``dataclasses.asdict`` per section). Used e.g. to replay the
        main process's configuration in pool workers.
        :return: Mapping from section name to ``{field name: value}``.
        """
        return {name: getattr(self, name).export_configurations() for name in self.SECTION_ORDER}

    def export_configuration_descriptions(self) -> Dict[str, Dict[str, str]]:
        """
        Export built-in textual descriptions for each configuration field across all sections.
        :return: Mapping from section name to field-description mapping.
        """
        return {name: getattr(self, name).get_configuration_descriptions() for name in self.SECTION_ORDER}

    def export_configurations_with_metadata(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """
        Export configuration values together with per-field descriptions across all sections.
        :return: Mapping from section name to per-field metadata dictionaries.
        """
        return {name: getattr(self, name).export_configurations_with_metadata() for name in self.SECTION_ORDER}

    def iter_sections(self):
        """
        Yield configuration sections in a stable order for reproducible presentation.
        :return: Iterator of (section name, configuration object) tuples.
        """
        for section_name in self.SECTION_ORDER:
            yield section_name, getattr(self, section_name)

