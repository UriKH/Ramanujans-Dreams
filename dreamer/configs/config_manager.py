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
from typing import Dict, List, Any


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
        An unknown section name is logged as an error and skipped (not raised); field names are not validated
        (``setattr`` on the section). Each changed section's values are then checked (``validate``); on a bad value
        that section's fields are restored and the error is raised.
        :param overrides: ``section name -> {field name: value}``.
        :raises ValueError: When a value is out of range (names the knob, the value and the allowed values).
        """
        from dreamer.utils.logger import Logger
        warned = False
        for section, values in overrides.items():
            cfg = getattr(self, section, None)
            if cfg is not None:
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
            else:
                Logger(
                    f'section {section} is not defined, try: {" / ".join(self.SECTION_ORDER)}',
                    Logger.Levels.exception
                ).log()
                if not warned:
                    warned = True
                    Logger(
                        'Note that these are the builtin sections: ' + ', '.join(self.SECTION_ORDER),
                        Logger.Levels.exception
                    ).log()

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

