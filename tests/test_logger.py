"""Tests for the project ``Logger``: one console handler, the optional run log file and its rotation.

  - ``Logger`` is a singleton with exactly one console handler.
  - ``GENERATE_LOGS = False`` writes no file (also after a runtime switch-off).
  - Enabled: one file handler, parent directories created, the file is overwritten
    at the first open and recreated if deleted mid-run; a runtime switch-on appends.
  - ``start_run`` rotates the previous run's log to ``run.log.1`` and writes the
    SYSTEM STATUS section with every config group.
"""

import os

import pytest

from dreamer.configs.logging import logging_config
from dreamer.configs.system import sys_config
from dreamer.utils import logger as logger_mod
from dreamer.utils.logger import Logger


def _reset_logger_runtime_state():
    for handler in list(logger_mod.sys_logger.handlers):
        logger_mod.sys_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    Logger._instance = None
    Logger._file_handler = None
    Logger._force_overwrite_next_file_open = True
    Logger._last_generate_logs_value = bool(logging_config.GENERATE_LOGS)
    Logger.print_func = print


@pytest.fixture
def log_config(monkeypatch):
    """Set GENERATE_LOGS / LOG_FILENAME for one test (restored afterwards) and reset the logger."""
    def configure(path, enabled):
        monkeypatch.setattr(logging_config, "GENERATE_LOGS", enabled)
        monkeypatch.setattr(logging_config, "LOG_FILENAME", str(path))
        _reset_logger_runtime_state()
    yield configure
    _reset_logger_runtime_state()


def _rd_file_handlers_count():
    return sum(1 for h in logger_mod.sys_logger.handlers if getattr(h, "_rd_file_handler", False))


def _rd_console_handlers_count():
    return sum(1 for h in logger_mod.sys_logger.handlers if getattr(h, "_rd_console_handler", False))


def test_logger_is_singleton_with_one_console_handler(tmp_path, log_config):
    """Two Logger() calls return the same object (latest message) and one console handler."""
    log_config(tmp_path / "singleton.log", False)
    l1 = Logger("first")
    l2 = Logger("second")
    assert l1 is l2 and l2.msg == "second"
    assert _rd_console_handlers_count() == 1


def test_disabled_logging_writes_no_file(tmp_path, log_config, monkeypatch):
    """GENERATE_LOGS False writes nothing; switching off at runtime removes the file handler."""
    log_path = tmp_path / "disabled.log"
    log_config(log_path, False)
    Logger("message while disabled", Logger.Levels.info).log()
    assert not log_path.exists() and Logger._file_handler is None and _rd_file_handlers_count() == 0

    monkeypatch.setattr(logging_config, "GENERATE_LOGS", True)
    Logger("enabled message", Logger.Levels.info).log()
    assert _rd_file_handlers_count() == 1
    monkeypatch.setattr(logging_config, "GENERATE_LOGS", False)
    Logger("now disabled", Logger.Levels.info).log()
    assert Logger._file_handler is None and _rd_file_handlers_count() == 0
    size_before = os.path.getsize(log_path)
    Logger("still disabled", Logger.Levels.info).log()
    assert os.path.getsize(log_path) == size_before


def test_enabled_logging_one_handler_new_dirs_overwrite(tmp_path, log_config):
    """Enabled from the start: missing parents are created, one handler, an old file is overwritten."""
    log_path = tmp_path / "missing" / "nested" / "run.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("old-content\n", encoding="utf-8")
    log_config(log_path, True)
    Logger("first message", Logger.Levels.info).log()
    first_handler = Logger._file_handler
    Logger("second message", Logger.Levels.info).log()
    assert Logger._file_handler is first_handler and _rd_file_handlers_count() == 1
    content = log_path.read_text(encoding="utf-8")
    assert "first message" in content and "second message" in content and "old-content" not in content

    fresh = tmp_path / "new" / "dir" / "auto.log"
    log_config(fresh, True)
    Logger("auto-dir-message", Logger.Levels.info).log()
    assert "auto-dir-message" in fresh.read_text(encoding="utf-8")


def test_runtime_switch_on_appends(tmp_path, log_config, monkeypatch):
    """Switching GENERATE_LOGS on mid-run appends to an existing file instead of truncating it."""
    log_path = tmp_path / "toggle.log"
    log_path.write_text("seed\n", encoding="utf-8")
    log_config(log_path, False)
    Logger("disabled message", Logger.Levels.info).log()
    monkeypatch.setattr(logging_config, "GENERATE_LOGS", True)
    Logger("enabled message", Logger.Levels.info).log()
    content = log_path.read_text(encoding="utf-8")
    assert content.startswith("seed\n") and "enabled message" in content


def test_missing_log_file_is_recreated_in_same_run(tmp_path, log_config):
    """A log file deleted during a run is recreated by the next line."""
    log_path = tmp_path / "recreate.log"
    log_config(log_path, True)
    Logger.start_run()
    Logger("first message", Logger.Levels.info).log()
    os.remove(log_path)
    Logger("second message", Logger.Levels.info).log()
    assert "second message" in log_path.read_text(encoding="utf-8")


def test_start_run_rotates_previous_log(tmp_path, log_config):
    """A new run archives the previous log as run.log.1; lines of one run stay in one file."""
    log_path = tmp_path / "run.log"
    log_config(log_path, True)
    Logger.start_run()
    Logger("run-1a", Logger.Levels.info).log()
    Logger("run-1b", Logger.Levels.info).log()
    assert not (tmp_path / "run.log.1").exists()
    Logger.start_run()
    Logger("run-2", Logger.Levels.info).log()
    rotated = (tmp_path / "run.log.1").read_text(encoding="utf-8")
    current = log_path.read_text(encoding="utf-8")
    assert "run-1a" in rotated and "run-1b" in rotated and "run-2" not in rotated
    assert "run-2" in current and "run-1a" not in current


def test_start_run_writes_system_status_section(tmp_path, log_config, monkeypatch):
    """The run log starts with machine facts and every config group with its current values."""
    log_path = tmp_path / "status.log"
    log_config(log_path, True)
    monkeypatch.setattr(sys_config, "LOGGING_BUFFER_SIZE", 321)
    Logger.start_run()
    content = log_path.read_text(encoding="utf-8")
    for needle in ("SYSTEM STATUS", "cores_available=", "configurations:", "[system]", "[database]",
                   "[extraction]", "[analysis]", "[search]", "[logging]", "LOGGING_BUFFER_SIZE = 321",
                   "Registered constants to search for"):
        assert needle in content, needle


@pytest.mark.parametrize("level, flag", [
    (Logger.Levels.debug, "DEBUG_SHOW_TRACE"),
    (Logger.Levels.exception, "EXCEPTION_SHOW_TRACE"),
])
def test_show_trace_flag_attaches_traceback_only_while_handling(tmp_path, log_config, monkeypatch, level, flag):
    """The level's *_SHOW_TRACE flag attaches the traceback inside an except block only; off (default) never does."""
    log_path = tmp_path / "trace.log"
    log_config(log_path, True)
    monkeypatch.setattr(Logger, "print_func", lambda *a, **k: None)

    def log_while_handling(msg):
        try:
            raise ValueError("boom-" + msg)
        except ValueError:
            Logger(msg, level).log()

    monkeypatch.setattr(logging_config, flag, False)
    log_while_handling("flag-off")
    monkeypatch.setattr(logging_config, flag, True)
    log_while_handling("flag-on")
    Logger("no-exception", level).log()

    text = log_path.read_text()
    assert "boom-flag-off" not in text
    assert text.count("Traceback") == 1 and "ValueError: boom-flag-on" in text
    tail = text.split("ValueError: boom-flag-on", 1)[1]
    assert "no-exception" in tail and "Traceback" not in tail


def test_show_trace_flags_default_off():
    """Both trace flags default to False (no behaviour change by default)."""
    from dreamer.configs.logging import LogConfig
    assert LogConfig().DEBUG_SHOW_TRACE is False and LogConfig().EXCEPTION_SHOW_TRACE is False
