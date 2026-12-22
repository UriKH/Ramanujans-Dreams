"""Tests for ``CatchErrorInModule``: whether the stack trace is printed follows
``sys_config.MODULE_ERROR_SHOW_TRACE`` at the time of the error, not at import (R72 C4)."""

import pytest

from dreamer.configs import sys_config
from dreamer.utils.schemes import module as module_mod
from dreamer.utils.schemes.module import CatchErrorInModule


class _Stage:
    @CatchErrorInModule()
    def run(self):
        raise RuntimeError("boom")

    @CatchErrorInModule(with_trace=False)
    def run_no_trace(self):
        raise RuntimeError("boom")


@pytest.fixture
def traces(monkeypatch):
    calls = []
    monkeypatch.setattr(module_mod.traceback, "print_exc", lambda *a, **k: calls.append(1))
    return calls


@pytest.mark.parametrize("show", [True, False])
def test_trace_follows_config_set_after_decoration(monkeypatch, traces, show):
    """Changing ``MODULE_ERROR_SHOW_TRACE`` after the class is defined takes effect; the error is still caught."""
    monkeypatch.setattr(sys_config, "MODULE_ERROR_SHOW_TRACE", show)
    assert _Stage().run() is None
    assert len(traces) == int(show)


def test_explicit_with_trace_overrides_config(monkeypatch, traces):
    """An explicit ``with_trace`` wins over the config."""
    monkeypatch.setattr(sys_config, "MODULE_ERROR_SHOW_TRACE", True)
    assert _Stage().run_no_trace() is None
    assert traces == []
