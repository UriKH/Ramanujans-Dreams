"""``System.run`` and ``system.RUN_ID``: a user-set run id is kept, so a ``REUSE_POLICY='recompute'`` run resumes."""

from typing import cast

import pytest

from dreamer.configs import config
from dreamer.configs.logging import logging_config
from dreamer.system.system import System
from dreamer.utils.logger import Logger
from dreamer.utils.schemes.searcher_scheme import SearcherModScheme


class _DummySearcher:
    def __init__(self, *args, **kwargs):
        pass

    def execute(self):
        return None


@pytest.fixture
def system(monkeypatch):
    """A System whose stages are no-ops; ``seen`` collects the RUN_ID the pipeline ran with."""
    monkeypatch.setattr(logging_config, "GENERATE_LOGS", False)
    monkeypatch.setattr(config.monitor, "ENABLED", False)
    monkeypatch.setattr(config.system, "RUN_ID", None)
    monkeypatch.setattr(Logger, "start_run", classmethod(lambda cls: None))
    sys_ = System(function_sources=[], extractor=None, analyzers=[],
                  searcher=cast(type[SearcherModScheme], _DummySearcher))
    seen = []
    monkeypatch.setattr(sys_, "_System__validate_constants", lambda _constants: [])
    monkeypatch.setattr(sys_, "_System__run_pipeline", lambda _constants: seen.append(config.system.RUN_ID))
    return sys_, seen


def test_user_set_run_id_is_kept(system, monkeypatch):
    """A RUN_ID set before ``System.run`` is the run's id (resuming a 'recompute' run), and stays set."""
    sys_, seen = system
    monkeypatch.setattr(config.system, "RUN_ID", "resume-me")
    sys_.run(constants=[])
    sys_.run(constants=[])
    assert seen == ["resume-me", "resume-me"]
    assert config.system.RUN_ID == "resume-me"


def test_unset_run_id_is_fresh_per_run(system):
    """With RUN_ID unset, every run draws its own id, and the drawn id is not left behind as a user-set one."""
    sys_, seen = system
    sys_.run(constants=[])
    assert config.system.RUN_ID is None
    sys_.run(constants=[])
    assert len(seen) == 2 and all(seen) and seen[0] != seen[1]
    assert config.system.RUN_ID is None


def test_run_id_is_logged_at_start(system, monkeypatch):
    """The run id is logged at the start, so a crashed 'recompute' run can be resumed with it."""
    sys_, seen = system
    messages = []
    orig_init = Logger.__init__

    def _record(self, msg, *args, **kwargs):
        messages.append(str(msg))
        orig_init(self, msg, *args, **kwargs)

    monkeypatch.setattr(Logger, "__init__", _record)
    sys_.run(constants=[])
    assert any(seen[0] in m and "RUN_ID" in m for m in messages)
