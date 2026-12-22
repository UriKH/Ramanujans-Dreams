"""
Configuration of RD's logger (``config.logging``): log file, stack traces, profiling timers and hang watchdogs.
"""
from dataclasses import dataclass, field
from .configurable import Configurable


@dataclass
class LogConfig(Configurable):
    """
    Logging configuration (the module-level instance is ``logging_config``, also ``config.logging``); read by
    :class:`dreamer.utils.logger.Logger`.
    """
    PROFILE: bool = field(
        default=False,
        metadata={"description": "Write one debug line per Logger.simple_timer block (debug lines go to the log file only, so this needs GENERATE_LOGS)."},
    )
    PROFILE_SUMMARY: bool = field(
        default=False,
        metadata={"description": "Accumulate Logger.simple_timer times per label and write their count and mean (debug level, log file only) when Logger.timer_summary runs; System calls it after the analysis stage."},
    )
    GENERATE_LOGS: bool = field(
        default=False,
        metadata={"description": "Write a log file (LOG_FILENAME) with every level, DEBUG included. Without it, debug messages are dropped and only the console (INFO and above) gets output."},
    )
    LOG_FILENAME: str = field(
        default="run.log",
        metadata={"description": "Path of the log file (relative to the working directory). At each System.run an existing file is archived as LOG_FILENAME.<n> and a fresh one started."},
    )
    EXCEPTION_SHOW_TRACE: bool = field(
        default=False,
        metadata={"description": "Attach the traceback to every exception-level log line written while an exception is being handled (Logger.log; also the deprecated Searchable trajectory computation)."},
    )
    DEBUG_SHOW_TRACE: bool = field(
        default=False,
        metadata={"description": "Attach the traceback to every debug-level log line written while an exception is being handled (Logger.log; debug lines go to the log file only, so this needs GENERATE_LOGS)."},
    )
    WATCHDOG_ENABLED: bool = field(
        default=True,
        metadata={"description": "Warn while a watched procedure is still running past its threshold (hang detection; Logger.watchdog). False turns every watchdog off."},
    )
    WATCHDOG_TRAJECTORY_SECONDS: float = field(
        default=300.0,
        metadata={"description": "Seconds after which a still-running per-trajectory Tier-1 computation (walk + identification + delta) triggers a watchdog warning (repeated every period)."},
    )
    WATCHDOG_ATTRIBUTE_SECONDS: float = field(
        default=120.0,
        metadata={"description": "Seconds after which a still-running single trajectory attribute (e.g. asymptotics) triggers a watchdog warning."},
    )


logging_config: LogConfig = LogConfig()
