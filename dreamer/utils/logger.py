"""
RD's logger: :class:`Logger` wraps the standard ``logging`` logger ``"RD-CMF"`` (``sys_logger``). Messages at INFO and
above go to the console (through ``Logger.print_func``, so tqdm bars are not broken); with
``logging.GENERATE_LOGS`` every level, DEBUG included, also goes to the file ``logging.LOG_FILENAME``. The run
monitor (``dreamer.utils.monitoring``) adds its own handler to copy log lines and structured events into the run's
event log.
"""
import functools
import time
import inspect
import logging
import os
import platform
import sys
import threading
from enum import Enum, auto
from contextlib import contextmanager
from typing import Callable, Dict, Tuple, Optional
from dreamer.configs.logging import logging_config


# Custom level between INFO (20) and WARNING (30) for plain messages (printed without a "[LEVEL]" prefix).
MESSAGE_LEVEL = 25
INFORM_LEVEL = 26
logging.addLevelName(MESSAGE_LEVEL, "MESSAGE")


class ColorConsoleFormatter(logging.Formatter):
    """
    Console formatter: colours each line by level (ANSI) and prefixes it with ``[LEVEL]`` (none for MESSAGE).
    """
    WHITE = '\033[0m'
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'

    LEVEL_COLORS = {
        logging.DEBUG: WHITE,
        logging.INFO: GREEN,
        MESSAGE_LEVEL: WHITE,
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: RED,
    }

    def format(self, record):
        """
        Format a record as ``<colour>[LEVEL] message<reset>``.
        :param record: The log record.
        :return: The coloured line.
        """
        color = self.LEVEL_COLORS.get(record.levelno, self.WHITE)

        # Format the prefix exactly like your original interface
        if record.levelno == MESSAGE_LEVEL:
            prefix = ""
        elif record.levelno == logging.DEBUG:
            prefix = "[DEBUG] "
        else:
            prefix = f"[{record.levelname}] "

        message = super().format(record)
        return f"{color}{prefix}{message}{self.WHITE}"


class Logger:
    """
    RD's logging interface on top of the standard ``logging`` logger ``sys_logger``.

    Usage: ``Logger(msg, Logger.Levels.info).log()``. Class-level helpers manage the run's log file
    (:meth:`start_run`), structured events for the run monitor (:meth:`event`), hang warnings (:meth:`watchdog`)
    and profiling timers (:meth:`simple_timer`, :meth:`timer_summary`).

    Note: ``__new__`` makes ``Logger`` a singleton, so every ``Logger(...)`` call returns the same object and
    overwrites its message; build and ``.log()`` a message in one expression.
    """
    timer_mapping: Dict[str, Tuple[int, float]] = dict()
    print_func: Callable = print
    _instance: Optional['Logger'] = None
    _file_handler: Optional[logging.Handler] = None
    _force_overwrite_next_file_open: bool = True
    _generate_logs_at_import: bool = bool(logging_config.GENERATE_LOGS)
    _last_generate_logs_value: bool = bool(logging_config.GENERATE_LOGS)

    class Levels(Enum):
        """
        Message levels. ``debug`` lines are written only to the log file (when ``GENERATE_LOGS``); ``message`` is
        printed without a prefix; ``fatal`` logs and exits the process with status 1.
        """
        debug = auto()
        message = auto()
        info = auto()
        warning = auto()
        exception = auto()
        fatal = auto()

    def __new__(cls, *args, **kwargs):
        """
        Return the single shared instance (created on first use).
        :param args: Ignored (passed on to ``__init__``).
        :param kwargs: Ignored (passed on to ``__init__``).
        :return: The shared ``Logger`` instance.
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, msg, level: Levels = Levels.message, condition=True):
        """
        Prepare a message for :meth:`log` (and make sure the console / file handlers match the config).
        :param msg: The message (anything with ``str``).
        :param level: A ``Logger.Levels`` member; any other value is treated as ``info``.
        :param condition: When falsy, :meth:`log` does nothing.
        """
        self.__class__._ensure_backend_configured()
        calling_frame = inspect.stack()[1]
        self.calling_function_name = calling_frame.function
        self.level = level if isinstance(level, Logger.Levels) else Logger.Levels.info
        self.msg = msg
        self.condition = condition

    @classmethod
    def _track_generate_logs_toggle(cls):
        """
        Notice a change of ``GENERATE_LOGS`` since the last call; when logging was just switched on, the next file
        open appends instead of truncating.
        """
        current_value = bool(logging_config.GENERATE_LOGS)
        if current_value != cls._last_generate_logs_value:
            if current_value:
                # Enabling logs at runtime should continue appending in the current run.
                cls._force_overwrite_next_file_open = False
            cls._last_generate_logs_value = current_value

    @classmethod
    def _get_or_create_console_handler(cls):
        """
        Return RD's console handler on ``sys_logger``, adding it (level INFO, coloured) if missing.
        :return: The console handler.
        """
        for handler in sys_logger.handlers:
            if getattr(handler, '_rd_console_handler', False):
                return handler

        console_handler = DynamicPrintHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(ColorConsoleFormatter("%(message)s"))
        setattr(console_handler, '_rd_console_handler', True)
        sys_logger.addHandler(console_handler)
        return console_handler

    @classmethod
    def _build_file_handler_mode(cls) -> str:
        """
        File mode for the next log-file open: ``'w'`` once (then the flag is cleared), else ``'a'``.
        :return: ``'w'`` or ``'a'``.
        """
        if cls._force_overwrite_next_file_open:
            cls._force_overwrite_next_file_open = False
            return 'w'
        return 'a'

    @staticmethod
    def _rotated_log_filename(base_filename: str, run_idx: int) -> str:
        """
        Archive name of an earlier run's log.
        :param base_filename: Path of the base log file.
        :param run_idx: Archive index (1, 2, ...).
        :return: ``<base_filename>.<run_idx>``.
        """
        return f"{base_filename}.{run_idx}"

    @classmethod
    def _next_run_index(cls, base_filename: str) -> int:
        """
        Lowest archive index whose file does not exist yet.
        :param base_filename: Path of the base log file.
        :return: The first free index, starting at 1.
        """
        run_idx = 1
        while os.path.exists(cls._rotated_log_filename(base_filename, run_idx)):
            run_idx += 1
        return run_idx

    @classmethod
    def _rotate_base_log(cls, base_filename: str) -> None:
        """Archive ``base_filename`` as ``base_filename.<n>`` (the lowest free ``n``).

        Safe when several runs start at once in the same folder (R35): the base log is first
        moved to a name of this process's own with an atomic rename, so only one run takes
        it (the others see it gone and skip); the archive name is then claimed with
        ``os.link``, which fails instead of overwriting when another run took that index.
        No run crashes, and no archive is overwritten.

        :param base_filename: Absolute path of the base log file.
        """
        own = f"{base_filename}.rotating-{os.getpid()}"
        try:
            os.rename(base_filename, own)
        except FileNotFoundError:
            return                                    # another run archived it meanwhile
        run_idx = cls._next_run_index(base_filename)
        while True:
            target = cls._rotated_log_filename(base_filename, run_idx)
            try:
                os.link(own, target)                  # atomic; never replaces an existing archive
            except FileExistsError:
                run_idx += 1
                continue
            except OSError:                           # no hard links on this file system
                if os.path.exists(target):
                    run_idx += 1
                    continue
                os.replace(own, target)
                return
            os.unlink(own)
            return

    @classmethod
    def start_run(cls):
        """
        Mark the start of a new ``System.run``: set up the console handler and, inside a batch job, log the
        resources the run sizes itself to. With ``GENERATE_LOGS``, archive an existing ``LOG_FILENAME`` as
        ``LOG_FILENAME.<n>``, open a fresh log file and write a system-status block (host, allocation, every
        config value with its description); without it, close any open log file.
        """
        cls._track_generate_logs_toggle()
        cls._get_or_create_console_handler()
        cls._announce_batch_allocation()

        if not logging_config.GENERATE_LOGS:
            cls._remove_file_handler()
            return

        desired_filename = os.path.abspath(logging_config.LOG_FILENAME)
        cls._remove_file_handler()

        if os.path.exists(desired_filename):
            cls._rotate_base_log(desired_filename)

        # The base log was just archived, so append mode starts a fresh file; if another run
        # started in the same folder at the same moment and created it already, append mode
        # shares it instead of truncating that run's log.
        cls._force_overwrite_next_file_open = False
        cls._ensure_file_handler()
        cls._log_system_status()

    @classmethod
    def _announce_batch_allocation(cls):
        """Inside a PBS/Slurm job, state the resources the run will size itself to.

        Batch nodes may not confine a job, so the machine's cores/memory can far
        exceed the job's share; saying which numbers are used makes a wrong
        sizing visible at the top of the job log.
        """
        try:
            from dreamer.utils.allocation import describe, scheduler
            if scheduler() is not None:
                sys_logger.info(f"Batch job resources: {describe()}")
        except Exception as e:  # diagnostics must never break a run
            sys_logger.debug(f"batch allocation unavailable: {e}")

    @classmethod
    def _log_system_status(cls):
        """
        Write a run-start diagnostics block (cores, allocation, OS, every configuration value with its description)
        at DEBUG level, i.e. to the log file only. Does nothing without ``GENERATE_LOGS``.
        """
        if not logging_config.GENERATE_LOGS:
            return

        from dreamer.configs import config

        os_name = platform.system() or "Unknown"
        architecture = platform.machine() or platform.architecture()[0]
        cpu_count = os.cpu_count()

        sys_logger.debug("========== SYSTEM STATUS ==========")
        sys_logger.debug(f"cores_available={cpu_count if cpu_count is not None else 'Unknown'}")
        try:
            from dreamer.utils.allocation import describe
            sys_logger.debug(f"allocation: {describe()}")
        except Exception as e:  # diagnostics must never break a run
            sys_logger.debug(f"allocation: <unavailable: {e}>")
        sys_logger.debug(f"os={os_name}")
        sys_logger.debug(f"architecture={architecture}")
        sys_logger.debug("configurations:")

        for section_name, section_cfg in config.iter_sections():
            sys_logger.debug(f"  [{section_name}]")
            for entry_name, entry in section_cfg.export_configurations_with_metadata().items():
                formatted_value = repr(entry["value"])
                description = entry["description"]
                if description:
                    sys_logger.debug(f"    {entry_name} = {formatted_value}  # {description}")
                else:
                    sys_logger.debug(f"    {entry_name} = {formatted_value}")

    @classmethod
    def _ensure_file_handler(cls):
        """
        Make sure a DEBUG-level file handler writes to ``LOG_FILENAME`` (creating its directory). Keeps the current
        handler when it already writes to that existing file; replaces it when the name changed; recreates a
        deleted file in append mode.
        """
        desired_filename = os.path.abspath(logging_config.LOG_FILENAME)
        log_dir = os.path.dirname(desired_filename)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        recover_missing_file = False

        if cls._file_handler is not None:
            current_filename = getattr(cls._file_handler, 'baseFilename', None)
            if current_filename is not None:
                current_filename = os.path.abspath(str(current_filename))
            if current_filename == desired_filename and os.path.exists(desired_filename):
                return
            if current_filename == desired_filename and not os.path.exists(desired_filename):
                recover_missing_file = True
            sys_logger.removeHandler(cls._file_handler)
            cls._file_handler.close()
            cls._file_handler = None

        if recover_missing_file:
            # Same run + deleted file => recreate and keep appending semantics.
            cls._force_overwrite_next_file_open = False

        file_handler = logging.FileHandler(desired_filename, mode=cls._build_file_handler_mode())
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter('%(asctime)s | %(levelname)-8s | %(filename)s:%(funcName)s | %(message)s')
        file_handler.setFormatter(file_formatter)
        setattr(file_handler, '_rd_file_handler', True)
        sys_logger.addHandler(file_handler)
        cls._file_handler = file_handler

    @classmethod
    def _remove_file_handler(cls):
        """
        Detach and close the log-file handler, if any.
        """
        if cls._file_handler is None:
            return
        sys_logger.removeHandler(cls._file_handler)
        cls._file_handler.close()
        cls._file_handler = None

    @classmethod
    def _ensure_backend_configured(cls):
        """
        Bring the handlers in line with the current config: console handler always; file handler on or off
        following ``GENERATE_LOGS`` (checked on every message, so the flag may change at run time).
        """
        cls._track_generate_logs_toggle()
        cls._get_or_create_console_handler()

        if logging_config.GENERATE_LOGS:
            cls._ensure_file_handler()
        else:
            cls._remove_file_handler()

    def log(self, msg_prefix='', in_function: bool = False, add_stack_trace: bool = False):
        """
        Log the message at its level (nothing when ``condition`` is falsy). ``debug`` is written only with
        ``GENERATE_LOGS``; ``fatal`` logs at CRITICAL with the stack and exits the process (``exit(1)``).
        :param msg_prefix: Text put before the message (e.g. ``'\n'``).
        :param in_function: Append `` in <name of the function that created the Logger>``.
        :param add_stack_trace: Attach the current exception's traceback (``debug`` and ``exception`` levels). Without
        it, the traceback is still attached while an exception is being handled when ``logging.DEBUG_SHOW_TRACE``
        (``debug``) or ``logging.EXCEPTION_SHOW_TRACE`` (``exception``) is on.
        """
        self.__class__._ensure_backend_configured()
        if not self.condition:
            return

        final_msg = f"{msg_prefix}{self.msg}"
        if in_function:
            final_msg += f' in {self.calling_function_name}'

        match self.level:
            case Logger.Levels.debug:
                if logging_config.GENERATE_LOGS:
                    sys_logger.debug(
                        final_msg, exc_info=self._attach_trace(add_stack_trace, logging_config.DEBUG_SHOW_TRACE)
                    )
            case Logger.Levels.message:
                sys_logger.log(MESSAGE_LEVEL, final_msg)
            case Logger.Levels.info:
                sys_logger.info(final_msg)
            case Logger.Levels.warning:
                sys_logger.warning(final_msg)
            case Logger.Levels.exception:
                sys_logger.error(
                    final_msg, exc_info=self._attach_trace(add_stack_trace, logging_config.EXCEPTION_SHOW_TRACE)
                )
            case Logger.Levels.fatal:
                sys_logger.critical(f"{final_msg} in {self.calling_function_name} -> exiting", exc_info=True)
                exit(1)

    @staticmethod
    def _attach_trace(add_stack_trace: bool, show_trace_flag: bool) -> bool:
        """
        Decide whether a log line gets the current exception's traceback.
        :param add_stack_trace: The caller asked for the traceback explicitly.
        :param show_trace_flag: The level's config flag (``DEBUG_SHOW_TRACE`` / ``EXCEPTION_SHOW_TRACE``).
        :return: True when asked explicitly, or when the flag is on and an exception is being handled.
        """
        return bool(add_stack_trace) or (bool(show_trace_flag) and sys.exc_info()[0] is not None)

    @staticmethod
    def log_exec(func):
        """
        Decorator: log entry to and exit from ``func`` (with its run time) at debug level.
        :param func: The function to wrap.
        :raises Exception: When ``func`` is not callable.
        :return: The wrapped function.
        """
        if not callable(func):
            raise Exception('Function is not callable, bad decorator')

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            """Call ``func`` between an entry and an exit debug line."""
            Logger(f'-> Entered: {func.__name__}', Logger.Levels.debug).log()
            start = time.time()
            res = func(*args, **kwargs)
            end = time.time()
            Logger(f'<- Exited: {func.__name__} [in {end - start:.6f} seconds]', Logger.Levels.debug).log()
            return res

        return wrapper

    @staticmethod
    def buffer_print(total: int, text: str, char: str):
        """
        Centre ``text`` in a banner of ``char`` of width ``total``, e.g. ``==== Title ====``.
        :param total: Banner width (e.g. ``system.LOGGING_BUFFER_SIZE``).
        :param text: The title.
        :param char: Fill character.
        :return: The banner line.
        """
        txt_len = len(text) + 2
        t = int((total - txt_len) / 2)
        if txt_len + 2 * t != total:
            return f'{char * t} {text} {char * (t + 1)}'
        return f'{char * t} {text} {char * t}'

    @classmethod
    @contextmanager
    def simple_timer(cls, label):
        """
        Context manager timing its block. With ``logging.PROFILE`` it writes one debug line per block (log file
        only); with ``logging.PROFILE_SUMMARY`` it adds the time to ``timer_mapping`` for :meth:`timer_summary`.
        :param label: Name of the timed block.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            cls._ensure_backend_configured()
            if logging_config.PROFILE:
                sys_logger.debug(f"TIMER | {label}: {end - start:.6f} seconds")
            if logging_config.PROFILE_SUMMARY:
                n, s = cls.timer_mapping.get(label, (0, 0.0))
                cls.timer_mapping[label] = (n + 1, s + (end - start))

    @classmethod
    @contextmanager
    def watchdog(cls, label, threshold_seconds, *, detail=None, repeat=True):
        """Warn while a wrapped procedure is *still running* past a threshold.

        Unlike :meth:`simple_timer` (which logs only after the block returns),
        this spawns a monitoring-only daemon thread that emits a WARNING the
        moment the wrapped block has been running for ``threshold_seconds`` —
        so a true hang is reported even though the call never returns.  When the run
        monitor is active in this process it watches the block (one deadline heap, no
        thread); otherwise a thread is started per call.  This is
        the intended way to locate a stall (e.g. a stuck trajectory walk /
        LIReC identify): the warning carries ``detail`` so the user knows which
        trajectory / shard to inspect.

        The thread performs no computation (it sleeps on an
        :class:`threading.Event`), so it is consistent with the project's
        "no multithreading for CPU work" directive.

        :param label: Short description of the wrapped procedure.
        :param threshold_seconds: Seconds of runtime after which to warn.  A
            falsy or non-positive value (or ``WATCHDOG_ENABLED=False``) makes
            this a no-op with zero overhead.
        :param detail: Optional extra context appended to the warning.  May be
            a string, or a **callable** returning a string — the callable is
            invoked only if the watchdog actually fires, so building an
            expensive descriptor costs nothing on the happy path.
        :param repeat: When ``True`` (default) re-warn every
            ``threshold_seconds`` while the block is still running; when
            ``False`` warn once and stay silent.
        """
        if (
            not logging_config.WATCHDOG_ENABLED
            or not threshold_seconds
            or threshold_seconds <= 0
        ):
            yield
            return

        # With the run monitor active in this process (main or pool worker), its
        # single deadline heap watches the block — no thread per call.
        from dreamer.utils import monitoring
        with monitoring.watch(label, threshold_seconds, detail=detail, repeat=repeat) as handled:
            if handled:
                yield
                return

        done = threading.Event()
        start = time.perf_counter()

        def monitor():
            """Warn every ``threshold_seconds`` (once when not ``repeat``) until the block ends."""
            while not done.wait(threshold_seconds):
                elapsed = time.perf_counter() - start
                try:
                    msg = detail() if callable(detail) else detail
                except Exception as e:  # never let the monitor crash the run
                    msg = f"<detail error: {e}>"
                cls(
                    f"[watchdog] {label} still running after {elapsed:.0f}s"
                    + (f" — {msg}" if msg else ""),
                    cls.Levels.warning,
                ).log()
                if not repeat:
                    break

        threading.Thread(
            target=monitor, daemon=True, name=f"watchdog:{label}"
        ).start()
        try:
            yield
        finally:
            done.set()

    @classmethod
    def event(cls, kind: str, msg: str, level: "Logger.Levels" = None, **fields):
        """Log a **structured event**: a normal log line (console / run.log) that the
        run monitor also records as ``kind`` with ``fields`` in its event log.

        :param kind: Machine-readable event type (``pool_created``, ``worker_died`` ...).
        :param msg: Human-readable message.
        :param level: ``Logger.Levels`` member (default ``info``).
        :param fields: JSON-friendly structured data.
        """
        cls._ensure_backend_configured()
        level = level or cls.Levels.info
        levelno = {
            cls.Levels.debug: logging.DEBUG, cls.Levels.message: MESSAGE_LEVEL,
            cls.Levels.info: logging.INFO, cls.Levels.warning: logging.WARNING,
            cls.Levels.exception: logging.ERROR, cls.Levels.fatal: logging.CRITICAL,
        }.get(level, logging.INFO)
        # No GENERATE_LOGS gate (unlike debug lines): the handlers filter by level
        # (console INFO+, run.log only when enabled), and the run monitor keeps
        # every structured event.
        sys_logger.log(levelno, msg, extra={"event": kind, "fields": fields})

    @classmethod
    def timer_summary(cls):
        """
        With ``logging.PROFILE_SUMMARY``, write the count and mean time of every :meth:`simple_timer` label at debug
        level (log file only). ``System`` calls it after the analysis stage.
        """
        cls._ensure_backend_configured()
        if not logging_config.PROFILE_SUMMARY:
            return
        cls('\n======= profile summary ======', cls.Levels.debug).log()
        for label, (n, s) in cls.timer_mapping.items():
            cls(f"{label}: {n} runs, avg time: {s / n:.6f} seconds", cls.Levels.debug).log()


class DynamicPrintHandler(logging.Handler):
    """
    A custom logging handler that routes messages through whatever function
    is currently assigned to Logger.print_func (e.g., standard print or tqdm.write).
    """
    def emit(self, record):
        """
        Format the record and print it with ``Logger.print_func``.
        :param record: The log record.
        """
        try:
            msg = self.format(record)
            Logger.print_func(msg)
        except Exception:
            self.handleError(record)


# Handle configurations and definitions
sys_logger = logging.getLogger("RD-CMF")
sys_logger.setLevel(logging.DEBUG)
sys_logger.propagate = False
