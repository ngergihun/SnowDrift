"""Logging for SnowDrift.

Every module logs to its own logger, `logging.getLogger(__name__)`, and
leaves the output to the app: `setup_logging()` sends the records to a
rotating log file per user and to the console. It also logs what would
otherwise only reach the console, or nothing: uncaught exceptions of the main
thread, of other threads and of Qt slots, Python warnings, and Qt's own
messages.

The log folder is ~/.snowdrift/logs, or the folder named by the environment
variable SNOWDRIFT_LOG_DIR. The file keeps DEBUG and up; the console INFO
and up.
"""

import logging
import logging.handlers
import os
import platform
import sys
import threading
from pathlib import Path

LOG_DIR_ENV = "SNOWDRIFT_LOG_DIR"
LOG_FILE_NAME = "snowdrift.log"
# snowdrift.log and up to 10 older files of 5 MB each.
MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 10
FILE_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-8s [%(threadName)s] %(name)s: %(message)s"
CONSOLE_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
# Third-party loggers that are chatty below WARNING.
QUIET_LOGGERS = ("matplotlib", "PIL", "pyqtgraph", "asyncio", "parso", "h5py", "numexpr")

log = logging.getLogger("snowdrift")

# What setup_logging() changed, so that reset_logging() can undo it.
_handlers = []
_log_file = None
_previous_hooks = None
_qt_handler = None


def default_log_dir():
    """The log folder: SNOWDRIFT_LOG_DIR if set, else ~/.snowdrift/logs."""
    configured = os.environ.get(LOG_DIR_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".snowdrift" / "logs"


def is_set_up():
    """Whether setup_logging() has been called (and not undone)."""
    return _previous_hooks is not None


def log_file():
    """The file setup_logging() logs to, or None (not set up, or not writable)."""
    return _log_file


def log_dir():
    """The folder of the log file; the default folder if there is none."""
    return _log_file.parent if _log_file is not None else default_log_dir()


class _ConsoleHandler(logging.StreamHandler):
    """Console output that never fails on characters the console cannot show
    (such as µ on a Windows console)."""

    def format(self, record):
        text = super().format(record)
        encoding = getattr(self.stream, "encoding", None) or "utf-8"
        try:
            return text.encode(encoding, "backslashreplace").decode(encoding)
        except LookupError:
            return text


def setup_logging(directory=None, *, console_level=logging.INFO, file_level=logging.DEBUG):
    """Log to the console and to a rotating file in `directory` (default:
    default_log_dir()). Safe to call again: it replaces its own handlers.
    Returns the log file, or None if it cannot be written (then the console
    only)."""
    global _log_file
    root = logging.getLogger()
    _remove_handlers(root)
    root.setLevel(min(console_level, file_level))

    if sys.stderr is not None:  # None without a console (pythonw)
        console = _ConsoleHandler(sys.stderr)
        console.setLevel(console_level)
        console.setFormatter(logging.Formatter(CONSOLE_FORMAT, "%H:%M:%S"))
        _add_handler(root, console)

    _log_file = None
    folder = Path(directory) if directory is not None else default_log_dir()
    path = folder / LOG_FILE_NAME
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
        )
    except OSError as error:
        log.warning("No log file: %s cannot be written (%s)", path, error)
    else:
        handler.setLevel(file_level)
        handler.setFormatter(logging.Formatter(FILE_FORMAT, "%Y-%m-%d %H:%M:%S"))
        _add_handler(root, handler)
        _log_file = path

    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.captureWarnings(True)
    _install_exception_hooks()
    _install_qt_message_handler()
    log.info(
        "Logging started: Python %s on %s, log file %s",
        platform.python_version(), platform.platform(), _log_file or "none",
    )
    return _log_file


def reset_logging():
    """Undo setup_logging(): remove its handlers and restore the exception
    hooks and Qt's message handler."""
    global _log_file, _previous_hooks, _qt_handler
    _remove_handlers(logging.getLogger())
    _log_file = None
    logging.captureWarnings(False)
    if _previous_hooks is not None:
        sys.excepthook, threading.excepthook = _previous_hooks
        _previous_hooks = None
    if _qt_handler is not None:
        from PySide6.QtCore import qInstallMessageHandler

        qInstallMessageHandler(None)
        _qt_handler = None


def _add_handler(root, handler):
    root.addHandler(handler)
    _handlers.append(handler)


def _remove_handlers(root):
    while _handlers:
        handler = _handlers.pop()
        root.removeHandler(handler)
        handler.close()


def log_uncaught(exc_type, exc_value, exc_traceback):
    """sys.excepthook: log an uncaught exception, with its traceback. Also
    called by PySide6 for exceptions raised in slots and event handlers."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    log.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))


def log_uncaught_in_thread(args):
    """threading.excepthook: log an uncaught exception of a thread."""
    if issubclass(args.exc_type, SystemExit):
        return
    name = args.thread.name if args.thread is not None else "unknown"
    log.critical(
        "Uncaught exception in thread %s", name,
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )


def _install_exception_hooks():
    global _previous_hooks
    if _previous_hooks is None:
        _previous_hooks = (sys.excepthook, threading.excepthook)
    sys.excepthook = log_uncaught
    threading.excepthook = log_uncaught_in_thread


def _install_qt_message_handler():
    """Send Qt's own debug output and warnings to the "qt" logger."""
    global _qt_handler
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except ImportError:
        return
    qt_log = logging.getLogger("qt")
    levels = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }

    def handler(kind, _context, message):
        qt_log.log(levels.get(kind, logging.WARNING), "%s", message)

    # Kept referenced: Qt calls it for as long as the app runs.
    _qt_handler = handler
    qInstallMessageHandler(handler)
