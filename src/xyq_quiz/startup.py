"""Standard-library-only logging before frozen dependencies are loaded."""
from __future__ import annotations

from datetime import datetime
import faulthandler
import logging
import os
from pathlib import Path
import sys
import tempfile

_logger = logging.getLogger("xyq_quiz.startup")
_logger.propagate = False
_handler: logging.FileHandler | None = None
_previous_hook = None
_fault_handler_enabled = False


def begin_startup(*, log_root: Path | None = None, capture_faults: bool = True) -> Path | None:
    global _handler, _previous_hook, _fault_handler_enabled
    if _handler is not None:
        return startup_log_path()
    if log_root is None and not getattr(sys, "frozen", False):
        return None
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    roots = [log_root] if log_root is not None else [base / "XYQQuiz" / "startup-logs",
                                                   Path(tempfile.gettempdir()) / "XYQQuiz" / "startup-logs"]
    for root in roots:
        try:
            root.mkdir(parents=True, exist_ok=True)
            path = root / f"startup-{datetime.now():%Y%m%d-%H%M%S-%f}-{os.getpid()}.log"
            handler = logging.FileHandler(path, encoding="utf-8")
        except OSError:
            continue
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        _handler = handler
        _logger.addHandler(handler)
        _logger.setLevel(logging.INFO)
        _previous_hook = sys.excepthook
        sys.excepthook = _exception_hook
        _logger.info("bootstrap pid=%s executable=%s", os.getpid(), sys.executable)
        if capture_faults:
            try:
                faulthandler.enable(file=handler.stream, all_threads=True)
                _fault_handler_enabled = True
            except (OSError, RuntimeError):
                pass
        # Limit retained starts; a still-open Windows log is left alone.
        for previous in sorted(root.glob("startup-*.log"), reverse=True)[20:]:
            try:
                previous.unlink()
            except OSError:
                pass
        return path
    return None


def startup_log_path() -> Path | None:
    return Path(_handler.baseFilename) if _handler is not None else None


def note_startup(phase: str, detail: object = "") -> None:
    if _handler is not None:
        try:
            _logger.info("phase=%s %s", phase, detail)
            _handler.flush()
        except OSError:
            pass


def record_startup_error(error: BaseException) -> None:
    if _handler is not None:
        try:
            _logger.error("startup failure", exc_info=(type(error), error, error.__traceback__))
            _handler.flush()
        except OSError:
            pass


def _exception_hook(kind, error, trace) -> None:
    if _handler is not None:
        try:
            _logger.error("uncaught startup exception", exc_info=(kind, error, trace))
            _handler.flush()
        except OSError:
            pass
    if _previous_hook is not None:
        _previous_hook(kind, error, trace)


def close_startup() -> None:
    global _handler, _previous_hook, _fault_handler_enabled
    if _handler is None:
        return
    if _fault_handler_enabled:
        faulthandler.disable()
    if sys.excepthook is _exception_hook:
        sys.excepthook = _previous_hook
    _previous_hook = None
    _fault_handler_enabled = False
    _logger.removeHandler(_handler)
    try:
        _handler.close()
    except OSError:
        pass
    finally:
        _handler = None
