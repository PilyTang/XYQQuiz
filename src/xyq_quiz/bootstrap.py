"""Frozen entry point: report failures even before launcher imports succeed."""
from __future__ import annotations

import ctypes
import importlib
import os
import sys

from xyq_quiz.startup import begin_startup, close_startup, note_startup, record_startup_error, startup_log_path


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    begin_startup()
    try:
        note_startup("loading-launcher")
        launcher = importlib.import_module("xyq_quiz.launcher")
        note_startup("launcher-loaded")
        result = launcher.main(arguments)
        note_startup("exit", result)
        return result
    except Exception as error:
        record_startup_error(error)
        message = f"程序启动失败：{type(error).__name__}: {error}"
        path = startup_log_path()
        if path is not None:
            message += f"\n\n启动记录：{path}"
        if not {"--headless", "--no-dialog"}.intersection(arguments):
            if os.name == "nt" and getattr(sys, "frozen", False):
                ctypes.windll.user32.MessageBoxW(None, message, "XYQQuiz 启动失败", 0x10)
            else:
                print(message, file=sys.stderr)
        return 1
    finally:
        close_startup()


if __name__ == "__main__":
    raise SystemExit(main())
