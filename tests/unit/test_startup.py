from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from xyq_quiz import bootstrap, startup


@pytest.fixture(autouse=True)
def clean_startup():
    startup.close_startup()
    yield
    startup.close_startup()


def test_dependency_import_failure_is_saved_before_launcher_exists(tmp_path, monkeypatch):
    original_hook = sys.excepthook
    def begin():
        return startup.begin_startup(log_root=tmp_path, capture_faults=False)
    def missing(_name):
        raise ImportError("DLL load failed: unavailable native dependency")
    monkeypatch.setattr(bootstrap, "begin_startup", begin)
    monkeypatch.setattr(bootstrap.importlib, "import_module", missing)
    assert bootstrap.main(["--headless"]) == 1
    logs = list(tmp_path.glob("startup-*.log"))
    assert len(logs) == 1
    contents = logs[0].read_text(encoding="utf-8")
    assert "loading-launcher" in contents and "ImportError" in contents
    assert "DLL load failed" in contents
    assert sys.excepthook is original_hook


def test_startup_keeps_exit_code_and_stages_and_closes_log(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "begin_startup", lambda: startup.begin_startup(log_root=tmp_path, capture_faults=False))
    monkeypatch.setattr(bootstrap.importlib, "import_module", lambda _: SimpleNamespace(main=lambda args: 4))
    assert bootstrap.main(["--external-browser"]) == 4
    assert "phase=exit 4" in next(tmp_path.glob("*.log")).read_text(encoding="utf-8")
    assert startup.startup_log_path() is None


def test_repeated_begin_retains_one_file_and_limits_old_starts(tmp_path):
    for index in range(25):
        (tmp_path / f"startup-20000101-{index:03}.log").write_text("old")
    first = startup.begin_startup(log_root=tmp_path, capture_faults=False)
    assert startup.begin_startup(log_root=tmp_path, capture_faults=False) == first
    assert len(list(tmp_path.glob("startup-*.log"))) == 20


def test_unwritable_diagnostics_does_not_prevent_entrypoint(tmp_path, monkeypatch):
    blocked = tmp_path / "blocked"
    blocked.write_text("file, not directory")
    assert startup.begin_startup(log_root=blocked, capture_faults=False) is None


def test_source_bootstrap_does_not_create_default_private_log(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert startup.begin_startup() is None


def test_log_close_error_does_not_change_successful_exit(tmp_path, monkeypatch):
    startup.begin_startup(log_root=tmp_path, capture_faults=False)
    handler = startup._handler
    close = handler.close
    def disk_error():
        close()
        raise OSError("log volume unavailable")
    monkeypatch.setattr(handler, "close", disk_error)
    startup.close_startup()
    assert startup.startup_log_path() is None


def test_packaged_bootstrap_is_before_dependency_imports():
    root = Path(__file__).parents[2]
    spec = (root / "packaging/XYQQuiz.spec").read_text(encoding="utf-8")
    assert '"bootstrap.py"' in spec and '"rth_startup.py"' in spec
    code = (root / "src/xyq_quiz/startup.py").read_text(encoding="utf-8")
    assert not any(f"import {name}" in code for name in ("cv2", "numpy", "pydantic", "uvicorn"))
