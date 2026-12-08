from __future__ import annotations

import json
from pathlib import Path

import pytest

from xyq_quiz.config import AppConfig
from xyq_quiz.runtime.paths import RuntimePaths, initialize_portable_state, select_writable_portable_paths


def package(tmp_path):
    root = tmp_path / "桌面 应用"
    defaults = root / "_internal/defaults"
    (defaults / "data").mkdir(parents=True)
    (defaults / "config.json").write_text('{"schema_version":1}', encoding="utf-8")
    (defaults / "data/current.json").write_text('{"schema_version":1,"generation_id":"bundled"}')
    return RuntimePaths.discover(executable=root / "XYQQuiz.exe", frozen=True)


def deny_exe_root(monkeypatch, root):
    original = Path.open
    def guarded(path, *args, **kwargs):
        if path.parent == root and path.name.startswith(".xyqquiz-state-"):
            raise PermissionError("protected desktop")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded)


def test_writable_desktop_preserves_portable_layout(tmp_path):
    paths = package(tmp_path)
    assert select_writable_portable_paths(paths, state_base=tmp_path / "private") is paths
    assert not list(paths.app_root.glob(".xyqquiz-state-*"))
    assert not (tmp_path / "private").exists()


def test_denied_desktop_seeds_private_state_with_resources_unchanged(tmp_path, monkeypatch):
    paths = package(tmp_path)
    deny_exe_root(monkeypatch, paths.app_root)
    selected = select_writable_portable_paths(paths, state_base=tmp_path / "private")
    initialize_portable_state(selected)
    assert selected.app_root == paths.app_root and selected.resource_root == paths.resource_root
    assert selected.state_root.is_relative_to(tmp_path / "private")
    assert selected.config_path.is_file() and (selected.data_dir / "current.json").is_file()
    assert selected.local_questions_path.parent.is_dir()
    assert not paths.config_path.exists() and not paths.data_dir.exists()
    assert select_writable_portable_paths(paths, state_base=tmp_path / "private") == selected
    # After folder permissions improve, keep the user's already-selected private state.
    monkeypatch.undo()
    assert select_writable_portable_paths(paths, state_base=tmp_path / "private") == selected


def test_private_fallback_preserves_old_questions_custom_paths_and_changes(tmp_path, monkeypatch):
    paths = package(tmp_path)
    initialize_portable_state(paths)
    (paths.data_dir / "current.json").write_text("keep old official pointer")
    custom = paths.app_root / "custom-bank"
    custom.mkdir()
    (custom / "current.json").write_text("keep custom bank")
    paths.local_questions_path.write_text('[["自有题目","自有答案"]]', encoding="utf-8")
    paths.config_path.write_text(json.dumps({"schema_version": 1, "data_dir": "custom-bank",
        "layout_paths": ["data/layouts/a.json", "calibration/custom.json"],
        "performance": {"low_resource_mode": True}, "log_path": "protected-log/app.log"}), encoding="utf-8")
    original = {p: p.read_bytes() for p in [paths.config_path, paths.local_questions_path, custom / "current.json", paths.data_dir / "current.json"]}
    deny_exe_root(monkeypatch, paths.app_root)
    selected = select_writable_portable_paths(paths, state_base=tmp_path / "private")
    initialize_portable_state(selected)
    config = AppConfig.load(selected.config_path)
    assert config.data_dir == selected.state_root / "custom-bank"
    assert (config.data_dir / "current.json").read_text() == "keep custom bank"
    assert config.layout_paths == [selected.data_dir / "layouts/a.json", paths.app_root / "calibration/custom.json"]
    assert config.performance.low_resource_mode is True
    assert config.log_path == selected.logs_dir / "app.log"
    # Config/data exported for a later version resolve against its new folder.
    exported = tmp_path / "new-version"
    exported.mkdir()
    (exported / "config.json").write_bytes(selected.config_path.read_bytes())
    assert AppConfig.load(exported / "config.json").data_dir == exported / "custom-bank"
    assert selected.local_questions_path.read_bytes() == original[paths.local_questions_path]
    assert all(p.read_bytes() == raw for p, raw in original.items())
    selected.local_questions_path.write_text("private user edits")
    again = select_writable_portable_paths(paths, state_base=tmp_path / "private")
    initialize_portable_state(again)
    assert again.local_questions_path.read_text() == "private user edits"


def test_other_io_errors_are_not_misclassified_as_permissions(tmp_path, monkeypatch):
    paths = package(tmp_path)
    original = Path.open
    def full(path, *args, **kwargs):
        if path.name.startswith(".xyqquiz-state-"):
            raise OSError(28, "disk full")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", full)
    with pytest.raises(OSError, match="disk full"):
        select_writable_portable_paths(paths, state_base=tmp_path / "private")


def test_interrupted_copy_can_retry_without_losing_source_state(tmp_path, monkeypatch):
    import xyq_quiz.runtime.paths as module
    paths = package(tmp_path)
    initialize_portable_state(paths)
    paths.local_questions_path.write_text("retained user record")
    before = paths.local_questions_path.read_bytes()
    deny_exe_root(monkeypatch, paths.app_root)
    copy = module.shutil.copytree
    def interrupted(origin, destination, *args, **kwargs):
        if origin == paths.user_data_dir:
            destination.mkdir()
            (destination / "partial.txt").write_text("partial")
            raise PermissionError("copy interrupted")
        return copy(origin, destination, *args, **kwargs)
    monkeypatch.setattr(module.shutil, "copytree", interrupted)
    with pytest.raises(PermissionError, match="copy interrupted"):
        select_writable_portable_paths(paths, state_base=tmp_path / "private")
    private = next((tmp_path / "private/XYQQuiz/portable-state").iterdir())
    assert not (private / "config.json").exists()
    assert not list(private.glob(".retained-*"))
    assert paths.local_questions_path.read_bytes() == before
    monkeypatch.setattr(module.shutil, "copytree", copy)
    selected = select_writable_portable_paths(paths, state_base=tmp_path / "private")
    initialize_portable_state(selected)
    assert selected.local_questions_path.read_bytes() == before


def test_source_run_and_external_data_path_keep_explicit_location(tmp_path, monkeypatch):
    source = RuntimePaths.discover(frozen=False)
    assert select_writable_portable_paths(source, state_base=tmp_path) is source
    paths = package(tmp_path)
    external = tmp_path / "external-bank"
    external.mkdir()
    paths.config_path.write_text(json.dumps({"schema_version":1, "data_dir":str(external)}))
    deny_exe_root(monkeypatch, paths.app_root)
    selected = select_writable_portable_paths(paths, state_base=tmp_path / "private")
    assert AppConfig.load(selected.config_path).data_dir == external
    assert not list(external.iterdir())
