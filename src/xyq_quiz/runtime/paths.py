from __future__ import annotations

from dataclasses import dataclass, replace
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    app_root: Path
    resource_root: Path
    defaults_root: Path
    config_path: Path
    data_dir: Path
    user_data_dir: Path
    logs_dir: Path
    diagnostics_dir: Path
    frozen: bool

    @classmethod
    def discover(
        cls,
        *,
        executable: Path | None = None,
        bundle_root: Path | None = None,
        module_file: Path | None = None,
        frozen: bool | None = None,
    ) -> RuntimePaths:
        is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
        if is_frozen:
            exe = Path(executable or sys.executable).resolve()
            app_root = exe.parent
            detected_bundle = bundle_root or getattr(sys, "_MEIPASS", None)
            resource_root = Path(detected_bundle or (app_root / "_internal")).resolve()
            defaults_root = resource_root / "defaults"
        else:
            source = Path(module_file or __file__).resolve()
            app_root = source.parents[3]
            resource_root = app_root
            defaults_root = app_root
        return cls(
            app_root=app_root,
            resource_root=resource_root,
            defaults_root=defaults_root,
            config_path=app_root / "config.json",
            data_dir=app_root / "data",
            user_data_dir=app_root / "user-data",
            logs_dir=app_root / "logs",
            diagnostics_dir=app_root / "diagnostics",
            frozen=is_frozen,
        )

    @property
    def default_config_path(self) -> Path:
        name = "config.json" if self.frozen else "config.example.json"
        return self.defaults_root / name

    @property
    def default_data_dir(self) -> Path:
        return self.defaults_root / "data"

    @property
    def local_questions_path(self) -> Path:
        return self.user_data_dir / "questions.json"

    @property
    def state_root(self) -> Path:
        return self.config_path.parent


def select_writable_portable_paths(
    paths: RuntimePaths, *, state_base: Path | None = None,
) -> RuntimePaths:
    """Retain portable state, or use private storage when its folder is denied.

    This never changes permissions on the executable folder. A per-location
    private copy stays selected on subsequent elevated and non-elevated runs.
    """
    if not paths.frozen:
        return paths
    base = state_base or Path(os.environ.get("LOCALAPPDATA") or
                             (Path.home() / "AppData" / "Local"))
    identity = hashlib.sha256(os.path.normcase(str(paths.app_root.resolve())).encode("utf-8")).hexdigest()[:20]
    state_root = base / "XYQQuiz" / "portable-state" / identity
    private = replace(paths, config_path=state_root / "config.json",
                      data_dir=state_root / "data", user_data_dir=state_root / "user-data",
                      logs_dir=state_root / "logs", diagnostics_dir=state_root / "diagnostics")
    if paths.user_data_dir.is_dir() and not paths.user_data_dir.resolve().is_relative_to(paths.app_root):
        # Preserve an explicitly junctioned external local-question store.
        private = replace(private, user_data_dir=paths.user_data_dir.resolve())
    if private.config_path.is_file():
        return private
    probe = paths.app_root / (".xyqquiz-state-" + uuid4().hex + ".tmp")
    try:
        with probe.open("xb") as handle:
            handle.write(b"XYQQuiz")
            handle.flush()
            os.fsync(handle.fileno())
        probe.unlink()
        return paths
    except OSError as error:
        if not (isinstance(error, PermissionError) or error.errno in (errno.EACCES, errno.EROFS)
                or getattr(error, "winerror", None) == 5):
            raise
    finally:
        try:
            probe.unlink(missing_ok=True)
        except PermissionError:
            pass
    _retain_existing_state(paths, private)
    return private


def _retain_existing_state(source: RuntimePaths, target: RuntimePaths) -> None:
    """Copy existing data once; retain sources and never replace a private copy."""
    target.state_root.mkdir(parents=True, exist_ok=True)
    document = None
    if source.config_path.is_file():
        document = json.loads(source.config_path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("已有 config.json 必须是对象")
    sources = {source.data_dir: target.data_dir, source.user_data_dir: target.user_data_dir}
    if document is not None:
        raw_data = Path(document.get("data_dir", "data"))
        configured_data = (source.app_root / raw_data).resolve()
        if configured_data.is_relative_to(source.app_root):
            relative_data = configured_data.relative_to(source.app_root)
            # Only copy actual data directories; never recursively copy the EXE root.
            if not relative_data.parts:
                raise ValueError("data_dir 不能是程序根目录")
            sources[configured_data] = target.state_root / relative_data
        for name in ("data_dir", "layout_path", "layout_paths"):
            value = document.get(name)
            if value is None:
                continue
            items = value if name == "layout_paths" else [value]
            rewritten = []
            for item in items:
                resolved = (source.app_root / Path(item)).resolve()
                mapped = next((destination / resolved.relative_to(origin)
                               for origin, destination in sources.items()
                               if resolved.is_relative_to(origin)), None)
                if mapped is not None and mapped.is_relative_to(target.state_root):
                    rewritten.append(str(mapped.relative_to(target.state_root)))
                else:
                    rewritten.append(str(mapped or resolved))
            document[name] = rewritten if name == "layout_paths" else rewritten[0]
        # Logging/diagnostics must be writable even if the old config names a protected folder.
        document.update(log_path="logs/app.log", diagnostics_dir="diagnostics")
    for origin, destination in sources.items():
        if not origin.is_dir() or destination.exists():
            continue
        if origin == source.data_dir and not origin.resolve().is_relative_to(source.app_root):
            continue  # Config keeps this external data path; do not duplicate it.
        if destination.resolve().is_relative_to(origin.resolve()):
            raise ValueError("运行数据副本不能位于原数据目录内部")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(".retained-" + uuid4().hex)
        try:
            shutil.copytree(origin, temporary)
            _publish_seed(temporary, destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)
    if document is not None and not target.config_path.exists():
        temporary = target.state_root / (".config-" + uuid4().hex + ".tmp")
        try:
            temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _fsync_file(temporary)
            _publish_seed(temporary, target.config_path)
        finally:
            temporary.unlink(missing_ok=True)


def _publish_seed(temporary: Path, destination: Path) -> None:
    """Publish complete initial state; tolerate short Windows sharing denials.

    Unlike replace, Windows rename never overwrites state published by a
    competing initializer. Keep the staged copy intact until publication.
    """
    directory = temporary.is_dir()
    for attempt in range(6):
        if destination.exists():
            if destination.is_dir() == directory:
                return
            raise FileExistsError(f"初始化目标类型不正确：{destination}")
        try:
            os.rename(temporary, destination)
            return
        except OSError as error:
            if destination.exists() and destination.is_dir() == directory:
                return
            if (getattr(error, 'winerror', None) not in (5, 32, 33)
                    and not isinstance(error, PermissionError)) or attempt == 5:
                raise
            time.sleep(.1 * 2 ** attempt)


def initialize_portable_state(paths: RuntimePaths) -> None:
    """Atomically seed missing mutable state without replacing user state."""

    paths.state_root.mkdir(parents=True, exist_ok=True)
    if not paths.config_path.exists():
        if not paths.default_config_path.is_file():
            raise FileNotFoundError(f"默认配置缺失：{paths.default_config_path}")
        temporary = paths.state_root / f".config-{uuid4().hex}.tmp"
        try:
            shutil.copy2(paths.default_config_path, temporary)
            _fsync_file(temporary)
            _publish_seed(temporary, paths.config_path)
        finally:
            temporary.unlink(missing_ok=True)

    if not paths.data_dir.exists():
        if not paths.default_data_dir.is_dir():
            raise FileNotFoundError(f"默认题库缺失：{paths.default_data_dir}")
        temporary = paths.state_root / f".data-{uuid4().hex}.tmp"
        try:
            shutil.copytree(paths.default_data_dir, temporary)
            _publish_seed(temporary, paths.data_dir)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)

    paths.user_data_dir.mkdir(parents=True, exist_ok=True)
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    paths.diagnostics_dir.mkdir(parents=True, exist_ok=True)


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def initialize_teacher_assets(data_dir: Path, default_data_dir: Path) -> None:
    """Seed only missing 0.4 assets when upgrading an existing data directory."""
    data_dir, default_data_dir = Path(data_dir).resolve(), Path(default_data_dir).resolve()
    if data_dir == default_data_dir:
        return
    source = default_data_dir / "teachers_day"
    target = data_dir / "teachers_day"
    if source.is_dir() and not target.exists():
        from xyq_quiz.knowledge.teacher_bank import load_teacher_bank
        load_teacher_bank(source)
        data_dir.mkdir(parents=True, exist_ok=True)
        temporary = data_dir / (".teachers-day-" + uuid4().hex)
        try:
            shutil.copytree(source, temporary)
            load_teacher_bank(temporary)
            _publish_seed(temporary, target)
        finally:
            if temporary.exists():
                assert temporary.resolve().parent == data_dir
                shutil.rmtree(temporary, ignore_errors=True)
    sources = [default_data_dir / "layouts" / "teachers-day.json"]
    # Official updates replace only the official pointer/generations. Seed the
    # separately versioned supplement; upgrades merge additions into old installs.
    supplement_source = source / "supplements"
    supplement_target = target / "supplements"
    if supplement_source.is_dir() and not supplement_target.exists():
        from xyq_quiz.knowledge.teacher_bank import load_teacher_bank
        load_teacher_bank(supplement_source)
        target.mkdir(parents=True, exist_ok=True)
        temporary = target / (".supplements-" + uuid4().hex)
        try:
            shutil.copytree(supplement_source, temporary)
            load_teacher_bank(temporary)
            _publish_seed(temporary, supplement_target)
        finally:
            if temporary.exists():
                assert temporary.resolve().parent == target
                shutil.rmtree(temporary, ignore_errors=True)
    elif supplement_source.is_dir() and supplement_target.is_dir():
        from xyq_quiz.knowledge.teacher_bank import merge_teacher_supplements
        merge_teacher_supplements(supplement_source, supplement_target)
    sources.extend((default_data_dir / "layouts" / "anchors").glob("teachers-day-*.png"))
    for source_path in sources:
        destination = data_dir / source_path.relative_to(default_data_dir)
        if source_path.is_file() and not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name("." + destination.name + "-" + uuid4().hex)
            try:
                shutil.copy2(source_path, temporary)
                _publish_seed(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)


__all__ = ["RuntimePaths", "initialize_portable_state", "select_writable_portable_paths"]
