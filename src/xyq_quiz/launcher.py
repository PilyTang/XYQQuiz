from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import ctypes
from ctypes import wintypes
from functools import partial
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from types import TracebackType
from typing import Any
from urllib.request import urlopen
import webbrowser


_NULL_STREAMS: list[Any] = []


def bootstrap_frozen_stdio() -> None:
    if not bool(getattr(sys, "frozen", False)):
        return
    if sys.stdin is None:
        stream = open(os.devnull, "r", encoding="utf-8")
        _NULL_STREAMS.append(stream)
        sys.stdin = stream
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            stream = open(os.devnull, "w", encoding="utf-8")
            _NULL_STREAMS.append(stream)
            setattr(sys, name, stream)


bootstrap_frozen_stdio()

from xyq_quiz.startup import note_startup, record_startup_error, startup_log_path

note_startup("loading-dependencies")

import uvicorn

from xyq_quiz.capture.hub import LatestFrameHub
from xyq_quiz.capture.native import ResilientNativeCaptureService
from xyq_quiz.capture.service import CaptureService
from xyq_quiz.capture.video import LatestVideoHub
from xyq_quiz.config import AppConfig
from xyq_quiz.diagnostics import DiagnosticWriter, EnvironmentDiagnosticWriter
from xyq_quiz.desktop.game_overlay import GameOverlay
from xyq_quiz.desktop.webview import (
    DesktopRunMode,
    DesktopUnavailable,
    WebViewDesktopController,
)
from xyq_quiz.knowledge.knowledge import load_knowledge_snapshot
from xyq_quiz.knowledge.local import LocalQuestionStore
from xyq_quiz.knowledge.matcher import QuestionMatcher
from xyq_quiz.knowledge.supplements import initialize_question_supplements
from xyq_quiz.knowledge.updater import QuestionBankUpdater, load_current_generation
from xyq_quiz.knowledge.teacher_bank import recover_teacher_bank
from xyq_quiz.knowledge.teacher_matcher import TeacherIconMatcher
from xyq_quiz.knowledge.teacher_updater import TeacherBankUpdater
from xyq_quiz.recognition.activity import ActivityLayoutDetector
from xyq_quiz.recognition.teachers_day_layout import TeacherLayoutDetector
from xyq_quiz.runtime.paths import initialize_teacher_assets
from xyq_quiz.performance.controller import PerformanceController
from xyq_quiz.updates import UpdateChecker
from xyq_quiz.performance.native_preview import locate_native_preview_helper
from xyq_quiz.recognition.layout import (
    LayoutProfile,
    build_layout_detector,
    validate_anchor_templates,
)
from xyq_quiz.recognition.ocr import RapidOCREngine
from xyq_quiz.recognition.models import CHANGWAN_EXAM_PROFILE
from xyq_quiz.recognition.pipeline import RecognitionPipeline
from xyq_quiz.runtime.coordinator import RecognitionCoordinator
from xyq_quiz.runtime.activation import (
    ActivationProtocolError,
    ActivationServer,
    activate_existing,
    current_instance_names,
)
from xyq_quiz.runtime.paths import RuntimePaths, initialize_portable_state, select_writable_portable_paths
from xyq_quiz.runtime.portable import migrate_portable_state
from xyq_quiz.runtime.state import RuntimeStore
from xyq_quiz.selftest import run_self_test, version_payload, write_version_report
from xyq_quiz.web.app import Services, create_app
from xyq_quiz.web.security import APP_ID, LocalWebSecurity


SW_SHOWNORMAL = 1
ERROR_ALREADY_EXISTS = 183
DEFAULT_MUTEX_NAME = "Local\\XYQQuizBackend"
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102


class ElevationError(RuntimeError):
    pass


class AlreadyRunningError(RuntimeError):
    pass


class StartupAssetError(RuntimeError):
    pass


class PortConflictError(RuntimeError):
    pass


class RestartError(RuntimeError):
    pass


def wait_for_restart_parent(
    process_id: int,
    *,
    timeout_ms: int = 30_000,
) -> None:
    if process_id <= 0:
        raise RestartError("重启等待进程 ID 无效")
    if os.name != "nt":
        return
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_SYNCHRONIZE, False, process_id)
    if not handle:
        # The old process has already exited, which is the desired state.
        return
    try:
        result = kernel32.WaitForSingleObject(handle, timeout_ms)
    finally:
        kernel32.CloseHandle(handle)
    if result == _WAIT_OBJECT_0:
        return
    if result == _WAIT_TIMEOUT:
        raise RestartError("等待旧版 XYQQuiz 退出超时，请手动重新打开程序")
    raise RestartError(f"等待旧版 XYQQuiz 退出失败（代码 {result}）")


def spawn_restart_process(
    raw_args: Sequence[str],
    *,
    process_id: int | None = None,
    popen: Callable[..., Any] = subprocess.Popen,
) -> None:
    parent_pid = os.getpid() if process_id is None else process_id
    filtered_args: list[str] = []
    skip_next = False
    for item in raw_args:
        if skip_next:
            skip_next = False
            continue
        if item == "--restart-after-pid":
            skip_next = True
            continue
        filtered_args.append(item)
    if bool(getattr(sys, "frozen", False)):
        command = [sys.executable, *filtered_args]
    else:
        command = [sys.executable, "-m", "xyq_quiz.launcher", *filtered_args]
    command.extend(("--restart-after-pid", str(parent_pid)))
    creation_flags = 0
    if os.name == "nt":
        creation_flags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    try:
        popen(
            command,
            close_fds=True,
            creationflags=creation_flags,
        )
    except OSError as error:
        raise RestartError(f"无法启动新的 XYQQuiz 进程：{error}") from error


def validate_recognition_assets(layout_path: Path) -> LayoutProfile:
    path = Path(layout_path)
    if not path.is_file():
        raise StartupAssetError(
            f"尚未生成真实科举布局：{path}。请等待真实截图并运行 xyq-quiz-calibrate；不会生成占位 profile/anchor。"
        )
    try:
        profile = LayoutProfile.load(path)
    except (OSError, ValueError) as exc:
        raise StartupAssetError(f"真实科举布局不可用：{path}：{exc}") from exc
    missing = [anchor.template_path for anchor in profile.anchors if not anchor.template_path.is_file()]
    if missing:
        raise StartupAssetError(
            "真实科举 anchor 缺失：" + ", ".join(str(item) for item in missing)
        )
    try:
        validate_anchor_templates(profile)
    except ValueError as exc:
        raise StartupAssetError(str(exc)) from exc
    return profile


def validate_recognition_asset_bundle(
    layout_paths: Sequence[Path],
) -> tuple[LayoutProfile, ...]:
    if not layout_paths:
        raise StartupAssetError("尚未配置真实科举布局。")
    return tuple(validate_recognition_assets(path) for path in layout_paths)


def ensure_elevated(
    argv: Sequence[str],
    shell_execute: Callable[[Any, str, str, str, str, int], int] | None = None,
    *,
    is_admin: Callable[[], bool] | None = None,
) -> bool:
    """Continue as admin, or relaunch this module elevated and stop the parent."""
    admin_check = is_admin or _is_user_an_admin
    if admin_check():
        return True
    execute = shell_execute or ctypes.windll.shell32.ShellExecuteW
    if bool(getattr(sys, "frozen", False)):
        executable = sys.executable
        relaunch_args = list(argv)
    else:
        executable = sys.executable
        relaunch_args = ["-m", "xyq_quiz.launcher", *argv]
    parameters = subprocess.list2cmdline(relaunch_args)
    result = int(
        execute(
            None,
            "runas",
            executable,
            parameters,
            str(Path.cwd()),
            SW_SHOWNORMAL,
        )
    )
    if result <= 32:
        raise ElevationError(
            f"管理员启动失败：ShellExecuteW 返回 {result}（需要允许 UAC 提权）"
        )
    return False


def _is_user_an_admin() -> bool:
    return bool(ctypes.windll.shell32.IsUserAnAdmin())


class SingleInstance:
    def __init__(self, name: str = DEFAULT_MUTEX_NAME, *, kernel32: Any = None) -> None:
        self.name = name
        self._kernel32 = kernel32
        self._handle: Any = None

    def __enter__(self) -> SingleInstance:
        kernel32 = self._kernel32 or ctypes.windll.kernel32
        create_mutex = kernel32.CreateMutexW
        if hasattr(create_mutex, "argtypes"):
            create_mutex.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
            create_mutex.restype = wintypes.HANDLE
        close_handle = kernel32.CloseHandle
        if hasattr(close_handle, "argtypes"):
            close_handle.argtypes = [wintypes.HANDLE]
            close_handle.restype = wintypes.BOOL
        handle = create_mutex(None, False, self.name)
        error = int(kernel32.GetLastError())
        if not handle:
            raise OSError(error, f"创建单实例互斥量失败（Windows error {error}）")
        self._kernel32 = kernel32
        self._handle = handle
        if error == ERROR_ALREADY_EXISTS:
            self.close()
            raise AlreadyRunningError("XYQ Quiz backend is already running")
        return self

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            if not self._kernel32.CloseHandle(handle):
                error = int(self._kernel32.GetLastError())
                raise OSError(
                    error,
                    f"关闭单实例互斥量失败（Windows error {error}）",
                )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()


def configure_logging(log_path: Path) -> RotatingFileHandler:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return handler


def reserve_loopback_port(
    host: str,
    port: int,
    *,
    socket_factory: Callable[..., socket.socket] = socket.socket,
) -> socket.socket:
    if host != "127.0.0.1":
        raise ValueError("web host must be 127.0.0.1")
    reserved = socket_factory(socket.AF_INET, socket.SOCK_STREAM)
    try:
        exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if exclusive is not None:
            reserved.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        reserved.bind((host, port))
        return reserved
    except OSError as error:
        reserved.close()
        if error.errno in {98, 10048} or getattr(error, "winerror", None) == 10048:
            raise PortConflictError(
                f"本机端口 {port} 已被其他程序占用。\n\n"
                "请关闭占用该端口的程序后重试，或修改 config.json 中的 web.port。"
            ) from error
        raise


def wait_for_health_and_open(
    server: Any,
    url: str,
    cancel: threading.Event,
    gate: threading.Lock | None = None,
    *,
    health_check: Callable[[str], bool] | None = None,
    opener: Callable[[str], Any] = webbrowser.open,
    wait: Callable[[float], bool] | None = None,
    timeout: float = 30.0,
    browser_url_factory: Callable[[], str] | None = None,
) -> bool:
    check = health_check or _http_is_ready
    wait_for_cancel = wait or cancel.wait
    open_gate = gate or threading.Lock()
    open_claimed = False
    deadline = time.monotonic() + timeout
    while not cancel.is_set():
        if server.should_exit:
            return False
        if server.started and check(url):
            if not open_gate.acquire(timeout=0.1):
                return False
            try:
                if (
                    open_claimed
                    or cancel.is_set()
                    or server.should_exit
                    or not server.started
                ):
                    return False
                open_claimed = True
            finally:
                open_gate.release()
            opener(browser_url_factory() if browser_url_factory is not None else url)
            return True
        if time.monotonic() >= deadline:
            return False
        if wait_for_cancel(0.1):
            return False
    return False


def run_server_with_browser(
    server: Any,
    url: str,
    *,
    waiter: Callable[..., bool] = wait_for_health_and_open,
    thread_factory: Callable[..., Any] = threading.Thread,
    join_timeout: float = 1.0,
    browser_url_factory: Callable[[], str] | None = None,
    sockets: list[socket.socket] | None = None,
) -> None:
    cancel = threading.Event()
    gate = threading.Lock()
    thread_target = (
        waiter
        if browser_url_factory is None
        else partial(waiter, browser_url_factory=browser_url_factory)
    )
    browser_thread = thread_factory(
        target=thread_target,
        args=(server, url, cancel, gate),
        name="xyq-quiz-browser",
        daemon=True,
    )
    browser_thread.start()
    try:
        if sockets is None:
            server.run()
        else:
            server.run(sockets=sockets)
    finally:
        cancel.set()
        browser_thread.join(timeout=join_timeout)


def run_server_with_desktop(
    controller: WebViewDesktopController,
    server: Any,
    health_url: str,
    browser_url_factory: Callable[[], str],
    *,
    sockets: list[socket.socket] | None = None,
    fallback_opener: Callable[[str], Any] = webbrowser.open,
    browser_runner: Callable[..., None] = run_server_with_browser,
) -> DesktopRunMode:
    """Run the native UI, preserving a safe external-browser fallback.

    A missing pywebview dependency is detected before Uvicorn starts, so the
    untouched server can use the existing foreground browser runner.  Failures
    after Uvicorn starts are handled by ``WebViewDesktopController`` on that
    same server and must never invoke ``server.run`` a second time.
    """

    try:
        return controller.run(
            server,
            health_url,
            browser_url_factory,
            sockets=sockets,
            fallback_opener=fallback_opener,
        )
    except DesktopUnavailable as error:
        if error.server_started:
            raise
        logging.getLogger(__name__).warning(
            "%s；改用系统浏览器继续运行",
            error,
        )
        controller.enable_browser_fallback(fallback_opener, browser_url_factory)
        try:
            browser_runner(
                server,
                health_url,
                waiter=partial(wait_for_health_and_open, opener=fallback_opener),
                browser_url_factory=browser_url_factory,
                sockets=sockets,
            )
        finally:
            controller.disable_browser_fallback()
        return DesktopRunMode.BROWSER_FALLBACK


def _http_is_ready(url: str) -> bool:
    try:
        with urlopen(url, timeout=0.5) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read().decode("utf-8"))
            return (
                isinstance(payload, dict)
                and payload.get("ok") is True
                and payload.get("app_id") == APP_ID
                and payload.get("ready") is True
            )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def _select_runtime_config_path(
    explicit_path: Path | None,
    paths: RuntimePaths,
) -> Path | None:
    """Use a previously saved runtime config in both source and frozen runs."""
    if explicit_path is not None:
        return explicit_path
    if paths.config_path.is_file():
        return paths.config_path
    return None


def build_services(
    config: AppConfig,
    *,
    runtime_paths: RuntimePaths | None = None,
    config_path: Path | None = None,
    desktop_mode: bool = True,
) -> Services:
    """Build one fresh, single-use service graph for one Uvicorn lifespan."""
    from xyq_quiz.performance.settings import runtime_performance_config
    saved_config = config
    config = runtime_performance_config(config)
    layout_profiles = validate_recognition_asset_bundle(
        config.effective_layout_paths
    )
    paths = runtime_paths or RuntimePaths.discover()
    changwan_profile = validate_recognition_assets(
        paths.default_data_dir / "layouts" / f"{CHANGWAN_EXAM_PROFILE}.json"
    )
    initialize_question_supplements(config.data_dir, paths.default_data_dir)
    current = load_current_generation(config.data_dir)
    local_question_store = LocalQuestionStore(paths.local_questions_path)
    knowledge = load_knowledge_snapshot(
        current.question_bank,
        local_question_store,
    )
    match = config.match
    matcher = QuestionMatcher(
        knowledge.bank,
        match.question_score,
        match.question_gap,
        match.option_score,
    )
    try:
        initialize_teacher_assets(config.data_dir, paths.default_data_dir)
    except (OSError, ValueError, KeyError, TypeError):
        pass  # Recovery below can still use the immutable bundled bank.
    teacher_bank = recover_teacher_bank(
        config.data_dir / "teachers_day", paths.default_data_dir / "teachers_day",
    )
    parallel = not config.performance.low_resource_mode
    teacher_matcher = TeacherIconMatcher(teacher_bank, parallel=parallel) if teacher_bank else None
    teacher_detector = None
    for base in (config.data_dir, paths.default_data_dir):
        try:
            teacher_detector = TeacherLayoutDetector(
                base / "layouts" / "teachers-day.json",
                parallel_search=parallel,
            )
            break
        except (OSError, ValueError, KeyError, TypeError):
            continue
    layout_detector = ActivityLayoutDetector(
        build_layout_detector(layout_profiles, fallback_profile=changwan_profile),
        teacher_detector,
    )
    native_preview_helper = locate_native_preview_helper(
        app_root=paths.app_root,
        resource_root=paths.resource_root,
        frozen=paths.frozen,
    )
    performance = PerformanceController(
        config.performance,
        config_path=config_path or paths.config_path,
        fallback_config=saved_config,
        desktop_mode=desktop_mode,
        native_preview_helper=native_preview_helper,
    )
    pipeline = RecognitionPipeline(
        layout_detector,
        performance.create_ocr_engine(),
        matcher,
        teacher_matcher=teacher_matcher,
    )
    hub = LatestFrameHub()
    video_hub = LatestVideoHub()
    runtime = RuntimeStore()
    preview_device_id = performance.preview_device_id()
    if preview_device_id is not None and native_preview_helper is not None:
        capture = ResilientNativeCaptureService(
            config,
            hub,
            video_hub,
            adapter_id=preview_device_id,
            helper_path=native_preview_helper,
            on_success=lambda: performance.mark_preview_success(preview_device_id),
            on_failure=lambda reason: performance.mark_preview_failure(
                preview_device_id,
                reason,
            ),
            on_preview_fps=performance.record_canvas_fps,
        )
    else:
        capture = CaptureService(config, hub)
    coordinator = RecognitionCoordinator(
        capture,
        hub,
        layout_detector,
        pipeline,
        runtime,
        scan_fps=config.recognition.scan_fps,
    )
    services = Services(
        hub=hub,
        runtime=runtime,
        capture=capture,
        coordinator=coordinator,
        game_overlay=GameOverlay(coordinator.game_hint),
        pipeline=pipeline,
        updater=QuestionBankUpdater(config.data_dir),
        updates=UpdateChecker(paths.user_data_dir / "update-check.json"),
        teacher_updater=TeacherBankUpdater(config.data_dir / "teachers_day"),
        teacher_bank=teacher_bank,
        parallel_icon_match=parallel,
        match_config=config.match,
        local_question_store=local_question_store,
        official_bank=current.question_bank,
        official_metadata=current.metadata,
        diagnostic_writer=DiagnosticWriter(
            config.diagnostics_dir,
            log_path=config.log_path,
            app_root=paths.app_root,
        ),
        environment_diagnostic_writer=EnvironmentDiagnosticWriter(
            config.diagnostics_dir,
            app_root=paths.app_root,
            resource_root=paths.resource_root,
            log_path=config.log_path,
        ),
        diagnostic_config=config,
        diagnostic_metadata=Services.diagnostic_metadata_for(
            current.metadata,
            knowledge,
        ),
        performance=performance,
        video_hub=video_hub,
        preview_width=640 if config.performance.low_resource_mode else 1024,
    )
    coordinator.diagnostic_metadata = services.snapshot_diagnostic_metadata
    coordinator.diagnostic_config = config
    return services


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="启动梦幻西游答题助手（科举 / 教师节）")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--external-browser",
        action="store_true",
        help="不用原生 WebView2 窗口，改在系统浏览器中打开本机界面",
    )
    parser.add_argument("--no-dialog", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--elevated-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--restart-after-pid", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(raw_args)

    if args.restart_after_pid is not None:
        try:
            wait_for_restart_parent(args.restart_after_pid)
        except RestartError as error:
            _show_message("XYQQuiz 重启失败", str(error), error=True)
            return 5

    if args.headless and not args.self_test:
        parser.error("--headless 只能与 --self-test 一起使用")
    if args.no_dialog and not args.self_test:
        parser.error("--no-dialog 只能与 --self-test 一起使用")
    paths = RuntimePaths.discover()
    note_startup("paths-discovered", paths.app_root)
    if args.version:
        if args.report_dir is not None:
            write_version_report(paths, args.report_dir)
        else:
            payload = version_payload(paths)
            _show_message(
                "XYQQuiz 版本",
                "\n".join(
                    (
                        f"版本：{payload['version']}",
                        f"Commit：{payload['commit']}",
                        f"目标：{payload['target']}",
                        f"签名：{'是' if payload['signed'] else '否'}",
                    )
                ),
            )
        return 0
    if args.self_test:
        if args.report_dir is None:
            note_startup("startup-error", "--self-test requires --report-dir")
            if not args.no_dialog and not args.headless:
                _show_message(
                    "XYQQuiz 自检",
                    "--self-test 必须同时指定 --report-dir",
                    error=True,
                )
            return 2
        try:
            if paths.frozen:
                paths = select_writable_portable_paths(paths)
                note_startup("self-test-state", paths.state_root)
                initialize_portable_state(paths)
                migrate_portable_state(paths.config_path, paths.data_dir)
            config_path = args.config
            if config_path is None:
                config_path = paths.config_path if paths.config_path.is_file() else paths.default_config_path
            report, _json_path, html_path = run_self_test(
                paths,
                config_path=config_path,
                report_dir=args.report_dir,
                headless=args.headless,
            )
        except Exception as error:
            record_startup_error(error)
            if not args.no_dialog and not args.headless:
                _show_message("XYQQuiz 自检失败", str(error), error=True)
            return 1
        if not args.headless and not args.no_dialog:
            _show_message(
                "XYQQuiz 自检",
                f"{'通过' if report.ok else '失败'}\n报告：{html_path}",
                error=not report.ok,
            )
        return 0 if report.ok else 1

    names = current_instance_names()
    note_startup("single-instance-check")
    try:
        if activate_existing(names.pipe, webbrowser.open):
            return 0
    except ActivationProtocolError as error:
        _show_message("XYQQuiz 启动失败", str(error), error=True)
        return 3

    if args.elevated_child and not _is_user_an_admin():
        _show_message("XYQQuiz 启动失败", "提权子进程没有管理员权限", error=True)
        return 1
    try:
        note_startup("elevation-check")
        elevated_args = list(raw_args)
        if "--elevated-child" not in elevated_args:
            elevated_args.append("--elevated-child")
        if not ensure_elevated(elevated_args):
            return 0
    except ElevationError as error:
        record_startup_error(error)
        _show_message("XYQQuiz 启动失败", str(error), error=True)
        return 1

    log_handler = None
    try:
        with SingleInstance(names.mutex):
            if paths.frozen:
                try:
                    paths = select_writable_portable_paths(paths)
                    note_startup("portable-state", paths.state_root)
                    initialize_portable_state(paths)
                    migrate_portable_state(paths.config_path, paths.data_dir)
                except OSError as error:
                    raise StartupAssetError(
                        f"初始化便携资源失败：{paths.app_root}\n"
                        f"{error}\n请稍后重试，或解压到新的可写目录；已有配置和题库不会被覆盖。"
                    ) from error
            config_path = _select_runtime_config_path(args.config, paths)
            note_startup("loading-config", config_path)
            config = AppConfig.load(config_path)
            log_handler = configure_logging(config.log_path)
            note_startup("main-log-ready", config.log_path)
            from xyq_quiz.performance.hardware_profile import initialize_resource_profile
            config = initialize_resource_profile(config, config_path or paths.config_path)
            requested_port = config.web.port if args.external_browser else 0
            with reserve_loopback_port(config.web.host, requested_port) as web_socket:
                actual_port = int(web_socket.getsockname()[1])
                security = LocalWebSecurity(config.web.host, actual_port)
                base_url = f"http://127.0.0.1:{actual_port}"
                server_holder: dict[str, Any] = {}
                desktop_controller = (
                    None if args.external_browser else WebViewDesktopController()
                )

                def activation_url() -> str | None:
                    server = server_holder.get("server")
                    if server is None or not server.started or server.should_exit:
                        return None
                    return security.issue_browser_url(base_url)

                def activate_desktop() -> bool | None:
                    server = server_holder.get("server")
                    if server is None or not server.started or server.should_exit:
                        return None
                    if desktop_controller is None:
                        return False
                    return desktop_controller.request_focus()

                activation_server = (
                    ActivationServer(names.pipe, activation_url)
                    if args.external_browser
                    else ActivationServer(
                        names.pipe,
                        focus_callback=activate_desktop,
                    )
                )
                activation_server.start()
                try:
                    services = build_services(
                        config,
                        runtime_paths=paths,
                        config_path=config_path or paths.config_path,
                        desktop_mode=desktop_controller is not None,
                    )
                    note_startup("services-ready")
                    if desktop_controller is not None:
                        services.minimize = desktop_controller.request_minimize
                        def preview_visibility_changed(visible: bool) -> None:
                            services.preview_owner_visible = visible
                            callback = getattr(services.capture, "set_preview_owner_visible", None)
                            if callable(callback):
                                callback(visible)
                        desktop_controller.set_preview_visibility_callback(
                            preview_visibility_changed
                        )
                        preview_owner = getattr(
                            services.capture,
                            "set_preview_owner",
                            None,
                        )
                        if callable(preview_owner):
                            desktop_controller.set_native_window_callback(preview_owner)
                    app = create_app(services, security)
                    health_url = f"{base_url}/api/health"
                    server = uvicorn.Server(
                        uvicorn.Config(
                            app,
                            host=config.web.host,
                            port=config.web.port,
                            log_config=None,
                            timeout_graceful_shutdown=3.0,
                        )
                    )
                    server_holder["server"] = server

                    def browser_url_factory() -> str:
                        return security.issue_browser_url(base_url)

                    if desktop_controller is None:
                        services.shutdown = lambda: setattr(server, "should_exit", True)
                        restart_lock = threading.Lock()
                        restart_scheduled = False

                        def restart_application() -> None:
                            nonlocal restart_scheduled
                            with restart_lock:
                                if restart_scheduled:
                                    return
                                spawn_restart_process(raw_args)
                                restart_scheduled = True
                            threading.Timer(0.25, services.shutdown).start()

                        services.restart = restart_application
                        run_server_with_browser(
                            server,
                            health_url,
                            browser_url_factory=browser_url_factory,
                            sockets=[web_socket],
                        )
                    else:
                        services.shutdown = desktop_controller.request_close
                        restart_lock = threading.Lock()
                        restart_scheduled = False

                        def restart_application() -> None:
                            nonlocal restart_scheduled
                            with restart_lock:
                                if restart_scheduled:
                                    return
                                spawn_restart_process(raw_args)
                                restart_scheduled = True
                            threading.Timer(0.25, services.shutdown).start()

                        services.restart = restart_application
                        run_mode = run_server_with_desktop(
                            desktop_controller,
                            server,
                            health_url,
                            browser_url_factory,
                            sockets=[web_socket],
                        )
                        logging.getLogger(__name__).info(
                            "本机界面运行模式：%s",
                            run_mode.value,
                        )
                finally:
                    activation_server.stop()
            return 0
    except PortConflictError as error:
        logging.getLogger(__name__).error("%s", error)
        _show_message("XYQQuiz 端口冲突", str(error), error=True)
        return 4
    except AlreadyRunningError as error:
        logging.getLogger(__name__).info("%s", error)
        try:
            return 0 if activate_existing(
                names.pipe,
                webbrowser.open,
                timeout=10.0,
            ) else 3
        except ActivationProtocolError:
            logging.getLogger(__name__).exception("现有实例激活失败")
            return 3
    except StartupAssetError as error:
        record_startup_error(error)
        logging.getLogger(__name__).error("%s", error)
        _show_message("XYQQuiz 启动资源错误", str(error), error=True)
        return 2
    except Exception as error:
        record_startup_error(error)
        logging.getLogger(__name__).exception("XYQ Quiz 启动失败")
        _show_message(
            "XYQQuiz 启动失败",
            ("程序启动失败，详细原因已写入 logs\\app.log。" if log_handler is not None
             else "程序启动失败，尚未建立日志。请检查配置文件或解压到新的可写目录。"),
            error=True,
        )
        return 1
    finally:
        if log_handler is not None:
            logging.getLogger().removeHandler(log_handler)
            log_handler.close()


def _show_message(title: str, message: str, *, error: bool = False) -> None:
    if error:
        note_startup("startup-error", message)
    if error and (path := startup_log_path()) is not None:
        message += f"\n\n启动记录：{path}"
    if os.name == "nt" and bool(getattr(sys, "frozen", False)):
        flags = 0x00000010 if error else 0x00000040
        ctypes.windll.user32.MessageBoxW(None, message, title, flags)
        return
    stream = sys.stderr if error else sys.stdout
    print(message, file=stream)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AlreadyRunningError",
    "ElevationError",
    "PortConflictError",
    "RestartError",
    "SingleInstance",
    "StartupAssetError",
    "build_services",
    "bootstrap_frozen_stdio",
    "configure_logging",
    "ensure_elevated",
    "main",
    "run_server_with_browser",
    "run_server_with_desktop",
    "spawn_restart_process",
    "wait_for_restart_parent",
    "reserve_loopback_port",
    "wait_for_health_and_open",
    "validate_recognition_assets",
    "validate_recognition_asset_bundle",
]
