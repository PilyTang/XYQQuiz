"""Build a tiny real WinExe so CI exercises the same embedded-ZIP code as users."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from zipfile import ZipFile

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = runpy.run_path(str(ROOT / "scripts/build_sfx.py"))
VERSION = "1.2.3"
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows self-extractor")


def package(root: Path, executable: bytes = b"exe", extra: str | None = None) -> Path:
    files = {name: b"text" for name in SCRIPT["FILES"]}
    files.update({"_internal/defaults/config.json": b"{}", "XYQQuiz.exe": executable})
    if extra:
        files[extra] = b"must not be included"
    manifest = dict(
        schema_version=1,
        app_version=VERSION,
        files=[dict(path=name, size=len(blob), sha256=hashlib.sha256(blob).hexdigest())
               for name, blob in files.items()],
    )
    files[SCRIPT["MANIFEST"]] = json.dumps(manifest).encode()
    result = root / f"XYQQuiz-v{VERSION}-win10-win11-x64.zip"
    with ZipFile(result, "w") as z:
        for name, blob in files.items():
            z.writestr(f"{result.stem}/{name}", blob)
    result.with_suffix(".zip.sha256").write_text(
        f"{hashlib.sha256(result.read_bytes()).hexdigest()}  {result.name}\n", encoding="ascii")
    return result


@pytest.mark.parametrize("name", ["../wrong", "_internal/../outside", "user-data/questions.json",
                                  "_internal/README.txt:other", "config.json", "_internal/CON"])
def test_sfx_rejects_nonportable_files(tmp_path, name):
    with pytest.raises(ValueError):
        SCRIPT["inspect_package"](package(tmp_path, extra=name))


def test_sfx_requires_matching_checksum(tmp_path):
    path = package(tmp_path)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        SCRIPT["inspect_package"](path)


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    root = tmp_path_factory.mktemp("sfx-build")
    compiler = SCRIPT["framework_compiler"]()
    stub = root / "stub.cs"
    stub.write_text(
        'using System.Reflection; [assembly: AssemblyProduct("XYQQuiz")]'
        f'[assembly: AssemblyInformationalVersion("{VERSION}")]'
        'class TestApp { static void Main() {} }', encoding="ascii")
    subprocess.run([compiler, "/nologo", "/out:XYQQuiz.exe", stub], cwd=root, check=True)
    setup = SCRIPT["build"](package(root, (root / "XYQQuiz.exe").read_bytes()))
    assert setup.with_suffix(".exe.sha256").read_text().split() == [
        hashlib.sha256(setup.read_bytes()).hexdigest(), setup.name]
    driver = root / "probe.exe"
    subprocess.run([compiler, "/nologo", "/codepage:65001", "/platform:x64", f"/out:{driver}",
                    f"/reference:{setup}", ROOT / "tests/integration/SfxProbe.cs"], cwd=root, check=True)

    def run(command, settings, target, *args, success=True):
        result = subprocess.run([driver, command, settings, target, *args], cwd=root,
                                timeout=30, capture_output=True, encoding="utf-8-sig")
        assert result.returncode == (0 if success else 1), (result.stdout, result.stderr)
        return result.stdout.strip()

    return run


def test_sfx_defaults_and_unrelated_directory(probe, tmp_path):
    assert probe("default", tmp_path, tmp_path, "D") == r"D:\XYQQuiz"
    assert probe("default", tmp_path, tmp_path, "C") == str(tmp_path / "Programs/XYQQuiz")
    user_file = tmp_path / "important.txt"
    user_file.write_bytes(b"keep")
    assert "非空" in probe("install", tmp_path / "settings", tmp_path, success=False)
    assert user_file.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [user_file]
    probe("inspect", tmp_path, tmp_path.anchor, success=False)
    probe("inspect", tmp_path, "relative", success=False)


def test_sfx_fresh_detect_upgrade_and_backup(probe, tmp_path):
    settings = tmp_path / "settings"
    target = tmp_path / "中文 新装"
    target.mkdir()
    assert not probe("install", settings, target)
    assert (target / "一键自检.cmd").is_file()
    assert probe("inspect", settings, target) == VERSION
    assert probe("find", settings, tmp_path / "other") == str(target)
    (settings / "install-location.txt").unlink()
    logs = settings / "startup-logs"
    logs.mkdir()
    header = f"INFO bootstrap pid=123 executable={target / 'XYQQuiz.exe'}\n"
    (logs / "startup-2.log").write_text(header + "INFO phase=self-test-state x", encoding="utf-8")
    assert not probe("find", settings, tmp_path / "other")
    (logs / "startup-1.log").write_text(header + "INFO phase=portable-state x", encoding="utf-8")
    assert probe("find", settings, tmp_path / "other") == str(target)
    retained = ("config.json", "data/current.json", "user-data/questions.json", "logs/log",
                "diagnostics/archive", "my-folder/custom")
    for name in retained + ("_internal/obsolete",):
        (target / name).parent.mkdir(exist_ok=True)
        (target / name).write_bytes(b"old")
    backup = Path(probe("install", settings, target))
    assert backup.parent == tmp_path
    assert (backup / "_internal/obsolete").read_bytes() == b"old"
    assert not (target / "_internal/obsolete").exists()
    assert all((target / name).read_bytes() == b"old" for name in retained)
    assert probe("inspect", settings, backup) == VERSION


def test_sfx_rollback_when_file_is_locked(probe, tmp_path):
    settings = tmp_path / "settings"
    target = tmp_path / "old"
    probe("install", settings, target)
    (target / "_internal/original").write_bytes(b"preserve")
    with (target / "README.txt").open("rb"):
        assert "旧版已还原" in probe("install", settings, target, success=False)
    assert (target / "_internal/original").read_bytes() == b"preserve"
    assert probe("inspect", settings, target) == VERSION
    assert not list(tmp_path.glob(".xyq-*"))


def test_sfx_optional_move_reads_actual_private_state(probe, tmp_path):
    settings = tmp_path / "settings"
    old = tmp_path / "旧位置"
    other = tmp_path / "新位置"
    probe("install", settings, old)
    (old / "config.json").write_bytes(b"stale")
    key = hashlib.sha256(os.path.normcase(str(old.resolve())).encode()).hexdigest()[:20]
    private = settings / "portable-state" / key
    (private / "user-data").mkdir(parents=True)
    (private / "config.json").write_bytes(b"current")
    (private / "user-data/questions.json").write_bytes(b"local")
    other.mkdir()
    probe("install", settings, other, old)
    assert (other / "config.json").read_bytes() == b"current"
    assert (other / "user-data/questions.json").read_bytes() == b"local"
    assert (old / "config.json").read_bytes() == b"stale"
    assert (private / "user-data/questions.json").read_bytes() == b"local"
