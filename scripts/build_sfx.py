"""Wrap a verified portable XYQQuiz ZIP in a Windows self-extractor."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "packaging" / "self-extract"
FILES = {"XYQQuiz.exe", "README.txt", "LICENSE.txt", "THIRD_PARTY_NOTICES.txt", "一键自检.cmd"}
MANIFEST = "_internal/build-manifest.json"


def framework_compiler() -> Path:
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not compiler.is_file():
        raise FileNotFoundError(f"Windows .NET Framework compiler not found: {compiler}")
    return compiler


def inspect_package(package: Path) -> tuple[str, str, int, int]:
    match = re.fullmatch(r"XYQQuiz-v(\d+\.\d+\.\d+(?:-(?:alpha|beta|rc)\.\d+)?)-win10-win11-x64\.zip", package.name)
    if not match:
        raise ValueError("Expected a versioned XYQQuiz Windows portable ZIP")
    version = match[1]
    checksum = package.with_suffix(".zip.sha256").read_text(encoding="ascii").split()
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != [digest, package.name]:
        raise ValueError("Portable ZIP SHA-256 or filename mismatch")

    prefix = package.stem + "/"
    with ZipFile(package) as archive:
        seen: set[str] = set()
        files = {}
        for entry in archive.infolist():
            name = entry.filename.replace("\\", "/")
            if not name.startswith(prefix):
                raise ValueError(f"Unexpected ZIP root: {name}")
            relative = name[len(prefix):]
            if not relative:
                continue
            parts = relative.removesuffix("/").split("/")
            if any(
                not part or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                or re.search(r'[<>:"|?*\x00-\x1f]', part) for part in parts
            ):
                raise ValueError(f"Unsafe ZIP name: {name}")
            key = relative.removesuffix("/").casefold()
            if key in seen:
                raise ValueError(f"Duplicate ZIP path: {name}")
            seen.add(key)
            if (parts[0] != "_internal" and relative not in FILES) or parts[-1].casefold() == "questions.json":
                raise ValueError(f"Unexpected portable payload: {name}")
            if not name.endswith("/"):
                files[relative] = entry

        if not FILES.union({MANIFEST, "_internal/defaults/config.json"}).issubset(files):
            raise ValueError("Missing required portable files")
        manifest = json.loads(archive.read(files[MANIFEST]))
        if manifest["app_version"] != version or manifest["schema_version"] != 1:
            raise ValueError("Build manifest version mismatch")
        expected = {row["path"]: row for row in manifest["files"]}
        if len(expected) != len(manifest["files"]) or set(expected) != set(files) - {MANIFEST}:
            raise ValueError("Portable files differ from build manifest")
        for name, row in expected.items():
            with archive.open(files[name]) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != row["sha256"] or files[name].file_size != row["size"]:
                raise ValueError(f"Invalid portable file: {name}")
        return version, digest, sum(info.file_size for info in files.values()), max(map(len, files))


def build(package: Path, output: Path | None = None) -> Path:
    package = package.resolve(strict=True)
    version, digest, size, longest = inspect_package(package)
    destination = (output or package.parent).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{package.stem}-Setup.exe"
    with TemporaryDirectory(prefix=".sfx-", dir=destination) as tmp:
        temp = Path(tmp)
        info = temp / "PackageInfo.cs"
        info.write_text(
            f'''using System.Reflection;
[assembly: AssemblyTitle("XYQQuiz 自解压安装程序")]
[assembly: AssemblyProduct("XYQQuiz Setup")]
[assembly: AssemblyVersion("{version.split('-')[0]}.0")]
[assembly: AssemblyInformationalVersion("{version}")]
internal static class PackageInfo {{
    internal const string Version = "{version}";
    internal const string Prefix = "{package.stem}/";
    internal const string Digest = "{digest}";
    internal const long ExpandedBytes = {size}L;
    internal const int LongestPath = {longest};
}}
''', encoding="utf-8-sig")
        exe = temp / target.name
        # Build from a private copy. csc splits /resource arguments on commas.
        payload = temp / "payload.zip"
        with package.open("rb") as src, payload.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        with payload.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("ZIP changed while building the self-extractor")
        subprocess.run([
            str(framework_compiler()), "/nologo", "/target:winexe", "/platform:x64",
            "/optimize+", "/codepage:65001", "/utf8output", "/warnaserror",
            "/reference:System.IO.Compression.dll", "/reference:System.Windows.Forms.dll",
            "/reference:System.Drawing.dll", f"/win32manifest:{SOURCE / 'Setup.manifest'}",
            "/resource:payload.zip,portable.zip", f"/out:{exe.name}", info.name,
            str(SOURCE / "Portable.cs"), str(SOURCE / "Setup.cs"),
        ], cwd=temp, check=True)
        with exe.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        sidecar = exe.with_suffix(".exe.sha256")
        sidecar.write_text(f"{checksum}  {exe.name}\n", encoding="ascii")
        exe.replace(target)
        sidecar.replace(destination / sidecar.name)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(build(args.package, args.output))
