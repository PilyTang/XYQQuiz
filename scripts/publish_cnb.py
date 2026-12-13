"""Publish the portable ZIP and self-extractor before updating CNB metadata.

Credentials are read from a private file or CNB_TOKEN, never stored in Git.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import tempfile
import traceback
from urllib.parse import urlparse
import zipfile

import httpx

from xyq_quiz.updates import MAX_BYTES, REPOSITORY, MANIFEST_URL, validate_manifest, version_tuple

API = "https://api.cnb.cool/pilytang/XYQQuiz"


def read_token(path: Path | None) -> str:
    raw = path.read_text(encoding="utf-8-sig") if path else os.environ.get("CNB_TOKEN", "")
    candidates = [line.split(":", 1)[-1].strip() for line in raw.splitlines()]
    candidates = [value for value in candidates if re.fullmatch(r"[A-Za-z0-9_.-]{24,}", value)]
    if len(candidates) != 1:
        raise ValueError("请提供只包含一个有效令牌的私有文件或 CNB_TOKEN")
    return candidates[0]


def checksum_path(asset: Path) -> Path:
    return asset.with_name(asset.name + ".sha256")


def checked_digest(asset: Path) -> str:
    with asset.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum_path(asset).read_text(encoding="ascii").split() != [digest, asset.name]:
        raise ValueError(f"{asset.name} SHA-256 或校验文件名不符")
    return digest


def setup_path(package: Path) -> Path:
    return package.with_name(package.stem + "-Setup.exe")


def manifest_text(manifest: dict) -> str:
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError("版本清单超过客户端大小限制")
    return text


def prepare(package: Path, notes_path: Path, setup: Path | None = None) -> dict:
    with zipfile.ZipFile(package) as archive:
        manifests = [name for name in archive.namelist() if name.endswith("/_internal/build-manifest.json")]
        if len(manifests) != 1:
            raise ValueError("包内必须有唯一构建清单")
        version = json.loads(archive.read(manifests[0]))["app_version"]
    version_tuple(version)
    expected_name = f"XYQQuiz-v{version}-win10-win11-x64.zip"
    if package.name != expected_name:
        raise ValueError("安装包名称与构建版本不一致")
    setup = setup or setup_path(package)
    if setup.name != setup_path(package).name:
        raise ValueError("自解压文件名称与构建版本不一致")
    digest = checked_digest(package)
    setup_digest = checked_digest(setup)
    # build_sfx embeds the original ZIP verbatim. Reject a stale same-version
    # Setup even if both independently have valid checksums.
    with package.open("rb") as source, setup.open("rb") as binary:
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as payload, \
                mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as image:
            if image[:2] != b"MZ" or image.find(payload) < 0:
                raise ValueError("自解压程序与便携 ZIP 内容不一致")
    base = f"{REPOSITORY}/-/releases/download/v{version}/"
    manifest = validate_manifest({
        "schema_version": 1, "version": version,
        "download_url": base + package.name, "sha256": digest,
        "setup_url": base + setup.name, "setup_sha256": setup_digest,
        "notes": notes_path.read_text(encoding="utf-8"),
    })
    manifest_text(manifest)
    return manifest


def release_body(manifest: dict) -> str:
    return (
        f"[下载自解压包（EXE，推荐）]({manifest['setup_url']}) · "
        f"[下载便携包（ZIP）]({manifest['download_url']})\n\n"
        "更新前请先退出 XYQQuiz。自解压包可选择目录并保留原有数据。"
        "使用 ZIP 时请解压到新目录。\n\n" + manifest["notes"]
    )


def verify_downloads(public: httpx.Client, manifest: dict) -> None:
    for url_key, digest_key in (("download_url", "sha256"), ("setup_url", "setup_sha256")):
        url = manifest[url_key]
        expected = manifest[digest_key]
        filename = url.rsplit("/", 1)[1]
        print(f"Verifying anonymous download: {filename}", flush=True)
        digest = hashlib.sha256()
        with public.stream("GET", url) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{filename} 公开下载 SHA-256 不一致，未更新 latest.json")
        sidecar = public.get(url + ".sha256")
        sidecar.raise_for_status()
        if sidecar.content.decode("ascii").split() != [expected, filename]:
            raise ValueError(f"{filename} 公开校验文件不一致，未更新 latest.json")


def publish(package: Path, setup: Path, manifest: dict, token: str, *, replace_existing: bool = False) -> None:
    body = release_body(manifest)
    # No token in URL, command arguments, stored remote config, or console output.
    env = os.environ.copy()
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "http.https://cnb.cool/.extraheader",
        "GIT_CONFIG_VALUE_0": "Authorization: Basic " + base64.b64encode(f"cnb:{token}".encode()).decode(),
        "GIT_CONFIG_KEY_1": "credential.helper", "GIT_CONFIG_VALUE_1": ""})
    for name in list(env):
        if name.startswith("GIT_TRACE") or name == "GIT_CURL_VERBOSE":
            env.pop(name)

    def git(root, *args):
        result = subprocess.run(["git", "-C", str(root), *args], env=env,
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        if result.returncode:
            safe = result.stderr.replace(token, "[redacted]").replace(
                env["GIT_CONFIG_VALUE_0"].removeprefix("Authorization: Basic "), "[redacted]")
            print(safe[:2000], flush=True)
            raise RuntimeError(f"Git {args[0]} 失败；请检查仓库内容读写权限（输出已隐藏以保护凭据）")
        return result.stdout.strip()

    with tempfile.TemporaryDirectory(prefix="xyqquiz-cnb-") as directory:
        print("Preparing CNB release repository...", flush=True)
        root = Path(directory)
        git(root, "clone", "--quiet", REPOSITORY + ".git", "repo")
        root /= "repo"
        git(root, "config", "user.name", "XYQQuiz release")
        git(root, "config", "user.email", "release@xyqquiz.invalid")
        branches = git(root, "branch", "--list", "main")
        if not branches:
            git(root, "checkout", "-b", "main")
        else:
            git(root, "checkout", "main")
        if not git(root, "ls-files"):
            (root / "README.md").write_text("# XYQQuiz 发布仓库\n\nWindows 便携包、更新说明及版本检查信息。\n", encoding="utf-8")
            git(root, "add", "README.md")
            git(root, "commit", "-m", "Initialize XYQQuiz releases")
            git(root, "push", "origin", "HEAD:main")
        latest_path = root / "latest.json"
        if latest_path.exists():
            previous = validate_manifest(json.loads(latest_path.read_text(encoding="utf-8")))
            if version_tuple(previous["version"]) > version_tuple(manifest["version"]):
                raise ValueError("拒绝将最新版本回退到旧版")
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.cnb.api+json"}
        with httpx.Client(headers=headers, timeout=30) as client:
            print("Preparing release and attachments...", flush=True)
            tag = "v" + manifest["version"]
            response = client.get(f"{API}/-/releases/tags/{tag}")
            if response.status_code == 404:
                response = client.post(f"{API}/-/releases", json={
                    "tag_name": tag, "target_commitish": git(root, "rev-parse", "HEAD"),
                    "name": "XYQQuiz " + manifest["version"], "body": body,
                    "draft": True, "prerelease": False, "make_latest": "false"})
            response.raise_for_status()
            release = response.json()
            release_id = release["id"]
            if release.get("draft") or replace_existing:
                for asset in (setup, checksum_path(setup), package, checksum_path(package)):
                    print(f"Uploading {asset.name}...", flush=True)
                    response = client.post(f"{API}/-/releases/{release_id}/asset-upload-url", json={
                        "asset_name": asset.name, "size": asset.stat().st_size,
                        "overwrite": True, "ttl": 0})
                    response.raise_for_status()
                    upload = response.json()
                    parsed = urlparse(upload["upload_url"])
                    if parsed.scheme != "https" or not parsed.hostname:
                        raise ValueError("无效上传地址")
                    # Dedicated client: never send the CNB token to object storage.
                    with asset.open("rb") as stream, httpx.Client(timeout=180) as uploader:
                        uploader.put(upload["upload_url"], content=stream,
                                     headers={"Content-Length": str(asset.stat().st_size)}).raise_for_status()
                    verify_url = upload["verify_url"]
                    if not verify_url.startswith(f"{API}/-/releases/{release_id}/asset-upload-confirmation/"):
                        raise ValueError("上传确认地址不属于此仓库")
                    client.post(verify_url, params={"ttl": 0}).raise_for_status()
                client.patch(f"{API}/-/releases/{release_id}", json={
                    "draft": False, "prerelease": False, "make_latest": "true",
                    "name": "XYQQuiz " + manifest["version"], "body": body}).raise_for_status()
        # Both generations of clients must have a working link before discovery.
        with httpx.Client(follow_redirects=True, timeout=60) as public:
            verify_downloads(public, manifest)
        latest_path.write_bytes(manifest_text(manifest).encode("utf-8"))
        print("Publishing latest.json...", flush=True)
        git(root, "add", "latest.json")
        if git(root, "diff", "--cached", "--name-only"):
            git(root, "commit", "-m", f"Publish update metadata for {tag}")
            git(root, "push", "origin", "HEAD:main")
        response = httpx.get(MANIFEST_URL, follow_redirects=True, timeout=20)
        response.raise_for_status()
        if validate_manifest(response.json()) != manifest:
            raise ValueError("公开版本信息尚未同步，请稍后重试")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--setup", type=Path, help="Defaults to the matching -Setup.exe next to the ZIP")
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--replace-existing", action="store_true",
                        help="Explicitly replace same-version release assets; back up the previous package first")
    args = parser.parse_args()
    try:
        setup = args.setup or setup_path(args.package)
        manifest = prepare(args.package, args.notes, setup)
        output = args.package.parent / f"latest-{manifest['version']}.json"
        output.write_bytes(manifest_text(manifest).encode("utf-8"))
        if not args.prepare_only:
            publish(args.package, setup, manifest, read_token(args.token_file), replace_existing=args.replace_existing)
        print(f"{'Prepared' if args.prepare_only else 'Published and verified'}: {manifest['version']}")
        print(f"Manifest: {output}")
        return 0
    except Exception as error:
        # HTTP exceptions may include signed URLs. Never print exception text.
        status = getattr(getattr(error, "response", None), "status_code", None)
        frames = [f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(error.__traceback__)
                  if Path(frame.filename).name == "publish_cnb.py"]
        print(f"CNB publication failed: {type(error).__name__}, HTTP={status}; latest metadata may remain unchanged.")
        print("Location: " + ", ".join(frames))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
