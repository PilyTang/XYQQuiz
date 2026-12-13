import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import zipfile

import httpx
import pytest

spec = importlib.util.spec_from_file_location("publish_cnb", Path(__file__).parents[2] / "scripts/publish_cnb.py")
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


def write_checksum(asset):
    publisher.checksum_path(asset).write_text(
        hashlib.sha256(asset.read_bytes()).hexdigest() + "  " + asset.name, encoding="ascii")


@pytest.fixture
def pair(tmp_path):
    package = tmp_path / "XYQQuiz-v0.5.6-win10-win11-x64.zip"
    notes = tmp_path / "notes.md"
    notes.write_text("新版本", encoding="utf-8")
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("XYQQuiz/_internal/build-manifest.json", json.dumps({"app_version": "0.5.6"}))
    setup = publisher.setup_path(package)
    setup.write_bytes(b"MZfixture" + package.read_bytes() + b"tail")
    for asset in (package, setup):
        write_checksum(asset)
    return package, notes, setup


def test_prepare_validates_archive_version_and_hash(pair):
    package, notes, setup = pair
    manifest = publisher.prepare(package, notes)
    assert manifest["version"] == "0.5.6"
    assert manifest["download_url"].endswith("/" + package.name)
    assert manifest["setup_url"].endswith("/" + setup.name)
    assert manifest["sha256"] == hashlib.sha256(package.read_bytes()).hexdigest()
    assert manifest["setup_sha256"] == hashlib.sha256(setup.read_bytes()).hexdigest()
    body = publisher.release_body(manifest)
    assert body.index(manifest["setup_url"]) < body.index(manifest["download_url"])
    publisher.checksum_path(package).write_text("0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        publisher.prepare(package, notes)


def test_prepare_requires_matching_setup_even_with_valid_sidecar(pair):
    package, notes, setup = pair
    setup.write_bytes(b"MZold release")
    with pytest.raises(ValueError, match="SHA-256"):
        publisher.prepare(package, notes)
    write_checksum(setup)
    with pytest.raises(ValueError, match="内容不一致"):
        publisher.prepare(package, notes)
    with pytest.raises(ValueError, match="名称"):
        publisher.prepare(package, notes, setup.with_name("other.exe"))
    setup.unlink()
    with pytest.raises(FileNotFoundError):
        publisher.prepare(package, notes)


@pytest.mark.parametrize("broken", [None, ".zip", ".zip.sha256", "-Setup.exe", "-Setup.exe.sha256"])
def test_verify_downloads_checks_both_payloads_and_checksums(pair, broken):
    package, notes, setup = pair
    manifest = publisher.prepare(package, notes)
    requests = []

    def serve(request):
        assert "authorization" not in request.headers
        requests.append(request.url.path)
        filename = request.url.path.rsplit("/", 1)[1]
        data = (package.parent / filename).read_bytes()
        if broken and filename.endswith(broken):
            data = b"corrupt"
        return httpx.Response(200, content=data)

    with httpx.Client(transport=httpx.MockTransport(serve)) as public:
        if broken:
            with pytest.raises(ValueError, match="未更新 latest.json"):
                publisher.verify_downloads(public, manifest)
        else:
            publisher.verify_downloads(public, manifest)
            assert {name.rsplit("/", 1)[1] for name in requests} == {
                package.name, setup.name, package.name + ".sha256", setup.name + ".sha256"}


@pytest.mark.parametrize("missing", [False, True])
def test_publication_requires_all_four_assets_before_latest(pair, monkeypatch, missing):
    package, notes, setup = pair
    manifest = publisher.prepare(package, notes)
    uploaded = {}
    confirmed = set()
    downloaded = set()
    pushed = []
    assets = {p.name for p in (setup, publisher.checksum_path(setup),
                                package, publisher.checksum_path(package))}

    def fake_git(command, **kwargs):
        _, _, directory, action, *args = command
        root = Path(directory)
        if action == "clone":
            (root / "repo").mkdir()
        if action == "push":
            assert confirmed == downloaded == assets
            pushed.append(json.loads((root / "latest.json").read_bytes()))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    def serve(request):
        url = str(request.url)
        name = request.url.path.rsplit("/", 1)[-1]
        if request.url.host == "api.cnb.cool":
            if request.method == "GET":
                return httpx.Response(404)
            if url == publisher.API + "/-/releases":
                assert json.loads(request.content)["draft"]
                return httpx.Response(200, json={"id": 42, "draft": True})
            if name == "asset-upload-url":
                asset = json.loads(request.content)["asset_name"]
                return httpx.Response(200, json={
                    "upload_url": "https://store.example/" + asset,
                    "verify_url": publisher.API + "/-/releases/42/asset-upload-confirmation/" + asset})
            if "/asset-upload-confirmation/" in url:
                assert name in uploaded
                confirmed.add(name)
                return httpx.Response(200)
            assert request.method == "PATCH" and confirmed == assets
            assert manifest["setup_url"] in json.loads(request.content)["body"]
            return httpx.Response(200)
        assert "authorization" not in request.headers
        if request.url.host == "store.example":
            uploaded[name] = request.content
            return httpx.Response(200)
        assert name in assets and not pushed
        if missing and name == setup.name:
            return httpx.Response(404)
        downloaded.add(name)
        return httpx.Response(200, content=uploaded[name])

    client_class = httpx.Client
    monkeypatch.setattr(publisher.subprocess, "run", fake_git)
    monkeypatch.setattr(httpx, "Client", lambda **kw: client_class(transport=httpx.MockTransport(serve), **kw))
    monkeypatch.setattr(httpx, "get", lambda *args, **kw: httpx.Response(
        200, json=pushed[-1], request=httpx.Request("GET", publisher.MANIFEST_URL)))
    if missing:
        with pytest.raises(httpx.HTTPStatusError):
            publisher.publish(package, setup, manifest, "dummy")
        assert pushed == []
    else:
        publisher.publish(package, setup, manifest, "dummy")
        assert pushed == [manifest]


def test_token_parser_accepts_private_note_and_rejects_ambiguity(tmp_path):
    path = tmp_path / "private.txt"
    path.write_text("description:release\ngit username:cnb\ntoken:" + "x" * 27)
    assert publisher.read_token(path) == "x" * 27
    path.write_text("x" * 27 + "\n" + "y" * 27)
    with pytest.raises(ValueError):
        publisher.read_token(path)
