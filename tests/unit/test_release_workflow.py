from pathlib import Path


ROOT = Path(__file__).parents[2]


def test_release_workflow_uses_tag_sha_and_requires_polyform_noncommercial() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )

    assert "actions/checkout@v7" in workflow
    assert "actions/setup-python@v6" in workflow
    assert 'Test-Path -LiteralPath ".\\LICENSE"' in workflow
    assert "# PolyForm Noncommercial License 1.0.0" in workflow
    assert 'license = "PolyForm-Noncommercial-1.0.0"' in workflow
    assert "-Commit $env:GITHUB_SHA" in workflow
    assert "--require-hashes -r requirements-release.txt" in workflow
    assert "--self-test" in workflow
    assert "Get-FileHash" in workflow
    assert "gh release create" in workflow


def test_release_publishes_both_formats_and_validates_before_announcement() -> None:
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assets = workflow.split("$Assets = @(", 1)[1].split("$ReleaseChannelArguments", 1)[0]
    for suffix in (".zip", ".zip.sha256", "-Setup.exe", "-Setup.exe.sha256"):
        assert f'XYQQuiz-v$Version-win10-win11-x64{suffix}"' in assets
    assert workflow.index("--prepare-only") < workflow.index("gh release create")
    cnb = workflow.split("Publish to CNB when configured")[1]
    assert '--setup "release/XYQQuiz-v$Version-win10-win11-x64-Setup.exe"' in cnb
    assert '--package "release/XYQQuiz-v$Version-win10-win11-x64.zip"' in cnb
