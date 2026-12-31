import re
from pathlib import Path

import yaml


def test_release_waits_for_the_complete_ci_workflow():
    root = Path(__file__).resolve().parents[1]
    ci = yaml.safe_load((root / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    release = yaml.safe_load((root / ".github/workflows/release.yml").read_text(encoding="utf-8"))
    triggers = ci.get("on", ci.get(True))
    assert "workflow_call" in triggers
    jobs = release["jobs"]
    assert jobs["quality"]["uses"] == "./.github/workflows/ci.yml"
    assert jobs["build"]["needs"] == "quality"
    assert jobs["release"]["needs"] == ["build"]
    assert jobs["pypi"]["needs"] == ["build"]


def test_branch_coverage_is_enabled_without_weakening_the_gate():
    root = Path(__file__).resolve().parents[1]
    # Keep this check text-based: pyproject is TOML, not YAML.
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "branch = true" in text
    assert "--cov-fail-under=65" in (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")


def test_ci_tools_are_hash_locked_and_gitleaks_is_checksummed():
    root = Path(__file__).resolve().parents[1]
    ci_text = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    release_text = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "--require-hashes -r requirements/ci-tools.txt" in ci_text
    assert "--require-hashes -r requirements/ci-tools.txt" in release_text
    assert "pip-audit -r /tmp/requirements-audit.txt --no-deps --disable-pip --strict" in ci_text
    assert "sha256sum -c -" in ci_text
    assert "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb" in ci_text
    assert "curl -sSfL https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz | tar" not in ci_text
    lock = (root / "requirements/ci-tools.txt").read_text(encoding="utf-8")
    packages = [line for line in lock.splitlines() if "==" in line and not line.startswith(" ")]
    assert packages and lock.count("--hash=sha256:") >= len(packages)
    assert "pip-audit==" in lock and "build==" in lock and "ruff==" in lock and "twine==" in lock


def test_cpu_slow_ci_excludes_gpu_marker():
    root = Path(__file__).resolve().parents[1]
    ci_text = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert 'pytest -m "slow and not gpu"' in ci_text
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert '"gpu: requires a CUDA or ROCm GPU' in pyproject


def test_version_matches_dated_changelog_heading():
    root = Path(__file__).resolve().parents[1]
    init_text = (root / "src/brewery_ai/__init__.py").read_text(encoding="utf-8")
    version = re.search(r'__version__\s*=\s*"([^"]+)"', init_text).group(1)
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(version)} - \d{{4}}-\d{{2}}-\d{{2}}", changelog, re.M)


def test_sdist_excludes_internal_files():
    root = Path(__file__).resolve().parents[1]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.hatch.build.targets.sdist]" in text
    for pattern in [
        '"/AUDIT-*.md"',
        '"/FIXING-PLAN.md"',
        '"/LOCAL-CHANGES.md"',
        '"/calibration.jsonl"',
        '"/docs/*-local.md"',
        '"/docs/TEST-ROADMAP.md"',
        '"/home"',
        '"/.hypothesis"',
    ]:
        assert pattern in text


def test_release_workflow_checks_version_changelog_and_artifacts():
    root = Path(__file__).resolve().parents[1]
    text = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    for needle in [
        "workflow_dispatch",
        "Verify tag matches package version",
        "Verify changelog has release heading",
        "twine check dist/*",
        "/tmp/smoke/bin/brewery --version",
        "gh release create",
        "GH_REPO: ${{ github.repository }}",
        "if: startsWith(github.ref, 'refs/tags/v')",
    ]:
        assert needle in text


def test_pypi_publishing_uses_trusted_publishing_not_a_token():
    root = Path(__file__).resolve().parents[1]
    text = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    job = text[text.index("\n  pypi:") :]
    assert "id-token: write" in job and "environment: pypi" in job
    assert "if: startsWith(github.ref, 'refs/tags/v')" in job
    assert "password:" not in text and "PYPI" not in re.sub(r"#.*", "", text)
    assert re.search(r"pypa/gh-action-pypi-publish@[0-9a-f]{40}", job)
