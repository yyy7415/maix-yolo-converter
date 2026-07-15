from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "nt", reason="The distribution privacy scanner targets Windows PowerShell")
def test_privacy_scanner_accepts_sanitized_worktree():
    result = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(ROOT / "scripts" / "privacy_scan.ps1"),
            "-SkipHistory", "-SkipCommitMetadata",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_privacy_workflow_runs_on_push_and_pull_request():
    path = ROOT / ".github" / "workflows" / "privacy-scan.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = workflow["on"] if "on" in workflow else workflow[True]
    assert "push" in triggers
    assert "pull_request" in triggers
    job = workflow["jobs"]["privacy-scan"]
    assert job["runs-on"] == "windows-latest"
    assert any("privacy_scan.ps1" in step.get("run", "") for step in job["steps"])
