"""The command line, run as a real subprocess."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from conftest import GAP_AND_CAP, ONE_BLOCK, ROOT, SEALED_WALL, SHORTEST, assert_schema_valid


def _cli(tmp_path, *args):
    env = {**os.environ, "LLM_PROVIDER": "builtin", "PYTHONPATH": str(ROOT), "NAVAGENT_HOME": str(tmp_path / "home")}
    return subprocess.run([sys.executable, "-m", "navagent", *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, cwd=tmp_path, timeout=120)


def test_plan_prints_a_summary_and_writes_the_result(tmp_path):
    out = tmp_path / "result.json"
    proc = _cli(tmp_path, "plan", ONE_BLOCK, SHORTEST, "--out", out, "--log-dir", tmp_path / "logs")
    assert proc.returncode == 0, proc.stderr
    result = json.loads(out.read_text(encoding="utf-8"))
    assert_schema_valid(result)
    assert result["status"] == "ok"
    assert "* R1" in proc.stdout and "recommended" in proc.stdout
    assert len(list((tmp_path / "logs").glob("*.jsonl"))) == 1


def test_plan_json_and_session(tmp_path):
    session = tmp_path / "session.json"
    assert _cli(tmp_path, "plan", ONE_BLOCK, "--session", session).returncode == 0
    proc = _cli(tmp_path, "plan", ONE_BLOCK, GAP_AND_CAP, "--session", session, "--json")
    result = json.loads(proc.stdout)
    assert result["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    assert len(json.loads(session.read_text(encoding="utf-8"))["history"]) == 2


def test_exit_codes(tmp_path):
    proc = _cli(tmp_path, "plan", SEALED_WALL)
    assert proc.returncode == 0 and "No valid route" in proc.stdout or "closes the whole passage" in proc.stdout
    proc = _cli(tmp_path, "plan", tmp_path / "missing.json")
    assert proc.returncode == 1 and "not found" in proc.stderr
