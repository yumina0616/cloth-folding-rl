import sys
from pathlib import Path

import pytest

from scripts.learning.isaac_runner import run_isaac


def script(tmp_path, body):
    path = tmp_path / "job.py"
    path.write_text(body)
    return [sys.executable, str(path)]


def test_crash_then_success_retries(tmp_path):
    marker = tmp_path / "count"
    result = tmp_path / "result.json"
    cmd = script(tmp_path, f"""
import pathlib, sys
m = pathlib.Path({str(marker)!r}); n = int(m.read_text()) if m.exists() else 0
m.write_text(str(n + 1))
if n == 0:
    sys.exit(139)
pathlib.Path({str(result)!r}).write_text("{{}}")
""")
    log = tmp_path / "ep.log"
    run_isaac(cmd, log, result.is_file, attempts=3, poll_s=0.05)
    assert result.is_file() and marker.read_text() == "2"
    assert Path(f"{log}.failed1").is_file()


def test_hang_after_result_is_killed_and_kept(tmp_path):
    result = tmp_path / "result.json"
    cmd = script(tmp_path, f"""
import pathlib, time
pathlib.Path({str(result)!r}).write_text("{{}}")
time.sleep(60)
""")
    run_isaac(cmd, tmp_path / "ep.log", result.is_file, exit_grace_s=0.5, poll_s=0.05)
    assert result.is_file()


def test_result_line_with_nonzero_exit_is_kept(tmp_path):
    log = tmp_path / "ep.log"
    cmd = script(tmp_path, "print('\\nBC_EVAL {}', flush=True); raise SystemExit(1)")
    run_isaac(cmd, log, lambda: "\nBC_EVAL " in log.read_text(), poll_s=0.05)


def test_timeout_without_result_fails_after_attempts(tmp_path):
    cmd = script(tmp_path, "import time; time.sleep(60)")
    with pytest.raises(RuntimeError, match="2 attempts"):
        run_isaac(cmd, tmp_path / "ep.log", lambda: False, attempts=2,
                  timeout_s=0.5, poll_s=0.05)
