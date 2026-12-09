"""Run one Isaac episode process, surviving the simulator's own instability.

Isaac occasionally segfaults right after start-up, or hangs while shutting
down after the episode result was already written. ``run_isaac`` treats the
episode as done as soon as ``is_done()`` sees its result (rollout file or
BC_EVAL line), kills a process that lingers after that, and retries a process
that died or hung without producing a result.
"""
import os
import signal
import subprocess
import time


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_isaac(cmd, log, is_done, *, cwd=None, attempts=3, timeout_s=1800.0,
              exit_grace_s=120.0, poll_s=2.0, label=""):
    """Run ``cmd`` with output to ``log`` until ``is_done()``; raise if never done.

    - finished result + clean exit                 -> done
    - result written, process still alive after exit_grace_s -> killed, done
    - crash / non-zero exit / timeout_s without a result -> retried (attempts total)
    """
    last = "never started"
    for attempt in range(1, attempts + 1):
        if attempt > 1 and os.path.exists(log):
            # Keep the failed attempt's log aside: parsers expect one run per log.
            os.replace(log, f"{log}.failed{attempt - 1}")
        with open(log, "w") as f:
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            start = time.monotonic()
            done_at = None
            while True:
                code = proc.poll()
                if code is not None:
                    break
                now = time.monotonic()
                if done_at is None and is_done():
                    done_at = now
                if done_at is not None and now - done_at > exit_grace_s:
                    _kill_group(proc)
                    print(f"[RUNNER] {label} result written but process hung on exit: killed",
                          flush=True)
                    return
                if now - start > timeout_s:
                    _kill_group(proc)
                    code = "timeout"
                    break
                time.sleep(poll_s)
        if is_done():
            if code not in (0, "timeout"):
                print(f"[RUNNER] {label} exit code {code} after writing its result: kept",
                      flush=True)
            return
        last = f"exit code {code}" if code != "timeout" else f"no result after {timeout_s:.0f}s"
        print(f"[RUNNER] {label} attempt {attempt}/{attempts} failed ({last})", flush=True)
    raise RuntimeError(f"{label} failed after {attempts} attempts ({last}); see {log}")
