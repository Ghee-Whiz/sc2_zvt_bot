"""
scripts/colab_run_suite_and_disconnect.py
Google Colab auto-disconnect wrapper for `run_colab_macro_suite.sh`,
`run_colab_midlate_suite.sh`, `run_colab_combat_arena.sh`, or `run_colab_micro_arena.sh`.

Runs the selected suite with live stdout + Google Drive log teeing, flushes &
unmounts Google Drive, and automatically calls `google.colab.runtime.unassign()`
in a `finally` block so high-vCPU Colab compute units are never left burning.

IMPORTANT — run IN-KERNEL via `%run` (NOT `!python3`), because `runtime.unassign()`
requires the active IPython kernel comm channel:
  %cd /content/who-main
  %run scripts/colab_run_suite_and_disconnect.py
  # Or for the mid/late + Tier 2 combat + Suite B micro battery:
  # %env SUITE_SCRIPT=scripts/run_colab_midlate_suite.sh
  # %run scripts/colab_run_suite_and_disconnect.py --only fast --resume
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

# --- Customize here ---
SUITE_SCRIPT: str = os.environ.get("SUITE_SCRIPT", "scripts/run_colab_macro_suite.sh")
SUITE_ARGS: list[str] = ["--python", "/content/.venv312/bin/python", "--resume"]
# Examples:
# SUITE_SCRIPT = "scripts/run_colab_midlate_suite.sh"
# SUITE_ARGS = ["--python", "/content/.venv312/bin/python", "--only", "fast", "--resume"]
# SUITE_ARGS = ["--python", "/content/.venv312/bin/python", "--only", "econ,race,cheese", "--resume"]

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/drive/MyDrive/sc2_colab/reports"))
AUTO_DISCONNECT: bool = os.environ.get("AUTO_DISCONNECT", "1") != "0"
SYNC_WAIT_SEC: int = 5


def _in_ipython_kernel() -> bool:
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]

        return get_ipython() is not None
    except Exception:
        return False


def _unassign_colab_runtime() -> None:
    try:
        from google.colab import drive, runtime  # type: ignore[import-not-found]

        if not _in_ipython_kernel():
            print(
                "[Colab][WARN] Running outside IPython kernel (did you use `!python3` instead of `%run`?). "
                "runtime.unassign() may fail — prefer `%run scripts/colab_run_suite_and_disconnect.py`!",
                file=sys.stderr,
            )
        print(f"[Colab] Flushing filesystem + Google Drive before disconnect...")
        if hasattr(os, "sync"):
            os.sync()
        try:
            drive.flush_and_unmount()
        except Exception as exc:
            print(f"[Colab] Note: drive.flush_and_unmount() skipped/warned: {exc}")
        time.sleep(SYNC_WAIT_SEC)
        print("[Colab] Disconnecting runtime via runtime.unassign()...")
        runtime.unassign()
    except ImportError:
        print("[Colab] Not running inside Google Colab; skipping runtime.unassign().")
    except Exception as exc:
        print(f"[Colab] Warning: runtime.unassign() failed: {exc}", file=sys.stderr)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    suite_script = Path(SUITE_SCRIPT)
    if not suite_script.is_absolute():
        suite_script = repo_root / suite_script
    extra_cli = sys.argv[1:]
    cmd = ["bash", str(suite_script), *SUITE_ARGS, *extra_cli]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = OUT_DIR / f"suite_run_{ts}.log"

    print(f"[Wrapper] Command : {' '.join(cmd)}")
    print(f"[Wrapper] Log file: {log_path}")
    print(f"[Wrapper] Auto-disconnect: {AUTO_DISCONNECT}")

    t0 = time.time()
    rc = 1
    interrupted = False
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log_fp:
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fp.write(line)
            rc = proc.wait()
        elapsed_min = (time.time() - t0) / 60.0
        print(f"\n[Wrapper] Suite exited with code={rc} in {elapsed_min:.1f} min.")
        print(f"[Wrapper] Summary : {OUT_DIR / 'SUITE_SUMMARY.md'}")
        print(f"[Wrapper] Full log: {log_path}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n[Wrapper] Interrupted by user (Ctrl+C); NOT disconnecting runtime.")
        return 130
    finally:
        if AUTO_DISCONNECT and not interrupted:
            _unassign_colab_runtime()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
