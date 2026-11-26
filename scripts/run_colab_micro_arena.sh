#!/usr/bin/env bash
# =============================================================================
# scripts/run_colab_micro_arena.sh  (Suite B — Instant Debug-API Micro Arena)
# Runs Protoss + Zerg + Terran mid/late-game tactical & micro drills across Colab / Linux
# vCPUs with `RequestRestartGame` (~0.3s reset) and outputs JSON + Markdown PASS/FAIL.
#
# Usage:
#   bash scripts/run_colab_micro_arena.sh
#   bash scripts/run_colab_micro_arena.sh --races T --repeats 5
#   bash scripts/run_colab_micro_arena.sh --races Z --repeats 5
#   bash scripts/run_colab_micro_arena.sh --drills tvp_storm_colossus_emp,zvp_skytoss_storm,revealed_lurker_engage --repeats 5
#   bash scripts/run_colab_micro_arena.sh --dry-run
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ulimit -n 65536 2>/dev/null || true
export SC2PATH="${SC2PATH:-/content/StarCraftII}"
export SC2_NATIVE_LINUX=1
export PYTHONPATH="$REPO_ROOT/.linux_vendor:$REPO_ROOT:${PYTHONPATH:-}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/content/.venv312/bin/python" ]]; then
    PYTHON_BIN="/content/.venv312/bin/python"
  elif [[ -x "$REPO_ROOT/.venv-linux/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv-linux/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

OUT_DIR="${OUT_DIR:-/content/drive/MyDrive/sc2_colab/reports/micro_arena}"
DRILLS="${DRILLS:-all}"
RACES="${RACES:-all}"
REPEATS="${REPEATS:-3}"
WORKERS="${WORKERS:-0}"
GAME_STEP="${GAME_STEP:-4}"
MAP_NAME="${MAP_NAME:-}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)    PYTHON_BIN="$2"; shift 2 ;;
    --out-dir)   OUT_DIR="$2"; shift 2 ;;
    --drills)    DRILLS="$2"; shift 2 ;;
    --races)     RACES="$2"; shift 2 ;;
    --repeats)   REPEATS="$2"; shift 2 ;;
    --workers)   WORKERS="$2"; shift 2 ;;
    --game-step) GAME_STEP="$2"; shift 2 ;;
    --map)       MAP_NAME="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=1; shift ;;
    *)           shift ;;
  esac
done

mkdir -p "$OUT_DIR"

EXTRA=()
if [[ -n "$MAP_NAME" ]]; then
  EXTRA+=(--map "$MAP_NAME")
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  EXTRA+=(--dry-run)
fi

exec "$PYTHON_BIN" scripts/micro_arena.py \
  --drills "$DRILLS" \
  --races "$RACES" \
  --repeats "$REPEATS" \
  --workers "$WORKERS" \
  --game-step "$GAME_STEP" \
  --out "${OUT_DIR}/micro_arena_results.json" \
  "${EXTRA[@]}"
