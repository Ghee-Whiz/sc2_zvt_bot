#!/usr/bin/env bash
# scripts/run_colab_combat_arena.sh
# Runs the Tier 2 Instant Mid/Late-Game Multi-Race Combat Micro-Arena on Colab / Headless Linux.
#
# Examples:
#   # Full 16-scenario Terran combat arena (default, 5 rounds each = 80 fights in ~60-90s!)
#   bash scripts/run_colab_combat_arena.sh
#
#   # Run Protoss, Zerg, or ALL 28 scenarios across all 3 races:
#   RACE=Protoss bash scripts/run_colab_combat_arena.sh
#   RACE=Zerg bash scripts/run_colab_combat_arena.sh
#   RACE=all bash scripts/run_colab_combat_arena.sh
#
#   # A/B diff against a previous baseline & fail on regression:
#   bash scripts/run_colab_combat_arena.sh --baseline /content/drive/MyDrive/sc2_colab/reports/combat_arena_terran_prev.json --fail-on-regression

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ulimit -n 65536 2>/dev/null || true
export SC2PATH="${SC2PATH:-/content/StarCraftII}"
export SC2_NATIVE_LINUX=1
export PYTHONPATH="$REPO_ROOT/.linux_vendor:$REPO_ROOT:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON_BIN:-/content/.venv312/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  if [ -x "$REPO_ROOT/.venv-linux/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv-linux/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

RACE="${RACE:-Terran}"
RACE_SLUG="$(printf '%s' "$RACE" | tr '[:upper:],' '[:lower:]_')"
OUT_DIR="${OUT_DIR:-/content/drive/MyDrive/sc2_colab/reports}"
mkdir -p "$OUT_DIR"

exec "$PYTHON_BIN" scripts/combat_arena.py \
  --race "$RACE" \
  --rounds "${ROUNDS:-5}" \
  --workers "${WORKERS:-0}" \
  --game-step "${GAME_STEP:-4}" \
  --out "$OUT_DIR/combat_arena_${RACE_SLUG}.json" \
  "$@"
