#!/usr/bin/env bash
# scripts/run_macro_verify_linux.sh
# Runs fast Headless Linux SC2 5:00 macro verification & knob sweeps inside WSL2 / Linux
# using `.venv-linux`, `~/StarCraftII` (SC2 4.10.0), persistent SC2 workers & RequestRestartGame.
#
# Examples:
#   # Sweep probes-before-natural (16..20) across all 3 races (6 persistent headless workers):
#   bash scripts/run_macro_verify_linux.sh --races P,T,Z --ai-builds Macro,Rush,Timing \
#       --difficulty VeryHard --sweep "nat_at_workers=16,17,18,19,20" --workers 6 --game-step 8
#
#   # Verify Top_Ladder simulator winners across Macro/Rush/Timing/Air + multi-fidelity step 4:
#   bash scripts/run_macro_verify_linux.sh --sim-results reports/macro_sim_top_ladder.json \
#       --races P,T,Z --ai-builds Macro,Rush,Timing,Air --difficulty VeryHard \
#       --workers 6 --game-step 8 --verify-top-step 4 --calibrate

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SC2PATH="${SC2PATH:-$HOME/StarCraftII}"
export SC2_NATIVE_LINUX=1
VENV_PY="$REPO_ROOT/.venv-linux/bin/python"
VENDOR_DIR="$REPO_ROOT/.linux_vendor"

if [ ! -x "$VENV_PY" ]; then
  echo "[ERROR] Linux venv not found at $VENV_PY. Run: bash scripts/setup_linux_sc2.sh" >&2
  exit 1
fi
if [ ! -d "$SC2PATH/Versions" ]; then
  echo "[ERROR] Linux Headless SC2 not found at $SC2PATH. Run: bash scripts/setup_linux_sc2.sh" >&2
  exit 1
fi

# Ensure lowercase maps/ symlink exists for Linux SC2_x64
if [ -d "$SC2PATH/Maps" ]; then
  if [ ! -e "$SC2PATH/maps" ]; then
    ln -sfn "$SC2PATH/Maps" "$SC2PATH/maps"
  elif [ -d "$SC2PATH/maps" ] && [ ! -L "$SC2PATH/maps" ]; then
    find "$SC2PATH/Maps" -maxdepth 1 -name "*.SC2Map" -exec ln -sfn {} "$SC2PATH/maps/" \;
  fi
fi

export PYTHONPATH="$VENDOR_DIR:$REPO_ROOT:${PYTHONPATH:-}"
ulimit -n 65536 2>/dev/null || true
cd "$REPO_ROOT"
exec "$VENV_PY" scripts/macro_verify.py "$@"
