#!/usr/bin/env bash
# =============================================================================
# scripts/colab_pull_updates.sh
# Overlays updated StandProtoss, StandTerran, StandZerg builds, standalone_v2,
# *_builds.yml, and Colab suite/arena scripts from a cloned `sc2_zvt_bot` repo
# directly into `/content/who-main` (or any target workspace path).
#
# Usage in Google Colab:
#   # First time (clone) or subsequent runs (pull):
#   !git -C /content/sc2_zvt_bot pull --ff-only || git clone https://github.com/Ghee-Whiz/sc2_zvt_bot.git /content/sc2_zvt_bot
#   !bash /content/sc2_zvt_bot/scripts/colab_pull_updates.sh /content/who-main
# =============================================================================
set -euo pipefail

SRC_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST_REPO="${1:-/content/who-main}"

if [[ ! -d "$DST_REPO" ]]; then
  echo "[ERROR] Target workspace not found: $DST_REPO" >&2
  exit 1
fi

sync_dir() {
  local src="$1"
  local dst="$2"
  if [[ -d "$src" ]]; then
    mkdir -p "$dst"
    cp -rf "$src/." "$dst/"
  fi
}

echo "[colab_pull_updates] Overlaying $SRC_REPO -> $DST_REPO"

# 1. Race bots (P, T, Z)
sync_dir "$SRC_REPO/StandProtoss/current/bot/really/bot" "$DST_REPO/bot/really/bot"
sync_dir "$SRC_REPO/StandTerran/current/bot/why/bot"     "$DST_REPO/bot/why/bot"
sync_dir "$SRC_REPO/StandZerg/current/bot/what/bot"      "$DST_REPO/bot/what/bot"

# 2. Shared standalone_v2 + top-level bot/iwsp_*.py
if [[ -d "$SRC_REPO/standalone_v2" ]]; then
  sync_dir "$SRC_REPO/standalone_v2" "$DST_REPO/standalone_v2"
elif [[ -d "$SRC_REPO/StandProtoss/current/standalone_v2" ]]; then
  sync_dir "$SRC_REPO/StandProtoss/current/standalone_v2" "$DST_REPO/standalone_v2"
fi

for f in iwsp_helpers.py iwsp_policy.py; do
  if [[ -f "$SRC_REPO/StandProtoss/current/bot/$f" ]]; then
    cp -f "$SRC_REPO/StandProtoss/current/bot/$f" "$DST_REPO/bot/$f"
  fi
done

# 3. Build order YAMLs (root + per-race subdirs)
for pair in "protoss_builds.yml:really" "terran_builds.yml:why" "zerg_builds.yml:what"; do
  yml="${pair%%:*}"
  sub="${pair##*:}"
  if [[ -f "$SRC_REPO/$yml" ]]; then
    cp -f "$SRC_REPO/$yml" "$DST_REPO/$yml"
    if [[ -d "$DST_REPO/bot/$sub" ]]; then
      cp -f "$SRC_REPO/$yml" "$DST_REPO/bot/$sub/$yml"
    fi
  fi
done

# 4. Colab suite & arena scripts
sync_dir "$SRC_REPO/scripts" "$DST_REPO/scripts"
chmod +x "$DST_REPO"/scripts/*.sh 2>/dev/null || true

# 5. Version metadata
for r in StandProtoss StandTerran StandZerg; do
  if [[ -f "$SRC_REPO/$r/VERSION.json" ]]; then
    mkdir -p "$DST_REPO/$r"
    cp -f "$SRC_REPO/$r/VERSION.json" "$DST_REPO/$r/VERSION.json"
    ver="$(python3 -c "import json; d=json.load(open('$SRC_REPO/$r/VERSION.json')); print(f\"v{d['version']} (sha={d.get('policy_sha256','?')})\")" 2>/dev/null || echo "?")"
    echo "  Synced $r: $ver"
  fi
done

echo "[colab_pull_updates] Done! Ready to run suites in $DST_REPO."
