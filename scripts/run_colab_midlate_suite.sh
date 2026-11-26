#!/usr/bin/env bash
# =============================================================================
# scripts/run_colab_midlate_suite.sh  (Suite A + Tier 2 — Mid & Late Game Battery)
# Tests Mid-Game (5:00 -> 12:00 / 14:00), Late-Game (12:00 -> 20:00) macro,
# expansion anti-block, composition pivots, mine-out resilience, closing, and
# Tier 2 Instant Mid/Late Combat Micro-Arena across Protoss, Terran, and Zerg
# on Google Colab / high-vCPU Headless Linux (--workers 0).
#
# Usage:
#   bash scripts/run_colab_midlate_suite.sh --resume
#   bash scripts/run_colab_midlate_suite.sh --python /content/.venv312/bin/python --resume
#   bash scripts/run_colab_midlate_suite.sh --only mid,combat --resume
#   bash scripts/run_colab_midlate_suite.sh --only fast --resume
#   bash scripts/run_colab_midlate_suite.sh --dry-run
#
# Stages (--only supports comma-separated lists & presets):
#   all     - Run all 7 stages (default)
#   fast    - Quick mid/late signal check: 1-map mid + pivot + combat + micro (~6-9m)
#   mid     - Stage 1: Mid-game (0:00 -> 12:00) P / Z / T POV across 3 ladder maps
#   pivot   - Stage 2: Composition pivots & late-threat checks (0:00 -> 14:00)
#   late    - Stage 3: Late-game (0:00 -> 20:00) mine-out, capitals & closing
#   mirror  - Stage 4: Mirror matchups PvP / TvT / ZvZ (0:00 -> 14:00)
#   ai      - Stage 5: 3-race macro endurance vs CheatInsane P/T/Z AI (0:00 -> 15:00)
#   combat  - Stage 6: Tier 2 Instant Terran Combat Micro-Arena (12 scenarios + TankEff/FF%)
#   micro   - Stage 7: Suite B Instant Protoss + Zerg Micro Arena (15 tactical/combat drills)
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Colab / 44-vCPU Headless Linux runtime hygiene
ulimit -n 65536 2>/dev/null || true
export SC2PATH="${SC2PATH:-/content/StarCraftII}"
export SC2_NATIVE_LINUX=1
export PYTHONPATH="$REPO_ROOT/.linux_vendor:$REPO_ROOT:${PYTHONPATH:-}"

# Auto-detect Colab / Linux venv Python unless overridden via --python or PYTHON_BIN
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/content/.venv312/bin/python" ]]; then
    PYTHON_BIN="/content/.venv312/bin/python"
  elif [[ -x "$REPO_ROOT/.venv-linux/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv-linux/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

OUT_DIR="${OUT_DIR:-/content/drive/MyDrive/sc2_colab/reports/midlate}"
SIM_RESULTS="${SIM_RESULTS:-reports/macro_sim_top_ladder.json}"
WORKERS="${WORKERS:-0}"
DIFFICULTY="${DIFFICULTY:-CheatInsane}"
GAME_STEP="${GAME_STEP:-8}"
COMBAT_ROUNDS="${COMBAT_ROUNDS:-5}"
COMBAT_STEP="${COMBAT_STEP:-4}"
MAPS_RAW="${MAPS:-IncorporealAIE_v4,LeyLinesAIE_v3,PylonAIE_v4}"
ONLY="all"
SKIP_EXISTING=0
DRY_RUN=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)        PYTHON_BIN="$2"; shift 2 ;;
    --out-dir)       OUT_DIR="$2"; shift 2 ;;
    --sim-results)   SIM_RESULTS="$2"; shift 2 ;;
    --workers)       WORKERS="$2"; shift 2 ;;
    --difficulty)    DIFFICULTY="$2"; shift 2 ;;
    --game-step)     GAME_STEP="$2"; shift 2 ;;
    --combat-rounds) COMBAT_ROUNDS="$2"; shift 2 ;;
    --combat-step)   COMBAT_STEP="$2"; shift 2 ;;
    --maps)          MAPS_RAW="$2"; shift 2 ;;
    --only)          ONLY="$2"; shift 2 ;;
    --resume|--skip-existing) SKIP_EXISTING=1; shift ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)               EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "$OUT_DIR"

DRY_FLAG=()
if [[ "$DRY_RUN" -eq 1 ]]; then
  DRY_FLAG=(--dry-run)
fi

# Expand comma-separated --only stages & presets
expand_only() {
  local raw="$1"
  local out=""
  IFS=',' read -ra toks <<< "$raw"
  for tok in "${toks[@]}"; do
    case "$tok" in
      all)  out+=",mid,pivot,late,mirror,ai,combat,micro" ;;
      fast) out+=",mid_fast,pivot,combat,micro" ;;
      *)    out+=",$tok" ;;
    esac
  done
  echo "${out#,}"
}

SELECTED=",$(expand_only "$ONLY"),"

want_stage() {
  [[ "$SELECTED" == *",$1,"* ]]
}

# Resolve available maps under $SC2PATH/Maps so missing map packs don't crash Colab runs
resolve_maps() {
  "$PYTHON_BIN" - "$MAPS_RAW" "$SC2PATH" <<'PY'
import os, sys
from pathlib import Path

requested = [m.strip() for m in sys.argv[1].split(",") if m.strip()]
sc2_base = Path(sys.argv[2]).expanduser()
candidates = [
    sc2_base / "Maps",
    sc2_base / "maps",
    Path.home() / "StarCraftII" / "Maps",
    Path.home() / "StarCraftII" / "maps",
    Path("C:/Program Files (x86)/StarCraft II/Maps"),
]
installed: set[str] = set()
aie_maps: list[str] = []
for root in candidates:
    if root.is_dir():
        for p in sorted(root.rglob("*.SC2Map")):
            if not p.stem.startswith("._"):
                installed.add(p.stem)
                if "AIE" in p.stem and p.stem not in aie_maps:
                    aie_maps.append(p.stem)

if not installed:
    # Cannot inspect map dir (e.g. dry-run off-machine); keep requested list verbatim
    print(" ".join(requested))
    raise SystemExit(0)

matched = [m for m in requested if m in installed]
if matched:
    print(" ".join(matched))
elif aie_maps:
    print(" ".join(aie_maps[:3]))
else:
    print(" ".join(sorted(installed)[:3]))
PY
}

read -r -a LADDER_MAPS <<< "$(resolve_maps)"
if [[ "${#LADDER_MAPS[@]}" -eq 0 ]]; then
  LADDER_MAPS=(IncorporealAIE_v4 LeyLinesAIE_v3 PylonAIE_v4)
fi

echo "================================================================================"
echo " SC2 Mid & Late-Game Verification Suite (Suite A + Tier 2 Combat Arena)"
echo " Repo       : $REPO_ROOT"
echo " Python     : $PYTHON_BIN"
echo " SC2PATH    : $SC2PATH"
echo " SimResults : $SIM_RESULTS"
echo " Output Dir : $OUT_DIR"
echo " Maps       : ${LADDER_MAPS[*]}"
echo " Workers    : $WORKERS (0=auto) | Difficulty: $DIFFICULTY | Step: $GAME_STEP | Combat: ${COMBAT_ROUNDS}r @ step ${COMBAT_STEP}"
echo " Resume     : $SKIP_EXISTING | Dry-Run: $DRY_RUN | Stages: $ONLY"
echo "================================================================================"

PASSED=0
SKIPPED=0
FAILED=0
FAILED_IDS=()

run_job() {
  local name="$1"
  shift
  local out_file="${OUT_DIR}/${name}.json"

  if [[ "$SKIP_EXISTING" -eq 1 && "$DRY_RUN" -eq 0 && -s "$out_file" ]]; then
    echo ">>> [SKIP --resume] ${name} (already exists: ${out_file})"
    SKIPPED=$((SKIPPED + 1))
    return 0
  fi

  echo ""
  echo "================================================================================"
  echo " [MIDLATE] Job: ${name}"
  echo " [OUT]     ${out_file}"
  echo "================================================================================"
  local t0
  t0=$(date +%s)

  if "$PYTHON_BIN" scripts/macro_verify.py \
      --sim-results "$SIM_RESULTS" \
      --workers "$WORKERS" \
      --game-step "$GAME_STEP" \
      --out "$out_file" \
      "${DRY_FLAG[@]}" \
      "${EXTRA_ARGS[@]}" \
      "$@"; then
    local dt=$(( $(date +%s) - t0 ))
    echo ">>> [DONE] ${name} (${dt}s)"
    PASSED=$((PASSED + 1))
  else
    local dt=$(( $(date +%s) - t0 ))
    echo ">>> [FAIL] ${name} (${dt}s) -- continuing suite..." >&2
    FAILED=$((FAILED + 1))
    FAILED_IDS+=("$name")
  fi
}

run_combat_arena() {
  local combat_races="${COMBAT_RACES:-all}"
  local name="14_combat_arena_all"
  if [[ "$combat_races" == "Terran" ]]; then
    name="14_combat_arena_terran"
  fi
  local out_file="${OUT_DIR}/${name}.json"

  if [[ "$SKIP_EXISTING" -eq 1 && "$DRY_RUN" -eq 0 && -s "$out_file" ]]; then
    echo ">>> [SKIP --resume] ${name} (already exists: ${out_file})"
    SKIPPED=$((SKIPPED + 1))
    return 0
  fi

  echo ""
  echo "================================================================================"
  echo " [MIDLATE] Job: ${name} (Tier 2 Instant Combat Micro-Arena: races=${combat_races})"
  echo " [OUT]     ${out_file}"
  echo "================================================================================"
  local t0
  t0=$(date +%s)

  if "$PYTHON_BIN" scripts/combat_arena.py \
      --race "$combat_races" \
      --rounds "$COMBAT_ROUNDS" \
      --workers "$WORKERS" \
      --game-step "$COMBAT_STEP" \
      --out "$out_file" \
      "${DRY_FLAG[@]}"; then
    local dt=$(( $(date +%s) - t0 ))
    echo ">>> [DONE] ${name} (${dt}s)"
    PASSED=$((PASSED + 1))
  else
    local dt=$(( $(date +%s) - t0 ))
    echo ">>> [FAIL] ${name} (${dt}s) -- continuing suite..." >&2
    FAILED=$((FAILED + 1))
    FAILED_IDS+=("$name")
  fi
}

run_micro_arena() {
  local micro_races="${MICRO_RACES:-all}"
  local name="15_micro_arena_all"
  local out_file="${OUT_DIR}/${name}.json"

  if [[ "$SKIP_EXISTING" -eq 1 && "$DRY_RUN" -eq 0 && -s "$out_file" ]]; then
    echo ">>> [SKIP --resume] ${name} (already exists: ${out_file})"
    SKIPPED=$((SKIPPED + 1))
    return 0
  fi

  echo ""
  echo "================================================================================"
  echo " [MIDLATE] Job: ${name} (Suite B Instant Multi-Race Micro Arena: races=${micro_races})"
  echo " [OUT]     ${out_file}"
  echo "================================================================================"
  local t0
  t0=$(date +%s)

  if "$PYTHON_BIN" scripts/micro_arena.py \
      --races "$micro_races" \
      --repeats "${MICRO_REPEATS:-3}" \
      --workers "$WORKERS" \
      --game-step "$COMBAT_STEP" \
      --out "$out_file" \
      "${DRY_FLAG[@]}"; then
    local dt=$(( $(date +%s) - t0 ))
    echo ">>> [DONE] ${name} (${dt}s)"
    PASSED=$((PASSED + 1))
  else
    local dt=$(( $(date +%s) - t0 ))
    echo ">>> [FAIL] ${name} (${dt}s) -- continuing suite..." >&2
    FAILED=$((FAILED + 1))
    FAILED_IDS+=("$name")
  fi
}

# =============================================================================
# STAGE 1: Mid-Game Economy, Anti-Block & Splash Timings (0:00 -> 12:00 / 720s)
# Batched per host race on each map for higher vCPU utilization AND full
# symmetric host telemetry (milestones + 1:00..12:00 checkpoints) for P, Z, T!
# =============================================================================
if want_stage "mid" || want_stage "mid_fast"; then
  STAGE1_MAPS=("${LADDER_MAPS[@]}")
  if want_stage "mid_fast" && ! want_stage "mid"; then
    STAGE1_MAPS=("${LADDER_MAPS[0]}")
  fi
  for map_name in "${STAGE1_MAPS[@]}"; do
    slug=$(echo "$map_name" | tr '[:upper:]' '[:lower:]' | cut -d_ -f1)

    run_job "01_mid_protoss_12m_${slug}" \
      --mode standalone-v2 --opp-mode standalone-v2 \
      --races P --openings "MacroProtoss" \
      --opp-openings "Z:MacroLingHydra,T:CloakBanshee" \
      --map "$map_name" --time-limit 720 --show-checkpoints

    run_job "02_mid_zerg_12m_${slug}" \
      --mode standalone-v2 --opp-mode standalone-v2 \
      --races Z --openings "MacroLingHydra" \
      --opp-openings "P:MacroProtoss,T:CloakBanshee" \
      --map "$map_name" --time-limit 720 --show-checkpoints

    run_job "03_mid_terran_12m_${slug}" \
      --mode standalone-v2 --opp-mode standalone-v2 \
      --races T --openings "CloakBanshee,Reapers" \
      --opp-openings "P:MacroProtoss,Z:MacroLingHydra" \
      --map "$map_name" --time-limit 720 --show-checkpoints
  done
fi

# =============================================================================
# STAGE 2: Mid-Game Composition Pivots & Late-Threat Checks (0:00 -> 14:00 / 840s)
# =============================================================================
if want_stage "pivot"; then
  run_job "04_pivot_protoss_14m" \
    --mode standalone-v2 --opp-mode standalone-v2 \
    --races P --openings "MacroProtoss" \
    --opp-openings "Z:MacroLingHydra,Z:OneBaseMuta,Z:Ultras,T:CloakBanshee,T:ProxyMarauder,T:BattleCruiserRush,P:MacroProtoss" \
    --time-limit 840 --show-checkpoints

  run_job "05_pivot_zerg_14m" \
    --mode standalone-v2 --opp-mode standalone-v2 \
    --races Z --openings "MacroLingHydra" \
    --opp-openings "P:MacroProtoss,P:Carriers,T:CloakBanshee,T:Reapers,T:BattleCruiserRush,Z:MacroLingHydra" \
    --time-limit 840 --show-checkpoints

  run_job "06_pivot_terran_14m" \
    --mode standalone-v2 --opp-mode standalone-v2 \
    --races T --openings "CloakBanshee,Reapers" \
    --opp-openings "P:MacroProtoss,P:Carriers,P:OneBaseTempest,Z:MacroLingHydra,Z:OneBaseMuta,Z:Ultras,Z:SwarmHosts,T:BattleCruiserRush,T:Turtle" \
    --time-limit 840 --show-checkpoints
fi

# =============================================================================
# STAGE 3: Late-Game Mine-Out, Capital Scaling & Closing (0:00 -> 20:00 / 1200s)
# =============================================================================
if want_stage "late"; then
  for map_name in "${LADDER_MAPS[@]}"; do
    slug=$(echo "$map_name" | tr '[:upper:]' '[:lower:]' | cut -d_ -f1)

    run_job "07_late_protoss_20m_${slug}" \
      --mode standalone-v2 --opp-mode standalone-v2 \
      --races P --openings "MacroProtoss" \
      --opp-openings "Z:MacroLingHydra,T:CloakBanshee" \
      --map "$map_name" --time-limit 1200 --show-checkpoints

    run_job "08_late_zerg_20m_${slug}" \
      --mode standalone-v2 --opp-mode standalone-v2 \
      --races Z --openings "MacroLingHydra" \
      --opp-openings "P:MacroProtoss,T:CloakBanshee" \
      --map "$map_name" --time-limit 1200 --show-checkpoints

    run_job "09_late_terran_20m_${slug}" \
      --mode standalone-v2 --opp-mode standalone-v2 \
      --races T --openings "CloakBanshee,Reapers" \
      --opp-openings "P:MacroProtoss,Z:MacroLingHydra" \
      --map "$map_name" --time-limit 1200 --show-checkpoints
  done
fi

# =============================================================================
# STAGE 4: Mirror Matchups PvP / TvT / ZvZ (0:00 -> 14:00 / 840s)
# =============================================================================
if want_stage "mirror"; then
  run_job "10_mirror_pvp_14m" \
    --mode standalone-v2 --opp-mode standalone-v2 \
    --races P --openings "MacroProtoss" \
    --opp-openings "P:MacroProtoss,P:ProxyRoboImmortal,P:GlaiveAdeptAllIn,P:Carriers" \
    --time-limit 840 --show-checkpoints

  run_job "11_mirror_tvt_14m" \
    --mode standalone-v2 --opp-mode standalone-v2 \
    --races T --openings "CloakBanshee,Reapers" \
    --opp-openings "T:CloakBanshee,T:Reapers,T:BattleCruiserRush,T:Turtle,T:ThorDrop" \
    --time-limit 840 --show-checkpoints

  run_job "12_mirror_zvz_14m" \
    --mode standalone-v2 --opp-mode standalone-v2 \
    --races Z --openings "MacroLingHydra" \
    --opp-openings "Z:MacroLingHydra,Z:RavagerRush,Z:TwelvePool,Z:OneBaseMuta" \
    --time-limit 840 --show-checkpoints
fi

# =============================================================================
# STAGE 5: 3-Race Macro Endurance vs CheatInsane AI across ALL 3 Opponent Races
# (0:00 -> 15:00 / 900s, Macro + Timing + Power + Air)
# =============================================================================
if want_stage "ai"; then
  run_job "13a_endurance_vs_ai_terran_15m" \
    --mode standalone-v2 --opp-mode ai \
    --races P,T,Z --opp-race T --ai-builds Macro,Timing,Power,Air \
    --difficulty "$DIFFICULTY" --time-limit 900 --show-checkpoints

  run_job "13b_endurance_vs_ai_protoss_15m" \
    --mode standalone-v2 --opp-mode ai \
    --races P,T,Z --opp-race P --ai-builds Macro,Timing,Power,Air \
    --difficulty "$DIFFICULTY" --time-limit 900 --show-checkpoints

  run_job "13c_endurance_vs_ai_zerg_15m" \
    --mode standalone-v2 --opp-mode ai \
    --races P,T,Z --opp-race Z --ai-builds Macro,Timing,Power,Air \
    --difficulty "$DIFFICULTY" --time-limit 900 --show-checkpoints
fi

# =============================================================================
# STAGE 6: Tier 2 Instant Mid/Late Terran Combat Micro-Arena
# (9 curated battles: Tank push ZvT/PvT, Lurker break, TvP Storm/Colossus,
#  Capital Air BC/SkyToss, Muta swarm, Runby Fortress, Proxy Marauder Ramp;
#  tracks live TankEff unsieged/sieged deaths, FF%, Ghost EMP/Snipe, TradeEff)
# =============================================================================
if want_stage "combat"; then
  run_combat_arena
fi

# =============================================================================
# STAGE 7: Suite B Instant Mid/Late Protoss + Zerg Micro Arena (15 drills)
# =============================================================================
if want_stage "micro"; then
  run_micro_arena
fi

# =============================================================================
# Consolidated Mid/Late-Game Summary Report (MIDLATE_SUMMARY.md)
# =============================================================================
if [[ "$DRY_RUN" -eq 0 ]]; then
  "$PYTHON_BIN" - "$OUT_DIR" <<'PY'
import glob, json, sys
from collections import defaultdict
from pathlib import Path

out_dir = Path(sys.argv[1])

def fmt_t(s):
    if s is None:
        return "-"
    s = float(s)
    return f"{int(s//60)}:{int(s%60):02d}"

TECH_LABELS = [
    ("tank_1_sec", "Tnk"),
    ("ghost_1_sec", "Gho"),
    ("liberator_1_sec", "Lib"),
    ("thor_1_sec", "Thr"),
    ("bc_1_sec", "BC"),
    ("pf_1_sec", "PF"),
    ("colossus_1_sec", "Col"),
    ("carrier_1_sec", "Car"),
    ("tempest_1_sec", "Tmp"),
    ("lurker_1_sec", "Lrk"),
    ("ultra_1_sec", "Ult"),
    ("viper_1_sec", "Vip"),
]

rows = []
by_race = defaultdict(list)

for p in sorted(glob.glob(str(out_dir / "[0-9][0-9]*_*.json"))):
    if Path(p).name.startswith(("14_combat_arena", "15_micro_arena")):
        continue
    try:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        continue
    suite = Path(p).stem
    for r in data.get("records", []):
        j = r.get("job", {})
        f = r.get("final", {})
        ms = r.get("milestones", {})
        opp_f = r.get("opp_final") or {}
        race = j.get("race", "?")
        by_race[race].append((r, f, ms))

        opp_lbl = j.get("ai_build", "?")
        if j.get("opp_mode") == "ai" and j.get("opp_race"):
            opp_lbl = f"AI-{j['opp_race'][:1]}:{opp_lbl}"
        mu = f"{race[:1]}:{j.get('opening') or r.get('knobs_tag','?')} vs {opp_lbl}"
        mp = str(j.get("map", "?")).split("_")[0]
        res = r.get("result", "?")
        dur = fmt_t(f.get("actual_time_sec", 0))
        bases = f"{f.get('bases',0)} ({f.get('active_mining_bases',0)}/{f.get('enemy_side_bases',0)})"
        wl = f.get("workers_lost", 0)
        sb = float(f.get("supply_blocked_sec", 0.0) or 0.0)
        te = float(f.get("trade_eff", 0.0) or 0.0)
        bank = f"{int(f.get('max_minerals_bank',0))//100*100}/{int(f.get('max_gas_bank',0))//100*100}"
        upg = int(f.get("upgrades_done", 0) or 0)
        b45 = f"{fmt_t(ms.get('base_4_sec'))} / {fmt_t(ms.get('base_5_sec'))}"
        s180 = fmt_t(ms.get("supply_180_sec"))
        tech_hits = [f"{lbl}@{fmt_t(ms[k])}" for k, lbl in TECH_LABELS if k in ms]
        tech_str = ", ".join(tech_hits[:4]) or "-"
        ku = f.get("key_units", {})
        ku_str = ", ".join(f"{k[:4]}:{v}" for k, v in list(ku.items())[:5]) or "-"
        opp_str = (
            f"B:{opp_f.get('bases',0)} WL:{opp_f.get('workers_lost',0)} TE:{float(opp_f.get('trade_eff',0.0)):.2f}x"
            if opp_f
            else "-"
        )
        rows.append(
            f"| `{suite}` | {mu} | {mp} | {res} | {dur} | {bases} | {wl} | {sb:.0f}s | {te:.2f}x | {bank} | {upg} | {b45} | {s180} | {tech_str} | {ku_str} | {opp_str} |"
        )

md = ["# Mid & Late-Game Suite A + Tier 2 Summary\n"]

if by_race:
    md.append("## Per-Race Mid/Late Scorecard\n")
    md.append("| Race | Games | Win / Survive | Avg TradeEff | Avg WrkLost | Avg SupBlk | Avg 4th Base | Avg 180-Sup |")
    md.append("|---|---:|---|---:|---:|---:|---|---|")
    for race in sorted(by_race):
        items = by_race[race]
        n = len(items)
        wins = sum(1 for r, _, _ in items if r.get("result") == "Victory")
        surv = sum(1 for r, _, _ in items if r.get("survived_cutoff") or r.get("survived_5m"))
        avg_te = sum(float(f.get("trade_eff", 0.0) or 0.0) for _, f, _ in items) / max(1, n)
        avg_wl = sum(float(f.get("workers_lost", 0) or 0) for _, f, _ in items) / max(1, n)
        avg_sb = sum(float(f.get("supply_blocked_sec", 0.0) or 0.0) for _, f, _ in items) / max(1, n)
        b4s = [ms["base_4_sec"] for _, _, ms in items if "base_4_sec" in ms]
        s180s = [ms["supply_180_sec"] for _, _, ms in items if "supply_180_sec" in ms]
        avg_b4 = fmt_t(sum(b4s) / len(b4s)) if b4s else "-"
        avg_180 = fmt_t(sum(s180s) / len(s180s)) if s180s else "-"
        md.append(
            f"| **{race}** | {n} | {wins}W / {surv}S ({100.0*surv/n:.0f}%) | {avg_te:.2f}x | {avg_wl:.1f} | {avg_sb:.1f}s | {avg_b4} | {avg_180} |"
        )
    md.append("")

if rows:
    md.append("## Mid & Late-Game Matchups\n")
    md.append("| Suite | Matchup | Map | Res | Dur | Bases (Act/Enm) | WrkLost | SupBlk | TradeEff | MaxBank(M/G) | Upg | 4th / 5th | 180sup | Tech Timings | Key Units | Opp Final |")
    md.append("|---|---|---|---|---:|---|---:|---:|---:|---|---:|---|---|---|---|---|")
    md.extend(rows)
    md.append("")

arena_path = next(
    (p for p in (out_dir / "14_combat_arena_all.json", out_dir / "14_combat_arena_terran.json") if p.is_file()),
    out_dir / "14_combat_arena_all.json",
)
if arena_path.is_file():
    try:
        adata = json.loads(arena_path.read_text(encoding="utf-8"))
        asum = adata.get("summary", [])
        if asum:
            md.append("## Tier 2 Instant Terran Combat Micro-Arena (`TankEff` + Ghost/Raven)\n")
            md.append("| Scenario | W-L-D | TradeEff | Killed / Lost | Tanks Lost (Unsieged/Sieged) | Tank Shots (FF% / Bio / SCV) | EMP / Snipe | SCVs Lost |")
            md.append("|---|---|---:|---:|---|---|---|---:|")
            for s in asum:
                wld = f"{s.get('wins',0)}-{s.get('losses',0)}-{s.get('draws',0)}"
                kl = f"{s.get('avg_enemy_killed',0):.0f} / {s.get('avg_own_lost',0):.0f}"
                if s.get("tanks_spawned", 0) > 0:
                    tnk = f"{s.get('avg_tanks_lost',0):.1f} ({s.get('total_tanks_lost_unsieged',0)}/{s.get('total_tanks_lost_sieged',0)})"
                    sht = f"{s.get('avg_tank_shots',0):.1f} (**{s.get('ff_shot_pct',0):.1f}%** / {s.get('avg_ff_bio_hits',0):.1f}b / {s.get('avg_ff_scv_hits',0):.1f}w)"
                else:
                    tnk, sht = "-", "-"
                gh = (
                    f"{s.get('avg_emps',0):.1f} / {s.get('avg_snipes',0):.1f}"
                    if (s.get("avg_emps", 0) + s.get("avg_snipes", 0)) > 0
                    else "-"
                )
                scv = (
                    f"{s.get('avg_scvs_lost',0):.1f}/{s.get('scvs_spawned',0)}"
                    if s.get("scvs_spawned", 0) > 0
                    else "-"
                )
                md.append(
                    f"| `{s.get('scenario','?')}` | {wld} | {s.get('avg_trade_eff',0):.2f}x | {kl} | {tnk} | {sht} | {gh} | {scv} |"
                )
            md.append("")
    except Exception as exc:
        md.append(f"_Failed to parse {arena_path.name}: {exc}_\n")

micro_path = next(
    (p for p in (out_dir / "15_micro_arena_all.json", out_dir / "15_micro_arena_pz.json") if p.is_file()),
    out_dir / "15_micro_arena_all.json",
)
if micro_path.is_file():
    try:
        mdata = json.loads(micro_path.read_text(encoding="utf-8"))
        msum = mdata.get("summary", {})
        if msum:
            md.append("## Suite B Instant Protoss + Zerg Micro Arena\n")
            md.append("| Drill | Pass | Avg TradeEff | Avg Wrk Lost | Notes |")
            md.append("|---|---|---:|---:|---|")
            for dname, s in msum.items():
                badge = "PASS" if float(s.get("pass_rate", 0.0)) >= 0.67 else "FAIL"
                md.append(
                    f"| `{dname}` | **{badge}** ({s.get('passed',0)}/{s.get('runs',0)}) | "
                    f"{float(s.get('avg_trade_eff',0.0)):.2f}x | {s.get('avg_probes_lost',0)} | {s.get('description','')} |"
                )
            md.append("")
    except Exception as exc:
        md.append(f"_Failed to parse {micro_path.name}: {exc}_\n")

if rows or arena_path.is_file() or micro_path.is_file():
    out_md = out_dir / "MIDLATE_SUMMARY.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {len(rows)} mid/late-game records to {out_md}")
    print("\n".join(md[:35]))
PY
fi

echo ""
echo "================================================================================"
echo " MID/LATE SUITE COMPLETE | Passed: $PASSED | Skipped: $SKIPPED | Failed: $FAILED"
if [[ "${#FAILED_IDS[@]}" -gt 0 ]]; then
  echo " Failed IDs: ${FAILED_IDS[*]}"
fi
echo " Reports   : $OUT_DIR"
echo "================================================================================"
