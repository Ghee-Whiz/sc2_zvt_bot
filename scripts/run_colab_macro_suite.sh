#!/usr/bin/env bash
# scripts/run_colab_macro_suite.sh
# Comprehensive 44-vCPU Colab / Headless Linux SC2 early-game (0:00 -> 5:00) test suite.
#
# Runs modular `scripts/macro_verify.py` sweeps across:
#   A. Core Economy & Expansion sweeps (nat, third, gas1/2/3, workers_per_gas, max_per_base)
#   B. Production, Army & Supply sweeps (first_prod, prod_per_base, army_start, army_frac, supply_buf)
#   C. Race-Specific Mechanic sweeps (Terran orbital, Protoss chrono, Zerg queens)
#   D. Reactive Defense & Scouting sweeps (scout_time, react_static, react_army, react_cut)
#   E. Cross-Opponent-Race stress (sim_winner vs CheatInsane P, T, Z across all 5 AIBuilds @ step 4)
#   F. Live `standalone-v2` benchmarks & Bot-vs-Bot Cheese Gauntlets
#   G. Multi-Map robustness (`IncorporealAIE_v4`, `LeyLinesAIE_v3`, `PylonAIE_v4`)
#
# And automatically writes a unified Markdown summary report (`$OUT_DIR/SUITE_SUMMARY.md`).
#
# Examples (Google Colab / Linux):
#   # Run the entire suite (saves every JSON + SUITE_SUMMARY.md directly to Google Drive)
#   bash scripts/run_colab_macro_suite.sh
#
#   # Resume after a Colab disconnect (skips any experiment whose JSON already exists)
#   bash scripts/run_colab_macro_suite.sh --resume
#
#   # Run only selected experiments (comma-separated IDs or group presets: econ,prod,race,react,v2,cheese,maps,fast)
#   bash scripts/run_colab_macro_suite.sh --only nat,third,gas1,terran_orbital,cheese_all
#   bash scripts/run_colab_macro_suite.sh --only fast
#
#   # Preview every scheduled job without launching SC2
#   bash scripts/run_colab_macro_suite.sh --dry-run
#
#   # Custom output directory / workers / step / difficulty
#   OUT_DIR=/content/drive/MyDrive/sc2_colab/reports WORKERS=0 DIFFICULTY=CheatInsane \
#     bash scripts/run_colab_macro_suite.sh --resume

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ulimit -n 65536 2>/dev/null || true
export SC2PATH="${SC2PATH:-/content/StarCraftII}"
export SC2_NATIVE_LINUX=1
export PYTHONPATH="$REPO_ROOT/.linux_vendor:$REPO_ROOT:${PYTHONPATH:-}"

# Configurable defaults (override via env vars or CLI flags)
PYTHON_BIN="${PYTHON_BIN:-python3}"
SIM_RESULTS="${SIM_RESULTS:-reports/macro_sim_top_ladder.json}"
OUT_DIR="${OUT_DIR:-/content/drive/MyDrive/sc2_colab/reports}"
CAL_OUT="${CAL_OUT:-$OUT_DIR/macro_calibration.json}"
DIFFICULTY="${DIFFICULTY:-CheatInsane}"
WORKERS="${WORKERS:-0}"
GAME_STEP="${GAME_STEP:-8}"
VERIFY_TOP_STEP="${VERIFY_TOP_STEP:-4}"
AI_BUILDS="${AI_BUILDS:-Macro,Rush,Timing,Air}"
ALL_AI_BUILDS="${ALL_AI_BUILDS:-Macro,Rush,Timing,Power,Air}"
TIME_LIMIT="${TIME_LIMIT:-300}"

RESUME=0
DRY_RUN=0
ONLY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume) RESUME=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --only) ONLY="${2:-}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:-}"; CAL_OUT="$OUT_DIR/macro_calibration.json"; shift 2 ;;
    --sim-results) SIM_RESULTS="${2:-}"; shift 2 ;;
    --workers) WORKERS="${2:-0}"; shift 2 ;;
    --difficulty) DIFFICULTY="${2:-CheatInsane}"; shift 2 ;;
    --game-step) GAME_STEP="${2:-8}"; shift 2 ;;
    --verify-top-step) VERIFY_TOP_STEP="${2:-4}"; shift 2 ;;
    --time-limit) TIME_LIMIT="${2:-300}"; shift 2 ;;
    --python) PYTHON_BIN="${2:-python3}"; shift 2 ;;
    -h|--help)
      sed -n '2,36p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$OUT_DIR"

# Group presets for --only
expand_only() {
  local raw="$1"
  local out=""
  IFS=',' read -ra toks <<< "$raw"
  for tok in "${toks[@]}"; do
    case "$tok" in
      econ)   out+=",nat,third,gas1,gas2,gas3,workers_per_gas,max_per_base" ;;
      prod)   out+=",first_prod,prod_per_base,army_start,army_frac,supply_buf" ;;
      race)   out+=",terran_orbital,protoss_chrono,zerg_queens" ;;
      react)  out+=",scout_time,react_static,react_army,react_cut" ;;
      opp)    out+=",opp_p,opp_t,opp_z" ;;
      v2)     out+=",v2_terran_ai,v2_pz_ai" ;;
      cheese) out+=",cheese_all,cheese_terran_deep" ;;
      maps)   out+=",map_incorporeal,map_leylines,map_pylon" ;;
      fast)   out+=",nat,third,gas1,terran_orbital,supply_buf,v2_terran_ai,cheese_all" ;;
      *)      out+=",$tok" ;;
    esac
  done
  echo "${out#,}"
}

SELECTED=""
if [[ -n "$ONLY" ]]; then
  SELECTED=",$(expand_only "$ONLY"),"
fi

should_run() {
  local id="$1"
  if [[ -z "$SELECTED" ]]; then
    return 0
  fi
  [[ "$SELECTED" == *",$id,"* ]]
}

EXTRA_FLAGS=()
if [[ "$DRY_RUN" -eq 1 ]]; then
  EXTRA_FLAGS+=(--dry-run)
fi

PASSED=0
SKIPPED=0
FAILED=0
FAILED_IDS=()

run_exp() {
  local id="$1"
  local out_file="$2"
  shift 2

  if ! should_run "$id"; then
    return 0
  fi

  if [[ "$RESUME" -eq 1 && "$DRY_RUN" -eq 0 && -s "$out_file" ]]; then
    echo ">>> [SKIP --resume] $id (already exists: $out_file)"
    SKIPPED=$((SKIPPED + 1))
    return 0
  fi

  echo ""
  echo "================================================================================"
  echo " [SUITE] Experiment: $id"
  echo " [OUT]   $out_file"
  echo "================================================================================"
  local t0
  t0=$(date +%s)

  if "$PYTHON_BIN" scripts/macro_verify.py \
      --sim-results "$SIM_RESULTS" \
      --workers "$WORKERS" \
      --time-limit "$TIME_LIMIT" \
      --out "$out_file" \
      "$@" \
      "${EXTRA_FLAGS[@]}"; then
    local dt=$(( $(date +%s) - t0 ))
    echo ">>> [OK] $id completed in ${dt}s"
    PASSED=$((PASSED + 1))
  else
    local rc=$?
    echo ">>> [FAIL rc=$rc] $id (continuing suite...)" >&2
    FAILED=$((FAILED + 1))
    FAILED_IDS+=("$id")
  fi
}

echo "================================================================================"
echo " SC2 Macro Verification Suite"
echo " Repo       : $REPO_ROOT"
echo " Python     : $PYTHON_BIN"
echo " SimResults : $SIM_RESULTS"
echo " Output Dir : $OUT_DIR"
echo " Workers    : $WORKERS (0=auto) | Difficulty: $DIFFICULTY | Step: $GAME_STEP -> $VERIFY_TOP_STEP"
echo " Resume     : $RESUME | Dry-Run: $DRY_RUN | Filter: ${ONLY:-ALL}"
echo "================================================================================"

# ------------------------------------------------------------------------------
# A. CORE 3-RACE ECONOMY & EXPANSION SWEEPS (param-bot)
# ------------------------------------------------------------------------------
run_exp "nat" "$OUT_DIR/01_sweep_nat.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "nat_at_workers=15,16,17,18,19,20" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP" \
  --calibrate --calibrate-out "$CAL_OUT"

run_exp "third" "$OUT_DIR/02_sweep_third.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "third_at_workers=30,34,38,42,46,52,99" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "gas1" "$OUT_DIR/03_sweep_gas1.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "gas1_at_workers=14,16,18,20,22" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "gas2" "$OUT_DIR/04_sweep_gas2.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "gas2_at_workers=22,25,27,30,34" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "gas3" "$OUT_DIR/05_sweep_gas3.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "gas3_at_workers=32,36,40,46,54" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "workers_per_gas" "$OUT_DIR/06_sweep_workers_per_gas.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "workers_per_gas=2,3" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "max_per_base" "$OUT_DIR/07_sweep_max_workers_per_base.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "max_workers_per_base=16,17,18,19,20,22" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

# ------------------------------------------------------------------------------
# B. PRODUCTION, SAFETY ARMY & SUPPLY SWEEPS (param-bot)
# ------------------------------------------------------------------------------
run_exp "first_prod" "$OUT_DIR/08_sweep_first_prod.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "first_prod_at_workers=12,13,14,15,16,17" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "prod_per_base" "$OUT_DIR/09_sweep_prod_per_base.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "prod_buildings_per_base=1.0,1.4,1.8,2.2,2.8,3.2" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "army_start" "$OUT_DIR/10_sweep_army_start.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "army_start_sec=70,80,90,105,120,140" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "army_frac" "$OUT_DIR/11_sweep_army_frac.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "baseline_army_frac=0.15,0.25,0.35,0.45,0.55" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "supply_buf" "$OUT_DIR/12_sweep_supply_buffer.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "supply_buffer=3,4,5,6,7,8" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

# ------------------------------------------------------------------------------
# C. RACE-SPECIFIC MECHANIC SWEEPS (param-bot)
# ------------------------------------------------------------------------------
run_exp "terran_orbital" "$OUT_DIR/13_sweep_terran_orbital.json" \
  --mode param-bot --races T --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "orbital_at_workers=15,16,17,18,19,20,22" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "protoss_chrono" "$OUT_DIR/14_sweep_protoss_chrono.json" \
  --mode param-bot --races P --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "chrono_workers_until_sec=120,160,200,240,280,300" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "zerg_queens" "$OUT_DIR/15_sweep_zerg_queens.json" \
  --mode param-bot --races Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "queens_per_hatch=1.0,1.25,1.5,1.75,2.0,2.5" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

# ------------------------------------------------------------------------------
# D. REACTIVE DEFENSE & SCOUTING SWEEPS (param-bot)
# ------------------------------------------------------------------------------
run_exp "scout_time" "$OUT_DIR/16_sweep_scout_time.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "scout_time_sec=0,35,45,55,65,80" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "react_static" "$OUT_DIR/17_sweep_react_static_def.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "react_static_def=0,1,2" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "react_army" "$OUT_DIR/18_sweep_react_army_frac.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "react_army_frac=0.55,0.65,0.75,0.85,0.95" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

run_exp "react_cut" "$OUT_DIR/19_sweep_react_cut_workers.json" \
  --mode param-bot --races P,T,Z --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --sweep "react_cut_workers_sec=0,10,20,30,45" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP"

# ------------------------------------------------------------------------------
# E. CROSS-OPPONENT-RACE HIGH-FIDELITY STRESS (param-bot @ step 4 vs P, T, Z)
# ------------------------------------------------------------------------------
run_exp "opp_p" "$OUT_DIR/20a_opp_protoss_step4.json" \
  --mode param-bot --races P,T,Z --opp-race P --ai-builds "$ALL_AI_BUILDS" \
  --difficulty "$DIFFICULTY" --game-step "$VERIFY_TOP_STEP" --show-checkpoints

run_exp "opp_t" "$OUT_DIR/20b_opp_terran_step4.json" \
  --mode param-bot --races P,T,Z --opp-race T --ai-builds "$ALL_AI_BUILDS" \
  --difficulty "$DIFFICULTY" --game-step "$VERIFY_TOP_STEP" --show-checkpoints

run_exp "opp_z" "$OUT_DIR/20c_opp_zerg_step4.json" \
  --mode param-bot --races P,T,Z --opp-race Z --ai-builds "$ALL_AI_BUILDS" \
  --difficulty "$DIFFICULTY" --game-step "$VERIFY_TOP_STEP" --show-checkpoints

# ------------------------------------------------------------------------------
# F. LIVE `standalone-v2` BENCHMARKS & BOT-VS-BOT CHEESE GAUNTLETS
# ------------------------------------------------------------------------------
run_exp "v2_terran_ai" "$OUT_DIR/21_v2_terran_vs_ai.json" \
  --mode standalone-v2 --races T --openings "CloakBanshee,Reapers" \
  --opp-race T --ai-builds "$ALL_AI_BUILDS" --difficulty "$DIFFICULTY" \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP" --show-checkpoints

run_exp "v2_pz_ai" "$OUT_DIR/22_v2_protoss_zerg_vs_ai.json" \
  --mode standalone-v2 --races P,Z --opp-race T --ai-builds "$ALL_AI_BUILDS" \
  --difficulty "$DIFFICULTY" --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP" \
  --show-checkpoints

run_exp "cheese_all" "$OUT_DIR/23_v2_cheese_suite_all.json" \
  --cheese-suite --races P,T,Z \
  --game-step "$GAME_STEP" --verify-top-step "$VERIFY_TOP_STEP" --show-checkpoints

run_exp "cheese_terran_deep" "$OUT_DIR/24_v2_cheese_terran_deep.json" \
  --mode standalone-v2 --opp-mode standalone-v2 --races T \
  --openings "CloakBanshee,Reapers" \
  --opp-openings "T:BunkerRush,T:ProxyMarauder,T:CloakBanshee,P:MacroProtoss,P:GlaiveAdeptAllIn,P:ProxyDoubleOracle,Z:MacroLingHydra,Z:TwelvePool,Z:RavagerRush,Z:BanelingBust" \
  --game-step "$GAME_STEP" --show-checkpoints

# ------------------------------------------------------------------------------
# G. MULTI-MAP LADDER ROBUSTNESS (standalone-v2 across active AI Arena maps)
# ------------------------------------------------------------------------------
run_exp "map_incorporeal" "$OUT_DIR/25a_v2_map_incorporeal.json" \
  --mode standalone-v2 --races P,T,Z --map IncorporealAIE_v4 \
  --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --game-step "$GAME_STEP" --show-checkpoints

run_exp "map_leylines" "$OUT_DIR/25b_v2_map_leylines.json" \
  --mode standalone-v2 --races P,T,Z --map LeyLinesAIE_v3 \
  --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --game-step "$GAME_STEP" --show-checkpoints

run_exp "map_pylon" "$OUT_DIR/25c_v2_map_pylon.json" \
  --mode standalone-v2 --races P,T,Z --map PylonAIE_v4 \
  --ai-builds "$AI_BUILDS" --difficulty "$DIFFICULTY" \
  --game-step "$GAME_STEP" --show-checkpoints

# ------------------------------------------------------------------------------
# SUMMARY AGGREGATION
# ------------------------------------------------------------------------------
if [[ "$DRY_RUN" -eq 0 ]]; then
  echo ""
  echo ">>> Aggregating suite results into $OUT_DIR/SUITE_SUMMARY.md ..."
  "$PYTHON_BIN" scripts/summarize_macro_suite.py --dir "$OUT_DIR" --out "$OUT_DIR/SUITE_SUMMARY.md" || true
fi

echo ""
echo "================================================================================"
echo " SUITE COMPLETE | Passed: $PASSED | Skipped: $SKIPPED | Failed: $FAILED"
if [[ "${#FAILED_IDS[@]}" -gt 0 ]]; then
  echo " Failed IDs: ${FAILED_IDS[*]}"
fi
echo " Reports   : $OUT_DIR"
echo "================================================================================"
