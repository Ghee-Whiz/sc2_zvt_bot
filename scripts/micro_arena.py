"""
scripts/micro_arena.py  (Suite B — Instant Mid/Late-Game Tactical & Micro Arena)
================================================================================
Spawns exact mid/late-game battles & tactical scenarios at 0:02 via SC2's native
Debug API (`debug_create_unit`, `debug_control_enemy`, `debug_upgrade`,
`debug_set_unit_value`) and runs our REAL `StandaloneV2Bot` micro/macro handlers
(`MacroProtoss`, `GroundRangeCombat`, `AirCombat`, Observers, Oracles, Probe
evacuation, expansion clearing) across parallel persistent headless Linux SC2
workers with `RequestRestartGame` (~0.3s reset).

Runs 20-100+ real SC2 micro battles per minute on high-vCPU Colab/Linux hosts!

Examples:
  # Dry-run preview all 7 drills:
  python3 scripts/micro_arena.py --dry-run

  # Run all 7 drills (3 repeats each) across all vCPUs on Colab:
  python3 scripts/micro_arena.py --drills all --repeats 3 --workers 0 --game-step 4 \
      --out /content/drive/MyDrive/sc2_colab/reports/micro_arena/arena_results.json

  # Test just Lurker engagement & home Lurker defense after a micro tweak:
  python3 scripts/micro_arena.py --drills revealed_lurker_engage,home_lurker_defense \
      --repeats 5 --workers 0 --game-step 4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    REPO_ROOT,
    REPO_ROOT / "ares-sc2" / "src" / "ares",
    REPO_ROOT / "ares-sc2" / "src",
    REPO_ROOT / "ares-sc2",
):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.append(_ps)

import sc2
import sc2.main
import sc2.paths as _sc2_paths
from s2clientprotocol import sc2api_pb2 as sc_pb
from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import AIBuild, Difficulty, Race, Result, Status
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.player import Bot, Computer
from sc2.position import Point2
from sc2.sc2process import SC2Process
try:
    from sc2.protocol import ConnectionAlreadyClosed, ProtocolError
except ImportError:
    from sc2.protocol import (
        ConnectionAlreadyClosedError as ConnectionAlreadyClosed,
        ProtocolError,
    )

# Native Linux Headless SC2 detection inside WSL2
if _sc2_paths.PF in {"WSL1", "WSL2"}:
    _sc2_base = Path(os.environ.get("SC2PATH", "~/StarCraftII")).expanduser()
    _sc2_vers = _sc2_base / "Versions"
    if os.environ.get("SC2_NATIVE_LINUX") == "1" or (
        _sc2_vers.is_dir()
        and any((p / "SC2_x64").is_file() for p in _sc2_vers.iterdir() if p.is_dir())
    ):
        _sc2_paths.PF = "Linux"

from scripts.macro_verify import (
    _discover_default_map,
    _install_worker_port_block,
)


# =============================================================================
# 1. DRILL DEFINITIONS
# =============================================================================
@dataclass
class DrillSpec:
    name: str
    description: str
    own_race: str
    opp_race: str
    opening: str
    duration_sec: int
    location_mode: str  # "center" | "natural" | "fourth" | "main_ramp"
    force_state: str  # "Pressuring" | "Defensive"
    own_units: list[tuple[UnitTypeId, int, float]]  # (type, count, offset_towards_own)
    opp_units: list[tuple[UnitTypeId, int, float]]  # (type, count, offset_towards_enemy)
    grant_upgrades: bool = True
    upgrade_tiers: int = 1
    grant_resources: bool = False
    full_energy: bool = True
    extra_own_bases: int = 0
    extra_own_structures: list[tuple[UnitTypeId, int, float]] = field(default_factory=list)
    enemy_attack_delay_sec: float = 1.5
    pass_rules: dict[str, Any] = field(default_factory=dict)


DRILLS: dict[str, DrillSpec] = {
    "revealed_lurker_engage": DrillSpec(
        name="revealed_lurker_engage",
        description="Immortals/Stalkers/Zealots + Obs/Oracle vs 5 Burrowed Lurkers + 16 Hydras (g06 Lurker micro)",
        own_race="Protoss",
        opp_race="Zerg",
        opening="MacroProtoss",
        duration_sec=38,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.IMMORTAL, 6, 7.0),
            (UnitTypeId.STALKER, 8, 8.0),
            (UnitTypeId.ZEALOT, 10, 5.5),
            (UnitTypeId.OBSERVER, 1, 9.0),
            (UnitTypeId.ORACLE, 1, 10.0),
        ],
        opp_units=[
            (UnitTypeId.LURKERMPBURROWED, 5, 4.5),
            (UnitTypeId.HYDRALISK, 16, 7.5),
        ],
        pass_rules={"min_lurkers_killed": 4, "min_trade_eff": 1.15, "min_immortals_alive": 2},
    ),
    "home_lurker_defense": DrillSpec(
        name="home_lurker_defense",
        description="2 Burrowed Lurkers shelling Natural mineral line + 16 Probes; Obs & Oracle 24 tiles away at Main",
        own_race="Protoss",
        opp_race="Zerg",
        opening="MacroProtoss",
        duration_sec=35,
        location_mode="natural",
        force_state="Defensive",
        extra_own_bases=1,
        own_units=[
            (UnitTypeId.PROBE, 16, 2.0),
            (UnitTypeId.IMMORTAL, 4, 5.0),
            (UnitTypeId.STALKER, 6, 6.0),
            (UnitTypeId.OBSERVER, 1, 24.0),
            (UnitTypeId.ORACLE, 1, 24.0),
        ],
        opp_units=[
            (UnitTypeId.LURKERMPBURROWED, 2, 7.5),
        ],
        pass_rules={"min_lurkers_killed": 2, "max_probes_lost": 7},
    ),
    "skytoss_vs_corruptor_viper": DrillSpec(
        name="skytoss_vs_corruptor_viper",
        description="6 Carriers + 4 Void Rays + 3 HTs vs 18 Corruptors + 3 Vipers",
        own_race="Protoss",
        opp_race="Zerg",
        opening="MacroProtoss",
        duration_sec=45,
        location_mode="center",
        force_state="Pressuring",
        grant_resources=True,
        own_units=[
            (UnitTypeId.CARRIER, 6, 8.0),
            (UnitTypeId.VOIDRAY, 4, 6.5),
            (UnitTypeId.HIGHTEMPLAR, 3, 9.0),
            (UnitTypeId.OBSERVER, 1, 10.0),
        ],
        opp_units=[
            (UnitTypeId.CORRUPTOR, 18, 7.5),
            (UnitTypeId.VIPER, 3, 9.5),
        ],
        enemy_attack_delay_sec=3.0,
        pass_rules={"min_carriers_alive": 3, "min_corruptors_killed": 10, "min_trade_eff": 1.10},
    ),
    "pvt_bio_tank_ghost_clash": DrillSpec(
        name="pvt_bio_tank_ghost_clash",
        description="3 Colossi + 4 Immortals + 12 Zealots + 6 Stalkers + 4 HT + 4 Tempests vs Bio/6 Tanks/4 Ghosts/4 Vikings",
        own_race="Protoss",
        opp_race="Terran",
        opening="MacroProtoss",
        duration_sec=45,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.COLOSSUS, 3, 8.5),
            (UnitTypeId.IMMORTAL, 4, 7.0),
            (UnitTypeId.ZEALOT, 12, 5.5),
            (UnitTypeId.STALKER, 6, 8.0),
            (UnitTypeId.HIGHTEMPLAR, 4, 10.0),
            (UnitTypeId.TEMPEST, 4, 11.5),
            (UnitTypeId.OBSERVER, 1, 9.5),
        ],
        opp_units=[
            (UnitTypeId.MARINE, 20, 6.5),
            (UnitTypeId.MARAUDER, 10, 6.0),
            (UnitTypeId.SIEGETANKSIEGED, 6, 9.5),
            (UnitTypeId.GHOST, 4, 8.0),
            (UnitTypeId.MEDIVAC, 4, 8.5),
            (UnitTypeId.VIKINGFIGHTER, 4, 9.0),
        ],
        pass_rules={"min_tanks_killed": 4, "min_trade_eff": 0.95},
    ),
    "burrowed_ling_expand_clear": DrillSpec(
        name="burrowed_ling_expand_clear",
        description="1 Burrowed Zergling dead-center on Natural (with Ares _blocked_positions set); verify Obs/Oracle + squad clear & Nexus starts",
        own_race="Protoss",
        opp_race="Zerg",
        opening="MacroProtoss",
        duration_sec=50,
        location_mode="natural",
        force_state="Pressuring",
        grant_resources=True,
        extra_own_bases=0,
        own_units=[
            (UnitTypeId.STALKER, 10, 18.0),
            (UnitTypeId.ZEALOT, 10, 18.0),
            (UnitTypeId.IMMORTAL, 4, 18.0),
            (UnitTypeId.OBSERVER, 2, 22.0),
            (UnitTypeId.ORACLE, 1, 22.0),
        ],
        opp_units=[
            (UnitTypeId.ZERGLINGBURROWED, 1, 0.0),
        ],
        enemy_attack_delay_sec=999.0,
        pass_rules={"require_min_bases": 2, "min_lings_killed": 1, "max_enemy_side_bases": 0},
    ),
    "base_siege_probe_evac": DrillSpec(
        name="base_siege_probe_evac",
        description="14 Speedlings hitting Natural with 16 Probes; 4 Zealots + 4 Stalkers responding from 14 tiles away",
        own_race="Protoss",
        opp_race="Zerg",
        opening="MacroProtoss",
        duration_sec=32,
        location_mode="natural",
        force_state="Defensive",
        extra_own_bases=1,
        own_units=[
            (UnitTypeId.PROBE, 16, 1.5),
            (UnitTypeId.ZEALOT, 4, 14.0),
            (UnitTypeId.STALKER, 4, 14.0),
        ],
        opp_units=[
            (UnitTypeId.ZERGLING, 14, 11.0),
        ],
        enemy_attack_delay_sec=0.5,
        pass_rules={"max_probes_lost": 6, "min_lings_killed": 10},
    ),
    "pvt_proxy_marauder_ramp_hold": DrillSpec(
        name="pvt_proxy_marauder_ramp_hold",
        description="3 Stalkers + 1 Immortal + 2 Main Shield Batteries holding ramp vs 5 Marauders",
        own_race="Protoss",
        opp_race="Terran",
        opening="MacroProtoss",
        duration_sec=32,
        location_mode="main_ramp",
        force_state="Defensive",
        grant_upgrades=False,
        extra_own_structures=[
            (UnitTypeId.PYLON, 1, 4.0),
            (UnitTypeId.SHIELDBATTERY, 2, 3.0),
        ],
        own_units=[
            (UnitTypeId.STALKER, 3, 3.0),
            (UnitTypeId.IMMORTAL, 1, 3.5),
        ],
        opp_units=[
            (UnitTypeId.MARAUDER, 5, 7.5),
        ],
        enemy_attack_delay_sec=0.5,
        pass_rules={"min_marauders_killed": 4, "min_immortals_alive": 1, "min_trade_eff": 1.35},
    ),
    # -------------------------------------------------------------------------
    # ZERG (`StandZerg` / `MacroLingHydra`) MID & LATE-GAME COMBAT DRILLS
    # -------------------------------------------------------------------------
    "zvp_skytoss_storm": DrillSpec(
        name="zvp_skytoss_storm",
        description="Zerg 18 Corruptors + 3 Vipers + 12 Hydras + 6 Lurkers vs 5 Carriers + 4 Tempests + 4 HT (Storm) + 4 Archons",
        own_race="Zerg",
        opp_race="Protoss",
        opening="MacroLingHydra",
        duration_sec=50,
        location_mode="center",
        force_state="Pressuring",
        grant_resources=True,
        own_units=[
            (UnitTypeId.CORRUPTOR, 18, 8.5),
            (UnitTypeId.VIPER, 3, 10.5),
            (UnitTypeId.HYDRALISK, 12, 7.0),
            (UnitTypeId.LURKERMP, 6, 6.0),
            (UnitTypeId.OVERSEER, 2, 11.0),
        ],
        opp_units=[
            (UnitTypeId.CARRIER, 5, 8.5),
            (UnitTypeId.TEMPEST, 4, 10.0),
            (UnitTypeId.HIGHTEMPLAR, 4, 8.0),
            (UnitTypeId.ARCHON, 4, 6.0),
            (UnitTypeId.ZEALOT, 10, 5.0),
        ],
        enemy_attack_delay_sec=2.5,
        pass_rules={"min_carriers_killed": 3, "min_trade_eff": 0.90},
    ),
    "zvp_cia_colossus_storm": DrillSpec(
        name="zvp_cia_colossus_storm",
        description="Zerg 8 Lurkers + 16 Hydras + 24 Lings + 8 Banes + 2 Vipers vs CIA + 3 Colossi + 4 HT (Storm)",
        own_race="Zerg",
        opp_race="Protoss",
        opening="MacroLingHydra",
        duration_sec=48,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.ZERGLING, 24, 5.5),
            (UnitTypeId.BANELING, 8, 6.0),
            (UnitTypeId.HYDRALISK, 16, 7.5),
            (UnitTypeId.LURKERMP, 8, 6.5),
            (UnitTypeId.VIPER, 2, 10.0),
            (UnitTypeId.OVERSEER, 1, 10.5),
        ],
        opp_units=[
            (UnitTypeId.ZEALOT, 14, 5.5),
            (UnitTypeId.IMMORTAL, 6, 7.0),
            (UnitTypeId.COLOSSUS, 3, 8.5),
            (UnitTypeId.ARCHON, 4, 6.5),
            (UnitTypeId.HIGHTEMPLAR, 4, 9.0),
            (UnitTypeId.OBSERVER, 1, 9.5),
        ],
        pass_rules={"min_colossi_killed": 2, "min_trade_eff": 0.95},
    ),
    "zvt_bio_tank_lib": DrillSpec(
        name="zvt_bio_tank_lib",
        description="Zerg Ling-Bane-Hydra-Lurker + 6 Corruptors + 2 Vipers vs Bio + 6 Sieged Tanks + 3 Liberators",
        own_race="Zerg",
        opp_race="Terran",
        opening="MacroLingHydra",
        duration_sec=48,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.ZERGLING, 30, 5.5),
            (UnitTypeId.BANELING, 12, 6.0),
            (UnitTypeId.HYDRALISK, 14, 7.5),
            (UnitTypeId.LURKERMP, 6, 6.5),
            (UnitTypeId.CORRUPTOR, 6, 9.0),
            (UnitTypeId.VIPER, 2, 10.5),
            (UnitTypeId.OVERSEER, 1, 11.0),
        ],
        opp_units=[
            (UnitTypeId.MARINE, 22, 6.0),
            (UnitTypeId.MARAUDER, 8, 5.5),
            (UnitTypeId.SIEGETANKSIEGED, 6, 9.5),
            (UnitTypeId.LIBERATOR, 3, 8.5),
            (UnitTypeId.MEDIVAC, 4, 8.5),
        ],
        pass_rules={"min_libs_killed": 2, "min_tanks_killed": 3, "min_trade_eff": 0.95},
    ),
    "zvt_ultra_ling_bane": DrillSpec(
        name="zvt_ultra_ling_bane",
        description="Zerg Hive 5 Ultralisks + Ling-Bane + 10 Corruptors + 2 Infestors vs Bio + 5 Ghosts (Snipe) + 4 Libs",
        own_race="Zerg",
        opp_race="Terran",
        opening="MacroLingHydra",
        duration_sec=48,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.ULTRALISK, 5, 5.5),
            (UnitTypeId.ZERGLING, 28, 6.0),
            (UnitTypeId.BANELING, 10, 6.5),
            (UnitTypeId.CORRUPTOR, 10, 8.5),
            (UnitTypeId.INFESTOR, 2, 9.5),
            (UnitTypeId.OVERSEER, 1, 10.5),
        ],
        opp_units=[
            (UnitTypeId.MARINE, 20, 6.5),
            (UnitTypeId.MARAUDER, 10, 6.0),
            (UnitTypeId.GHOST, 5, 8.5),
            (UnitTypeId.LIBERATOR, 4, 8.5),
            (UnitTypeId.MEDIVAC, 4, 9.0),
        ],
        pass_rules={"min_libs_killed": 3, "min_trade_eff": 0.95},
    ),
    "zvt_mech_thor_tank": DrillSpec(
        name="zvt_mech_thor_tank",
        description="Zerg 8 Ravagers + 12 Roaches + 6 Lurkers + 3 Vipers + 12 Hydras vs 6 Sieged Tanks + 4 Thors + 10 Hellbats",
        own_race="Zerg",
        opp_race="Terran",
        opening="MacroLingHydra",
        duration_sec=50,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.ROACH, 12, 5.5),
            (UnitTypeId.RAVAGER, 8, 6.5),
            (UnitTypeId.LURKERMP, 6, 7.0),
            (UnitTypeId.HYDRALISK, 12, 8.0),
            (UnitTypeId.VIPER, 3, 10.0),
        ],
        opp_units=[
            (UnitTypeId.HELLIONTANK, 10, 5.5),
            (UnitTypeId.THOR, 4, 7.5),
            (UnitTypeId.SIEGETANKSIEGED, 6, 9.5),
        ],
        pass_rules={"min_tanks_killed": 4, "min_trade_eff": 0.95},
    ),
    "zvt_bc_yamato": DrillSpec(
        name="zvt_bc_yamato",
        description="Zerg Anti-Mass-BC: 18 Corruptors + 3 Vipers + 2 Infestors vs 6 Battlecruisers (Yamato)",
        own_race="Zerg",
        opp_race="Terran",
        opening="MacroLingHydra",
        duration_sec=45,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.CORRUPTOR, 18, 7.5),
            (UnitTypeId.VIPER, 3, 9.5),
            (UnitTypeId.INFESTOR, 2, 10.0),
        ],
        opp_units=[
            (UnitTypeId.BATTLECRUISER, 6, 7.5),
        ],
        pass_rules={"min_bcs_killed": 4, "min_trade_eff": 1.05},
    ),
    "zvp_disruptor_blink": DrillSpec(
        name="zvp_disruptor_blink",
        description="Zerg Roach-Ravager-Ling-Hydra vs Blink Stalkers + 3 Disruptors (active Novas) + 4 Immortals",
        own_race="Zerg",
        opp_race="Protoss",
        opening="MacroLingHydra",
        duration_sec=45,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.ZERGLING, 20, 5.5),
            (UnitTypeId.ROACH, 16, 6.5),
            (UnitTypeId.RAVAGER, 8, 7.5),
            (UnitTypeId.HYDRALISK, 12, 8.5),
        ],
        opp_units=[
            (UnitTypeId.STALKER, 14, 7.0),
            (UnitTypeId.IMMORTAL, 4, 6.5),
            (UnitTypeId.DISRUPTOR, 3, 9.0),
        ],
        pass_rules={"min_trade_eff": 0.95},
    ),
    "zvz_lurker_hydra_mirror": DrillSpec(
        name="zvz_lurker_hydra_mirror",
        description="ZvZ Lurker-Hydra-Ling mirror with 2 Overseers vs 6 Burrowed Lurkers + 18 Hydras + 16 Lings",
        own_race="Zerg",
        opp_race="Zerg",
        opening="MacroLingHydra",
        duration_sec=45,
        location_mode="center",
        force_state="Pressuring",
        own_units=[
            (UnitTypeId.ZERGLING, 16, 5.5),
            (UnitTypeId.HYDRALISK, 18, 7.5),
            (UnitTypeId.LURKERMP, 6, 6.5),
            (UnitTypeId.OVERSEER, 2, 9.5),
        ],
        opp_units=[
            (UnitTypeId.LURKERMPBURROWED, 6, 5.5),
            (UnitTypeId.HYDRALISK, 18, 7.5),
            (UnitTypeId.ZERGLING, 16, 5.5),
            (UnitTypeId.OVERSEER, 1, 9.5),
        ],
        pass_rules={"min_lurkers_killed": 4, "min_overseers_alive": 1, "min_trade_eff": 0.95},
    ),
    # -------------------------------------------------------------------------
    # TERRAN (`StandTerran` / `CloakBanshee`) MID & LATE-GAME COMBAT DRILLS
    # -------------------------------------------------------------------------
    "tvz_bio_tank_push": DrillSpec(
        name="tvz_bio_tank_push",
        description="Terran Bio + 6 Siege Tanks + 3 Medivacs vs 36 Lings + 10 Banes + 14 Hydras (Tank pre-siege & anti-FF splash)",
        own_race="Terran",
        opp_race="Zerg",
        opening="CloakBanshee",
        duration_sec=48,
        location_mode="center",
        force_state="Pressuring",
        upgrade_tiers=2,
        own_units=[
            (UnitTypeId.MARINE, 22, 7.5),
            (UnitTypeId.MARAUDER, 6, 7.0),
            (UnitTypeId.SIEGETANK, 6, 11.0),
            (UnitTypeId.MEDIVAC, 3, 9.5),
        ],
        opp_units=[
            (UnitTypeId.ZERGLING, 36, 6.0),
            (UnitTypeId.BANELING, 10, 6.5),
            (UnitTypeId.HYDRALISK, 14, 8.5),
        ],
        pass_rules={
            "min_trade_eff": 1.15,
            "min_tanks_alive": 2,
            "max_unsieged_tank_deaths": 2,
            "max_ff_shot_pct": 35.0,
        },
    ),
    "tvp_bio_tank_push": DrillSpec(
        name="tvp_bio_tank_push",
        description="Terran MMM + 5 Siege Tanks + 3 Medivacs vs 10 Zealots + 14 Stalkers + 4 Immortals (PvT g01 TankEff benchmark)",
        own_race="Terran",
        opp_race="Protoss",
        opening="CloakBanshee",
        duration_sec=50,
        location_mode="center",
        force_state="Pressuring",
        upgrade_tiers=2,
        own_units=[
            (UnitTypeId.MARINE, 16, 7.5),
            (UnitTypeId.MARAUDER, 10, 7.0),
            (UnitTypeId.SIEGETANK, 5, 11.0),
            (UnitTypeId.MEDIVAC, 3, 9.5),
        ],
        opp_units=[
            (UnitTypeId.ZEALOT, 10, 6.0),
            (UnitTypeId.STALKER, 14, 8.0),
            (UnitTypeId.IMMORTAL, 4, 7.5),
        ],
        pass_rules={
            "min_trade_eff": 1.05,
            "min_tanks_alive": 2,
            "max_unsieged_tank_deaths": 2,
            "max_ff_shot_pct": 35.0,
        },
    ),
    "tvz_lurker_break": DrillSpec(
        name="tvz_lurker_break",
        description="Terran Bio + 6 Tanks + 3 Libs + 3 Ghosts + 2 Ravens vs 6 Burrowed Lurkers + 16 Hydras + 22 Lings",
        own_race="Terran",
        opp_race="Zerg",
        opening="CloakBanshee",
        duration_sec=55,
        location_mode="center",
        force_state="Pressuring",
        upgrade_tiers=2,
        own_units=[
            (UnitTypeId.MARINE, 18, 8.5),
            (UnitTypeId.MARAUDER, 6, 8.0),
            (UnitTypeId.SIEGETANK, 6, 11.5),
            (UnitTypeId.LIBERATOR, 3, 10.0),
            (UnitTypeId.GHOST, 3, 9.5),
            (UnitTypeId.RAVEN, 2, 11.0),
            (UnitTypeId.MEDIVAC, 3, 10.5),
        ],
        opp_units=[
            (UnitTypeId.LURKERMPBURROWED, 6, 5.0),
            (UnitTypeId.HYDRALISK, 16, 8.0),
            (UnitTypeId.ZERGLING, 22, 6.5),
        ],
        pass_rules={
            "min_lurkers_killed": 4,
            "min_ravens_alive": 1,
            "min_trade_eff": 1.00,
        },
    ),
    "tvp_storm_colossus_emp": DrillSpec(
        name="tvp_storm_colossus_emp",
        description="Terran MMM + 4 Tanks + 6 Vikings + 5 Ghosts + 4 Medivacs vs 3 Colossi + 5 HT (Storm) + 3 Archons + 5 Immortals",
        own_race="Terran",
        opp_race="Protoss",
        opening="CloakBanshee",
        duration_sec=55,
        location_mode="center",
        force_state="Pressuring",
        upgrade_tiers=2,
        own_units=[
            (UnitTypeId.MARINE, 18, 7.5),
            (UnitTypeId.MARAUDER, 12, 7.0),
            (UnitTypeId.SIEGETANK, 4, 11.0),
            (UnitTypeId.VIKINGFIGHTER, 6, 10.5),
            (UnitTypeId.GHOST, 5, 9.0),
            (UnitTypeId.MEDIVAC, 4, 10.0),
        ],
        opp_units=[
            (UnitTypeId.ZEALOT, 12, 5.5),
            (UnitTypeId.STALKER, 8, 8.0),
            (UnitTypeId.IMMORTAL, 5, 7.0),
            (UnitTypeId.COLOSSUS, 3, 9.0),
            (UnitTypeId.HIGHTEMPLAR, 5, 9.5),
            (UnitTypeId.ARCHON, 3, 6.5),
        ],
        pass_rules={
            "min_colossi_killed": 2,
            "min_ht_killed": 3,
            "min_ghost_emps": 2,
            "min_trade_eff": 0.95,
        },
    ),
    "tvp_skytoss_vikings_ghost": DrillSpec(
        name="tvp_skytoss_vikings_ghost",
        description="Terran Anti-SkyToss: 14 Vikings + 4 Thors + 4 Ghosts + 2 Ravens + 10 Marines vs 6 Carriers + 4 Tempests + 3 HT",
        own_race="Terran",
        opp_race="Protoss",
        opening="CloakBanshee",
        duration_sec=55,
        location_mode="center",
        force_state="Pressuring",
        upgrade_tiers=2,
        grant_resources=True,
        own_units=[
            (UnitTypeId.VIKINGFIGHTER, 14, 9.5),
            (UnitTypeId.THOR, 4, 7.5),
            (UnitTypeId.GHOST, 4, 9.0),
            (UnitTypeId.RAVEN, 2, 10.5),
            (UnitTypeId.MARINE, 10, 8.0),
        ],
        opp_units=[
            (UnitTypeId.CARRIER, 6, 8.5),
            (UnitTypeId.TEMPEST, 4, 10.5),
            (UnitTypeId.HIGHTEMPLAR, 3, 8.0),
            (UnitTypeId.ARCHON, 3, 6.0),
        ],
        enemy_attack_delay_sec=2.5,
        pass_rules={"min_carriers_killed": 4, "min_trade_eff": 1.00},
    ),
    "tvz_hive_ultra_viper": DrillSpec(
        name="tvz_hive_ultra_viper",
        description="Terran Hive Counter: 14 Marauders + 14 Marines + 5 Ghosts (Snipe) + 4 Libs + 4 Vikings vs 5 Ultras + 3 Vipers + Ling/Bane",
        own_race="Terran",
        opp_race="Zerg",
        opening="CloakBanshee",
        duration_sec=52,
        location_mode="center",
        force_state="Pressuring",
        upgrade_tiers=2,
        own_units=[
            (UnitTypeId.MARAUDER, 14, 7.0),
            (UnitTypeId.MARINE, 14, 7.5),
            (UnitTypeId.GHOST, 5, 9.0),
            (UnitTypeId.LIBERATOR, 4, 9.5),
            (UnitTypeId.VIKINGFIGHTER, 4, 10.5),
            (UnitTypeId.MEDIVAC, 4, 10.0),
        ],
        opp_units=[
            (UnitTypeId.ULTRALISK, 5, 6.0),
            (UnitTypeId.ZERGLING, 24, 5.5),
            (UnitTypeId.BANELING, 8, 6.5),
            (UnitTypeId.CORRUPTOR, 6, 9.0),
            (UnitTypeId.VIPER, 3, 10.0),
        ],
        pass_rules={"min_ultras_killed": 3, "min_trade_eff": 1.00},
    ),
    "tvz_muta_defense": DrillSpec(
        name="tvz_muta_defense",
        description="Terran Natural Defense: 16 SCVs + 18 Marines + 2 Thors + 2 Medivacs + 2 Turrets vs 18 Mutalisks raiding Natural",
        own_race="Terran",
        opp_race="Zerg",
        opening="CloakBanshee",
        duration_sec=40,
        location_mode="natural",
        force_state="Defensive",
        upgrade_tiers=2,
        extra_own_bases=1,
        extra_own_structures=[
            (UnitTypeId.MISSILETURRET, 2, 2.5),
        ],
        own_units=[
            (UnitTypeId.SCV, 16, 1.5),
            (UnitTypeId.MARINE, 18, 9.0),
            (UnitTypeId.THOR, 2, 8.0),
            (UnitTypeId.MEDIVAC, 2, 10.0),
        ],
        opp_units=[
            (UnitTypeId.MUTALISK, 18, 9.5),
        ],
        enemy_attack_delay_sec=0.5,
        pass_rules={"min_mutas_killed": 12, "max_workers_lost": 6, "min_trade_eff": 1.15},
    ),
    "tvt_tank_viking_air": DrillSpec(
        name="tvt_tank_viking_air",
        description="TvT Mid/Late Mirror: 16 Marines + 5 Tanks + 8 Vikings + 2 Ravens + 2 Medivacs vs 16 Marines + 5 Sieged Tanks + 6 Vikings",
        own_race="Terran",
        opp_race="Terran",
        opening="CloakBanshee",
        duration_sec=50,
        location_mode="center",
        force_state="Pressuring",
        upgrade_tiers=2,
        own_units=[
            (UnitTypeId.MARINE, 16, 7.5),
            (UnitTypeId.SIEGETANK, 5, 11.0),
            (UnitTypeId.VIKINGFIGHTER, 8, 9.5),
            (UnitTypeId.RAVEN, 2, 10.5),
            (UnitTypeId.MEDIVAC, 2, 10.0),
        ],
        opp_units=[
            (UnitTypeId.MARINE, 16, 6.5),
            (UnitTypeId.SIEGETANKSIEGED, 5, 10.0),
            (UnitTypeId.VIKINGFIGHTER, 6, 9.0),
            (UnitTypeId.MEDIVAC, 2, 9.5),
        ],
        pass_rules={
            "min_tanks_killed": 3,
            "min_trade_eff": 1.00,
            "max_unsieged_tank_deaths": 2,
        },
    ),
}


# =============================================================================
# 2. SC2 ARENA RUNNER HARNESS (Wraps REAL StandaloneV2Bot!)
# =============================================================================
def _build_arena_bot(drill: DrillSpec, game_step: int) -> Any:
    import inspect
    from sc2.game_data import UnitTypeData
    from standalone_v2.bot_v2 import StandaloneV2Bot

    if not getattr(UnitTypeData, "_ares_attr_patched", False):
        UnitTypeData.attributes = property(lambda self: self._proto.attributes)  # type: ignore[assignment]
        UnitTypeData.has_attribute = (  # type: ignore[assignment]
            lambda self, attr: getattr(attr, "value", attr) in self._proto.attributes
        )
        UnitTypeData._ares_attr_patched = True  # type: ignore[attr-defined]

    bot_ai = StandaloneV2Bot(
        game_step_override=game_step,
        ignore_disk_history=True,
        forced_opening=drill.opening,
    )
    if not hasattr(bot_ai, "_used_tumors"):
        bot_ai._used_tumors = set()

    if not inspect.iscoroutinefunction(BotAI._prepare_step):
        def _sync_prepare_step(state: Any, proto_game_info: Any, _b: Any = bot_ai) -> Any:
            if not hasattr(_b, "_used_tumors"):
                _b._used_tumors = set()
            _b.last_game_loop = state.game_loop
            return BotAI._prepare_step(_b, state, proto_game_info)

        bot_ai._prepare_step = _sync_prepare_step

    bot_ai._arena_drill = drill
    bot_ai._arena_stage = 0  # 0=init, 1=spawned, 2=active, 3=done
    bot_ai._arena_start_t = 0.0
    bot_ai._arena_anchor = None
    bot_ai._arena_opp_tags: set[int] = set()
    bot_ai._arena_own_tags: set[int] = set()
    bot_ai._arena_base_score_k = 0.0
    bot_ai._arena_base_score_l = 0.0
    bot_ai._arena_base_probes_lost = 0
    bot_ai._arena_metrics: dict[str, Any] = {}
    bot_ai._arena_enemy_ordered = False
    # Live Terran TankEff (unsieged/sieged deaths + 2.0-tile FF shots) & Ghost EMP/Snipe telemetry
    bot_ai._arena_tank_states: dict[int, str] = {}
    bot_ai._arena_tank_prev_cd: dict[int, float] = {}
    bot_ai._arena_tanks_lost_unsieged: int = 0
    bot_ai._arena_tanks_lost_sieged: int = 0
    bot_ai._arena_tank_shots: int = 0
    bot_ai._arena_tank_ff_shots: int = 0
    bot_ai._arena_tank_ff_bio_hits: int = 0
    bot_ai._arena_tank_ff_scv_hits: int = 0
    bot_ai._arena_ghost_prev_energy: dict[int, float] = {}
    bot_ai._arena_ghost_emps: int = 0
    bot_ai._arena_ghost_snipes: int = 0

    def _record_tank_and_ghost_telemetry(ai: Any) -> None:
        live_own = [u for u in ai.units if u.tag in ai._arena_own_tags]
        live_tags = {u.tag for u in live_own}
        # Detect Siege Tank deaths by last observed mode (unsieged vs sieged)
        for dead_tag in [t for t in ai._arena_tank_states if t not in live_tags]:
            if ai._arena_tank_states.pop(dead_tag) == "sieged":
                ai._arena_tanks_lost_sieged += 1
            else:
                ai._arena_tanks_lost_unsieged += 1

        friendly_bio = [
            u for u in live_own
            if u.type_id in {UnitTypeId.MARINE, UnitTypeId.MARAUDER, UnitTypeId.GHOST}
        ]
        friendly_scvs = [u for u in live_own if u.type_id == UnitTypeId.SCV]
        enemy_ground = [
            e for e in ai.enemy_units
            if e.tag in ai._arena_opp_tags and not e.is_memory and not e.is_flying
        ]

        for u in live_own:
            ut = u.type_id
            if ut in {UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}:
                ai._arena_tank_states[u.tag] = (
                    "sieged" if ut == UnitTypeId.SIEGETANKSIEGED else "unsieged"
                )
                prev_cd = ai._arena_tank_prev_cd.get(u.tag, 0.0)
                cur_cd = float(getattr(u, "weapon_cooldown", 0.0) or 0.0)
                if ut == UnitTypeId.SIEGETANKSIEGED and cur_cd > prev_cd + 15.0:
                    ai._arena_tank_shots += 1
                    impact_pos: Optional[Point2] = None
                    if isinstance(u.order_target, int):
                        tgt = next((e for e in enemy_ground if e.tag == u.order_target), None)
                        if tgt is not None:
                            impact_pos = tgt.position
                    if impact_pos is None and enemy_ground:
                        in_rng = [
                            e for e in enemy_ground
                            if 4.0 <= u.position._distance_squared(e.position) <= 175.0
                        ]
                        if in_rng:
                            fx, fy = math.cos(u.facing), math.sin(u.facing)
                            best_e = max(
                                in_rng,
                                key=lambda e: (
                                    ((e.position.x - u.position.x) * fx + (e.position.y - u.position.y) * fy)
                                    / max(1.0, math.hypot(e.position.x - u.position.x, e.position.y - u.position.y))
                                ),
                            )
                            impact_pos = best_e.position
                    if impact_pos is not None:
                        bio_hits = sum(
                            1 for f in friendly_bio if impact_pos._distance_squared(f.position) <= 4.0
                        )
                        scv_hits = sum(
                            1 for w in friendly_scvs if impact_pos._distance_squared(w.position) <= 4.0
                        )
                        if bio_hits > 0 or scv_hits > 0:
                            ai._arena_tank_ff_shots += 1
                            ai._arena_tank_ff_bio_hits += bio_hits
                            ai._arena_tank_ff_scv_hits += scv_hits
                ai._arena_tank_prev_cd[u.tag] = cur_cd
            elif ut == UnitTypeId.GHOST:
                cur_e = float(getattr(u, "energy", 0.0) or 0.0)
                prev_e = ai._arena_ghost_prev_energy.get(u.tag, cur_e)
                drop = prev_e - cur_e
                if drop >= 68.0:
                    ai._arena_ghost_emps += 1
                elif drop >= 44.0:
                    ai._arena_ghost_snipes += 1
                ai._arena_ghost_prev_energy[u.tag] = cur_e

    def _snap_pathable(ai: Any, pt: Point2) -> Point2:
        try:
            if ai.in_pathing_grid(pt):
                return pt
        except Exception:
            return pt
        for r in (1.5, 3.0, 4.5, 6.0, 8.0):
            for k in range(12):
                ang = k * (math.pi / 6.0)
                cand = Point2((pt.x + r * math.cos(ang), pt.y + r * math.sin(ang)))
                try:
                    if ai.in_pathing_grid(cand):
                        return cand
                except Exception:
                    continue
        return pt

    def _compute_anchor(ai: Any) -> Point2:
        if drill.location_mode == "natural":
            return ai.mediator.get_own_nat
        if drill.location_mode == "fourth":
            exps = sorted(
                ai.expansion_locations_list,
                key=lambda p: p._distance_squared(ai.start_location),
            )
            return exps[3] if len(exps) > 3 else _snap_pathable(ai, ai.game_info.map_center)
        if drill.location_mode == "main_ramp":
            return ai.main_base_ramp.top_center
        return _snap_pathable(ai, ai.game_info.map_center)

    def _micro_enemy_casters(ai: Any, anchor: Point2) -> None:
        own_alive = [u for u in ai.units if u.tag in ai._arena_own_tags]
        own_combat = [
            u for u in own_alive
            if u.type_id not in {UnitTypeId.PROBE, UnitTypeId.DRONE, UnitTypeId.SCV}
        ]
        if not own_combat:
            return
        own_ground = [u for u in own_combat if not u.is_flying]
        own_air = [u for u in own_combat if u.is_flying]
        own_center = Point2(
            (
                sum(u.position.x for u in own_combat) / len(own_combat),
                sum(u.position.y for u in own_combat) / len(own_combat),
            )
        )
        for e in ai.enemy_units:
            if e.tag not in ai._arena_opp_tags or e.is_memory:
                continue
            ut = e.type_id
            if ut == UnitTypeId.HIGHTEMPLAR and e.energy >= 75:
                near = [u for u in own_combat if e.position._distance_squared(u.position) <= 100.0]
                if len(near) >= 3:
                    cx = sum(u.position.x for u in near[:5]) / min(5, len(near))
                    cy = sum(u.position.y for u in near[:5]) / min(5, len(near))
                    e(AbilityId.PSISTORM_PSISTORM, Point2((cx, cy)))
                    continue
            elif ut == UnitTypeId.VIPER and e.energy >= 75:
                hi_val = [
                    u for u in own_combat
                    if u.type_id in {
                        UnitTypeId.CARRIER, UnitTypeId.TEMPEST, UnitTypeId.COLOSSUS,
                        UnitTypeId.SIEGETANKSIEGED, UnitTypeId.IMMORTAL, UnitTypeId.THOR,
                    }
                    and e.position._distance_squared(u.position) <= 121.0
                ]
                if hi_val:
                    e(AbilityId.EFFECT_ABDUCT, hi_val[0])
                    continue
                if e.energy >= 125 and len(own_air) >= 4:
                    in_rng = [u for u in own_air if e.position._distance_squared(u.position) <= 100.0]
                    if in_rng:
                        e(AbilityId.PARASITICBOMB_PARASITICBOMB, in_rng[0])
                        continue
            elif ut == UnitTypeId.GHOST and e.energy >= 50:
                if e.energy >= 75:
                    casters = [
                        u for u in own_combat
                        if (u.energy_max > 0 or u.shield_max >= 100)
                        and e.position._distance_squared(u.position) <= 121.0
                    ]
                    if casters:
                        e(AbilityId.EMP_EMP, casters[0].position)
                        continue
                bio_hi = [
                    u for u in own_combat
                    if u.type_id in {
                        UnitTypeId.ULTRALISK, UnitTypeId.LURKERMPBURROWED,
                        UnitTypeId.LURKERMP, UnitTypeId.VIPER, UnitTypeId.INFESTOR,
                    }
                    and e.position._distance_squared(u.position) <= 121.0
                ]
                if bio_hi:
                    e(AbilityId.EFFECT_GHOSTSNIPE, bio_hi[0])
                    continue
            elif ut == UnitTypeId.DISRUPTOR:
                near_g = [u for u in own_ground if e.position._distance_squared(u.position) <= 169.0]
                if len(near_g) >= 3:
                    e(AbilityId.EFFECT_PURIFICATIONNOVA, near_g[0].position)
                    continue
            elif ut == UnitTypeId.LIBERATOR:
                if own_ground and e.position._distance_squared(own_center) <= 144.0:
                    e(AbilityId.MORPH_LIBERATORAGMODE, own_ground[0].position)
                    continue
            elif ut == UnitTypeId.BATTLECRUISER:
                hi_tgt = [
                    u for u in own_combat
                    if u.type_id in {UnitTypeId.CORRUPTOR, UnitTypeId.CARRIER, UnitTypeId.TEMPEST, UnitTypeId.THOR, UnitTypeId.VIKINGFIGHTER}
                    and e.position._distance_squared(u.position) <= 121.0
                ]
                if hi_tgt:
                    e(AbilityId.YAMATO_YAMATOGUN, hi_tgt[0])
                    continue
            elif ut == UnitTypeId.LURKERMP and e.position._distance_squared(own_center) <= 121.0:
                e(AbilityId.BURROWDOWN_LURKER)
                continue
            elif ut == UnitTypeId.SIEGETANK and e.position._distance_squared(own_center) <= 156.25:
                e(AbilityId.SIEGEMODE_SIEGEMODE)
                continue
            elif ut in {UnitTypeId.LURKERMPBURROWED, UnitTypeId.ZERGLINGBURROWED, UnitTypeId.SIEGETANKSIEGED, UnitTypeId.LIBERATORAG}:
                continue
            if e.is_idle:
                e.attack(own_center)

    async def _wrapped_step(iteration: int, _b: Any = bot_ai) -> None:
        try:
            await _wrapped_step_inner(iteration, _b)
        except Exception as _exc:
            _b._arena_step_err = f"{type(_exc).__name__}: {_exc}"
            raise

    async def _wrapped_step_inner(iteration: int, _b: Any = bot_ai) -> None:
        now = float(getattr(_b, "time", 0.0) or 0.0)
        # Skip build-order runner immediately so our real opening micro runs!
        bor = getattr(_b, "build_order_runner", None)
        if bor is not None and not getattr(bor, "build_completed", False):
            bor.set_build_completed()

        if _b._arena_stage == 0 and iteration >= 1:
            anchor = _compute_anchor(_b)
            _b._arena_anchor = anchor
            en_main = _b.enemy_start_locations[0]
            own_main = _b.start_location

            await _b.client.debug_show_map()
            await _b.client.debug_control_enemy()
            await _b.client.debug_food()
            if drill.grant_upgrades:
                for _ in range(max(1, int(drill.upgrade_tiers))):
                    await _b.client.debug_upgrade()
            if drill.grant_resources:
                await _b.client.debug_minerals()
                await _b.client.debug_gas()

            spawn_cmds: list[list[Any]] = []
            # Extra own townhalls for home/expand drills (race-aware)
            th_type = {
                "Protoss": UnitTypeId.NEXUS,
                "Zerg": UnitTypeId.HATCHERY,
                "Terran": UnitTypeId.COMMANDCENTER,
            }.get(drill.own_race, UnitTypeId.NEXUS)
            if drill.extra_own_bases >= 1:
                exps = sorted(
                    _b.expansion_locations_list,
                    key=lambda p: p._distance_squared(own_main),
                )
                for idx_b in range(1, min(1 + drill.extra_own_bases, len(exps))):
                    spawn_cmds.append([th_type, 1, exps[idx_b], _b.player_id])

            for st_type, cnt, off_own in drill.extra_own_structures:
                pos = anchor.towards(own_main, off_own) if off_own > 0 else anchor
                spawn_cmds.append([st_type, cnt, _snap_pathable(_b, pos), _b.player_id])

            for u_type, cnt, off_own in drill.own_units:
                pos = anchor.towards(own_main, off_own) if off_own > 0 else anchor
                spawn_cmds.append([u_type, cnt, _snap_pathable(_b, pos), _b.player_id])

            opp_id = 3 - _b.player_id
            for u_type, cnt, off_en in drill.opp_units:
                pos = anchor.towards(en_main, off_en) if off_en > 0 else anchor
                spawn_cmds.append([u_type, cnt, _snap_pathable(_b, pos), opp_id])

            if spawn_cmds:
                await _b.client.debug_create_unit(spawn_cmds)

            _b._arena_stage = 1
            _b._arena_start_t = now
            return

        if _b._arena_stage == 1 and now >= _b._arena_start_t + 0.6:
            anchor = _b._arena_anchor or _b.game_info.map_center
            # Record spawned unit tags and top off caster energy
            _b._arena_own_tags = {
                u.tag
                for u in _b.units
                if u.position.distance_to(anchor) < 34.0
            }
            _b._arena_opp_tags = {
                e.tag
                for e in _b.enemy_units
                if not e.is_memory and e.position.distance_to(anchor) < 34.0
            }
            if drill.full_energy:
                caster_tags = [
                    u.tag
                    for u in _b.units
                    if u.tag in _b._arena_own_tags and u.energy_max > 0
                ]
                if caster_tags:
                    await _b.client.debug_set_unit_value(caster_tags, 1, 150.0)
                en_caster_tags = [
                    e.tag
                    for e in _b.enemy_units
                    if e.tag in _b._arena_opp_tags and e.energy_max > 0
                ]
                if en_caster_tags:
                    await _b.client.debug_set_unit_value(en_caster_tags, 1, 150.0)

            score = getattr(getattr(_b, "state", None), "score", None)
            _b._arena_base_score_k = float(getattr(score, "killed_value_units", 0.0) or 0.0)
            _b._arena_base_score_l = float(
                (getattr(score, "lost_minerals_army", 0.0) or 0.0)
                + (getattr(score, "lost_vespene_army", 0.0) or 0.0)
            )
            _b._arena_base_probes_lost = int(
                round(float(getattr(score, "lost_minerals_economy", 0.0) or 0.0) / 50.0)
            )
            oh = getattr(_b, "opening_handler", None)
            if oh is not None:
                if drill.location_mode == "center" and not getattr(type(oh), "_arena_target_patched", False):
                    _orig_cls = type(oh)

                    class _ArenaOpening(_orig_cls):  # type: ignore[valid-type,misc]
                        _arena_target_patched = True

                        @property
                        def attack_target(self) -> Point2:
                            ov = getattr(self, "_arena_override_target", None)
                            if ov is not None:
                                return ov
                            return super().attack_target

                    oh.__class__ = _ArenaOpening
                    oh._arena_override_target = anchor
                if drill.force_state == "Pressuring":
                    if hasattr(oh, "_state"):
                        try:
                            oh._state = type(oh._state)["Pressuring"]
                        except Exception:
                            pass
                    if hasattr(oh, "_aggro_state"):
                        try:
                            oh._aggro_state = type(oh._aggro_state)["Pressuring"]
                            if drill.location_mode == "center":
                                oh._update_aggro_state = lambda: None
                        except Exception:
                            pass
                    # Terran CloakBanshee center-clash hook: prevent behind-stabilizing / push-supply pullback
                    if drill.location_mode == "center":
                        if hasattr(oh, "_is_behind_stabilizing"):
                            oh._is_behind_stabilizing = lambda: False
                        if hasattr(oh, "_defensive_choke_anchor"):
                            oh._defensive_choke_anchor = lambda _a=anchor: _a
                if drill.name == "burrowed_ling_expand_clear":
                    # Pre-register Ares _blocked_positions on target expand just like after Probe hits CANT_BUILD!
                    blk = getattr(_b, "_blocked_positions", None)
                    if isinstance(blk, set):
                        blk.add(anchor)
            _b._arena_stage = 2

        if _b._arena_stage == 2:
            anchor = _b._arena_anchor or _b.game_info.map_center
            # Issue enemy attack orders & active spellcasting after delay
            if now >= _b._arena_start_t + drill.enemy_attack_delay_sec:
                if not _b._arena_enemy_ordered:
                    _b._arena_enemy_ordered = True
                    for e in _b.enemy_units:
                        if e.tag not in _b._arena_opp_tags or e.is_memory:
                            continue
                        if e.type_id not in {
                            UnitTypeId.LURKERMPBURROWED,
                            UnitTypeId.ZERGLINGBURROWED,
                            UnitTypeId.SIEGETANKSIEGED,
                            UnitTypeId.LIBERATORAG,
                        }:
                            e.attack(anchor)
                elif iteration % 2 == 0 and drill.enemy_attack_delay_sec < 100.0:
                    _micro_enemy_casters(_b, anchor)

            # Guide our bot's attack_target to the arena anchor for clash drills
            oh = getattr(_b, "opening_handler", None)
            if oh is not None and drill.location_mode == "center":
                oh._arena_override_target = anchor
                if hasattr(oh, "_state"):
                    try:
                        oh._state = type(oh._state)["Pressuring"]
                    except Exception:
                        pass
                if hasattr(oh, "_aggro_state"):
                    try:
                        oh._aggro_state = type(oh._aggro_state)["Pressuring"]
                    except Exception:
                        pass

            # Run real StandaloneV2Bot step!
            await type(_b).on_step(_b, iteration)
            _record_tank_and_ghost_telemetry(_b)

            # For center-map clash drills, redirect drifted mobile combat units back toward anchor
            # (never clobber sieged/burrowed units or mobile detectors/support casters)
            if drill.location_mode == "center" and iteration % 4 == 0:
                live_en = [
                    e for e in _b.enemy_units
                    if not e.is_memory and e.position.distance_to(anchor) < 26.0
                ]
                if live_en:
                    _no_redirect = {
                        UnitTypeId.SIEGETANKSIEGED,
                        UnitTypeId.LIBERATORAG,
                        UnitTypeId.LURKERMPBURROWED,
                        UnitTypeId.RAVEN,
                        UnitTypeId.MEDIVAC,
                        UnitTypeId.OBSERVER,
                        UnitTypeId.ORACLE,
                        UnitTypeId.OVERSEER,
                        UnitTypeId.VIPER,
                        UnitTypeId.INFESTOR,
                    }
                    for u in _b.units:
                        if (
                            u.tag in _b._arena_own_tags
                            and u.type_id not in _no_redirect
                            and u.position.distance_to(anchor) > 17.0
                        ):
                            u.attack(anchor)

            # Check early completion
            elapsed = now - _b._arena_start_t
            live_opp = [
                e for e in _b.enemy_units
                if e.tag in _b._arena_opp_tags and not e.is_memory
            ]
            live_own_combat = [
                u for u in _b.units
                if u.tag in _b._arena_own_tags
                and u.type_id not in {UnitTypeId.PROBE, UnitTypeId.DRONE, UnitTypeId.SCV}
            ]
            done_early = False
            if drill.name == "burrowed_ling_expand_clear":
                min_b = int(drill.pass_rules.get("require_min_bases", 2))
                if len(_b.townhalls) >= min_b and not live_opp:
                    done_early = True
            else:
                if elapsed >= 5.0 and (not live_opp or not live_own_combat):
                    done_early = True

            if done_early or elapsed >= drill.duration_sec:
                _b._arena_metrics = _collect_drill_metrics(_b, drill, elapsed)
                _b._arena_stage = 3
                await _b.client.leave()

    bot_ai.on_step = _wrapped_step
    return bot_ai


def _collect_drill_metrics(ai: Any, drill: DrillSpec, elapsed: float) -> dict[str, Any]:
    score = getattr(getattr(ai, "state", None), "score", None)
    k_val = max(
        0.0,
        float(getattr(score, "killed_value_units", 0.0) or 0.0) - ai._arena_base_score_k,
    )
    l_val = max(
        0.0,
        float(
            (getattr(score, "lost_minerals_army", 0.0) or 0.0)
            + (getattr(score, "lost_vespene_army", 0.0) or 0.0)
        )
        - ai._arena_base_score_l,
    )
    probes_lost = max(
        0,
        int(round(float(getattr(score, "lost_minerals_economy", 0.0) or 0.0) / 50.0))
        - ai._arena_base_probes_lost,
    )
    trade_eff = round(k_val / max(1.0, l_val), 2) if (k_val > 0 or l_val > 0) else 0.0

    # Count initial vs remaining enemy types
    init_opp: dict[UnitTypeId, int] = {}
    for ut, cnt, _ in drill.opp_units:
        init_opp[ut] = init_opp.get(ut, 0) + cnt
    rem_opp: dict[UnitTypeId, int] = {}
    for e in ai.enemy_units:
        if e.tag in ai._arena_opp_tags and not e.is_memory:
            rem_opp[e.type_id] = rem_opp.get(e.type_id, 0) + 1

    def killed_of(types: set[UnitTypeId]) -> int:
        init_c = sum(v for k, v in init_opp.items() if k in types)
        rem_c = sum(v for k, v in rem_opp.items() if k in types)
        return max(0, init_c - rem_c)

    def alive_own(ut: UnitTypeId) -> int:
        return sum(1 for u in ai.units if u.tag in ai._arena_own_tags and u.type_id == ut)

    own_start = ai.start_location
    en_start = ai.enemy_start_locations[0]
    enemy_side_bases = sum(
        1
        for th in ai.townhalls
        if th.position._distance_squared(en_start) < th.position._distance_squared(own_start)
    )

    m: dict[str, Any] = {
        "own_race": drill.own_race,
        "elapsed_sec": round(elapsed, 1),
        "killed_value": round(k_val, 1),
        "lost_value": round(l_val, 1),
        "trade_eff": trade_eff,
        "probes_lost": probes_lost,
        "workers_lost": probes_lost,
        "bases_total": len(ai.townhalls),
        "enemy_side_bases": enemy_side_bases,
        "lurkers_killed": killed_of({UnitTypeId.LURKERMPBURROWED, UnitTypeId.LURKERMP}),
        "corruptors_killed": killed_of({UnitTypeId.CORRUPTOR}),
        "tanks_killed": killed_of({UnitTypeId.SIEGETANKSIEGED, UnitTypeId.SIEGETANK}),
        "lings_killed": killed_of({UnitTypeId.ZERGLING, UnitTypeId.ZERGLINGBURROWED}),
        "marauders_killed": killed_of({UnitTypeId.MARAUDER}),
        "carriers_killed": killed_of({UnitTypeId.CARRIER}),
        "colossi_killed": killed_of({UnitTypeId.COLOSSUS}),
        "libs_killed": killed_of({UnitTypeId.LIBERATOR, UnitTypeId.LIBERATORAG}),
        "bcs_killed": killed_of({UnitTypeId.BATTLECRUISER}),
        "ht_killed": killed_of({UnitTypeId.HIGHTEMPLAR}),
        "ultras_killed": killed_of({UnitTypeId.ULTRALISK}),
        "mutas_killed": killed_of({UnitTypeId.MUTALISK}),
        "immortals_alive": alive_own(UnitTypeId.IMMORTAL),
        "carriers_alive": alive_own(UnitTypeId.CARRIER),
        "overseers_alive": alive_own(UnitTypeId.OVERSEER),
        "tanks_alive": alive_own(UnitTypeId.SIEGETANK) + alive_own(UnitTypeId.SIEGETANKSIEGED),
        "ravens_alive": alive_own(UnitTypeId.RAVEN),
        "tanks_lost_unsieged": int(getattr(ai, "_arena_tanks_lost_unsieged", 0)),
        "tanks_lost_sieged": int(getattr(ai, "_arena_tanks_lost_sieged", 0)),
        "tank_shots": int(getattr(ai, "_arena_tank_shots", 0)),
        "tank_ff_shots": int(getattr(ai, "_arena_tank_ff_shots", 0)),
        "ff_shot_pct": round(
            100.0 * getattr(ai, "_arena_tank_ff_shots", 0) / max(1, getattr(ai, "_arena_tank_shots", 0)),
            1,
        )
        if getattr(ai, "_arena_tank_shots", 0) > 0
        else 0.0,
        "tank_ff_bio_hits": int(getattr(ai, "_arena_tank_ff_bio_hits", 0)),
        "tank_ff_scv_hits": int(getattr(ai, "_arena_tank_ff_scv_hits", 0)),
        "ghost_emps": int(getattr(ai, "_arena_ghost_emps", 0)),
        "ghost_snipes": int(getattr(ai, "_arena_ghost_snipes", 0)),
    }

    # Evaluate pass rules
    passed = True
    failures: list[str] = []
    pr = drill.pass_rules
    min_checks = (
        ("min_lurkers_killed", "lurkers_killed"),
        ("min_corruptors_killed", "corruptors_killed"),
        ("min_tanks_killed", "tanks_killed"),
        ("min_lings_killed", "lings_killed"),
        ("min_marauders_killed", "marauders_killed"),
        ("min_carriers_killed", "carriers_killed"),
        ("min_colossi_killed", "colossi_killed"),
        ("min_libs_killed", "libs_killed"),
        ("min_bcs_killed", "bcs_killed"),
        ("min_ht_killed", "ht_killed"),
        ("min_ultras_killed", "ultras_killed"),
        ("min_mutas_killed", "mutas_killed"),
        ("min_trade_eff", "trade_eff"),
        ("min_immortals_alive", "immortals_alive"),
        ("min_carriers_alive", "carriers_alive"),
        ("min_overseers_alive", "overseers_alive"),
        ("min_tanks_alive", "tanks_alive"),
        ("min_ravens_alive", "ravens_alive"),
        ("min_ghost_emps", "ghost_emps"),
        ("require_min_bases", "bases_total"),
    )
    for rule_k, metric_k in min_checks:
        if rule_k in pr and m[metric_k] < pr[rule_k]:
            passed = False
            failures.append(f"{metric_k} {m[metric_k]}<{pr[rule_k]}")
    max_checks = (
        ("max_probes_lost", "probes_lost"),
        ("max_workers_lost", "workers_lost"),
        ("max_enemy_side_bases", "enemy_side_bases"),
        ("max_unsieged_tank_deaths", "tanks_lost_unsieged"),
        ("max_ff_shot_pct", "ff_shot_pct"),
    )
    for rule_k, metric_k in max_checks:
        if rule_k in pr and m[metric_k] > pr[rule_k]:
            passed = False
            failures.append(f"{metric_k} {m[metric_k]}>{pr[rule_k]}")

    m["passed"] = passed
    m["failures"] = failures
    return m


# =============================================================================
# 3. PERSISTENT WORKER POOL (with RequestRestartGame fast-path)
# =============================================================================
async def _run_worker_drills_async(
    slot: int,
    jobs: list[dict[str, Any]],
    game_step: int,
    stagger_sec: float = 0.0,
) -> list[dict[str, Any]]:
    _install_worker_port_block(slot)
    if stagger_sec > 0.0 and slot > 0:
        await asyncio.sleep(min(5.0, slot * stagger_sec))

    results: list[dict[str, Any]] = []
    async with SC2Process(fullscreen=False) as server:
        await server.ping()
        active_client: Optional[Any] = None
        active_key: Optional[tuple[str, str, str]] = None
        active_pid: Optional[int] = None

        for job in jobs:
            drill = DRILLS[job["drill"]]
            own_race = Race[drill.own_race]
            opp_race = Race[drill.opp_race]
            key = (job["map"], drill.own_race, drill.opp_race)
            bot_ai = _build_arena_bot(drill, game_step)
            bot_player = Bot(own_race, bot_ai, name=f"Arena_{drill.name}")
            opp_player = Computer(opp_race, Difficulty.VeryEasy, ai_build=AIBuild.Macro)
            t0 = time.time()
            used_fast = False

            last_err: Optional[str] = None
            if (
                active_client is not None
                and active_key == key
                and active_pid is not None
                and active_client.in_game
            ):
                try:
                    r_resp = await active_client._execute(
                        restart_game=sc_pb.RequestRestartGame()
                    )
                    if not r_resp.restart_game.HasField("error"):
                        active_client._game_result = None
                        active_client._status = Status.in_game
                        used_fast = True
                        await sc2.main._play_game_ai(
                            active_client,
                            active_pid,
                            bot_ai,
                            realtime=False,
                            game_time_limit=drill.duration_sec + 15,
                        )
                except Exception as exc:
                    last_err = f"fast_restart: {type(exc).__name__}: {exc}"
                    active_client = None
                    active_key = None
                    active_pid = None

            if not used_fast:
                if active_client is not None:
                    try:
                        await active_client._execute(leave_game=sc_pb.RequestLeaveGame())
                    except Exception:
                        pass
                    active_client = None
                    active_key = None
                    active_pid = None

                client = await sc2.main._setup_host_game(
                    server,
                    maps.get(job["map"]),
                    [bot_player, opp_player],
                    realtime=False,
                )
                try:
                    pid = await client.join_game(race=own_race, name=bot_player.name)
                    active_client = client
                    active_key = key
                    active_pid = pid
                    await sc2.main._play_game_ai(
                        client,
                        pid,
                        bot_ai,
                        realtime=False,
                        game_time_limit=drill.duration_sec + 15,
                    )
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    print(f"[Arena Worker {slot}] {drill.name} err: {exc}", file=sys.stderr)
                    active_client = None
                    active_key = None
                    active_pid = None

            step_err = getattr(bot_ai, "_arena_step_err", None)
            err_detail = step_err or last_err
            metrics = bot_ai._arena_metrics or {
                "passed": False,
                "failures": [f"drill_did_not_complete ({err_detail})" if err_detail else "drill_did_not_complete"],
                "elapsed_sec": 0.0,
                "trade_eff": 0.0,
            }
            results.append(
                {
                    "drill": drill.name,
                    "repeat": job["repeat"],
                    "map": job["map"],
                    "fast_restart": used_fast,
                    "wall_sec": round(time.time() - t0, 2),
                    **metrics,
                }
            )
    return results


def _worker_entry(
    slot: int, jobs: list[dict[str, Any]], game_step: int, stagger_sec: float
) -> list[dict[str, Any]]:
    return asyncio.run(_run_worker_drills_async(slot, jobs, game_step, stagger_sec))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Suite B — SC2 Debug-API Instant Mid/Late-Game Tactical & Micro Arena"
    )
    parser.add_argument(
        "--drills",
        default="all",
        help=f"Comma-separated drill names or 'all'. Available: {', '.join(DRILLS.keys())}",
    )
    parser.add_argument(
        "--races",
        default="all",
        help="Optional own-race filter when --drills all (e.g. 'all', 'P', 'T', 'Z', 'P,T,Z').",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per drill (default: 3).")
    parser.add_argument("--map", default=None, help="Map name (auto-discovers if omitted).")
    parser.add_argument("--workers", type=int, default=0, help="Parallel SC2 workers (0 = auto vCPU).")
    parser.add_argument("--game-step", type=int, default=4, help="Game step (default: 4 for tight micro).")
    parser.add_argument("--out", default="reports/micro_arena_results.json", help="Output JSON report.")
    parser.add_argument("--dry-run", action="store_true", help="Print scheduled drills and exit.")
    args = parser.parse_args()

    if args.drills.strip().lower() == "all":
        drill_names = list(DRILLS.keys())
        if args.races.strip().lower() != "all":
            rmap = {"p": "Protoss", "protoss": "Protoss", "z": "Zerg", "zerg": "Zerg", "t": "Terran", "terran": "Terran"}
            want_races = {rmap[t.strip().lower()] for t in args.races.split(",") if t.strip() and t.strip().lower() in rmap}
            drill_names = [d for d in drill_names if DRILLS[d].own_race in want_races]
    else:
        drill_names = [d.strip() for d in args.drills.split(",") if d.strip()]
        unknown = [d for d in drill_names if d not in DRILLS]
        if unknown:
            raise SystemExit(f"Unknown drills: {unknown}. Available: {list(DRILLS.keys())}")

    map_name = args.map or _discover_default_map()
    jobs = [
        {"drill": d, "repeat": r, "map": map_name}
        for d in drill_names
        for r in range(1, args.repeats + 1)
    ]

    cpu_cnt = os.cpu_count() or 4
    n_workers = (
        max(1, min(len(jobs), max(2, cpu_cnt - 2)))
        if args.workers <= 0
        else max(1, min(args.workers, len(jobs)))
    )

    # Build strictly single-own-race worker buckets so `sys.modules["bot.*"]` NEVER collides
    # when switching between Protoss/Terran/Zerg StandaloneV2Bot instances, while still keeping
    # same (own_race, opp_race) drills contiguous for `RequestRestartGame` (~0.3s) hits!
    by_race: dict[str, list[dict[str, Any]]] = {}
    for j in sorted(
        jobs,
        key=lambda x: (DRILLS[x["drill"]].own_race, DRILLS[x["drill"]].opp_race, x["drill"], x["repeat"]),
    ):
        by_race.setdefault(DRILLS[j["drill"]].own_race, []).append(j)

    race_list = list(by_race.keys())
    buckets: list[list[dict[str, Any]]] = []
    total_jobs = len(jobs)
    remaining_slots = max(len(race_list), n_workers)
    for idx_r, r_name in enumerate(race_list):
        r_jobs = by_race[r_name]
        if idx_r == len(race_list) - 1:
            slots_r = max(1, min(len(r_jobs), remaining_slots))
        else:
            share = max(1, round(n_workers * (len(r_jobs) / max(1, total_jobs))))
            slots_r = max(1, min(len(r_jobs), share, remaining_slots - (len(race_list) - 1 - idx_r)))
        remaining_slots -= slots_r
        base, rem = divmod(len(r_jobs), slots_r)
        pos = 0
        for s_i in range(slots_r):
            sz = base + (1 if s_i < rem else 0)
            if sz > 0:
                buckets.append(r_jobs[pos : pos + sz])
                pos += sz

    print(
        f"[MicroArena] {len(jobs)} drills ({len(drill_names)} types x {args.repeats}) | "
        f"map={map_name} | workers={len(buckets)} (cpus={cpu_cnt}) | step={args.game_step}"
    )
    if args.dry_run:
        for slot, b in enumerate(buckets):
            r_lbl = DRILLS[b[0]["drill"]].own_race
            labels = [f"{j['drill']}#{j['repeat']}" for j in b]
            print(f"  worker-{slot} [{r_lbl}]: {labels}")
        return

    t0 = time.time()
    all_recs: list[dict[str, Any]] = []
    stagger = 0.15 if len(buckets) >= 8 else 0.0
    if len(buckets) == 1:
        all_recs = _worker_entry(0, buckets[0], args.game_step, 0.0)
    else:
        with ProcessPoolExecutor(max_workers=len(buckets)) as pool:
            futs = [
                pool.submit(_worker_entry, slot, b, args.game_step, stagger)
                for slot, b in enumerate(buckets)
            ]
            for fut in as_completed(futs):
                all_recs.extend(fut.result())

    elapsed = round(time.time() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Aggregate summary per drill
    summary: dict[str, dict[str, Any]] = {}
    for d in drill_names:
        sub = [r for r in all_recs if r["drill"] == d]
        n = len(sub)
        p_cnt = sum(1 for r in sub if r.get("passed"))
        avg_te = round(sum(float(r.get("trade_eff", 0.0)) for r in sub) / max(1, n), 2)
        avg_pl = round(sum(int(r.get("probes_lost", 0)) for r in sub) / max(1, n), 1)
        tot_tu = sum(int(r.get("tanks_lost_unsieged", 0)) for r in sub)
        tot_ts = sum(int(r.get("tanks_lost_sieged", 0)) for r in sub)
        tot_sh = sum(int(r.get("tank_shots", 0)) for r in sub)
        tot_ff = sum(int(r.get("tank_ff_shots", 0)) for r in sub)
        ff_pct = round(100.0 * tot_ff / max(1, tot_sh), 1) if tot_sh > 0 else 0.0
        avg_emp = round(sum(int(r.get("ghost_emps", 0)) for r in sub) / max(1, n), 1)
        avg_snp = round(sum(int(r.get("ghost_snipes", 0)) for r in sub) / max(1, n), 1)
        has_tanks = any(
            ut in {UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}
            for ut, _, _ in DRILLS[d].own_units
        )
        summary[d] = {
            "runs": n,
            "passed": p_cnt,
            "pass_rate": round(p_cnt / max(1, n), 3),
            "avg_trade_eff": avg_te,
            "avg_probes_lost": avg_pl,
            "has_tanks": has_tanks,
            "tanks_lost_unsieged": tot_tu,
            "tanks_lost_sieged": tot_ts,
            "tank_shots": tot_sh,
            "ff_shot_pct": ff_pct,
            "avg_ghost_emps": avg_emp,
            "avg_ghost_snipes": avg_snp,
            "description": DRILLS[d].description,
        }

    payload = {
        "elapsed_sec": elapsed,
        "drills_per_min": round(len(all_recs) / max(0.01, elapsed / 60.0), 1),
        "map": map_name,
        "game_step": args.game_step,
        "summary": summary,
        "records": all_recs,
    }
    tmp_json = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_json, out_path)

    # Write Markdown summary next to JSON
    md = [
        f"# Suite B — Micro & Tactical Arena Summary ({elapsed}s, {payload['drills_per_min']} drills/min)\n",
        "| Race | Drill | Pass | Avg TradeEff | Avg Wrk Lost | TankEff (Uns/Sg \\| FF%) | EMP/Snipe | Notes |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for d, s in summary.items():
        badge = "PASS" if s["pass_rate"] >= 0.66 else "FAIL"
        tnk_s = (
            f"{s['tanks_lost_unsieged']}/{s['tanks_lost_sieged']} ({s['tank_shots']}sh, {s['ff_shot_pct']:.0f}% FF)"
            if s["has_tanks"]
            else "-"
        )
        gh_s = (
            f"{s['avg_ghost_emps']:.1f}/{s['avg_ghost_snipes']:.1f}"
            if (s["avg_ghost_emps"] + s["avg_ghost_snipes"]) > 0
            else "-"
        )
        md.append(
            f"| {DRILLS[d].own_race} | `{d}` | **{badge}** ({s['passed']}/{s['runs']}) | {s['avg_trade_eff']:.2f}x | {s['avg_probes_lost']} | {tnk_s} | {gh_s} | {s['description']} |"
        )
    md_path = out_path.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md))
    print(f"\nSaved JSON: {out_path}\nSaved MD  : {md_path}")


if __name__ == "__main__":
    main()
