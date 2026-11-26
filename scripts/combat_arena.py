"""
scripts/combat_arena.py
Tier 2 Instant Mid/Late-Game Combat Micro-Arena for Terran, Protoss, and Zerg
(`StandTerran`, `StandProtoss`, `StandZerg`).

Spawns exact mid/late-game armies directly on a real SC2 map via the SC2 Debug API
(`debug_create_unit`, `debug_upgrade`, `debug_kill_unit`, `debug_control_enemy`,
`debug_set_unit_value`) and executes our ACTUAL production race combat engines:
  - Terran (`bot/why`):    `GroundRangeCombat` + `micro_ravens`
  - Protoss (`bot/really`): `GroundRangeCombat` + `AirCombat` + HT/Oracle/Observer micro
  - Zerg (`bot/what`):     `SpeedlingCombat` + `BanelingCombat` + `RavagerCombat` +
                           `InfestorCombat` + `ViperCombat` + `MutasCombat` + Lurker/Hydra/Corruptor

Measures across multi-round fights (zero game restarts per scenario):
  - Win / Loss / Trade Efficiency (`enemy_val_killed / max(1, own_val_lost)`)
  - Surviving army value (`own_rem` vs `enemy_rem`)
  - Live Siege Tank Efficiency (`TankEff`):
      * `tanks_spawned`, `tanks_lost_unsieged`, `tanks_lost_sieged`
      * `tank_shots`, `tank_clean_shots`, `tank_ff_shots` (impact within 2.0 tiles of friendly bio/SCVs)
      * `ff_shot_pct`, `tank_ff_bio_hits`, `tank_ff_scv_hits`
  - Spellcaster & micro telemetry:
      * `ghost_emps`, `ghost_snipes`, `raven_spells`, `caster_spells`
      * `thor_mode_switches` (Explosive <-> High-Impact), `lib_sieged_sec`
  - Regression gates (`min_trade_eff`, `max_ff_pct`) & `--baseline` A/B diffing

Works on Headless Linux (WSL2 / Google Colab 44 vCPUs) AND Windows.

Examples:
  # Default: run all 16 Terran mid/late arenas (3 rounds each, auto-sized parallel workers)
  python3 scripts/combat_arena.py --rounds 3 --workers 0 --out reports/combat_arena_terran.json

  # Run Protoss or Zerg arenas, or ALL 28 scenarios across all 3 races:
  python3 scripts/combat_arena.py --race Protoss --rounds 5 --workers 0
  python3 scripts/combat_arena.py --race Zerg --rounds 5 --workers 0
  python3 scripts/combat_arena.py --race all --rounds 5 --workers 0 --out reports/combat_arena_all.json

  # A/B diff against a saved baseline & exit non-zero on regression:
  python3 scripts/combat_arena.py --race Terran --rounds 5 --baseline reports/combat_arena_v30.json --fail-on-regression

  # Specific scenarios (auto-detects race even without --race):
  python3 scripts/combat_arena.py --scenarios tank_push_zvt,lurker_break,pvz_revealed_lurker_engage --rounds 5
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
# Keep `.linux_vendor` FIRST on PYTHONPATH (append, never insert at 0)
for _p in (
    REPO_ROOT,
    REPO_ROOT / "ares-sc2" / "src" / "ares",
    REPO_ROOT / "ares-sc2" / "src",
    REPO_ROOT / "ares-sc2",
):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.append(_ps)

import portpicker
import sc2
import sc2.main
import sc2.paths as _sc2_paths
import sc2.portconfig as _sc2_portconfig
import sc2.sc2process as _sc2_sc2process

# Native Linux Headless SC2 detection inside WSL2
if _sc2_paths.PF in {"WSL1", "WSL2"}:
    _sc2_base = Path(os.environ.get("SC2PATH", "~/StarCraftII")).expanduser()
    _sc2_vers = _sc2_base / "Versions"
    if os.environ.get("SC2_NATIVE_LINUX") == "1" or (
        _sc2_vers.is_dir()
        and any((p / "SC2_x64").is_file() for p in _sc2_vers.iterdir() if p.is_dir())
    ):
        _sc2_paths.PF = "Linux"

from s2clientprotocol import sc2api_pb2 as sc_pb
from sc2 import maps
from sc2.data import AIBuild, Difficulty, Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.player import Bot, Computer
from sc2.position import Point2
from sc2.sc2process import SC2Process
from sc2.unit import Unit
from sc2.units import Units

try:
    from sc2.protocol import ConnectionAlreadyClosed, ProtocolError
except ImportError:
    from sc2.protocol import (
        ConnectionAlreadyClosedError as ConnectionAlreadyClosed,
        ProtocolError,
    )

from ares import AresBot  # noqa: E402
from ares.consts import ALL_STRUCTURES, WORKER_TYPES  # noqa: E402
from cython_extensions import (  # noqa: E402
    cy_center,
    cy_closest_to,
    cy_dijkstra,
    cy_distance_to_squared,
    cy_towards,
)

RACE_BOT_SUBDIR: dict[str, str] = {
    "Terran": "why",
    "Protoss": "really",
    "Zerg": "what",
}


def _mount_race_bot_package(own_race: str) -> dict[str, Any]:
    """Mount `bot/<subdir>/bot` + `standalone_v2.helpers_v2` inside an isolated worker process."""
    subdir = RACE_BOT_SUBDIR[own_race]
    race_root = REPO_ROOT / "bot" / subdir
    race_bot_dir = str(race_root / "bot")

    # Purge any previously loaded `bot.*` modules if switching races inside same interpreter
    for mod_name in list(sys.modules.keys()):
        if mod_name == "bot" or mod_name.startswith("bot."):
            del sys.modules[mod_name]

    race_root_str = str(race_root)
    if race_root_str not in sys.path:
        sys.path.append(race_root_str)

    import standalone_v2.helpers_v2 as _helpers_v2

    sys.modules["bot.iwsp_helpers"] = _helpers_v2
    import bot as _bot_pkg

    if hasattr(_bot_pkg, "__path__"):
        _paths = list(_bot_pkg.__path__)
        if race_bot_dir in _paths:
            _paths.remove(race_bot_dir)
        _paths.insert(0, race_bot_dir)
        _bot_pkg.__path__ = _paths

    if own_race == "Terran":
        from bot.combat.ground_range_combat import GroundRangeCombat
        from bot.combat.raven_micro import CREEP_TUMOR_TYPES, micro_ravens
        from bot.consts import COMMON_UNIT_IGNORE_TYPES

        return {
            "GroundRangeCombat": GroundRangeCombat,
            "micro_ravens": micro_ravens,
            "CREEP_TUMOR_TYPES": CREEP_TUMOR_TYPES,
            "COMMON_UNIT_IGNORE_TYPES": COMMON_UNIT_IGNORE_TYPES,
        }

    if own_race == "Protoss":
        from bot.combat.air_combat import AirCombat
        from bot.combat.ground_range_combat import GroundRangeCombat
        from bot.consts import COMMON_UNIT_IGNORE_TYPES

        return {
            "GroundRangeCombat": GroundRangeCombat,
            "AirCombat": AirCombat,
            "COMMON_UNIT_IGNORE_TYPES": COMMON_UNIT_IGNORE_TYPES,
        }

    # Zerg (`bot/what`)
    from bot.combat.baneling_combat import BanelingCombat
    from bot.combat.infestor_combat import InfestorCombat
    from bot.combat.mutas_combat import MutasCombat
    from bot.combat.ravager_combat import RavagerCombat
    from bot.combat.speedling_combat import SpeedlingCombat
    from bot.combat.viper_combat import ViperCombat
    from bot.consts import COMMON_UNIT_IGNORE_TYPES

    return {
        "SpeedlingCombat": SpeedlingCombat,
        "BanelingCombat": BanelingCombat,
        "RavagerCombat": RavagerCombat,
        "InfestorCombat": InfestorCombat,
        "ViperCombat": ViperCombat,
        "MutasCombat": MutasCombat,
        "COMMON_UNIT_IGNORE_TYPES": COMMON_UNIT_IGNORE_TYPES,
    }


# =============================================================================
# 1. UNIT RESOURCE VALUES (Minerals + Gas) FOR EXACT TRADE-EFFICIENCY SCORING
# =============================================================================
UNIT_VALUE: dict[UnitTypeId, int] = {
    # Terran
    UnitTypeId.SCV: 50,
    UnitTypeId.MARINE: 50,
    UnitTypeId.MARAUDER: 125,
    UnitTypeId.REAPER: 100,
    UnitTypeId.GHOST: 275,
    UnitTypeId.HELLION: 100,
    UnitTypeId.WIDOWMINE: 100,
    UnitTypeId.WIDOWMINEBURROWED: 100,
    UnitTypeId.CYCLONE: 225,
    UnitTypeId.SIEGETANK: 275,
    UnitTypeId.SIEGETANKSIEGED: 275,
    UnitTypeId.THOR: 500,
    UnitTypeId.THORAP: 500,
    UnitTypeId.VIKINGFIGHTER: 225,
    UnitTypeId.VIKINGASSAULT: 225,
    UnitTypeId.MEDIVAC: 200,
    UnitTypeId.LIBERATOR: 275,
    UnitTypeId.LIBERATORAG: 275,
    UnitTypeId.RAVEN: 300,
    UnitTypeId.BANSHEE: 250,
    UnitTypeId.BATTLECRUISER: 700,
    UnitTypeId.PLANETARYFORTRESS: 700,
    UnitTypeId.BUNKER: 100,
    # Zerg
    UnitTypeId.DRONE: 50,
    UnitTypeId.ZERGLING: 25,
    UnitTypeId.ZERGLINGBURROWED: 25,
    UnitTypeId.BANELING: 75,
    UnitTypeId.ROACH: 100,
    UnitTypeId.RAVAGER: 200,
    UnitTypeId.HYDRALISK: 150,
    UnitTypeId.LURKERMP: 300,
    UnitTypeId.LURKERMPBURROWED: 300,
    UnitTypeId.MUTALISK: 200,
    UnitTypeId.CORRUPTOR: 250,
    UnitTypeId.ULTRALISK: 500,
    UnitTypeId.BROODLORD: 550,
    UnitTypeId.INFESTOR: 250,
    UnitTypeId.VIPER: 300,
    UnitTypeId.QUEEN: 150,
    # Protoss
    UnitTypeId.PROBE: 50,
    UnitTypeId.ZEALOT: 100,
    UnitTypeId.STALKER: 175,
    UnitTypeId.ADEPT: 125,
    UnitTypeId.SENTRY: 150,
    UnitTypeId.IMMORTAL: 375,
    UnitTypeId.COLOSSUS: 500,
    UnitTypeId.DISRUPTOR: 300,
    UnitTypeId.HIGHTEMPLAR: 200,
    UnitTypeId.DARKTEMPLAR: 250,
    UnitTypeId.ARCHON: 400,
    UnitTypeId.PHOENIX: 250,
    UnitTypeId.VOIDRAY: 400,
    UnitTypeId.ORACLE: 300,
    UnitTypeId.OBSERVER: 100,
    UnitTypeId.CARRIER: 600,
    UnitTypeId.TEMPEST: 425,
    UnitTypeId.PYLON: 100,
    UnitTypeId.GATEWAY: 150,
}

EXCLUDED_VALUE_TYPES: set[UnitTypeId] = {
    UnitTypeId.INTERCEPTOR,
    UnitTypeId.BROODLING,
    UnitTypeId.LOCUSTMP,
    UnitTypeId.LOCUSTMPFLYING,
    UnitTypeId.AUTOTURRET,
    UnitTypeId.MULE,
    UnitTypeId.KD8CHARGE,
    UnitTypeId.LARVA,
    UnitTypeId.EGG,
    UnitTypeId.OVERLORD,
    UnitTypeId.OVERSEER,
    UnitTypeId.OVERSEERSIEGEMODE,
    UnitTypeId.DISRUPTORPHASED,
}

BACKLINE_UNIT_TYPES: set[UnitTypeId] = {
    UnitTypeId.SIEGETANK,
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.MEDIVAC,
    UnitTypeId.RAVEN,
    UnitTypeId.LIBERATOR,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.GHOST,
    UnitTypeId.HIGHTEMPLAR,
    UnitTypeId.COLOSSUS,
    UnitTypeId.TEMPEST,
    UnitTypeId.CARRIER,
    UnitTypeId.OBSERVER,
    UnitTypeId.ORACLE,
    UnitTypeId.SENTRY,
    UnitTypeId.DISRUPTOR,
    UnitTypeId.INFESTOR,
    UnitTypeId.VIPER,
    UnitTypeId.BROODLORD,
    UnitTypeId.OVERSEER,
}

FRONTLINE_UNIT_TYPES: set[UnitTypeId] = {
    UnitTypeId.ZERGLING,
    UnitTypeId.BANELING,
    UnitTypeId.ZEALOT,
    UnitTypeId.ULTRALISK,
    UnitTypeId.ROACH,
    UnitTypeId.DARKTEMPLAR,
    UnitTypeId.ARCHON,
}

CASTER_UNIT_TYPES: set[UnitTypeId] = {
    UnitTypeId.GHOST,
    UnitTypeId.RAVEN,
    UnitTypeId.HIGHTEMPLAR,
    UnitTypeId.ORACLE,
    UnitTypeId.SENTRY,
    UnitTypeId.VIPER,
    UnitTypeId.INFESTOR,
    UnitTypeId.QUEEN,
}

PROTOSS_AIR_TYPES: set[UnitTypeId] = {
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.VOIDRAY,
    UnitTypeId.PHOENIX,
}


def _unit_val(ut: UnitTypeId) -> int:
    if ut in EXCLUDED_VALUE_TYPES:
        return 0
    return UNIT_VALUE.get(ut, 100)


# =============================================================================
# 2. CURATED MID/LATE-GAME COMBAT ARENA SCENARIOS (TERRAN + PROTOSS + ZERG)
# =============================================================================
@dataclass(frozen=True)
class ArenaScenario:
    name: str
    description: str
    opp_race: str  # "Zerg" | "Protoss" | "Terran"
    own_units: tuple[tuple[UnitTypeId, int], ...]
    enemy_units: tuple[tuple[UnitTypeId, int], ...]
    own_race: str = "Terran"  # "Terran" | "Protoss" | "Zerg"
    separation: float = 16.0  # distance between army centers (>13 so Tanks must pre-siege!)
    upgrade_tiers: int = 2    # number of debug_upgrade() calls (1=Stim+Shields+1/1, 2=+2/2)
    duration_sec: float = 55.0
    enemy_burrow_lurkers: bool = False
    own_burrow_lurkers: bool = False
    terran_pre_siege_tanks: bool = False
    stabilizing: bool = False
    grant_minerals: bool = False
    full_caster_energy: bool = True
    enemy_front_structures: tuple[tuple[UnitTypeId, int], ...] = ()
    min_trade_eff: float = 0.0   # optional regression gate
    max_ff_pct: float = 100.0    # optional Siege Tank FF% gate

    @property
    def terran_units(self) -> tuple[tuple[UnitTypeId, int], ...]:
        return self.own_units


ARENA_SCENARIOS: dict[str, ArenaScenario] = {
    # =========================================================================
    # TERRAN SCENARIOS (16 total: 12 original + 4 new stress tests)
    # =========================================================================
    "tank_push_zvt": ArenaScenario(
        name="tank_push_zvt",
        description="Mid-game TvZ Bio+Tank push vs Ling-Bane-Hydra (Tank pre-siege & anti-FF splash)",
        own_race="Terran",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.MARINE, 22),
            (UnitTypeId.MARAUDER, 6),
            (UnitTypeId.SIEGETANK, 6),
            (UnitTypeId.MEDIVAC, 3),
        ),
        enemy_units=(
            (UnitTypeId.ZERGLING, 38),
            (UnitTypeId.BANELING, 10),
            (UnitTypeId.HYDRALISK, 14),
        ),
        separation=16.5,
        upgrade_tiers=2,
        duration_sec=50.0,
        min_trade_eff=1.0,
        max_ff_pct=25.0,
    ),
    "tank_push_pvt": ArenaScenario(
        name="tank_push_pvt",
        description="Mid-game TvP Bio+Tank push vs Stalker-Zealot-Immortal (g01 benchmark)",
        own_race="Terran",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.MARINE, 16),
            (UnitTypeId.MARAUDER, 10),
            (UnitTypeId.SIEGETANK, 5),
            (UnitTypeId.MEDIVAC, 3),
        ),
        enemy_units=(
            (UnitTypeId.ZEALOT, 10),
            (UnitTypeId.STALKER, 14),
            (UnitTypeId.IMMORTAL, 4),
        ),
        separation=16.5,
        upgrade_tiers=2,
        duration_sec=55.0,
        min_trade_eff=1.0,
        max_ff_pct=25.0,
    ),
    "lurker_break": ArenaScenario(
        name="lurker_break",
        description="Late-game TvZ Anti-Lurker break (bio hold, Ghost Snipe, Lib zones, Tanks, Ravens)",
        own_race="Terran",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.MARINE, 18),
            (UnitTypeId.MARAUDER, 6),
            (UnitTypeId.SIEGETANK, 6),
            (UnitTypeId.LIBERATOR, 3),
            (UnitTypeId.GHOST, 3),
            (UnitTypeId.RAVEN, 2),
            (UnitTypeId.MEDIVAC, 3),
        ),
        enemy_units=(
            (UnitTypeId.LURKERMP, 7),
            (UnitTypeId.HYDRALISK, 16),
            (UnitTypeId.ZERGLING, 24),
        ),
        separation=17.0,
        upgrade_tiers=2,
        duration_sec=65.0,
        enemy_burrow_lurkers=True,
        min_trade_eff=1.0,
    ),
    "tvp_storm_colossus": ArenaScenario(
        name="tvp_storm_colossus",
        description="Late-game TvP MMM+Tank+Viking+Ghost vs Colossus+HT(150e Storm)+Archon+Immortal",
        own_race="Terran",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.MARINE, 18),
            (UnitTypeId.MARAUDER, 12),
            (UnitTypeId.SIEGETANK, 4),
            (UnitTypeId.VIKINGFIGHTER, 6),
            (UnitTypeId.GHOST, 5),
            (UnitTypeId.MEDIVAC, 4),
        ),
        enemy_units=(
            (UnitTypeId.ZEALOT, 12),
            (UnitTypeId.STALKER, 8),
            (UnitTypeId.IMMORTAL, 5),
            (UnitTypeId.COLOSSUS, 3),
            (UnitTypeId.HIGHTEMPLAR, 5),
            (UnitTypeId.ARCHON, 3),
        ),
        separation=17.5,
        upgrade_tiers=2,
        duration_sec=65.0,
        min_trade_eff=0.95,
    ),
    "capital_air_bc": ArenaScenario(
        name="capital_air_bc",
        description="Anti-Mass-BC (Roro nightmare): Vikings + Thors (High-Impact) + Marines vs 7 BCs",
        own_race="Terran",
        opp_race="Terran",
        own_units=(
            (UnitTypeId.VIKINGFIGHTER, 14),
            (UnitTypeId.THOR, 3),
            (UnitTypeId.MARINE, 14),
        ),
        enemy_units=(
            (UnitTypeId.BATTLECRUISER, 7),
        ),
        separation=16.0,
        upgrade_tiers=2,
        duration_sec=60.0,
        min_trade_eff=1.1,
    ),
    "capital_air_skytoss": ArenaScenario(
        name="capital_air_skytoss",
        description="Anti-Skytoss: Vikings + Thors (High-Impact) + Marines vs 6 Carriers + Tempests + Voids",
        own_race="Terran",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.VIKINGFIGHTER, 16),
            (UnitTypeId.THOR, 3),
            (UnitTypeId.MARINE, 16),
        ),
        enemy_units=(
            # 6 freshly spawned Carriers (4 interceptors each = 24 interceptors, realistic mid/late Skytoss)
            (UnitTypeId.CARRIER, 6),
            (UnitTypeId.TEMPEST, 4),
            (UnitTypeId.VOIDRAY, 3),
        ),
        separation=17.0,
        upgrade_tiers=2,
        duration_sec=65.0,
        min_trade_eff=1.0,
    ),
    "muta_swarm": ArenaScenario(
        name="muta_swarm",
        description="Anti-Muta Swarm: Thors (Explosive splash) + Marines + Medivacs vs 24 Mutalisks",
        own_race="Terran",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.THOR, 4),
            (UnitTypeId.MARINE, 14),
            (UnitTypeId.MEDIVAC, 2),
        ),
        enemy_units=(
            (UnitTypeId.MUTALISK, 24),
        ),
        separation=15.0,
        upgrade_tiers=2,
        duration_sec=50.0,
        min_trade_eff=1.15,
    ),
    "runby_fortress": ArenaScenario(
        name="runby_fortress",
        description="Runby Defense: 2 Pre-Sieged Tanks + 10 Marines + 10 SCVs vs 32 Speedlings + 6 Banes (SCV anti-FF)",
        own_race="Terran",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.SIEGETANK, 2),
            (UnitTypeId.MARINE, 10),
            (UnitTypeId.SCV, 10),
        ),
        enemy_units=(
            (UnitTypeId.ZERGLING, 32),
            (UnitTypeId.BANELING, 6),
        ),
        separation=14.0,
        upgrade_tiers=1,
        duration_sec=40.0,
        terran_pre_siege_tanks=True,
        stabilizing=True,
        max_ff_pct=20.0,
    ),
    "proxy_marauder_ramp": ArenaScenario(
        name="proxy_marauder_ramp",
        description="Proxy Marauder Ramp Regression (g03/g04/g06): 6 Marauders vs 3 Stalkers behind wall Pylons/Gateway",
        own_race="Terran",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.MARAUDER, 6),
        ),
        enemy_units=(
            (UnitTypeId.STALKER, 3),
        ),
        enemy_front_structures=(
            (UnitTypeId.PYLON, 2),
            (UnitTypeId.GATEWAY, 1),
        ),
        separation=11.0,
        upgrade_tiers=1,
        duration_sec=35.0,
        min_trade_eff=1.0,
    ),
    "tvt_tank_viking_line": ArenaScenario(
        name="tvt_tank_viking_line",
        description="Mid/Late TvT Tank-Viking Line: win air control + Raven Interference Matrix vs 6 Sieged Tanks",
        own_race="Terran",
        opp_race="Terran",
        own_units=(
            (UnitTypeId.MARINE, 16),
            (UnitTypeId.SIEGETANK, 6),
            (UnitTypeId.VIKINGFIGHTER, 8),
            (UnitTypeId.RAVEN, 2),
        ),
        enemy_units=(
            (UnitTypeId.MARINE, 16),
            (UnitTypeId.SIEGETANKSIEGED, 6),
            (UnitTypeId.VIKINGFIGHTER, 8),
        ),
        separation=18.0,
        upgrade_tiers=2,
        duration_sec=60.0,
        min_trade_eff=1.0,
    ),
    "tvz_ultra_ling_bane_ghost": ArenaScenario(
        name="tvz_ultra_ling_bane_ghost",
        description="Late-game TvZ Hive: Bio + 6 Ghosts (Snipe) + 4 Liberators vs 5 Ultralisks + Ling-Bane + Corruptors",
        own_race="Terran",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.MARINE, 18),
            (UnitTypeId.MARAUDER, 10),
            (UnitTypeId.GHOST, 6),
            (UnitTypeId.LIBERATOR, 4),
            (UnitTypeId.MEDIVAC, 4),
        ),
        enemy_units=(
            (UnitTypeId.ULTRALISK, 5),
            (UnitTypeId.ZERGLING, 30),
            (UnitTypeId.BANELING, 10),
            (UnitTypeId.CORRUPTOR, 8),
        ),
        separation=17.0,
        upgrade_tiers=2,
        duration_sec=60.0,
        min_trade_eff=1.0,
    ),
    "tvp_disruptor_dodge": ArenaScenario(
        name="tvp_disruptor_dodge",
        description="Mid/Late TvP Bio vs 4 Active Disruptors (Purification Novas) + Stalker-Zealot",
        own_race="Terran",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.MARINE, 22),
            (UnitTypeId.MARAUDER, 10),
            (UnitTypeId.GHOST, 2),
            (UnitTypeId.MEDIVAC, 4),
        ),
        enemy_units=(
            (UnitTypeId.ZEALOT, 10),
            (UnitTypeId.STALKER, 10),
            (UnitTypeId.DISRUPTOR, 4),
        ),
        separation=16.5,
        upgrade_tiers=2,
        duration_sec=55.0,
        min_trade_eff=0.95,
    ),
    # --- 4 New High-Value Terran Stress Tests ---
    "tvz_broodlord_viper_infestor": ArenaScenario(
        name="tvz_broodlord_viper_infestor",
        description="Late-game TvZ Hive: Vikings + Thors + Ghosts + Bio vs 6 BroodLords + Corruptors + Vipers + Infestors",
        own_race="Terran",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.MARINE, 16),
            (UnitTypeId.VIKINGFIGHTER, 12),
            (UnitTypeId.THOR, 3),
            (UnitTypeId.GHOST, 4),
            (UnitTypeId.MEDIVAC, 3),
        ),
        enemy_units=(
            (UnitTypeId.BROODLORD, 6),
            (UnitTypeId.CORRUPTOR, 10),
            (UnitTypeId.VIPER, 3),
            (UnitTypeId.INFESTOR, 3),
        ),
        separation=18.0,
        upgrade_tiers=2,
        duration_sec=65.0,
        min_trade_eff=0.95,
    ),
    "tvz_roach_ravager_bile": ArenaScenario(
        name="tvz_roach_ravager_bile",
        description="Mid-game TvZ: Bio + 5 Tanks + Medivacs vs 14 Roaches + 8 Ravagers (active Corrosive Bile on Tanks)",
        own_race="Terran",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.MARINE, 18),
            (UnitTypeId.MARAUDER, 8),
            (UnitTypeId.SIEGETANK, 5),
            (UnitTypeId.MEDIVAC, 3),
        ),
        enemy_units=(
            (UnitTypeId.ROACH, 14),
            (UnitTypeId.RAVAGER, 8),
        ),
        separation=16.5,
        upgrade_tiers=2,
        duration_sec=55.0,
        min_trade_eff=1.05,
        max_ff_pct=25.0,
    ),
    "tvp_blink_stalker_dive": ArenaScenario(
        name="tvp_blink_stalker_dive",
        description="Mid-game TvP: Bio + 4 Tanks + Medivacs vs 16 Blink Stalkers diving onto backline Tanks",
        own_race="Terran",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.MARINE, 16),
            (UnitTypeId.MARAUDER, 8),
            (UnitTypeId.SIEGETANK, 4),
            (UnitTypeId.MEDIVAC, 3),
        ),
        enemy_units=(
            (UnitTypeId.STALKER, 16),
            (UnitTypeId.ZEALOT, 6),
        ),
        separation=16.0,
        upgrade_tiers=2,
        duration_sec=50.0,
        min_trade_eff=1.05,
    ),
    "tvp_dt_surprise": ArenaScenario(
        name="tvp_dt_surprise",
        description="Mid-game TvP Cloak Detection: Bio + 3 Tanks + 2 Ravens vs 6 Dark Templars + Zealots + Stalkers",
        own_race="Terran",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.MARINE, 18),
            (UnitTypeId.MARAUDER, 6),
            (UnitTypeId.SIEGETANK, 3),
            (UnitTypeId.RAVEN, 2),
            (UnitTypeId.MEDIVAC, 2),
        ),
        enemy_units=(
            (UnitTypeId.DARKTEMPLAR, 6),
            (UnitTypeId.ZEALOT, 10),
            (UnitTypeId.STALKER, 6),
        ),
        separation=15.0,
        upgrade_tiers=2,
        duration_sec=50.0,
        min_trade_eff=1.1,
    ),

    # =========================================================================
    # PROTOSS SCENARIOS (6 total — runs `bot/really` GroundRangeCombat + AirCombat)
    # =========================================================================
    "pvz_revealed_lurker_engage": ArenaScenario(
        name="pvz_revealed_lurker_engage",
        description="PvZ g06 Lurker Engagement: 6 Immortals + Stalkers + Zealots + Obs/Oracle vs 5 Burrowed Lurkers + 16 Hydras",
        own_race="Protoss",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.IMMORTAL, 6),
            (UnitTypeId.STALKER, 8),
            (UnitTypeId.ZEALOT, 10),
            (UnitTypeId.OBSERVER, 1),
            (UnitTypeId.ORACLE, 1),
        ),
        enemy_units=(
            (UnitTypeId.LURKERMP, 5),
            (UnitTypeId.HYDRALISK, 16),
        ),
        separation=16.0,
        upgrade_tiers=2,
        duration_sec=50.0,
        enemy_burrow_lurkers=True,
        min_trade_eff=1.1,
    ),
    "pvz_skytoss_vs_corruptor_viper": ArenaScenario(
        name="pvz_skytoss_vs_corruptor_viper",
        description="Late-game PvZ Skytoss: 6 Carriers + 4 Void Rays + 3 HTs (Storm/Feedback) vs 18 Corruptors + 3 Vipers",
        own_race="Protoss",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.CARRIER, 6),
            (UnitTypeId.VOIDRAY, 4),
            (UnitTypeId.HIGHTEMPLAR, 3),
            (UnitTypeId.OBSERVER, 1),
        ),
        enemy_units=(
            (UnitTypeId.CORRUPTOR, 18),
            (UnitTypeId.VIPER, 3),
        ),
        separation=17.0,
        upgrade_tiers=2,
        duration_sec=60.0,
        grant_minerals=True,
        min_trade_eff=1.05,
    ),
    "pvt_bio_tank_ghost_clash": ArenaScenario(
        name="pvt_bio_tank_ghost_clash",
        description="Late-game PvT: 3 Colossi + 4 Immortals + Zealots + Stalkers + 4 HT + 4 Tempests vs Bio + 6 Tanks + 4 Ghosts",
        own_race="Protoss",
        opp_race="Terran",
        own_units=(
            (UnitTypeId.COLOSSUS, 3),
            (UnitTypeId.IMMORTAL, 4),
            (UnitTypeId.ZEALOT, 12),
            (UnitTypeId.STALKER, 6),
            (UnitTypeId.HIGHTEMPLAR, 4),
            (UnitTypeId.TEMPEST, 4),
            (UnitTypeId.OBSERVER, 1),
        ),
        enemy_units=(
            (UnitTypeId.MARINE, 20),
            (UnitTypeId.MARAUDER, 10),
            (UnitTypeId.SIEGETANKSIEGED, 6),
            (UnitTypeId.GHOST, 4),
            (UnitTypeId.MEDIVAC, 4),
            (UnitTypeId.VIKINGFIGHTER, 4),
        ),
        separation=17.5,
        upgrade_tiers=2,
        duration_sec=60.0,
        min_trade_eff=0.95,
    ),
    "pvt_proxy_marauder_hold": ArenaScenario(
        name="pvt_proxy_marauder_hold",
        description="Early-Mid PvT Pressure: 4 Stalkers + 1 Immortal + 2 Zealots vs 6 Concussive Marauders",
        own_race="Protoss",
        opp_race="Terran",
        own_units=(
            (UnitTypeId.STALKER, 4),
            (UnitTypeId.IMMORTAL, 1),
            (UnitTypeId.ZEALOT, 2),
        ),
        enemy_units=(
            (UnitTypeId.MARAUDER, 6),
        ),
        separation=13.0,
        upgrade_tiers=1,
        duration_sec=40.0,
        min_trade_eff=1.0,
    ),
    "pvz_roach_ravager_immortal": ArenaScenario(
        name="pvz_roach_ravager_immortal",
        description="Mid-game PvZ: 5 Immortals + 8 Stalkers + 8 Zealots + 2 Sentries vs 14 Roaches + 8 Ravagers (Bile dodge)",
        own_race="Protoss",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.IMMORTAL, 5),
            (UnitTypeId.STALKER, 8),
            (UnitTypeId.ZEALOT, 8),
            (UnitTypeId.SENTRY, 2),
        ),
        enemy_units=(
            (UnitTypeId.ROACH, 14),
            (UnitTypeId.RAVAGER, 8),
        ),
        separation=15.5,
        upgrade_tiers=2,
        duration_sec=50.0,
        min_trade_eff=1.1,
    ),
    "pvp_cia_disruptor_clash": ArenaScenario(
        name="pvp_cia_disruptor_clash",
        description="Late-game PvP: 4 Immortals + 10 Zealots + 4 Archons + 2 Colossi vs CIA + 3 Active Disruptors",
        own_race="Protoss",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.IMMORTAL, 4),
            (UnitTypeId.ZEALOT, 10),
            (UnitTypeId.ARCHON, 4),
            (UnitTypeId.COLOSSUS, 2),
        ),
        enemy_units=(
            (UnitTypeId.IMMORTAL, 4),
            (UnitTypeId.ZEALOT, 10),
            (UnitTypeId.ARCHON, 4),
            (UnitTypeId.DISRUPTOR, 3),
        ),
        separation=16.5,
        upgrade_tiers=2,
        duration_sec=55.0,
        min_trade_eff=0.95,
    ),

    # =========================================================================
    # ZERG SCENARIOS (6 total — runs `bot/what` Zerg combat modules)
    # =========================================================================
    "zvt_ling_bane_hydra_vs_biotank": ArenaScenario(
        name="zvt_ling_bane_hydra_vs_biotank",
        description="Mid-game ZvT: 36 Speedlings + 10 Banelings + 14 Hydras vs Bio + 5 Sieged Tanks + 3 Medivacs",
        own_race="Zerg",
        opp_race="Terran",
        own_units=(
            (UnitTypeId.ZERGLING, 36),
            (UnitTypeId.BANELING, 10),
            (UnitTypeId.HYDRALISK, 14),
        ),
        enemy_units=(
            (UnitTypeId.MARINE, 22),
            (UnitTypeId.MARAUDER, 6),
            (UnitTypeId.SIEGETANKSIEGED, 5),
            (UnitTypeId.MEDIVAC, 3),
        ),
        separation=16.5,
        upgrade_tiers=2,
        duration_sec=55.0,
        min_trade_eff=0.95,
    ),
    "zvp_roach_ravager_vs_cia": ArenaScenario(
        name="zvp_roach_ravager_vs_cia",
        description="Mid-game ZvP: 16 Roaches + 8 Ravagers (Bile) vs 4 Immortals + 10 Zealots + 8 Stalkers + 2 Sentries",
        own_race="Zerg",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.ROACH, 16),
            (UnitTypeId.RAVAGER, 8),
        ),
        enemy_units=(
            (UnitTypeId.IMMORTAL, 4),
            (UnitTypeId.ZEALOT, 10),
            (UnitTypeId.STALKER, 8),
            (UnitTypeId.SENTRY, 2),
        ),
        separation=15.5,
        upgrade_tiers=2,
        duration_sec=55.0,
        min_trade_eff=0.95,
    ),
    "zvt_lurker_hydra_viper_hive": ArenaScenario(
        name="zvt_lurker_hydra_viper_hive",
        description="Late-game ZvT Hive: 6 Lurkers + 16 Hydras + 3 Vipers + 20 Lings vs Bio + 6 Sieged Tanks + Medivacs",
        own_race="Zerg",
        opp_race="Terran",
        own_units=(
            (UnitTypeId.LURKERMP, 6),
            (UnitTypeId.HYDRALISK, 16),
            (UnitTypeId.VIPER, 3),
            (UnitTypeId.ZERGLING, 20),
        ),
        enemy_units=(
            (UnitTypeId.MARINE, 20),
            (UnitTypeId.MARAUDER, 8),
            (UnitTypeId.SIEGETANKSIEGED, 6),
            (UnitTypeId.MEDIVAC, 3),
            (UnitTypeId.GHOST, 2),
        ),
        separation=17.0,
        upgrade_tiers=2,
        duration_sec=60.0,
        own_burrow_lurkers=True,
        min_trade_eff=1.0,
    ),
    "zvp_corruptor_viper_vs_skytoss": ArenaScenario(
        name="zvp_corruptor_viper_vs_skytoss",
        description="Late-game ZvP Anti-Skytoss: 18 Corruptors + 3 Vipers + 2 Infestors vs 6 Carriers + 4 Voids + 3 Tempests",
        own_race="Zerg",
        opp_race="Protoss",
        own_units=(
            (UnitTypeId.CORRUPTOR, 18),
            (UnitTypeId.VIPER, 3),
            (UnitTypeId.INFESTOR, 2),
        ),
        enemy_units=(
            (UnitTypeId.CARRIER, 6),
            (UnitTypeId.VOIDRAY, 4),
            (UnitTypeId.TEMPEST, 3),
        ),
        separation=17.0,
        upgrade_tiers=2,
        duration_sec=60.0,
        min_trade_eff=1.0,
    ),
    "zvt_muta_ling_bane_flank": ArenaScenario(
        name="zvt_muta_ling_bane_flank",
        description="Mid-game ZvT Muta-Ling-Bane: 16 Mutalisks + 30 Lings + 10 Banes vs 22 Marines + 4 Marauders + 3 Tanks",
        own_race="Zerg",
        opp_race="Terran",
        own_units=(
            (UnitTypeId.MUTALISK, 16),
            (UnitTypeId.ZERGLING, 30),
            (UnitTypeId.BANELING, 10),
        ),
        enemy_units=(
            (UnitTypeId.MARINE, 22),
            (UnitTypeId.MARAUDER, 4),
            (UnitTypeId.SIEGETANKSIEGED, 3),
            (UnitTypeId.MEDIVAC, 3),
        ),
        separation=16.0,
        upgrade_tiers=2,
        duration_sec=55.0,
        min_trade_eff=0.95,
    ),
    "zvz_roach_ravager_lurker_mirror": ArenaScenario(
        name="zvz_roach_ravager_lurker_mirror",
        description="Late-game ZvZ Mirror: 12 Roaches + 6 Ravagers + 4 Lurkers + Overseer vs 12 Roaches + 6 Ravagers + 4 Lurkers",
        own_race="Zerg",
        opp_race="Zerg",
        own_units=(
            (UnitTypeId.ROACH, 12),
            (UnitTypeId.RAVAGER, 6),
            (UnitTypeId.LURKERMP, 4),
            (UnitTypeId.OVERSEER, 2),
        ),
        enemy_units=(
            (UnitTypeId.ROACH, 12),
            (UnitTypeId.RAVAGER, 6),
            (UnitTypeId.LURKERMP, 4),
        ),
        separation=16.5,
        upgrade_tiers=2,
        duration_sec=55.0,
        own_burrow_lurkers=True,
        enemy_burrow_lurkers=True,
        min_trade_eff=1.0,
    ),
}


# =============================================================================
# 3. ISOLATED PER-WORKER PORT BLOCKS (Safe up to 44+ vCPUs)
# =============================================================================
def _install_worker_port_block(slot: int) -> None:
    base = 22000 + (slot % 120) * 50
    cursor = [base]

    def _safe_pick(port: Optional[int] = None) -> int:
        if port is not None:
            return port
        for _ in range(45):
            cand = cursor[0]
            cursor[0] = base + ((cursor[0] - base + 1) % 45)
            if portpicker.is_port_free(cand):
                return cand
        return portpicker.pick_unused_port()

    _sc2_sc2process.portpicker.pick_unused_port = _safe_pick
    _sc2_portconfig.portpicker.pick_unused_port = _safe_pick


# =============================================================================
# 4. LIVE COMBAT ARENA BOT (Runs Real Production Race Combat Engines!)
# =============================================================================
class CombatArenaBot(AresBot):
    """Multi-round combat micro-arena running our ACTUAL Terran/Protoss/Zerg combat engines."""

    def __init__(
        self,
        scenario: ArenaScenario,
        rounds: int,
        race_mods: dict[str, Any],
        game_step: int = 4,
        seed: int = 42,
    ) -> None:
        super().__init__(game_step_override=game_step)
        self.scenario = scenario
        self.total_rounds = rounds
        self._race_mods = race_mods
        self._rng = random.Random(seed)
        self.round_results: list[dict[str, Any]] = []
        self._used_tumors: set[int] = set()

        # Race combat engine handles (populated in on_start)
        self._terran_combat: Optional[Any] = None
        self._protoss_ground: Optional[Any] = None
        self._protoss_air: Optional[Any] = None
        self._zerg_ling: Optional[Any] = None
        self._zerg_bane: Optional[Any] = None
        self._zerg_ravager: Optional[Any] = None
        self._zerg_infestor: Optional[Any] = None
        self._zerg_viper: Optional[Any] = None
        self._zerg_muta: Optional[Any] = None
        self._raven_cast_cd: dict[int, float] = {}

        # Round state machine: "init_upgrades" -> "clear" -> "spawn" -> "prep" -> "fight" -> "done"
        self._round_idx: int = 0
        self._phase: str = "init_upgrades"
        self._phase_start_t: float = 0.0
        self._upgrades_done: int = 0
        self._energy_topped: bool = False
        self._energy_snapshotted: bool = False
        self._prev_step_t: float = 0.0

        # Arena coordinates (computed in on_start around map_center)
        self._arena_center: Point2 = Point2((0.0, 0.0))
        self._own_spawn: Point2 = Point2((0.0, 0.0))
        self._enemy_spawn: Point2 = Point2((0.0, 0.0))

        # Per-round live telemetry
        self._own_tags: set[int] = set()
        self._enemy_tags: set[int] = set()
        self._own_start_val: int = 0
        self._enemy_start_val: int = 0
        self._tanks_spawned: int = 0
        self._tank_states: dict[int, str] = {}
        self._tank_prev_cd: dict[int, float] = {}
        self._tanks_lost_unsieged: int = 0
        self._tanks_lost_sieged: int = 0
        self._tank_shots: int = 0
        self._tank_clean_shots: int = 0
        self._tank_ff_shots: int = 0
        self._tank_ff_bio_hits: int = 0
        self._tank_ff_scv_hits: int = 0
        self._ghost_emps: int = 0
        self._ghost_snipes: int = 0
        self._raven_spells: int = 0
        self._caster_spells: int = 0
        self._thor_states: dict[int, UnitTypeId] = {}
        self._thor_mode_switches: int = 0
        self._lib_sieged_sec: float = 0.0
        self._caster_prev_energy: dict[int, float] = {}
        self._scvs_spawned: int = 0
        self._scvs_lost: int = 0

    async def on_start(self) -> None:
        await super().on_start()
        self.build_order_runner.set_build_completed()

        if self.scenario.own_race == "Terran":
            self._terran_combat = self._race_mods["GroundRangeCombat"](
                self, self.config, self.mediator
            )
        elif self.scenario.own_race == "Protoss":
            self._protoss_ground = self._race_mods["GroundRangeCombat"](
                self, self.config, self.mediator
            )
            self._protoss_air = self._race_mods["AirCombat"](
                self, self.config, self.mediator
            )
        else:
            self._zerg_ling = self._race_mods["SpeedlingCombat"](
                self, self.config, self.mediator
            )
            self._zerg_bane = self._race_mods["BanelingCombat"](
                self, self.config, self.mediator
            )
            self._zerg_ravager = self._race_mods["RavagerCombat"](
                self, self.config, self.mediator
            )
            self._zerg_infestor = self._race_mods["InfestorCombat"](
                self, self.config, self.mediator
            )
            self._zerg_viper = self._race_mods["ViperCombat"](
                self, self.config, self.mediator
            )
            self._zerg_muta = self._race_mods["MutasCombat"](
                self, self.config, self.mediator
            )

        self._arena_center = self._find_open_arena_center()
        await self.client.debug_show_map()
        await self.client.debug_tech_tree()
        await self.client.debug_control_enemy()
        if self.scenario.grant_minerals:
            await self.client.debug_minerals()
        self._phase = "init_upgrades"
        self._phase_start_t = self.time

    def _find_open_arena_center(self) -> Point2:
        """Pick a clean open pathable coordinate near map center for symmetric spawning."""
        mc = self.game_info.map_center
        if self.in_pathing_grid(mc):
            return mc
        for r in range(2, 24, 2):
            for ang_i in range(12):
                ang = ang_i * (math.pi / 6.0)
                cand = Point2((mc.x + r * math.cos(ang), mc.y + r * math.sin(ang)))
                try:
                    if self.in_pathing_grid(cand):
                        return cand
                except Exception:
                    continue
        return mc

    def _snap_pathable(self, pt: Point2) -> Point2:
        try:
            if self.in_pathing_grid(pt):
                return pt
        except Exception:
            return pt
        for r in (1.5, 3.0, 4.5, 6.0, 8.0):
            for ang_i in range(12):
                ang = ang_i * (math.pi / 6.0)
                cand = Point2((pt.x + r * math.cos(ang), pt.y + r * math.sin(ang)))
                try:
                    if self.in_pathing_grid(cand):
                        return cand
                except Exception:
                    continue
        return pt

    def _compute_round_spawns(self) -> tuple[Point2, Point2]:
        """Compute slightly jittered symmetric pathable spawn anchors around arena center."""
        half = self.scenario.separation * 0.5
        s0 = self.start_location
        e0 = self.enemy_start_locations[0]
        base_ang = math.atan2(e0.y - s0.y, e0.x - s0.x)
        ang = base_ang + self._rng.uniform(-0.35, 0.35)
        dx, dy = math.cos(ang), math.sin(ang)
        o_pos = self._snap_pathable(
            Point2((self._arena_center.x - dx * half, self._arena_center.y - dy * half))
        )
        e_pos = self._snap_pathable(
            Point2((self._arena_center.x + dx * half, self._arena_center.y + dy * half))
        )
        return o_pos, e_pos

    def _reset_round_metrics(self) -> None:
        self._own_tags = set()
        self._enemy_tags = set()
        self._own_start_val = 0
        self._enemy_start_val = 0
        self._energy_topped = False
        self._energy_snapshotted = False
        self._prev_step_t = self.time
        self._tanks_spawned = 0
        self._tank_states = {}
        self._tank_prev_cd = {}
        self._tanks_lost_unsieged = 0
        self._tanks_lost_sieged = 0
        self._tank_shots = 0
        self._tank_clean_shots = 0
        self._tank_ff_shots = 0
        self._tank_ff_bio_hits = 0
        self._tank_ff_scv_hits = 0
        self._ghost_emps = 0
        self._ghost_snipes = 0
        self._raven_spells = 0
        self._caster_spells = 0
        self._thor_states = {}
        self._thor_mode_switches = 0
        self._lib_sieged_sec = 0.0
        self._caster_prev_energy = {}
        self._scvs_spawned = 0
        self._scvs_lost = 0
        self._raven_cast_cd = {}
        if self._terran_combat is not None:
            for attr in ("_viking_morph_cd", "_lib_morph_cd", "_lib_zones", "_ghost_emp_cd"):
                d = getattr(self._terran_combat, attr, None)
                if isinstance(d, dict):
                    d.clear()

    def _arena_own_units(self) -> list[Unit]:
        return [u for u in self.units if u.tag in self._own_tags]

    def _arena_enemy_units(self) -> list[Unit]:
        return [
            u
            for u in (list(self.enemy_units) + list(self.enemy_structures))
            if u.tag in self._enemy_tags
        ]

    async def on_unit_destroyed(self, unit_tag: int) -> None:
        if unit_tag in self._tank_states:
            if self._tank_states[unit_tag] == "sieged":
                self._tanks_lost_sieged += 1
            else:
                self._tanks_lost_unsieged += 1
            del self._tank_states[unit_tag]

    def _record_live_telemetry(self, own_units: list[Unit], enemy_units: list[Unit]) -> None:
        dt = max(0.0, self.time - self._prev_step_t)
        self._prev_step_t = self.time

        friendly_bio = [
            u for u in own_units if u.type_id in {UnitTypeId.MARINE, UnitTypeId.MARAUDER, UnitTypeId.GHOST}
        ]
        friendly_scvs = [u for u in own_units if u.type_id == UnitTypeId.SCV]
        enemy_ground = [e for e in enemy_units if not e.is_flying]

        for u in own_units:
            ut = u.type_id
            if ut in {UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}:
                self._tank_states[u.tag] = "sieged" if ut == UnitTypeId.SIEGETANKSIEGED else "unsieged"
                prev_cd = self._tank_prev_cd.get(u.tag, 0.0)
                cur_cd = float(u.weapon_cooldown)
                if ut == UnitTypeId.SIEGETANKSIEGED and cur_cd > prev_cd + 15.0:
                    self._tank_shots += 1
                    impact_pos: Optional[Point2] = None
                    if isinstance(u.order_target, int):
                        tgt = next((e for e in enemy_ground if e.tag == u.order_target), None)
                        if tgt is not None:
                            impact_pos = tgt.position
                    if impact_pos is None and enemy_ground:
                        in_rng = [
                            e
                            for e in enemy_ground
                            if 4.0 <= cy_distance_to_squared(u.position, e.position) <= 175.0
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
                            1 for f in friendly_bio if cy_distance_to_squared(impact_pos, f.position) <= 4.0
                        )
                        scv_hits = sum(
                            1 for w in friendly_scvs if cy_distance_to_squared(impact_pos, w.position) <= 4.0
                        )
                        if bio_hits > 0 or scv_hits > 0:
                            self._tank_ff_shots += 1
                            self._tank_ff_bio_hits += bio_hits
                            self._tank_ff_scv_hits += scv_hits
                        else:
                            self._tank_clean_shots += 1
                self._tank_prev_cd[u.tag] = cur_cd

            elif ut in {UnitTypeId.THOR, UnitTypeId.THORAP}:
                prev_mode = self._thor_states.get(u.tag)
                if prev_mode is not None and prev_mode != ut:
                    self._thor_mode_switches += 1
                self._thor_states[u.tag] = ut

            elif ut == UnitTypeId.LIBERATORAG:
                self._lib_sieged_sec += dt

            # Track energy drops for all spellcasters (Ghost, Raven, HT, Oracle, Sentry, Viper, Infestor)
            if ut in CASTER_UNIT_TYPES:
                prev_e = self._caster_prev_energy.get(u.tag, float(u.energy))
                cur_e = float(u.energy)
                drop = prev_e - cur_e
                if ut == UnitTypeId.GHOST:
                    if drop >= 68.0:
                        self._ghost_emps += 1
                        self._caster_spells += 1
                    elif drop >= 44.0:
                        self._ghost_snipes += 1
                        self._caster_spells += 1
                elif ut == UnitTypeId.RAVEN:
                    if drop >= 45.0:
                        self._raven_spells += 1
                        self._caster_spells += 1
                elif ut == UnitTypeId.ORACLE:
                    if drop >= 22.0:
                        self._caster_spells += 1
                elif drop >= 42.0:
                    self._caster_spells += 1
                self._caster_prev_energy[u.tag] = cur_e

    # -------------------------------------------------------------------------
    # OWN-ARMY DISPATCH FOR TERRAN / PROTOSS / ZERG
    # -------------------------------------------------------------------------
    def _execute_own_combat(
        self,
        own_combat: list[Unit],
        enemy_alive: list[Unit],
        enemy_combat: list[Unit],
        iteration: int,
    ) -> None:
        target_pt = Point2(cy_center(enemy_combat))
        squad_pos = Point2(cy_center(own_combat))
        ignore_types = self._race_mods["COMMON_UNIT_IGNORE_TYPES"]

        if self.scenario.own_race == "Terran":
            creep_types = self._race_mods["CREEP_TUMOR_TYPES"]
            micro_ravens = self._race_mods["micro_ravens"]
            ravens = Units([u for u in own_combat if u.type_id == UnitTypeId.RAVEN], self)
            main_combat = [u for u in own_combat if u.type_id != UnitTypeId.RAVEN]
            if ravens:
                micro_ravens(self, ravens, target_pt, self._raven_cast_cd)
            if main_combat and self._terran_combat is not None:
                near_enemy = Units(
                    [
                        e
                        for e in enemy_alive
                        if e.type_id not in ignore_types
                        or (e.type_id in creep_types and e.can_be_attacked)
                    ],
                    self,
                )
                self._terran_combat.execute(
                    main_combat,
                    everything_near_squad=near_enemy,
                    target=target_pt,
                    can_engage=True,
                    squad_position=squad_pos,
                    stabilizing=self.scenario.stabilizing,
                )
            return

        if self.scenario.own_race == "Protoss":
            air_units = [u for u in own_combat if u.type_id in PROTOSS_AIR_TYPES]
            observers = [u for u in own_combat if u.type_id == UnitTypeId.OBSERVER]
            oracles = [u for u in own_combat if u.type_id == UnitTypeId.ORACLE]
            hts = [u for u in own_combat if u.type_id == UnitTypeId.HIGHTEMPLAR]
            sentries = [u for u in own_combat if u.type_id == UnitTypeId.SENTRY]
            zealots = [u for u in own_combat if u.type_id == UnitTypeId.ZEALOT]
            ground_ranged = [
                u
                for u in own_combat
                if u.type_id
                not in (
                    PROTOSS_AIR_TYPES
                    | {
                        UnitTypeId.OBSERVER,
                        UnitTypeId.ORACLE,
                        UnitTypeId.HIGHTEMPLAR,
                        UnitTypeId.SENTRY,
                        UnitTypeId.ZEALOT,
                    }
                )
            ]

            near_enemy_u = Units([e for e in enemy_alive if e.type_id not in ignore_types], self)
            if ground_ranged and self._protoss_ground is not None:
                self._protoss_ground.execute(ground_ranged, target=target_pt)
            if air_units and self._protoss_air is not None:
                self._protoss_air.execute(air_units, all_close_enemy=near_enemy_u, target=target_pt)
            for z in zealots:
                if enemy_combat:
                    ground_e = [e for e in enemy_combat if not e.is_flying and e.can_be_attacked]
                    if ground_e:
                        z.attack(cy_closest_to(z.position, ground_e))
                    else:
                        z.attack(target_pt)

            # Observer hovers 7.5 tiles back from cloaked/burrowed threats (inside 11-tile detection,
            # outside 6-tile Hydralisk range!) so Hydras never snipe our only detector!
            cloaked_e = [
                e for e in enemy_combat if e.is_cloaked or e.is_burrowed or e.type_id == UnitTypeId.LURKERMPBURROWED
            ]
            if cloaked_e:
                cl_c = Point2(cy_center(cloaked_e))
                obs_pt = Point2(cy_towards(cl_c, squad_pos, 7.5))
            else:
                obs_pt = Point2(cy_towards(squad_pos, target_pt, 3.0))
            for obs in observers:
                obs.move(obs_pt)

            # Oracle proactively casts 15s Revelation on burrowed/cloaked enemies from safe range 9
            for orc in oracles:
                if orc.energy >= 25 and cloaked_e:
                    unrev = [e for e in cloaked_e if not e.has_buff(BuffId.ORACLEREVELATION)]
                    if unrev:
                        tgt_r = cy_closest_to(orc.position, unrev)
                        if cy_distance_to_squared(orc.position, tgt_r.position) <= 90.25:
                            orc(AbilityId.ORACLEREVELATION_ORACLEREVELATION, tgt_r.position)
                            continue
                        orc.move(Point2(cy_towards(tgt_r.position, squad_pos, 8.0)))
                        continue
                orc.move(Point2(cy_towards(squad_pos, target_pt, -4.0)))

            # High Templar Psi Storm + Feedback (mirrors MacroProtoss spell logic)
            for ht in hts:
                if ht.energy >= 75 and enemy_combat:
                    in_rng = [e for e in enemy_combat if cy_distance_to_squared(ht.position, e.position) <= 100.0]
                    if len(in_rng) >= 3:
                        ht(AbilityId.PSISTORM_PSISTORM, Point2(cy_center(in_rng[:6])))
                        continue
                if ht.energy >= 50:
                    en_casters = [
                        e
                        for e in enemy_combat
                        if e.energy >= 50 and cy_distance_to_squared(ht.position, e.position) <= 100.0
                    ]
                    if en_casters:
                        ht(AbilityId.FEEDBACK_FEEDBACK, en_casters[0])
                        continue
                ht.move(Point2(cy_towards(squad_pos, target_pt, -2.5)))

            # Sentry Guardian Shield
            for s in sentries:
                if s.energy >= 75 and not s.has_buff(BuffId.GUARDIANSHIELD):
                    s(AbilityId.GUARDIANSHIELD_GUARDIANSHIELD)
                else:
                    s.attack(target_pt)
            return

        # --- Zerg (`bot/what`) ---
        grid = self.mediator.get_ground_grid
        avoid_grid = self.mediator.get_ground_avoidance_grid
        air_grid = self.mediator.get_air_grid
        near_enemy_u = Units([e for e in enemy_alive if e.type_id not in ignore_types], self)

        lings = [u for u in own_combat if u.type_id == UnitTypeId.ZERGLING]
        banes = [u for u in own_combat if u.type_id == UnitTypeId.BANELING]
        ravagers = [u for u in own_combat if u.type_id == UnitTypeId.RAVAGER]
        infestors = [u for u in own_combat if u.type_id == UnitTypeId.INFESTOR]
        vipers = [u for u in own_combat if u.type_id == UnitTypeId.VIPER]
        mutas = [u for u in own_combat if u.type_id == UnitTypeId.MUTALISK]
        lurkers = [u for u in own_combat if u.type_id in {UnitTypeId.LURKERMP, UnitTypeId.LURKERMPBURROWED}]
        overseers = [u for u in own_combat if u.type_id in {UnitTypeId.OVERSEER, UnitTypeId.OVERSEERSIEGEMODE}]
        other_zerg = [
            u
            for u in own_combat
            if u.type_id
            not in {
                UnitTypeId.ZERGLING,
                UnitTypeId.BANELING,
                UnitTypeId.RAVAGER,
                UnitTypeId.INFESTOR,
                UnitTypeId.VIPER,
                UnitTypeId.MUTALISK,
                UnitTypeId.LURKERMP,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.OVERSEER,
                UnitTypeId.OVERSEERSIEGEMODE,
            }
        ]

        if lings and self._zerg_ling is not None:
            self._zerg_ling.execute(lings, target=target_pt, grid=grid, engage=True)
        if banes and self._zerg_bane is not None:
            self._zerg_bane.execute(banes, target=target_pt, grid=grid, engage=True, follow=target_pt)
        if ravagers and self._zerg_ravager is not None:
            retreat_pt = np.array([[int(self._own_spawn.x), int(self._own_spawn.y)]], dtype=np.intp)
            retreat_pathing = cy_dijkstra(grid, retreat_pt, checks_enabled=False)
            self._zerg_ravager.execute(
                ravagers,
                retreat_pathing=retreat_pathing,
                everything_near_squad=near_enemy_u,
                target=target_pt,
                squad_position=squad_pos,
                grid=grid,
                avoid_grid=avoid_grid,
            )
        if infestors and self._zerg_infestor is not None:
            self._zerg_infestor.execute(
                infestors,
                target=target_pt,
                grid=grid,
                everything_near_squad=near_enemy_u,
            )
        if vipers and self._zerg_viper is not None:
            self._zerg_viper.execute(
                vipers,
                anchor=Point2(cy_towards(squad_pos, target_pt, -4.0)),
                front=target_pt,
                consume_targets=[],
            )
            # Also allow Parasitic Bomb vs air clusters & Blinding Cloud vs sieged tanks
            en_air = [e for e in enemy_combat if e.is_flying]
            en_tanks = [e for e in enemy_combat if e.type_id == UnitTypeId.SIEGETANKSIEGED]
            for v in vipers:
                if v.energy >= 125 and len(en_air) >= 3:
                    tgt_a = cy_closest_to(v.position, en_air)
                    if cy_distance_to_squared(v.position, tgt_a.position) <= 100.0:
                        v(AbilityId.PARASITICBOMB_PARASITICBOMB, tgt_a)
                elif v.energy >= 100 and en_tanks:
                    tgt_t = cy_closest_to(v.position, en_tanks)
                    if cy_distance_to_squared(v.position, tgt_t.position) <= 144.0:
                        v(AbilityId.BLINDINGCLOUD_BLINDINGCLOUD, tgt_t.position)
        if mutas and self._zerg_muta is not None:
            atk_p = cy_dijkstra(air_grid, np.array([[int(target_pt.x), int(target_pt.y)]], dtype=np.intp), checks_enabled=False)
            ret_p = cy_dijkstra(air_grid, np.array([[int(self._own_spawn.x), int(self._own_spawn.y)]], dtype=np.intp), checks_enabled=False)
            self._zerg_muta.execute(
                mutas,
                close_enemies=near_enemy_u,
                further_enemies_near_squad=near_enemy_u,
                grid=air_grid,
                target=target_pt,
                squad_position=squad_pos,
                attack_pathing=atk_p,
                retreat_pathing=ret_p,
                squad_tags={u.tag for u in mutas},
            )
        for lk in lurkers:
            en_ground = [e for e in enemy_combat if not e.is_flying]
            if not en_ground:
                continue
            cl_g = cy_closest_to(lk.position, en_ground)
            d2 = cy_distance_to_squared(lk.position, cl_g.position)
            if lk.type_id == UnitTypeId.LURKERMP:
                if d2 <= 90.0:
                    lk(AbilityId.BURROWDOWN_LURKER)
                else:
                    lk.move(cl_g.position)
            elif d2 > 144.0:
                lk(AbilityId.BURROWUP_LURKER)
        for ov in overseers:
            ov.move(Point2(cy_towards(squad_pos, target_pt, 3.0)))
        en_ground_all = [e for e in enemy_combat if not e.is_flying]
        en_melee_all = [
            e
            for e in en_ground_all
            if e.type_id in {UnitTypeId.ZEALOT, UnitTypeId.ZERGLING, UnitTypeId.BANELING, UnitTypeId.ULTRALISK}
        ]
        for u in other_zerg:
            if u.type_id == UnitTypeId.CORRUPTOR:
                en_air = [e for e in enemy_combat if e.is_flying]
                if en_air:
                    cap = [e for e in en_air if e.type_id in {UnitTypeId.CARRIER, UnitTypeId.TEMPEST, UnitTypeId.BATTLECRUISER}]
                    tgt = cy_closest_to(u.position, cap if cap else en_air)
                    u.attack(tgt)
                else:
                    u.attack(target_pt)
            elif u.type_id in {UnitTypeId.ROACH, UnitTypeId.HYDRALISK} and en_ground_all:
                if u.weapon_cooldown > 0 and en_melee_all:
                    cl_m = cy_closest_to(u.position, en_melee_all)
                    if cy_distance_to_squared(u.position, cl_m.position) <= 9.0:
                        u.move(Point2(cy_towards(u.position, cl_m.position, -3.0)))
                        continue
                in_rng = [e for e in en_ground_all if cy_distance_to_squared(u.position, e.position) <= 42.25]
                if in_rng:
                    u.attack(min(in_rng, key=lambda e: e.health + e.shield))
                else:
                    u.attack(cy_closest_to(u.position, en_ground_all))
            else:
                u.attack(target_pt)

    # -------------------------------------------------------------------------
    # REALISTIC ENEMY MICRO (via `debug_control_enemy`)
    # -------------------------------------------------------------------------
    def _micro_enemy_army(self, enemy_units: list[Unit], own_units: list[Unit]) -> None:
        """Issue realistic combat + spellcaster orders to the spawned enemy army."""
        if not enemy_units or not own_units:
            return
        own_combat = [u for u in own_units if u.type_id not in WORKER_TYPES]
        focus_pool = own_combat if own_combat else own_units
        own_center = Point2(cy_center(focus_pool))
        own_ground = [u for u in focus_pool if not u.is_flying]
        own_air = [u for u in focus_pool if u.is_flying]
        own_sieged = [
            u
            for u in focus_pool
            if u.type_id in {UnitTypeId.SIEGETANKSIEGED, UnitTypeId.LIBERATORAG, UnitTypeId.LURKERMPBURROWED}
        ]
        own_high_val = [
            u
            for u in focus_pool
            if u.type_id
            in {
                UnitTypeId.THOR,
                UnitTypeId.THORAP,
                UnitTypeId.COLOSSUS,
                UnitTypeId.CARRIER,
                UnitTypeId.SIEGETANKSIEGED,
                UnitTypeId.IMMORTAL,
            }
        ]
        en_sieged_tanks = [e for e in enemy_units if e.type_id == UnitTypeId.SIEGETANKSIEGED]
        en_bio = [e for e in enemy_units if e.type_id in {UnitTypeId.MARINE, UnitTypeId.MARAUDER, UnitTypeId.GHOST}]

        for e in enemy_units:
            et = e.type_id
            if et in ALL_STRUCTURES:
                continue
            if et == UnitTypeId.LURKERMP and self.scenario.enemy_burrow_lurkers:
                if cy_distance_to_squared(e.position, own_center) <= 169.0:
                    e(AbilityId.BURROWDOWN_LURKER)
                    continue
            if et in {UnitTypeId.LURKERMPBURROWED, UnitTypeId.SIEGETANKSIEGED}:
                continue

            # High Templar: Psi Storm + Feedback
            if et == UnitTypeId.HIGHTEMPLAR and e.energy >= 75:
                near_g = [
                    u for u in own_ground if cy_distance_to_squared(e.position, u.position) <= 110.0
                ]
                if len(near_g) >= 3:
                    e(AbilityId.PSISTORM_PSISTORM, Point2(cy_center(near_g[:5])))
                    continue

            # Disruptor: Purification Nova
            if et == UnitTypeId.DISRUPTOR:
                near_g = [
                    u for u in own_ground if cy_distance_to_squared(e.position, u.position) <= 169.0
                ]
                if len(near_g) >= 3:
                    e(AbilityId.EFFECT_PURIFICATIONNOVA, Point2(cy_center(near_g[:4])))
                    continue

            # Ravager: Corrosive Bile on sieged Tanks/Lurkers/Lib or ground clumps
            if et == UnitTypeId.RAVAGER:
                bile_pool = [
                    u for u in (own_sieged if own_sieged else own_ground)
                    if cy_distance_to_squared(e.position, u.position) <= 100.0
                ]
                if bile_pool:
                    e(AbilityId.EFFECT_CORROSIVEBILE, bile_pool[0].position)
                    continue

            # Viper: Blinding Cloud on Tanks/ground clumps, Abduct on Thors/Colossi/Carriers
            if et == UnitTypeId.VIPER:
                if e.energy >= 100 and own_sieged:
                    tgt_s = cy_closest_to(e.position, own_sieged)
                    if cy_distance_to_squared(e.position, tgt_s.position) <= 144.0:
                        e(AbilityId.BLINDINGCLOUD_BLINDINGCLOUD, tgt_s.position)
                        continue
                if e.energy >= 75 and own_high_val:
                    tgt_h = cy_closest_to(e.position, own_high_val)
                    if cy_distance_to_squared(e.position, tgt_h.position) <= 100.0:
                        e(AbilityId.EFFECT_ABDUCT, tgt_h)
                        continue
                if e.energy >= 125 and len(own_air) >= 3:
                    tgt_a = cy_closest_to(e.position, own_air)
                    if cy_distance_to_squared(e.position, tgt_a.position) <= 100.0:
                        e(AbilityId.PARASITICBOMB_PARASITICBOMB, tgt_a)
                        continue

            # Infestor: Fungal Growth on clumped bio or air
            if et == UnitTypeId.INFESTOR and e.energy >= 75:
                in_rng = [u for u in focus_pool if cy_distance_to_squared(e.position, u.position) <= 121.0]
                if len(in_rng) >= 3:
                    e(AbilityId.FUNGALGROWTH_FUNGALGROWTH, Point2(cy_center(in_rng[:5])))
                    continue

            # Blink Stalker dive onto backline Tanks / Medivacs / Colossi
            if et == UnitTypeId.STALKER and self.scenario.name == "tvp_blink_stalker_dive":
                if e.shield_percentage >= 0.75 and own_high_val:
                    tgt_b = cy_closest_to(e.position, own_high_val)
                    d2 = cy_distance_to_squared(e.position, tgt_b.position)
                    if 49.0 <= d2 <= 196.0:
                        e(AbilityId.EFFECT_BLINK_STALKER, Point2(cy_towards(e.position, tgt_b.position, 7.5)))
                        continue

            # Battlecruiser: Yamato Gun on Thors / Vikings / Ravens
            if et == UnitTypeId.BATTLECRUISER:
                hi_tgt = [
                    u
                    for u in own_combat
                    if u.type_id in {UnitTypeId.THOR, UnitTypeId.THORAP, UnitTypeId.VIKINGFIGHTER, UnitTypeId.RAVEN}
                    and cy_distance_to_squared(e.position, u.position) <= 121.0
                ]
                if hi_tgt:
                    e(AbilityId.YAMATO_YAMATOGUN, hi_tgt[0])
                    continue

            # Medivac: stay near friendly bio instead of A-moving ahead
            if et == UnitTypeId.MEDIVAC and en_bio:
                e.attack(Point2(cy_center(en_bio)))
                continue

            # TvT Tank-Viking Line discipline: keep enemy Marines guarding Tanks & Vikings fighting air
            if self.scenario.name == "tvt_tank_viking_line":
                if et == UnitTypeId.VIKINGFIGHTER and own_air:
                    e.attack(cy_closest_to(e.position, own_air))
                    continue
                if et == UnitTypeId.MARINE and en_sieged_tanks:
                    tank_c = Point2(cy_center(en_sieged_tanks))
                    if cy_distance_to_squared(e.position, tank_c) > 49.0:
                        e.attack(Point2(cy_towards(tank_c, own_center, 3.0)))
                        continue

            if e.is_idle or cy_distance_to_squared(e.position, own_center) > 225.0:
                e.attack(own_center)

    def _finalize_round(self, reason: str) -> None:
        own_alive = self._arena_own_units()
        enemy_alive = self._arena_enemy_units()
        own_rem_val = sum(_unit_val(u.type_id) for u in own_alive)
        enemy_rem_val = sum(_unit_val(u.type_id) for u in enemy_alive)
        own_lost_val = max(0, self._own_start_val - own_rem_val)
        enemy_killed_val = max(0, self._enemy_start_val - enemy_rem_val)
        trade_eff = enemy_killed_val / max(1.0, float(own_lost_val))

        own_combat_alive = [u for u in own_alive if u.type_id not in WORKER_TYPES]
        enemy_combat_alive = [
            u for u in enemy_alive if u.type_id not in ALL_STRUCTURES and u.type_id not in WORKER_TYPES
        ]
        if not enemy_combat_alive and own_combat_alive:
            outcome = "Win"
        elif not own_combat_alive and enemy_combat_alive:
            outcome = "Loss"
        elif enemy_killed_val > own_lost_val * 1.15:
            outcome = "Win"
        elif own_lost_val > enemy_killed_val * 1.15:
            outcome = "Loss"
        else:
            outcome = "Draw"

        scvs_alive = sum(1 for u in own_alive if u.type_id == UnitTypeId.SCV)
        self._scvs_lost = max(0, self._scvs_spawned - scvs_alive)
        tanks_lost = self._tanks_lost_unsieged + self._tanks_lost_sieged
        ff_pct = (100.0 * self._tank_ff_shots / self._tank_shots) if self._tank_shots > 0 else 0.0

        self.round_results.append(
            {
                "scenario": self.scenario.name,
                "own_race": self.scenario.own_race,
                "opp_race": self.scenario.opp_race,
                "round": self._round_idx + 1,
                "outcome": outcome,
                "reason": reason,
                "fight_sec": round(self.time - self._phase_start_t, 1),
                "own_start_val": self._own_start_val,
                "enemy_start_val": self._enemy_start_val,
                "own_lost_val": own_lost_val,
                "enemy_killed_val": enemy_killed_val,
                "own_rem_val": own_rem_val,
                "enemy_rem_val": enemy_rem_val,
                "trade_eff": round(trade_eff, 2),
                "tanks_spawned": self._tanks_spawned,
                "tanks_lost": tanks_lost,
                "tanks_lost_unsieged": self._tanks_lost_unsieged,
                "tanks_lost_sieged": self._tanks_lost_sieged,
                "tank_shots": self._tank_shots,
                "tank_clean_shots": self._tank_clean_shots,
                "tank_ff_shots": self._tank_ff_shots,
                "tank_ff_pct": round(ff_pct, 1),
                "tank_ff_bio_hits": self._tank_ff_bio_hits,
                "tank_ff_scv_hits": self._tank_ff_scv_hits,
                "ghost_emps": self._ghost_emps,
                "ghost_snipes": self._ghost_snipes,
                "raven_spells": self._raven_spells,
                "caster_spells": self._caster_spells,
                "thor_mode_switches": self._thor_mode_switches,
                "lib_sieged_sec": round(self._lib_sieged_sec, 1),
                "scvs_spawned": self._scvs_spawned,
                "scvs_lost": self._scvs_lost,
            }
        )

    async def on_step(self, iteration: int) -> None:
        await super().on_step(iteration)

        if self._phase == "init_upgrades":
            if self._upgrades_done < self.scenario.upgrade_tiers:
                await self.client.debug_upgrade()
                self._upgrades_done += 1
                return
            self._phase = "clear"
            self._phase_start_t = self.time
            return

        if self._phase == "clear":
            to_kill = [u.tag for u in self._arena_own_units()] + [
                u.tag for u in self._arena_enemy_units()
            ]
            if to_kill:
                await self.client.debug_kill_unit(to_kill)
            if self._round_idx >= self.total_rounds:
                self._phase = "done"
                await self.client.leave()
                return
            self._phase = "spawn"
            self._phase_start_t = self.time
            return

        if self._phase == "spawn":
            if self.time - self._phase_start_t < 1.0:
                return
            self._reset_round_metrics()
            self._own_spawn, self._enemy_spawn = self._compute_round_spawns()

            spawn_cmds: list[list[Any]] = []
            back_pos = Point2(cy_towards(self._own_spawn, self._enemy_spawn, -2.5))
            front_pos = Point2(cy_towards(self._own_spawn, self._enemy_spawn, 1.5))
            for ut, cnt in self.scenario.own_units:
                if ut in BACKLINE_UNIT_TYPES:
                    pos = back_pos
                elif ut in WORKER_TYPES:
                    pos = Point2(cy_towards(self._own_spawn, self._enemy_spawn, -1.5))
                else:
                    pos = front_pos
                spawn_cmds.append([ut, cnt, pos, 1])

            e_front = Point2(cy_towards(self._enemy_spawn, self._own_spawn, 2.5))
            e_back = Point2(cy_towards(self._enemy_spawn, self._own_spawn, -1.5))
            for ut, cnt in self.scenario.enemy_front_structures:
                spawn_cmds.append([ut, cnt, e_front, 2])
            for ut, cnt in self.scenario.enemy_units:
                pos = e_front if ut in FRONTLINE_UNIT_TYPES else e_back
                spawn_cmds.append([ut, cnt, pos, 2])

            await self.client.debug_create_unit(spawn_cmds)
            self._phase = "prep"
            self._phase_start_t = self.time
            return

        if self._phase == "prep":
            if self.time - self._phase_start_t < 0.8:
                return
            if not self._own_tags:
                for u in self.units:
                    if cy_distance_to_squared(u.position, self._arena_center) <= 784.0:
                        self._own_tags.add(u.tag)
                        if u.type_id == UnitTypeId.SIEGETANK:
                            self._tanks_spawned += 1
                            self._tank_states[u.tag] = "unsieged"
                            self._tank_prev_cd[u.tag] = 0.0
                            if self.scenario.terran_pre_siege_tanks:
                                u(AbilityId.SIEGEMODE_SIEGEMODE)
                        elif u.type_id in {UnitTypeId.THOR, UnitTypeId.THORAP}:
                            self._thor_states[u.tag] = u.type_id
                        elif u.type_id == UnitTypeId.SCV:
                            self._scvs_spawned += 1
                        elif self.scenario.own_burrow_lurkers and u.type_id == UnitTypeId.LURKERMP:
                            u(AbilityId.BURROWDOWN_LURKER)
                        elif u.type_id == UnitTypeId.CARRIER and self.scenario.grant_minerals:
                            for _ in range(4):
                                u(AbilityId.BUILD_INTERCEPTORS)
                for e in list(self.enemy_units) + list(self.enemy_structures):
                    if cy_distance_to_squared(e.position, self._arena_center) <= 784.0:
                        self._enemy_tags.add(e.tag)
                        if self.scenario.enemy_burrow_lurkers and e.type_id == UnitTypeId.LURKERMP:
                            e(AbilityId.BURROWDOWN_LURKER)
                self._own_start_val = sum(_unit_val(u.type_id) for u in self._arena_own_units())
                self._enemy_start_val = sum(_unit_val(e.type_id) for e in self._arena_enemy_units())

            # Top off caster energy (both sides -> 150.0) so HT Storm, Ghost EMP, Raven, Viper & Infestor can cast!
            if self.scenario.full_caster_energy and not self._energy_topped:
                caster_tags = [
                    u.tag for u in self._arena_own_units() if u.energy_max > 0
                ] + [
                    e.tag for e in self._arena_enemy_units() if e.energy_max > 0
                ]
                if caster_tags:
                    await self.client.debug_set_unit_value(caster_tags, 1, 150.0)
                self._energy_topped = True
                return

            # Snapshot post-top-off caster energies cleanly before fight begins
            if self._energy_topped and not self._energy_snapshotted:
                for u in self._arena_own_units():
                    if u.type_id in CASTER_UNIT_TYPES:
                        self._caster_prev_energy[u.tag] = float(u.energy)
                self._energy_snapshotted = True

            prep_wait = (
                3.2
                if (
                    self.scenario.terran_pre_siege_tanks
                    or self.scenario.enemy_burrow_lurkers
                    or self.scenario.own_burrow_lurkers
                )
                else 1.4
            )
            if self.time - self._phase_start_t >= prep_wait:
                self._prev_step_t = self.time
                self._phase = "fight"
                self._phase_start_t = self.time
            return

        if self._phase == "fight":
            own_alive = self._arena_own_units()
            enemy_alive = self._arena_enemy_units()
            self._record_live_telemetry(own_alive, enemy_alive)

            own_combat = [u for u in own_alive if u.type_id not in WORKER_TYPES]
            enemy_combat = [
                e
                for e in enemy_alive
                if e.type_id not in ALL_STRUCTURES and e.type_id not in WORKER_TYPES
            ]
            elapsed = self.time - self._phase_start_t
            if not enemy_combat:
                self._finalize_round("enemy_wiped")
                self._round_idx += 1
                self._phase = "clear"
                return
            if not own_combat:
                self._finalize_round("own_wiped")
                self._round_idx += 1
                self._phase = "clear"
                return
            if elapsed >= self.scenario.duration_sec:
                self._finalize_round("timeout")
                self._round_idx += 1
                self._phase = "clear"
                return

            # 1. Execute our REAL production race combat classes!
            self._execute_own_combat(own_combat, enemy_alive, enemy_combat, iteration)

            # 2. Micro spawned enemy army so it fights realistically
            if iteration % 2 == 0:
                self._micro_enemy_army(enemy_alive, own_alive)


# =============================================================================
# 5. PARALLEL RUNNER, BASELINE DIFF & REPORTING
# =============================================================================
async def _run_scenario_worker_async(
    slot: int,
    own_race_name: str,
    scenario_names: list[str],
    rounds: int,
    map_name: str,
    game_step: int,
    small_window: bool,
    stagger_sec: float,
) -> list[dict[str, Any]]:
    if stagger_sec > 0.0 and slot > 0:
        await asyncio.sleep(min(5.0, slot * stagger_sec))
    _install_worker_port_block(slot)
    race_mods = _mount_race_bot_package(own_race_name)

    proc_kwargs: dict[str, Any] = {}
    if small_window and platform.system() != "Linux":
        w, h = 640, 480
        proc_kwargs["resolution"] = (w, h)
        proc_kwargs["placement"] = (10 + (slot % 3) * (w + 8), 10 + ((slot // 3) % 2) * (h + 36))

    all_rows: list[dict[str, Any]] = []
    race_map = {"Zerg": Race.Zerg, "Protoss": Race.Protoss, "Terran": Race.Terran}
    own_race = race_map[own_race_name]

    async with SC2Process(**proc_kwargs) as server:
        await server.ping()
        for s_idx, s_name in enumerate(scenario_names):
            scen = ARENA_SCENARIOS[s_name]
            bot_ai = CombatArenaBot(
                scenario=scen,
                rounds=rounds,
                race_mods=race_mods,
                game_step=game_step,
                seed=1000 + slot * 97 + s_idx * 13,
            )
            bot_player = Bot(own_race, bot_ai)
            opp_player = Computer(race_map[scen.opp_race], Difficulty.VeryEasy, ai_build=AIBuild.Macro)
            client = None
            try:
                client = await sc2.main._setup_host_game(
                    server,
                    maps.get(map_name),
                    [bot_player, opp_player],
                    realtime=False,
                )
                player_id = await client.join_game(race=own_race, name=f"Stand{own_race_name}_Arena")
                max_time = int(rounds * (scen.duration_sec + 12.0) + 40.0)
                await sc2.main._play_game_ai(
                    client,
                    player_id,
                    bot_ai,
                    realtime=False,
                    game_time_limit=max_time,
                )
            except (ProtocolError, ConnectionAlreadyClosed) as exc:
                print(f"[Arena Worker {slot}] {s_name} connection ended: {exc}", file=sys.stderr)
            except Exception as exc:
                print(f"[Arena Worker {slot}] {s_name} error: {exc}", file=sys.stderr)
            finally:
                if client is not None:
                    try:
                        await client._execute(leave_game=sc_pb.RequestLeaveGame())
                    except Exception:
                        pass
            all_rows.extend(bot_ai.round_results)
    return all_rows


def _worker_entry(
    slot: int,
    own_race_name: str,
    scenario_names: list[str],
    rounds: int,
    map_name: str,
    game_step: int,
    small_window: bool,
    stagger_sec: float,
) -> list[dict[str, Any]]:
    return asyncio.run(
        _run_scenario_worker_async(
            slot, own_race_name, scenario_names, rounds, map_name, game_step, small_window, stagger_sec
        )
    )


def _discover_default_map() -> str:
    sc2_env = os.environ.get("SC2PATH")
    candidates = [
        Path(sc2_env) / "Maps" if sc2_env else None,
        Path(sc2_env) / "maps" if sc2_env else None,
        Path.home() / "StarCraftII" / "Maps",
        Path.home() / "StarCraftII" / "maps",
        Path("C:/Program Files (x86)/StarCraft II/Maps"),
    ]
    for root in candidates:
        if root and root.is_dir():
            maps_found = sorted(
                p.stem for p in root.rglob("*.SC2Map") if not p.stem.startswith("._")
            )
            if maps_found:
                aie = [m for m in maps_found if "AIE" in m]
                return aie[0] if aie else maps_found[0]
    return "AbyssalReefAIE"


def _resolve_workers(requested: int, n_tasks: int) -> int:
    if requested > 0:
        return max(1, min(requested, n_tasks))
    cpus = os.cpu_count() or 4
    auto = max(1, min(36, int(cpus * 0.85)))
    return max(1, min(auto, n_tasks))


def _load_baseline(path_str: Optional[str]) -> dict[str, dict[str, Any]]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.is_file():
        print(f"[combat_arena] Warning: baseline file not found: {p}", file=sys.stderr)
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {row["scenario"]: row for row in data.get("summary", []) if "scenario" in row}


def _write_markdown_report(
    summary_rows: list[dict[str, Any]],
    meta: dict[str, Any],
    out_md: Path,
    has_baseline: bool,
) -> None:
    diff_hdr = " Δ Trade / Δ FF% |" if has_baseline else ""
    diff_sep = " :---: |" if has_baseline else ""
    lines = [
        f"# Tier 2 Combat Micro-Arena Report ({meta['races']})",
        "",
        f"- **Map**: `{meta['map']}` | **Rounds/scenario**: `{meta['rounds']}` | "
        f"**GameStep**: `{meta['game_step']}` | **Wall**: `{meta['elapsed_sec']}s` "
        f"(`{meta['rounds_per_min']}` fights/min)",
        "",
        f"| Race | Scenario | Gate | W-L-D | Avg Trade Eff |{diff_hdr} Enemy Killed / Own Lost | Tank Lost (u/s) | Tank Shots (FF% / Bio / SCV) | Spells (EMP/Snp/Rav/All) | ThorSw / LibS |",
        f"| :---: | :--- | :---: | :---: | :---: |{diff_sep} :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary_rows:
        gate = "**PASS**" if s["gate_passed"] else f"**FAIL** ({'; '.join(s['gate_failures'])})"
        tank_col = (
            f"{s['avg_tanks_lost']:.1f} (`{s['total_tanks_lost_unsieged']}`u / `{s['total_tanks_lost_sieged']}`s)"
            if s["tanks_spawned"] > 0
            else "—"
        )
        shot_col = (
            f"{s['avg_tank_shots']:.1f} (**{s['ff_shot_pct']:.1f}%** / {s['avg_ff_bio_hits']:.1f}b / {s['avg_ff_scv_hits']:.1f}w)"
            if s["tanks_spawned"] > 0
            else "—"
        )
        sp_col = (
            f"{s['avg_emps']:.1f}/{s['avg_snipes']:.1f}/{s['avg_raven_spells']:.1f}/{s['avg_caster_spells']:.1f}"
            if (s["avg_caster_spells"] + s["avg_emps"] + s["avg_snipes"] + s["avg_raven_spells"]) > 0
            else "—"
        )
        tl_col = (
            f"{s['avg_thor_switches']:.1f} / {s['avg_lib_sieged_sec']:.0f}s"
            if (s["avg_thor_switches"] > 0 or s["avg_lib_sieged_sec"] > 0)
            else "—"
        )
        diff_col = ""
        if has_baseline:
            if s.get("delta_trade_eff") is not None:
                d_te = s["delta_trade_eff"]
                d_ff = s.get("delta_ff_pct", 0.0)
                diff_col = f" {d_te:+.2f}× / {d_ff:+.1f}% |"
            else:
                diff_col = " — |"
        lines.append(
            f"| {s['own_race'][0]}v{s['opp_race'][0]} | `{s['scenario']}` | {gate} | "
            f"**{s['wins']}-{s['losses']}-{s['draws']}** | **{s['avg_trade_eff']:.2f}×** |{diff_col} "
            f"{s['avg_enemy_killed']:.0f} / {s['avg_own_lost']:.0f} | "
            f"{tank_col} | {shot_col} | {sp_col} | {tl_col} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_races(race_arg: str) -> list[str]:
    norm = race_arg.strip().lower()
    if norm == "all":
        return ["Terran", "Protoss", "Zerg"]
    alias = {"t": "Terran", "terran": "Terran", "p": "Protoss", "protoss": "Protoss", "z": "Zerg", "zerg": "Zerg"}
    out: list[str] = []
    for tok in norm.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in alias:
            raise SystemExit(f"Unknown race '{tok}'. Use Terran, Protoss, Zerg, or all.")
        if alias[tok] not in out:
            out.append(alias[tok])
    return out or ["Terran"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 2 Instant Mid/Late Multi-Race Combat Micro-Arena")
    parser.add_argument(
        "--race",
        default="Terran",
        help="Race(s) to test: Terran (default), Protoss, Zerg, comma-separated, or 'all'.",
    )
    parser.add_argument(
        "--scenarios",
        default="all",
        help="Comma-separated scenario names or 'all' (for selected --race). Use --list to view all.",
    )
    parser.add_argument("--rounds", type=int, default=3, help="Fights per scenario (default: 3).")
    parser.add_argument("--workers", type=int, default=0, help="Parallel SC2 workers (0=auto, default: 0).")
    parser.add_argument("--map", default=None, help="SC2 map name (auto-discovers if omitted).")
    parser.add_argument("--game-step", type=int, default=4, help="Game step (default: 4 for crisp micro).")
    parser.add_argument("--small-window", action="store_true", help="Tiled 640x480 on Windows.")
    parser.add_argument("--out", default="reports/combat_arena_results.json", help="Output JSON path.")
    parser.add_argument("--baseline", default=None, help="Prior combat_arena JSON for A/B delta comparison.")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 if any scenario fails its gate or drops >0.20x TradeEff vs --baseline.",
    )
    parser.add_argument("--list", action="store_true", help="List available scenarios and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without launching SC2.")
    args = parser.parse_args()

    races = _parse_races(args.race)

    if args.list:
        for r in races:
            print(f"\n[{r}]")
            for k, sc in ARENA_SCENARIOS.items():
                if sc.own_race == r:
                    print(f"  {k:<32s} ({sc.own_race[0]}v{sc.opp_race[0]}) - {sc.description}")
        return

    if args.scenarios.strip().lower() == "all":
        selected = [k for k, sc in ARENA_SCENARIOS.items() if sc.own_race in races]
    else:
        selected = [s.strip() for s in args.scenarios.split(",") if s.strip()]
        bad = [s for s in selected if s not in ARENA_SCENARIOS]
        if bad:
            raise SystemExit(f"Unknown scenarios: {bad}. Run --race all --list to see all.")
        # Auto-include races referenced by explicit --scenarios
        races = list(dict.fromkeys(ARENA_SCENARIOS[s].own_race for s in selected))

    map_name = args.map or _discover_default_map()
    n_workers = _resolve_workers(args.workers, len(selected))

    # Build strictly single-race worker buckets so sys.modules["bot.*"] NEVER collides!
    by_race: dict[str, list[str]] = defaultdict(list)
    for s in selected:
        by_race[ARENA_SCENARIOS[s].own_race].append(s)

    worker_jobs: list[tuple[str, list[str]]] = []
    race_list = list(by_race.keys())
    # Distribute worker slots proportionally across races (at least 1 worker per race)
    total_scens = len(selected)
    remaining_slots = max(len(race_list), n_workers)
    for idx_r, r_name in enumerate(race_list):
        scens_r = by_race[r_name]
        if idx_r == len(race_list) - 1:
            slots_r = max(1, min(len(scens_r), remaining_slots))
        else:
            share = max(1, round(n_workers * (len(scens_r) / max(1, total_scens))))
            slots_r = max(1, min(len(scens_r), share, remaining_slots - (len(race_list) - 1 - idx_r)))
        remaining_slots -= slots_r
        base, rem = divmod(len(scens_r), slots_r)
        pos = 0
        for b_i in range(slots_r):
            sz = base + (1 if b_i < rem else 0)
            if sz > 0:
                worker_jobs.append((r_name, scens_r[pos : pos + sz]))
                pos += sz

    actual_workers = len(worker_jobs)

    if args.dry_run:
        print(
            f"[DRY-RUN] races={','.join(races)} | {len(selected)} scenario(s) x {args.rounds} round(s) = "
            f"{len(selected) * args.rounds} fights across {actual_workers} worker(s) on {map_name} (step={args.game_step})"
        )
        for slot, (r_name, scens_r) in enumerate(worker_jobs):
            print(f"  worker-{slot} [{r_name}]: {scens_r}")
        return

    baseline_map = _load_baseline(args.baseline)
    stagger = 0.2 if actual_workers >= 4 else 0.0

    t0 = time.time()
    print(
        f"[combat_arena] races={','.join(races)} | {len(selected)} scenario(s) x {args.rounds} rounds "
        f"({len(selected) * args.rounds} fights) across {actual_workers} worker(s) on {map_name} (step={args.game_step})..."
    )

    all_rows: list[dict[str, Any]] = []
    if actual_workers == 1 and len(race_list) == 1:
        r_name, scens_r = worker_jobs[0]
        all_rows = _worker_entry(0, r_name, scens_r, args.rounds, map_name, args.game_step, args.small_window, 0.0)
    else:
        max_pool = min(actual_workers, max(1, args.workers) if args.workers > 0 else actual_workers)
        with ProcessPoolExecutor(max_workers=max_pool) as pool:
            futs = [
                pool.submit(
                    _worker_entry,
                    slot,
                    r_name,
                    scens_r,
                    args.rounds,
                    map_name,
                    args.game_step,
                    args.small_window,
                    stagger,
                )
                for slot, (r_name, scens_r) in enumerate(worker_jobs)
            ]
            for fut in as_completed(futs):
                all_rows.extend(fut.result())

    elapsed = round(time.time() - t0, 1)
    rpm = round(len(all_rows) / max(elapsed / 60.0, 1e-3), 1)

    by_scen: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_scen[r["scenario"]].append(r)

    summary_rows: list[dict[str, Any]] = []
    any_regression = False
    print(f"\n{'=' * 132}")
    print(f" TIER 2 COMBAT MICRO-ARENA RESULTS ({','.join(races)}) | {len(all_rows)} fights in {elapsed}s ({rpm} fights/min)")
    print(f"{'=' * 132}")
    hdr_diff = f" {'dTrade':>7}" if baseline_map else ""
    print(
        f" {'MU':<4} {'Scenario':<30} {'Gate':<5} {'W-L-D':<7} {'Trade':>6}{hdr_diff} {'Killed':>7} {'Lost':>6} "
        f"{'TnkLst(u/s)':>12} {'Shots(FF%)':>12} {'Spells':>11} {'ThSw/Lib':>9}"
    )
    for s_name in selected:
        rows = by_scen.get(s_name, [])
        if not rows:
            continue
        scen = ARENA_SCENARIOS[s_name]
        n = len(rows)
        wins = sum(1 for r in rows if r["outcome"] == "Win")
        losses = sum(1 for r in rows if r["outcome"] == "Loss")
        draws = n - wins - losses
        avg_te = sum(r["trade_eff"] for r in rows) / n
        avg_ek = sum(r["enemy_killed_val"] for r in rows) / n
        avg_ol = sum(r["own_lost_val"] for r in rows) / n
        t_sp = rows[0]["tanks_spawned"]
        tot_tu = sum(r["tanks_lost_unsieged"] for r in rows)
        tot_ts = sum(r["tanks_lost_sieged"] for r in rows)
        avg_tl = (tot_tu + tot_ts) / n
        tot_shots = sum(r["tank_shots"] for r in rows)
        tot_ff = sum(r["tank_ff_shots"] for r in rows)
        ff_pct = (100.0 * tot_ff / tot_shots) if tot_shots > 0 else 0.0
        avg_shots = tot_shots / n
        avg_ff_bio = sum(r["tank_ff_bio_hits"] for r in rows) / n
        avg_ff_scv = sum(r["tank_ff_scv_hits"] for r in rows) / n
        avg_emp = sum(r["ghost_emps"] for r in rows) / n
        avg_snp = sum(r["ghost_snipes"] for r in rows) / n
        avg_rav = sum(r.get("raven_spells", 0) for r in rows) / n
        avg_csp = sum(r.get("caster_spells", 0) for r in rows) / n
        avg_thsw = sum(r.get("thor_mode_switches", 0) for r in rows) / n
        avg_libs = sum(r.get("lib_sieged_sec", 0.0) for r in rows) / n
        scv_sp = rows[0]["scvs_spawned"]
        avg_scv_lost = sum(r["scvs_lost"] for r in rows) / n

        gate_failures: list[str] = []
        if scen.min_trade_eff > 0 and avg_te < scen.min_trade_eff:
            gate_failures.append(f"trade {avg_te:.2f}<{scen.min_trade_eff:.2f}")
        if t_sp > 0 and tot_shots > 0 and ff_pct > scen.max_ff_pct:
            gate_failures.append(f"FF {ff_pct:.1f}%>{scen.max_ff_pct:.0f}%")

        delta_te: Optional[float] = None
        delta_ff: Optional[float] = None
        if s_name in baseline_map:
            b = baseline_map[s_name]
            delta_te = round(avg_te - float(b.get("avg_trade_eff", 0.0)), 2)
            delta_ff = round(ff_pct - float(b.get("ff_shot_pct", 0.0)), 1)
            if delta_te < -0.20:
                gate_failures.append(f"dTrade {delta_te:+.2f}x")

        gate_passed = len(gate_failures) == 0
        if not gate_passed:
            any_regression = True

        summary_rows.append(
            {
                "scenario": s_name,
                "own_race": scen.own_race,
                "opp_race": scen.opp_race,
                "rounds": n,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "gate_passed": gate_passed,
                "gate_failures": gate_failures,
                "avg_trade_eff": round(avg_te, 2),
                "delta_trade_eff": delta_te,
                "delta_ff_pct": delta_ff,
                "avg_enemy_killed": round(avg_ek, 1),
                "avg_own_lost": round(avg_ol, 1),
                "tanks_spawned": t_sp,
                "avg_tanks_lost": round(avg_tl, 2),
                "total_tanks_lost_unsieged": tot_tu,
                "total_tanks_lost_sieged": tot_ts,
                "avg_tank_shots": round(avg_shots, 1),
                "ff_shot_pct": round(ff_pct, 1),
                "avg_ff_bio_hits": round(avg_ff_bio, 1),
                "avg_ff_scv_hits": round(avg_ff_scv, 1),
                "avg_emps": round(avg_emp, 1),
                "avg_snipes": round(avg_snp, 1),
                "avg_raven_spells": round(avg_rav, 1),
                "avg_caster_spells": round(avg_csp, 1),
                "avg_thor_switches": round(avg_thsw, 1),
                "avg_lib_sieged_sec": round(avg_libs, 1),
                "scvs_spawned": scv_sp,
                "avg_scvs_lost": round(avg_scv_lost, 1),
            }
        )
        mu_s = f"{scen.own_race[0]}v{scen.opp_race[0]}"
        gate_s = "PASS" if gate_passed else "FAIL"
        wld_s = f"{wins}-{losses}-{draws}"
        tnk_s = f"{avg_tl:.1f}({tot_tu}/{tot_ts})" if t_sp > 0 else "-"
        sht_s = f"{avg_shots:.1f}({ff_pct:.0f}%)" if t_sp > 0 else "-"
        sp_s = f"{avg_emp:.0f}/{avg_snp:.0f}/{avg_rav:.0f}/{avg_csp:.0f}" if (avg_csp + avg_emp + avg_snp) > 0 else "-"
        tl_s = f"{avg_thsw:.0f}/{avg_libs:.0f}s" if (avg_thsw > 0 or avg_libs > 0) else "-"
        diff_s = f" {delta_te:+6.2f}x" if (baseline_map and delta_te is not None) else ("       -" if baseline_map else "")
        print(
            f" {mu_s:<4} {s_name:<30} {gate_s:<5} {wld_s:<7} {avg_te:>5.2f}x{diff_s} {avg_ek:>7.0f} {avg_ol:>6.0f} "
            f"{tnk_s:>12} {sht_s:>12} {sp_s:>11} {tl_s:>9}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "races": ",".join(races),
        "map": map_name,
        "rounds": args.rounds,
        "game_step": args.game_step,
        "elapsed_sec": elapsed,
        "rounds_per_min": rpm,
        "baseline": args.baseline,
    }
    payload = {"meta": meta, "summary": summary_rows, "rounds": all_rows}
    tmp_json = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_json, out_path)
    md_path = out_path.with_suffix(".md")
    _write_markdown_report(summary_rows, meta, md_path, has_baseline=bool(baseline_map))
    print(f"\n[Saved] JSON -> {out_path}")
    print(f"[Saved] MD   -> {md_path}")

    if args.fail_on_regression and any_regression:
        print("[combat_arena] Regression gate failed (--fail-on-regression).", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
