"""
bot/what/bot/openings/macro_ling_hydra.py
Atlas-inspired 3-Hatch Zerg macro-adaptive opening:
  - 0:14 Extractor trick -> 0:41 Natural -> 1:06 Pool -> 1:36 3rd Hatchery
  - Gas pull after 100 gas for Metabolic Boost to supercharge early droning & Queens
  - Multi-Queen inject/creep/defense engine + 75-80 drone / 6-9 base macro scaling
  - Safety Roach/Spine anti-rush adaptation (fixes Atlas's vulnerability to 1-base Roaches)
  - Matchup-adaptive tech: Ling/Bane/Hydra (+Infestor/Corruptor) vs T,
    Ling/Hydra (+Corruptor/Bane) vs P, Ling/Roach or Ling/Muta vs Z
  - Built-in multi-prong Speedling runbys targeting exposed enemy expansions
"""
from __future__ import annotations

from enum import Enum

import numpy as np
from ares import AresBot
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    AMove,
    KeepUnitSafe,
    PathUnitToTarget,
    ShootTargetInRange,
    StutterUnitBack,
)
from ares.behaviors.macro import (
    AutoSupply,
    BuildStructure,
    BuildWorkers,
    ExpansionController,
    GasBuildingController,
    MacroPlan,
    SpawnController,
    TechUp,
    UpgradeController,
)
from ares.cache import property_cache_once_per_frame
from ares.consts import ALL_STRUCTURES, ID, TARGET, UnitRole, UnitTreeQueryType
from ares.managers.squad_manager import UnitSquad
from cython_extensions import (
    cy_center,
    cy_closest_to,
    cy_distance_to_squared,
    cy_structure_pending_ares,
    cy_towards,
    cy_unit_pending,
)
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.baneling_combat import BanelingCombat
from bot.combat.base_combat import BaseCombat
from bot.combat.infestor_combat import InfestorCombat
from bot.combat.overlord_creep_spotters import OverlordCreepSpotters
from bot.combat.speedling_combat import SpeedlingCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES, TOWNHALL_TYPES
from bot.openings.opening_base import OpeningBase

HEAVY_AIR_UNITS: set[UnitTypeId] = {
    UnitTypeId.CARRIER,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.TEMPEST,
    UnitTypeId.BROODLORD,
    UnitTypeId.MOTHERSHIP,
    UnitTypeId.COLOSSUS,
}

AIR_COMBAT_ENEMIES: set[UnitTypeId] = {
    UnitTypeId.VOIDRAY,
    UnitTypeId.ORACLE,
    UnitTypeId.BANSHEE,
    UnitTypeId.MUTALISK,
    UnitTypeId.LIBERATOR,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.PHOENIX,
}

ZERG_AA_UNITS: set[UnitTypeId] = {
    UnitTypeId.HYDRALISK,
    UnitTypeId.CORRUPTOR,
}

LIGHT_SWARM_ENEMIES: set[UnitTypeId] = {
    UnitTypeId.MARINE,
    UnitTypeId.ZEALOT,
    UnitTypeId.ADEPT,
    UnitTypeId.ZERGLING,
    UnitTypeId.HYDRALISK,
}

ENEMY_WORKER_TYPES: set[UnitTypeId] = {
    UnitTypeId.SCV,
    UnitTypeId.PROBE,
    UnitTypeId.DRONE,
}


class MacroAggroState(str, Enum):
    Defensive = "Defensive"
    Pressuring = "Pressuring"


class MacroLingHydra(OpeningBase):
    _speedling_combat: BaseCombat
    _baneling_combat: BaseCombat
    _infestor_combat: BaseCombat
    _overlord_spotters: BaseCombat

    def __init__(self) -> None:
        super().__init__()
        self._aggro_state: MacroAggroState = MacroAggroState.Defensive
        self._squad_engaging: dict[str, bool] = {}
        self._runby_target_idx: int = 0
        self._last_runby_rotate: float = 0.0
        self._last_ling_scout_time: float = 0.0
        self._ling_scout_tag: int = 0
        self._bane_bldg_atk_off: set[int] = set()
        self._last_spore_time: float = -60.0
        self._last_infestor_time: float = -60.0
        self._last_viper_time: float = -60.0
        self._last_queen_time: float = -60.0
        self._expand_save_start: float = -1.0
        self._expand_save_cd_until: float = -1.0
        self._hive_tech_save_start: float = -1.0
        self._hive_tech_save_cd_until: float = -1.0
        self._detected_enemy_race: Race | None = None
        self._burrow_blocker_map: dict[int, Point2] = {}
        self._last_burrow_assign: float = 0.0
        self._queen_save_start: float = -1.0
        self._queen_save_cd_until: float = -1.0
        self._zvz_banes_morphed_early: int = 0
        self._ultra_save_start: float = -1.0
        self._ultra_save_cd_until: float = -1.0
        self._corruptor_spraying: set[int] = set()
        self._corruptor_spray_cd: dict[int, float] = {}
        self._ravager_bile_cd: dict[int, float] = {}
        self._viper_abducted_until: dict[int, float] = {}
        self._viper_cloud_until: list[tuple[Point2, float]] = []
        self._viper_pbomb_until: dict[int, float] = {}
        self._bunker_pull_drones: set[int] = set()
        self._burrow_handled_tags: set[int] = set()
        self._burrow_bane_mines: dict[int, Point2] = {}
        self._last_bane_mine_assign: float = 0.0
        self._burrow_infestor_flank_tag: int = 0
        self._burrow_infestor_popup_until: float = 0.0
        self._burrow_enter_time: dict[int, float] = {}
        self._burrow_reenter_cd: dict[int, float] = {}
        self._burrow_runby_tags: set[int] = set()
        self._burrow_blocker_flee_until: dict[int, float] = {}
        self._burrow_blocker_reclaim_spots: dict[Point2, float] = {}
        self._burrow_blocker_spot_cd: dict[Point2, float] = {}
        self._bunker_rush_latched_until: float = -1.0
        self._pre_burrow_blockers: dict[int, Point2] = {}
        self._pre_burrow_flee_until: dict[int, float] = {}
        self._last_pre_burrow_assign: float = 0.0
        self._morphing_this_frame: set[int] = set()
        self._early_drone_scout_tag: int = 0
        self._early_drone_scout_done: bool = False
        self._early_drone_scout_waypoints: list[Point2] = []
        self._early_scout_confirmed_2base: bool = False

    @property
    def _enemy_race(self) -> Race:
        """Resolve true enemy race live when opponent started as Race.Random."""
        raw_race = getattr(self.ai, "enemy_race", Race.Random)
        if raw_race in {Race.Terran, Race.Protoss, Race.Zerg}:
            return raw_race
        cached = getattr(self, "_detected_enemy_race", None)
        if cached is not None:
            return cached
        known = {Race.Terran, Race.Protoss, Race.Zerg}
        for u in self.ai.enemy_units:
            r = getattr(u, "race", None)
            if r in known:
                self._detected_enemy_race = r
                return r
        for s in self.ai.enemy_structures:
            r = getattr(s, "race", None)
            if r in known:
                self._detected_enemy_race = r
                return r
        return raw_race

    @property
    def workers_per_gas(self) -> int:
        """Atlas-style gas pull: pull off gas once Ling Speed (100 gas) is paid
        until ~3:45 or 38 workers, unless we need gas to hold a Roach/early rush."""
        if not hasattr(self, "ai"):
            return 3
        # Prevent floating gas while mineral-starved (keeps minerals flowing for Drones/Army/Expands!)
        if self.ai.time < 300.0 and self.ai.vespene >= 160 and self.ai.minerals < 180:
            return 0 if (self._enemy_race == Race.Zerg and self.ai.vespene >= 200) else 1
        if self.ai.vespene >= 320 and self.ai.minerals < 200:
            return 1
        # Keep gas running if enemy Zerg is doing a fast Roach push, proxy Bunker rush, or any enemy air threat is spotted
        if self._enemy_has_roaches_early or self._enemy_air_active or self._enemy_bunker_rush:
            return 3
        # During an early ZvZ 12-Pool crisis, pull off gas once 100g is banked (or pre-LingSpeed emergency)
        # so every Drone mines minerals for Zerglings + Spine!
        if (
            self._enemy_race == Race.Zerg
            and self.ai.time < 165.0
            and self.ai.vespene >= 100
            and self.ai.workers.amount < 20
        ):
            return 0
        ling_speed_started = (
            UpgradeId.ZERGLINGMOVEMENTSPEED in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.ZERGLINGMOVEMENTSPEED) > 0
        )
        # Early ZvZ gas discipline (mirrors Atlas): once Ling Speed + BanelingNest gas (100g+ banked)
        # is secured, pull ALL 3 Drones off gas onto minerals until 4:05 or 36w to match Speedling counts!
        if self._enemy_race == Race.Zerg and self.ai.time < 245.0 and self.ai.supply_workers < 36:
            own_structs = self.ai.mediator.get_own_structures_dict
            bane_started = bool(
                own_structs[UnitTypeId.BANELINGNEST]
                or cy_structure_pending_ares(self.ai, UnitTypeId.BANELINGNEST)
            )
            if ling_speed_started and (
                (bane_started and self.ai.vespene >= 100) or self.ai.vespene >= 150
            ):
                return 0
            return 3
        if self.ai.time >= 195.0 or self.ai.supply_workers >= 36:
            return 3
        # Only pull off gas AFTER Ling Speed is actually started (never before!)
        if ling_speed_started:
            return 0
        return 3

    @property
    def _proxy_bunkers(self) -> list[Unit]:
        """Enemy Bunkers (live or remembered) built within 48 tiles of our Main during the first 7 minutes."""
        t = getattr(self.ai, "time", 0.0)
        if t >= 420.0:
            return []
        bunkers = [
            s
            for s in self.ai.enemy_structures
            if s.type_id == UnitTypeId.BUNKER
            and cy_distance_to_squared(s.position, self.ai.start_location) <= 2304.0
        ]
        if bunkers and t < 300.0:
            self._bunker_rush_latched_until = max(
                getattr(self, "_bunker_rush_latched_until", -1.0), t + 90.0
            )
        return bunkers

    @property
    def _enemy_proxy_marauder(self) -> bool:
        """True pre-4:30 when Terran fields early Marauders or a proxy Barracks Tech Lab (0 Bunkers),
        so we cut Drones briefly, build up to 2 Spines, and make 100% Speedlings (0 Armored Roaches!)."""
        t = getattr(self.ai, "time", 0.0)
        if self._enemy_race != Race.Terran or t >= 270.0 or self._proxy_bunkers:
            return False
        if any(u.type_id == UnitTypeId.MARAUDER for u in self.ai.enemy_units):
            return True
        if t < 220.0 and any(
            s.type_id == UnitTypeId.BARRACKSTECHLAB
            and cy_distance_to_squared(s.position, self.ai.start_location) <= 3025.0
            for s in self.ai.enemy_structures
        ):
            return True
        return False

    @property
    def _enemy_bunker_rush(self) -> bool:
        if self._proxy_bunkers:
            return True
        t = getattr(self.ai, "time", 0.0)
        # Never misclassify ProxyMarauder (Marauders or Barracks Tech Lab, 0 Bunkers) as BunkerRush:
        # Armored Roaches melt to Concussive-Shell Marauders, while Speedlings + Queens shred them!
        is_proxy_marauder = any(
            u.type_id == UnitTypeId.MARAUDER for u in self.ai.enemy_units
        ) or any(
            s.type_id == UnitTypeId.BARRACKSTECHLAB
            for s in self.ai.enemy_structures
        )
        if is_proxy_marauder:
            return False
        if t < 240.0:
            proxy_rax = any(
                s.type_id == UnitTypeId.BARRACKS
                and cy_distance_to_squared(s.position, self.ai.start_location) <= 2304.0
                for s in self.ai.enemy_structures
            )
            if proxy_rax:
                self._bunker_rush_latched_until = max(
                    getattr(self, "_bunker_rush_latched_until", -1.0), t + 110.0
                )
                return True
        return t < 300.0 and t < getattr(self, "_bunker_rush_latched_until", -1.0)

    @property
    def _enemy_has_roaches_early(self) -> bool:
        if self._enemy_race != Race.Zerg or self.ai.time > 360.0:
            return False
        if any(
            u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER}
            for u in self.ai.enemy_units
        ):
            return True
        if any(
            s.type_id == UnitTypeId.ROACHWARREN for s in self.ai.enemy_structures
        ):
            return True
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            if en_army[UnitTypeId.ROACH] or en_army[UnitTypeId.RAVAGER]:
                return True
        except Exception:
            pass
        return False

    @property
    def _enemy_air_active(self) -> bool:
        """True as soon as any enemy combat air unit or early air tech is detected."""
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        if enemy_state is not None and (
            enemy_state.combat_air_supply >= 3.0 or enemy_state.air_tech_spotted
        ):
            return True
        if any(u.type_id in AIR_COMBAT_ENEMIES for u in self.ai.enemy_units):
            return True
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            if any(en_army[ut] for ut in AIR_COMBAT_ENEMIES):
                return True
        except Exception:
            pass
        return False

    @property
    def _enemy_mostly_air(self) -> bool:
        """True when enemy threat is predominantly flying (e.g. Proxy Void Rays / Cloak Banshees)
        so we must NOT burn minerals on ground-only Zerglings at the expense of Queens & Lair."""
        if not self._enemy_air_active:
            return False
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        if enemy_state is not None and enemy_state.air_supply_frac >= 0.45:
            return True
        if (
            self.ai.mediator.get_main_air_threats_near_townhall
            and not self.ai.mediator.get_main_ground_threats_near_townhall
        ):
            return True
        return False

    @property
    def _enemy_has_anti_air_zerg(self) -> bool:
        """True in ZvZ when enemy Zerg has Hydralisks, Corruptors, Hydra Den, or Spore spam
        (so we stop building Mutalisks and transition cleanly to Hydra/Ultra!)."""
        if self._enemy_race != Race.Zerg:
            return False
        if any(u.type_id in ZERG_AA_UNITS for u in self.ai.enemy_units):
            return True
        spore_cnt = 0
        for s in self.ai.enemy_structures:
            if s.type_id == UnitTypeId.HYDRALISKDEN:
                return True
            if s.type_id == UnitTypeId.SPORECRAWLER:
                spore_cnt += 1
        if spore_cnt >= 3:
            return True
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            if en_army[UnitTypeId.HYDRALISK] or en_army[UnitTypeId.CORRUPTOR]:
                return True
        except Exception:
            pass
        return False

    @property
    def _enemy_heavy_air(self) -> bool:
        """True for capital air / Colossi (Carriers, BCs, Tempests, Brood Lords, Colossi)
        where Spire + Corruptors are needed — NOT Void Rays or Banshees (Queens + Hydras counter!)."""
        heavy_count = sum(
            1 for u in self.ai.enemy_units if u.type_id in HEAVY_AIR_UNITS
        )
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            heavy_count = max(
                heavy_count,
                sum(len(en_army[ut]) for ut in HEAVY_AIR_UNITS),
            )
        except Exception:
            pass
        if heavy_count >= 1:
            return True
        lib_types = {UnitTypeId.LIBERATOR, UnitTypeId.LIBERATORAG}
        lib_count = sum(1 for u in self.ai.enemy_units if u.type_id in lib_types)
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            lib_count = max(
                lib_count,
                sum(len(en_army[ut]) for ut in lib_types),
            )
        except Exception:
            pass
        if lib_count >= 2:
            return True
        if any(
            s.type_id
            in {
                UnitTypeId.FLEETBEACON,
                UnitTypeId.FUSIONCORE,
                UnitTypeId.ROBOTICSBAY,
            }
            for s in self.ai.enemy_structures
        ):
            return True
        # Late-midgame multi-Stargate Skytoss (2+ Stargates after 5:30) -> start Spire before Carriers hatch
        if self.ai.time >= 330.0:
            sg_cnt = sum(
                1
                for s in self.ai.enemy_structures
                if s.type_id == UnitTypeId.STARGATE
            )
            if sg_cnt >= 2:
                return True
        return False

    @property
    def _enemy_capital_air(self) -> bool:
        """True ONLY for true capital air (Carriers, BCs, Tempests, Motherships, Brood Lords,
        Fleet Beacon, Fusion Core, or 2+ Stargates post-5:30) — NOT Liberators or Colossi!
        Used to switch SpawnController into 35-40% Corruptors without spamming 40 Corruptors into ZvT Marines."""
        cap_types = {
            UnitTypeId.CARRIER,
            UnitTypeId.BATTLECRUISER,
            UnitTypeId.TEMPEST,
            UnitTypeId.MOTHERSHIP,
            UnitTypeId.BROODLORD,
        }
        cap_cnt = sum(1 for u in self.ai.enemy_units if u.type_id in cap_types)
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            cap_cnt = max(cap_cnt, sum(len(en_army[ut]) for ut in cap_types))
        except Exception:
            pass
        if cap_cnt >= 1:
            return True
        if any(
            s.type_id in {UnitTypeId.FLEETBEACON, UnitTypeId.FUSIONCORE}
            for s in self.ai.enemy_structures
        ):
            return True
        if getattr(self.ai, "time", 0.0) >= 330.0:
            if (
                sum(
                    1
                    for s in self.ai.enemy_structures
                    if s.type_id == UnitTypeId.STARGATE
                )
                >= 2
            ):
                return True
        return False

    @property
    def _enemy_heavy_immortals(self) -> bool:
        """True in ZvP when Protoss fields >= 3 Immortals (which hard-counter Ultralisks),
        so we keep Hive gas on 10-range Lurkers + Vipers + Corruptors instead!"""
        if self._enemy_race != Race.Protoss:
            return False
        imm_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.IMMORTAL
        )
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            imm_cnt = max(imm_cnt, len(en_army[UnitTypeId.IMMORTAL]))
        except Exception:
            pass
        return imm_cnt >= 3

    @property
    def _enemy_has_banelings_or_hellions(self) -> bool:
        """True when enemy has real anti-Zergling splash (Banelings, or >=2 Hellions/Hellbats —
        never trigger on a single scouting Hellion from 2-base macro Terran!)."""
        if any(u.type_id == UnitTypeId.BANELING for u in self.ai.enemy_units):
            return True
        if any(s.type_id == UnitTypeId.BANELINGNEST for s in self.ai.enemy_structures):
            return True
        hellion_types = {UnitTypeId.HELLION, UnitTypeId.HELLIONTANK}
        hel_cnt = sum(1 for u in self.ai.enemy_units if u.type_id in hellion_types)
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            if en_army[UnitTypeId.BANELING]:
                return True
            hel_cnt = max(hel_cnt, sum(len(en_army[ut]) for ut in hellion_types))
        except Exception:
            pass
        return hel_cnt >= 2

    @property
    def _enemy_light_heavy(self) -> bool:
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        if enemy_state is not None and enemy_state.light_swarm_frac >= 0.40:
            return True
        light_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id in LIGHT_SWARM_ENEMIES
        )
        return light_cnt >= 6

    @property
    def _under_early_pressure(self) -> bool:
        ground_threats = self.ai.mediator.get_main_ground_threats_near_townhall
        if ground_threats:
            # Ignore a lone scouting SCV/Probe/Drone wandering near our base
            if not (
                len(ground_threats) == 1
                and ground_threats[0].type_id in ENEMY_WORKER_TYPES
            ):
                return True
        if self.ai.mediator.get_main_air_threats_near_townhall:
            return True
        if self.ai.time < 250.0 and self.ai.mediator.get_did_enemy_rush:
            return True
        return False

    @property
    def _should_pause_droning(self) -> bool:
        # Never stay stuck at 18-29 workers against Reaper/Banshee/1-base Terran!
        ground_threats = self.ai.mediator.get_main_ground_threats_near_townhall
        home_ground_sup = sum(
            max(0.5, float(self.ai.calculate_supply_cost(u.type_id)))
            for u in ground_threats
            if u.type_id not in ENEMY_WORKER_TYPES
        )
        air_threats = self.ai.mediator.get_main_air_threats_near_townhall
        home_air_sup = sum(
            max(1.0, float(self.ai.calculate_supply_cost(u.type_id)))
            for u in air_threats
        )
        real_ground_attack = home_ground_sup >= 1.0 or len(ground_threats) >= 2
        active_home_attack = real_ground_attack or bool(air_threats)

        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        enemy_sup = (
            enemy_state.total_combat_supply
            if enemy_state is not None
            else self.supply_enemy
        )

        # ZvT-specific macro discipline:
        # 2 Reapers (2 sup) or 1 Cloak Banshee (3 sup) MUST NOT freeze droning at 18-29 workers!
        # Keep droning smoothly to 45-66 workers while Queens/Spores/6 safety Lings/Hydras defend,
        # EXCEPT cut Drones cleanly (Colab 20-30s react_cut_workers winner) vs ProxyMarauder / BunkerRush / heavy ground rush!
        if self._enemy_race == Race.Terran:
            if (
                (self._enemy_proxy_marauder or self._enemy_bunker_rush)
                and self.ai.supply_workers >= 16
                and self.ai.supply_army < min(28.0, max(16.0, enemy_sup * 2.4 + 6.0))
            ):
                return True
            if home_ground_sup >= 3.0:
                min_def_army = min(30.0, max(12.0, home_ground_sup * 2.5 + 6.0))
                if self.ai.supply_army < min_def_army:
                    return True
            if (
                self.ai.time < 270.0
                and self.ai.supply_workers >= 18
                and enemy_sup >= 6.0
                and not self._early_scout_confirmed_2base
                and any(
                    not e.is_flying
                    and not e.is_memory
                    and e.type_id not in ENEMY_WORKER_TYPES
                    and cy_distance_to_squared(e.position, self.ai.start_location) <= 2500.0
                    for e in self.ai.enemy_units
                )
                and self.ai.supply_army < min(26.0, max(14.0, enemy_sup * 2.2 + 4.0))
            ):
                return True
            if home_air_sup >= 3.0:
                own_structs = self.ai.mediator.get_own_structures_dict
                own_army = self.ai.mediator.get_own_army_dict
                has_hydra_den = any(
                    s.is_ready for s in own_structs[UnitTypeId.HYDRALISKDEN]
                )
                aa_count = len(own_army[UnitTypeId.QUEEN]) + len(
                    own_army[UnitTypeId.HYDRALISK]
                )
                # Only pause droning for air if we can actually train Hydralisks (don't spam ground Lings!)
                if has_hydra_den and aa_count < max(4, int(home_air_sup) + 2):
                    return True
            if self.ai.supply_workers < 24:
                return False
            if self.ai.supply_workers < 38:
                return enemy_sup >= 10.0 and self.ai.supply_army < enemy_sup * 0.70
            if self.ai.supply_workers < 66:
                return enemy_sup >= 14.0 and self.ai.supply_army < enemy_sup * 0.90
            return enemy_sup > 4.0 and self.ai.supply_army < enemy_sup * 1.15 + 4.0

        if self._enemy_race == Race.Zerg:
            # Serral ZvZ macro discipline: hold at 28 Drones pre-4:30 vs enemy Speedling floods
            # (matches Atlas's 28w timing instead of over-droning to 34w into 40 Lings!),
            # defend active home attacks, otherwise drone smoothly to 66!
            if active_home_attack:
                home_threat_sup = home_ground_sup + home_air_sup
                min_def_army = min(28.0, max(10.0, home_threat_sup * 2.2 + 4.0))
                if self.ai.supply_army < min_def_army:
                    return True
            if self.ai.time < 270.0 and self.ai.supply_workers >= 32 and self.ai.supply_army < 26:
                return True
            if self.ai.time < 275.0 and self.ai.supply_workers >= 28 and self.ai.supply_army < 24:
                enemy_lings_early = sum(
                    1 for e in self.ai.enemy_units if e.type_id == UnitTypeId.ZERGLING
                )
                try:
                    enemy_lings_early = max(
                        enemy_lings_early,
                        len(self.ai.mediator.get_enemy_army_dict[UnitTypeId.ZERGLING]),
                    )
                except Exception:
                    pass
                if enemy_lings_early >= 10:
                    return True
            if self.ai.supply_workers < 24:
                return False
            if self.ai.supply_workers < 42:
                return enemy_sup >= 14.0 and self.ai.supply_army < enemy_sup * 0.60
            if self.ai.supply_workers < 66:
                return enemy_sup >= 22.0 and self.ai.supply_army < enemy_sup * 0.72
            return enemy_sup > 4.0 and self.ai.supply_army < enemy_sup * 1.10 + 4.0

        if active_home_attack:
            home_threat_sup = home_ground_sup + home_air_sup
            min_def_army = min(24.0, max(10.0, home_threat_sup * 2.5 + 4.0))
            if self.ai.supply_army < min_def_army:
                return True
        if self.ai.supply_workers < 22 and not active_home_attack:
            return False
        if self._under_early_pressure:
            if self.ai.supply_army < 22:
                return True
        if enemy_sup > 4.0 and self.ai.supply_army < enemy_sup * 1.15 + 4.0:
            if (
                self.ai.time >= 360.0
                and not active_home_attack
                and self.ai.supply_workers < 66
                and self.ai.supply_army >= enemy_sup * 0.85
            ):
                return False
            if self.ai.supply_workers >= 22:
                return True
        return False

    @staticmethod
    def _normalize_comp(comp: dict) -> dict:
        """Guarantee proportions sum to exact 1.0 so Ares SpawnController never asserts."""
        total = sum(float(v["proportion"]) for v in comp.values())
        if total <= 0.0:
            return {UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0}}
        out: dict = {}
        keys = list(comp.keys())
        running = 0.0
        for idx, k in enumerate(keys):
            if idx == len(keys) - 1:
                prop = round(max(0.0, 1.0 - running), 6)
            else:
                prop = round(float(comp[k]["proportion"]) / total, 6)
                running += prop
            out[k] = {"proportion": prop, "priority": comp[k]["priority"]}
        return out

    @property
    def army_comp(self) -> dict:
        return self._normalize_comp(self._raw_army_comp())

    def _raw_army_comp(self) -> dict:
        own_structs = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        has_hydra = any(s.is_ready for s in own_structs[UnitTypeId.HYDRALISKDEN])
        has_bane = any(s.is_ready for s in own_structs[UnitTypeId.BANELINGNEST])
        has_spire = any(
            s.is_ready
            for s in own_structs[UnitTypeId.SPIRE]
            + own_structs[UnitTypeId.GREATERSPIRE]
        )
        has_rw = any(s.is_ready for s in own_structs[UnitTypeId.ROACHWARREN])
        has_pit = any(s.is_ready for s in own_structs[UnitTypeId.INFESTATIONPIT])
        num_infestors = len(own_army[UnitTypeId.INFESTOR]) + cy_unit_pending(
            self.ai, UnitTypeId.INFESTOR
        )

        has_lair_tech = bool(
            self.ai.structures(UnitTypeId.LAIR)
            or self.ai.structures(UnitTypeId.HIVE)
            or cy_structure_pending_ares(self.ai, UnitTypeId.LAIR)
        )
        has_cavern = any(s.is_ready for s in own_structs[UnitTypeId.ULTRALISKCAVERN])
        num_lings = len(own_army[UnitTypeId.ZERGLING])
        num_banes = len(own_army[UnitTypeId.BANELING]) + cy_unit_pending(
            self.ai, UnitTypeId.BANELING
        )
        num_mutas = len(own_army[UnitTypeId.MUTALISK]) + cy_unit_pending(
            self.ai, UnitTypeId.MUTALISK
        )

        # Phase 3 (Hive Transition — ALL matchups including ZvZ!):
        # Graduate cleanly into Ultralisk + Hydralisk (+ Corruptor/Infestor) so ZvZ never
        # stalls on Mutalisk spam after building Hive + Ultralisk Cavern!
        if has_cavern:
            if self._enemy_capital_air and has_spire:
                return {
                    UnitTypeId.ULTRALISK: {"proportion": 0.30, "priority": 0},
                    UnitTypeId.CORRUPTOR: {"proportion": 0.35, "priority": 0},
                    UnitTypeId.HYDRALISK: {"proportion": 0.25, "priority": 1},
                    UnitTypeId.ZERGLING: {"proportion": 0.10, "priority": 2},
                }
            if has_hydra:
                if has_pit and num_infestors < 3:
                    return {
                        UnitTypeId.ULTRALISK: {"proportion": 0.38, "priority": 0},
                        UnitTypeId.HYDRALISK: {"proportion": 0.37, "priority": 1},
                        UnitTypeId.INFESTOR: {"proportion": 0.05, "priority": 2},
                        UnitTypeId.ZERGLING: {"proportion": 0.20, "priority": 3},
                    }
                return {
                    UnitTypeId.ULTRALISK: {"proportion": 0.42, "priority": 0},
                    UnitTypeId.HYDRALISK: {"proportion": 0.38, "priority": 1},
                    UnitTypeId.ZERGLING: {"proportion": 0.20, "priority": 2},
                }
            return {
                UnitTypeId.ULTRALISK: {"proportion": 0.55, "priority": 0},
                UnitTypeId.ZERGLING: {"proportion": 0.45, "priority": 1},
            }

        # Counter true capital air (Carriers, BCs, Tempests) with Corruptors + Hydras
        # (Liberators/Colossi are handled by targeted 9b3 Corruptors without starving ground armies!)
        if self._enemy_capital_air and has_spire:
            if has_hydra:
                return {
                    UnitTypeId.CORRUPTOR: {"proportion": 0.40, "priority": 0},
                    UnitTypeId.HYDRALISK: {"proportion": 0.40, "priority": 1},
                    UnitTypeId.ZERGLING: {"proportion": 0.20, "priority": 2},
                }
            return {
                UnitTypeId.CORRUPTOR: {"proportion": 0.60, "priority": 0},
                UnitTypeId.ZERGLING: {"proportion": 0.40, "priority": 1},
            }
        # Anti-air focus when enemy is mostly air (Proxy Void Rays / Banshees) and Hydra Den is ready
        if self._enemy_mostly_air and has_hydra:
            return {
                UnitTypeId.HYDRALISK: {"proportion": 0.80, "priority": 0},
                UnitTypeId.ZERGLING: {"proportion": 0.20, "priority": 1},
            }

        # ZvZ: Serral Roach/Hydra/Lurker core (minimal Zerglings once Roach+Hydra are up so we
        # never bleed 114 Lings into enemy Roaches/Banelings!)
        if self._enemy_race == Race.Zerg:
            if has_hydra and has_rw:
                return {
                    UnitTypeId.HYDRALISK: {"proportion": 0.55, "priority": 0},
                    UnitTypeId.ROACH: {"proportion": 0.37, "priority": 1},
                    UnitTypeId.ZERGLING: {"proportion": 0.08, "priority": 2},
                }
            if has_hydra:
                return {
                    UnitTypeId.HYDRALISK: {"proportion": 0.72, "priority": 0},
                    UnitTypeId.ZERGLING: {"proportion": 0.28, "priority": 1},
                }
            if has_rw and (
                self._enemy_has_roaches_early
                or self._enemy_has_banelings_or_hellions
                or self._enemy_has_anti_air_zerg
                or self._under_early_pressure
                or getattr(self.ai, "time", 0.0) >= 210.0
            ):
                return {
                    UnitTypeId.ROACH: {"proportion": 0.78, "priority": 0},
                    UnitTypeId.ZERGLING: {"proportion": 0.22, "priority": 1},
                }
            if has_spire and not self._enemy_has_anti_air_zerg and num_mutas < 14:
                return {
                    UnitTypeId.MUTALISK: {"proportion": 0.35, "priority": 0},
                    UnitTypeId.ZERGLING: {"proportion": 0.65, "priority": 1},
                }
            return {UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0}}

        # Cap active Banelings cleanly (up to 18 vs Terran Bio so Banes wipe Stim Marine balls;
        # max 10 vs Protoss) and only pre-Ultralisk so Hive gas flows into Ultralisks!
        bane_cap = (
            min(18, max(6, num_lings // 4))
            if self._enemy_race == Race.Terran
            else min(10, max(4, num_lings // 5))
        )
        want_banes = has_bane and has_lair_tech and num_banes < bane_cap

        # Phase 2 ZvT: Hydralisk-first core + light Baneling support + Speedlings (transitions to Ultras at Hive)
        if self._enemy_race == Race.Terran:
            if has_hydra and want_banes:
                if has_pit and num_infestors < 3 and self.ai.supply_used >= 115:
                    return {
                        UnitTypeId.HYDRALISK: {"proportion": 0.50, "priority": 0},
                        UnitTypeId.BANELING: {"proportion": 0.12, "priority": 1},
                        UnitTypeId.INFESTOR: {"proportion": 0.05, "priority": 2},
                        UnitTypeId.ZERGLING: {"proportion": 0.33, "priority": 3},
                    }
                return {
                    UnitTypeId.HYDRALISK: {"proportion": 0.52, "priority": 0},
                    UnitTypeId.BANELING: {"proportion": 0.13, "priority": 1},
                    UnitTypeId.ZERGLING: {"proportion": 0.35, "priority": 2},
                }
            if has_hydra:
                if has_pit and num_infestors < 3 and self.ai.supply_used >= 115:
                    return {
                        UnitTypeId.HYDRALISK: {"proportion": 0.55, "priority": 0},
                        UnitTypeId.INFESTOR: {"proportion": 0.05, "priority": 1},
                        UnitTypeId.ZERGLING: {"proportion": 0.40, "priority": 2},
                    }
                return {
                    UnitTypeId.HYDRALISK: {"proportion": 0.58, "priority": 0},
                    UnitTypeId.ZERGLING: {"proportion": 0.42, "priority": 1},
                }
            if has_rw and not self._enemy_proxy_marauder and (
                self._enemy_bunker_rush
                or self._under_early_pressure
                or self._enemy_has_banelings_or_hellions
                or len(own_army[UnitTypeId.ROACH]) < 8
            ):
                if self._enemy_bunker_rush:
                    return {
                        UnitTypeId.ROACH: {"proportion": 0.85, "priority": 0},
                        UnitTypeId.ZERGLING: {"proportion": 0.15, "priority": 1},
                    }
                if self._enemy_has_banelings_or_hellions:
                    return {
                        UnitTypeId.ROACH: {"proportion": 0.75, "priority": 0},
                        UnitTypeId.ZERGLING: {"proportion": 0.25, "priority": 1},
                    }
                return {
                    UnitTypeId.ROACH: {"proportion": 0.55, "priority": 0},
                    UnitTypeId.ZERGLING: {"proportion": 0.45, "priority": 1},
                }
            if want_banes:
                return {
                    UnitTypeId.BANELING: {"proportion": 0.18, "priority": 0},
                    UnitTypeId.ZERGLING: {"proportion": 0.82, "priority": 1},
                }
            return {UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0}}

        # Phase 2 ZvP: Hydralisk-first core + Speedlings (+ capped Banes vs Zealot/Adept floods)
        if has_hydra:
            if want_banes and self._enemy_light_heavy:
                return {
                    UnitTypeId.HYDRALISK: {"proportion": 0.52, "priority": 0},
                    UnitTypeId.BANELING: {"proportion": 0.12, "priority": 1},
                    UnitTypeId.ZERGLING: {"proportion": 0.36, "priority": 2},
                }
            return {
                UnitTypeId.HYDRALISK: {"proportion": 0.56, "priority": 0},
                UnitTypeId.ZERGLING: {"proportion": 0.44, "priority": 1},
            }
        if has_rw and (self._under_early_pressure or self._enemy_light_heavy):
            return {
                UnitTypeId.ROACH: {"proportion": 0.45, "priority": 0},
                UnitTypeId.ZERGLING: {"proportion": 0.55, "priority": 1},
            }
        return {UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0}}

    @property
    def required_upgrades(self) -> list[UpgradeId]:
        upgs: list[UpgradeId] = [UpgradeId.ZERGLINGMOVEMENTSPEED]
        if self._enemy_race == Race.Terran:
            # Atlas ZvT priority: +1 Carapace first to blunt Marine DPS, then Hydra/Lurker & Hive Ultralisk upgrades
            upgs.extend(
                [
                    UpgradeId.ZERGGROUNDARMORSLEVEL1,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL1,
                    UpgradeId.EVOLVEGROOVEDSPINES,
                    UpgradeId.EVOLVEMUSCULARAUGMENTS,
                    UpgradeId.LURKERRANGE,
                    UpgradeId.DIGGINGCLAWS,
                    UpgradeId.CENTRIFICALHOOKS,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL1,
                    UpgradeId.CHITINOUSPLATING,
                    UpgradeId.ANABOLICSYNTHESIS,
                    UpgradeId.ZERGGROUNDARMORSLEVEL2,
                    UpgradeId.ZERGLINGATTACKSPEED,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL2,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL2,
                    UpgradeId.ZERGGROUNDARMORSLEVEL3,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL3,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL3,
                ]
            )
        elif self._enemy_race == Race.Protoss:
            # Serral ZvP priority: Hydra Range/Speed + 10-range Lurker Seismic Spines & Drilling Claws + +1/+2/+3
            upgs.extend(
                [
                    UpgradeId.EVOLVEGROOVEDSPINES,
                    UpgradeId.EVOLVEMUSCULARAUGMENTS,
                    UpgradeId.LURKERRANGE,
                    UpgradeId.DIGGINGCLAWS,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL1,
                    UpgradeId.ZERGGROUNDARMORSLEVEL1,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL1,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL2,
                    UpgradeId.ZERGGROUNDARMORSLEVEL2,
                    UpgradeId.CHITINOUSPLATING,
                    UpgradeId.ANABOLICSYNTHESIS,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL2,
                    UpgradeId.ZERGLINGATTACKSPEED,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL3,
                    UpgradeId.ZERGGROUNDARMORSLEVEL3,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL3,
                ]
            )
        else:
            # Serral ZvZ priority: Roach Speed + Hydra Range/Speed + 10-range Lurker Seismic Spines & Drilling Claws + Missile/Armor/Ultras
            upgs.extend(
                [
                    UpgradeId.GLIALRECONSTITUTION,
                    UpgradeId.EVOLVEGROOVEDSPINES,
                    UpgradeId.EVOLVEMUSCULARAUGMENTS,
                    UpgradeId.LURKERRANGE,
                    UpgradeId.DIGGINGCLAWS,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL1,
                    UpgradeId.ZERGGROUNDARMORSLEVEL1,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL1,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL2,
                    UpgradeId.ZERGGROUNDARMORSLEVEL2,
                    UpgradeId.CHITINOUSPLATING,
                    UpgradeId.ANABOLICSYNTHESIS,
                    UpgradeId.ZERGMELEEWEAPONSLEVEL2,
                    UpgradeId.ZERGLINGATTACKSPEED,
                    UpgradeId.ZERGMISSILEWEAPONSLEVEL3,
                    UpgradeId.ZERGGROUNDARMORSLEVEL3,
                ]
            )
        # Spire Flyer Carapace & Flyer Attacks once Spire is up (critical vs +3 Carrier Interceptors & Liberators!)
        if self.ai.structures(UnitTypeId.SPIRE).ready or self.ai.structures(
            UnitTypeId.GREATERSPIRE
        ).ready:
            flyer_upgs = [
                UpgradeId.ZERGFLYERARMORSLEVEL1,
                UpgradeId.ZERGFLYERWEAPONSLEVEL1,
                UpgradeId.ZERGFLYERARMORSLEVEL2,
                UpgradeId.ZERGFLYERWEAPONSLEVEL2,
                UpgradeId.ZERGFLYERARMORSLEVEL3,
                UpgradeId.ZERGFLYERWEAPONSLEVEL3,
            ]
            if self._enemy_heavy_air:
                upgs = upgs[:5] + flyer_upgs + upgs[5:]
            else:
                upgs.extend(flyer_upgs)
        # Only research Overlord Speed in mid-late game so it NEVER steals 100/100 before Ling Speed or Lair!
        if self.ai.supply_used >= 110 and (
            self.ai.structures(UnitTypeId.LAIR).ready
            or self.ai.structures(UnitTypeId.HIVE).ready
        ):
            upgs.append(UpgradeId.OVERLORDSPEED)
        return upgs

    @property_cache_once_per_frame
    def main_target(self) -> Point2:
        if ground_threats := self.ai.mediator.get_main_ground_threats_near_townhall:
            return Point2(cy_center(ground_threats))
        if air_threats := self.ai.mediator.get_main_air_threats_near_townhall:
            return Point2(cy_center(air_threats))
        if self._aggro_state == MacroAggroState.Pressuring:
            return self.attack_target
        # Stage between natural/3rd and map center so we defend expansions fast
        if len(self.ai.townhalls) >= 3:
            furthest_th = max(
                self.ai.townhalls,
                key=lambda th: cy_distance_to_squared(
                    th.position, self.ai.start_location
                ),
            )
            return Point2(
                cy_towards(furthest_th.position, self.ai.game_info.map_center, 5.0)
            )
        return Point2(
            cy_towards(
                self.ai.mediator.get_own_nat, self.ai.game_info.map_center, 6.0
            )
        )

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._speedling_combat = SpeedlingCombat(ai, ai.config, ai.mediator)
        self._baneling_combat = BanelingCombat(ai, ai.config, ai.mediator)
        self._infestor_combat = InfestorCombat(ai, ai.config, ai.mediator)
        self._overlord_spotters = OverlordCreepSpotters(ai, ai.config, ai.mediator)
        for ol in self.ai.units(UnitTypeId.OVERLORD):
            self.ai.mediator.assign_role(
                tag=ol.tag, role=UnitRole.OVERLORD_CREEP_SPOTTER
            )

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id == UnitTypeId.OVERLORD:
            self.ai.mediator.assign_role(
                tag=unit.tag, role=UnitRole.OVERLORD_CREEP_SPOTTER
            )
        elif unit.type_id in {
            UnitTypeId.ZERGLING,
            UnitTypeId.BANELING,
            UnitTypeId.ROACH,
            UnitTypeId.RAVAGER,
            UnitTypeId.HYDRALISK,
            UnitTypeId.LURKERMP,
            UnitTypeId.LURKERMPBURROWED,
            UnitTypeId.ULTRALISK,
            UnitTypeId.MUTALISK,
            UnitTypeId.CORRUPTOR,
            UnitTypeId.INFESTOR,
            UnitTypeId.VIPER,
            UnitTypeId.OVERSEER,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.CONTROL_GROUP_TWO)

    async def on_step(self, target: Point2 | None = None) -> None:
        # Failsafe: only exit BuildOrderRunner early if time >= 3:15 OR real enemy combat units
        # are actively attacking our bases — NEVER abort at 1:26 on a 1-base Terran or scouting SCV
        # (which skipped 19 expand, 18 queen *2, 20 zergling *3, and Ling Speed on every map!).
        if not self.ai.build_order_runner.build_completed:
            ground_threats = self.ai.mediator.get_main_ground_threats_near_townhall
            combat_ground_sup = sum(
                max(0.5, float(self.ai.calculate_supply_cost(u.type_id)))
                for u in ground_threats
                if u.type_id not in ENEMY_WORKER_TYPES
            )
            real_home_attack = (
                combat_ground_sup >= 2.0
                or len(ground_threats) >= 3
                or bool(self.ai.mediator.get_main_air_threats_near_townhall)
                or self._enemy_bunker_rush
            )
            if self.ai.time >= 195.0 or real_home_attack:
                self.ai.build_order_runner.set_build_completed()

        # Early 1:00 perimeter/Natural Drone scout & proxy Bunker/Cannon Drone pull
        # run even before build_order_runner finishes!
        self._manage_early_drone_scout()
        self._handle_early_bunker_rush()

        if self.ai.build_order_runner.build_completed:
            self._macro()

        # Sync all combat & morphed units (especially Banelings/Overseers/Ravagers/Lurkers,
        # which bypass on_unit_created after morphing) so ZERO units sit idle at bases!
        self._sync_army_roles()
        self._update_aggro_state()
        self._manage_ling_scout()
        self._manage_burrow_exp_blockers()
        self._burrow_handled_tags = self._manage_burrow_tactics()
        self._manage_runby_squad()
        self._micro()

        ols = self.ai.mediator.get_units_from_role(
            role=UnitRole.OVERLORD_CREEP_SPOTTER
        )
        if (
            self._enemy_race in {Race.Terran, Race.Protoss}
            or self.ai.time >= 240.0
            or self._enemy_air_active
            or self._enemy_has_anti_air_zerg
        ):
            # NEVER fly 30 Overlords into Terran Marines/Cyclones, Protoss Oracles/Stalkers,
            # or Zerg Hydras/Mutas/Corruptors! Park behind Main while Overseers & Lings scout.
            air_grid = self.ai.mediator.get_air_grid
            safe_spot = self.ai.start_location
            for ol in ols:
                m = CombatManeuver()
                m.add(KeepUnitSafe(ol, air_grid))
                if cy_distance_to_squared(ol.position, safe_spot) > 100.0:
                    m.add(
                        PathUnitToTarget(
                            ol, air_grid, safe_spot, success_at_distance=6.0
                        )
                    )
                self.ai.register_behavior(m)
        else:
            self._overlord_spotters.execute(ols)

    def _sync_army_roles(self) -> None:
        """Ensure every combat unit (including morphed Banelings, Ravagers, Overseers)
        is assigned to CONTROL_GROUP_TWO unless already serving as a runby or scout."""
        runby_tags = {
            u.tag
            for u in self.ai.mediator.get_units_from_role(
                role=UnitRole.HARASSING_LINGS
            )
        }
        scout_tags = {
            u.tag
            for u in self.ai.mediator.get_units_from_role(role=UnitRole.SCOUTING)
        }
        if self._ling_scout_tag:
            scout_tags.add(self._ling_scout_tag)
        assigned_cg2 = {
            u.tag
            for u in self.ai.mediator.get_units_from_role(
                role=UnitRole.CONTROL_GROUP_TWO
            )
        }
        combat_types = {
            UnitTypeId.ZERGLING,
            UnitTypeId.BANELING,
            UnitTypeId.ROACH,
            UnitTypeId.RAVAGER,
            UnitTypeId.HYDRALISK,
            UnitTypeId.LURKERMP,
            UnitTypeId.LURKERMPBURROWED,
            UnitTypeId.ULTRALISK,
            UnitTypeId.MUTALISK,
            UnitTypeId.CORRUPTOR,
            UnitTypeId.INFESTOR,
            UnitTypeId.VIPER,
            UnitTypeId.OVERSEER,
        }
        for u in self.ai.units:
            if u.type_id not in combat_types:
                continue
            if (
                u.tag in assigned_cg2
                or u.tag in runby_tags
                or u.tag in scout_tags
                or u.tag in self._pre_burrow_blockers
                or u.tag in self._burrow_blocker_map
                or u.tag in self._burrow_bane_mines
                or u.tag in self._burrow_runby_tags
                or u.tag in self._morphing_this_frame
                or u.tag == self._burrow_infestor_flank_tag
            ):
                continue
            self.ai.mediator.assign_role(tag=u.tag, role=UnitRole.CONTROL_GROUP_TWO)

    def _macro(self) -> None:
        self._morphing_this_frame.clear()
        macro = MacroPlan()
        macro.add(AutoSupply(self.ai.start_location))

        num_ths = len(self.ai.townhalls)
        ready_ths = len(self.ai.townhalls.ready)
        own_structs = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict

        # 1. Safety early defense against real ground rushes (skip blind 2:18 Spine vs 1-base Terran Reaper/Banshee!)
        ground_threats_now = self.ai.mediator.get_main_ground_threats_near_townhall
        combat_ground_at_home = sum(
            max(0.5, float(self.ai.calculate_supply_cost(u.type_id)))
            for u in ground_threats_now
            if u.type_id not in ENEMY_WORKER_TYPES
        )
        early_zvz_lings_near = (
            self._enemy_race == Race.Zerg
            and self.ai.time < 165.0
            and sum(
                1
                for e in self.ai.enemy_units
                if not e.is_memory
                and e.type_id == UnitTypeId.ZERGLING
                and cy_distance_to_squared(e.position, self.ai.start_location) <= 3025.0
            )
            >= 2
        )
        zvz_early_ling_crisis = (
            self._enemy_race == Race.Zerg
            and self.ai.time < 165.0
            and (combat_ground_at_home >= 1.0 or early_zvz_lings_near)
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and len(own_army[UnitTypeId.ZERGLING]) < 16
        )
        zvz_has_bane_tech = self._enemy_race == Race.Zerg and bool(
            own_structs[UnitTypeId.BANELINGNEST]
            or cy_structure_pending_ares(self.ai, UnitTypeId.BANELINGNEST)
        )
        need_early_spine = (
            self._enemy_proxy_marauder
            or zvz_early_ling_crisis
            or (combat_ground_at_home >= 6.0 if zvz_has_bane_tech else combat_ground_at_home >= 4.0)
            or (not zvz_has_bane_tech and len(ground_threats_now) >= 3)
        )
        if (
            self.ai.time < 300.0
            and need_early_spine
            and not self._enemy_bunker_rush
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
        ):
            want_spines = (
                2
                if (self._enemy_proxy_marauder or (combat_ground_at_home >= 5.0 and self.ai.workers.amount >= 16))
                else 1
            )
            if (
                len(own_structs[UnitTypeId.SPINECRAWLER])
                + self.ai.structure_pending(UnitTypeId.SPINECRAWLER)
                < want_spines
                and self.ai.workers.amount >= (12 if zvz_early_ling_crisis else 14)
            ):
                nat_ready_healthy = any(
                    th.is_ready
                    and th.health_percentage >= 0.55
                    and cy_distance_to_squared(th.position, self.ai.mediator.get_own_nat) <= 36.0
                    for th in self.ai.townhalls
                )
                spine_base = (
                    self.ai.mediator.get_own_nat
                    if (num_ths >= 2 and (not zvz_early_ling_crisis or nat_ready_healthy))
                    else self.ai.start_location
                )
                macro.add(
                    BuildStructure(
                        base_location=spine_base,
                        structure_id=UnitTypeId.SPINECRAWLER,
                        static_defence=True,
                        to_count=want_spines,
                    )
                )

        # 1b. Proactive Overlord buffer (Colab 12_sweep_supply_buffer=8 winner):
        # Ares AutoSupply only queues 1 Overlord at supply_left<=6 below 60 supply, causing
        # a 5-9s Larva-spike supply block around 4:15-4:45. Pre-queue with an 8-12 buffer!
        pending_ov = int(cy_unit_pending(self.ai, UnitTypeId.OVERLORD))
        ov_buf = 8 if ready_ths <= 3 else 12
        if (
            32 <= self.ai.supply_used < 192
            and self.ai.supply_cap < 200
            and (self.ai.supply_left + pending_ov * 8) <= ov_buf
            and pending_ov < max(2, ready_ths)
            and not zvz_early_ling_crisis
            and self.ai.can_afford(UnitTypeId.OVERLORD)
        ):
            idle_larvae_ov = [l for l in self.ai.larva if l.is_idle]
            if idle_larvae_ov:
                idle_larvae_ov[0].train(UnitTypeId.OVERLORD)

        # 2. Relentless Atlas-style Queens (inject every base + creep/AA defense)
        # Pause Queens #5+ briefly ONLY while saving for Lair/Hive/Ultralisks, cap Queens at 5
        # once Hydralisk Den is ready (so we stop feeding 25 slow Queens to Lock-On Cyclones!),
        # and NEVER train a Queen from a LAIR when Infestation Pit is almost ready (unblocks 6:40 Hive!).
        has_lair_or_hive = bool(
            self.ai.structures(UnitTypeId.LAIR).ready
            or self.ai.structures(UnitTypeId.HIVE).ready
        )
        lair_started = has_lair_or_hive or bool(
            cy_structure_pending_ares(self.ai, UnitTypeId.LAIR)
        )
        has_hydra = any(s.is_ready for s in own_structs[UnitTypeId.HYDRALISKDEN])
        has_cavern = any(s.is_ready for s in own_structs[UnitTypeId.ULTRALISKCAVERN])
        has_pit = any(s.is_ready for s in own_structs[UnitTypeId.INFESTATIONPIT])
        has_hive = bool(self.ai.structures(UnitTypeId.HIVE).ready)
        hive_started = has_hive or bool(
            self.ai.structures(UnitTypeId.HIVE)
            or cy_structure_pending_ares(self.ai, UnitTypeId.HIVE)
        )
        pit_almost_ready = has_pit or any(
            s.build_progress >= 0.65
            for s in self.ai.structures(UnitTypeId.INFESTATIONPIT)
        )
        enemy_air = self._enemy_air_active
        enemy_mostly_air = self._enemy_mostly_air
        waiting_for_lair = (
            not lair_started
            and (
                (self.ai.time >= 205.0 and self.ai.supply_workers >= 20)
                or enemy_air
            )
            and (not enemy_air or (self.ai.vespene >= 100 and self.ai.minerals < 300))
        )
        waiting_for_hive = (
            has_pit
            and not hive_started
            and self.ai.vespene >= 140
            and self.ai.minerals < 250
        )
        num_ultras = len(own_army[UnitTypeId.ULTRALISK]) + int(
            cy_unit_pending(self.ai, UnitTypeId.ULTRALISK)
        )
        num_hydras_total = len(own_army[UnitTypeId.HYDRALISK]) + int(
            cy_unit_pending(self.ai, UnitTypeId.HYDRALISK)
        )
        ultra_ready_for_save = (
            num_hydras_total >= 5
            or num_ultras < 3
            or self.ai.vespene >= 350
        )
        saving_for_ultra = (
            has_cavern
            and num_ultras < 6
            and ultra_ready_for_save
            and self.ai.vespene >= 200
            and self.ai.minerals < 275
            and self.ai.supply_left >= 6
            and self.ai.workers.amount >= 16
            and (self.ai.supply_army >= 18 or self.ai.minerals >= 150)
            and bool(self.ai.larva)
        )
        if has_hydra:
            desired_queens = min(4, max(3, num_ths))
        elif enemy_air:
            desired_queens = (
                min(8, max(5, num_ths + 3))
                if self._enemy_race == Race.Terran
                else min(10, max(6, num_ths + 5))
            )
        else:
            desired_queens = min(6, max(2, num_ths + 2))
        cur_queens = len(own_army[UnitTypeId.QUEEN]) + cy_unit_pending(
            self.ai, UnitTypeId.QUEEN
        )
        expand_pulse_active = (
            self._expand_save_start >= 0.0
            and self.ai.time - self._expand_save_start <= 7.5
            and self.ai.minerals < 300
        )
        queen_cd_ok = (
            not has_hydra
            or self.ai.time < 360.0
            or cur_queens < 2
            or self.ai.time - self._last_queen_time >= 15.0
        )
        need_urgent_bunker_rw = (
            self._enemy_bunker_rush
            and not own_structs[UnitTypeId.ROACHWARREN]
            and not cy_structure_pending_ares(self.ai, UnitTypeId.ROACHWARREN)
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
        )
        if (
            self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and cur_queens < desired_queens
            and queen_cd_ok
            and not (need_urgent_bunker_rw and cur_queens >= 1)
            and not (waiting_for_lair and cur_queens >= 4)
            and not (waiting_for_hive and cur_queens >= 3)
            and not saving_for_ultra
            and not expand_pulse_active
            and self.ai.can_afford(UnitTypeId.QUEEN)
        ):
            idle_ths = sorted(
                self.ai.townhalls.ready.idle,
                key=lambda x: 0 if x.type_id == UnitTypeId.HATCHERY else 1,
            )
            for th in idle_ths:
                if (
                    pit_almost_ready
                    and not hive_started
                    and th.type_id == UnitTypeId.LAIR
                ):
                    continue
                th.train(UnitTypeId.QUEEN)
                self._last_queen_time = self.ai.time
                break

        # 2b. Unified air-safe Spore Crawler builder (replaces duplicate 2b/3b/bot_v2 Spore loops):
        # NEVER morph a Spore Crawler directly underneath hovering Void Rays / Banshees (which fed 15 Drones in g02!),
        # start blind ZvT Spores at 3:25 (workers >= 16) with 8s cooldown and scale to 1 Spore per ready base (up to 5)
        # so Cloak Banshees NEVER farm 35 Drones across Bases 1-5!
        want_spores = 0
        if self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready and self.ai.workers.amount >= 14:
            if enemy_air:
                if self._enemy_race == Race.Terran:
                    want_spores = min(5 if self.ai.workers.amount >= 36 else 3, max(1, ready_ths))
                else:
                    want_spores = min(3 if self.ai.workers.amount >= 28 else 2, max(1, ready_ths))
            elif (
                self._enemy_race == Race.Terran
                and not self._enemy_bunker_rush
                and not (
                    self._bunker_rush_latched_until > 0.0
                    and self.ai.supply_workers < 36
                )
                and not (combat_ground_at_home >= 3.0 and self.ai.supply_army < 24)
                and self.ai.time >= 205.0
                and self.ai.workers.amount >= 16
            ):
                want_spores = min(2, max(1, ready_ths))

        spore_cd = 8.0 if self._enemy_race == Race.Terran else 20.0
        if want_spores > 0 and self.ai.time - self._last_spore_time >= spore_cd:
            cur_spores = len(own_structs[UnitTypeId.SPORECRAWLER]) + max(
                int(self.ai.structure_pending(UnitTypeId.SPORECRAWLER)),
                int(self.ai.already_pending(UnitTypeId.SPORECRAWLER)),
            )
            if cur_spores < want_spores:
                existing_spores = own_structs[UnitTypeId.SPORECRAWLER]
                enemy_air_now = [
                    e
                    for e in self.ai.enemy_units
                    if not e.is_memory and e.is_flying and e.can_attack_ground
                ]
                enemy_ground_now = [
                    e
                    for e in self.ai.enemy_units
                    if not e.is_memory
                    and not e.is_flying
                    and not e.is_structure
                    and e.can_attack_ground
                ]
                own_queens = own_army[UnitTypeId.QUEEN]
                spore_base = None
                for th in self.ai.townhalls.ready:
                    if any(
                        cy_distance_to_squared(s.position, th.position) < 196.0
                        for s in existing_spores
                    ):
                        continue
                    if (
                        sum(
                            1
                            for e in enemy_ground_now
                            if cy_distance_to_squared(e.position, th.position) < 81.0
                        )
                        >= 2
                    ):
                        continue
                    air_camping_here = any(
                        cy_distance_to_squared(e.position, th.position) < 169.0
                        for e in enemy_air_now
                    )
                    queens_protecting = sum(
                        1
                        for q in own_queens
                        if cy_distance_to_squared(q.position, th.position) < 144.0
                    )
                    if air_camping_here and queens_protecting < 3:
                        continue
                    spore_base = th.position
                    break
                if spore_base is not None:
                    self._last_spore_time = self.ai.time
                    macro.add(
                        BuildStructure(
                            base_location=spore_base,
                            structure_id=UnitTypeId.SPORECRAWLER,
                            static_defence=True,
                            to_count=min(want_spores, cur_spores + 1),
                            to_count_per_base=1,
                        )
                    )

        # 3. Proactive Overseers upon Lair (staggered 2 -> 3 -> 4 vs Terran so 5:00 economy never stalls!)
        # Never waste 100m/100g on Overseers while actively dying to a home ground rush unless cloak is present!
        home_ground_crisis = combat_ground_at_home >= 3.0 and self.ai.supply_army < 20
        enemy_cloak_present = any(
            e.is_cloaked
            or e.is_burrowed
            or e.type_id
            in {
                UnitTypeId.BANSHEE,
                UnitTypeId.DARKTEMPLAR,
                UnitTypeId.WIDOWMINE,
                UnitTypeId.WIDOWMINEBURROWED,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.INFESTORBURROWED,
                UnitTypeId.ROACHBURROWED,
                UnitTypeId.ZERGLINGBURROWED,
                UnitTypeId.BANELINGBURROWED,
                UnitTypeId.GHOST,
            }
            for e in self.ai.enemy_units
        )
        if has_lair_or_hive and (not home_ground_crisis or enemy_cloak_present):
            if self._enemy_race == Race.Terran:
                if self.ai.supply_workers >= 54 or self.ai.time >= 480.0:
                    want_ov = 4
                elif self.ai.supply_workers >= 40 or self.ai.time >= 390.0:
                    want_ov = 3
                else:
                    want_ov = 2
            else:
                want_ov = 2
            cur_overseers = len(own_army[UnitTypeId.OVERSEER]) + cy_unit_pending(
                self.ai, UnitTypeId.OVERSEER
            )
            if cur_overseers < want_ov and self.ai.can_afford(UnitTypeId.OVERSEER):
                if ols := self.ai.units(UnitTypeId.OVERLORD).idle:
                    safe_ol = min(
                        ols,
                        key=lambda o: cy_distance_to_squared(
                            o.position, self.ai.start_location
                        ),
                    )
                    safe_ol(AbilityId.MORPH_OVERSEER)

        # 3b. Guarantee Ling Speed, Queens #3-#5, & early defensive tech never get mineral-starved!
        # Emergency anti-12-Pool / early ZvZ Ling-rush override: spend minerals immediately on
        # Zerglings BEFORE Queen/LingSpeed saves when enemy Lings threaten pre-2:45!
        if zvz_early_ling_crisis:
            cur_el = len(own_army[UnitTypeId.ZERGLING]) + int(
                cy_unit_pending(self.ai, UnitTypeId.ZERGLING)
            )
            for larv in [l for l in self.ai.larva if l.is_idle]:
                if cur_el >= 16 or not self.ai.can_afford(UnitTypeId.ZERGLING):
                    break
                larv.train(UnitTypeId.ZERGLING)
                cur_el += 2

        ling_speed_needed = (
            UpgradeId.ZERGLINGMOVEMENTSPEED not in self.ai.state.upgrades
            and self.ai.already_pending_upgrade(UpgradeId.ZERGLINGMOVEMENTSPEED) == 0
            and bool(self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready.idle)
            and not need_urgent_bunker_rw
            and not zvz_early_ling_crisis
        )
        saving_for_key_tech = False
        if ling_speed_needed:
            if self.ai.can_afford(UpgradeId.ZERGLINGMOVEMENTSPEED):
                self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready.idle.first.research(
                    UpgradeId.ZERGLINGMOVEMENTSPEED
                )
            elif self.ai.vespene >= 95 and self.ai.minerals < 105:
                saving_for_key_tech = True

        # Guarantee Queens #3-#5 (anti-Hellion/Banshee defense + Injects!) with NO 70m floor (<=4s pulse, 10s cd):
        # In ZvT keep the Queen pulse active through 6:20 and under Reaper/Hellion harass so we never sit on 0-2 Queens!
        queen_pulse_target = (
            min(5, ready_ths + 2)
            if self._enemy_race == Race.Terran
            else min(4, ready_ths + 1)
        )
        queen_pulse_window = (
            self.ai.time < 380.0
            if (self._enemy_race == Race.Terran or enemy_air or cur_queens < 2)
            else self.ai.time < 260.0
        )
        queen_pulse_ground_ok = (
            (cur_queens < 2 and not zvz_early_ling_crisis)
            or enemy_air
            or (
                combat_ground_at_home < 6.0
                if self._enemy_race == Race.Terran
                else combat_ground_at_home < 2.0
            )
        )
        want_early_queen_pulse = (
            cur_queens < queen_pulse_target
            and ready_ths >= 2
            and queen_pulse_window
            and self.ai.minerals < 150
            and queen_pulse_ground_ok
            and bool(self.ai.townhalls.ready.idle)
            and self.ai.time >= self._queen_save_cd_until
        )
        if want_early_queen_pulse:
            if self._queen_save_start < 0.0:
                self._queen_save_start = self.ai.time
            if self.ai.time - self._queen_save_start <= 4.0:
                saving_for_key_tech = True
            else:
                self._queen_save_start = -1.0
                self._queen_save_cd_until = self.ai.time + 10.0
        else:
            self._queen_save_start = -1.0

        if (
            self._enemy_race == Race.Zerg
            and self.ai.time >= 145.0
            and not own_structs[UnitTypeId.BANELINGNEST]
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and self.ai.vespene >= 50
            and self.ai.minerals < 105
        ):
            saving_for_key_tech = True
        if (
            self._enemy_race == Race.Zerg
            and 205.0 <= self.ai.time < 250.0
            and not own_structs[UnitTypeId.ROACHWARREN]
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and not home_ground_crisis
            and self.ai.minerals < 155
        ):
            saving_for_key_tech = True
        need_zvt_anti_hellion_rw = (
            self._enemy_race == Race.Terran
            and not has_hydra
            and not own_structs[UnitTypeId.ROACHWARREN]
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and self.ai.time < 300.0
            and (
                self._enemy_bunker_rush
                or self._enemy_has_banelings_or_hellions
                or any(u.type_id == UnitTypeId.CYCLONE for u in self.ai.enemy_units)
            )
        )
        if need_zvt_anti_hellion_rw and self.ai.minerals < 155:
            saving_for_key_tech = True

        # Phobos anti-Terran safety Zerglings: 8-10 Lings pre-4:35, but NEVER starve Queens/RoachWarren
        # and stop flooding Lings past 4 once Hellions or proxy Bunkers are spotted (Roaches/Ravagers counter)!
        if (
            self._enemy_race == Race.Terran
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and self.ai.time < 275.0
        ):
            cur_lings = len(own_army[UnitTypeId.ZERGLING]) + int(
                cy_unit_pending(self.ai, UnitTypeId.ZERGLING)
            )
            if need_urgent_bunker_rw:
                want_safety_lings = 0
            elif self._enemy_has_banelings_or_hellions or self._enemy_bunker_rush:
                want_safety_lings = 4
            elif saving_for_key_tech:
                want_safety_lings = 4
            elif self._early_scout_confirmed_2base and combat_ground_at_home < 1.0:
                want_safety_lings = 4
            else:
                want_safety_lings = 10 if combat_ground_at_home >= 1.0 else 8
            if cur_lings < want_safety_lings:
                macro.add(
                    SpawnController(
                        army_composition_dict={
                            UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0}
                        },
                        freeflow_mode=True,
                    )
                )

        lair_window = (
            (
                self.ai.time >= 210.0
                and self.ai.supply_workers >= 20
                and not home_ground_crisis
            )
            or enemy_air
        )
        if lair_window:
            if (
                not has_lair_or_hive
                and not hive_started
                and not cy_structure_pending_ares(self.ai, UnitTypeId.LAIR)
                and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            ):
                if self.ai.can_afford(UnitTypeId.LAIR):
                    if idle_hatches := self.ai.structures(UnitTypeId.HATCHERY).ready.idle:
                        idle_hatches.first(AbilityId.UPGRADETOLAIR_LAIR)
                elif self.ai.vespene >= 100 and self.ai.minerals < 155:
                    saving_for_key_tech = True

        # Explicit Hive morph as soon as Infestation Pit is ready (guarantees 6:35-7:30 Tier-3 transition!)
        need_hive = (
            has_pit
            and not hive_started
            and bool(self.ai.structures(UnitTypeId.LAIR).ready)
        )
        if need_hive:
            if self.ai.can_afford(UnitTypeId.HIVE):
                if idle_lairs := self.ai.structures(UnitTypeId.LAIR).ready.idle:
                    idle_lairs.first(AbilityId.UPGRADETOHIVE_HIVE)
                    need_hive = False
                    self._hive_tech_save_start = -1.0
            elif self.ai.vespene >= 140 and self.ai.minerals < 205:
                saving_for_key_tech = True

        # 3c. Direct Hive, Spire & Tier-3 power-spike priority (6:35 Hive + 7:00 anti-Colossus/Carrier Spire +
        # 9:00 Seismic Spines + Cavern!):
        # CRITICAL: Check `not own_structs[SPIRE]` (NOT `not cy_structure_pending_ares(SPIRE)`) because Ares
        # puts the Spire drone into `building_tracker` immediately while it waits for 200m/200g — checking
        # `cy_structure_pending_ares` turned the gas pulse OFF on frame 1 and caused 120s timeout loops!
        saving_for_hive_tech = False
        proactive_zvp_spire = (
            self._enemy_race == Race.Protoss
            and self.ai.time >= 420.0
            and self.ai.supply_workers >= 58
        )
        need_spire = (
            has_lair_or_hive
            and (self._enemy_heavy_air or proactive_zvp_spire)
            and not own_structs[UnitTypeId.SPIRE]
            and not own_structs[UnitTypeId.GREATERSPIRE]
        )
        need_lurker_range = False
        need_digging_claws = False
        need_ultra_cavern = False
        if has_hive:
            idle_lurker_dens = self.ai.structures(UnitTypeId.LURKERDENMP).ready.idle
            need_lurker_range = (
                bool(idle_lurker_dens)
                and UpgradeId.LURKERRANGE not in self.ai.state.upgrades
                and self.ai.already_pending_upgrade(UpgradeId.LURKERRANGE) == 0
            )
            need_digging_claws = (
                bool(idle_lurker_dens)
                and not need_lurker_range
                and UpgradeId.DIGGINGCLAWS not in self.ai.state.upgrades
                and self.ai.already_pending_upgrade(UpgradeId.DIGGINGCLAWS) == 0
            )
            need_ultra_cavern = (
                not self._enemy_heavy_immortals
                and not own_structs[UnitTypeId.ULTRALISKCAVERN]
            )
            if need_lurker_range and self.ai.can_afford(UpgradeId.LURKERRANGE):
                idle_lurker_dens.first.research(UpgradeId.LURKERRANGE)
                need_lurker_range = False
                self._hive_tech_save_start = -1.0
            elif need_digging_claws and self.ai.can_afford(UpgradeId.DIGGINGCLAWS):
                idle_lurker_dens.first.research(UpgradeId.DIGGINGCLAWS)
                need_digging_claws = False
                self._hive_tech_save_start = -1.0

        if (
            (
                need_hive
                or need_spire
                or need_lurker_range
                or need_digging_claws
                or need_ultra_cavern
            )
            and self.ai.supply_army >= 30
            and self.ai.time >= self._hive_tech_save_cd_until
        ):
            if self._hive_tech_save_start < 0.0:
                self._hive_tech_save_start = self.ai.time
            hive_save_limit = 11.0 if need_spire else 9.0
            if self.ai.time - self._hive_tech_save_start <= hive_save_limit:
                saving_for_hive_tech = True
            else:
                self._hive_tech_save_start = -1.0
                self._hive_tech_save_cd_until = self.ai.time + 15.0
        else:
            self._hive_tech_save_start = -1.0

        # 4. Relentless Expansion Scaling BEFORE Workers/Army (2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 10 bases)
        # Take 3rd Hatchery dynamically after Queens + safety Lings finish (~2:05 in ZvP/ZvT,
        # ~2:45 or 24w in ZvZ) so we NEVER burn 300m on a naked 1:35 3rd into 12-Pool / ProxyMarauder!
        ground_attack_home = combat_ground_at_home >= 2.0 or len(ground_threats_now) >= 3
        early_rush_block = self.ai.time < 240.0 and (
            combat_ground_at_home >= 4.0
            or self._enemy_bunker_rush
            or self._enemy_proxy_marauder
            or zvz_early_ling_crisis
            or (self._enemy_race == Race.Zerg and self._under_early_pressure)
        )
        saving_for_expand = False
        if not ground_attack_home and not early_rush_block:
            if self.ai.time < 210.0:
                target_bases = 3
            elif self.ai.time < 275.0:
                target_bases = 4
            elif self.ai.time < 345.0:
                target_bases = 5
            elif self.ai.time < 435.0:
                target_bases = 6
            elif self.ai.time < 525.0:
                target_bases = 7
            elif self.ai.time < 630.0:
                target_bases = 8
            else:
                target_bases = 10
            if self.ai.minerals >= 600 and target_bases < 10:
                target_bases += 1
            cur_bases = len(self.ai.townhalls) + int(
                self.ai.structure_pending(UnitTypeId.HATCHERY)
            )
            third_time_ok = (
                (self.ai.time >= 165.0 or (self.ai.time >= 135.0 and self.ai.supply_workers >= 24))
                if self._enemy_race == Race.Zerg
                else self.ai.time >= 125.0
            )
            expand_time_ok = third_time_ok if cur_bases < 3 else self.ai.time >= 200.0
            need_expand = (
                cur_bases < target_bases
                and expand_time_ok
                and (
                    not self._should_pause_droning
                    or (self.ai.time >= 240.0 and self.ai.supply_army >= 24)
                    or (
                        self._enemy_race == Race.Terran
                        and self.ai.supply_workers >= 34
                        and cur_bases < 5
                    )
                )
            )
            if need_expand:
                # NO 150m mineral floor! Active spending keeps bank at 40-100m, so pulse from ANY
                # mineral count < 300 for up to 7.5s, then release for 16s if base site is contested.
                can_pulse_save = (
                    self.ai.minerals < 300
                    and self.ai.time >= self._expand_save_cd_until
                    and not (need_spire and cur_bases >= 5)
                    and (
                        (not self._should_pause_droning and not self._under_early_pressure)
                        or (cur_bases < 6 and self.ai.supply_army >= 24)
                        or (
                            self._enemy_race == Race.Terran
                            and self.ai.supply_workers >= 36
                            and cur_bases < 5
                        )
                    )
                )
                if can_pulse_save:
                    if self._expand_save_start < 0.0:
                        self._expand_save_start = self.ai.time
                    if self.ai.time - self._expand_save_start <= 7.5:
                        saving_for_expand = True
                    else:
                        # Release for 16s if an enemy unit contested the expansion site
                        self._expand_save_start = -1.0
                        self._expand_save_cd_until = self.ai.time + 16.0
                else:
                    self._expand_save_start = -1.0
                macro.add(
                    ExpansionController(
                        to_count=target_bases,
                        can_afford_check=self.ai.minerals < 220,
                        check_location_is_safe=True,
                        max_pending=2 if self.ai.minerals >= 600 else 1,
                        prioritize=True,
                    )
                )
            else:
                self._expand_save_start = -1.0

        # 5. Balanced Mineral-to-Gas scaling BEFORE SpawnController:
        # Never take 3 Extractors at 21 workers OR pull 6 Drones onto Extractors #2/#3 in early ZvZ
        # while already floating 140+ gas or actively defending a Speedling flood!
        early_zvz_gas_hold = (
            self._enemy_race == Race.Zerg
            and self.ai.time < 300.0
            and (
                self.ai.vespene >= 140
                or not own_structs[UnitTypeId.ROACHWARREN]
                or (self.ai.time < 230.0 and not self._enemy_has_roaches_early)
            )
        )
        if (
            not saving_for_expand
            and not saving_for_key_tech
            and not ground_attack_home
            and not early_zvz_gas_hold
            and self.ai.vespene < 280
            and (self.ai.supply_workers >= 30 or self._enemy_has_roaches_early or enemy_air)
        ):
            if self.ai.supply_workers < 34:
                desired_gas = 2
            elif self.ai.supply_workers < 46:
                desired_gas = 3
            elif self.ai.supply_workers < 58:
                desired_gas = 5
            elif self.ai.supply_workers < 70:
                desired_gas = 7
            else:
                desired_gas = min(ready_ths + 1, 8)
            macro.add(GasBuildingController(to_count=desired_gas, max_pending=2))

        # 6. Exact Drone scaling (hard cap 74 INCLUDING gas-geyser Drones & pending eggs -> +14 army supply!)
        enemy_one_base = (
            165.0 <= self.ai.time < 340.0
            and not self.ai.mediator.get_enemy_expanded
        )
        # Never let an expansion save pulse freeze early droning between bases 3-4,
        # EXCEPT allow the bounded <=7.5s pulse to land our 3rd Hatchery promptly (~2:10) when safe!
        expand_blocks_drones = saving_for_expand and (
            len(self.ai.townhalls) + int(self.ai.structure_pending(UnitTypeId.HATCHERY)) < 3
            or self.ai.supply_workers >= 36
        )
        if not self._should_pause_droning and not expand_blocks_drones and not saving_for_key_tech:
            one_base_cap = 42 if self._enemy_race == Race.Terran else 34
            drone_cap = (
                one_base_cap
                if (enemy_one_base and self.ai.supply_army < 32)
                else 74
            )
            desired_workers = min(drone_cap, max(22, num_ths * 20))
            cur_workers = max(int(self.ai.supply_workers), self.ai.workers.amount) + int(
                cy_unit_pending(self.ai, UnitTypeId.DRONE)
            )
            if cur_workers < desired_workers:
                batch_target = min(
                    desired_workers,
                    int(self.ai.supply_workers) + min(desired_workers - cur_workers, 4),
                )
                macro.add(BuildWorkers(to_count=batch_target))

        # 7. Matchup-specific tech progression (Lair -> HydraDen -> InfestationPit -> Hive -> UltraliskCavern)
        # Pause non-critical tech & upgrades during the <=7.5s expansion pulse so Bases 4-6 actually land at 4:30-7:00!
        if not saving_for_expand:
            self._add_tech_steps(macro, own_structs)

        # 8. Upgrades BEFORE SpawnController (auto_tech_up_enabled=False so UpgradeController
        # never builds premature 2:37 Evo / 3:26 BanelingNest ahead of Lair, and never steals
        # 200g from Spire / LurkerRange / UltraliskCavern during the bounded 3c pulse!)
        if (
            self.ai.time >= 140.0
            and not saving_for_key_tech
            and not saving_for_expand
            and not saving_for_hive_tech
        ):
            macro.add(
                UpgradeController(
                    upgrade_list=self.required_upgrades,
                    base_location=self.ai.start_location,
                    auto_tech_up_enabled=False,
                )
            )

        # 8b. Versatile mid-game Burrow (100m/100g on an idle Hatchery only — never blocks Lair->Hive!)
        # In ZvT wait until 6:30 / 62w + HydraDen ready so 7:00 Bio-Tank defense army is never starved!
        burrow_time_ok = (
            (self.ai.time >= 390.0 and self.ai.supply_workers >= 62 and has_hydra)
            if self._enemy_race == Race.Terran
            else (self.ai.time >= 280.0 and self.ai.supply_workers >= 38)
        )
        if (
            burrow_time_ok
            and has_lair_or_hive
            and not self._enemy_bunker_rush
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and not saving_for_ultra
            and UpgradeId.BURROW not in self.ai.state.upgrades
            and self.ai.already_pending_upgrade(UpgradeId.BURROW) == 0
            and self.ai.can_afford(UpgradeId.BURROW)
        ):
            if idle_hatches_b := self.ai.structures(UnitTypeId.HATCHERY).ready.idle:
                idle_hatches_b.first.research(UpgradeId.BURROW)

        # 8c. Direct Spire Flyer Carapace & Attack research kick (critical vs +2/+3 Carrier Interceptors & Liberators):
        # Never let SpawnController gas burn starve +1/+2/+3 Flyer Carapace when Spire is ready & idle!
        if (
            (self._enemy_capital_air or (self._enemy_heavy_air and len(own_army[UnitTypeId.CORRUPTOR]) >= 4))
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
        ):
            idle_spires = (
                self.ai.structures(UnitTypeId.SPIRE).ready.idle
                + self.ai.structures(UnitTypeId.GREATERSPIRE).ready.idle
            )
            if idle_spires:
                flyer_priority: list[UpgradeId] = [
                    UpgradeId.ZERGFLYERARMORSLEVEL1,
                    UpgradeId.ZERGFLYERWEAPONSLEVEL1,
                ]
                if has_lair_or_hive:
                    flyer_priority.extend(
                        [
                            UpgradeId.ZERGFLYERARMORSLEVEL2,
                            UpgradeId.ZERGFLYERWEAPONSLEVEL2,
                        ]
                    )
                if has_hive:
                    flyer_priority.extend(
                        [
                            UpgradeId.ZERGFLYERARMORSLEVEL3,
                            UpgradeId.ZERGFLYERWEAPONSLEVEL3,
                        ]
                    )
                for f_upg in flyer_priority:
                    if (
                        f_upg not in self.ai.state.upgrades
                        and self.ai.already_pending_upgrade(f_upg) == 0
                    ):
                        if self.ai.can_afford(f_upg):
                            idle_spires.first.research(f_upg)
                        break

        # 9. Army production:
        # Decouple high-cost / morph tech units (Ultralisks, Infestors, Banelings) directly BEFORE
        # SpawnController so Ares SpawnController's priority-0 `break` NEVER deadlocks Hydralisk
        # production on an unaffordable 275m Ultralisk AND NEVER starves 25m/25g Banelings behind Hydras!
        has_aa_tech = any(
            s.is_ready
            for s in own_structs[UnitTypeId.HYDRALISKDEN]
            + own_structs[UnitTypeId.SPIRE]
            + own_structs[UnitTypeId.GREATERSPIRE]
        )
        has_high_tech = has_aa_tech or any(
            s.is_ready
            for s in own_structs[UnitTypeId.ULTRALISKCAVERN]
            + own_structs[UnitTypeId.ROACHWARREN]
        )
        cur_lings_total = len(own_army[UnitTypeId.ZERGLING]) + int(
            cy_unit_pending(self.ai, UnitTypeId.ZERGLING)
        )
        block_ling_waste_vs_air = (
            enemy_mostly_air
            and not has_aa_tech
            and (
                cur_lings_total >= 14
                or self.ai.minerals < 250
                or cur_queens < desired_queens
                or not lair_started
            )
        )

        used_larva_tags: set[int] = set()
        available_larvae = [l for l in self.ai.larva if l.is_idle]

        # 9a. Direct Ultralisk training (275m/200g, cap 6) — skipped in ZvP when Protoss has >= 3 Immortals!
        allow_ultras = not self._enemy_heavy_immortals
        if (
            has_cavern
            and allow_ultras
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and not block_ling_waste_vs_air
        ):
            while (
                num_ultras < 6
                and (num_hydras_total >= 5 or num_ultras < 3 or self.ai.vespene >= 350)
                and available_larvae
                and self.ai.can_afford(UnitTypeId.ULTRALISK)
            ):
                larva = available_larvae.pop(0)
                larva.train(UnitTypeId.ULTRALISK)
                used_larva_tags.add(larva.tag)
                self.ai.num_larva_left = max(0, self.ai.num_larva_left - 1)
                num_ultras += 1
        want_ultra_now = (
            has_cavern
            and allow_ultras
            and num_ultras < 6
            and (num_hydras_total >= 5 or num_ultras < 3 or self.ai.vespene >= 350)
            and bool(available_larvae)
            and self.ai.supply_left >= 6
            and self.ai.workers.amount >= 16
            and (self.ai.supply_army >= 18 or self.ai.minerals >= 150)
        )
        saving_for_ultra = want_ultra_now and self.ai.vespene >= 200 and self.ai.minerals < 275
        if (
            not saving_for_ultra
            and want_ultra_now
            and num_ultras < 4
            and 70 <= self.ai.vespene < 200
            and self.ai.time >= self._ultra_save_cd_until
        ):
            if self._ultra_save_start < 0.0:
                self._ultra_save_start = self.ai.time
            if self.ai.time - self._ultra_save_start <= 7.5:
                saving_for_ultra = True
            else:
                self._ultra_save_start = -1.0
                self._ultra_save_cd_until = self.ai.time + 10.0
        elif not want_ultra_now or self.ai.vespene >= 200:
            self._ultra_save_start = -1.0

        # 9b. Direct Infestor training (100m/150g, cap 2 at 105+ supply, 45s rebuild cooldown)
        # NEVER steal Hive gas from our first 3 Ultralisks!
        num_infestors = len(own_army[UnitTypeId.INFESTOR]) + int(
            cy_unit_pending(self.ai, UnitTypeId.INFESTOR)
        )
        if (
            has_pit
            and self.ai.supply_used >= 105
            and num_infestors < 2
            and (not has_cavern or num_ultras >= 3)
            and self.ai.time - self._last_infestor_time >= 45.0
            and available_larvae
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and not saving_for_ultra
            and not block_ling_waste_vs_air
            and self.ai.can_afford(UnitTypeId.INFESTOR)
        ):
            larva = available_larvae.pop(0)
            larva.train(UnitTypeId.INFESTOR)
            used_larva_tags.add(larva.tag)
            self.ai.num_larva_left = max(0, self.ai.num_larva_left - 1)
            self._last_infestor_time = self.ai.time

        has_lurker_den = any(s.is_ready for s in own_structs[UnitTypeId.LURKERDENMP])
        num_lurkers = (
            len(own_army[UnitTypeId.LURKERMP])
            + len(own_army[UnitTypeId.LURKERMPBURROWED])
            + len(self.ai.units(UnitTypeId.LURKERMPEGG))
        )
        want_lurkers = (
            12
            if (has_hive and self._enemy_race in {Race.Protoss, Race.Zerg})
            else (10 if has_hive else 8)
        )

        # 9b2. Direct Hive Viper training (100m/200g, cap 2 in ZvT / 3 in ZvP & ZvZ, 45s rebuild cd)
        # Runs BEFORE Lurkers/Hydras once we have >= 5 Lurkers (or >= 2 Ultras) with a brief 200g
        # gas reserve so 50-100g Hydra/Lurker morphs never starve Vipers to 0!
        num_vipers = len(own_army[UnitTypeId.VIPER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.VIPER)
        )
        viper_targets_seen = sum(
            1
            for e in self.ai.enemy_units
            if e.type_id
            in {
                UnitTypeId.SIEGETANK,
                UnitTypeId.SIEGETANKSIEGED,
                UnitTypeId.THOR,
                UnitTypeId.THORAP,
                UnitTypeId.LIBERATOR,
                UnitTypeId.LIBERATORAG,
                UnitTypeId.BATTLECRUISER,
                UnitTypeId.MEDIVAC,
                UnitTypeId.CYCLONE,
                UnitTypeId.COLOSSUS,
                UnitTypeId.IMMORTAL,
                UnitTypeId.ARCHON,
                UnitTypeId.CARRIER,
                UnitTypeId.TEMPEST,
                UnitTypeId.DISRUPTOR,
                UnitTypeId.HIGHTEMPLAR,
                UnitTypeId.LURKERMP,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.RAVAGER,
                UnitTypeId.INFESTOR,
                UnitTypeId.VIPER,
                UnitTypeId.BROODLORD,
                UnitTypeId.ULTRALISK,
                UnitTypeId.ROACH,
                UnitTypeId.HYDRALISK,
            }
        )
        high_value_viper_types = {
            UnitTypeId.SIEGETANK,
            UnitTypeId.SIEGETANKSIEGED,
            UnitTypeId.LIBERATOR,
            UnitTypeId.LIBERATORAG,
            UnitTypeId.CARRIER,
            UnitTypeId.TEMPEST,
            UnitTypeId.BATTLECRUISER,
            UnitTypeId.COLOSSUS,
        }
        siege_or_capital_seen = sum(
            1 for e in self.ai.enemy_units if e.type_id in high_value_viper_types
        )
        try:
            en_army_v = self.ai.mediator.get_enemy_army_dict
            siege_or_capital_seen = max(
                siege_or_capital_seen,
                sum(len(en_army_v[ut]) for ut in high_value_viper_types),
            )
        except Exception:
            pass
        urgent_first_viper = num_vipers == 0 and siege_or_capital_seen >= 3
        want_vipers = 3 if self._enemy_race in {Race.Protoss, Race.Zerg} else 2
        want_viper_now = (
            has_hive
            and self.ai.supply_used >= (110 if urgent_first_viper else 120)
            and num_vipers < want_vipers
            and (
                num_lurkers >= 5
                or num_ultras >= 2
                or siege_or_capital_seen >= 3
                or self.ai.time >= 540.0
            )
            and (viper_targets_seen >= 2 or siege_or_capital_seen >= 3 or self.ai.time >= 540.0)
            and self.ai.time - self._last_viper_time >= 45.0
            and bool(available_larvae)
            and self.ai.supply_left >= 3
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and (not saving_for_ultra or urgent_first_viper)
            and not block_ling_waste_vs_air
        )
        saving_for_viper = False
        if want_viper_now:
            if self.ai.can_afford(UnitTypeId.VIPER):
                larva = available_larvae.pop(0)
                larva.train(UnitTypeId.VIPER)
                used_larva_tags.add(larva.tag)
                self.ai.num_larva_left = max(0, self.ai.num_larva_left - 1)
                self._last_viper_time = self.ai.time
                num_vipers += 1
            elif self.ai.vespene >= 60 and self.ai.vespene < 200:
                saving_for_viper = True

        # 9b3. Direct Corruptor counter (150m/100g) vs Colossi, Liberators & capital air (Carriers/BCs/Tempests):
        # Runs BEFORE extra Lurkers & Ultralisk saves when Liberators/Capitals are live so 6-10 Corruptors
        # ALWAYS pop against Liberators instead of getting starved to 0!
        has_spire = any(
            s.is_ready
            for s in own_structs[UnitTypeId.SPIRE]
            + own_structs[UnitTypeId.GREATERSPIRE]
        )
        saving_for_corruptor = False
        if (
            has_spire
            and self._enemy_heavy_air
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and not saving_for_viper
        ):
            capital_air_types = {
                UnitTypeId.CARRIER,
                UnitTypeId.TEMPEST,
                UnitTypeId.BATTLECRUISER,
                UnitTypeId.MOTHERSHIP,
                UnitTypeId.BROODLORD,
            }
            lib_air_types = {UnitTypeId.LIBERATOR, UnitTypeId.LIBERATORAG}
            heavy_now = sum(
                1 for u in self.ai.enemy_units if u.type_id in HEAVY_AIR_UNITS
            )
            capital_air_now = sum(
                1 for u in self.ai.enemy_units if u.type_id in capital_air_types
            )
            lib_now = sum(
                1 for u in self.ai.enemy_units if u.type_id in lib_air_types
            )
            try:
                en_army_map = self.ai.mediator.get_enemy_army_dict
                heavy_now = max(
                    heavy_now,
                    sum(len(en_army_map[ut]) for ut in HEAVY_AIR_UNITS),
                )
                capital_air_now = max(
                    capital_air_now,
                    sum(len(en_army_map[ut]) for ut in capital_air_types),
                )
                lib_now = max(
                    lib_now,
                    sum(len(en_army_map[ut]) for ut in lib_air_types),
                )
            except Exception:
                pass
            num_corruptors = len(own_army[UnitTypeId.CORRUPTOR]) + int(
                cy_unit_pending(self.ai, UnitTypeId.CORRUPTOR)
            )
            urgent_air_corruptors = (
                (lib_now >= 2 and num_corruptors < min(6, lib_now + 2))
                or (capital_air_now >= 1 and num_corruptors < min(10, capital_air_now * 3))
            )
            if (not saving_for_ultra or urgent_air_corruptors) and (
                num_lurkers >= 4
                or not has_lurker_den
                or self.ai.vespene >= 200
                or capital_air_now >= 2
                or lib_now >= 2
            ):
                if capital_air_now >= 1:
                    want_corruptors = min(
                        24,
                        max(
                            10,
                            capital_air_now * 3
                            + max(0, heavy_now - capital_air_now) * 2,
                        ),
                    )
                elif lib_now >= 2:
                    want_corruptors = min(10, max(6, lib_now + 2))
                else:
                    want_corruptors = min(12, max(6, heavy_now * 2 + 2))
                while (
                    num_corruptors < want_corruptors
                    and available_larvae
                    and self.ai.can_afford(UnitTypeId.CORRUPTOR)
                ):
                    larva = available_larvae.pop(0)
                    larva.train(UnitTypeId.CORRUPTOR)
                    used_larva_tags.add(larva.tag)
                    self.ai.num_larva_left = max(0, self.ai.num_larva_left - 1)
                    num_corruptors += 1
                if (
                    num_corruptors < want_corruptors
                    and (capital_air_now >= 1 or heavy_now >= 2 or lib_now >= 2)
                    and (num_hydras_total >= 6 or urgent_air_corruptors)
                    and 40 <= self.ai.vespene < 100
                    and bool(available_larvae)
                ):
                    saving_for_corruptor = True

        # 9b4. Direct Lurker morphing (50m/100g from Hydralisk) across ALL matchups (ZvT, ZvP, ZvZ):
        # 10-range Seismic Spines line-splash shreds Terran Bio/Cyclones, Protoss ground, AND ZvZ Roach/Hydra!
        # Keep >= 4 Hydralisks alive for AA (or >= 3 for first 3 Lurkers if no air threats at home),
        # and NEVER morph a Hydralisk within 11 tiles of live enemy combat units!
        if (
            has_lurker_den
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and not saving_for_viper
            and not saving_for_ultra
            and not saving_for_corruptor
            and not block_ling_waste_vs_air
        ):
            if (
                num_lurkers < want_lurkers
                and self.ai.minerals >= 50
                and self.ai.vespene >= 100
                and self.ai.supply_left >= 1
            ):
                live_enemy_combat = [
                    e
                    for e in self.ai.enemy_units
                    if not e.is_memory and not e.is_structure and e.can_attack_ground
                ]
                all_cg2_hydras = [
                    u
                    for u in self.ai.mediator.get_units_from_role(
                        role=UnitRole.CONTROL_GROUP_TWO, unit_type=UnitTypeId.HYDRALISK
                    )
                    if not u.orders
                    or u.orders[0].ability.id != AbilityId.MORPH_LURKER
                ]
                min_hydra_reserve = (
                    3
                    if (
                        num_lurkers < 3
                        and not self.ai.mediator.get_main_air_threats_near_townhall
                    )
                    else 4
                )
                if len(all_cg2_hydras) > min_hydra_reserve:
                    safe_morph_hydras = [
                        u
                        for u in all_cg2_hydras
                        if not any(
                            cy_distance_to_squared(u.position, e.position) < 121.0
                            for e in live_enemy_combat
                        )
                    ]
                    safe_morph_hydras.sort(
                        key=lambda u: cy_distance_to_squared(
                            u.position, self.ai.start_location
                        )
                    )
                    morphed_lurkers = 0
                    for hydra in safe_morph_hydras:
                        if (
                            morphed_lurkers >= 3
                            or num_lurkers >= want_lurkers
                            or len(all_cg2_hydras) - morphed_lurkers <= min_hydra_reserve
                            or self.ai.minerals < 50
                            or self.ai.vespene < 100
                            or self.ai.supply_left < 1
                        ):
                            break
                        self.ai.mediator.clear_role(tag=hydra.tag)
                        self._morphing_this_frame.add(hydra.tag)
                        hydra(AbilityId.MORPH_LURKER)
                        self.ai.minerals -= 50
                        self.ai.vespene -= 100
                        num_lurkers += 1
                        morphed_lurkers += 1

        # 9c. Direct Hydralisk priority backbone (100m/50g) BEFORE Banelings:
        # Keep feeding Hydralisks up to 12 whenever Lurker Den needs Lurkers, air threatens home,
        # or we already have >= 14 Zerglings as meatshield!
        hydra_direct_cap = (
            12
            if (
                cur_lings_total >= 14
                or bool(self.ai.mediator.get_main_air_threats_near_townhall)
                or (
                    has_lurker_den
                    and num_lurkers < want_lurkers
                )
            )
            else 6
        )
        if (
            has_hydra
            and num_hydras_total < hydra_direct_cap
            and not saving_for_expand
            and not saving_for_key_tech
            and not ((saving_for_hive_tech or saving_for_viper) and num_hydras_total >= 5)
            and not saving_for_ultra
            and not saving_for_corruptor
        ):
            while (
                num_hydras_total < hydra_direct_cap
                and available_larvae
                and self.ai.can_afford(UnitTypeId.HYDRALISK)
            ):
                larva = available_larvae.pop(0)
                larva.train(UnitTypeId.HYDRALISK)
                used_larva_tags.add(larva.tag)
                self.ai.num_larva_left = max(0, self.ai.num_larva_left - 1)
                num_hydras_total += 1

        # 9c2. Direct Ravager morphing (25m/75g from Roach) vs proxy Bunkers, Siege Tanks, or Photon Cannons:
        # 9-range Corrosive Bile outranges Bunkers (6 range) and kills them in 3 Biles!
        has_rw_ready = any(s.is_ready for s in own_structs[UnitTypeId.ROACHWARREN])
        saving_for_ravager = False
        if has_rw_ready and not saving_for_corruptor and not saving_for_hive_tech:
            bile_worthy_static = sum(
                1
                for s in self.ai.enemy_structures
                if s.type_id
                in {UnitTypeId.BUNKER, UnitTypeId.PHOTONCANNON, UnitTypeId.SHIELDBATTERY}
            )
            if self._enemy_bunker_rush or bile_worthy_static >= 2:
                num_ravagers = len(own_army[UnitTypeId.RAVAGER]) + int(
                    cy_unit_pending(self.ai, UnitTypeId.RAVAGER)
                )
                want_ravagers = 4 if self._enemy_bunker_rush else 3
                avail_roaches = [
                    r
                    for r in own_army[UnitTypeId.ROACH]
                    if not r.orders
                    or r.orders[0].ability.id != AbilityId.MORPHTORAVAGER_RAVAGER
                ]
                if (
                    num_ravagers < want_ravagers
                    and avail_roaches
                    and self.ai.minerals >= 25
                    and self.ai.vespene >= 75
                    and self.ai.supply_left >= 1
                ):
                    live_en_rav = [
                        e
                        for e in self.ai.enemy_units
                        if not e.is_memory and not e.is_structure and e.can_attack_ground
                    ]
                    safe_roaches = [
                        r
                        for r in avail_roaches
                        if r.health_percentage >= 0.40
                        and not any(
                            cy_distance_to_squared(r.position, e.position) < 20.25
                            for e in live_en_rav
                        )
                    ]
                    if not safe_roaches and self._enemy_bunker_rush:
                        # Under tight ramp containment, morph our healthiest/furthest Roach anyway!
                        healthy = [r for r in avail_roaches if r.health_percentage >= 0.55]
                        if healthy:
                            safe_roaches = healthy
                    safe_roaches.sort(
                        key=lambda r: (
                            -min(
                                (cy_distance_to_squared(r.position, e.position) for e in live_en_rav),
                                default=9999.0,
                            ),
                            cy_distance_to_squared(r.position, self.ai.start_location),
                        )
                    )
                    for roach in safe_roaches[:2]:
                        if (
                            num_ravagers >= want_ravagers
                            or self.ai.minerals < 25
                            or self.ai.vespene < 75
                            or self.ai.supply_left < 1
                        ):
                            break
                        self.ai.mediator.clear_role(tag=roach.tag)
                        self._morphing_this_frame.add(roach.tag)
                        roach(AbilityId.MORPHTORAVAGER_RAVAGER)
                        self.ai.minerals -= 25
                        self.ai.vespene -= 75
                        num_ravagers += 1
                elif (
                    self._enemy_bunker_rush
                    and num_ravagers < want_ravagers
                    and avail_roaches
                    and 25 <= self.ai.vespene < 75
                    and self.ai.supply_left >= 1
                ):
                    saving_for_ravager = True

        # 9d. Direct Baneling morphing (25m/25g):
        # - Early ZvZ (< 5:30): up to 6 active / 12 total defensive Banelings (stopped immediately vs Roaches!)
        #   with 10-tile morph safety so cocoons never die to Speedlings and gas flows into Roaches/Lair/Lurkers!
        # - ZvT & ZvP: after >= 5 Hydralisks (or gas surplus), up to 14 pre-Cavern / 8 bridge vs Stim Marines.
        has_bane = any(s.is_ready for s in own_structs[UnitTypeId.BANELINGNEST])
        zvz_early_banes = (
            self._enemy_race == Race.Zerg
            and self.ai.time < 330.0
            and not self._enemy_has_roaches_early
            and self._zvz_banes_morphed_early < 12
        )
        keep_banes_for_bridge = (
            self._enemy_race == Race.Terran
            and num_ultras < 3
            and not saving_for_ultra
        )
        hydra_backbone_ok = (
            zvz_early_banes
            or not has_hydra
            or num_hydras_total >= 5
            or self.ai.vespene >= 150
        )
        if (
            has_bane
            and (lair_started or zvz_early_banes)
            and hydra_backbone_ok
            and (not has_cavern or keep_banes_for_bridge)
            and not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and not saving_for_viper
            and not saving_for_ultra
            and not saving_for_corruptor
            and not block_ling_waste_vs_air
            and (
                zvz_early_banes
                or self._enemy_race == Race.Terran
                or (self._enemy_race == Race.Protoss and self._enemy_light_heavy)
            )
        ):
            num_banes = len(own_army[UnitTypeId.BANELING]) + int(
                cy_unit_pending(self.ai, UnitTypeId.BANELING)
            )
            num_lings = len(own_army[UnitTypeId.ZERGLING])
            if zvz_early_banes:
                bane_cap = 6
            elif self._enemy_race == Race.Terran:
                bane_cap = (
                    min(8, max(4, num_lings // 5))
                    if has_cavern
                    else min(14, max(6, num_lings // 4))
                )
            else:
                bane_cap = min(10, max(4, num_lings // 5))
            if num_banes < bane_cap and self.ai.minerals >= 25 and self.ai.vespene >= 25:
                live_en_bane_check = [
                    e
                    for e in self.ai.enemy_units
                    if not e.is_memory and not e.is_structure and e.can_attack_ground
                ]
                morph_candidates = [
                    u
                    for u in self.ai.mediator.get_units_from_role(
                        role=UnitRole.CONTROL_GROUP_TWO, unit_type=UnitTypeId.ZERGLING
                    )
                    if (
                        not u.orders
                        or u.orders[0].ability.id != AbilityId.MORPHTOBANELING_BANELING
                    )
                    and not any(
                        cy_distance_to_squared(u.position, e.position) < 100.0
                        for e in live_en_bane_check
                    )
                ]
                morph_candidates.sort(
                    key=lambda u: cy_distance_to_squared(
                        u.position, self.ai.start_location
                    )
                )
                min_ling_keep = 6 if zvz_early_banes else 0
                morphed = 0
                for ling in morph_candidates:
                    if (
                        morphed >= 4
                        or num_banes >= bane_cap
                        or (zvz_early_banes and self._zvz_banes_morphed_early >= 12)
                        or num_lings - morphed <= min_ling_keep
                        or self.ai.minerals < 25
                        or self.ai.vespene < 25
                    ):
                        break
                    self.ai.mediator.clear_role(tag=ling.tag)
                    self._morphing_this_frame.add(ling.tag)
                    ling(AbilityId.MORPHTOBANELING_BANELING)
                    self.ai.minerals -= 25
                    self.ai.vespene -= 25
                    num_banes += 1
                    morphed += 1
                    if zvz_early_banes:
                        self._zvz_banes_morphed_early += 1

        # 9d. Core larva SpawnController (Hydra/Ling/Roach/Corruptor/Muta only — never deadlocked by Ultra/Bane!)
        # Pause during bounded 3c Spire/Hive-tech pulse so 200m/200g banks in ~3s; during saving_for_viper,
        # spend minerals on Zerglings only so 200g banks immediately for Hive Vipers!
        if (
            not saving_for_expand
            and not saving_for_key_tech
            and not saving_for_hive_tech
            and not saving_for_ultra
            and not block_ling_waste_vs_air
        ):
            heavy_air_ling_cap = (
                self._enemy_capital_air and has_spire and cur_lings_total >= 16
            )
            bunker_ling_cap = (
                self._enemy_bunker_rush and not has_rw_ready and cur_lings_total >= 8
            )
            if bunker_ling_cap:
                core_comp = {}
            elif saving_for_viper or saving_for_corruptor or saving_for_ravager:
                if (
                    (saving_for_corruptor and cur_lings_total >= 20)
                    or (saving_for_ravager and cur_lings_total >= 6)
                ):
                    core_comp = {}
                else:
                    core_comp = {UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0}}
            else:
                core_raw = {
                    ut: cfg
                    for ut, cfg in self.army_comp.items()
                    if ut
                    not in {
                        UnitTypeId.ULTRALISK,
                        UnitTypeId.INFESTOR,
                        UnitTypeId.BANELING,
                    }
                }
                if (
                    heavy_air_ling_cap
                    and cur_lings_total >= 20
                    and len(core_raw) > 1
                    and UnitTypeId.ZERGLING in core_raw
                ):
                    core_raw.pop(UnitTypeId.ZERGLING, None)
                core_comp = self._normalize_comp(core_raw)
            allow_freeflow = not heavy_air_ling_cap and not bunker_ling_cap and (
                (self.ai.minerals >= 950 and self.ai.vespene < 100)
                or (
                    not has_high_tech
                    and self._should_pause_droning
                    and not enemy_mostly_air
                )
                or (
                    has_high_tech
                    and self.ai.vespene < 25
                    and self.ai.minerals >= 350
                    and not enemy_mostly_air
                )
            )
            if core_comp:
                macro.add(
                    SpawnController(
                        army_composition_dict=core_comp,
                        freeflow_mode=allow_freeflow,
                        ignore_proportions_below_unit_count=8,
                        ignored_build_from_tags=used_larva_tags,
                    )
                )

        self.ai.register_behavior(macro)

    def _add_tech_steps(self, macro: MacroPlan, own_structs: dict) -> None:
        t = self.ai.time
        workers = self.ai.supply_workers

        # Always guarantee Spawning Pool exists first even if early cheese disrupted the build order
        if not own_structs[UnitTypeId.SPAWNINGPOOL] and not cy_structure_pending_ares(
            self.ai, UnitTypeId.SPAWNINGPOOL
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.SPAWNINGPOOL,
                    base_location=self.ai.start_location,
                )
            )
            return

        has_lair_started = bool(
            self.ai.structures(UnitTypeId.LAIR)
            or self.ai.structures(UnitTypeId.HIVE)
            or cy_structure_pending_ares(self.ai, UnitTypeId.LAIR)
            or cy_structure_pending_ares(self.ai, UnitTypeId.HIVE)
        )

        # Fast ZvZ Baneling Nest FIRST at 2:25 (finishes 3:08 — 30s BEFORE Atlas's 3:38 Speedlings!)
        if (
            self._enemy_race == Race.Zerg
            and t >= 145.0
            and not own_structs[UnitTypeId.BANELINGNEST]
            and not cy_structure_pending_ares(self.ai, UnitTypeId.BANELINGNEST)
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.BANELINGNEST,
                    base_location=self.ai.start_location,
                )
            )

        # Safety Roach Warren: instant in ZvZ if enemy Roaches/RW scouted, otherwise at 3:25 (AFTER
        # 2:25 BanelingNest + Queens #3/#4 so Roaches pop at 4:05 vs Atlas follow-ups & Eris Roaches!);
        # in ZvT build Roach Warren vs Hellions/Cyclones/2-Factory/1-base Terran (Phobos 1-2-1) pre-Hydra!
        has_hydra_ready_rw = any(s.is_ready for s in own_structs[UnitTypeId.HYDRALISKDEN])
        terran_one_base_mech = (
            self._enemy_race == Race.Terran
            and not has_hydra_ready_rw
            and t < 300.0
            and (
                self._enemy_bunker_rush
                or self._enemy_has_banelings_or_hellions
                or any(u.type_id == UnitTypeId.CYCLONE for u in self.ai.enemy_units)
            )
        )
        want_rw = (
            self._enemy_has_roaches_early
            or (self._enemy_race == Race.Zerg and t >= 205.0)
            or terran_one_base_mech
        )
        if (
            want_rw
            and not own_structs[UnitTypeId.ROACHWARREN]
            and not cy_structure_pending_ares(self.ai, UnitTypeId.ROACHWARREN)
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.ROACHWARREN,
                    base_location=self.ai.start_location,
                )
            )

        # Lair at ~3:35-3:55 (BEFORE Evos!), OR immediately against any air threat.
        # Guard with `not has_lair_started` AND skip spending 150m while dying to a home ground rush!
        ground_threats_tech = self.ai.mediator.get_main_ground_threats_near_townhall
        home_ground_sup_tech = sum(
            max(0.5, float(self.ai.calculate_supply_cost(u.type_id)))
            for u in ground_threats_tech
            if u.type_id not in ENEMY_WORKER_TYPES
        )
        home_ground_crisis_tech = home_ground_sup_tech >= 3.0 and self.ai.supply_army < 20
        if not has_lair_started and (
            (t >= 210.0 and workers >= 20 and not home_ground_crisis_tech)
            or self._enemy_air_active
        ):
            macro.add(
                TechUp(desired_tech=UnitTypeId.LAIR, base_location=self.ai.start_location)
            )

        enemy_one_base_early = (
            165.0 <= t < 340.0
            and not self.ai.mediator.get_enemy_expanded
            and self.ai.supply_army < 24
        )
        # Evolution Chambers: in ZvZ wait until 4:15 (AFTER BanelingNest + Queen #3 + RoachWarren!),
        # 2x ONLY AFTER Lair starts!
        evo_worker_gate = 32
        desired_evos = (
            1
            if (
                self._enemy_race == Race.Zerg
                and t >= 255.0
                and t < 320.0
                and not home_ground_crisis_tech
            )
            else (
                2
                if (
                    has_lair_started
                    and not enemy_one_base_early
                    and not home_ground_crisis_tech
                    and t >= 250.0
                    and workers >= evo_worker_gate
                )
                else 0
            )
        )
        cur_evos = len(own_structs[UnitTypeId.EVOLUTIONCHAMBER]) + self.ai.structure_pending(
            UnitTypeId.EVOLUTIONCHAMBER
        )
        if cur_evos < desired_evos and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready:
            # On cramped Mains (e.g. PylonAIE_v4 with Pool+Hydra+Lurker+Bane+Pit+Spire),
            # place Evo #2 (or Evo #1 if Main already has >= 4 tech buildings) at Natural!
            main_tech_cnt = sum(
                len(own_structs[st])
                for st in (
                    UnitTypeId.SPAWNINGPOOL,
                    UnitTypeId.HYDRALISKDEN,
                    UnitTypeId.LURKERDENMP,
                    UnitTypeId.BANELINGNEST,
                    UnitTypeId.INFESTATIONPIT,
                    UnitTypeId.SPIRE,
                    UnitTypeId.ROACHWARREN,
                    UnitTypeId.ULTRALISKCAVERN,
                )
            )
            evo_loc = (
                self.ai.mediator.get_own_nat
                if (
                    len(self.ai.townhalls.ready) >= 2
                    and (cur_evos >= 1 or main_tech_cnt >= 4)
                )
                else self.ai.start_location
            )
            macro.add(
                BuildStructure(
                    base_location=evo_loc,
                    structure_id=UnitTypeId.EVOLUTIONCHAMBER,
                    to_count=desired_evos,
                )
            )

        # Hydralisk Den FIRST (100m/100g, 29s) — start immediately once Lair finishes in ALL matchups!
        if (
            self._enemy_air_active
            or self._enemy_has_anti_air_zerg
            or t >= 250.0
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.HYDRALISKDEN,
                    base_location=self.ai.start_location,
                )
            )

        # Lurker Den right after Hydralisk Den in ALL matchups (5:05 -> Lurkers @ 6:35!):
        # 10-range Seismic Spines melt Terran Bio/Cyclones, Protoss deathballs, AND ZvZ Roach/Hydra!
        if (
            t >= 305.0
            and workers >= 26
            and any(s.is_ready for s in own_structs[UnitTypeId.HYDRALISKDEN])
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.LURKERDENMP,
                    base_location=self.ai.start_location,
                )
            )

        # Counter capital air / Colossi / Liberators with Spire, PLUS proactive 7:00 ZvP Spire
        # so hidden Fleet Beacons never catch us with a late 9:25 Spire!
        if self._enemy_heavy_air or (
            self._enemy_race == Race.Protoss and t >= 420.0 and workers >= 58
        ):
            spire_main_cnt = sum(
                len(own_structs[st])
                for st in (
                    UnitTypeId.SPAWNINGPOOL,
                    UnitTypeId.HYDRALISKDEN,
                    UnitTypeId.LURKERDENMP,
                    UnitTypeId.BANELINGNEST,
                    UnitTypeId.INFESTATIONPIT,
                    UnitTypeId.EVOLUTIONCHAMBER,
                    UnitTypeId.ROACHWARREN,
                    UnitTypeId.ULTRALISKCAVERN,
                )
            )
            spire_loc = (
                self.ai.mediator.get_own_nat
                if (
                    len(self.ai.townhalls.ready) >= 2
                    and (spire_main_cnt >= 5 or t >= 450.0)
                )
                else self.ai.start_location
            )
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.SPIRE, base_location=spire_loc
                )
            )

        # Baneling Nest vs Terran bio (AFTER Hydra Den starts so it never delays 4:45 Hydra Den!)
        # or Protoss light ground floods
        hydra_den_started = bool(
            own_structs[UnitTypeId.HYDRALISKDEN]
            or cy_structure_pending_ares(self.ai, UnitTypeId.HYDRALISKDEN)
        )
        if has_lair_started and not enemy_one_base_early and (
            (self._enemy_race == Race.Terran and t >= 285.0 and hydra_den_started)
            or (self._enemy_race == Race.Protoss and self._enemy_light_heavy and t >= 300.0)
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.BANELINGNEST,
                    base_location=self.ai.start_location,
                )
            )

        # Infestation Pit -> Hive -> Ultralisk Cavern (skip Cavern in ZvP vs >= 3 Immortals!)
        pit_worker_gate = 32
        if t >= 340.0 and workers >= pit_worker_gate:
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.INFESTATIONPIT,
                    base_location=self.ai.start_location,
                )
            )
            macro.add(
                TechUp(desired_tech=UnitTypeId.HIVE, base_location=self.ai.start_location)
            )
        if (
            not self._enemy_heavy_immortals
            and (
                self.ai.structures(UnitTypeId.HIVE).ready
                or cy_structure_pending_ares(self.ai, UnitTypeId.HIVE)
            )
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.ULTRALISKCAVERN,
                    base_location=self.ai.start_location,
                )
            )

    def _update_aggro_state(self) -> None:
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        enemy_sup = (
            enemy_state.total_combat_supply
            if enemy_state is not None
            else self.supply_enemy
        )
        own_army = self.ai.mediator.get_own_army_dict
        num_ultras = len(own_army[UnitTypeId.ULTRALISK])
        num_hydras = len(own_army[UnitTypeId.HYDRALISK])
        num_banes = len(own_army[UnitTypeId.BANELING])
        num_lurkers = len(own_army[UnitTypeId.LURKERMP]) + len(
            own_army[UnitTypeId.LURKERMPBURROWED]
        )
        if self._under_early_pressure:
            self._aggro_state = MacroAggroState.Defensive
            return
        # Cohesive wave discipline across ALL matchups (ZvT, ZvP, ZvZ):
        # NEVER trickle-feed 34-supply squads into Tanks, Protoss deathballs, or ZvZ Roach/Hydra!
        # Stage a cohesive Lurker/Hydra/Roach/Corruptor/Viper/Ultra wave, strike hard, and REGROUP!
        if self._aggro_state == MacroAggroState.Defensive:
            if (
                self.ai.supply_used >= 175
                or (num_lurkers >= 5 and self.ai.supply_army >= 50)
                or (num_ultras >= 3 and self.ai.supply_army >= 60)
                or (
                    self.ai.supply_army >= 55
                    and self.ai.supply_army >= enemy_sup * 1.25
                )
                or (
                    num_hydras >= 8
                    and num_banes >= 6
                    and self.ai.supply_army >= 48
                    and self.ai.supply_army >= enemy_sup * 1.20
                )
            ):
                self._aggro_state = MacroAggroState.Pressuring
        else:
            if (
                self.ai.supply_used < 165
                and self.ai.supply_army < max(34.0, enemy_sup * 0.90)
                and num_ultras < 3
                and num_lurkers < 4
            ):
                self._aggro_state = MacroAggroState.Defensive

    def _manage_early_drone_scout(self) -> None:
        """Early ~1:00 (60s) Drone scout vs Terran/Protoss/Random (macro_sim scout_time_sec=65s):
        1. Sweeps our own Natural/3rd perimeter (1:00-1:35) to spot 0:36 Proxy Barracks,
           1:30 Proxy Bunkers, or Proxy Gates/Cannons ~40-90s earlier -> 1:54 RoachWarren!
        2. Continues to enemy Natural (1:35-2:15) to confirm 2-base macro vs 1-base cheese,
           then returns straight to mining."""
        if self._early_drone_scout_done:
            return
        if self._enemy_race == Race.Zerg:
            self._early_drone_scout_done = True
            return
        if self.ai.time < 60.0:
            return

        # Check if enemy Natural Townhall is already confirmed (by this Drone or Overlord)
        enemy_nat = self.ai.mediator.get_enemy_nat
        if not self._early_scout_confirmed_2base and any(
            s.type_id in TOWNHALL_TYPES
            and cy_distance_to_squared(s.position, enemy_nat) <= 100.0
            for s in self.ai.enemy_structures
        ):
            self._early_scout_confirmed_2base = True

        drone = (
            self.ai.units.find_by_tag(self._early_drone_scout_tag)
            if self._early_drone_scout_tag
            else None
        )
        # Release cleanly once mission completes, proxy found, damaged, or timeout (2:35)
        if (
            self.ai.time >= 155.0
            or self._enemy_bunker_rush
            or self._early_scout_confirmed_2base
            or (drone is not None and drone.health_percentage < 0.70)
        ):
            if drone is not None:
                self.ai.mediator.assign_role(tag=drone.tag, role=UnitRole.GATHERING)
            self._early_drone_scout_tag = 0
            self._early_drone_scout_waypoints.clear()
            self._early_drone_scout_done = True
            return

        if drone is None:
            if self._early_drone_scout_tag:
                # Scout Drone died — mission over, don't sacrifice a second Drone!
                self._early_drone_scout_tag = 0
                self._early_drone_scout_waypoints.clear()
                self._early_drone_scout_done = True
                return
            if self.ai.workers.amount < 14:
                return
            candidates = [
                d
                for d in self.ai.workers
                if d.tag not in self._bunker_pull_drones
                and d.health_percentage >= 0.85
                and not d.is_carrying_resource
            ]
            if not candidates:
                candidates = [
                    d
                    for d in self.ai.workers
                    if d.tag not in self._bunker_pull_drones
                    and d.health_percentage >= 0.85
                ]
            if not candidates:
                return
            own_nat = self.ai.mediator.get_own_nat
            drone = min(
                candidates,
                key=lambda d: cy_distance_to_squared(d.position, own_nat),
            )
            self._early_drone_scout_tag = drone.tag
            self.ai.mediator.assign_role(tag=drone.tag, role=UnitRole.SCOUTING)
            # Build proxy-check perimeter + enemy Natural waypoints
            near_exps = sorted(
                self.ai.expansion_locations_list,
                key=lambda p: cy_distance_to_squared(p, own_nat),
            )
            third_spot = next(
                (
                    p
                    for p in near_exps
                    if cy_distance_to_squared(p, self.ai.start_location) > 100.0
                    and cy_distance_to_squared(p, own_nat) > 100.0
                ),
                None,
            )
            fwd_proxy_pt = Point2(
                cy_towards(own_nat, self.ai.game_info.map_center, 16.0)
            )
            wps: list[Point2] = [own_nat, fwd_proxy_pt]
            if third_spot is not None:
                wps.append(third_spot)
            wps.append(enemy_nat)
            self._early_drone_scout_waypoints = wps

        while (
            self._early_drone_scout_waypoints
            and cy_distance_to_squared(
                drone.position, self._early_drone_scout_waypoints[0]
            )
            <= 49.0
        ):
            self._early_drone_scout_waypoints.pop(0)

        if not self._early_drone_scout_waypoints:
            self.ai.mediator.assign_role(tag=drone.tag, role=UnitRole.GATHERING)
            self._early_drone_scout_tag = 0
            self._early_drone_scout_done = True
            return

        self.ai.register_behavior(
            PathUnitToTarget(
                drone,
                self.ai.mediator.get_ground_grid,
                self._early_drone_scout_waypoints[0],
                sense_danger=True,
            )
        )

    def _manage_ling_scout(self) -> None:
        """Two-stage Zergling scout & pre-Burrow expansion blocker:
        - 2:45-3:40: Send 1 Zergling to check enemy Natural (confirms 1-base vs 2-base).
        - 3:40 until Burrow completes: Repurpose up to 2 single Zerglings onto the enemy's
          closest untaken expansions (3rd/4th) to both scout expansion timing/move-outs AND
          block bases early (biting lone builder workers & evading combat escorts to return).
        - Once Burrow finishes: Hand surviving pre-Burrow blockers directly into
          `_burrow_blocker_map` so they burrow in-place immediately, and stop suiciding
          single Lings into walled-off enemy Mains."""
        if self.ai.time < 165.0:
            return

        # Once Burrow completes, hand off pre-Burrow blockers straight into burrowed blockers!
        if UpgradeId.BURROW in self.ai.state.upgrades:
            if self._ling_scout_tag:
                if self.ai.units.find_by_tag(self._ling_scout_tag) is not None:
                    self.ai.mediator.assign_role(
                        tag=self._ling_scout_tag, role=UnitRole.CONTROL_GROUP_TWO
                    )
                self._ling_scout_tag = 0
            if self._pre_burrow_blockers:
                assigned_burrow_spots = set(self._burrow_blocker_map.values())
                for tag, spot in list(self._pre_burrow_blockers.items()):
                    if (
                        self.ai.units.find_by_tag(tag) is not None
                        and len(self._burrow_blocker_map) < 3
                        and spot not in assigned_burrow_spots
                    ):
                        self._burrow_blocker_map[tag] = spot
                        assigned_burrow_spots.add(spot)
                    elif self.ai.units.find_by_tag(tag) is not None:
                        self.ai.mediator.assign_role(
                            tag=tag, role=UnitRole.CONTROL_GROUP_TWO
                        )
                self._pre_burrow_blockers.clear()
                self._pre_burrow_flee_until.clear()
            return

        # Phase 1 (2:45-3:40): 1-Ling Natural check
        if self.ai.time < 220.0:
            scout = (
                self.ai.units.find_by_tag(self._ling_scout_tag)
                if self._ling_scout_tag
                else None
            )
            if scout is None:
                if self.ai.time - self._last_ling_scout_time < 75.0:
                    return
                lings = self.ai.mediator.get_units_from_role(
                    role=UnitRole.CONTROL_GROUP_TWO, unit_type=UnitTypeId.ZERGLING
                )
                if len(lings) < 4:
                    return
                scout = lings.closest_to(self.ai.enemy_start_locations[0])
                self._ling_scout_tag = scout.tag
                self._last_ling_scout_time = self.ai.time
                self.ai.mediator.assign_role(tag=scout.tag, role=UnitRole.SCOUTING)

            target = self.ai.mediator.get_enemy_nat
            if (
                cy_distance_to_squared(scout.position, target) < 36.0
                or self.ai.time - self._last_ling_scout_time > 35.0
            ):
                self.ai.mediator.assign_role(
                    tag=scout.tag, role=UnitRole.CONTROL_GROUP_TWO
                )
                self._ling_scout_tag = 0
            else:
                self.ai.register_behavior(
                    PathUnitToTarget(
                        scout,
                        self.ai.mediator.get_ground_grid,
                        target,
                        sense_danger=True,
                    )
                )
            return

        # Release early Natural scout cleanly once Phase 2 (3:40+) begins
        if self._ling_scout_tag:
            if self.ai.units.find_by_tag(self._ling_scout_tag) is not None:
                self.ai.mediator.assign_role(
                    tag=self._ling_scout_tag, role=UnitRole.CONTROL_GROUP_TWO
                )
            self._ling_scout_tag = 0

        # Phase 2 (3:40 until Burrow finishes): up to 2 pre-Burrow expansion-blocker & spotter Lings
        all_ths = list(self.ai.townhalls) + list(
            self.ai.enemy_structures(TOWNHALL_TYPES)
        )
        lost_any = False
        for tag in list(self._pre_burrow_blockers.keys()):
            ling = self.ai.units.find_by_tag(tag)
            if ling is None:
                self._pre_burrow_blockers.pop(tag, None)
                self._pre_burrow_flee_until.pop(tag, None)
                lost_any = True
                continue
            spot = self._pre_burrow_blockers[tag]
            if any(cy_distance_to_squared(th.position, spot) < 36.0 for th in all_ths):
                self._pre_burrow_blockers.pop(tag, None)
                self._pre_burrow_flee_until.pop(tag, None)
                self.ai.mediator.assign_role(tag=tag, role=UnitRole.CONTROL_GROUP_TWO)

        assign_cd = 2.5 if lost_any else 10.0
        if (
            len(self._pre_burrow_blockers) < 2
            and not self._under_early_pressure
            and self.ai.time - self._last_pre_burrow_assign >= assign_cd
        ):
            enemy_main = self.ai.enemy_start_locations[0]
            assigned_spots = set(self._pre_burrow_blockers.values())
            enemy_exps = sorted(
                self.ai.expansion_locations_list,
                key=lambda p: cy_distance_to_squared(p, enemy_main),
            )[1:5]
            untaken = [
                p
                for p in enemy_exps
                if p not in assigned_spots
                and not any(
                    cy_distance_to_squared(th.position, p) < 36.0 for th in all_ths
                )
            ]
            if untaken:
                main_lings = [
                    u
                    for u in self.ai.mediator.get_units_from_role(
                        role=UnitRole.CONTROL_GROUP_TWO, unit_type=UnitTypeId.ZERGLING
                    )
                    if u.tag not in self._pre_burrow_blockers
                ]
                if len(main_lings) >= 6:
                    target_spot = untaken[0]
                    chosen = min(
                        main_lings,
                        key=lambda l: cy_distance_to_squared(l.position, target_spot),
                    )
                    self._pre_burrow_blockers[chosen.tag] = target_spot
                    self._last_pre_burrow_assign = self.ai.time
                    self.ai.mediator.clear_role(tag=chosen.tag)

        if not self._pre_burrow_blockers:
            return

        en_combat_now = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_structure
            and e.can_attack_ground
            and e.type_id not in ENEMY_WORKER_TYPES
        ]
        en_workers_now = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and e.type_id in ENEMY_WORKER_TYPES
        ]
        grid = self.ai.mediator.get_ground_grid
        for tag, spot in list(self._pre_burrow_blockers.items()):
            ling = self.ai.units.find_by_tag(tag)
            if ling is None:
                continue
            threat_near = any(
                cy_distance_to_squared(ling.position, e.position) < 56.25
                for e in en_combat_now
            )
            if threat_near:
                self._pre_burrow_flee_until[tag] = self.ai.time + 7.0
            if self.ai.time < self._pre_burrow_flee_until.get(tag, 0.0):
                flee_pt = Point2(cy_towards(spot, self.ai.start_location, 9.0))
                m = CombatManeuver()
                m.add(KeepUnitSafe(ling, grid))
                m.add(
                    PathUnitToTarget(
                        ling, grid, flee_pt, success_at_distance=2.0, sense_danger=True
                    )
                )
                self.ai.register_behavior(m)
                continue
            # Bite a lone builder worker trying to lay down the expansion, then re-center on spot!
            builders = [
                w
                for w in en_workers_now
                if cy_distance_to_squared(w.position, spot) <= 25.0
            ]
            if builders:
                closest_w = min(
                    builders,
                    key=lambda w: cy_distance_to_squared(ling.position, w.position),
                )
                ling.attack(closest_w)
            elif cy_distance_to_squared(ling.position, spot) > 1.5:
                m = CombatManeuver()
                m.add(KeepUnitSafe(ling, grid))
                m.add(
                    PathUnitToTarget(
                        ling, grid, spot, success_at_distance=0.5, sense_danger=True
                    )
                )
                self.ai.register_behavior(m)

    def _manage_burrow_exp_blockers(self) -> None:
        """Eris-style offensive burrowed-Zergling expansion blocking:
        Once Burrow finishes, dispatch up to 3 single Zerglings to burrow on the enemy's
        closest untaken Natural/3rd/4th/5th expansion sites to delay their economy."""
        if UpgradeId.BURROW not in self.ai.state.upgrades:
            return

        all_ths = list(self.ai.townhalls) + list(
            self.ai.enemy_structures(TOWNHALL_TYPES)
        )
        static_det_pos = [
            s.position
            for s in self.ai.enemy_structures
            if not s.is_memory
            and s.is_ready
            and s.type_id
            in {
                UnitTypeId.MISSILETURRET,
                UnitTypeId.PHOTONCANNON,
                UnitTypeId.SPORECRAWLER,
            }
        ]
        # Clean dead blockers (queue instant replacement on lost spot!) or release occupied spots
        for tag in list(self._burrow_blocker_map.keys()):
            ling = self.ai.units.find_by_tag(tag)
            if ling is None:
                lost_spot = self._burrow_blocker_map.pop(tag, None)
                self._burrow_blocker_flee_until.pop(tag, None)
                if (
                    lost_spot is not None
                    and self.ai.time >= self._burrow_blocker_spot_cd.get(lost_spot, 0.0)
                ):
                    self._burrow_blocker_reclaim_spots[lost_spot] = self.ai.time
                    self._burrow_blocker_spot_cd[lost_spot] = self.ai.time + 15.0
                continue
            spot = self._burrow_blocker_map[tag]
            if any(cy_distance_to_squared(th.position, spot) < 36.0 for th in all_ths):
                if ling.type_id == UnitTypeId.ZERGLINGBURROWED:
                    ling(AbilityId.BURROWUP_ZERGLING)
                self._burrow_blocker_map.pop(tag, None)
                self._burrow_blocker_flee_until.pop(tag, None)
                self._burrow_blocker_reclaim_spots.pop(spot, None)

        # Prune occupied, static-detector-covered, or stale (>25s) reclaim spots
        assigned_spots = set(self._burrow_blocker_map.values())
        valid_reclaim_spots: list[Point2] = []
        for sp, lost_t in list(self._burrow_blocker_reclaim_spots.items()):
            occupied = sp in assigned_spots or any(
                cy_distance_to_squared(th.position, sp) < 36.0 for th in all_ths
            )
            turret_guarded = any(
                cy_distance_to_squared(dp, sp) < 132.25 for dp in static_det_pos
            )
            if occupied or turret_guarded or self.ai.time - lost_t > 25.0:
                self._burrow_blocker_reclaim_spots.pop(sp, None)
            else:
                valid_reclaim_spots.append(sp)

        # Assign a new Zergling (up to 3 active): 1.5s rapid-replacement cooldown when a blocker
        # falls so a fresh Speedling reasserts the expansion before a base lands (12s normal)!
        assign_cd = 1.5 if valid_reclaim_spots else 12.0
        min_ling_pool = 4 if valid_reclaim_spots else 8
        if (
            len(self._burrow_blocker_map) < 3
            and not self._under_early_pressure
            and self.ai.time - self._last_burrow_assign >= assign_cd
        ):
            enemy_main = self.ai.enemy_start_locations[0]
            enemy_exps = sorted(
                self.ai.expansion_locations_list,
                key=lambda p: cy_distance_to_squared(p, enemy_main),
            )[1:5]
            untaken_enemy_exps = [
                p
                for p in enemy_exps
                if p not in assigned_spots
                and p not in valid_reclaim_spots
                and not any(
                    cy_distance_to_squared(th.position, p) < 36.0 for th in all_ths
                )
                and not any(
                    cy_distance_to_squared(dp, p) < 132.25 for dp in static_det_pos
                )
            ]
            ordered_spots = valid_reclaim_spots + untaken_enemy_exps
            if ordered_spots:
                main_lings = [
                    u
                    for u in self.ai.mediator.get_units_from_role(
                        role=UnitRole.CONTROL_GROUP_TWO, unit_type=UnitTypeId.ZERGLING
                    )
                    if u.tag not in self._burrow_blocker_map
                ]
                if len(main_lings) >= min_ling_pool:
                    target_spot = ordered_spots[0]
                    chosen = min(
                        main_lings,
                        key=lambda l: cy_distance_to_squared(l.position, target_spot),
                    )
                    self._burrow_blocker_map[chosen.tag] = target_spot
                    self._burrow_blocker_reclaim_spots.pop(target_spot, None)
                    self._last_burrow_assign = self.ai.time
                    self.ai.mediator.clear_role(tag=chosen.tag)

        if not self._burrow_blocker_map:
            return

        DETECTOR_UNIT_TYPES = {
            UnitTypeId.OBSERVER,
            UnitTypeId.RAVEN,
            UnitTypeId.OVERSEER,
        }
        DETECTOR_STRUCT_TYPES = {
            UnitTypeId.MISSILETURRET,
            UnitTypeId.PHOTONCANNON,
            UnitTypeId.SPORECRAWLER,
        }
        en_det_pos = [
            e.position
            for e in self.ai.enemy_units
            if not e.is_memory and e.type_id in DETECTOR_UNIT_TYPES
        ] + [
            s.position
            for s in self.ai.enemy_structures
            if not s.is_memory and s.is_ready and s.type_id in DETECTOR_STRUCT_TYPES
        ]
        en_combat_now = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_structure
            and e.can_attack_ground
            and e.type_id not in ENEMY_WORKER_TYPES
        ]
        grid = self.ai.mediator.get_ground_grid
        for tag, spot in list(self._burrow_blocker_map.items()):
            ling = self.ai.units.find_by_tag(tag)
            if ling is None:
                self._burrow_blocker_map.pop(tag, None)
                self._burrow_blocker_flee_until.pop(tag, None)
                continue
            detected_now = getattr(ling, "is_revealed", False) or any(
                cy_distance_to_squared(ling.position, dp) < 132.25
                for dp in en_det_pos
            )
            threat_near = any(
                cy_distance_to_squared(ling.position, e.position) < 100.0
                for e in en_combat_now
            )
            if detected_now and threat_near:
                # Scan/Observer/Overseer + clearing units arrived -> unburrow & flee 14s (outlasts 12s Scan!)
                self._burrow_blocker_flee_until[tag] = self.ai.time + 14.0
                if ling.type_id == UnitTypeId.ZERGLINGBURROWED:
                    ling(AbilityId.BURROWUP_ZERGLING)
                    continue
            if self.ai.time < self._burrow_blocker_flee_until.get(tag, 0.0):
                if ling.type_id == UnitTypeId.ZERGLINGBURROWED:
                    ling(AbilityId.BURROWUP_ZERGLING)
                else:
                    flee_pt = Point2(
                        cy_towards(spot, self.ai.start_location, 16.0)
                    )
                    self.ai.register_behavior(
                        PathUnitToTarget(
                            ling,
                            grid,
                            flee_pt,
                            success_at_distance=3.0,
                            sense_danger=True,
                        )
                    )
                continue
            if ling.type_id == UnitTypeId.ZERGLINGBURROWED:
                continue
            if cy_distance_to_squared(ling.position, spot) <= 1.44:
                if not detected_now:
                    ling(AbilityId.BURROWDOWN_ZERGLING)
                else:
                    self._burrow_blocker_flee_until[tag] = self.ai.time + 10.0
            else:
                self.ai.register_behavior(
                    PathUnitToTarget(
                        ling,
                        grid,
                        spot,
                        success_at_distance=0.8,
                        sense_danger=True,
                    )
                )

    def _handle_early_bunker_rush(self) -> None:
        """Early Drone pull vs UNESCORTED proxy constructing Bunkers / Photon Cannons (t < 130s):
        Pull up to 4 healthy Drones ONLY if < 2 enemy Marines and 0 finished Bunkers are nearby
        (never feed 11 Drones into Marines + finished Bunker -> rush 1:55 RoachWarren/Ravagers instead!)."""
        finished_bunkers = [
            s
            for s in self.ai.enemy_structures
            if not s.is_memory and s.is_ready and s.type_id == UnitTypeId.BUNKER
        ]
        live_marines = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and e.type_id in {UnitTypeId.MARINE, UnitTypeId.MARAUDER, UnitTypeId.REAPER}
        ]
        unfinished_proxies = [
            s
            for s in self.ai.enemy_structures
            if not s.is_memory
            and not s.is_ready
            and s.type_id in {UnitTypeId.BUNKER, UnitTypeId.PHOTONCANNON}
            and cy_distance_to_squared(s.position, self.ai.start_location) <= 2025.0
            and sum(
                1
                for m in live_marines
                if cy_distance_to_squared(m.position, s.position) <= 100.0
            )
            < 2
            and not any(
                cy_distance_to_squared(fb.position, s.position) <= 100.0
                for fb in finished_bunkers
            )
        ]
        if self.ai.time >= 130.0 or not unfinished_proxies:
            if self._bunker_pull_drones:
                for tag in list(self._bunker_pull_drones):
                    if self.ai.units.find_by_tag(tag) is not None:
                        self.ai.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._bunker_pull_drones.clear()
            return

        # Drop dead or low-HP pulled Drones back to mining
        for tag in list(self._bunker_pull_drones):
            d = self.ai.units.find_by_tag(tag)
            if d is None or d.health_percentage < 0.35:
                if d is not None:
                    self.ai.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._bunker_pull_drones.discard(tag)

        want_pull = min(8, len(unfinished_proxies) * 4)
        primary_bunker = min(
            unfinished_proxies,
            key=lambda s: cy_distance_to_squared(s.position, self.ai.start_location),
        )
        if len(self._bunker_pull_drones) < want_pull:
            avail_drones = [
                d
                for d in self.ai.workers
                if d.tag not in self._bunker_pull_drones
                and d.health_percentage >= 0.65
                and not d.is_carrying_resource
            ]
            if len(avail_drones) < want_pull - len(self._bunker_pull_drones):
                avail_drones = [
                    d
                    for d in self.ai.workers
                    if d.tag not in self._bunker_pull_drones
                    and d.health_percentage >= 0.65
                ]
            avail_drones.sort(
                key=lambda d: cy_distance_to_squared(d.position, primary_bunker.position)
            )
            # Keep at least 6 Drones mining!
            max_can_pull = max(0, self.ai.workers.amount - 6)
            need_more = min(want_pull - len(self._bunker_pull_drones), max_can_pull)
            for d in avail_drones[:need_more]:
                self._bunker_pull_drones.add(d.tag)
                self.ai.mediator.assign_role(tag=d.tag, role=UnitRole.DEFENDING)

        builder_scvs = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and e.type_id in {UnitTypeId.SCV, UnitTypeId.PROBE}
            and any(
                cy_distance_to_squared(e.position, b.position) <= 16.0
                for b in unfinished_proxies
            )
        ]
        for tag in list(self._bunker_pull_drones):
            d = self.ai.units.find_by_tag(tag)
            if d is None:
                self._bunker_pull_drones.discard(tag)
                continue
            tgt = (
                cy_closest_to(d.position, builder_scvs)
                if builder_scvs
                else cy_closest_to(d.position, unfinished_proxies)
            )
            d.attack(tgt)

    def _manage_burrow_tactics(self) -> set[int]:
        """Versatile mid/late-game Burrow survival micro:
        1) Harassed Drones burrow when damaged under raids (Hellions/Banshees/Oracles/Zealots)
           if undetected, then auto-unburrow once enemies clear or if revealed.
        2) Low-HP Roaches/Ravagers/Infestors/Hydralisks burrow to dodge lethal focus-fire &
           regenerate HP (10 HP/s on Roaches!) when undetected, then auto-unburrow once healed,
           safe, or revealed by a detector.
        Returns tags of units actively burrowing this frame so `_micro()` does not overwrite them."""
        handled: set[int] = set()
        if UpgradeId.BURROW not in self.ai.state.upgrades:
            return handled

        DETECTOR_UNIT_TYPES = {
            UnitTypeId.OBSERVER,
            UnitTypeId.RAVEN,
            UnitTypeId.OVERSEER,
        }
        DETECTOR_STRUCT_TYPES = {
            UnitTypeId.MISSILETURRET,
            UnitTypeId.PHOTONCANNON,
            UnitTypeId.SPORECRAWLER,
        }
        enemy_detectors = [
            e.position
            for e in self.ai.enemy_units
            if not e.is_memory and e.type_id in DETECTOR_UNIT_TYPES
        ] + [
            s.position
            for s in self.ai.enemy_structures
            if not s.is_memory and s.is_ready and s.type_id in DETECTOR_STRUCT_TYPES
        ]
        enemy_attackers = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_structure
            and e.can_attack_ground
            and e.type_id not in ENEMY_WORKER_TYPES
        ]

        def is_detected(u: Unit) -> bool:
            if getattr(u, "is_revealed", False):
                return True
            return any(
                cy_distance_to_squared(u.position, dp) < 132.25
                for dp in enemy_detectors
            )

        # 1. Drone raid-survival burrow & fast auto-unburrow (minimize lost mining time!)
        friendly_combat = [
            u
            for u in self.ai.units
            if u.type_id
            in {
                UnitTypeId.ZERGLING,
                UnitTypeId.BANELING,
                UnitTypeId.ROACH,
                UnitTypeId.RAVAGER,
                UnitTypeId.HYDRALISK,
                UnitTypeId.LURKERMP,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.ULTRALISK,
                UnitTypeId.QUEEN,
            }
        ]
        if enemy_attackers:
            for d in self.ai.workers:
                if (
                    d.health_percentage < 0.45
                    and self.ai.time >= self._burrow_reenter_cd.get(d.tag, 0.0)
                    and not is_detected(d)
                    and any(
                        cy_distance_to_squared(d.position, e.position) < 30.25
                        for e in enemy_attackers
                    )
                ):
                    d(AbilityId.BURROWDOWN_DRONE)
                    self._burrow_enter_time[d.tag] = self.ai.time
                    handled.add(d.tag)

        for bd in self.ai.units(UnitTypeId.DRONEBURROWED):
            dur_d = self.ai.time - self._burrow_enter_time.setdefault(
                bd.tag, self.ai.time
            )
            danger_near = any(
                cy_distance_to_squared(bd.position, e.position) < 49.0
                for e in enemy_attackers
            )
            immediate_threat = any(
                cy_distance_to_squared(bd.position, e.position) < 20.25
                for e in enemy_attackers
            )
            defenders_here = (
                sum(
                    1
                    for a in friendly_combat
                    if cy_distance_to_squared(bd.position, a.position) < 64.0
                )
                >= 2
            )
            if (
                not danger_near
                or is_detected(bd)
                or (defenders_here and not immediate_threat)
                or (dur_d >= 5.0 and not immediate_threat)
            ):
                bd(AbilityId.BURROWUP_DRONE)
                self._burrow_enter_time.pop(bd.tag, None)
                self._burrow_reenter_cd[bd.tag] = self.ai.time + 12.0
            handled.add(bd.tag)

        # 2. Tactical low-HP burrow-dodge & dynamic early unburrow (NEVER a rigid HP stall,
        # NEVER strand slow-regen Hydralisks underground, NEVER isolate teammates!):
        # - Roaches (10 HP/s burrow regen): brief 2.5-6.5s dodge/heal, capped at <=35% of local squad!
        # - Ravagers (100g): brief 2.5-4.0s target-lock break only (slow regen -> pop back up quickly!)
        # - Infestors (150g): burrow & slip underground toward safety, max 9.0s.
        BURROW_DOWN_RULES: dict[UnitTypeId, tuple[float, AbilityId]] = {
            UnitTypeId.ROACH: (0.32, AbilityId.BURROWDOWN_ROACH),
            UnitTypeId.RAVAGER: (0.28, AbilityId.BURROWDOWN_RAVAGER),
            UnitTypeId.INFESTOR: (0.40, AbilityId.BURROWDOWN_INFESTOR),
        }
        # (target_hp, max_burrow_sec, unburrow_ability)
        BURROW_UP_RULES: dict[UnitTypeId, tuple[float, float, AbilityId]] = {
            UnitTypeId.ROACHBURROWED: (0.58, 6.5, AbilityId.BURROWUP_ROACH),
            UnitTypeId.RAVAGERBURROWED: (0.45, 4.0, AbilityId.BURROWUP_RAVAGER),
            UnitTypeId.INFESTORBURROWED: (0.62, 9.0, AbilityId.BURROWUP_INFESTOR),
            UnitTypeId.HYDRALISKBURROWED: (0.0, 0.0, AbilityId.BURROWUP_HYDRALISK),
        }
        burrowed_combat_now = [
            u
            for u in self.ai.units
            if u.type_id
            in {
                UnitTypeId.ROACHBURROWED,
                UnitTypeId.RAVAGERBURROWED,
                UnitTypeId.INFESTORBURROWED,
            }
            and u.tag != self._burrow_infestor_flank_tag
        ]
        newly_burrowed_pos: list[Point2] = []
        townhalls_list = list(getattr(self.ai, "townhalls", []))
        for u in self.ai.units:
            if u.tag == self._burrow_infestor_flank_tag:
                continue
            tid = u.type_id
            if tid in BURROW_DOWN_RULES:
                down_hp, down_ab = BURROW_DOWN_RULES[tid]
                if (
                    u.health_percentage < down_hp
                    and self.ai.time >= self._burrow_reenter_cd.get(u.tag, 0.0)
                    and enemy_attackers
                    and not is_detected(u)
                    and any(
                        cy_distance_to_squared(u.position, e.position) < 72.25
                        for e in enemy_attackers
                    )
                ):
                    if tid != UnitTypeId.INFESTOR:
                        # Keep >=65% of nearby combat squad standing so teammates aren't abandoned!
                        allies_here = sum(
                            1
                            for a in friendly_combat
                            if cy_distance_to_squared(u.position, a.position) < 100.0
                        )
                        burrowed_here = sum(
                            1
                            for b in burrowed_combat_now
                            if cy_distance_to_squared(u.position, b.position) < 100.0
                        ) + sum(
                            1
                            for bp in newly_burrowed_pos
                            if cy_distance_to_squared(u.position, bp) < 100.0
                        )
                        if burrowed_here + 1 > max(1, int((allies_here + burrowed_here) * 0.35)):
                            continue
                    u(down_ab)
                    self._burrow_enter_time[u.tag] = self.ai.time
                    newly_burrowed_pos.append(u.position)
                    handled.add(u.tag)
            elif tid in BURROW_UP_RULES:
                up_hp, max_dur, up_ab = BURROW_UP_RULES[tid]
                dur = self.ai.time - self._burrow_enter_time.setdefault(
                    u.tag, self.ai.time
                )
                enemies_near = sum(
                    1
                    for e in enemy_attackers
                    if cy_distance_to_squared(u.position, e.position) < 132.25
                )
                allies_close = sum(
                    1
                    for a in friendly_combat
                    if cy_distance_to_squared(u.position, a.position) < 72.25
                )
                allies_moving_away = allies_close == 0 and any(
                    cy_distance_to_squared(u.position, a.position) < 484.0
                    for a in friendly_combat
                )
                defending_th = any(
                    cy_distance_to_squared(u.position, th.position) < 256.0
                    for th in townhalls_list
                )
                # Pop back up early if: healed, max duration hit, fight moved on, detected,
                # army leaving us behind (anti-isolation), OR allies need our DPS after 2.5s target break!
                need_dps_support = (
                    tid in {UnitTypeId.ROACHBURROWED, UnitTypeId.RAVAGERBURROWED}
                    and dur >= 2.5
                    and (defending_th or (0 < allies_close < enemies_near))
                )
                should_unburrow = (
                    u.health_percentage >= up_hp
                    or dur >= max_dur
                    or enemies_near == 0
                    or is_detected(u)
                    or (dur >= 2.0 and allies_moving_away)
                    or need_dps_support
                )
                if should_unburrow:
                    u(up_ab)
                    self._burrow_enter_time.pop(u.tag, None)
                    self._burrow_reenter_cd[u.tag] = self.ai.time + 12.0
                elif tid == UnitTypeId.INFESTORBURROWED and u.tag != self._burrow_infestor_flank_tag:
                    # Non-flanking burrowed Infestors slip safely underground toward home while healing!
                    u.move(self.ai.start_location)
                handled.add(u.tag)

        # 3. Burrowed Baneling Landmine Scouts (up to 2 on key attack lanes / enemy expansion paths):
        # Detonate instantaneously via EXPLODE_EXPLODE (zero unburrow delay!) when >=3 enemy ground
        # units or >=2 light units/workers walk over the 2.2-tile splash radius!
        live_en_ground = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and not e.is_flying and not e.is_structure
        ]
        for bbane in self.ai.units(UnitTypeId.BANELINGBURROWED):
            in_splash = [
                e
                for e in live_en_ground
                if cy_distance_to_squared(bbane.position, e.position) <= 5.29
            ]
            light_or_workers = sum(
                1
                for e in in_splash
                if e.is_light or e.type_id in ENEMY_WORKER_TYPES
            )
            if (
                len(in_splash) >= 3
                or light_or_workers >= 2
                or (is_detected(bbane) and len(in_splash) >= 1)
            ):
                bbane(AbilityId.EXPLODE_EXPLODE)
                self._burrow_bane_mines.pop(bbane.tag, None)
            handled.add(bbane.tag)

        # Clean dead mine tags & assign up to 2 single Baneling scouts/mines on choke & expansion paths
        for tag in list(self._burrow_bane_mines.keys()):
            if self.ai.units.find_by_tag(tag) is None:
                self._burrow_bane_mines.pop(tag, None)

        if (
            len(self._burrow_bane_mines) < 2
            and not self._under_early_pressure
            and self.ai.time - self._last_bane_mine_assign >= 25.0
        ):
            cg2_banes = [
                b
                for b in self.ai.mediator.get_units_from_role(
                    role=UnitRole.CONTROL_GROUP_TWO, unit_type=UnitTypeId.BANELING
                )
                if b.tag not in self._burrow_bane_mines
            ]
            if len(cg2_banes) >= 5:
                enemy_main = self.ai.enemy_start_locations[0]
                enemy_nat = self.ai.mediator.get_enemy_nat
                map_mid = self.ai.game_info.map_center
                lane_mid = Point2(
                    ((enemy_nat.x + map_mid.x) * 0.5, (enemy_nat.y + map_mid.y) * 0.5)
                )
                enemy_exps = sorted(
                    self.ai.expansion_locations_list,
                    key=lambda p: cy_distance_to_squared(p, enemy_main),
                )
                mine_spots = [lane_mid]
                if len(enemy_exps) > 2:
                    mine_spots.append(enemy_exps[2])
                used_spots = set(self._burrow_bane_mines.values())
                free_spots = [p for p in mine_spots if p not in used_spots]
                if free_spots:
                    target_spot = free_spots[0]
                    chosen_b = min(
                        cg2_banes,
                        key=lambda b: cy_distance_to_squared(b.position, target_spot),
                    )
                    self._burrow_bane_mines[chosen_b.tag] = target_spot
                    self._last_bane_mine_assign = self.ai.time
                    self.ai.mediator.clear_role(tag=chosen_b.tag)

        if self._burrow_bane_mines:
            ground_grid = self.ai.mediator.get_ground_grid
            for tag, spot in list(self._burrow_bane_mines.items()):
                bane = self.ai.units.find_by_tag(tag)
                if bane is None:
                    self._burrow_bane_mines.pop(tag, None)
                    continue
                handled.add(bane.tag)
                if bane.type_id == UnitTypeId.BANELINGBURROWED:
                    continue
                if cy_distance_to_squared(bane.position, spot) <= 2.25:
                    bane(AbilityId.BURROWDOWN_BANELING)
                else:
                    self.ai.register_behavior(
                        PathUnitToTarget(
                            bane,
                            ground_grid,
                            spot,
                            success_at_distance=1.0,
                            sense_danger=True,
                        )
                    )

        # 4. Burrowed Infestor Flanks (leverages native burrowed movement -> flank Fungal Growth!):
        # Keep 1 Infestor with main army when >= 2 Infestors exist; send 1 underground along a flank
        # to ambush enemy clumps (>= 4 units) or mineral lines (>= 5 workers), then re-burrow & escape!
        flanker = (
            self.ai.units.find_by_tag(self._burrow_infestor_flank_tag)
            if self._burrow_infestor_flank_tag
            else None
        )
        if flanker is None:
            self._burrow_infestor_flank_tag = 0
            all_infs = [
                u
                for u in self.ai.units
                if u.type_id in {UnitTypeId.INFESTOR, UnitTypeId.INFESTORBURROWED}
            ]
            if len(all_infs) >= 2:
                ready_infs = [
                    u
                    for u in all_infs
                    if u.energy >= 75 and u.health_percentage >= 0.70
                ]
                if ready_infs:
                    chosen_inf = max(ready_infs, key=lambda u: u.energy)
                    self._burrow_infestor_flank_tag = chosen_inf.tag
                    self.ai.mediator.clear_role(tag=chosen_inf.tag)
                    flanker = chosen_inf

        if flanker is not None:
            handled.add(flanker.tag)
            all_live_en = [
                e for e in self.ai.enemy_units if not e.is_memory and not e.is_structure
            ]
            best_clump: Point2 | None = None
            best_clump_cnt = 0
            for e in all_live_en:
                cnt = sum(
                    1
                    for o in all_live_en
                    if cy_distance_to_squared(e.position, o.position) <= 20.25
                )
                if cnt > best_clump_cnt:
                    best_clump_cnt = cnt
                    best_clump = e.position
            if best_clump_cnt < 4:
                best_clump = None

            if flanker.type_id == UnitTypeId.INFESTOR:
                if (
                    self.ai.time < self._burrow_infestor_popup_until
                    and flanker.energy >= 75
                    and best_clump is not None
                    and cy_distance_to_squared(flanker.position, best_clump) <= 100.0
                ):
                    flanker(AbilityId.FUNGALGROWTH_FUNGALGROWTH, best_clump)
                elif not is_detected(flanker):
                    flanker(AbilityId.BURROWDOWN_INFESTOR)
                else:
                    flanker.move(self.ai.start_location)
            else:
                # Currently INFESTORBURROWED: move underground!
                if is_detected(flanker) or flanker.health_percentage < 0.50 or flanker.energy < 75:
                    flanker.move(self.ai.start_location)
                elif (
                    best_clump is not None
                    and cy_distance_to_squared(flanker.position, best_clump) <= 90.25
                ):
                    self._burrow_infestor_popup_until = self.ai.time + 3.5
                    flanker(AbilityId.BURROWUP_INFESTOR)
                elif best_clump is not None:
                    # Approach along a perpendicular flank (8.5 tiles offset) to stay off main army axis
                    dx = best_clump.x - self.ai.start_location.x
                    dy = best_clump.y - self.ai.start_location.y
                    dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
                    pa = self.ai.game_info.playable_area
                    fx = max(pa.x + 2.0, min(pa.right - 2.0, best_clump.x + (-dy / dist) * 8.5))
                    fy = max(pa.y + 2.0, min(pa.top - 2.0, best_clump.y + (dx / dist) * 8.5))
                    flanker.move(Point2((fx, fy)))
                else:
                    enemy_nat = self.ai.mediator.get_enemy_nat
                    flanker.move(enemy_nat)

        # 5. Burrowed Zergling Runby & Mineral-Line Hide-and-Re-Raid:
        # When HARASSING_LINGS raid an enemy mineral line and undetected defenders show up,
        # burrow in place instead of dying -> pop back up to slaughter workers a 2nd time once defenders leave!
        enemy_ths_live = [
            s
            for s in self.ai.enemy_structures
            if not s.is_memory and s.type_id in TOWNHALL_TYPES
        ]
        enemy_workers_live = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and e.type_id in ENEMY_WORKER_TYPES
        ]
        runby_now = self.ai.mediator.get_units_from_role(
            role=UnitRole.HARASSING_LINGS
        )
        for rl in runby_now:
            if rl.type_id != UnitTypeId.ZERGLING:
                continue
            if self.ai.time < self._burrow_reenter_cd.get(rl.tag, 0.0) or is_detected(rl):
                continue
            near_enemy_econ = any(
                cy_distance_to_squared(rl.position, th.position) <= 196.0
                for th in enemy_ths_live
            ) or any(
                cy_distance_to_squared(rl.position, w.position) <= 81.0
                for w in enemy_workers_live
            )
            if not near_enemy_econ:
                continue
            defs_near = sum(
                1
                for e in enemy_attackers
                if cy_distance_to_squared(rl.position, e.position) <= 72.25
            )
            if defs_near >= 3 or (rl.health_percentage < 0.55 and defs_near >= 1):
                rl(AbilityId.BURROWDOWN_ZERGLING)
                self._burrow_runby_tags.add(rl.tag)
                self._burrow_enter_time[rl.tag] = self.ai.time
                handled.add(rl.tag)

        # Clean dead runby burrow tags
        for tag in list(self._burrow_runby_tags):
            if self.ai.units.find_by_tag(tag) is None:
                self._burrow_runby_tags.discard(tag)

        for bl in self.ai.units(UnitTypeId.ZERGLINGBURROWED):
            if bl.tag in self._burrow_blocker_map:
                continue
            dur = self.ai.time - self._burrow_enter_time.setdefault(
                bl.tag, self.ai.time
            )
            defs_near = sum(
                1
                for e in enemy_attackers
                if cy_distance_to_squared(bl.position, e.position) <= 121.0
            )
            workers_near = sum(
                1
                for w in enemy_workers_live
                if cy_distance_to_squared(bl.position, w.position) <= 100.0
            )
            re_raid_ready = defs_near == 0 and (workers_near >= 2 or dur >= 18.0)
            if re_raid_ready or is_detected(bl) or dur >= 35.0:
                bl(AbilityId.BURROWUP_ZERGLING)
                self._burrow_runby_tags.discard(bl.tag)
                self._burrow_enter_time.pop(bl.tag, None)
                self._burrow_reenter_cd[bl.tag] = self.ai.time + 14.0
                self.ai.mediator.assign_role(
                    tag=bl.tag, role=UnitRole.HARASSING_LINGS
                )
            handled.add(bl.tag)

        return handled

    def _manage_runby_squad(self) -> None:
        """Atlas signature: split off 8-12 Speedlings to raid exposed enemy expansions
        simultaneously while main army fights or pressures."""
        runby_lings = self.ai.mediator.get_units_from_role(
            role=UnitRole.HARASSING_LINGS
        )
        ling_speed_ready = UpgradeId.ZERGLINGMOVEMENTSPEED in self.ai.state.upgrades

        if self._under_early_pressure and self.ai.supply_army < 45:
            for l in runby_lings:
                self.ai.mediator.assign_role(tag=l.tag, role=UnitRole.CONTROL_GROUP_TWO)
            return

        # Against Terran, NEVER bleed 12 Speedlings every 20s into a walled 2-base Terran!
        # Launch runbys when Terran has outer bases (>= 3 CCs) OR Serral-style move-out punish
        # when Terran's main army crosses past mid-map onto our half!
        enemy_th_count = len(self.ai.enemy_structures(TOWNHALL_TYPES))
        enemy_combat_now = [
            u
            for u in self.ai.enemy_units
            if not u.is_structure and not u.is_memory and u.can_attack_ground
        ]
        enemy_moved_out = False
        if len(enemy_combat_now) >= 5:
            ec = Point2(cy_center(enemy_combat_now))
            enemy_moved_out = cy_distance_to_squared(
                ec, self.ai.start_location
            ) < cy_distance_to_squared(ec, self.ai.enemy_start_locations[0])
        terran_runby_ok = (
            self._enemy_race != Race.Terran
            or (
                self.ai.supply_army >= 55
                and (enemy_th_count >= 3 or self.ai.time >= 510.0)
            )
            or (self.ai.supply_army >= 45 and enemy_moved_out and self.ai.time >= 360.0)
        )
        if ling_speed_ready and terran_runby_ok and self.ai.supply_army >= 30 and self.ai.time >= 220.0:
            main_lings = self.ai.mediator.get_units_from_role(
                role=UnitRole.CONTROL_GROUP_TWO, unit_type=UnitTypeId.ZERGLING
            )
            min_reserve = 20 if self._enemy_race == Race.Terran else 8
            desired_runby = min(12, max(6, len(main_lings) // 4))
            if len(runby_lings) < desired_runby and len(main_lings) >= desired_runby + min_reserve:
                need = desired_runby - len(runby_lings)
                for l in main_lings[:need]:
                    self.ai.mediator.assign_role(
                        tag=l.tag, role=UnitRole.HARASSING_LINGS
                    )
                runby_lings = self.ai.mediator.get_units_from_role(
                    role=UnitRole.HARASSING_LINGS
                )

        runby_lings = [
            l
            for l in runby_lings
            if l.tag not in self._burrow_handled_tags
        ]
        if not runby_lings:
            return

        # Pick enemy expansion furthest from enemy main army — NEVER suicide into Planetary Fortresses!
        runby_target = self._pick_runby_target(runby_lings)
        grid = self.ai.mediator.get_ground_grid
        pfs = self.ai.enemy_structures(UnitTypeId.PLANETARYFORTRESS)
        if pfs:
            runby_center = Point2(cy_center(runby_lings))
            if any(
                cy_distance_to_squared(runby_center, pf.position) < 90.25
                for pf in pfs
            ):
                # Rotate away from PF splash cannon onto a soft Orbital Command / outer base!
                self._runby_target_idx += 1
                self._last_runby_rotate = self.ai.time
                runby_target = self._pick_runby_target(runby_lings)
                for l in runby_lings:
                    self.ai.register_behavior(
                        PathUnitToTarget(
                            l, grid, runby_target, success_at_distance=4.0, sense_danger=True
                        )
                    )
                return
        self._speedling_combat.execute(
            runby_lings, target=runby_target, grid=grid, engage=True
        )

    def _pick_runby_target(self, runby_lings: Units) -> Point2:
        enemy_bases = self.ai.enemy_structures(TOWNHALL_TYPES)
        pfs = [b for b in enemy_bases if b.type_id == UnitTypeId.PLANETARYFORTRESS]
        soft_bases = [
            b for b in enemy_bases if b.type_id != UnitTypeId.PLANETARYFORTRESS
        ]
        # Find enemy army center of mass so runby hits the soft expansion furthest from defenders
        enemy_combat = [
            u
            for u in self.ai.enemy_units
            if not u.is_structure and not u.is_memory and u.can_attack_ground
        ]
        ref_army = (
            Point2(cy_center(enemy_combat))
            if len(enemy_combat) >= 3
            else self.main_target
        )
        if len(soft_bases) >= 2:
            return max(
                soft_bases,
                key=lambda b: cy_distance_to_squared(b.position, ref_army),
            ).position
        if len(soft_bases) == 1 and len(enemy_bases) >= 2:
            return soft_bases[0].position
        # Otherwise cycle candidate enemy natural / 3rd / 4th / 5th expansions avoiding known PFs
        enemy_main = self.ai.enemy_start_locations[0]
        exps = sorted(
            self.ai.expansion_locations_list,
            key=lambda p: cy_distance_to_squared(p, enemy_main),
        )[:5]
        safe_exps = [
            p
            for p in exps
            if not any(cy_distance_to_squared(p, pf.position) < 121.0 for pf in pfs)
        ]
        candidates = safe_exps if safe_exps else exps
        if candidates:
            if self.ai.time - self._last_runby_rotate > 22.0:
                self._runby_target_idx = (self._runby_target_idx + 1) % len(candidates)
                self._last_runby_rotate = self.ai.time
            return candidates[self._runby_target_idx % len(candidates)]
        return self.harass_target

    def _control_active_banelings(
        self,
        banes: list[Unit],
        near_ground: list[Unit],
        dest: Point2,
        ground_grid: np.ndarray,
        should_fight: bool,
    ) -> None:
        """Active forward-rolling Baneling controller (no idle hold_position at home!).
        Rolls into light/worker clumps first, then closest ground combat units, then
        wall/static defense, and otherwise continuously advances with the main army."""
        enemy_units = [u for u in near_ground if u.type_id not in ALL_STRUCTURES]
        light_or_workers = [
            u
            for u in enemy_units
            if u.is_light
            or u.type_id in {UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.DRONE}
        ]
        wall_or_static = [
            u
            for u in near_ground
            if u.type_id in ALL_STRUCTURES
            and u.type_id not in TOWNHALL_TYPES
            and (u.health + u.shield) <= 550.0
        ]

        for bane in banes:
            if bane.tag not in self._bane_bldg_atk_off:
                bane(AbilityId.BEHAVIOR_BUILDINGATTACKOFF)
                self._bane_bldg_atk_off.add(bane.tag)
                continue

            if should_fight and light_or_workers:
                # Pick the light/worker target with the most nearby neighbors (clump splash)
                best_t = max(
                    light_or_workers,
                    key=lambda t: (
                        sum(
                            1
                            for o in light_or_workers
                            if cy_distance_to_squared(t.position, o.position) < 6.25
                        ),
                        -cy_distance_to_squared(bane.position, t.position),
                    ),
                )
                bane.attack(best_t)
            elif should_fight and enemy_units:
                bane.attack(cy_closest_to(bane.position, enemy_units))
            elif should_fight and wall_or_static and cy_distance_to_squared(bane.position, dest) < 196.0:
                bane.attack(cy_closest_to(bane.position, wall_or_static))
            else:
                # Always advance with the army / toward rally — never freeze at home bases
                self.ai.register_behavior(
                    PathUnitToTarget(
                        bane,
                        ground_grid,
                        dest,
                        success_at_distance=2.5,
                        sense_danger=not should_fight,
                    )
                )

    def _handle_expansion_blockers(
        self, ground_grid: np.ndarray, air_grid: np.ndarray
    ) -> tuple[set[int], set[int]]:
        """Prevent both own units and enemy Zerglings (visible or burrowed) from blocking expansions.

        Returns `(handled_unit_tags, handled_overseer_tags)` so `_micro()` does not overwrite them.
        """
        handled_tags: set[int] = set()
        handled_ov_tags: set[int] = set()

        # 1. Shoo our OWN ground units off any pending Hatchery location so our Zerglings/Lurkers
        # never trigger false-positive CANT_BUILD_LOCATION_INVALID expansion blocks!
        pending_hatch_spots: list[Point2] = []
        builder_tags: set[int] = set()
        try:
            tracker = self.ai.mediator.get_building_tracker_dict
            for w_tag, info in tracker.items():
                if info.get(ID) == UnitTypeId.HATCHERY:
                    builder_tags.add(w_tag)
                    tgt = info.get(TARGET)
                    if isinstance(tgt, Point2):
                        pending_hatch_spots.append(tgt)
        except Exception:
            pass
        if len(self.ai.townhalls) < 2:
            own_nat = self.ai.mediator.get_own_nat
            if own_nat not in pending_hatch_spots:
                pending_hatch_spots.append(own_nat)

        if pending_hatch_spots:
            shoo_types = {
                UnitTypeId.ZERGLING,
                UnitTypeId.BANELING,
                UnitTypeId.ROACH,
                UnitTypeId.RAVAGER,
                UnitTypeId.HYDRALISK,
                UnitTypeId.LURKERMP,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.ULTRALISK,
                UnitTypeId.QUEEN,
            }
            for spot in pending_hatch_spots:
                escape_pt = Point2(
                    cy_towards(spot, self.ai.game_info.map_center, 5.5)
                )
                for u in self.ai.units:
                    if (
                        u.type_id not in shoo_types
                        or u.tag in builder_tags
                        or u.tag in handled_tags
                    ):
                        continue
                    if cy_distance_to_squared(u.position, spot) < 14.44:
                        if u.type_id == UnitTypeId.LURKERMPBURROWED:
                            u(AbilityId.BURROWUP_LURKER)
                        else:
                            u.move(escape_pt)
                        handled_tags.add(u.tag)

        # 2. Clear enemy Zerglings / workers (visible OR burrowed!) blocking our closest 5 untaken bases!
        try:
            own_exps = self.ai.mediator.get_own_expansions[:5]
        except Exception:
            return handled_tags, handled_ov_tags

        untaken_exps: list[Point2] = [
            el[0]
            for el in own_exps
            if not any(
                cy_distance_to_squared(th.position, el[0]) < 25.0
                for th in self.ai.townhalls
            )
        ]
        if not untaken_exps:
            return handled_tags, handled_ov_tags

        blocked_set: set[Point2] = getattr(self.ai, "_blocked_positions", set())
        bm = getattr(getattr(self.ai, "manager_hub", None), "building_manager", None)
        bm_blocked: set[Point2] = (
            getattr(bm, "blocked_expansion_locations", set()) if bm is not None else set()
        )
        live_en_ground = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and not e.is_flying and not e.is_structure
        ]
        all_ovs = sorted(
            self.ai.mediator.get_own_army_dict[UnitTypeId.OVERSEER],
            key=lambda u: u.tag,
        )
        clearer_pool = [
            u
            for u in self.ai.mediator.get_units_from_role(
                role=UnitRole.CONTROL_GROUP_TWO
            )
            if u.tag not in handled_tags
            and u.type_id
            in {UnitTypeId.ZERGLING, UnitTypeId.ROACH, UnitTypeId.HYDRALISK}
        ]

        for pos in untaken_exps:
            visible_blockers = [
                e
                for e in live_en_ground
                if cy_distance_to_squared(e.position, pos) <= 36.0
                and (not e.is_cloaked or e.is_revealed)
            ]
            if visible_blockers:
                blocker_sup = sum(
                    max(0.5, float(self.ai.calculate_supply_cost(e.type_id)))
                    for e in visible_blockers
                )
                if blocker_sup <= 6.0 and clearer_pool:
                    need_cnt = min(4, max(2, int(blocker_sup * 2) + 1))
                    clearer_pool.sort(
                        key=lambda u: cy_distance_to_squared(u.position, pos)
                    )
                    assigned = clearer_pool[:need_cnt]
                    clearer_pool = clearer_pool[need_cnt:]
                    tgt_blocker = visible_blockers[0]
                    for u in assigned:
                        u.attack(tgt_blocker)
                        handled_tags.add(u.tag)
                continue

            is_marked_blocked = pos in blocked_set or pos in bm_blocked
            if is_marked_blocked:
                ov_already_here = any(
                    cy_distance_to_squared(ov.position, pos) <= 72.25
                    for ov in all_ovs
                )
                any_enemy_here = any(
                    cy_distance_to_squared(e.position, pos) <= 36.0
                    for e in live_en_ground
                )
                if ov_already_here and not any_enemy_here:
                    blocked_set.discard(pos)
                    bm_blocked.discard(pos)
                    continue

                # Dispatch a spare Overseer + 2 combat units to detect and kill the burrowed blocker!
                avail_ovs = [
                    ov
                    for idx_o, ov in enumerate(all_ovs)
                    if ov.tag not in handled_ov_tags
                    and (idx_o >= 1 or len(all_ovs) == 1)
                ]
                if avail_ovs:
                    ov = min(
                        avail_ovs,
                        key=lambda o: cy_distance_to_squared(o.position, pos),
                    )
                    m_ov = CombatManeuver()
                    m_ov.add(KeepUnitSafe(ov, air_grid))
                    m_ov.add(
                        PathUnitToTarget(ov, air_grid, pos, success_at_distance=2.0)
                    )
                    self.ai.register_behavior(m_ov)
                    handled_ov_tags.add(ov.tag)
                if clearer_pool:
                    clearer_pool.sort(
                        key=lambda u: cy_distance_to_squared(u.position, pos)
                    )
                    assigned = clearer_pool[:2]
                    clearer_pool = clearer_pool[2:]
                    for u in assigned:
                        m_c = CombatManeuver()
                        m_c.add(
                            PathUnitToTarget(
                                u, ground_grid, pos, success_at_distance=2.5
                            )
                        )
                        m_c.add(AMove(u, pos))
                        self.ai.register_behavior(m_c)
                        handled_tags.add(u.tag)

        return handled_tags, handled_ov_tags

    def _micro(self) -> None:
        from bot.iwsp_helpers import (
            iwsp_pick_target,
            iwsp_shoot_in_range,
            iwsp_should_engage,
        )

        ground_grid: np.ndarray = self.ai.mediator.get_ground_grid
        air_grid: np.ndarray = self.ai.mediator.get_air_grid
        exp_clearer_tags, exp_clearer_ov_tags = self._handle_expansion_blockers(
            ground_grid, air_grid
        )

        squads: list[UnitSquad] = self.ai.mediator.get_squads(
            role=UnitRole.CONTROL_GROUP_TWO, squad_radius=18.0
        )
        if not squads:
            return

        avoid_grid: np.ndarray = self.ai.mediator.get_ground_avoidance_grid
        pos_of_main: Point2 = self.ai.mediator.get_position_of_main_squad(
            role=UnitRole.CONTROL_GROUP_TWO
        )
        engage_global: bool = (
            self._aggro_state == MacroAggroState.Pressuring
            or self._under_early_pressure
        )

        # Global Overseer controller (outside per-squad loop so Overseers #1+ NEVER all get idx==0
        # and leave home bases blind to Cloak Banshees, and NEVER suicide into Cyclone/Marine AA escorts!)
        all_overseers = [
            ov
            for ov in sorted(
                self.ai.mediator.get_own_army_dict[UnitTypeId.OVERSEER],
                key=lambda u: u.tag,
            )
            if ov.tag not in exp_clearer_ov_tags
        ]
        if all_overseers:
            cloak_targets = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory
                and (
                    e.is_cloaked
                    or e.is_burrowed
                    or e.type_id
                    in {
                        UnitTypeId.BANSHEE,
                        UnitTypeId.WIDOWMINE,
                        UnitTypeId.WIDOWMINEBURROWED,
                        UnitTypeId.DARKTEMPLAR,
                        UnitTypeId.LURKERMPBURROWED,
                        UnitTypeId.INFESTORBURROWED,
                        UnitTypeId.ROACHBURROWED,
                        UnitTypeId.ZERGLINGBURROWED,
                        UnitTypeId.BANELINGBURROWED,
                        UnitTypeId.GHOST,
                    }
                )
            ]
            home_cloak = [
                e
                for e in cloak_targets
                if any(
                    cy_distance_to_squared(e.position, th.position) < 484.0
                    for th in self.ai.townhalls
                )
            ]
            enemy_aa_now = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory and e.can_attack_air
            ]
            furthest_base = (
                max(
                    self.ai.townhalls,
                    key=lambda th: cy_distance_to_squared(
                        th.position, self.ai.start_location
                    ),
                ).position
                if self.ai.townhalls
                else self.ai.start_location
            )
            for idx, ov in enumerate(all_overseers):
                m = CombatManeuver()
                if idx == 0:
                    # Sit 6.5 tiles behind main army: outside 7-range Cyclone Lock-On,
                    # while 11-tile detection radius STILL reveals 4.5 tiles past our frontline!
                    ov_dest = Point2(cy_towards(pos_of_main, self.ai.start_location, 6.5))
                    m.add(KeepUnitSafe(ov, air_grid))
                    m.add(PathUnitToTarget(ov, air_grid, ov_dest, success_at_distance=4.0))
                elif home_cloak:
                    # Round-robin Overseers #1/#2/#3 across distinct Banshees & burrowed raiders
                    # (Infestors/Roaches/Lings) while staying out of Cyclone Lock-On range!
                    nearest_c = home_cloak[(idx - 1) % len(home_cloak)]
                    aa_escorting = any(
                        cy_distance_to_squared(aa.position, nearest_c.position) < 225.0
                        for aa in enemy_aa_now
                    )
                    safe_to_hug = (
                        nearest_c.type_id
                        in {
                            UnitTypeId.BANSHEE,
                            UnitTypeId.INFESTORBURROWED,
                            UnitTypeId.ROACHBURROWED,
                            UnitTypeId.ZERGLINGBURROWED,
                            UnitTypeId.BANELINGBURROWED,
                        }
                        and not aa_escorting
                    )
                    if not safe_to_hug:
                        m.add(KeepUnitSafe(ov, air_grid))
                    m.add(
                        PathUnitToTarget(
                            ov,
                            air_grid,
                            nearest_c.position,
                            success_at_distance=2.5 if safe_to_hug else 8.5,
                            sense_danger=not safe_to_hug,
                        )
                    )
                else:
                    if idx == 1:
                        ov_dest = self.ai.mediator.get_own_nat
                    elif idx == 2:
                        ov_dest = furthest_base
                    else:
                        ov_dest = self.ai.start_location
                    m.add(KeepUnitSafe(ov, air_grid))
                    m.add(PathUnitToTarget(ov, air_grid, ov_dest, success_at_distance=4.0))
                self.ai.register_behavior(m)

        # Dedicated Anti-Banshee / Anti-Air-Harass Hydralisk Interceptor Squad:
        # Whenever enemy flying attackers (Banshees/Oracles/VoidRays/Liberators/Mutas) hover
        # within 18 tiles of ANY townhall, peel up to 5 closest Hydralisks to hunt & delete them
        # immediately — staying safely at 7.5 range if a Banshee is still cloaked & unrevealed!
        banshee_interceptor_tags: set[int] = set()
        home_air_raiders = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and e.is_flying
            and e.can_attack_ground
            and any(
                cy_distance_to_squared(e.position, th.position) < 324.0
                for th in self.ai.townhalls
            )
        ]
        if home_air_raiders:
            all_hydras = list(
                self.ai.mediator.get_own_army_dict[UnitTypeId.HYDRALISK]
            )
            if all_hydras:
                raider_center = Point2(cy_center(home_air_raiders))
                all_hydras.sort(
                    key=lambda h: cy_distance_to_squared(h.position, raider_center)
                )
                want_interceptors = min(5, max(3, len(all_hydras) // 2))
                interceptors = all_hydras[:want_interceptors]
                visible_raiders = [
                    e for e in home_air_raiders if not e.is_cloaked or e.is_revealed
                ]
                for h in interceptors:
                    banshee_interceptor_tags.add(h.tag)
                    m = CombatManeuver()
                    m.add(KeepUnitSafe(h, avoid_grid))
                    if visible_raiders:
                        if shot := iwsp_shoot_in_range(self.ai, h, visible_raiders):
                            m.add(shot)
                        else:
                            m.add(ShootTargetInRange(h, visible_raiders))
                        target_raider = cy_closest_to(h.position, visible_raiders)
                        m.add(AMove(h, target_raider))
                    else:
                        # Cloaked & unrevealed: stay at safe distance until Overseer arrives!
                        nearest_r = cy_closest_to(h.position, home_air_raiders)
                        m.add(KeepUnitSafe(h, ground_grid))
                        m.add(
                            PathUnitToTarget(
                                h,
                                ground_grid,
                                nearest_r.position,
                                success_at_distance=7.5,
                                sense_danger=True,
                            )
                        )
                    self.ai.register_behavior(m)

        for squad in squads:
            target: Point2 = (
                self.main_target if squad.main_squad else pos_of_main
            )
            near_enemies: Units = self.ai.mediator.get_units_in_range(
                start_points=[squad.squad_position],
                distances=15.0,
                query_tree=UnitTreeQueryType.AllEnemy,
                return_as_dict=False,
            )[0].filter(
                lambda u: not u.is_memory
                and (
                    u.type_id not in COMMON_UNIT_IGNORE_TYPES
                    or u.type_id == UnitTypeId.MULE
                )
                and (not u.is_cloaked or u.is_revealed)
            )
            near_ground: list[Unit] = [u for u in near_enemies if not u.is_flying]
            near_air: list[Unit] = [u for u in near_enemies if u.is_flying]

            # Tactical hysteresis gate via iWSP (always commit when defending any of our bases!)
            defending_any_base = bool(
                near_enemies
                and any(
                    cy_distance_to_squared(e.position, th.position) < 400.0
                    for e in near_enemies
                    for th in self.ai.townhalls
                )
            )
            sid = squad.squad_id
            prev_eng = self._squad_engaging.get(sid, False)
            is_reinforcement = (
                not squad.main_squad
                and cy_distance_to_squared(squad.squad_position, pos_of_main) > 144.0
            )
            if self._under_early_pressure or defending_any_base:
                should_fight = True
            elif is_reinforcement:
                should_fight = False
            elif not near_enemies:
                should_fight = True
            else:
                should_fight = iwsp_should_engage(
                    self.ai,
                    squad.squad_units,
                    near_enemies,
                    currently_engaging=prev_eng,
                )
            self._squad_engaging[sid] = should_fight
            squad_engage = (engage_global or defending_any_base) and should_fight

            lings: list[Unit] = []
            banes: list[Unit] = []
            ultras: list[Unit] = []
            lurkers: list[Unit] = []
            infestors: list[Unit] = []
            vipers: list[Unit] = []
            ranged: list[Unit] = []
            flyers: list[Unit] = []
            overseers: list[Unit] = []

            for u in squad.squad_units:
                if (
                    u.tag in banshee_interceptor_tags
                    or u.tag in exp_clearer_tags
                    or u.tag in self._burrow_handled_tags
                ):
                    continue
                tid = u.type_id
                if tid == UnitTypeId.ZERGLING:
                    lings.append(u)
                elif tid == UnitTypeId.BANELING:
                    banes.append(u)
                elif tid == UnitTypeId.ULTRALISK:
                    ultras.append(u)
                elif tid in {UnitTypeId.LURKERMP, UnitTypeId.LURKERMPBURROWED}:
                    lurkers.append(u)
                elif tid == UnitTypeId.INFESTOR:
                    infestors.append(u)
                elif tid == UnitTypeId.VIPER:
                    vipers.append(u)
                elif tid == UnitTypeId.OVERSEER:
                    overseers.append(u)
                elif tid in {UnitTypeId.MUTALISK, UnitTypeId.CORRUPTOR}:
                    flyers.append(u)
                else:
                    ranged.append(u)

            # Lurkers: leapfrog forward with army, burrow at 8-10 range to shred Bio/Marauders/Cyclones
            # with AoE line splash, hold ground with wide hysteresis (never unburrow mid-fight!),
            # and unburrow cleanly only when enemies move >= +4 tiles past max spine range!
            if lurkers:
                lurker_range = (
                    10.0 if UpgradeId.LURKERRANGE in self.ai.state.upgrades else 8.0
                )
                lurker_range_sq = lurker_range * lurker_range
                burrow_trigger_sq = (lurker_range - 0.5) * (lurker_range - 0.5)
                unburrow_dist_sq = (lurker_range + 4.0) * (lurker_range + 4.0)
                all_live_ground = [
                    e
                    for e in self.ai.enemy_units
                    if not e.is_memory
                    and not e.is_flying
                    and (not e.is_cloaked or e.is_revealed)
                    and (
                        e.type_id not in COMMON_UNIT_IGNORE_TYPES
                        or e.type_id == UnitTypeId.MULE
                    )
                ]
                lurker_targets = all_live_ground if all_live_ground else near_ground
                for lurker in lurkers:
                    closest_g = (
                        cy_closest_to(lurker.position, lurker_targets)
                        if lurker_targets
                        else None
                    )
                    closest_d2 = (
                        cy_distance_to_squared(lurker.position, closest_g.position)
                        if closest_g is not None
                        else 99999.0
                    )
                    if lurker.type_id == UnitTypeId.LURKERMPBURROWED:
                        in_range = [
                            e
                            for e in lurker_targets
                            if cy_distance_to_squared(lurker.position, e.position)
                            <= lurker_range_sq
                        ]
                        if in_range:
                            focus = iwsp_pick_target(
                                self.ai, lurker, in_range
                            ) or cy_closest_to(lurker.position, in_range)
                            lurker.attack(focus)
                        elif closest_d2 > unburrow_dist_sq:
                            lurker(AbilityId.BURROWUP_LURKER)
                    else:
                        if closest_g is not None and closest_d2 <= burrow_trigger_sq:
                            lurker(AbilityId.BURROWDOWN_LURKER)
                        elif not should_fight:
                            lurker_dest = (
                                pos_of_main
                                if is_reinforcement
                                else self.ai.mediator.get_own_nat
                            )
                            m = CombatManeuver()
                            m.add(KeepUnitSafe(lurker, avoid_grid))
                            m.add(
                                PathUnitToTarget(
                                    lurker,
                                    ground_grid,
                                    lurker_dest,
                                    success_at_distance=4.0,
                                )
                            )
                            self.ai.register_behavior(m)
                        else:
                            m = CombatManeuver()
                            m.add(KeepUnitSafe(lurker, avoid_grid))
                            m.add(
                                PathUnitToTarget(
                                    lurker,
                                    ground_grid,
                                    target,
                                    success_at_distance=4.0,
                                    sense_danger=False,
                                )
                            )
                            self.ai.register_behavior(m)

            # Ultralisks: charge aggressively into ground armies / Siege Tanks / Bio (never stutter back!)
            for ultra in ultras:
                m = CombatManeuver()
                if near_ground and should_fight:
                    if shot := iwsp_shoot_in_range(self.ai, ultra, near_ground):
                        m.add(shot)
                    else:
                        m.add(ShootTargetInRange(ultra, near_ground))
                    focus = iwsp_pick_target(self.ai, ultra, near_ground) or cy_closest_to(
                        ultra.position, near_ground
                    )
                    m.add(AMove(ultra, focus))
                elif not should_fight:
                    ultra_dest = (
                        pos_of_main
                        if is_reinforcement
                        else self.ai.mediator.get_own_nat
                    )
                    m.add(
                        PathUnitToTarget(
                            ultra,
                            ground_grid,
                            ultra_dest,
                            success_at_distance=4.0,
                        )
                    )
                else:
                    m.add(
                        PathUnitToTarget(
                            ultra, ground_grid, target, success_at_distance=3.0, sense_danger=False
                        )
                    )
                    if engage_global:
                        m.add(AMove(ultra, target))
                self.ai.register_behavior(m)

            if lings:
                # Never park Zerglings underneath air-only threats (e.g. Void Rays) to die for free,
                # and NEVER suicide Zerglings into loaded proxy Bunkers while Ravagers are morphing!
                air_only_at_home = bool(
                    self._enemy_mostly_air and near_air and not near_ground
                )
                ready_bunkers_near = [
                    e
                    for e in near_ground
                    if e.type_id == UnitTypeId.BUNKER and e.is_ready
                ]
                exposed_outside_bunker = any(
                    e.type_id != UnitTypeId.BUNKER
                    and not any(
                        cy_distance_to_squared(e.position, b.position) <= 56.25
                        for b in ready_bunkers_near
                    )
                    for e in near_ground
                )
                hold_lings_vs_bunker = (
                    self._enemy_bunker_rush
                    and bool(ready_bunkers_near)
                    and not exposed_outside_bunker
                    and len(ranged) < 3
                )
                if hold_lings_vs_bunker:
                    for l in lings:
                        self.ai.register_behavior(
                            PathUnitToTarget(
                                l,
                                ground_grid,
                                self.ai.start_location,
                                success_at_distance=4.0,
                                sense_danger=True,
                            )
                        )
                elif air_only_at_home:
                    ling_dest = self.ai.enemy_start_locations[0]
                    ling_engage = True
                    self._speedling_combat.execute(
                        lings, target=ling_dest, grid=ground_grid, engage=ling_engage
                    )
                else:
                    ling_dest = (
                        target
                        if should_fight
                        else (pos_of_main if is_reinforcement else self.main_target)
                    )
                    ling_engage = squad_engage
                    # Serral Pincer Flank vs Terran Siege Tanks:
                    # Split ~35% of outer-ring Lings (9-20 tiles from Tank line) onto +/-9.5 tile
                    # perpendicular flanks so Tanks splash fewer Lings and get surrounded cleanly!
                    has_tanks_near = any(
                        e.type_id in {UnitTypeId.SIEGETANKSIEGED, UnitTypeId.SIEGETANK}
                        for e in near_ground
                    )
                    if (
                        self._enemy_race == Race.Terran
                        and ling_engage
                        and has_tanks_near
                        and len(lings) >= 12
                        and near_ground
                    ):
                        en_center = Point2(cy_center(near_ground))
                        dx = en_center.x - squad.squad_position.x
                        dy = en_center.y - squad.squad_position.y
                        dist = (dx * dx + dy * dy) ** 0.5
                        if dist > 2.0:
                            px = (-dy / dist) * 9.5
                            py = (dx / dist) * 9.5
                            pa = self.ai.game_info.playable_area
                            flank_l = Point2(
                                (
                                    max(pa.x + 2.0, min(pa.right - 2.0, en_center.x + px)),
                                    max(pa.y + 2.0, min(pa.top - 2.0, en_center.y + py)),
                                )
                            )
                            flank_r = Point2(
                                (
                                    max(pa.x + 2.0, min(pa.right - 2.0, en_center.x - px)),
                                    max(pa.y + 2.0, min(pa.top - 2.0, en_center.y - py)),
                                )
                            )
                            frontal_lings: list[Unit] = []
                            for idx_l, l in enumerate(lings):
                                d2_en = cy_distance_to_squared(l.position, en_center)
                                if idx_l % 3 == 0 and 81.0 <= d2_en <= 400.0:
                                    closest_e = cy_closest_to(l.position, near_ground)
                                    if cy_distance_to_squared(l.position, closest_e.position) > 72.25:
                                        flank_pt = flank_l if (idx_l % 6 == 0) else flank_r
                                        self.ai.register_behavior(
                                            PathUnitToTarget(
                                                l,
                                                ground_grid,
                                                flank_pt,
                                                success_at_distance=3.5,
                                                sense_danger=False,
                                            )
                                        )
                                        continue
                                frontal_lings.append(l)
                            if frontal_lings:
                                self._speedling_combat.execute(
                                    frontal_lings,
                                    target=ling_dest,
                                    grid=ground_grid,
                                    engage=ling_engage,
                                )
                        else:
                            self._speedling_combat.execute(
                                lings, target=ling_dest, grid=ground_grid, engage=ling_engage
                            )
                    else:
                        self._speedling_combat.execute(
                            lings, target=ling_dest, grid=ground_grid, engage=ling_engage
                        )

            if banes:
                bane_dest = (
                    target
                    if should_fight
                    else (pos_of_main if is_reinforcement else self.main_target)
                )
                self._control_active_banelings(
                    banes=banes,
                    near_ground=near_ground,
                    dest=bane_dest,
                    ground_grid=ground_grid,
                    should_fight=squad_engage,
                )

            if infestors:
                inf_target = Point2(
                    cy_towards(pos_of_main, self.ai.start_location, 4.5)
                )
                self._infestor_combat.execute(
                    infestors,
                    everything_near_squad=near_enemies,
                    target=inf_target,
                    grid=ground_grid,
                )

            if vipers:
                self._control_vipers(
                    vipers=vipers,
                    pos_of_main=pos_of_main,
                    air_grid=air_grid,
                )

            # Hydralisks, Roaches, Ravagers: focus-fire + smart kiting
            # CRITICAL: NEVER StutterUnitBack against ranged Terran Bio/Mech (Marines, Marauders,
            # Cyclones, Siege Tanks, Medivacs, Banshees) — step FORWARD so all Hydralisks fire together!
            NO_KITE_BACK_TARGETS = {
                UnitTypeId.MARINE,
                UnitTypeId.MARAUDER,
                UnitTypeId.MEDIVAC,
                UnitTypeId.HELLION,
                UnitTypeId.RAVEN,
                UnitTypeId.CYCLONE,
                UnitTypeId.SIEGETANK,
                UnitTypeId.SIEGETANKSIEGED,
                UnitTypeId.BANSHEE,
                UnitTypeId.LIBERATORAG,
                UnitTypeId.STALKER,
                UnitTypeId.IMMORTAL,
                UnitTypeId.COLOSSUS,
                UnitTypeId.ARCHON,
                UnitTypeId.ORACLE,
                UnitTypeId.CARRIER,
                UnitTypeId.TEMPEST,
                UnitTypeId.VOIDRAY,
            }
            BILE_PRIORITY_TYPES = {
                UnitTypeId.BUNKER: 10,
                UnitTypeId.SIEGETANKSIEGED: 10,
                UnitTypeId.LIBERATORAG: 9,
                UnitTypeId.LURKERMPBURROWED: 9,
                UnitTypeId.IMMORTAL: 9,
                UnitTypeId.COLOSSUS: 9,
                UnitTypeId.PHOTONCANNON: 8,
                UnitTypeId.SHIELDBATTERY: 8,
                UnitTypeId.HIGHTEMPLAR: 8,
                UnitTypeId.ARCHON: 8,
                UnitTypeId.SENTRY: 8,
                UnitTypeId.THOR: 8,
                UnitTypeId.THORAP: 8,
                UnitTypeId.SPORECRAWLER: 7,
                UnitTypeId.SPINECRAWLER: 7,
            }
            bile_assigned: dict[int, int] = {}
            for unit in ranged:
                if (
                    unit.type_id == UnitTypeId.RAVAGER
                    and self.ai.time >= self._ravager_bile_cd.get(unit.tag, 0.0)
                ):
                    bile_cands = [
                        e
                        for e in (list(near_enemies) + list(self.ai.enemy_structures))
                        if not e.is_memory
                        and cy_distance_to_squared(unit.position, e.position) <= 81.0
                        and bile_assigned.get(e.tag, 0) < 3
                        and (
                            e.type_id in BILE_PRIORITY_TYPES
                            or (not e.is_structure and not e.is_flying)
                        )
                    ]
                    if bile_cands:
                        bile_t = max(
                            bile_cands,
                            key=lambda e: (
                                BILE_PRIORITY_TYPES.get(e.type_id, 2),
                                -bile_assigned.get(e.tag, 0),
                                -cy_distance_to_squared(unit.position, e.position),
                            ),
                        )
                        bile_assigned[bile_t.tag] = bile_assigned.get(bile_t.tag, 0) + 1
                        unit(AbilityId.EFFECT_CORROSIVEBILE, bile_t.position)
                        self._ravager_bile_cd[unit.tag] = self.ai.time + 7.2
                        continue
                m = CombatManeuver()
                m.add(KeepUnitSafe(unit, avoid_grid))
                valid_targets = (
                    list(near_enemies)
                    if unit.can_attack_air
                    else near_ground
                )
                if valid_targets and should_fight:
                    if shot := iwsp_shoot_in_range(self.ai, unit, valid_targets):
                        m.add(shot)
                    else:
                        m.add(ShootTargetInRange(unit, valid_targets))
                    focus = iwsp_pick_target(self.ai, unit, valid_targets) or cy_closest_to(
                        unit.position, valid_targets
                    )
                    chase_target = (
                        focus.is_flying or focus.type_id in NO_KITE_BACK_TARGETS
                    )
                    if unit.weapon_cooldown > 0 and not chase_target:
                        m.add(StutterUnitBack(unit, focus, grid=ground_grid))
                    else:
                        m.add(AMove(unit, focus))
                elif not should_fight:
                    # Shoot any enemy already in range when weapon is off cooldown so reinforcing/retreating
                    # Hydralisks never donate free kills to Lock-On Cyclones or Banshees!
                    if valid_targets and unit.weapon_cooldown == 0:
                        if shot := iwsp_shoot_in_range(self.ai, unit, valid_targets):
                            m.add(shot)
                        else:
                            m.add(ShootTargetInRange(unit, valid_targets))
                    # CRITICAL: Reinforcing Hydralisks MUST rally to pos_of_main (NOT retreat to own_nat!),
                    # matching Lings & Banes so the combined army arrives together!
                    retreat_or_join = (
                        pos_of_main
                        if is_reinforcement
                        else self.ai.mediator.get_own_nat
                    )
                    m.add(KeepUnitSafe(unit, ground_grid))
                    m.add(
                        PathUnitToTarget(
                            unit,
                            ground_grid,
                            retreat_or_join,
                            success_at_distance=4.0,
                        )
                    )
                else:
                    m.add(
                        PathUnitToTarget(
                            unit, ground_grid, target, success_at_distance=4.0
                        )
                    )
                    if engage_global:
                        m.add(AMove(unit, target))
                self.ai.register_behavior(m)

            # Corruptors & Mutalisks: focus capital air, Liberators & Colossi (ignore Interceptors!),
            # Caustic Spray enemy bases/structures when skies are clear, and pull back low HP
            # Weighted priority so Corruptors ALWAYS kill Carriers/BCs/Brood Lords/Colossi BEFORE
            # chasing lower-HP backline Tempests through Archons & Psionic Storm!
            CORRUPTOR_CAPITAL_WEIGHT: dict[UnitTypeId, int] = {
                UnitTypeId.CARRIER: 10,
                UnitTypeId.MOTHERSHIP: 10,
                UnitTypeId.BATTLECRUISER: 10,
                UnitTypeId.BROODLORD: 10,
                UnitTypeId.COLOSSUS: 9,
                UnitTypeId.LIBERATORAG: 8,
                UnitTypeId.LIBERATOR: 7,
                UnitTypeId.TEMPEST: 6,
            }
            CORRUPTOR_CAPITAL_PRIORITY = set(CORRUPTOR_CAPITAL_WEIGHT.keys())
            live_capitals_global = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory
                and e.type_id in CORRUPTOR_CAPITAL_PRIORITY
                and (not e.is_cloaked or e.is_revealed)
            ]
            squad_corruptors = [u for u in flyers if u.type_id == UnitTypeId.CORRUPTOR]
            remembered_air_cap = len(live_capitals_global)
            try:
                en_army_cor = self.ai.mediator.get_enemy_army_dict
                remembered_air_cap = max(
                    remembered_air_cap,
                    sum(
                        len(en_army_cor[ut])
                        for ut in (
                            UnitTypeId.CARRIER,
                            UnitTypeId.TEMPEST,
                            UnitTypeId.BATTLECRUISER,
                            UnitTypeId.MOTHERSHIP,
                            UnitTypeId.BROODLORD,
                            UnitTypeId.LIBERATOR,
                            UnitTypeId.LIBERATORAG,
                            UnitTypeId.PHOENIX,
                            UnitTypeId.VOIDRAY,
                        )
                    ),
                )
            except Exception:
                pass
            spray_target = (
                self._pick_caustic_spray_target(
                    squad.squad_position,
                    len(squad_corruptors),
                    allow_global_bases=(
                        engage_global
                        and len(squad_corruptors) >= 6
                        and remembered_air_cap == 0
                    ),
                )
                if squad_corruptors
                else None
            )
            # Live Psionic Storm centers — never let Corruptors/Mutas hover inside Storm!
            storm_positions: list[Point2] = []
            try:
                for eff in self.ai.state.effects:
                    if eff.id == EffectId.PSISTORMPERSISTENT:
                        storm_positions.extend(eff.positions)
            except Exception:
                pass

            # Squad-wide Carrier/Capital volley grouping & shared focus-fire:
            # NEVER trickle-dive 1-4 Corruptors into 8-11 Carriers + High Templar!
            # Regroup until >= min(8, max(4, live_cap_ships * 2)) Corruptors unless defending a base,
            # then focus-fire ONE shared lowest-HP Carrier across the entire Corruptor squad!
            live_capital_ships = [
                e
                for e in live_capitals_global
                if e.type_id
                in {
                    UnitTypeId.CARRIER,
                    UnitTypeId.TEMPEST,
                    UnitTypeId.BATTLECRUISER,
                    UnitTypeId.MOTHERSHIP,
                }
            ]
            capital_threatening_base = any(
                cy_distance_to_squared(e.position, th.position) <= 225.0
                for e in live_capital_ships
                for th in self.ai.townhalls
            )
            min_dive_corruptors = min(8, max(4, len(live_capital_ships) * 2))
            # Never abort a committed fight and fly home to main when we drop from 8 -> 7 Corruptors
            # while friendly Hydras/Lurkers/Vipers are fighting or a capital ship is already wounded!
            capital_wounded_or_supported = (
                len(squad_corruptors) >= 4
                and (
                    any(e.health_percentage < 0.85 for e in live_capital_ships)
                    or (
                        (len(ranged) + len(vipers) + len(lurkers)) >= 4
                        and any(
                            cy_distance_to_squared(squad.squad_position, e.position) <= 256.0
                            for e in live_capital_ships
                        )
                    )
                )
            )
            corruptors_ready_to_dive = (
                not live_capital_ships
                or len(squad_corruptors) >= min_dive_corruptors
                or capital_threatening_base
                or capital_wounded_or_supported
            )
            corruptor_regroup_pt = (
                self.ai.mediator.get_own_nat
                if len(self.ai.townhalls) >= 2
                else self.ai.start_location
            )
            shared_capital_focus: Unit | None = None
            if squad_corruptors and live_capitals_global:
                squad_caps = [
                    e
                    for e in live_capitals_global
                    if cy_distance_to_squared(squad.squad_position, e.position) <= 576.0
                ]
                if squad_caps:
                    shared_capital_focus = min(
                        squad_caps,
                        key=lambda e: (
                            0 if (e.health + e.shield) <= 150.0 else 1,
                            -CORRUPTOR_CAPITAL_WEIGHT.get(e.type_id, 5),
                            e.health + e.shield,
                            cy_distance_to_squared(squad.squad_position, e.position),
                        ),
                    )

            for unit in flyers:
                m = CombatManeuver()
                # Immediate Psionic Storm dodge for flyers
                if storm_positions:
                    in_storm = next(
                        (
                            sp
                            for sp in storm_positions
                            if cy_distance_to_squared(unit.position, sp) <= 10.24
                        ),
                        None,
                    )
                    if in_storm is not None:
                        dodge_pt = Point2(cy_towards(in_storm, unit.position, 5.0))
                        unit.move(dodge_pt)
                        continue
                is_spraying = (
                    unit.type_id == UnitTypeId.CORRUPTOR
                    and unit.is_using_ability(AbilityId.CAUSTICSPRAY_CAUSTICSPRAY)
                )
                if unit.type_id == UnitTypeId.CORRUPTOR:
                    if is_spraying:
                        self._corruptor_spraying.add(unit.tag)
                    elif unit.tag in self._corruptor_spraying:
                        self._corruptor_spraying.discard(unit.tag)
                        self._corruptor_spray_cd[unit.tag] = self.ai.time + 45.0
                flyer_retreat_hp = (
                    0.22
                    if (unit.type_id == UnitTypeId.CORRUPTOR and (live_capitals_global or is_spraying))
                    else 0.38
                )
                if unit.health_percentage < flyer_retreat_hp and not self._under_early_pressure:
                    m.add(KeepUnitSafe(unit, air_grid))
                    m.add(
                        PathUnitToTarget(
                            unit,
                            air_grid,
                            self.ai.start_location,
                            success_at_distance=6.0,
                        )
                    )
                    self.ai.register_behavior(m)
                    continue
                # CRITICAL: Colossi have is_flying == False in SC2 even though Corruptors hit them,
                # AND Interceptors have is_flying == True — Corruptors MUST ignore Interceptors and
                # dive past the Interceptor screen (up to 24 tiles) to focus-fire Carriers & Colossi!
                capitals_in_reach: list[Unit] = []
                if unit.type_id == UnitTypeId.CORRUPTOR:
                    raw_corruptor_targets = [
                        e
                        for e in near_enemies
                        if e.is_flying or e.type_id == UnitTypeId.COLOSSUS
                    ]
                    capitals_in_reach = [
                        e
                        for e in live_capitals_global
                        if cy_distance_to_squared(unit.position, e.position) <= 576.0
                    ]
                    non_interceptors = [
                        e
                        for e in raw_corruptor_targets
                        if e.type_id != UnitTypeId.INTERCEPTOR
                    ]
                    if capitals_in_reach:
                        valid_targets = capitals_in_reach
                    elif non_interceptors:
                        valid_targets = non_interceptors
                    else:
                        valid_targets = raw_corruptor_targets
                else:
                    valid_targets = list(near_enemies)
                # Preserve uninterrupted Caustic Spray ramp (35 DPS) while target remains safe and no capitals arrive!
                if is_spraying and not capitals_in_reach and spray_target is not None:
                    continue
                if (
                    unit.type_id == UnitTypeId.CORRUPTOR
                    and capitals_in_reach
                    and not corruptors_ready_to_dive
                ):
                    # Too few Corruptors to kill a Carrier — pull back & group with reinforcements!
                    m.add(KeepUnitSafe(unit, air_grid))
                    m.add(
                        PathUnitToTarget(
                            unit, air_grid, corruptor_regroup_pt, success_at_distance=5.0
                        )
                    )
                    self.ai.register_behavior(m)
                    continue
                if valid_targets and should_fight:
                    if unit.type_id == UnitTypeId.CORRUPTOR and capitals_in_reach:
                        # Shared squad focus-fire: volley ONE lowest-HP Carrier/Colossus together!
                        if (
                            shared_capital_focus is not None
                            and cy_distance_to_squared(
                                unit.position, shared_capital_focus.position
                            )
                            <= 256.0
                        ):
                            focus = shared_capital_focus
                        else:
                            in_cor_range = [
                                e
                                for e in capitals_in_reach
                                if cy_distance_to_squared(unit.position, e.position) <= 56.25
                            ]
                            focus = (
                                min(
                                    in_cor_range,
                                    key=lambda e: (
                                        0 if (e.health + e.shield) <= 150.0 else 1,
                                        -CORRUPTOR_CAPITAL_WEIGHT.get(e.type_id, 5),
                                        e.health + e.shield,
                                    ),
                                )
                                if in_cor_range
                                else min(
                                    capitals_in_reach,
                                    key=lambda e: (
                                        0 if (e.health + e.shield) <= 150.0 else 1,
                                        -CORRUPTOR_CAPITAL_WEIGHT.get(e.type_id, 5),
                                        e.health + e.shield,
                                        cy_distance_to_squared(unit.position, e.position),
                                    ),
                                )
                            )
                        unit.attack(focus)
                        continue
                    if shot := iwsp_shoot_in_range(self.ai, unit, valid_targets):
                        m.add(shot)
                    else:
                        m.add(ShootTargetInRange(unit, valid_targets))
                    focus = iwsp_pick_target(self.ai, unit, valid_targets) or cy_closest_to(
                        unit.position, valid_targets
                    )
                    m.add(AMove(unit, focus))
                elif (
                    unit.type_id == UnitTypeId.CORRUPTOR
                    and spray_target is not None
                    and (should_fight or engage_global)
                    and self.ai.time >= self._corruptor_spray_cd.get(unit.tag, 0.0)
                ):
                    unit(AbilityId.CAUSTICSPRAY_CAUSTICSPRAY, spray_target)
                    continue
                else:
                    m.add(KeepUnitSafe(unit, air_grid))
                    m.add(
                        PathUnitToTarget(
                            unit, air_grid, target, success_at_distance=5.0
                        )
                    )
                self.ai.register_behavior(m)

    def _pick_caustic_spray_target(
        self,
        squad_pos: Point2,
        num_corruptors: int,
        allow_global_bases: bool = False,
    ) -> Unit | None:
        """Pick a single focus-fire enemy structure for Corruptor Caustic Spray (35 DPS).
        Prioritizes Planetary Fortresses & Townhalls, then air/high-tier tech, while rejecting
        heavily AA-guarded structures so Corruptors never throw themselves away."""
        live_structs = [
            s
            for s in self.ai.enemy_structures
            if not s.is_memory and (s.health + s.shield) > 0
        ]
        if not live_structs:
            return None

        TIER_TH = {
            UnitTypeId.NEXUS,
            UnitTypeId.ORBITALCOMMAND,
            UnitTypeId.COMMANDCENTER,
            UnitTypeId.HIVE,
            UnitTypeId.LAIR,
            UnitTypeId.HATCHERY,
        }
        TIER_TECH = {
            UnitTypeId.FLEETBEACON,
            UnitTypeId.STARGATE,
            UnitTypeId.STARPORT,
            UnitTypeId.FUSIONCORE,
            UnitTypeId.ROBOTICSBAY,
            UnitTypeId.ROBOTICSFACILITY,
            UnitTypeId.TEMPLARARCHIVE,
            UnitTypeId.DARKSHRINE,
            UnitTypeId.SPIRE,
            UnitTypeId.GREATERSPIRE,
            UnitTypeId.ULTRALISKCAVERN,
            UnitTypeId.LURKERDENMP,
            UnitTypeId.GHOSTACADEMY,
            UnitTypeId.INFESTATIONPIT,
            UnitTypeId.FACTORY,
            UnitTypeId.BARRACKS,
            UnitTypeId.GATEWAY,
            UnitTypeId.WARPGATE,
        }
        STATIC_AA = {
            UnitTypeId.MISSILETURRET,
            UnitTypeId.PHOTONCANNON,
            UnitTypeId.SPORECRAWLER,
            UnitTypeId.BUNKER,
        }

        enemy_aa_units = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and not e.is_structure and e.can_attack_air
        ]
        enemy_aa_structs = [
            s for s in live_structs if s.type_id in STATIC_AA and s.is_ready
        ]
        max_aa = 0 if num_corruptors < 3 else (num_corruptors // 2)

        best_s: Unit | None = None
        best_key: tuple[int, int, float] | None = None
        for s in live_structs:
            tid = s.type_id
            if tid == UnitTypeId.PLANETARYFORTRESS:
                tier = 4
            elif tid in TIER_TH:
                tier = 3
            elif tid in TIER_TECH:
                tier = 2
            elif tid in STATIC_AA:
                tier = 0
            else:
                tier = 1

            d2 = cy_distance_to_squared(squad_pos, s.position)
            if tier >= 3:
                if d2 > 484.0 and not allow_global_bases:
                    continue
            elif tier == 2:
                if d2 > 484.0:
                    continue
            elif tier == 1:
                if d2 > 256.0:
                    continue
            else:
                if num_corruptors < 5 or d2 > 256.0:
                    continue

            aa_near = sum(
                1
                for e in enemy_aa_units
                if cy_distance_to_squared(e.position, s.position) < 121.0
            ) + sum(
                2
                for st in enemy_aa_structs
                if cy_distance_to_squared(st.position, s.position) < 121.0
            )
            if aa_near > max_aa:
                continue

            damaged_bonus = 1 if s.health_percentage < 0.95 else 0
            key = (tier, damaged_bonus, -d2)
            if best_key is None or key > best_key:
                best_key = key
                best_s = s

        return best_s

    def _control_vipers(
        self,
        vipers: list[Unit],
        pos_of_main: Point2,
        air_grid: np.ndarray,
    ) -> None:
        """Serral-style Hive Viper spellcaster controller:
        Consume -> Abduct Tanks/Thors/Liberators/BCs/Cyclones -> Parasitic Bomb flyers ->
        Blinding Cloud ranged clumps -> stay 7.5 tiles safely behind the main army."""
        ABDUCT_PRIORITY: dict[UnitTypeId, int] = {
            UnitTypeId.SIEGETANKSIEGED: 10,
            UnitTypeId.COLOSSUS: 10,
            UnitTypeId.CARRIER: 10,
            UnitTypeId.MOTHERSHIP: 10,
            UnitTypeId.LURKERMPBURROWED: 10,
            UnitTypeId.BROODLORD: 10,
            UnitTypeId.THOR: 9,
            UnitTypeId.THORAP: 9,
            UnitTypeId.BATTLECRUISER: 9,
            UnitTypeId.TEMPEST: 9,
            UnitTypeId.IMMORTAL: 9,
            UnitTypeId.DISRUPTOR: 9,
            UnitTypeId.LURKERMP: 9,
            UnitTypeId.VIPER: 9,
            UnitTypeId.LIBERATORAG: 8,
            UnitTypeId.ARCHON: 8,
            UnitTypeId.HIGHTEMPLAR: 8,
            UnitTypeId.INFESTOR: 8,
            UnitTypeId.SIEGETANK: 7,
            UnitTypeId.VOIDRAY: 7,
            UnitTypeId.RAVAGER: 7,
            UnitTypeId.ULTRALISK: 7,
            UnitTypeId.CYCLONE: 5,
        }
        RANGED_CLOUD_TYPES: set[UnitTypeId] = {
            UnitTypeId.MARINE,
            UnitTypeId.MARAUDER,
            UnitTypeId.SIEGETANKSIEGED,
            UnitTypeId.SIEGETANK,
            UnitTypeId.CYCLONE,
            UnitTypeId.GHOST,
            UnitTypeId.THOR,
            UnitTypeId.THORAP,
            UnitTypeId.COLOSSUS,
            UnitTypeId.IMMORTAL,
            UnitTypeId.STALKER,
            UnitTypeId.ARCHON,
            UnitTypeId.ADEPT,
            UnitTypeId.SENTRY,
            UnitTypeId.HIGHTEMPLAR,
            UnitTypeId.ROACH,
            UnitTypeId.RAVAGER,
            UnitTypeId.HYDRALISK,
            UnitTypeId.LURKERMPBURROWED,
            UnitTypeId.INFESTOR,
            UnitTypeId.QUEEN,
        }
        PBOMB_AIR_TYPES: set[UnitTypeId] = {
            UnitTypeId.MEDIVAC,
            UnitTypeId.BANSHEE,
            UnitTypeId.VIKINGFIGHTER,
            UnitTypeId.LIBERATOR,
            UnitTypeId.LIBERATORAG,
            UnitTypeId.RAVEN,
            UnitTypeId.CARRIER,
            UnitTypeId.INTERCEPTOR,
            UnitTypeId.PHOENIX,
            UnitTypeId.ORACLE,
            UnitTypeId.TEMPEST,
            UnitTypeId.MUTALISK,
            UnitTypeId.CORRUPTOR,
            UnitTypeId.VOIDRAY,
        }

        live_enemies = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and (not e.is_cloaked or e.is_revealed)
        ]
        abduct_targets = [e for e in live_enemies if e.type_id in ABDUCT_PRIORITY]
        pbomb_targets = [e for e in live_enemies if e.type_id in PBOMB_AIR_TYPES]
        cloud_targets = [e for e in live_enemies if e.type_id in RANGED_CLOUD_TYPES]
        enemy_aa = [e for e in live_enemies if e.can_attack_air]

        consume_structures = [
            s
            for s in self.ai.structures.ready
            if s.type_id
            in {
                UnitTypeId.HATCHERY,
                UnitTypeId.LAIR,
                UnitTypeId.HIVE,
                UnitTypeId.EVOLUTIONCHAMBER,
            }
            and s.health > 280.0
            and not any(
                cy_distance_to_squared(s.position, aa.position) < 144.0
                for aa in enemy_aa
            )
        ]
        backline_pos = Point2(cy_towards(pos_of_main, self.ai.start_location, 7.5))
        now = float(self.ai.time)

        # Prune expired Viper spell-dedup trackers (prevent 2-3 Vipers wasting energy on 1 target!)
        self._viper_abducted_until = {
            t: exp for t, exp in self._viper_abducted_until.items() if exp > now
        }
        self._viper_pbomb_until = {
            t: exp for t, exp in self._viper_pbomb_until.items() if exp > now
        }
        self._viper_cloud_until = [
            (pt, exp) for pt, exp in self._viper_cloud_until if exp > now
        ]

        # Live Psionic Storm centers — Vipers must dodge Storm just like Corruptors!
        viper_storms: list[Point2] = []
        try:
            for eff in self.ai.state.effects:
                if eff.id == EffectId.PSISTORMPERSISTENT:
                    viper_storms.extend(eff.positions)
        except Exception:
            pass

        siege_cloud_types = {
            UnitTypeId.SIEGETANKSIEGED,
            UnitTypeId.LURKERMPBURROWED,
        }
        abducted_this_frame: set[int] = set()
        pbombed_this_frame: set[int] = set()

        for viper in vipers:
            # Immediate Psionic Storm dodge so HT never melt Vipers before Abduct/Cloud!
            if viper_storms:
                in_storm = next(
                    (
                        sp
                        for sp in viper_storms
                        if cy_distance_to_squared(viper.position, sp) <= 10.24
                    ),
                    None,
                )
                if in_storm is not None:
                    dodge_pt = Point2(cy_towards(in_storm, viper.position, 5.0))
                    viper.move(dodge_pt)
                    continue

            # Keep channeling Consume until energy >= 175 (unless taking heavy fire)
            if (
                viper.orders
                and viper.orders[0].ability.id
                == AbilityId.VIPERCONSUMESTRUCTURE_VIPERCONSUME
                and viper.energy < 175
                and viper.health_percentage >= 0.45
            ):
                continue

            # Pull back low-HP Vipers immediately
            if viper.health_percentage < 0.42:
                m = CombatManeuver()
                m.add(KeepUnitSafe(viper, air_grid))
                m.add(
                    PathUnitToTarget(
                        viper, air_grid, self.ai.start_location, success_at_distance=6.0
                    )
                )
                self.ai.register_behavior(m)
                continue

            # Recharge energy via Consume when < 75 energy
            if viper.energy < 75:
                if consume_structures:
                    bldg = cy_closest_to(viper.position, consume_structures)
                    if cy_distance_to_squared(viper.position, bldg.position) <= 64.0:
                        viper(AbilityId.VIPERCONSUMESTRUCTURE_VIPERCONSUME, bldg)
                    else:
                        m = CombatManeuver()
                        m.add(KeepUnitSafe(viper, air_grid))
                        m.add(
                            PathUnitToTarget(
                                viper, air_grid, bldg.position, success_at_distance=4.0
                            )
                        )
                        self.ai.register_behavior(m)
                else:
                    m = CombatManeuver()
                    m.add(KeepUnitSafe(viper, air_grid))
                    m.add(
                        PathUnitToTarget(
                            viper, air_grid, self.ai.start_location, success_at_distance=6.0
                        )
                    )
                    self.ai.register_behavior(m)
                continue

            # Priority 1a: Blinding Cloud (100 energy, 11 range) BEFORE Abduct when >=2 Sieged Tanks
            # or Burrowed Lurkers (or >=5 dense ranged units) are clumped & not yet clouded!
            # Silences multiple Tanks from 11 range instead of flying into 22 Marines to yank 1 Tank.
            if viper.energy >= 100 and len(cloud_targets) >= 2:
                near_ranged_v = [
                    e
                    for e in cloud_targets
                    if cy_distance_to_squared(viper.position, e.position) <= 196.0
                    and not any(
                        cy_distance_to_squared(e.position, cp) <= 7.84
                        for cp, _ in self._viper_cloud_until
                    )
                ]
                if len(near_ranged_v) >= 2:
                    def _cloud_score(center_u: Unit) -> tuple[int, int]:
                        siege_hits = 0
                        total_hits = 0
                        for o in near_ranged_v:
                            if cy_distance_to_squared(center_u.position, o.position) <= 6.76:
                                total_hits += 1
                                if o.type_id in siege_cloud_types:
                                    siege_hits += 1
                        return (siege_hits, total_hits)

                    best_c = max(near_ranged_v, key=_cloud_score)
                    siege_hits, total_hits = _cloud_score(best_c)
                    if siege_hits >= 2 or total_hits >= 5:
                        viper(AbilityId.BLINDINGCLOUD_BLINDINGCLOUD, best_c.position)
                        self._viper_cloud_until.append((best_c.position, now + 5.0))
                        continue

            # Priority 1b: Abduct (75 energy, 9 range) high-value Siege Tanks / Colossi / Carriers /
            # Thors / BCs / Liberators — spread across DISTINCT targets so 2-3 Vipers never double-pull!
            near_abduct = [
                e
                for e in abduct_targets
                if cy_distance_to_squared(viper.position, e.position) <= 182.25
                and e.tag not in abducted_this_frame
                and e.tag not in self._viper_abducted_until
            ]
            if near_abduct:
                best_abduct = max(
                    near_abduct,
                    key=lambda e: (
                        ABDUCT_PRIORITY.get(e.type_id, 1),
                        -cy_distance_to_squared(viper.position, e.position),
                    ),
                )
                viper(AbilityId.EFFECT_ABDUCT, best_abduct)
                abducted_this_frame.add(best_abduct.tag)
                self._viper_abducted_until[best_abduct.tag] = now + 1.8
                continue

            # Priority 2: Parasitic Bomb (125 energy, 8 range) on stacked air — avoid stacking on
            # already-bombed flyers & prefer durable non-Interceptor hosts when available!
            if viper.energy >= 125 and len(pbomb_targets) >= 3:
                near_air_v = [
                    e
                    for e in pbomb_targets
                    if cy_distance_to_squared(viper.position, e.position) <= 169.0
                    and e.tag not in pbombed_this_frame
                    and e.tag not in self._viper_pbomb_until
                ]
                if len(near_air_v) >= 3:
                    best_air = max(
                        near_air_v,
                        key=lambda a: (
                            sum(
                                1
                                for o in near_air_v
                                if cy_distance_to_squared(a.position, o.position) <= 12.25
                            ),
                            0 if a.type_id == UnitTypeId.INTERCEPTOR else 1,
                        ),
                    )
                    clump_air = sum(
                        1
                        for o in near_air_v
                        if cy_distance_to_squared(best_air.position, o.position) <= 12.25
                    )
                    if clump_air >= 3:
                        viper(AbilityId.PARASITICBOMB_PARASITICBOMB, best_air)
                        pbombed_this_frame.add(best_air.tag)
                        self._viper_pbomb_until[best_air.tag] = now + 6.5
                        continue

            # Priority 3: Blinding Cloud fallback (100 energy, 11 range) on >=4 ranged Bio/Ground clump
            if viper.energy >= 100 and len(cloud_targets) >= 4:
                near_ranged_v = [
                    e
                    for e in cloud_targets
                    if cy_distance_to_squared(viper.position, e.position) <= 196.0
                    and not any(
                        cy_distance_to_squared(e.position, cp) <= 7.84
                        for cp, _ in self._viper_cloud_until
                    )
                ]
                if len(near_ranged_v) >= 4:
                    best_c = max(
                        near_ranged_v,
                        key=lambda r: sum(
                            1
                            for o in near_ranged_v
                            if cy_distance_to_squared(r.position, o.position) <= 9.0
                        ),
                    )
                    clump_r = sum(
                        1
                        for o in near_ranged_v
                        if cy_distance_to_squared(best_c.position, o.position) <= 9.0
                    )
                    if clump_r >= 4:
                        viper(AbilityId.BLINDINGCLOUD_BLINDINGCLOUD, best_c.position)
                        self._viper_cloud_until.append((best_c.position, now + 5.0))
                        continue

            # Default: shadow safely 7.5 tiles behind main army
            m = CombatManeuver()
            m.add(KeepUnitSafe(viper, air_grid))
            m.add(
                PathUnitToTarget(
                    viper, air_grid, backline_pos, success_at_distance=4.0
                )
            )
            self.ai.register_behavior(m)
