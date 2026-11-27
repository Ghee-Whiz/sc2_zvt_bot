"""
bot/really/bot/openings/macro_protoss.py
Deimos + negativeZero Hybrid Macro Protoss Engine for StandaloneV2Bot:
  - Clean 1-Gate Cyber Fast Expand (PvT/PvZ) / 2-Gate Robo adaptable opener (PvP)
  - negativeZero macro discipline: tight supply buffer (<2% supply block), continuous Probes
    to 78, proactive expansions (Nat ~1:25, 3rd ~3:50, 4th ~6:00, 5th ~8:00, 6th ~10:00)
  - Proper Gateway scaling (3 Gates on 2 bases -> 6-10 Gates on 3-4 bases) BEFORE extra gases
  - Direct, un-starvable Upgrade Engine (WarpGate -> Blink -> Extended Thermal Lance ->
    Charge -> +1/+2/+3 Ground Weapons & Armor -> Air/Tempest upgrades)
  - Smart Robo Cap: max 4 Colossi (with Thermal Lance!) -> Immortals -> Templar/Archon gas dump
  - Early Shield Battery defense (~2:10) + per-base Cannon/Battery scaling + 3:15 Observer
  - Active micro: defensive Blink-back Stalkers, Sentry Guardian Shield, Phoenix Graviton
    Beam lifts on Tanks/Immortals/Queens, AirCombat battery healing, coordinated deathball pushes.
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
)
from ares.behaviors.macro import (
    AutoSupply,
    BuildStructure,
    BuildWorkers,
    ExpansionController,
    GasBuildingController,
    MacroPlan,
    ProductionController,
    SpawnController,
    TechUp,
)
from ares.cache import property_cache_once_per_frame
from ares.consts import WORKER_TYPES, UnitRole, UnitTreeQueryType
from cython_extensions import (
    cy_center,
    cy_closest_to,
    cy_distance_to_squared,
    cy_towards,
    cy_unit_pending,
)
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit

from bot.combat.air_combat import AirCombat
from bot.combat.base_combat import BaseCombat
from bot.combat.ground_range_combat import GroundRangeCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES
from bot.openings.opening_base import OpeningBase

LIFT_PRIORITY_TARGETS: set[UnitTypeId] = {
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.SIEGETANK,
    UnitTypeId.IMMORTAL,
    UnitTypeId.COLOSSUS,
    UnitTypeId.GHOST,
    UnitTypeId.RAVAGER,
    UnitTypeId.QUEEN,
    UnitTypeId.HIGHTEMPLAR,
    UnitTypeId.INFESTOR,
}

LIGHT_AIR_ENEMIES: set[UnitTypeId] = {
    UnitTypeId.MUTALISK,
    UnitTypeId.BANSHEE,
    UnitTypeId.ORACLE,
    UnitTypeId.PHOENIX,
}

HEAVY_AIR_ENEMIES: set[UnitTypeId] = {
    UnitTypeId.TEMPEST,
    UnitTypeId.CARRIER,
    UnitTypeId.VOIDRAY,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.BROODLORD,
    UnitTypeId.MOTHERSHIP,
}

CAPITAL_AIR_ENEMIES: set[UnitTypeId] = {
    UnitTypeId.TEMPEST,
    UnitTypeId.CARRIER,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.BROODLORD,
    UnitTypeId.MOTHERSHIP,
}


class MacroPState(str, Enum):
    Defensive = "Defensive"
    Pressuring = "Pressuring"


class MacroProtoss(OpeningBase):
    _ground_combat: BaseCombat
    _air_combat: BaseCombat

    def __init__(self) -> None:
        super().__init__()
        self._state: MacroPState = MacroPState.Defensive
        self._blink_cd_until: dict[int, float] = {}
        self._stasis_cd_until: dict[int, float] = {}
        self._recent_storms: list[tuple[float, Point2]] = []
        self._oracle_recharging: set[int] = set()
        self._recent_revelations: list[tuple[float, Point2]] = []
        self._cached_def_traps: list[Point2] = []
        self._cached_def_traps_t: float = -99.0
        self._oracle_raid_idx: dict[int, int] = {}
        self._early_roach_warren_seen: bool = False
        self._oracles_built_total: int = 0
        self._lurkers_seen: bool = False
        self._pvp_splash_seen: bool = False
        self._mutas_seen: bool = False
        self._expand_wait_since: float = 0.0
        self._last_num_bases: int = 1
        self._blocked_expand_pos: Point2 | None = None
        self._blocked_expand_needs_obs: bool = False
        self._expand_hold_pos: Point2 | None = None
        self._expand_hold_until: float = 0.0
        self._recent_rev_clear: list[tuple[float, Point2]] = []
        self._evac_probe_tags: set[int] = set()
        self._last_repower_pylon_t: float = -99.0
        self._last_halluc_scout_t: float = 0.0
        self._halluc_scout_idx: int = 0
        self._seen_lurkers: list[tuple[float, Point2]] = []
        self._probe_pause_since: float = 0.0
        self._probe_resume_until: float = 0.0

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._ground_combat = GroundRangeCombat(ai, ai.config, ai.mediator)
        self._air_combat = AirCombat(ai, ai.config, ai.mediator)
        # PvP: open standard 2-Gate Cyber -> Stalkers + Robo -> Natural Nexus instead of
        # greedy 1-Gate 19 Nexus (which auto-loses to 2-Gate Adepts/Stalkers/Immortal!).
        # Keeps `chosen_opening == "MacroProtoss"` intact for iWSP & StandaloneV2Mixin.
        if ai.enemy_race == Race.Protoss:
            bor = getattr(ai, "build_order_runner", None)
            if bor is not None and "MacroProtossPvP" in bor.config.get("Builds", {}):
                bor.configure_opening_from_yml_file(
                    bor.config, "MacroProtossPvP", remove_completed=False
                )

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id == UnitTypeId.ORACLE:
            self._oracles_built_total += 1
        if unit.type_id in {
            UnitTypeId.ZEALOT,
            UnitTypeId.ADEPT,
            UnitTypeId.STALKER,
            UnitTypeId.SENTRY,
            UnitTypeId.IMMORTAL,
            UnitTypeId.COLOSSUS,
            UnitTypeId.HIGHTEMPLAR,
            UnitTypeId.ARCHON,
            UnitTypeId.PHOENIX,
            UnitTypeId.VOIDRAY,
            UnitTypeId.CARRIER,
            UnitTypeId.TEMPEST,
            UnitTypeId.ORACLE,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    def _check_lurkers_seen(self) -> bool:
        """Latches True as soon as a Lurker Den or Lurker is scouted so our anti-Lurker
        Skytoss (Carriers + Storm + Archons) transition stays locked in even when Lurkers
        leave vision."""
        if self._lurkers_seen:
            return True
        lurker_types = {
            UnitTypeId.LURKERMP,
            UnitTypeId.LURKERMPBURROWED,
            UnitTypeId.LURKERMPEGG,
        }
        if any(
            s.type_id == UnitTypeId.LURKERDENMP for s in self.ai.enemy_structures
        ) or any(u.type_id in lurker_types for u in self.ai.enemy_units):
            self._lurkers_seen = True
            return True
        try:
            en_army_l = self.ai.mediator.get_enemy_army_dict
            if any(en_army_l[ut] for ut in lurker_types):
                self._lurkers_seen = True
                return True
        except Exception:
            pass
        return False

    def _get_lurker_threat_positions(self) -> list[Point2]:
        """Tracks active Lurker positions from ALL 3 sources so burrowed Lurkers NEVER vanish
        outside vision and slaughter Probes/Nexuses unattended:
        1. Live LURKERMP / LURKERMPBURROWED units
        2. Ares memory LURKERMP / LURKERMPBURROWED units (last known burrow spot!)
        3. Live `EffectId.LURKERMP` spine effects (pinpoints unseen burrowed Lurkers firing!)"""
        now = self.ai.time
        lurker_types = {UnitTypeId.LURKERMP, UnitTypeId.LURKERMPBURROWED}
        live_pts: list[Point2] = []
        mem_pts: list[Point2] = []
        for e in self.ai.enemy_units:
            if e.type_id in lurker_types:
                if e.is_memory or e.is_snapshot:
                    mem_pts.append(e.position)
                else:
                    live_pts.append(e.position)
        # Live Lurker spine effects pin down even completely unseen burrowed Lurkers!
        for eff in getattr(self.ai.state, "effects", ()):
            if eff.id == EffectId.LURKERMP and eff.positions:
                pts = list(eff.positions)
                if pts:
                    live_pts.append(Point2(cy_center(pts)))

        # Merge fresh positions into short-term cache (16s retention)
        for pt in live_pts + mem_pts:
            if not any(
                cy_distance_to_squared(pt, old_pt) < 16.0
                for _, old_pt in self._seen_lurkers
            ):
                self._seen_lurkers.append((now, pt))
            else:
                self._seen_lurkers = [
                    (now, pt) if cy_distance_to_squared(pt, old_pt) < 16.0 else (ts, old_pt)
                    for ts, old_pt in self._seen_lurkers
                ]

        # Clear stale entries (>16s) or entries verified empty by a nearby Observer/Cannon
        detectors = list(self.ai.units(UnitTypeId.OBSERVER)) + list(
            self.ai.structures(UnitTypeId.PHOTONCANNON).ready
        )
        cleaned: list[tuple[float, Point2]] = []
        for ts, pt in self._seen_lurkers:
            if now - ts > 16.0:
                continue
            has_live_here = any(
                cy_distance_to_squared(pt, lp) < 36.0 for lp in live_pts
            )
            if not has_live_here and now - ts > 2.5 and any(
                cy_distance_to_squared(pt, d.position) < 64.0 for d in detectors
            ):
                continue
            cleaned.append((ts, pt))
        self._seen_lurkers = cleaned
        return [pt for _, pt in self._seen_lurkers]

    def _check_pvp_splash_seen(self) -> bool:
        """Latches True in PvP once enemy Disruptors or >=2 Colossi are scouted so we
        transition cleanly into Tempests + Carriers (un-hittable by Disruptors & Colossi!)."""
        if self._pvp_splash_seen:
            return True
        if self.ai.enemy_race != Race.Protoss:
            return False
        disruptor_types = {UnitTypeId.DISRUPTOR, UnitTypeId.DISRUPTORPHASED}
        if any(u.type_id in disruptor_types for u in self.ai.enemy_units):
            self._pvp_splash_seen = True
            return True
        en_colossi = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.COLOSSUS
        )
        try:
            en_arm = self.ai.mediator.get_enemy_army_dict
            if en_arm[UnitTypeId.DISRUPTOR] or en_arm[UnitTypeId.DISRUPTORPHASED]:
                self._pvp_splash_seen = True
                return True
            en_colossi = max(en_colossi, len(en_arm[UnitTypeId.COLOSSUS]))
        except Exception:
            pass
        if en_colossi >= 2:
            self._pvp_splash_seen = True
            return True
        return False

    @property
    def _under_early_pressure(self) -> bool:
        if self.ai.time < 195.0 and not self._early_roach_warren_seen:
            if any(
                s.type_id == UnitTypeId.ROACHWARREN for s in self.ai.enemy_structures
            ) or any(
                u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER}
                for u in self.ai.enemy_units
            ):
                self._early_roach_warren_seen = True
        harmless_early = {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.OVERLORDTRANSPORT,
            UnitTypeId.CHANGELING,
            UnitTypeId.CHANGELINGZEALOT,
            UnitTypeId.CHANGELINGZERGLING,
            UnitTypeId.CHANGELINGMARINE,
        }
        g_threats = [
            u
            for u in self.ai.mediator.get_main_ground_threats_near_townhall
            if u.type_id not in harmless_early
        ]
        # Ignore a lone scouting worker so it never aborts our 1:30 CyberneticsCore!
        # Past 4:00 with >= 12 army supply, require a real threat wave (>=4 ground or >=3 air)
        # so 1-2 stray Marauders/Lings never lock us on 1 base or freeze tech/expanding!
        non_worker_g = [u for u in g_threats if u.type_id not in WORKER_TYPES]
        min_g_pressure = 4 if (self.ai.time >= 240.0 and self.ai.supply_army >= 12) else 1
        if len(non_worker_g) >= min_g_pressure or (self.ai.time < 240.0 and len(g_threats) >= 2):
            return True
        a_threats = [
            u
            for u in self.ai.mediator.get_main_air_threats_near_townhall
            if u.type_id not in harmless_early
        ]
        min_a_pressure = 3 if (self.ai.time >= 240.0 and self.ai.supply_army >= 12) else 1
        if len(a_threats) >= min_a_pressure:
            return True
        # `get_did_enemy_rush` latches permanently once triggered (even from 1 early Zergling!):
        # only treat it as active early pressure while our army is still thin (< 16 supply).
        if (
            self.ai.time < 270.0
            and self.ai.mediator.get_did_enemy_rush
            and self.ai.supply_army < 16
        ):
            return True
        if self.ai.time < 270.0 and any(
            s.type_id == UnitTypeId.BUNKER
            and any(
                cy_distance_to_squared(s.position, th.position) < 676.0
                for th in self.ai.townhalls
            )
            for s in self.ai.enemy_structures
        ):
            return True
        return False

    @property
    def _early_marine_rush(self) -> bool:
        """True against an early (<4:30) pure-Marine / Proxy-Rax rush where Adepts (+12 vs Light)
        + Stalkers + 3-4 Gateways + Shield Batteries shred Marines, while building a blind Observer
        or freezing Gateways to save 275m for an Immortal gets us overrun."""
        if (
            self.ai.enemy_race != Race.Terran
            or self.ai.time >= 270.0
            or not self._under_early_pressure
        ):
            return False
        marines = sum(1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.MARINE)
        try:
            marines = max(
                marines, len(self.ai.mediator.get_enemy_army_dict[UnitTypeId.MARINE])
            )
        except Exception:
            pass
        if marines < 4:
            return False
        armored_t = {
            UnitTypeId.MARAUDER,
            UnitTypeId.SIEGETANK,
            UnitTypeId.SIEGETANKSIEGED,
            UnitTypeId.CYCLONE,
        }
        if any(u.type_id in armored_t for u in self.ai.enemy_units):
            return False
        # Never treat a BunkerRush as a pure-Marine rush: Immortals deal 50 bonus dmg vs Armored Bunkers!
        if any(
            s.type_id == UnitTypeId.BUNKER
            and any(
                cy_distance_to_squared(s.position, th.position) < 676.0
                for th in self.ai.townhalls
            )
            for s in self.ai.enemy_structures
        ):
            return False
        return True

    @property
    def _pvt_one_base_threat(self) -> bool:
        """True in PvT (<6:00) ONLY on positive scouting evidence of Banshee / StarportTechLab /
        Cloak / Cyclone harass — NEVER blindly assume 1-base when Terran's natural CC is unscouted
        (which delayed RoboticsBay to 5:35 and Colossus #1 to 8:00!)."""
        if self.ai.enemy_race != Race.Terran or self.ai.time >= 360.0:
            return False
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        if enemy_state is not None and enemy_state.cloak_threat_spotted:
            return True
        if any(
            s.type_id == UnitTypeId.STARPORTTECHLAB for s in self.ai.enemy_structures
        ) or any(
            u.type_id in {UnitTypeId.BANSHEE, UnitTypeId.CYCLONE}
            for u in self.ai.enemy_units
        ):
            return True
        try:
            en_arm = self.ai.mediator.get_enemy_army_dict
            if en_arm[UnitTypeId.BANSHEE] or en_arm[UnitTypeId.CYCLONE]:
                return True
        except Exception:
            pass
        return False

    def _scouted_early_oracle_window(
        self, ready_bases: int, has_robo: bool, has_bay: bool
    ) -> bool:
        """Situational early Stargate Oracle decision based on early-game scouting!
        Opens 2-base Stargate (~3:15 PvZ / ~3:55 PvP / ~4:15 PvT after RoboBay) ONLY when
        scouting confirms a macro/expanded opponent without an early rush (no 1:30 Roach Warren,
        no proxy/all-in); falls back to our rock-solid 3-base midgame timing otherwise."""
        if (
            self._under_early_pressure
            or self.ai.mediator.get_did_enemy_rush
            or ready_bases < 2
            or not has_robo
        ):
            return False
        enemy_expanded = bool(getattr(self.ai.mediator, "get_enemy_expanded", False))
        if not enemy_expanded:
            th_types = {
                UnitTypeId.HATCHERY,
                UnitTypeId.LAIR,
                UnitTypeId.HIVE,
                UnitTypeId.COMMANDCENTER,
                UnitTypeId.ORBITALCOMMAND,
                UnitTypeId.PLANETARYFORTRESS,
                UnitTypeId.NEXUS,
            }
            enemy_expanded = (
                sum(1 for s in self.ai.enemy_structures if s.type_id in th_types) >= 2
            )
        if not enemy_expanded:
            return False

        if self.ai.enemy_race == Race.Zerg:
            # Never delay RoboticsBay / Colossus #1 for an early 2-base Stargate in PvZ!
            return (
                has_bay
                and not self._early_roach_warren_seen
                and self.ai.time >= 265.0
                and self.ai.supply_army >= 12
            )
        if self.ai.enemy_race == Race.Protoss:
            dark_shrine = any(
                s.type_id == UnitTypeId.DARKSHRINE for s in self.ai.enemy_structures
            )
            return (
                not dark_shrine
                and self.ai.time >= 235.0
                and self.ai.supply_army >= 14
            )
        # PvT: never delay RoboticsBay/Colossi; only add early Stargate once RoboBay is started
        return has_bay and self.ai.time >= 255.0 and self.ai.supply_army >= 16

    @property
    def _enemy_air_profile(self) -> tuple[bool, bool]:
        """Returns `(needs_phoenix_light_aa, needs_heavy_aa)`.
        CRITICAL: Never trigger `need_heavy_aa` on Terran Vikings/Medivacs/Liberators!
        Vikings are anti-Colossus air-to-air; shutting off Immortals to build Void Rays
        into Marines+Vikings is a trap."""
        light_air_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id in LIGHT_AIR_ENEMIES
        )
        harass_air_cnt = sum(
            1
            for u in self.ai.enemy_units
            if u.type_id in {UnitTypeId.BANSHEE, UnitTypeId.ORACLE, UnitTypeId.MUTALISK}
        )
        heavy_air_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id in HEAVY_AIR_ENEMIES
        )
        capital_air_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id in CAPITAL_AIR_ENEMIES
        )
        muta_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.MUTALISK
        )
        corruptor_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.CORRUPTOR
        )
        spire_seen = any(
            s.type_id in {UnitTypeId.SPIRE, UnitTypeId.GREATERSPIRE}
            for s in self.ai.enemy_structures
        )
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            for ut in LIGHT_AIR_ENEMIES:
                light_air_cnt = max(light_air_cnt, len(en_army[ut]))
            for ut in (UnitTypeId.BANSHEE, UnitTypeId.ORACLE, UnitTypeId.MUTALISK):
                harass_air_cnt = max(harass_air_cnt, len(en_army[ut]))
            muta_cnt = max(muta_cnt, len(en_army[UnitTypeId.MUTALISK]))
            corruptor_cnt = max(corruptor_cnt, len(en_army[UnitTypeId.CORRUPTOR]))
            for ut in HEAVY_AIR_ENEMIES:
                heavy_air_cnt = max(heavy_air_cnt, len(en_army[ut]))
            for ut in CAPITAL_AIR_ENEMIES:
                capital_air_cnt = max(capital_air_cnt, len(en_army[ut]))
        except Exception:
            pass
        # CRITICAL: An anti-Colossus/Carrier Spire built alongside Hydras/Lurkers (or past 6:50)
        # is for Armored CORRUPTORS — NEVER shut off Colossi or build 8 Phoenixes into Corruptors!
        hydra_cnt = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.HYDRALISK
        )
        try:
            hydra_cnt = max(
                hydra_cnt,
                len(self.ai.mediator.get_enemy_army_dict[UnitTypeId.HYDRALISK]),
            )
        except Exception:
            pass
        lurker_den_seen = any(
            s.type_id == UnitTypeId.LURKERDENMP for s in self.ai.enemy_structures
        )
        early_muta_spire = (
            spire_seen
            and not self._lurkers_seen
            and not lurker_den_seen
            and hydra_cnt < 4
            and corruptor_cnt == 0
            and self.ai.time < 410.0
        )
        if muta_cnt >= 3 or early_muta_spire:
            self._mutas_seen = True
        elif (corruptor_cnt >= 1 or self._lurkers_seen or lurker_den_seen) and muta_cnt < 3:
            self._mutas_seen = False

        # Require >= 3 light/harass air units (or an early non-Lurker Zerg Spire!) before spending
        # on Phoenixes + Air +1 — never trigger Phoenixes against anti-Carrier Corruptor Spires!
        need_light = (
            light_air_cnt >= 3
            or harass_air_cnt >= 3
            or early_muta_spire
            or self._mutas_seen
        )
        need_heavy = capital_air_cnt >= 1 or heavy_air_cnt >= 3
        return need_light, need_heavy

    @property
    def _enemy_air_any(self) -> bool:
        """True if enemy has actual air-to-ground or capital air threats (Banshee/Oracle/Muta/
        Carrier/BC/VoidRay/Tempest/BroodLord) — intentionally EXCLUDES Terran Vikings & Medivacs
        so anti-Colossus Vikings never gut our Charge Zealot / Archon PvT composition!"""
        air_threats = LIGHT_AIR_ENEMIES | HEAVY_AIR_ENEMIES
        if any(u.type_id in air_threats for u in self.ai.enemy_units):
            return True
        try:
            en_army = self.ai.mediator.get_enemy_army_dict
            if any(en_army[ut] for ut in air_threats):
                return True
        except Exception:
            pass
        return False

    @property
    def _warp_target(self) -> Point2:
        # If any powered base is actively raided (e.g. Zergling runby at 3rd/4th/5th!),
        # warp reinforcements directly onto that threatened base!
        ready_pylons = self.ai.structures(UnitTypeId.PYLON).ready
        if ready_pylons and self.ai.townhalls.amount >= 2:
            g_threats = self.ai.mediator.get_main_ground_threats_near_townhall
            if g_threats:
                for th in self.ai.townhalls:
                    if any(
                        cy_distance_to_squared(e.position, th.position) < 256.0
                        for e in g_threats
                    ) and any(
                        cy_distance_to_squared(p.position, th.position) < 196.0
                        for p in ready_pylons
                    ):
                        return th.position
        if self.ai.townhalls.ready.amount >= 2:
            return self.ai.mediator.get_own_nat
        return self._macro_location

    @property_cache_once_per_frame
    def main_target(self) -> Point2:
        # When pushing with a large army (80+), ignore tiny <=4-unit runbys at outer bases
        # so our deathball finishes the enemy main while local reinforcements defend home!
        ignore_small_runby = (
            self._state == MacroPState.Pressuring and self.ai.supply_army >= 80
        )
        # Active Lurkers shelling ANY of our bases/mineral lines are ALWAYS an urgent home
        # threat — NEVER ignore 1-3 burrowed Lurkers killing 65 Probes and a Nexus!
        home_lurker_pts = [
            pt
            for pt in self._get_lurker_threat_positions()
            if any(
                cy_distance_to_squared(pt, th.position) < 576.0
                for th in self.ai.townhalls
            )
        ]
        if home_lurker_pts:
            return cy_closest_to(self._macro_location, home_lurker_pts)
        if ground_threats := self.ai.mediator.get_main_ground_threats_near_townhall:
            # Against early ProxyMarauder OR BunkerRush (<4:30, 0 Immortals, thin army): hold the
            # HIGH-GROUND main ramp with Batteries until Immortal #1 pops — NEVER suicide 1 lone
            # Stalker down the ramp into 3-4 Concussive Marauders or a loaded Bunker!
            early_bunker_threat = any(
                s.type_id == UnitTypeId.BUNKER
                and any(
                    cy_distance_to_squared(s.position, th.position) < 676.0
                    for th in self.ai.townhalls
                )
                for s in self.ai.enemy_structures
            )
            if (
                self.ai.enemy_race == Race.Terran
                and self.ai.time < 270.0
                and self.ai.supply_army < 14
                and not self.ai.mediator.get_own_army_dict[UnitTypeId.IMMORTAL]
                and (
                    early_bunker_threat
                    or any(e.type_id == UnitTypeId.MARAUDER for e in ground_threats)
                )
                and hasattr(self.ai, "main_base_ramp")
            ):
                ramp_top = self.ai.main_base_ramp.top_center
                if not any(
                    cy_distance_to_squared(e.position, ramp_top) < 100.0
                    or cy_distance_to_squared(e.position, self.ai.start_location) < 256.0
                    for e in ground_threats
                ):
                    return Point2(cy_towards(ramp_top, self.ai.start_location, 2.5))
            if not ignore_small_runby or len(ground_threats) >= 5:
                return Point2(cy_center(ground_threats))
        if air_threats := self.ai.mediator.get_main_air_threats_near_townhall:
            if not ignore_small_runby or len(air_threats) >= 5:
                return Point2(cy_center(air_threats))
        # Proxy static-defense threats (BunkerRush / CannonRush / Spine proxy) near our bases:
        # garrisoned Marines inside Bunkers don't appear in `enemy_units`, so target the Bunker directly!
        # Wait on high ground until Immortal #1 (or >=14 army supply) before breaking a loaded Bunker!
        proxy_static_types = {
            UnitTypeId.BUNKER,
            UnitTypeId.PHOTONCANNON,
            UnitTypeId.SPINECRAWLER,
        }
        proxy_static_threats = [
            s
            for s in self.ai.enemy_structures
            if s.type_id in proxy_static_types
            and any(
                cy_distance_to_squared(s.position, th.position) < 784.0
                for th in self.ai.townhalls
            )
        ]
        if proxy_static_threats and not ignore_small_runby:
            if (
                self.ai.enemy_race == Race.Terran
                and self.ai.time < 270.0
                and self.ai.supply_army < 14
                and not self.ai.mediator.get_own_army_dict[UnitTypeId.IMMORTAL]
                and any(s.type_id == UnitTypeId.BUNKER for s in proxy_static_threats)
                and hasattr(self.ai, "main_base_ramp")
            ):
                ramp_top = self.ai.main_base_ramp.top_center
                return Point2(cy_towards(ramp_top, self.ai.start_location, 2.5))
            return Point2(cy_center(proxy_static_threats))
        if self._state == MacroPState.Pressuring:
            return self.attack_target
        # Unified Expansion Escort: when our next expansion is blocked by Zerglings or Creep Tumors,
        # rally our ENTIRE staging army onto `_blocked_expand_pos` instead of fragmenting off a
        # 2-Stalker squad that gets surrounded and wiped by 30+ Speedlings!
        if self._blocked_expand_pos is not None and self.ai.supply_army >= 12:
            return self._blocked_expand_pos
        if self.ai.townhalls.amount >= 3:
            outer = max(
                self.ai.townhalls,
                key=lambda th: cy_distance_to_squared(
                    th.position, self.ai.start_location
                ),
            )
            return Point2(
                cy_towards(outer.position, self.ai.game_info.map_center, 5.0)
            )
        if self.ai.townhalls.amount >= 2:
            return Point2(
                cy_towards(
                    self.ai.mediator.get_own_nat, self.ai.game_info.map_center, 5.0
                )
            )
        return Point2(
            cy_towards(
                self.ai.main_base_ramp.top_center, self.ai.start_location, 3.0
            )
        )

    @staticmethod
    def _normalize_comp(
        comp: dict[UnitTypeId, dict[str, float | int]],
    ) -> dict[UnitTypeId, dict[str, float | int]]:
        """Guarantee proportions sum to exact 1.0 so Ares SpawnController never asserts."""
        total = sum(float(v["proportion"]) for v in comp.values())
        if total <= 0.0:
            return {UnitTypeId.STALKER: {"proportion": 1.0, "priority": 0}}
        out: dict[UnitTypeId, dict[str, float | int]] = {}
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
    def army_comp(self) -> dict[UnitTypeId, dict[str, float | int]]:
        return self._normalize_comp(self._raw_army_comp())

    def _raw_army_comp(self) -> dict[UnitTypeId, dict[str, float | int]]:
        own_structs = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        has_core = any(s.is_ready for s in own_structs[UnitTypeId.CYBERNETICSCORE])
        has_robo = any(s.is_ready for s in own_structs[UnitTypeId.ROBOTICSFACILITY])
        has_bay = any(s.is_ready for s in own_structs[UnitTypeId.ROBOTICSBAY])
        has_sg = any(s.is_ready for s in own_structs[UnitTypeId.STARGATE])
        has_beacon = any(s.is_ready for s in own_structs[UnitTypeId.FLEETBEACON])
        has_ta = any(s.is_ready for s in own_structs[UnitTypeId.TEMPLARARCHIVE])
        has_charge = UpgradeId.CHARGE in self.ai.state.upgrades

        num_colossi = len(own_army[UnitTypeId.COLOSSUS]) + cy_unit_pending(
            self.ai, UnitTypeId.COLOSSUS
        )
        num_sentries = len(own_army[UnitTypeId.SENTRY]) + cy_unit_pending(
            self.ai, UnitTypeId.SENTRY
        )
        need_light_aa, need_heavy_aa = self._enemy_air_profile

        # Cap Colossi at 3 (vs T) / 4 (vs Z) so excess Robo time builds Immortals (crushes Tanks/Thors/Roaches!)
        enemy_vikings = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.VIKINGFIGHTER
        )
        try:
            enemy_vikings = max(
                enemy_vikings,
                len(self.ai.mediator.get_enemy_army_dict[UnitTypeId.VIKINGFIGHTER]),
            )
        except Exception:
            pass
        storm_done_comp = UpgradeId.PSISTORMTECH in self.ai.state.upgrades
        vikings_shut_colossi_comp = (
            enemy_vikings >= 8 or (enemy_vikings >= 4 and storm_done_comp)
        )
        colossus_cap = (
            0
            if vikings_shut_colossi_comp
            else (
                2
                if enemy_vikings >= 4
                else (4 if self.ai.enemy_race == Race.Zerg else 3)
            )
        )
        want_more_colossi = has_bay and num_colossi < colossus_cap

        if not has_core:
            return {UnitTypeId.ZEALOT: {"proportion": 1.0, "priority": 0}}

        if self.ai.time < 280.0 and self._under_early_pressure:
            if self._early_marine_rush:
                return {
                    UnitTypeId.ADEPT: {"proportion": 0.50, "priority": 0},
                    UnitTypeId.STALKER: {"proportion": 0.45, "priority": 0},
                    UnitTypeId.ZEALOT: {"proportion": 0.05, "priority": 2},
                }
            if has_robo:
                return {
                    UnitTypeId.IMMORTAL: {"proportion": 0.35, "priority": 0},
                    UnitTypeId.STALKER: {"proportion": 0.55, "priority": 1},
                    UnitTypeId.ZEALOT: {"proportion": 0.10, "priority": 2},
                }
            return {
                UnitTypeId.STALKER: {"proportion": 0.85, "priority": 0},
                UnitTypeId.ZEALOT: {"proportion": 0.15, "priority": 1},
            }

        # Heavy capital-air response (Tempests/Carriers/BCs/BroodLords)
        if need_heavy_aa and has_sg:
            if has_beacon:
                return {
                    UnitTypeId.TEMPEST: {"proportion": 0.42, "priority": 0},
                    UnitTypeId.STALKER: {"proportion": 0.38, "priority": 1},
                    UnitTypeId.ZEALOT: {"proportion": 0.20, "priority": 2},
                }
            return {
                UnitTypeId.VOIDRAY: {"proportion": 0.36, "priority": 0},
                UnitTypeId.STALKER: {"proportion": 0.44, "priority": 1},
                UnitTypeId.ZEALOT: {"proportion": 0.20, "priority": 2},
            }

        # Anti-Muta / Anti-Banshee Phoenix + Blink Stalker + Archon blend
        # CRITICAL: Against Mutalisks, drop ground-only Colossi/Immortals so gas flows into
        # Phoenixes, Blink Stalkers, and Bio-splash Archons!
        phx_cap_comp = 10 if self._mutas_seen else 6
        real_phx_cnt = sum(
            1 for u in own_army[UnitTypeId.PHOENIX] if not u.is_hallucination
        )
        if need_light_aa and has_sg and real_phx_cnt < phx_cap_comp:
            if self._mutas_seen:
                comp = {
                    UnitTypeId.PHOENIX: {"proportion": 0.24, "priority": 0},
                    UnitTypeId.STALKER: {"proportion": 0.52, "priority": 0},
                    UnitTypeId.ZEALOT: {"proportion": 0.08, "priority": 3},
                }
                if has_ta:
                    comp[UnitTypeId.HIGHTEMPLAR] = {"proportion": 0.16, "priority": 0}
                return comp
            comp = {
                UnitTypeId.PHOENIX: {"proportion": 0.26, "priority": 0},
                UnitTypeId.STALKER: {"proportion": 0.46, "priority": 1},
                UnitTypeId.ZEALOT: {"proportion": 0.12, "priority": 3},
            }
            if want_more_colossi:
                comp[UnitTypeId.COLOSSUS] = {"proportion": 0.16, "priority": 1}
            elif has_robo:
                comp[UnitTypeId.IMMORTAL] = {"proportion": 0.16, "priority": 1}
            return comp

        # Against early air harass (even 1-2 Cloak Banshees/Oracles) prior to Stargate: Stalkers + Immortals!
        if self._enemy_air_any:
            if has_robo:
                comp = {
                    UnitTypeId.STALKER: {"proportion": 0.58, "priority": 0},
                    UnitTypeId.IMMORTAL: {"proportion": 0.28, "priority": 1},
                    UnitTypeId.ZEALOT: {"proportion": 0.14, "priority": 3},
                }
                if want_more_colossi:
                    comp[UnitTypeId.COLOSSUS] = {"proportion": 0.14, "priority": 1}
                    comp[UnitTypeId.IMMORTAL] = {"proportion": 0.14, "priority": 2}
                return comp
            return {
                UnitTypeId.STALKER: {"proportion": 0.88, "priority": 0},
                UnitTypeId.ZEALOT: {"proportion": 0.12, "priority": 2},
            }

        # High-gas Archon dump (spends excess gas cleanly into tanky splash Archons,
        # without starving Carriers when anti-Lurker Skytoss FleetBeacon is ramping up!)
        num_carriers_comp = len(own_army[UnitTypeId.CARRIER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.CARRIER)
        )
        skytoss_ramping = (
            self.ai.enemy_race == Race.Zerg
            and self._lurkers_seen
            and has_beacon
            and num_carriers_comp < 6
        )
        want_ht_for_archon = (
            has_ta
            and self.ai.vespene >= (550 if skytoss_ramping else 275)
            and len(own_army[UnitTypeId.ARCHON]) < 6
        )

        # Matchup-specific macro compositions (Stalker/Immortal/Colossus ALWAYS higher priority than Zealot!)
        if self.ai.enemy_race == Race.Terran:
            if has_robo:
                enemy_tanks = sum(
                    1
                    for u in self.ai.enemy_units
                    if u.type_id in {UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}
                )
                try:
                    en_arm_t = self.ai.mediator.get_enemy_army_dict
                    enemy_tanks = max(
                        enemy_tanks,
                        len(en_arm_t[UnitTypeId.SIEGETANK])
                        + len(en_arm_t[UnitTypeId.SIEGETANKSIEGED]),
                    )
                except Exception:
                    pass
                heavy_tanks = has_charge and enemy_tanks >= 3
                comp = {
                    UnitTypeId.STALKER: {
                        "proportion": 0.36 if heavy_tanks else 0.44,
                        "priority": 1,
                    },
                    UnitTypeId.ZEALOT: {
                        "proportion": 0.38 if heavy_tanks else (0.30 if has_charge else 0.16),
                        "priority": 1 if heavy_tanks else 2,
                    },
                }
                if want_more_colossi:
                    comp[UnitTypeId.COLOSSUS] = {"proportion": 0.16, "priority": 0}
                    comp[UnitTypeId.IMMORTAL] = {"proportion": 0.12, "priority": 1}
                else:
                    comp[UnitTypeId.IMMORTAL] = {"proportion": 0.26, "priority": 0}
                if want_ht_for_archon:
                    comp[UnitTypeId.HIGHTEMPLAR] = {"proportion": 0.10, "priority": 0}
                if num_sentries < 1 and self.ai.supply_army >= 26:
                    comp[UnitTypeId.SENTRY] = {"proportion": 0.04, "priority": 3}
                return comp
            return {
                UnitTypeId.STALKER: {"proportion": 0.82, "priority": 0},
                UnitTypeId.ZEALOT: {"proportion": 0.18, "priority": 2},
            }

        if self.ai.enemy_race == Race.Zerg:
            if has_robo:
                comp = {
                    UnitTypeId.STALKER: {"proportion": 0.34, "priority": 1},
                    UnitTypeId.ZEALOT: {
                        "proportion": 0.32 if has_charge else 0.20,
                        "priority": 2,
                    },
                }
                if want_more_colossi:
                    comp[UnitTypeId.COLOSSUS] = {"proportion": 0.20, "priority": 0}
                    comp[UnitTypeId.IMMORTAL] = {"proportion": 0.20, "priority": 0}
                else:
                    comp[UnitTypeId.IMMORTAL] = {"proportion": 0.36, "priority": 0}
                if want_ht_for_archon:
                    comp[UnitTypeId.HIGHTEMPLAR] = {"proportion": 0.12, "priority": 0}
                if num_sentries < 2 and self.ai.supply_army >= 16 and not self._under_early_pressure:
                    comp[UnitTypeId.SENTRY] = {"proportion": 0.08, "priority": 1}
                return comp
            return {
                UnitTypeId.STALKER: {"proportion": 0.72, "priority": 0},
                UnitTypeId.ZEALOT: {"proportion": 0.20, "priority": 2},
                UnitTypeId.ADEPT: {"proportion": 0.08, "priority": 2},
            }

        # PvP: Immortal + Colossus + Blink Stalker + Charge Zealot + Archon core!
        # Only transition to Tempest late game (4+ bases & 90+ army) or vs heavy air (handled above).
        if has_beacon and has_sg and (need_heavy_aa or self.ai.supply_army >= 90):
            return {
                UnitTypeId.TEMPEST: {"proportion": 0.34, "priority": 0},
                UnitTypeId.IMMORTAL: {"proportion": 0.22, "priority": 1},
                UnitTypeId.STALKER: {"proportion": 0.28, "priority": 2},
                UnitTypeId.ZEALOT: {"proportion": 0.16, "priority": 3},
            }
        if has_robo:
            comp = {
                UnitTypeId.STALKER: {"proportion": 0.42, "priority": 1},
                UnitTypeId.ZEALOT: {
                    "proportion": 0.22 if has_charge else 0.14,
                    "priority": 2,
                },
            }
            if want_more_colossi:
                comp[UnitTypeId.COLOSSUS] = {"proportion": 0.18, "priority": 0}
                comp[UnitTypeId.IMMORTAL] = {"proportion": 0.18, "priority": 0}
            else:
                comp[UnitTypeId.IMMORTAL] = {"proportion": 0.34, "priority": 0}
            if want_ht_for_archon:
                comp[UnitTypeId.HIGHTEMPLAR] = {"proportion": 0.10, "priority": 0}
            return comp
        return {
            UnitTypeId.STALKER: {"proportion": 0.80, "priority": 0},
            UnitTypeId.ADEPT: {"proportion": 0.20, "priority": 1},
        }

    async def on_step(self) -> None:
        if not self.ai.build_order_runner.build_completed and (
            self.ai.time >= 140.0
            or (self.ai.minerals >= 550 and self.ai.time >= 105.0)
            or self._under_early_pressure
        ):
            self.ai.build_order_runner.set_build_completed()

        if self.ai.build_order_runner.build_completed:
            self._morph_warpgates()
            self._morph_archons()
            self._direct_upgrades()
            self._macro()
            self._handle_chrono_boosts()
            self._heal_structures(
                {
                    UnitTypeId.NEXUS,
                    UnitTypeId.PYLON,
                    UnitTypeId.GATEWAY,
                    UnitTypeId.WARPGATE,
                    UnitTypeId.ROBOTICSFACILITY,
                    UnitTypeId.STARGATE,
                }
            )

        self._update_aggro_state()
        self._micro()

    def _morph_warpgates(self) -> None:
        if UpgradeId.WARPGATERESEARCH not in self.ai.state.upgrades:
            return
        for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
            if gate.is_powered:
                gate(AbilityId.MORPH_WARPGATE)

    def _morph_archons(self) -> None:
        """Morph excess or drained High Templars into Archons!
        Once Psionic Storm is researched (or nearly done), keep up to 3 charged HTs
        (energy >= 55) as Storm casters and merge drained/hurt/excess HTs into Archons.
        NOTE: MORPH_ARCHON is in burnysc2's COMBINEABLE_ABILITIES and takes target=None."""
        hts = [
            u
            for u in self.ai.units(UnitTypeId.HIGHTEMPLAR).ready
            if not u.is_using_ability(AbilityId.MORPH_ARCHON)
        ]
        if len(hts) < 2:
            return
        storm_ready = (
            UpgradeId.PSISTORMTECH in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.PSISTORMTECH) > 0.5
        )
        if storm_ready:
            # Always keep Archons rolling (never sit on 4 HTs / 0 Archons!):
            # cap Storm HTs at 1 during Muta flood (<5 Archons) and at 2 while Archons < 4!
            cur_archon_cnt = self.ai.units(UnitTypeId.ARCHON).amount
            if self._mutas_seen and cur_archon_cnt < 5:
                max_keep_ht = 1
            elif cur_archon_cnt < 4:
                max_keep_ht = 2
            else:
                max_keep_ht = 3
            # Sort highest energy first; keep up to max_keep_ht healthy charged casters, merge the rest
            hts.sort(key=lambda u: -u.energy)
            keep_casters: list[Unit] = []
            merge_pool: list[Unit] = []
            for ht in hts:
                if (
                    len(keep_casters) < max_keep_ht
                    and ht.energy >= 55
                    and ht.health_percentage >= 0.45
                ):
                    keep_casters.append(ht)
                else:
                    merge_pool.append(ht)
            to_merge = merge_pool
        else:
            to_merge = hts

        if len(to_merge) >= 2:
            for i in range(0, len(to_merge) - 1, 2):
                to_merge[i](AbilityId.MORPH_ARCHON)
                to_merge[i + 1](AbilityId.MORPH_ARCHON)

    def _try_research(self, struct_type: UnitTypeId, upgrade_id: UpgradeId) -> bool:
        if (
            upgrade_id in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(upgrade_id) > 0
        ):
            return False
        if not self.ai.can_afford(upgrade_id):
            return False
        for s in self.ai.structures(struct_type).ready.idle:
            if s.is_powered:
                s.research(upgrade_id)
                return True
        return False

    def _try_research_ordered(
        self, struct_type: UnitTypeId, upgrade_order: tuple[UpgradeId, ...]
    ) -> bool:
        """Strictly research upgrades in order (never bypass Blink 150/150 to buy Charge 100/100!)."""
        for upg in upgrade_order:
            if (
                upg in self.ai.state.upgrades
                or self.ai.already_pending_upgrade(upg) > 0
            ):
                continue
            return self._try_research(struct_type, upg)
        return False

    def _direct_upgrades(self) -> None:
        """Direct, un-starvable upgrade dispatcher (runs BEFORE SpawnController!).
        Fixes the UpgradeController starvation bug so Blink, Thermal Lance, Charge,
        and +1/+2/+3 Ground Weapons/Armor always fire in strict priority order."""
        # 1. Cyber Core: WarpGate first, then Air Weapons/Armor ONLY when building combat air
        #    (never spend 250m/250g on Air upgrades just for 1-2 utility Stasis-Trap Oracles!)
        need_light_aa, need_heavy_aa = self._enemy_air_profile
        lurkers_active = self._check_lurkers_seen()
        pvp_splash_active = self._check_pvp_splash_seen()
        own_army_upg = self.ai.mediator.get_own_army_dict
        real_air_combat_cnt = (
            len(own_army_upg[UnitTypeId.CARRIER])
            + len(own_army_upg[UnitTypeId.TEMPEST])
            + len(own_army_upg[UnitTypeId.VOIDRAY])
            + int(cy_unit_pending(self.ai, UnitTypeId.CARRIER))
            + int(cy_unit_pending(self.ai, UnitTypeId.TEMPEST))
            + int(cy_unit_pending(self.ai, UnitTypeId.VOIDRAY))
        )
        real_phx_cnt = sum(
            1 for u in own_army_upg[UnitTypeId.PHOENIX] if not u.is_hallucination
        )
        # NEVER burn 425m/425g on Air Weapons/Armor in PvZ before we actually have >=2 combat air
        # units (or active heavy-AA / Muta defense) — saves massive gas for Colossi & Storm!
        active_air_combat = (
            real_air_combat_cnt >= 2
            or real_phx_cnt >= 4
            or need_heavy_aa
            or self._mutas_seen
        )
        if (
            UpgradeId.WARPGATERESEARCH not in self.ai.state.upgrades
            and self.ai.already_pending_upgrade(UpgradeId.WARPGATERESEARCH) == 0
        ):
            self._try_research(UnitTypeId.CYBERNETICSCORE, UpgradeId.WARPGATERESEARCH)
        elif self.ai.structures(UnitTypeId.STARGATE).ready and active_air_combat:
            # Carriers & Tempests scale massively with Air Weapons!
            air_order = (
                (
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL1,
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL2,
                    UpgradeId.PROTOSSAIRARMORSLEVEL1,
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL3,
                    UpgradeId.PROTOSSAIRARMORSLEVEL2,
                    UpgradeId.PROTOSSAIRARMORSLEVEL3,
                )
                if (lurkers_active or pvp_splash_active or self._mutas_seen)
                else (
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL1,
                    UpgradeId.PROTOSSAIRARMORSLEVEL1,
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL2,
                    UpgradeId.PROTOSSAIRARMORSLEVEL2,
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL3,
                    UpgradeId.PROTOSSAIRARMORSLEVEL3,
                )
            )
            self._try_research_ordered(UnitTypeId.CYBERNETICSCORE, air_order)

        # 2. Robotics Bay: Extended Thermal Lance (mandatory before pushing with Colossi!)
        self._try_research(UnitTypeId.ROBOTICSBAY, UpgradeId.EXTENDEDTHERMALLANCE)

        # 3. Twilight Council: Blink strictly first in PvT/PvP OR vs Zerg Mutalisks;
        #    in standard PvZ get Charge first, and hold BlinkTech (150g) until >=2 Colossi
        #    (or 7:30) so Twilight never steals gas from Colossus #1/#2!
        num_col_upg = len(own_army_upg[UnitTypeId.COLOSSUS]) + int(
            cy_unit_pending(self.ai, UnitTypeId.COLOSSUS)
        )
        if self.ai.enemy_race == Race.Zerg and not self._mutas_seen:
            twi_order = (
                (UpgradeId.CHARGE, UpgradeId.BLINKTECH)
                if (num_col_upg >= 2 or self.ai.time >= 450.0)
                else (UpgradeId.CHARGE,)
            )
        else:
            twi_order = (UpgradeId.BLINKTECH, UpgradeId.CHARGE)
        self._try_research_ordered(UnitTypeId.TWILIGHTCOUNCIL, twi_order)

        # 4. Forge: +1 Weapons -> +1 Armor -> +2 Weapons -> +2 Armor -> +3/+3
        self._try_research_ordered(
            UnitTypeId.FORGE,
            (
                UpgradeId.PROTOSSGROUNDWEAPONSLEVEL1,
                UpgradeId.PROTOSSGROUNDARMORSLEVEL1,
                UpgradeId.PROTOSSGROUNDWEAPONSLEVEL2,
                UpgradeId.PROTOSSGROUNDARMORSLEVEL2,
                UpgradeId.PROTOSSGROUNDWEAPONSLEVEL3,
                UpgradeId.PROTOSSGROUNDARMORSLEVEL3,
            ),
        )

        # 5. Templar Archive: Psionic Storm (shreds Marines/Marauders/Hydras/Zerglings/Stalkers!)
        self._try_research(UnitTypeId.TEMPLARARCHIVE, UpgradeId.PSISTORMTECH)

        # 6. Fleet Beacon: Anion Pulse-Crystals (+2 Phoenix range vs Mutas!) & Tectonic Destabilizers
        if (
            self._mutas_seen
            and self.ai.units(UnitTypeId.PHOENIX).amount >= 4
        ):
            self._try_research(
                UnitTypeId.FLEETBEACON, UpgradeId.PHOENIXRANGEUPGRADE
            )
        if (
            self.ai.units(UnitTypeId.TEMPEST).amount
            + int(cy_unit_pending(self.ai, UnitTypeId.TEMPEST))
            >= 1
        ):
            self._try_research(
                UnitTypeId.FLEETBEACON, UpgradeId.TEMPESTGROUNDATTACKUPGRADE
            )

    def _macro(self) -> None:
        macro = MacroPlan()

        own_structs = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        num_bases = self.ai.townhalls.amount + self.ai.already_pending(UnitTypeId.NEXUS)
        ready_bases = self.ai.townhalls.ready.amount
        has_core = bool(own_structs[UnitTypeId.CYBERNETICSCORE])
        core_ready = any(s.is_ready for s in own_structs[UnitTypeId.CYBERNETICSCORE])
        num_gates = (
            len(own_structs[UnitTypeId.GATEWAY])
            + len(own_structs[UnitTypeId.WARPGATE])
            + self.ai.already_pending(UnitTypeId.GATEWAY)
        )
        num_robos = len(own_structs[UnitTypeId.ROBOTICSFACILITY]) + self.ai.already_pending(
            UnitTypeId.ROBOTICSFACILITY
        )

        # 1. Supply Hygiene (negativeZero <1% target):
        #    Ensure the natural AND every outer base (3rd/4th/5th+) get a Pylon so Shield Batteries,
        #    Photon Cannons, and emergency Warp-ins actually have power at every mineral line!
        nat_pos = self.ai.mediator.get_own_nat
        all_pylons_cur = self.ai.structures(UnitTypeId.PYLON)
        nat_has_pylon = any(
            cy_distance_to_squared(p.position, nat_pos) < 169.0
            for p in all_pylons_cur
        )
        need_nat_pylon = (
            self.ai.townhalls.amount >= 2
            and all_pylons_cur.amount >= 2
            and not nat_has_pylon
        )
        unpowered_outer_base: Point2 | None = None
        if not need_nat_pylon and self.ai.townhalls.amount >= 3 and self.ai.time >= 250.0:
            g_grid_py = self.ai.mediator.get_ground_grid
            for th in self.ai.townhalls:
                if cy_distance_to_squared(th.position, self.ai.start_location) < 64.0:
                    continue
                if th.build_progress < 0.65:
                    continue
                if not any(
                    cy_distance_to_squared(p.position, th.position) < 169.0
                    for p in all_pylons_cur
                ) and self.ai.mediator.is_position_safe(grid=g_grid_py, position=th.position):
                    unpowered_outer_base = th.position
                    break
        pylon_loc = (
            nat_pos
            if need_nat_pylon
            else (
                unpowered_outer_base
                if unpowered_outer_base is not None
                else (
                    self._warp_target
                    if all_pylons_cur.amount >= 6
                    else self._macro_location
                )
            )
        )
        macro.add(
            AutoSupply(
                base_location=pylon_loc,
                return_true_if_supply_required=True,
            )
        )
        supply_buffer = min(16, max(8, num_gates + num_robos * 3 + 2))
        max_pending_pylons = 2 if self.ai.supply_used >= 70 else 1
        if (
            (
                need_nat_pylon
                or (
                    unpowered_outer_base is not None
                    and self.ai.already_pending(UnitTypeId.PYLON) == 0
                    and self.ai.minerals >= 150
                )
                or (
                    self.ai.supply_cap < 200
                    and self.ai.supply_used >= 20
                    and self.ai.supply_left <= supply_buffer
                )
            )
            and self.ai.already_pending(UnitTypeId.PYLON) < max_pending_pylons
            and self.ai.minerals >= 100
        ):
            macro.add(
                BuildStructure(
                    base_location=pylon_loc,
                    structure_id=UnitTypeId.PYLON,
                    production=False,
                    to_count=all_pylons_cur.amount + 1,
                )
            )

        # 1b. Emergency Repower Pylon: if Terran/Zerg sniped our main Pylons and left a ready
        #     Robo/Gateway/WarpGate/Stargate UNPOWERED (even when supply_left >= 0!), immediately
        #     rebuild a Pylon right next to it so production NEVER goes dark while floating 700m!
        unpowered_prod = [
            s
            for ut in (
                UnitTypeId.ROBOTICSFACILITY,
                UnitTypeId.GATEWAY,
                UnitTypeId.WARPGATE,
                UnitTypeId.STARGATE,
            )
            for s in own_structs[ut]
            if s.is_ready and not s.is_powered
        ]
        if (
            unpowered_prod
            and self.ai.minerals >= 100
            and self.ai.structure_pending(UnitTypeId.PYLON) == 0
            and self.ai.time - self._last_repower_pylon_t >= 8.0
        ):
            pending_pylons = [
                p for p in self.ai.structures(UnitTypeId.PYLON) if not p.is_ready
            ]
            repower_tgt = unpowered_prod[0]
            if not any(
                cy_distance_to_squared(p.position, repower_tgt.position) < 42.25
                for p in pending_pylons
            ):
                placed_repower = False
                g_grid_rp = self.ai.mediator.get_ground_grid
                for dist_r in (2.5, 3.5, 4.5):
                    for dx, dy in (
                        (0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
                        (1, 1), (-1, 1), (1, -1), (-1, -1),
                    ):
                        base_rp = Point2(
                            cy_towards(
                                repower_tgt.position, self.ai.start_location, dist_r
                            )
                        )
                        cand_rp = Point2((round(base_rp.x + dx), round(base_rp.y + dy)))
                        if (
                            self.ai.in_map_bounds(cand_rp)
                            and self.ai.mediator.can_place_structure(
                                position=cand_rp, structure_type=UnitTypeId.PYLON
                            )
                            and self.ai.mediator.is_position_safe(
                                grid=g_grid_rp, position=cand_rp
                            )
                        ):
                            w_rp = self.ai.mediator.select_worker(target_position=cand_rp)
                            if w_rp is not None:
                                self.ai.mediator.build_with_specific_worker(
                                    worker=w_rp,
                                    structure_type=UnitTypeId.PYLON,
                                    pos=cand_rp,
                                )
                                self._last_repower_pylon_t = self.ai.time
                                placed_repower = True
                                break
                    if placed_repower:
                        break
                if not placed_repower:
                    self._last_repower_pylon_t = self.ai.time
                    macro.add(
                        BuildStructure(
                            base_location=self._macro_location,
                            structure_id=UnitTypeId.PYLON,
                            production=False,
                            to_count=self.ai.structures(UnitTypeId.PYLON).amount + 1,
                        )
                    )

        # 2. Continuous Probes up to 80 across 4-6+ bases:
        #    Colab `19_sweep_react_cut_workers` proved capping early rush Probe pauses at ~20s
        #    (and ONLY when enemies are actually threatening our bases!) prevents 3-minute
        #    worker freezes like PvP ProxyRoboImmortal (22w stuck 2:00->5:00).
        now_t = self.ai.time
        active_home_attack = bool(
            [
                u
                for u in self.ai.mediator.get_main_ground_threats_near_townhall
                if u.type_id not in WORKER_TYPES
            ]
            or self.ai.mediator.get_main_air_threats_near_townhall
            or any(
                s.type_id == UnitTypeId.BUNKER
                and any(
                    cy_distance_to_squared(s.position, th.position) < 676.0
                    for th in self.ai.townhalls
                )
                for s in self.ai.enemy_structures
            )
        )
        want_early_pause = (
            active_home_attack
            and now_t < 280.0
            and self.ai.supply_army < 14
            and self.ai.minerals < 200
            and self.ai.supply_workers >= 18
        )
        early_pause_active = False
        if want_early_pause:
            if now_t < self._probe_resume_until and self.ai.supply_army >= 4:
                early_pause_active = False
            else:
                if self._probe_pause_since <= 0.0:
                    self._probe_pause_since = now_t
                if now_t - self._probe_pause_since <= 22.0 or self.ai.supply_army < 4:
                    early_pause_active = True
                else:
                    # 15s Probe-resume window after 22s cut so economy never freezes!
                    self._probe_pause_since = 0.0
                    self._probe_resume_until = now_t + 15.0
        else:
            self._probe_pause_since = 0.0

        pause_probes = bool(
            early_pause_active
            or (
                active_home_attack
                and self.ai.structures(UnitTypeId.ROBOTICSFACILITY).ready.idle
                and self.ai.vespene >= 100
                and self.ai.minerals < 275
                and self.ai.supply_army < 12
                and self.ai.supply_workers >= 12
            )
            or (
                now_t >= 420.0
                and self.ai.supply_army < 12
                and self.ai.supply_workers >= 28
            )
            or (
                now_t >= 420.0
                and self.ai.supply_workers >= 55
                and self.ai.minerals < 250
                and bool(self._evac_probe_tags)
            )
        )
        if not pause_probes:
            macro.add(BuildWorkers(min(80, max(22, self.ai.townhalls.amount * 22))))

        has_robo_any = bool(own_structs[UnitTypeId.ROBOTICSFACILITY]) or bool(
            self.ai.already_pending(UnitTypeId.ROBOTICSFACILITY)
        )
        pvt_1base = self._pvt_one_base_threat

        # 3. Ensure Cyber Core always exists
        if (
            not has_core
            and self.ai.already_pending(UnitTypeId.CYBERNETICSCORE) == 0
            and self.ai.structures(UnitTypeId.GATEWAY).ready
        ):
            macro.add(
                TechUp(
                    desired_tech=UnitTypeId.CYBERNETICSCORE,
                    base_location=self._macro_location,
                )
            )

        need_light_aa, need_heavy_aa = self._enemy_air_profile

        # 3b. Direct Robotics Facility production (Observer / Colossus / Immortal) BEFORE Gateways/Tech!
        # CRITICAL: Skip ground-only Immortals/Colossi when enemy is massing heavy air (Tempests/Carriers/BCs)!
        # And in PvZ, ALWAYS build at least 2 Immortals BEFORE the first Observer (crushes RavagerRush!).
        saving_for_robo = False
        idle_robos = [
            r
            for r in self.ai.structures(UnitTypeId.ROBOTICSFACILITY).ready.idle
            if r.is_powered
        ]
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        cloak_spotted = bool(
            enemy_state is not None and enemy_state.cloak_threat_spotted
        )
        lurkers_seen = self._check_lurkers_seen()
        pvp_splash_seen = self._check_pvp_splash_seen()
        has_beacon_ready = any(
            s.is_ready for s in own_structs[UnitTypeId.FLEETBEACON]
        )
        # CRITICAL PvZ fix: NEVER suicide our 6:00-8:30 ground defense into premature 3-Stargate
        # FleetBeacon Skytoss while we only have 0-1 Colossus & 35 army supply! First crush Zerg's
        # 7:00 Hydra/Ling/Lurker wave with 3-4 Colossi + Immortals + Charge Zealots + Storm/Archons,
        # THEN transition into Carriers once stabilized on 4 bases with >=85 army supply (9:30+)!
        want_skytoss = (
            self.ai.enemy_race == Race.Zerg
            and lurkers_seen
            and ready_bases >= (3 if has_beacon_ready else 4)
            and self.ai.time >= 570.0
            and self.ai.supply_army >= (70 if has_beacon_ready else 85)
        )
        want_pvp_skytoss = (
            self.ai.enemy_race == Race.Protoss
            and pvp_splash_seen
            and ready_bases >= 3
            and self.ai.time >= 420.0
        )
        want_any_skytoss = want_skytoss or want_pvp_skytoss
        muta_defense = (
            (need_light_aa and self.ai.enemy_race == Race.Zerg)
            or self._mutas_seen
        )

        early_marine_rush = self._early_marine_rush
        want_obs = (
            3
            if lurkers_seen
            else (
                2
                if (
                    self.ai.time >= 330.0
                    or self._blocked_expand_needs_obs
                    or (pvt_1base and self.ai.time >= 235.0)
                    or (cloak_spotted and self.ai.time >= 210.0)
                )
                else 1
            )
        )
        cur_obs = len(own_army[UnitTypeId.OBSERVER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.OBSERVER)
        )
        num_immortals = len(own_army[UnitTypeId.IMMORTAL]) + int(
            cy_unit_pending(self.ai, UnitTypeId.IMMORTAL)
        )
        pvz_needs_immortals_first = (
            self.ai.enemy_race == Race.Zerg
            and num_immortals < 2
            and not cloak_spotted
            and not lurkers_seen
        )
        # Against BunkerRush or ProxyMarauder, ALWAYS train Immortals (50 dmg vs Armored!)
        # BEFORE a blind PvT Observer so our 2:15 Robo never idles or builds 4 Observers into Bunkers!
        bunker_near_home = any(
            s.type_id == UnitTypeId.BUNKER
            and any(
                cy_distance_to_squared(s.position, th.position) < 784.0
                for th in self.ai.townhalls
            )
            for s in self.ai.enemy_structures
        )
        marauder_near_home = any(
            u.type_id == UnitTypeId.MARAUDER
            and not u.is_memory
            and any(
                cy_distance_to_squared(u.position, th.position) < 784.0
                for th in self.ai.townhalls
            )
            for u in self.ai.enemy_units
        )
        pvt_armored_cheese = (
            self.ai.enemy_race == Race.Terran
            and not cloak_spotted
            and (
                (bunker_near_home and self.ai.time < 480.0 and num_immortals < 3)
                or (marauder_near_home and self.ai.time < 330.0 and num_immortals < 2)
            )
        )
        # Never waste 75g + Robo time on a blind Observer while actively defending an early non-cloak rush!
        skip_blind_obs_under_rush = (
            self._under_early_pressure
            and self.ai.time < 270.0
            and not cloak_spotted
            and not lurkers_seen
        )
        need_obs_now = (
            cur_obs < want_obs
            and not pvz_needs_immortals_first
            and not pvt_armored_cheese
            and not skip_blind_obs_under_rush
            and (
                cloak_spotted
                or lurkers_seen
                or self._blocked_expand_needs_obs
                or self.ai.time >= 195.0
                or self.ai.enemy_race == Race.Terran
                or self._enemy_air_any
            )
        )
        has_bay_ready = any(s.is_ready for s in own_structs[UnitTypeId.ROBOTICSBAY])
        num_colossi = len(own_army[UnitTypeId.COLOSSUS]) + int(
            cy_unit_pending(self.ai, UnitTypeId.COLOSSUS)
        )
        enemy_vikings = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.VIKINGFIGHTER
        )
        try:
            enemy_vikings = max(
                enemy_vikings,
                len(self.ai.mediator.get_enemy_army_dict[UnitTypeId.VIKINGFIGHTER]),
            )
        except Exception:
            pass
        storm_done_macro = UpgradeId.PSISTORMTECH in self.ai.state.upgrades
        vikings_shut_colossi = (
            enemy_vikings >= 8 or (enemy_vikings >= 4 and storm_done_macro)
        )
        colossus_cap = (
            0
            if (vikings_shut_colossi or muta_defense)
            else (
                2
                if (enemy_vikings >= 4 or (want_any_skytoss and has_beacon_ready))
                else (4 if self.ai.enemy_race == Race.Zerg else 3)
            )
        )
        want_colossus_now = (
            has_bay_ready
            and num_colossi < colossus_cap
            and not need_heavy_aa
            and not (self._under_early_pressure and self.ai.time < 280.0)
        )
        cur_stalkers_now = len(own_army[UnitTypeId.STALKER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.STALKER)
        )
        # Cap Immortals so 2-3 Robos NEVER drain gas into ground-only units during a Muta flood
        # or while ramping 2-3 Stargate Carriers/Tempests!
        enemy_heavy_mech = sum(
            1
            for u in self.ai.enemy_units
            if u.type_id
            in {
                UnitTypeId.SIEGETANK,
                UnitTypeId.SIEGETANKSIEGED,
                UnitTypeId.THOR,
                UnitTypeId.CYCLONE,
            }
        )
        if self.ai.enemy_race == Race.Terran:
            immortal_cap = 7 if enemy_heavy_mech >= 5 else 5
        elif muta_defense:
            immortal_cap = 4
        elif want_any_skytoss and (has_beacon_ready or ready_bases >= 3):
            # Cap ground Immortals at 6 once pivoting to anti-Lurker Skytoss on 3+ bases so
            # 2 Robos never burn 1,300 gas on 13 Immortals while Carriers sit at 0-2!
            immortal_cap = 6
        elif lurkers_seen:
            immortal_cap = 9
        else:
            immortal_cap = 9
        want_immortal_now = num_immortals < immortal_cap
        want_pvt_tempests = (
            self.ai.enemy_race == Race.Terran
            and enemy_heavy_mech >= 7
            and ready_bases >= 3
            and self.ai.time >= 540.0
        )

        # Always reserve for early Immortals (<6:00, <3 Immortals), and do a short reserve for
        # Colossus #1/#2 once nearly affordable (>=150m/150g). NEVER freeze 8-12 WarpGates or
        # HT/Archon warp-ins past 6:00 just to save for Immortal #4-#17!
        allow_robo_reserve = (
            (
                cur_stalkers_now >= 4
                or self.ai.minerals >= 175
                or self._under_early_pressure
                or (self.ai.enemy_race == Race.Zerg and num_immortals < 3)
            )
            and not early_marine_rush
            and not (self.ai.time >= 360.0 and self.ai.supply_army < 28)
            and not (self.ai.time >= 360.0 and num_immortals >= 3 and not want_colossus_now)
        )
        allow_immortal_reserve = allow_robo_reserve and (
            self.ai.time < 360.0 or num_immortals < 3
        )
        allow_colossus_reserve = (
            (allow_robo_reserve or (self.ai.enemy_race == Race.Zerg and num_colossi < 2))
            and num_colossi < 2
            and self.ai.minerals >= 150
            and self.ai.vespene >= 150
        )
        num_carriers_now = len(own_army[UnitTypeId.CARRIER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.CARRIER)
        )
        num_tempests_now = len(own_army[UnitTypeId.TEMPEST]) + int(
            cy_unit_pending(self.ai, UnitTypeId.TEMPEST)
        )
        num_phx_now = sum(
            1 for u in own_army[UnitTypeId.PHOENIX] if not u.is_hallucination
        ) + int(cy_unit_pending(self.ai, UnitTypeId.PHOENIX))
        num_capital_air_now = num_carriers_now + num_tempests_now
        idle_sgs_now = [
            s
            for s in self.ai.structures(UnitTypeId.STARGATE).ready.idle
            if s.is_powered
        ]
        yield_gas_to_carriers = (
            (
                want_any_skytoss
                and has_beacon_ready
                and bool(idle_sgs_now)
                and num_capital_air_now < 6
                and self.ai.vespene < 450
            )
            or (
                muta_defense
                and bool(idle_sgs_now)
                and num_phx_now < 10
                and self.ai.vespene < 250
            )
        )
        # Loop over ALL idle Robos so 2 Robos can build Colossus + Colossus / Immortal simultaneously!
        # When RoboticsBay is ready and we have <2 Colossi (with >=1 Observer already), prioritize
        # Colossus #1/#2 AHEAD of Observer #2/#3 so 2 Colossi pop BEFORE Zerg's 7:00 Hydra wave!
        pvz_colossus_rush_priority = (
            self.ai.enemy_race == Race.Zerg
            and want_colossus_now
            and num_colossi < 2
            and cur_obs >= 1
        )
        for robo in idle_robos:
            if need_obs_now and not pvz_colossus_rush_priority:
                if self.ai.can_afford(UnitTypeId.OBSERVER):
                    robo.train(UnitTypeId.OBSERVER)
                    cur_obs += 1
                    need_obs_now = cur_obs < want_obs
                elif self.ai.vespene >= 75:
                    saving_for_robo = True
                    break
            elif (
                not need_heavy_aa
                and not yield_gas_to_carriers
                and (not early_marine_rush or self.ai.minerals >= 375)
            ):
                if want_colossus_now and (
                    self.ai.vespene >= 200
                    or (
                        num_colossi < 2
                        and self.ai.vespene >= 100
                        and (allow_robo_reserve or self.ai.enemy_race == Race.Zerg)
                    )
                ):
                    if self.ai.can_afford(UnitTypeId.COLOSSUS):
                        robo.train(UnitTypeId.COLOSSUS)
                        num_colossi += 1
                        want_colossus_now = num_colossi < colossus_cap
                    elif allow_colossus_reserve:
                        saving_for_robo = True
                        break
                elif need_obs_now:
                    if self.ai.can_afford(UnitTypeId.OBSERVER):
                        robo.train(UnitTypeId.OBSERVER)
                        cur_obs += 1
                        need_obs_now = cur_obs < want_obs
                elif want_immortal_now and self.ai.vespene >= 100:
                    if self.ai.can_afford(UnitTypeId.IMMORTAL):
                        robo.train(UnitTypeId.IMMORTAL)
                        num_immortals += 1
                        want_immortal_now = num_immortals < immortal_cap
                    elif allow_immortal_reserve:
                        saving_for_robo = True
                        break

        # 3b-ii. Early RoboticsFacility priority in ALL matchups (~2:05 PvZ/PvP, ~2:10 PvT)
        #        so Immortal #1 pops at ~3:20 vs Roach rushes and Colossus #1 pops BEFORE 6:30 vs Stim Bio!
        saving_for_first_robo = False
        first_robo_time = 125.0 if self.ai.enemy_race == Race.Terran else 120.0
        if core_ready and not has_robo_any and self.ai.time >= first_robo_time:
            macro.add(TechUp(UnitTypeId.ROBOTICSFACILITY, self._macro_location))
            if self.ai.vespene >= 50 and not self.ai.can_afford(
                UnitTypeId.ROBOTICSFACILITY
            ):
                saving_for_first_robo = True
                saving_for_robo = True

        # 3b-iii. Safety Zealot vs Zerg 12-Pool (<2:15) BEFORE CyberCore finishes:
        #         Prevents 12-Pool Zerglings from killing 8-10 Probes while our 16-Gate sits idle!
        if (
            self.ai.enemy_race == Race.Zerg
            and not core_ready
            and self.ai.time < 135.0
            and (num_bases >= 2 or self._under_early_pressure)
            and self.ai.can_afford(UnitTypeId.ZEALOT)
        ):
            cur_zealots_early = len(own_army[UnitTypeId.ZEALOT]) + int(
                cy_unit_pending(self.ai, UnitTypeId.ZEALOT)
            )
            want_early_zealots = 2 if self._under_early_pressure else 1
            if cur_zealots_early < want_early_zealots:
                for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
                    if gate.is_powered:
                        gate.train(UnitTypeId.ZEALOT)
                        break

        # 3b-iv. Direct early Stalkers (runs AFTER 3b Robo production and respects `saving_for_robo`
        #        so 125m Stalkers NEVER starve our idle Robo from saving 275m for Immortal #1-#3
        #        against ProxyMarauder / BunkerRush!)
        if (
            core_ready
            and not saving_for_robo
            and (self.ai.time < 250.0 or (pvt_1base and self.ai.time < 330.0))
        ):
            cur_stalkers = len(own_army[UnitTypeId.STALKER]) + int(
                cy_unit_pending(self.ai, UnitTypeId.STALKER)
            )
            if self.ai.enemy_race == Race.Protoss:
                want_early_stalkers = 2 if not has_robo_any else 6
            elif pvt_1base:
                want_early_stalkers = 1 if (not has_robo_any and self.ai.time >= 115.0) else 6
            elif not has_robo_any and self.ai.time >= 115.0:
                want_early_stalkers = 1
            elif self._under_early_pressure or self.ai.enemy_race == Race.Zerg:
                want_early_stalkers = 5
            else:
                want_early_stalkers = 2
            if cur_stalkers < want_early_stalkers and self.ai.can_afford(UnitTypeId.STALKER):
                for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
                    if gate.is_powered:
                        gate.train(UnitTypeId.STALKER)
                        break

        # 3c. Direct Stargate production BEFORE HighTemplar warp-ins so Carriers ALWAYS get
        #     first claim on 250 gas when FleetBeacon finishes (prevents 3b-iii HTs from
        #     draining gas below 250 and leaving 3 Stargates idle with 0 Carriers!)
        saving_for_carrier = False
        num_carriers = len(own_army[UnitTypeId.CARRIER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.CARRIER)
        )
        num_tempests = len(own_army[UnitTypeId.TEMPEST]) + int(
            cy_unit_pending(self.ai, UnitTypeId.TEMPEST)
        )
        idle_sgs = [
            s
            for s in self.ai.structures(UnitTypeId.STARGATE).ready.idle
            if s.is_powered
        ]
        if idle_sgs:
            num_phx = sum(
                1 for u in own_army[UnitTypeId.PHOENIX] if not u.is_hallucination
            ) + int(cy_unit_pending(self.ai, UnitTypeId.PHOENIX))
            num_oracles = len(own_army[UnitTypeId.ORACLE]) + int(
                cy_unit_pending(self.ai, UnitTypeId.ORACLE)
            )
            num_voidrays = len(own_army[UnitTypeId.VOIDRAY]) + int(
                cy_unit_pending(self.ai, UnitTypeId.VOIDRAY)
            )
            enemy_corruptors = sum(
                1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.CORRUPTOR
            )
            try:
                enemy_corruptors = max(
                    enemy_corruptors,
                    len(self.ai.mediator.get_enemy_army_dict[UnitTypeId.CORRUPTOR]),
                )
            except Exception:
                pass
            carrier_cap = 8 if enemy_corruptors >= 8 else 10
            early_oracle_ok = self._scouted_early_oracle_window(
                ready_bases, has_robo_any, has_bay_ready or bool(self.ai.already_pending(UnitTypeId.ROBOTICSBAY))
            )
            want_oracles = (
                2
                if (ready_bases >= 3 and (self.ai.supply_army >= 75 or lurkers_seen))
                else 1
            )
            min_army_for_oracle = 8 if early_oracle_ok else 24
            oracle_budget_ok = (
                self._oracles_built_total < 4
                or (self.ai.minerals >= 1000 and self.ai.vespene >= 800)
            )
            phx_cap = 10 if muta_defense else 6
            for sg in idle_sgs:
                if (
                    num_oracles < want_oracles
                    and oracle_budget_ok
                    and not need_heavy_aa
                    and not (
                        want_any_skytoss
                        and has_beacon_ready
                        and num_oracles >= 1
                        and (not lurkers_seen or num_carriers < 2)
                    )
                    and not (muta_defense and num_oracles >= 1)
                    and self.ai.supply_army >= min_army_for_oracle
                    and self.ai.can_afford(UnitTypeId.ORACLE)
                ):
                    sg.train(UnitTypeId.ORACLE)
                    num_oracles += 1
                elif (need_light_aa or muta_defense) and num_phx < phx_cap:
                    if self.ai.can_afford(UnitTypeId.PHOENIX):
                        sg.train(UnitTypeId.PHOENIX)
                        num_phx += 1
                    elif (
                        muta_defense
                        and num_phx < 8
                        and not self._under_early_pressure
                        and self.ai.supply_army >= 30
                        and self.ai.vespene >= 75
                        and self.ai.minerals >= 100
                    ):
                        saving_for_carrier = True
                elif want_skytoss and has_beacon_ready and num_carriers < carrier_cap:
                    vr_cap = min(10, max(5, enemy_corruptors // 2))
                    need_anti_corruptor_vr = (
                        num_voidrays < vr_cap
                        and (
                            (enemy_corruptors >= 6 and num_carriers >= 1)
                            or (enemy_corruptors >= 4 and num_carriers >= 3)
                        )
                    )
                    if need_anti_corruptor_vr:
                        if self.ai.can_afford(UnitTypeId.VOIDRAY):
                            sg.train(UnitTypeId.VOIDRAY)
                            num_voidrays += 1
                        elif (
                            not self._under_early_pressure
                            and self.ai.supply_army >= 45
                            and self.ai.vespene >= 100
                            and self.ai.minerals >= 50
                        ):
                            saving_for_carrier = True
                    elif self.ai.can_afford(UnitTypeId.CARRIER):
                        sg.train(UnitTypeId.CARRIER)
                        num_carriers += 1
                    elif (
                        not self._under_early_pressure
                        and self.ai.supply_army >= (40 if num_carriers < 4 else 55)
                        and self.ai.vespene >= (125 if num_carriers < 4 else 175)
                        and (
                            (num_carriers < 4 and self.ai.vespene >= 200)
                            or self.ai.minerals >= 150
                        )
                    ):
                        saving_for_carrier = True
                elif (
                    want_pvp_skytoss
                    and has_beacon_ready
                    and (num_tempests < 5 or num_carriers < 6)
                ):
                    # PvP anti-Disruptor/Colossus Skytoss: Tempests snipe Colossi/Disruptors/Cannons
                    # from range 14, then Carriers close out ground-splash deathballs!
                    if num_tempests < 5 and (num_tempests <= num_carriers):
                        if self.ai.can_afford(UnitTypeId.TEMPEST):
                            sg.train(UnitTypeId.TEMPEST)
                            num_tempests += 1
                        elif (
                            not self._under_early_pressure
                            and self.ai.supply_army >= 50
                            and self.ai.vespene >= 150
                            and self.ai.minerals >= 150
                        ):
                            saving_for_carrier = True
                    elif num_carriers < 6:
                        if self.ai.can_afford(UnitTypeId.CARRIER):
                            sg.train(UnitTypeId.CARRIER)
                            num_carriers += 1
                        elif (
                            not self._under_early_pressure
                            and self.ai.supply_army >= 50
                            and self.ai.vespene >= 175
                            and self.ai.minerals >= 150
                        ):
                            saving_for_carrier = True
                elif (
                    want_pvt_tempests
                    and has_beacon_ready
                    and num_tempests < 5
                ):
                    if self.ai.can_afford(UnitTypeId.TEMPEST):
                        sg.train(UnitTypeId.TEMPEST)
                        num_tempests += 1
                    elif (
                        not self._under_early_pressure
                        and self.ai.supply_army >= 60
                        and self.ai.vespene >= 175
                        and self.ai.minerals >= 150
                    ):
                        saving_for_carrier = True
                elif (
                    need_heavy_aa
                    or (self.ai.enemy_race == Race.Protoss and self.ai.supply_army >= 75)
                ) and has_beacon_ready:
                    if self.ai.can_afford(UnitTypeId.TEMPEST):
                        sg.train(UnitTypeId.TEMPEST)
                        num_tempests += 1
                elif need_heavy_aa:
                    if self.ai.can_afford(UnitTypeId.VOIDRAY):
                        sg.train(UnitTypeId.VOIDRAY)

        # 3c-ii. Direct paired HighTemplar -> Archon production when TemplarArchive is ready
        #        (runs AFTER Stargate Carriers/Tempests/Phoenixes and respects `saving_for_carrier`!)
        has_ta_ready = any(s.is_ready for s in own_structs[UnitTypeId.TEMPLARARCHIVE])
        if (
            has_ta_ready
            and (not saving_for_robo or self.ai.vespene >= 250)
            and not saving_for_carrier
        ):
            cur_archons = len(own_army[UnitTypeId.ARCHON]) + int(
                cy_unit_pending(self.ai, UnitTypeId.ARCHON)
            )
            cur_hts = len(own_army[UnitTypeId.HIGHTEMPLAR]) + int(
                cy_unit_pending(self.ai, UnitTypeId.HIGHTEMPLAR)
            )
            storm_tech_active = (
                UpgradeId.PSISTORMTECH in self.ai.state.upgrades
                or self.ai.already_pending_upgrade(UpgradeId.PSISTORMTECH) > 0
            )
            carrier_ramp = (
                want_any_skytoss
                and has_beacon_ready
                and (num_carriers + num_tempests) < 7
            )
            ht_gas_floor = (
                450
                if carrier_ramp
                else (150 if (muta_defense or self.ai.enemy_race == Race.Zerg) else 200)
            )
            pair_gas_floor = (
                550
                if carrier_ramp
                else (225 if muta_defense else (250 if self.ai.enemy_race == Race.Zerg else 300))
            )
            archon_cap = 8 if muta_defense else 6
            want_storm_ht_cap = 4 if self.ai.enemy_race == Race.Zerg else 3
            want_storm_ht = storm_tech_active and cur_hts < want_storm_ht_cap and self.ai.vespene >= ht_gas_floor
            need_pair_ht = (not storm_tech_active or muta_defense) and (cur_hts % 2 == 1) and self.ai.vespene >= ht_gas_floor
            want_new_pair = cur_archons < archon_cap and self.ai.vespene >= pair_gas_floor and self.ai.minerals >= 100
            if (want_storm_ht or need_pair_ht or want_new_pair) and self.ai.can_afford(UnitTypeId.HIGHTEMPLAR):
                # Prefer WarpGate warp-in near warp target, else train from idle Gateway
                warped_ht = False
                if UpgradeId.WARPGATERESEARCH in self.ai.state.upgrades:
                    wgs = [
                        wg
                        for wg in self.ai.structures(UnitTypeId.WARPGATE).ready
                        if wg.is_powered
                    ]
                    ready_wg = None
                    for wg in wgs:
                        try:
                            abilities = self.ai.mediator.get_cached_abilities_for_unit(
                                unit_tag=wg.tag
                            )
                        except Exception:
                            abilities = None
                        if abilities is None or AbilityId.WARPGATETRAIN_HIGHTEMPLAR in abilities:
                            ready_wg = wg
                            break
                    if ready_wg is not None:
                        ground_grid = self.ai.mediator.get_ground_grid
                        safe_pylons = [
                            p
                            for p in self.ai.structures(UnitTypeId.PYLON).ready
                            if self.ai.mediator.is_position_safe(
                                grid=ground_grid, position=p.position
                            )
                        ]
                        if safe_pylons:
                            near_pylon = cy_closest_to(self._macro_location, safe_pylons)
                            warp_pos = Point2(
                                cy_towards(
                                    near_pylon.position,
                                    self.ai.start_location,
                                    2.5,
                                )
                            )
                            ready_wg.warp_in(UnitTypeId.HIGHTEMPLAR, warp_pos)
                            warped_ht = True
                if not warped_ht:
                    for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
                        if gate.is_powered:
                            gate.train(UnitTypeId.HIGHTEMPLAR)
                            break

        # 3c-iii. Persistent PvZ Sentry Maintainer (keep 2 Sentries before Lurkers are confirmed
        #         for Hallucinated Phoenix Spire scouting, then cap at 1 so rebuilding 8-9 Sentries
        #         never drains 800g away from Colossus #1 or Carrier #1!)
        if (
            self.ai.enemy_race == Race.Zerg
            and core_ready
            and self.ai.time >= 210.0
            and self.ai.supply_army >= 18
            and not self._under_early_pressure
            and not saving_for_robo
            and not saving_for_carrier
            and not (want_colossus_now and num_colossi < 2 and self.ai.vespene < 250)
        ):
            cur_sentries_pvz = len(own_army[UnitTypeId.SENTRY]) + int(
                cy_unit_pending(self.ai, UnitTypeId.SENTRY)
            )
            want_pvz_sentries = 1 if lurkers_seen else 2
            sen_gas_floor = 100 if cur_sentries_pvz == 0 else 200
            if (
                cur_sentries_pvz < want_pvz_sentries
                and self.ai.vespene >= sen_gas_floor
                and self.ai.can_afford(UnitTypeId.SENTRY)
            ):
                warped_sen = False
                if UpgradeId.WARPGATERESEARCH in self.ai.state.upgrades:
                    for wg in self.ai.structures(UnitTypeId.WARPGATE).ready:
                        if not wg.is_powered:
                            continue
                        try:
                            abilities = self.ai.mediator.get_cached_abilities_for_unit(
                                unit_tag=wg.tag
                            )
                        except Exception:
                            abilities = None
                        if abilities is None or AbilityId.WARPGATETRAIN_SENTRY in abilities:
                            ground_grid = self.ai.mediator.get_ground_grid
                            safe_pylons = [
                                p
                                for p in self.ai.structures(UnitTypeId.PYLON).ready
                                if self.ai.mediator.is_position_safe(
                                    grid=ground_grid, position=p.position
                                )
                            ]
                            if safe_pylons:
                                near_pylon = cy_closest_to(self._macro_location, safe_pylons)
                                warp_pos = Point2(
                                    cy_towards(
                                        near_pylon.position,
                                        self.ai.start_location,
                                        2.5,
                                    )
                                )
                                wg.warp_in(UnitTypeId.SENTRY, warp_pos)
                                warped_sen = True
                            break
                if not warped_sen:
                    for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
                        if gate.is_powered:
                            gate.train(UnitTypeId.SENTRY)
                            break

        # 3d. Disciplined negativeZero/Deimos Expansion Curve (up to 8 bases, army-gated!):
        #     Nat (~1:15), 3rd (~3:30 or 38 workers per Colab `02_sweep_third`), 4th (~5:30),
        #     5th (~7:15), 6th (~9:00), 7th-8th (~10:45+)
        if self.ai.time < (
            210.0
            if (self.ai.enemy_race == Race.Zerg and not self._early_roach_warren_seen)
            else 220.0
        ) and not (
            self.ai.supply_workers >= 38
            and ready_bases >= 2
            and not self._under_early_pressure
        ):
            desired_bases = 2
        elif self.ai.time < 330.0:
            desired_bases = 3
        elif self.ai.time < 435.0:
            desired_bases = 4
        elif self.ai.time < 540.0:
            desired_bases = 5
        elif self.ai.time < 645.0:
            desired_bases = 6
        else:
            desired_bases = 8

        if num_bases < 2:
            if self.ai.enemy_race == Race.Protoss:
                # 2-Gate Cyber Robo PvP: secure Robo + 4 Stalkers (or scout enemy expand + 2 Stalkers)
                # BEFORE dropping Natural Nexus (~2:35-2:50) so 2-Gate Adepts/Stalkers never wipe us!
                pvp_en_exp = bool(getattr(self.ai.mediator, "get_enemy_expanded", False)) or (
                    sum(
                        1
                        for s in self.ai.enemy_structures
                        if s.type_id == UnitTypeId.NEXUS
                    )
                    >= 2
                )
                min_army_for_expand = 4 if pvp_en_exp else 8
            else:
                min_army_for_expand = 0
        elif num_bases == 2:
            if self.ai.enemy_race == Race.Zerg:
                # Against macro Hatch-first Zerg (no early Roach Warren), take a crisp ~4:00 3rd Nexus
                # (12 army supply instead of 18!) so we keep pace with 80-90 Drone Zerg economies!
                min_army_for_expand = 18 if self._early_roach_warren_seen else 12
            else:
                min_army_for_expand = 14
        elif num_bases == 3:
            min_army_for_expand = 34 if self.ai.enemy_race == Race.Zerg else 40
        else:
            min_army_for_expand = 60

        harmless_expand_types = {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.OVERLORDTRANSPORT,
            UnitTypeId.CHANGELING,
            UnitTypeId.CHANGELINGZEALOT,
            UnitTypeId.CHANGELINGZERGLING,
            UnitTypeId.CHANGELINGMARINE,
        }
        nearby_base_enemies = sum(
            1
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_snapshot
            and e.type_id not in COMMON_UNIT_IGNORE_TYPES
            and e.type_id not in WORKER_TYPES
            and e.type_id not in harmless_expand_types
            and any(
                cy_distance_to_squared(e.position, th.position) < 400.0
                for th in self.ai.townhalls
            )
        )
        # Require >= 4 combat enemies near our bases on 1-2 bases, >= 8 on 3 bases (with 45+ army),
        # and >= 12 on 4+ bases (with 60+ army) so tiny Zergling runbys NEVER trap us on 3 bases!
        enemy_near_threshold = (
            1
            if self.ai.time < 150.0
            else (
                12
                if (num_bases >= 4 and self.ai.supply_army >= 60)
                else (8 if (num_bases >= 3 and self.ai.supply_army >= 45) else 4)
            )
        )
        enemy_near_our_bases = nearby_base_enemies >= enemy_near_threshold
        active_min_bases = sum(
            1
            for th in self.ai.townhalls
            if sum(
                1
                for mf in self.ai.mineral_field
                if cy_distance_to_squared(mf.position, th.position) < 121.0
            )
            >= 4
        )
        pvp_nat_ready = (
            self.ai.enemy_race != Race.Protoss
            or num_bases >= 2
            or (has_robo_any and self.ai.time >= 145.0)
            or self.ai.minerals >= 475
        )
        can_expand_now = (
            num_bases < desired_bases
            and pvp_nat_ready
            and not self._under_early_pressure
            and not enemy_near_our_bases
            and (
                self.ai.supply_army >= min_army_for_expand
                or (num_bases <= 3 and self.ai.minerals >= 650 and self.ai.supply_army >= 22)
                or (num_bases <= 6 and self.ai.minerals >= 650 and self.ai.supply_army >= 45)
                or (active_min_bases < 3 and self.ai.time >= 540.0 and self.ai.supply_army >= 42)
            )
        )
        nat_overdue_t = 175.0 if self.ai.enemy_race == Race.Protoss else 95.0
        fourth_army_min = 34 if self.ai.enemy_race == Race.Zerg else 42
        # Never deadlock 4th/5th/6th Nexus behind a `minerals >= 200` gate that WarpGates keep
        # spending under 175m — cleanly reserve minerals for ~5s to drop 4th (~6:05) & 5th (~9:15)!
        overdue_for_nexus = can_expand_now and (
            (num_bases < 2 and self.ai.time >= nat_overdue_t)
            or (num_bases < 3 and self.ai.time >= 225.0)
            or (
                num_bases < 4
                and self.ai.time >= 360.0
                and self.ai.supply_army >= fourth_army_min
            )
            or (
                num_bases < 6
                and self.ai.time >= 540.0
                and self.ai.supply_army >= 50
                and (active_min_bases < 3 or (num_bases < 5 and self.ai.time >= 570.0))
            )
        )
        nexus_probe_in_flight = (
            self.ai.structure_pending(UnitTypeId.NEXUS) > 0
            and self.ai.already_pending(UnitTypeId.NEXUS) == 0
        )
        # CRITICAL: Keep `saving_for_nexus = True` while our direct-dispatched Nexus Probe is
        # walking to the expansion! Without this, SpawnController burns 400m on the exact frame
        # we reach 400m before BuildingManager places the Nexus, trapping us on 3 bases!
        saving_for_nexus = (
            (overdue_for_nexus and self.ai.minerals < 400)
            or (nexus_probe_in_flight and self.ai.minerals < 525)
        )

        # 3d-ii. Detect & unlock Zerglings (visible OR burrowed) / Creep Tumors blocking our-side
        #        expansions BEFORE running ExpansionController so we NEVER skip blocked 4th/5th
        #        bases onto the enemy's half of the map (or wait 3 full minutes for Ares's
        #        4032-loop `_blocked_positions` timer to expire)!
        blocked_set: set[Point2] = getattr(self.ai, "_blocked_positions", set())
        bm = getattr(getattr(self.ai, "manager_hub", None), "building_manager", None)
        bm_blocked: set[Point2] = (
            getattr(bm, "blocked_expansion_locations", set()) if bm is not None else set()
        )
        self._recent_rev_clear = [
            (ts, pt) for ts, pt in self._recent_rev_clear if self.ai.time - ts < 10.0
        ]
        own_det_obs = list(own_army[UnitTypeId.OBSERVER])
        own_det_can = [
            s for s in own_structs[UnitTypeId.PHOTONCANNON] if s.is_ready
        ]
        creep_tumor_types_blk = {
            UnitTypeId.CREEPTUMOR,
            UnitTypeId.CREEPTUMORBURROWED,
            UnitTypeId.CREEPTUMORQUEEN,
        }
        # Immediately unlock any Ares-blocked spot once our Observer/Cannon/Revelation confirms it clear!
        for bpos in list(blocked_set | bm_blocked):
            det_here = (
                any(cy_distance_to_squared(o.position, bpos) <= 100.0 for o in own_det_obs)
                or any(cy_distance_to_squared(c.position, bpos) <= 81.0 for c in own_det_can)
                or any(
                    cy_distance_to_squared(rp, bpos) <= 36.0
                    for _, rp in self._recent_rev_clear
                )
            )
            if not det_here:
                continue
            still_enemy = any(
                not e.is_memory
                and not e.is_flying
                and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                and cy_distance_to_squared(e.position, bpos) <= 42.25
                for e in self.ai.enemy_units
            )
            still_tumor = any(
                s.type_id in creep_tumor_types_blk
                and cy_distance_to_squared(s.position, bpos) <= 64.0
                for s in self.ai.enemy_structures
            )
            has_creep_here = False
            try:
                has_creep_here = bool(self.ai.has_creep(bpos))
            except Exception:
                has_creep_here = False
            if not still_enemy and not still_tumor and not has_creep_here:
                blocked_set.discard(bpos)
                bm_blocked.discard(bpos)
                # Hold our clearing squad + Observer on site for 14s so Zerg's 1.5s replacement
                # or 14s-flee Speedling cannot sneak back and re-burrow before the Nexus lands!
                if not any(
                    cy_distance_to_squared(bpos, th.position) < 49.0
                    for th in self.ai.townhalls
                ):
                    self._expand_hold_pos = bpos
                    self._expand_hold_until = max(
                        self._expand_hold_until, self.ai.time + 14.0
                    )

        # Release post-clear hold once a Nexus is planted there or timer expires
        if self._expand_hold_pos is not None:
            if self.ai.time > self._expand_hold_until or any(
                cy_distance_to_squared(self._expand_hold_pos, th.position) < 49.0
                for th in self.ai.townhalls
            ):
                self._expand_hold_pos = None
                self._expand_hold_until = 0.0

        # Latch `_expand_wait_since` whenever we want a Nexus and are overdue or near 400m
        if (
            not can_expand_now
            or self.ai.already_pending(UnitTypeId.NEXUS) > 0
            or num_bases > self._last_num_bases
        ):
            self._expand_wait_since = 0.0
        elif self._expand_wait_since <= 0.0 and (
            overdue_for_nexus or self.ai.minerals >= 350
        ):
            self._expand_wait_since = self.ai.time
        self._last_num_bases = num_bases

        # Enumerate ALL untaken expansions on OUR half of the map (closest first)
        en_main = self.ai.enemy_start_locations[0]
        th_types_blk = {
            UnitTypeId.HATCHERY,
            UnitTypeId.LAIR,
            UnitTypeId.HIVE,
            UnitTypeId.COMMANDCENTER,
            UnitTypeId.ORBITALCOMMAND,
            UnitTypeId.PLANETARYFORTRESS,
            UnitTypeId.NEXUS,
        }
        en_ths = [s for s in self.ai.enemy_structures if s.type_id in th_types_blk]
        own_side_untaken: list[Point2] = []
        for exp in sorted(
            self.ai.expansion_locations_list,
            key=lambda p: cy_distance_to_squared(p, self.ai.start_location),
        ):
            if any(
                cy_distance_to_squared(exp, th.position) < 49.0
                for th in self.ai.townhalls
            ):
                continue
            if any(
                cy_distance_to_squared(exp, eth.position) < 100.0 for eth in en_ths
            ):
                continue
            if cy_distance_to_squared(
                exp, self.ai.start_location
            ) >= cy_distance_to_squared(exp, en_main):
                continue
            own_side_untaken.append(exp)

        self._blocked_expand_pos = None
        self._blocked_expand_needs_obs = False
        stalled_expand = (
            self._expand_wait_since > 0.0
            and (self.ai.time - self._expand_wait_since) >= 5.0
        )
        if num_bases < desired_bases and self.ai.supply_army >= 10 and own_side_untaken:
            for idx_e, exp in enumerate(own_side_untaken[:3]):
                is_ares_blocked = (exp in blocked_set) or (exp in bm_blocked)
                exp_enemies = [
                    e
                    for e in self.ai.enemy_units
                    if not e.is_memory
                    and not e.is_flying
                    and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                    and cy_distance_to_squared(e.position, exp) < 121.0
                ]
                exp_mem_enemies = [
                    e
                    for e in self.ai.enemy_units
                    if e.is_memory
                    and not e.is_flying
                    and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                    and cy_distance_to_squared(e.position, exp) < 49.0
                ]
                exp_tumors = [
                    s
                    for s in self.ai.enemy_structures
                    if s.type_id in creep_tumor_types_blk
                    and cy_distance_to_squared(s.position, exp) < 100.0
                ]
                has_creep_exp = False
                try:
                    has_creep_exp = bool(self.ai.has_creep(exp))
                except Exception:
                    has_creep_exp = False
                is_stalled_first = idx_e == 0 and stalled_expand
                if (
                    is_ares_blocked
                    or (1 <= len(exp_enemies) <= 6)
                    or (1 <= len(exp_mem_enemies) <= 4)
                    or exp_tumors
                    or has_creep_exp
                    or is_stalled_first
                ):
                    self._blocked_expand_pos = exp
                    self._blocked_expand_needs_obs = bool(
                        is_ares_blocked
                        or is_stalled_first
                        or exp_tumors
                        or has_creep_exp
                        or any(e.is_burrowed or e.is_cloaked for e in exp_enemies)
                        or bool(exp_mem_enemies)
                    )
                    break

        # 3d-iii. Direct Our-Side Expansion Placement (eliminates cross-map enemy-side 4th Nexuses!):
        #         1. If ANY clean, safe, unblocked expansion exists on OUR half of the map, dispatch
        #            a Probe DIRECTLY to `own_side_clean[0]` via `build_with_specific_worker` instead
        #            of delegating to Ares's ExpansionController (whose ground-path sort could jump
        #            to an enemy-side base like (157,153) ahead of a distant our-side base!).
        #         2. If all our-side bases are blocked and one is blocked ONLY by a burrowed Zergling
        #            (no creep, no visible enemies, no Observer within 14 tiles), drop the Nexus 3-4
        #            tiles off-center immediately.
        #         3. Only allow Ares's ExpansionController to expand past midline once EVERY our-side
        #            base is already taken!
        # Cancel Ares BuildingManager enemy-side Nexus hijack: if our Probe bumped into a burrowed
        # Zergling on an our-side base, Ares's building_manager.py:305 silently redirects it to
        # `get_next_expansion_location()` which can jump past midline onto Zerg's half (PylonAIE!).
        if own_side_untaken and bm is not None:
            bt_chk = getattr(bm, "building_tracker", None)
            if isinstance(bt_chk, dict):
                for w_tag_chk, entry_chk in list(bt_chk.items()):
                    if isinstance(entry_chk, dict) and entry_chk.get("id") == UnitTypeId.NEXUS:
                        t_chk = entry_chk.get("target")
                        if isinstance(t_chk, Point2) and cy_distance_to_squared(
                            t_chk, self.ai.start_location
                        ) >= cy_distance_to_squared(t_chk, en_main):
                            bt_chk.pop(w_tag_chk, None)
                            if self.ai.workers.find_by_tag(w_tag_chk) is not None:
                                self.ai.mediator.assign_role(
                                    tag=w_tag_chk, role=UnitRole.GATHERING
                                )

        if can_expand_now and (not saving_for_robo or overdue_for_nexus):
            ground_grid_exp = self.ai.mediator.get_ground_grid
            own_side_clean = [
                exp
                for exp in own_side_untaken
                if (exp not in blocked_set)
                and (exp not in bm_blocked)
                and self.ai.mediator.is_position_safe(
                    grid=ground_grid_exp, position=exp
                )
                and not self.ai.location_is_blocked(self.ai.mediator, exp)
                and self.ai.mediator.can_place_structure(
                    position=exp, structure_type=UnitTypeId.NEXUS
                )
            ]
            queued_direct_exp = False
            direct_exp_min_m = 250 if overdue_for_nexus else 350
            if (
                own_side_clean
                and self.ai.minerals >= direct_exp_min_m
                and self.ai.structure_pending(UnitTypeId.NEXUS) == 0
            ):
                best_own_exp = own_side_clean[0]
                worker = self.ai.mediator.select_worker(
                    target_position=best_own_exp
                )
                if worker is not None:
                    self.ai.mediator.build_with_specific_worker(
                        worker=worker,
                        structure_type=UnitTypeId.NEXUS,
                        pos=best_own_exp,
                    )
                    queued_direct_exp = True
                    if self.ai.minerals < 525:
                        saving_for_nexus = True
            elif (
                not own_side_clean
                and own_side_untaken
                and self.ai.can_afford(UnitTypeId.NEXUS)
                and self.ai.structure_pending(UnitTypeId.NEXUS) == 0
            ):
                for exp in own_side_untaken[:2]:
                    if (exp not in blocked_set) and (exp not in bm_blocked):
                        continue
                    obs_close = any(
                        cy_distance_to_squared(o.position, exp) <= 196.0
                        for o in own_det_obs
                    )
                    if obs_close:
                        continue
                    off_spot = self._find_offcenter_nexus_spot(
                        exp, blocked_set | bm_blocked, ground_grid_exp
                    )
                    if off_spot is not None:
                        worker = self.ai.mediator.select_worker(
                            target_position=off_spot
                        )
                        if worker is not None:
                            self.ai.mediator.build_with_specific_worker(
                                worker=worker,
                                structure_type=UnitTypeId.NEXUS,
                                pos=off_spot,
                            )
                            queued_direct_exp = True
                            break

            if not queued_direct_exp and not own_side_untaken:
                macro.add(
                    ExpansionController(
                        to_count=min(desired_bases, num_bases + 1),
                        can_afford_check=True,
                        check_location_is_safe=True,
                        max_pending=1,
                        prioritize=True,
                    )
                )

        # 4. Gateway Scaling BEFORE 2nd Battery & extra gases!
        #    Fixes 1-Gate bottleneck vs Roach/Ravager, Proxy-Marine & 2-Gate PvP rushes,
        #    and scales up to 14 Gateways when banking >= 1,200m on 4+ bases!
        if ready_bases <= 1:
            min_gates = (
                3
                if (
                    early_marine_rush
                    or (self.ai.enemy_race == Race.Protoss and self._under_early_pressure)
                )
                else (2 if (self.ai.time >= 110.0 or self.ai.enemy_race == Race.Protoss) else 1)
            )
        elif ready_bases == 2:
            min_gates = 4 if (self.ai.time >= 240.0 or early_marine_rush) else 3
        elif ready_bases == 3:
            min_gates = 7
        else:
            min_gates = (
                min(14, ready_bases * 2 + 4)
                if self.ai.minerals >= 1200
                else min(10, ready_bases * 2 + 2)
            )

        allow_gate2_early = (
            num_gates < 2
            and self.ai.minerals >= 150
            and (not saving_for_first_robo or self.ai.vespene < 65)
            and not (idle_robos and self.ai.vespene >= 100 and num_immortals < 1)
        )
        if (
            (not saving_for_robo or allow_gate2_early)
            and not saving_for_nexus
            and num_gates < min_gates
            and self.ai.minerals >= 150
            and core_ready
        ):
            gate_loc = (
                self._warp_target if num_gates >= 5 else self._macro_location
            )
            macro.add(
                BuildStructure(
                    base_location=gate_loc,
                    structure_id=UnitTypeId.GATEWAY,
                    to_count=min(min_gates, num_gates + 2),
                )
            )

        # 5. Early Shield Battery defense (1 Battery at natural by 2:10, 3 vs Marine rush,
        #    up to 5 vs Mutas, and 1 Battery at EVERY outer base in PvZ vs Zergling runbys!)
        if core_ready and not saving_for_robo and (not saving_for_nexus or self._under_early_pressure):
            want_bats = 0
            if muta_defense:
                want_bats = min(6, max(2, ready_bases + 1))
            elif early_marine_rush:
                want_bats = 3
            elif self._under_early_pressure or self.ai.time >= 130.0:
                base_bats = max(2 if self._under_early_pressure else 1, ready_bases)
                bat_cap = (
                    min(7, ready_bases + 1)
                    if (self.ai.enemy_race == Race.Zerg and ready_bases >= 3)
                    else 4
                )
                want_bats = min(bat_cap, base_bats)
            cur_bats = len(own_structs[UnitTypeId.SHIELDBATTERY]) + self.ai.already_pending(
                UnitTypeId.SHIELDBATTERY
            )
            if cur_bats < want_bats:
                bat_loc = self._unprotected_base(UnitTypeId.SHIELDBATTERY)
                macro.add(
                    BuildStructure(
                        base_location=bat_loc,
                        structure_id=UnitTypeId.SHIELDBATTERY,
                        static_defence=True,
                        to_count=want_bats,
                    )
                )

        # 7. Tech Progression (Matchup-aware — throttle to AT MOST 1 new non-Robo tech structure
        #    at a time unless banking >= 600m/400g, so recovering from a rush never drops
        #    Forge + RoboBay + Twilight + Stargate simultaneously!)
        safe_for_mid_tech = not self._under_early_pressure and self.ai.supply_army >= 6
        safe_for_heavy_tech = not self._under_early_pressure and self.ai.supply_army >= 16
        pending_mid_tech = sum(
            int(self.ai.already_pending(st))
            for st in (
                UnitTypeId.FORGE,
                UnitTypeId.ROBOTICSBAY,
                UnitTypeId.TWILIGHTCOUNCIL,
                UnitTypeId.STARGATE,
                UnitTypeId.TEMPLARARCHIVE,
                UnitTypeId.FLEETBEACON,
            )
        )
        can_add_tech = (
            pending_mid_tech == 0
            or (self.ai.minerals >= 600 and self.ai.vespene >= 400)
        )
        if core_ready and not saving_for_nexus and (
            not saving_for_robo or want_any_skytoss or want_pvt_tempests
        ):
            has_robo = bool(own_structs[UnitTypeId.ROBOTICSFACILITY]) or self.ai.already_pending(
                UnitTypeId.ROBOTICSFACILITY
            )
            has_twi = bool(own_structs[UnitTypeId.TWILIGHTCOUNCIL]) or self.ai.already_pending(
                UnitTypeId.TWILIGHTCOUNCIL
            )
            has_bay = bool(own_structs[UnitTypeId.ROBOTICSBAY]) or self.ai.already_pending(
                UnitTypeId.ROBOTICSBAY
            )
            has_forge = bool(own_structs[UnitTypeId.FORGE]) or self.ai.already_pending(
                UnitTypeId.FORGE
            )
            has_sg = bool(own_structs[UnitTypeId.STARGATE]) or self.ai.already_pending(
                UnitTypeId.STARGATE
            )
            has_beacon = bool(own_structs[UnitTypeId.FLEETBEACON]) or self.ai.already_pending(
                UnitTypeId.FLEETBEACON
            )
            has_ta = bool(own_structs[UnitTypeId.TEMPLARARCHIVE]) or self.ai.already_pending(
                UnitTypeId.TEMPLARARCHIVE
            )

            queued_tech_this_step = False

            def _queue_tech(struct_id: UnitTypeId) -> None:
                nonlocal queued_tech_this_step
                if queued_tech_this_step and not (
                    self.ai.minerals >= 600 and self.ai.vespene >= 400
                ):
                    return
                macro.add(TechUp(struct_id, self._macro_location))
                queued_tech_this_step = True

            if self.ai.enemy_race == Race.Terran:
                # Robo FIRST at ~2:05 -> Twilight -> RoboticsBay BEFORE Forge so 2+ Colossi + Thermal Lance
                # are ready BEFORE Terran's 7:00 Stim/Shield Marine-Marauder timing push!
                # Against 1-base Terran / Banshee tech, get >=6 Stalkers before spending 150m/150g on RoboBay!
                if not has_robo and self.ai.time >= 125.0:
                    macro.add(TechUp(UnitTypeId.ROBOTICSFACILITY, self._macro_location))
                if can_add_tech:
                    if not has_twi and self.ai.time >= 185.0 and safe_for_mid_tech:
                        _queue_tech(UnitTypeId.TWILIGHTCOUNCIL)
                    if (
                        not has_bay
                        and any(s.is_ready for s in own_structs[UnitTypeId.ROBOTICSFACILITY])
                        and self.ai.time >= 235.0
                        and ready_bases >= 2
                        and safe_for_heavy_tech
                        and (not pvt_1base or cur_stalkers_now >= 6 or self.ai.time >= 310.0)
                    ):
                        _queue_tech(UnitTypeId.ROBOTICSBAY)
                    if (
                        not has_forge
                        and ready_bases >= 2
                        and (
                            (cloak_spotted and self.ai.time >= 215.0)
                            or (self.ai.time >= 275.0 and safe_for_heavy_tech)
                        )
                    ):
                        _queue_tech(UnitTypeId.FORGE)
            elif self.ai.enemy_race == Race.Zerg:
                if not has_robo and self.ai.time >= 120.0:
                    macro.add(TechUp(UnitTypeId.ROBOTICSFACILITY, self._macro_location))
                if can_add_tech:
                    if not self._early_roach_warren_seen:
                        # Against greedy Hatch-first Zerg (Atlas/StandZerg): Twilight (~3:15) ->
                        # RoboticsBay (~4:10) BEFORE Stargate so Colossus #1 is out by ~6:05 for
                        # Zerg's 7:00 Hydra+Lurker wave, followed immediately by Forge & Skytoss!
                        if not has_twi and self.ai.time >= 195.0 and ready_bases >= 2 and safe_for_mid_tech:
                            _queue_tech(UnitTypeId.TWILIGHTCOUNCIL)
                        if (
                            not has_bay
                            and any(s.is_ready for s in own_structs[UnitTypeId.ROBOTICSFACILITY])
                            and self.ai.time >= 250.0
                            and ready_bases >= 2
                            and safe_for_heavy_tech
                        ):
                            _queue_tech(UnitTypeId.ROBOTICSBAY)
                        if not has_forge and self.ai.time >= 265.0 and ready_bases >= 2 and safe_for_heavy_tech:
                            _queue_tech(UnitTypeId.FORGE)
                    else:
                        if not has_forge and self.ai.time >= 240.0 and ready_bases >= 2 and safe_for_heavy_tech:
                            _queue_tech(UnitTypeId.FORGE)
                        if (
                            not has_bay
                            and any(s.is_ready for s in own_structs[UnitTypeId.ROBOTICSFACILITY])
                            and self.ai.time >= 265.0
                            and safe_for_heavy_tech
                        ):
                            _queue_tech(UnitTypeId.ROBOTICSBAY)
                        if not has_twi and self.ai.time >= 285.0 and ready_bases >= 2 and safe_for_heavy_tech:
                            _queue_tech(UnitTypeId.TWILIGHTCOUNCIL)
            else:
                # PvP: Immortal + Colossus + Blink Stalker + Archon (NO premature 5:55 FleetBeacon into ground!)
                if not has_robo and self.ai.time >= 120.0:
                    macro.add(TechUp(UnitTypeId.ROBOTICSFACILITY, self._macro_location))
                if can_add_tech:
                    if not has_twi and self.ai.time >= 220.0 and ready_bases >= 2 and safe_for_mid_tech:
                        _queue_tech(UnitTypeId.TWILIGHTCOUNCIL)
                    if not has_forge and self.ai.time >= 270.0 and ready_bases >= 2 and safe_for_heavy_tech:
                        _queue_tech(UnitTypeId.FORGE)
                    if (
                        not has_bay
                        and any(s.is_ready for s in own_structs[UnitTypeId.ROBOTICSFACILITY])
                        and self.ai.time >= 290.0
                        and ready_bases >= 2
                        and safe_for_heavy_tech
                    ):
                        _queue_tech(UnitTypeId.ROBOTICSBAY)
                    if (
                        not has_beacon
                        and any(s.is_ready for s in own_structs[UnitTypeId.STARGATE])
                        and self.ai.time >= 660.0
                        and ready_bases >= 4
                        and self.ai.supply_army >= 90
                    ):
                        _queue_tech(UnitTypeId.FLEETBEACON)

            # High-gas Storm/Archon tech (in PvT AND PvZ wait until >=2 Colossi or Vikings>=3 or 6:40-7:00
            # so TemplarArchive never steals 200g from Colossus #1-#2, then immediately drops at 200g for Storm!)
            colossi_ready_for_ta = (
                (self.ai.enemy_race == Race.Protoss)
                or num_colossi >= 2
                or enemy_vikings >= 3
                or muta_defense
                or self.ai.time >= (420.0 if self.ai.enemy_race == Race.Zerg else 400.0)
            )
            pvt_colossi_ready = (
                self.ai.enemy_race != Race.Terran
                or num_colossi >= 2
                or enemy_vikings >= 4
                or self.ai.time >= 450.0
            )
            pvz_fast_archon = (
                self.ai.enemy_race == Race.Zerg and not self._early_roach_warren_seen
            )
            ta_gas_floor = (
                200
                if (muta_defense or pvz_fast_archon or self.ai.enemy_race == Race.Terran)
                else 300
            )
            if (
                (can_add_tech or muta_defense)
                and not has_ta
                and any(s.is_ready for s in own_structs[UnitTypeId.TWILIGHTCOUNCIL])
                and self.ai.time >= (300.0 if (muta_defense or pvz_fast_archon) else 345.0)
                and self.ai.vespene >= ta_gas_floor
                and safe_for_heavy_tech
                and colossi_ready_for_ta
            ):
                _queue_tech(UnitTypeId.TEMPLARARCHIVE)

            # Reactive Stargate immediately vs enemy air OR anti-Lurker/anti-Disruptor Skytoss;
            # situational early Stargate when scouting confirms a greedy/macro opponent; else safe 3-base timing!
            # In PvT against ground Bio-Tank (no air/cloak seen), hold blind Stargate until TemplarArchive
            # is down (or 8:00) so we NEVER drain 300m/300g into Stargate+Oracle right before 7:00 Bio-Tank!
            early_sg_ok = self._scouted_early_oracle_window(
                ready_bases, has_robo, has_bay
            )
            blind_sg_ok = (
                can_add_tech
                and ready_bases >= 3
                and self.ai.supply_army >= 36
                and pvt_colossi_ready
                and (
                    (self.ai.enemy_race != Race.Terran and self.ai.time >= 345.0)
                    or (
                        self.ai.enemy_race == Race.Terran
                        and self.ai.time >= 435.0
                        and (has_ta or self.ai.time >= 480.0)
                    )
                )
            )
            if (
                (
                    need_light_aa
                    or need_heavy_aa
                    or want_any_skytoss
                    or want_pvt_tempests
                    or muta_defense
                )
                or (can_add_tech and early_sg_ok and self.ai.enemy_race != Race.Terran)
                or blind_sg_ok
            ) and not has_sg:
                if want_any_skytoss or want_pvt_tempests:
                    macro.add(TechUp(UnitTypeId.STARGATE, self._macro_location))
                else:
                    _queue_tech(UnitTypeId.STARGATE)
            num_sgs = len(own_structs[UnitTypeId.STARGATE]) + self.ai.already_pending(
                UnitTypeId.STARGATE
            )
            # CRITICAL: Default to 0 (never build Stargate #1 here!) — TechUp above owns Stargate #1
            # at its matchup-safe timing; this block ONLY scales Stargate #2-#3 for Skytoss/HeavyAA/Anti-Muta!
            want_sgs = (
                (3 if (has_beacon and ready_bases >= 3) else 2)
                if want_any_skytoss
                else (
                    2
                    if (
                        (need_heavy_aa or need_light_aa or muta_defense or want_pvt_tempests)
                        and ready_bases >= 2
                    )
                    else 0
                )
            )
            if (
                has_sg
                and num_sgs < want_sgs
                and self.ai.minerals >= 200
                and self.ai.vespene >= 150
            ):
                macro.add(
                    BuildStructure(
                        base_location=self._macro_location,
                        structure_id=UnitTypeId.STARGATE,
                        to_count=want_sgs,
                    )
                )
            if (
                (need_heavy_aa or want_any_skytoss or want_pvt_tempests)
                and not has_beacon
                and any(s.is_ready for s in own_structs[UnitTypeId.STARGATE])
            ):
                macro.add(TechUp(UnitTypeId.FLEETBEACON, self._macro_location))

        # 8. Gas Saturation (Colab `04_sweep_gas2` + `05_sweep_gas3` verified):
        #    - Gas #2 at 24-25 workers (in PvZ/PvT) avoids 2:15 gas flood & boosts minerals +550m!
        #    - Gas #3 at 32+ workers once 3+ Gates are up and not mineral-starved.
        hold_extra_nat_gas = (
            self.ai.enemy_race in {Race.Zerg, Race.Terran}
            and (
                (num_immortals < 1 and self.ai.supply_army < 14 and self.ai.time < 270.0)
                or (num_bases < 3 and self.ai.time < 300.0 and self.ai.minerals < 300)
            )
        )
        if self.ai.enemy_race != Race.Protoss and self.ai.supply_workers < 24 and self.ai.time < 175.0:
            want_gas = 1
        elif ready_bases <= 1 or self.ai.supply_workers < 32 or num_gates < 3 or hold_extra_nat_gas:
            want_gas = 2
        else:
            want_gas = min(ready_bases * 2, 10)
            if self.ai.enemy_race == Race.Terran and num_bases < 3 and self.ai.vespene >= 175:
                want_gas = min(want_gas, 3)
            gas_float_cap = 225 if self.ai.enemy_race in {Race.Zerg, Race.Terran} else 300
            if self.ai.vespene >= gas_float_cap:
                want_gas = min(want_gas, len(self.ai.gas_buildings))
        if (
            not saving_for_robo
            and not self._under_early_pressure
            and self.ai.supply_workers >= 16
            and want_gas > len(self.ai.gas_buildings)
        ):
            macro.add(GasBuildingController(to_count=want_gas, max_pending=2))

        # 10. Per-base defensive Cannons:
        #     - Immediately allow 1 Cannon per ready base on 2+ bases if Cloak/Banshee/DT spotted!
        #     - Otherwise build per-base runby-denial Cannons on 3+ bases past 4:50.
        cloak_harass_seen = cloak_spotted or lurkers_seen or any(
            u.type_id in {UnitTypeId.BANSHEE, UnitTypeId.DARKTEMPLAR}
            for u in self.ai.enemy_units
        ) or any(
            s.type_id == UnitTypeId.DARKSHRINE for s in self.ai.enemy_structures
        )
        try:
            en_army_c = self.ai.mediator.get_enemy_army_dict
            if en_army_c[UnitTypeId.BANSHEE] or en_army_c[UnitTypeId.DARKTEMPLAR]:
                cloak_harass_seen = True
        except Exception:
            pass
        if (
            not saving_for_robo
            and any(s.is_ready for s in own_structs[UnitTypeId.FORGE])
            and (
                ((cloak_harass_seen or muta_defense) and ready_bases >= 2 and self.ai.time >= 220.0)
                or (ready_bases >= 3 and self.ai.time >= 290.0)
            )
        ):
            want_cannons = (
                min(12, ready_bases * 2)
                if (
                    muta_defense
                    or (
                        self.ai.enemy_race == Race.Zerg
                        and ready_bases >= 3
                        and self.ai.time >= 330.0
                    )
                    or (ready_bases >= 3 and self.ai.time >= 420.0)
                )
                else (
                    min(4, ready_bases)
                    if cloak_harass_seen
                    else min(4, ready_bases - 1)
                )
            )
            cur_cannons = len(own_structs[UnitTypeId.PHOTONCANNON]) + self.ai.already_pending(
                UnitTypeId.PHOTONCANNON
            )
            min_minerals_cannon = 150 if (cloak_harass_seen or muta_defense) else 225
            if cur_cannons < want_cannons and self.ai.minerals >= min_minerals_cannon:
                macro.add(
                    BuildStructure(
                        base_location=self._unprotected_base(UnitTypeId.PHOTONCANNON),
                        structure_id=UnitTypeId.PHOTONCANNON,
                        static_defence=True,
                        to_count=want_cannons,
                    )
                )

        # 11. Second Robo on 3+ bases (double Immortal/Colossus production in ALL matchups!)
        if (
            not saving_for_robo
            and self.ai.time >= 330.0
            and ready_bases >= 3
            and num_robos < 2
            and self.ai.minerals >= 250
            and self.ai.vespene >= 150
        ):
            macro.add(
                BuildStructure(
                    base_location=self._macro_location,
                    structure_id=UnitTypeId.ROBOTICSFACILITY,
                    to_count=2,
                )
            )

        # 12. Decoupled Gateway Army Production & Responsive ProductionController
        # CRITICAL: Robo (Immortal/Colossus/Observer) and Stargate (Tempest/VoidRay/Phoenix) train
        # directly above. Passing ONLY Gateway units into SpawnController eliminates the Ares
        # SpawnController deadlock where an unaffordable 250-300m Tempest/Colossus broke out of the
        # loop and froze all 6 WarpGates for minutes!
        comp = self.army_comp
        gw_types = {
            UnitTypeId.STALKER,
            UnitTypeId.ZEALOT,
            UnitTypeId.ADEPT,
            UnitTypeId.SENTRY,
            UnitTypeId.HIGHTEMPLAR,
        }
        gw_raw = {k: v for k, v in comp.items() if k in gw_types}
        if not gw_raw:
            gw_raw = {
                UnitTypeId.STALKER: {"proportion": 0.80, "priority": 0},
                UnitTypeId.ZEALOT: {"proportion": 0.20, "priority": 2},
            }
        gw_comp = self._normalize_comp(gw_raw)
        # Never let SpawnController burn 100m on endless Zealots while CyberCore (150m) is missing!
        # Even against 1:31 BunkerRush, once we have >=1 Zealot (or 1:45), save 150m for CyberCore -> Robo!
        saving_for_core = (
            not has_core
            and self.ai.already_pending(UnitTypeId.CYBERNETICSCORE) == 0
            and bool(self.ai.structures(UnitTypeId.GATEWAY).ready)
            and (
                not self._under_early_pressure
                or self.ai.supply_army >= 2
                or self.ai.time >= 105.0
            )
            and self.ai.minerals < 250
        )
        # Never let `saving_for_carrier` freeze WarpGates when our army is thin (<75) or banking >=350m!
        block_wg_for_carrier = (
            saving_for_carrier
            and self.ai.supply_army >= 75
            and self.ai.minerals < 350
        )
        if (
            not saving_for_robo
            and not saving_for_nexus
            and not saving_for_core
            and not block_wg_for_carrier
        ) or self.ai.minerals >= 525:
            allow_freeflow = (
                (self.ai.vespene < 50 and self.ai.minerals >= 150)
                or self.ai.minerals >= 550
            )
            macro.add(
                SpawnController(
                    army_composition_dict=gw_comp,
                    freeflow_mode=allow_freeflow,
                    spawn_target=self._warp_target,
                )
            )
        if (
            not saving_for_robo
            and not saving_for_nexus
            and not saving_for_core
            and not saving_for_carrier
            and self.ai.supply_army >= 8
        ):
            macro.add(
                ProductionController(
                    army_composition_dict=comp,
                    base_location=self._macro_location,
                    add_production_at_bank=(350, 200),
                )
            )

        self.ai.register_behavior(macro)

    def _unprotected_base(self, struct_id: UnitTypeId) -> Point2:
        existing = self.ai.structures(struct_id)
        ready_pylons = self.ai.structures(UnitTypeId.PYLON).ready
        # Against early Terran ProxyMarauder / BunkerRush (<4:30), fortify our HIGH-GROUND MAIN
        # with Shield Batteries first instead of donating Batteries at an exposed doomed Natural!
        if (
            struct_id == UnitTypeId.SHIELDBATTERY
            and self.ai.enemy_race == Race.Terran
            and self.ai.time < 270.0
            and self._under_early_pressure
            and (
                any(
                    u.type_id == UnitTypeId.MARAUDER
                    and not u.is_memory
                    and cy_distance_to_squared(u.position, self.ai.start_location) < 2500.0
                    for u in self.ai.enemy_units
                )
                or any(
                    s.type_id == UnitTypeId.BUNKER
                    and cy_distance_to_squared(s.position, self.ai.start_location) < 2500.0
                    for s in self.ai.enemy_structures
                )
            )
        ):
            main_bats = sum(
                1
                for s in existing
                if cy_distance_to_squared(s.position, self.ai.start_location) < 256.0
            )
            if main_bats < 2:
                return self.ai.start_location
        # Under early pressure with 2+ bases, stack up to 2 Shield Batteries at the natural choke first
        if (
            struct_id == UnitTypeId.SHIELDBATTERY
            and self.ai.townhalls.amount >= 2
            and (self._under_early_pressure or self.ai.time < 270.0)
        ):
            nat = self.ai.mediator.get_own_nat
            if any(cy_distance_to_squared(p.position, nat) < 169.0 for p in ready_pylons):
                nat_bats = sum(
                    1
                    for s in existing
                    if cy_distance_to_squared(s.position, nat) < 225.0
                )
                want_nat = 2 if (self._under_early_pressure or self.ai.enemy_race == Race.Zerg) else 1
                if nat_bats < want_nat:
                    return nat
        powered_bases = [
            th
            for th in self.ai.townhalls.ready
            if any(
                cy_distance_to_squared(p.position, th.position) < 169.0
                for p in ready_pylons
            )
        ]
        if powered_bases:
            # Spread Cannons/Batteries evenly across all powered bases (outermost first)
            # so anti-Muta defense puts 2 Cannons at every mineral line instead of stacking main!
            best_th = min(
                powered_bases,
                key=lambda th: (
                    sum(
                        1
                        for s in existing
                        if cy_distance_to_squared(s.position, th.position) < 225.0
                    ),
                    -cy_distance_to_squared(th.position, self.ai.start_location),
                ),
            )
            return best_th.position
        return self._macro_location

    def _handle_chrono_boosts(self) -> None:
        available_nexuses = [
            th for th in self.ai.townhalls if th.energy >= 50 and th.is_ready
        ]
        if not available_nexuses:
            return

        priority_types: list[UnitTypeId] = [
            UnitTypeId.TWILIGHTCOUNCIL,
            UnitTypeId.ROBOTICSBAY,
            UnitTypeId.CYBERNETICSCORE,
            UnitTypeId.ROBOTICSFACILITY,
            UnitTypeId.STARGATE,
            UnitTypeId.FLEETBEACON,
            UnitTypeId.FORGE,
            UnitTypeId.NEXUS,
        ]
        if self._under_early_pressure or (
            self.ai.enemy_race == Race.Zerg and self.ai.supply_army < 10 and self.ai.time < 210.0
        ):
            priority_types.insert(0, UnitTypeId.GATEWAY)
            priority_types.insert(0, UnitTypeId.ROBOTICSFACILITY)
        elif self.ai.time < 240.0 and self.ai.supply_workers < 48:
            # Colab `14_sweep_protoss_chrono` winner (`chrono_workers_until_sec=240.0`):
            # Keep WarpGate research first, then Chrono Nexus Probes continuously to 4:00!
            priority_types.remove(UnitTypeId.NEXUS)
            priority_types.insert(0, UnitTypeId.NEXUS)
            priority_types.remove(UnitTypeId.CYBERNETICSCORE)
            priority_types.insert(0, UnitTypeId.CYBERNETICSCORE)
        elif (
            (self._lurkers_seen or self._pvp_splash_seen)
            and self.ai.structures(UnitTypeId.FLEETBEACON).ready
        ) or (
            self._mutas_seen and self.ai.structures(UnitTypeId.STARGATE).ready
        ):
            priority_types.insert(0, UnitTypeId.CYBERNETICSCORE)
            priority_types.insert(0, UnitTypeId.STARGATE)

        idx = 0
        for ptype in priority_types:
            if idx >= len(available_nexuses):
                break
            if ptype == UnitTypeId.NEXUS and self.ai.supply_workers >= 66:
                continue
            targets = [
                s
                for s in self.ai.structures
                if s.is_ready
                and not s.is_idle
                and s.type_id == ptype
                and not s.has_buff(BuffId.CHRONOBOOSTENERGYCOST)
                and s.orders
                and s.orders[0].progress < 0.75
                and (s.is_powered or s.type_id == UnitTypeId.NEXUS)
            ]
            for tgt in targets:
                if idx >= len(available_nexuses):
                    break
                available_nexuses[idx](AbilityId.EFFECT_CHRONOBOOSTENERGYCOST, tgt)
                idx += 1

    def _update_aggro_state(self) -> None:
        if self._under_early_pressure:
            self._state = MacroPState.Defensive
            return

        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        en_sup = enemy_state.total_combat_supply if enemy_state is not None else 0.0
        my_sup = float(self.ai.supply_army)

        own_colossi_cnt = len(
            self.ai.mediator.get_own_army_dict[UnitTypeId.COLOSSUS]
        )
        own_carriers_cnt = len(
            self.ai.mediator.get_own_army_dict[UnitTypeId.CARRIER]
        )
        has_key_spike = (
            (
                UpgradeId.EXTENDEDTHERMALLANCE in self.ai.state.upgrades
                and own_colossi_cnt >= 2
            )
            or (
                self.ai.enemy_race != Race.Zerg
                and UpgradeId.BLINKTECH in self.ai.state.upgrades
                and UpgradeId.CHARGE in self.ai.state.upgrades
            )
            or len(self.ai.mediator.get_own_army_dict[UnitTypeId.TEMPEST]) >= 4
            or own_carriers_cnt >= 4
            or (
                self.ai.enemy_race != Race.Zerg
                and len(self.ai.mediator.get_own_army_dict[UnitTypeId.IMMORTAL]) >= 4
            )
        )

        if self._state == MacroPState.Defensive:
            min_blind_spike = 64.0 if en_sup < 10.0 else 48.0
            min_blind_raw = 84.0 if en_sup < 10.0 else 64.0
            # Fast PvZ Charge timing ONLY before 5:45 (never march 45 supply with 0 Colossi
            # into StandZerg's 6:45-7:15 130-supply Hydralisk + Lurker wave!)
            pvz_charge_timing = (
                self.ai.enemy_race == Race.Zerg
                and self.ai.time < 345.0
                and UpgradeId.CHARGE in self.ai.state.upgrades
                and not self._mutas_seen
                and not self._lurkers_seen
                and self._blocked_expand_pos is None
                and my_sup >= max(44.0, en_sup * 1.15)
            )
            # In PvZ past 5:45, wait until we have real splash/Skytoss (>=2 Colossi OR >=3 Carriers
            # OR >=110 army supply) before crossing the map into Hydralisk/Lurker walls!
            pvz_ready_to_push = (
                self.ai.enemy_race != Race.Zerg
                or self.ai.time < 345.0
                or own_colossi_cnt >= 2
                or own_carriers_cnt >= 3
                or my_sup >= 110.0
            )
            # PvT midgame punish (~5:30+): push ONLY once we have >=2 Colossi (anti-Bio splash!)
            # OR against a confirmed greedy >=3-CC Terran with a massive 60+ supply army — NEVER
            # suicide naked Stalkers into 2-base Stim Bio + Sieged Tanks!
            cc_types_agg = {
                UnitTypeId.COMMANDCENTER,
                UnitTypeId.ORBITALCOMMAND,
                UnitTypeId.PLANETARYFORTRESS,
            }
            enemy_ccs = sum(
                1 for s in self.ai.enemy_structures if s.type_id in cc_types_agg
            )
            pvt_midgame_timing = (
                self.ai.enemy_race == Race.Terran
                and self.ai.time >= 330.0
                and my_sup >= en_sup * 1.45
                and (
                    (own_colossi_cnt >= 2 and my_sup >= 52.0)
                    or (enemy_ccs >= 3 and my_sup >= 60.0)
                )
            )
            if pvz_ready_to_push and (
                my_sup >= 120.0
                or pvz_charge_timing
                or pvt_midgame_timing
                or (has_key_spike and my_sup >= max(min_blind_spike, en_sup * 1.15))
                or (my_sup >= min_blind_raw and my_sup >= en_sup * 1.35 + 10.0)
            ):
                self._state = MacroPState.Pressuring
        else:
            if my_sup < 28.0 or (en_sup > 25.0 and my_sup < en_sup * 0.80):
                self._state = MacroPState.Defensive

    def _evacuate_probes(self) -> None:
        """Evacuate Probes from bases under active Lurker / heavy combat siege so we stop
        losing 150+ Probes (7,500+ minerals!) in mid/late PvZ. Uses temporary
        `UnitRole.DEFENDING` so Ares `Mining` doesn't bounce them back into Lurker spines!"""
        if self.ai.townhalls.amount < 2 or not self.ai.workers:
            for tag in list(self._evac_probe_tags):
                self.ai.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
            self._evac_probe_tags.clear()
            return

        lurker_pts = self._get_lurker_threat_positions()
        harmless_evac = {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.OVERLORDTRANSPORT,
            UnitTypeId.CHANGELING,
            UnitTypeId.CHANGELINGZEALOT,
            UnitTypeId.CHANGELINGZERGLING,
            UnitTypeId.CHANGELINGMARINE,
        }
        combat_en = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_snapshot
            and not e.is_structure
            and e.type_id not in COMMON_UNIT_IGNORE_TYPES
            and e.type_id not in WORKER_TYPES
            and e.type_id not in harmless_evac
            and e.can_attack_ground
        ]

        proxy_siege_structs = [
            s
            for s in self.ai.enemy_structures
            if not s.is_memory
            and s.type_id
            in {
                UnitTypeId.BUNKER,
                UnitTypeId.PHOTONCANNON,
                UnitTypeId.SPINECRAWLER,
            }
        ]
        deadly_raiders = {
            UnitTypeId.MARAUDER,
            UnitTypeId.SIEGETANKSIEGED,
            UnitTypeId.SIEGETANK,
            UnitTypeId.BANSHEE,
            UnitTypeId.DARKTEMPLAR,
            UnitTypeId.ORACLE,
            UnitTypeId.HELLION,
            UnitTypeId.HELLIONTANK,
            UnitTypeId.ADEPT,
            UnitTypeId.BANELING,
            UnitTypeId.LURKERMPBURROWED,
        }
        threatened_ths: list[Point2] = []
        safe_ths: list[Unit] = []
        for th in self.ai.townhalls:
            lurker_near = any(
                cy_distance_to_squared(lp, th.position) < 169.0 for lp in lurker_pts
            )
            bunker_near = any(
                cy_distance_to_squared(ps.position, th.position) < 225.0
                for ps in proxy_siege_structs
            )
            en_near = sum(
                1
                for e in combat_en
                if cy_distance_to_squared(e.position, th.position) < 169.0
            )
            raider_on_line = any(
                e.type_id in deadly_raiders
                and cy_distance_to_squared(e.position, th.position) < 121.0
                for e in combat_en
            )
            if lurker_near or bunker_near or raider_on_line or en_near >= 2:
                threatened_ths.append(th.position)
            elif th.is_ready:
                safe_ths.append(th)

        if not threatened_ths:
            for tag in list(self._evac_probe_tags):
                if self.ai.workers.find_by_tag(tag) is not None:
                    self.ai.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
            self._evac_probe_tags.clear()
            return

        if safe_ths:
            safe_ths.sort(
                key=lambda th: cy_distance_to_squared(th.position, self.ai.start_location)
            )
            safe_th = safe_ths[0]
        else:
            # All bases have enemies nearby: pull outer-base Probes toward our Main Nexus!
            safe_th = min(
                self.ai.townhalls,
                key=lambda th: cy_distance_to_squared(th.position, self.ai.start_location),
            )
            threatened_ths = [
                tp
                for tp in threatened_ths
                if cy_distance_to_squared(tp, safe_th.position) > 64.0
            ]
            if not threatened_ths:
                return

        safe_mfs = [
            mf
            for mf in self.ai.mineral_field
            if cy_distance_to_squared(mf.position, safe_th.position) < 121.0
        ]
        safe_mf = safe_mfs[0] if safe_mfs else None

        # Precompute mineral tags belonging to threatened bases so we immediately intercept
        # ANY Probe that Ares `Mining` tries to walk right back into a raided base!
        danger_mf_tags = {
            mf.tag
            for mf in self.ai.mineral_field
            if any(cy_distance_to_squared(mf.position, tp) < 144.0 for tp in threatened_ths)
        }
        danger_gas_tags = {
            g.tag
            for g in self.ai.gas_buildings
            if any(cy_distance_to_squared(g.position, tp) < 144.0 for tp in threatened_ths)
        }
        danger_res_tags = danger_mf_tags | danger_gas_tags

        still_evac: set[int] = set()
        for w in self.ai.workers:
            in_danger_zone = any(
                cy_distance_to_squared(w.position, tp) < 169.0 for tp in threatened_ths
            ) or any(
                cy_distance_to_squared(w.position, lp) < 144.0 for lp in lurker_pts
            )
            heading_to_danger = False
            if not in_danger_zone:
                ot = w.order_target
                if isinstance(ot, int) and ot in danger_res_tags:
                    heading_to_danger = True
                elif isinstance(ot, Point2) and any(
                    cy_distance_to_squared(ot, tp) < 144.0 for tp in threatened_ths
                ):
                    heading_to_danger = True
            # Keep already-evacuated Probes mining at `safe_mf` until the raid clears so
            # Ares `Mining` NEVER ping-pongs 50 Probes back one-by-one into Zerglings!
            keep_safe = (
                in_danger_zone
                or heading_to_danger
                or w.tag in self._evac_probe_tags
            )
            if keep_safe:
                if w.tag not in self._evac_probe_tags:
                    self.ai.mediator.assign_role(tag=w.tag, role=UnitRole.DEFENDING)
                still_evac.add(w.tag)
                if safe_mf is not None:
                    if w.order_target != safe_mf.tag and (
                        in_danger_zone
                        or heading_to_danger
                        or w.is_idle
                        or cy_distance_to_squared(w.position, safe_th.position) > 169.0
                    ):
                        w.gather(safe_mf)
                else:
                    w.move(safe_th.position)

        self._evac_probe_tags = still_evac

    def _micro(self) -> None:
        self._evacuate_probes()
        target = self.main_target
        own_army = self.ai.mediator.get_own_army_dict
        harass_tags = {
            u.tag
            for u in self.ai.mediator.get_units_from_role(role=UnitRole.HARASSING)
        }
        scout_tags = {
            u.tag
            for u in self.ai.mediator.get_units_from_role(role=UnitRole.SCOUTING)
        }
        skip_tags = harass_tags | scout_tags

        # 1. Ranged ground core: Blink Stalkers, Adepts, Immortals, Colossi, Sentries
        ranged_ground: list[Unit] = []
        stalkers: list[Unit] = []
        sentries: list[Unit] = []
        for ut in (
            UnitTypeId.STALKER,
            UnitTypeId.ADEPT,
            UnitTypeId.IMMORTAL,
            UnitTypeId.COLOSSUS,
            UnitTypeId.SENTRY,
        ):
            for u in own_army[ut]:
                if u.tag in skip_tags:
                    continue
                if ut == UnitTypeId.STALKER:
                    stalkers.append(u)
                elif ut == UnitTypeId.SENTRY:
                    sentries.append(u)
                ranged_ground.append(u)

        # Active Blink-back micro for hurt Stalkers (negativeZero PvT style)
        blink_ready = UpgradeId.BLINKTECH in self.ai.state.upgrades
        blinked_tags: set[int] = set()
        if blink_ready and stalkers:
            for st in stalkers:
                if (
                    st.shield_percentage < 0.25
                    and self.ai.time >= self._blink_cd_until.get(st.tag, 0.0)
                ):
                    near_threats = [
                        e
                        for e in self.ai.enemy_units
                        if not e.is_memory
                        and e.can_attack_ground
                        and cy_distance_to_squared(st.position, e.position) < 81.0
                    ]
                    if near_threats:
                        threat_center = Point2(cy_center(near_threats))
                        retreat_pt = Point2(
                            cy_towards(st.position, threat_center, -7.0)
                        )
                        st(AbilityId.EFFECT_BLINK_STALKER, retreat_pt)
                        self._blink_cd_until[st.tag] = self.ai.time + 7.2
                        blinked_tags.add(st.tag)

        # Active Sentry Guardian Shield (-2 ranged damage vs Marines/Hydras/Stalkers!)
        for sen in sentries:
            if sen.energy >= 75 and not sen.has_buff(BuffId.GUARDIANSHIELD):
                if any(
                    not e.is_memory
                    and e.type_id not in WORKER_TYPES
                    and cy_distance_to_squared(sen.position, e.position) < 100.0
                    for e in self.ai.enemy_units
                ):
                    sen(AbilityId.GUARDIANSHIELD_GUARDIANSHIELD)

        ranged_to_micro = [u for u in ranged_ground if u.tag not in blinked_tags]
        # CRITICAL: When enemies are attacking our own bases (e.g. RavagerRush at natural or
        # Tempests poking our bases), defend with local units near our bases (or everyone when
        # Defensive) — NEVER recall a 200/200 army pushing the enemy main over 1 stray Overlord/Ling!
        harmless_types = {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.OVERLORDTRANSPORT,
            UnitTypeId.CHANGELING,
            UnitTypeId.CHANGELINGZEALOT,
            UnitTypeId.CHANGELINGZERGLING,
            UnitTypeId.CHANGELINGMARINE,
        }
        home_enemies = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_snapshot
            and (
                not e.is_cloaked
                or e.is_revealed
                or e.has_buff(BuffId.ORACLEREVELATION)
            )
            and (
                not e.is_burrowed
                or e.is_revealed
                or e.has_buff(BuffId.ORACLEREVELATION)
            )
            and e.type_id not in COMMON_UNIT_IGNORE_TYPES
            and e.type_id not in harmless_types
            and e.type_id not in WORKER_TYPES
            and any(
                cy_distance_to_squared(e.position, th.position) < 400.0
                for th in self.ai.townhalls
            )
        ]
        # Include proxy static defenses (BunkerRush / CannonRush / Spine proxy) + their building/
        # repairing SCVs so Immortals & Stalkers IMMEDIATELY focus-fire and demolish Bunkers even
        # when Terran Marines are garrisoned inside!
        proxy_def_types = {
            UnitTypeId.BUNKER,
            UnitTypeId.PHOTONCANNON,
            UnitTypeId.SPINECRAWLER,
        }
        home_proxy_defs = [
            s
            for s in self.ai.enemy_structures
            if not s.is_memory
            and s.type_id in proxy_def_types
            and any(
                cy_distance_to_squared(s.position, th.position) < 784.0
                for th in self.ai.townhalls
            )
        ]
        if home_proxy_defs:
            home_enemies.extend(home_proxy_defs)
            for w in self.ai.enemy_units:
                if (
                    not w.is_memory
                    and w.type_id in WORKER_TYPES
                    and any(
                        cy_distance_to_squared(w.position, ps.position) < 36.0
                        for ps in home_proxy_defs
                    )
                ):
                    home_enemies.append(w)
        # Stage up to 4 Stalkers right onto any unrevealed cloaked Banshee/DT hitting our bases
        # so the instant an Observer or Cannon reveals it, it dies in 1 volley!
        cloaked_home_threats = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and e.is_cloaked
            and not e.is_revealed
            and e.type_id not in COMMON_UNIT_IGNORE_TYPES
            and any(
                cy_distance_to_squared(e.position, th.position) < 324.0
                for th in self.ai.townhalls
            )
        ]
        if cloaked_home_threats and ranged_to_micro:
            cloak_pos = cy_closest_to(self._macro_location, cloaked_home_threats).position
            aa_candidates = sorted(
                [u for u in ranged_to_micro if u.can_attack_air],
                key=lambda u: cy_distance_to_squared(u.position, cloak_pos),
            )[:4]
            guard_tags: set[int] = set()
            g_grid = self.ai.mediator.get_ground_grid
            for u in aa_candidates:
                if cy_distance_to_squared(u.position, cloak_pos) < 1600.0:
                    m = CombatManeuver()
                    m.add(PathUnitToTarget(u, g_grid, cloak_pos, success_at_distance=3.5))
                    self.ai.register_behavior(m)
                    guard_tags.add(u.tag)
            if guard_tags:
                ranged_to_micro = [u for u in ranged_to_micro if u.tag not in guard_tags]

        # Dedicated Mid/Late-Game Expansion-Clearing Detachment (works EVEN while Pressuring!):
        # - Early game (<36 army supply, Defensive): `main_target` rallies our unified army onto
        #   `_blocked_expand_pos` so we never feed 2 lone Stalkers to 30 Speedlings.
        # - Mid/Late game (Pressuring or >=36 army): detach 4 closest Stalkers/Zealots/Adepts to
        #   kill visible/burrowed Zerglings & Creep Tumors AND hold the spot for 14s until the
        #   Nexus lands so Zerg's 1.5s replacement Ling cannot re-burrow!
        exp_clear_tags: set[int] = set()
        clear_pos = self._blocked_expand_pos or (
            self._expand_hold_pos if self.ai.time < self._expand_hold_until else None
        )
        if clear_pos is not None and (
            self._state == MacroPState.Pressuring or self.ai.supply_army >= 36
        ):
            creep_tumor_types_clr = {
                UnitTypeId.CREEPTUMOR,
                UnitTypeId.CREEPTUMORBURROWED,
                UnitTypeId.CREEPTUMORQUEEN,
            }
            exp_targets: list[Unit] = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory
                and not e.is_snapshot
                and not e.is_flying
                and (
                    not e.is_cloaked
                    or e.is_revealed
                    or e.has_buff(BuffId.ORACLEREVELATION)
                )
                and (
                    not e.is_burrowed
                    or e.is_revealed
                    or e.has_buff(BuffId.ORACLEREVELATION)
                )
                and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                and cy_distance_to_squared(e.position, clear_pos) < 169.0
            ] + [
                s
                for s in self.ai.enemy_structures
                if not s.is_memory
                and (
                    not s.is_burrowed
                    or s.is_revealed
                    or s.has_buff(BuffId.ORACLEREVELATION)
                )
                and s.type_id in creep_tumor_types_clr
                and cy_distance_to_squared(s.position, clear_pos) < 169.0
            ]
            clear_cands = [
                u
                for u in ranged_to_micro
                if u.type_id in {UnitTypeId.STALKER, UnitTypeId.ADEPT, UnitTypeId.IMMORTAL}
                and cy_distance_to_squared(u.position, clear_pos) < 9025.0
            ] + [
                u
                for u in own_army[UnitTypeId.ZEALOT]
                if u.tag not in skip_tags
                and cy_distance_to_squared(u.position, clear_pos) < 9025.0
            ]
            if clear_cands:
                # Prefer Stalkers/Adepts first (ranged hits fleeing Speedlings & Tumors cleanly)
                clear_cands.sort(
                    key=lambda u: (
                        0 if u.type_id in {UnitTypeId.STALKER, UnitTypeId.ADEPT} else 1,
                        cy_distance_to_squared(u.position, clear_pos),
                    )
                )
                clr_g_grid = self.ai.mediator.get_ground_grid
                clr_avoid = self.ai.mediator.get_ground_avoidance_grid
                for u in clear_cands[:4]:
                    m = CombatManeuver()
                    m.add(KeepUnitSafe(unit=u, grid=clr_avoid))
                    if exp_targets:
                        m.add(ShootTargetInRange(u, exp_targets))
                        focus = cy_closest_to(u.position, exp_targets)
                        m.add(AMove(u, focus.position))
                    else:
                        # CRITICAL: Guard from a 5.5-tile perimeter OUTSIDE the 5x5 Nexus footprint
                        # so our own clearing squad NEVER physically blocks our own Nexus placement
                        # (which otherwise causes CANT_BUILD_LOCATION_INVALID and infinite re-locking!).
                        guard_pt = Point2(
                            cy_towards(clear_pos, self.ai.game_info.map_center, 5.5)
                        )
                        if not self.ai.in_map_bounds(guard_pt):
                            guard_pt = Point2(
                                cy_towards(clear_pos, self.ai.start_location, 5.5)
                            )
                        d2_center = cy_distance_to_squared(u.position, clear_pos)
                        if d2_center < 16.0:
                            # Actively step OFF the 5x5 Nexus footprint immediately!
                            u.move(guard_pt)
                            exp_clear_tags.add(u.tag)
                            continue
                        if cy_distance_to_squared(u.position, guard_pt) > 9.0:
                            m.add(
                                PathUnitToTarget(
                                    u, clr_g_grid, guard_pt, success_at_distance=2.0
                                )
                            )
                        else:
                            m.add(AMove(u, guard_pt))
                    self.ai.register_behavior(m)
                    exp_clear_tags.add(u.tag)

        # Also step ANY friendly combat ground unit OFF our `_expand_hold_pos` (or pending Nexus
        # spot) so the dispatched Probe always has a completely clear 5x5 tile box to drop the Nexus!
        clear_footprint_pts: list[Point2] = []
        if self._expand_hold_pos is not None and self.ai.time < self._expand_hold_until:
            clear_footprint_pts.append(self._expand_hold_pos)
        if self.ai.structure_pending(UnitTypeId.NEXUS) > 0 and self.ai.already_pending(UnitTypeId.NEXUS) == 0:
            bm_fp = getattr(getattr(self.ai, "manager_hub", None), "building_manager", None)
            bt_fp = getattr(bm_fp, "building_tracker", None) if bm_fp is not None else None
            if isinstance(bt_fp, dict):
                for entry in bt_fp.values():
                    if isinstance(entry, dict) and entry.get("id") == UnitTypeId.NEXUS:
                        t_fp = entry.get("target")
                        if isinstance(t_fp, Point2):
                            clear_footprint_pts.append(t_fp)
        for fp in clear_footprint_pts:
            step_off_pt = Point2(cy_towards(fp, self.ai.game_info.map_center, 6.0))
            if not self.ai.in_map_bounds(step_off_pt):
                step_off_pt = Point2(cy_towards(fp, self.ai.start_location, 6.0))
            for u in list(ranged_to_micro) + list(own_army[UnitTypeId.ZEALOT]):
                if (
                    u.tag not in skip_tags
                    and u.tag not in exp_clear_tags
                    and cy_distance_to_squared(u.position, fp) < 16.0
                ):
                    u.move(step_off_pt)
                    exp_clear_tags.add(u.tag)

        if exp_clear_tags:
            ranged_to_micro = [
                u for u in ranged_to_micro if u.tag not in exp_clear_tags
            ]

        # Unified Expansion Escort Creep-Tumor Clear (early Defensive phase):
        if self._blocked_expand_pos is not None and ranged_to_micro:
            exp_pos = self._blocked_expand_pos
            exp_tumors = [
                s
                for s in self.ai.enemy_structures
                if not s.is_memory
                and (not s.is_burrowed or s.is_revealed)
                and s.type_id
                in {
                    UnitTypeId.CREEPTUMOR,
                    UnitTypeId.CREEPTUMORBURROWED,
                    UnitTypeId.CREEPTUMORQUEEN,
                }
                and cy_distance_to_squared(s.position, exp_pos) < 100.0
            ]
            if exp_tumors:
                near_exp_units = [
                    u
                    for u in ranged_to_micro
                    if cy_distance_to_squared(u.position, exp_pos) < 121.0
                ]
                if near_exp_units:
                    tumor_shooter = near_exp_units[0]
                    m = CombatManeuver()
                    m.add(ShootTargetInRange(tumor_shooter, exp_tumors))
                    m.add(AMove(tumor_shooter, exp_tumors[0].position))
                    self.ai.register_behavior(m)
                    ranged_to_micro = [
                        u for u in ranged_to_micro if u.tag != tumor_shooter.tag
                    ]

        # Against early ProxyMarauder (<4:15, 0 Immortals, thin army): do NOT run 1-2 lone
        # Stalkers down the main ramp into 4 Marauders at our doomed Natural — hold high ground
        # at the main ramp until Immortal #1 pops or Marauders walk up onto the ramp!
        hold_high_ground_marauders = (
            self.ai.enemy_race == Race.Terran
            and self.ai.time < 255.0
            and self.ai.supply_army < 14
            and not own_army[UnitTypeId.IMMORTAL]
            and any(e.type_id == UnitTypeId.MARAUDER for e in home_enemies)
            and hasattr(self.ai, "main_base_ramp")
        )
        if hold_high_ground_marauders:
            ramp_top_hg = self.ai.main_base_ramp.top_center
            home_enemies = [
                e
                for e in home_enemies
                if cy_distance_to_squared(e.position, ramp_top_hg) < 100.0
                or cy_distance_to_squared(e.position, self.ai.start_location) < 256.0
            ]

        home_ranged: list[Unit] = []
        front_ranged: list[Unit] = []
        if ranged_to_micro and home_enemies:
            if self._state == MacroPState.Defensive or len(home_enemies) >= 6 or self.ai.supply_army < 70:
                home_ranged = ranged_to_micro
            else:
                for u in ranged_to_micro:
                    if any(
                        cy_distance_to_squared(u.position, he.position) < 1024.0
                        for he in home_enemies
                    ):
                        home_ranged.append(u)
                    else:
                        front_ranged.append(u)
        else:
            front_ranged = ranged_to_micro

        if home_ranged and home_enemies:
            from bot.iwsp_helpers import iwsp_pick_target, iwsp_shoot_in_range

            ground_grid = self.ai.mediator.get_ground_grid
            avoid_grid = self.ai.mediator.get_ground_avoidance_grid
            prio_avoid_grid = self.ai.mediator.get_priority_ground_avoidance_grid
            ready_bats = [
                s for s in self.ai.structures(UnitTypeId.SHIELDBATTERY).ready if s.energy >= 5
            ]
            lurker_unit_types = {UnitTypeId.LURKERMPBURROWED, UnitTypeId.LURKERMP}
            stationary_siege_home = {
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.SIEGETANKSIEGED,
                UnitTypeId.LIBERATORAG,
            }
            home_rev_lurkers = [
                e for e in home_enemies if e.type_id in lurker_unit_types
            ]
            for u in home_ranged:
                valid = (
                    home_enemies
                    if u.can_attack_air
                    else [e for e in home_enemies if not e.is_flying]
                )
                near_rev_lurkers = [
                    e
                    for e in home_rev_lurkers
                    if cy_distance_to_squared(u.position, e.position) <= 169.0
                ]
                # Use `priority_ground_avoidance_grid` (NO LURKER_SPINE!) when engaging revealed
                # Lurkers so Immortals stand-and-delete them instead of fleeing off spine tiles!
                u_avoid = prio_avoid_grid if near_rev_lurkers else avoid_grid
                killing_home_lurker = bool(near_rev_lurkers) and (
                    u.health_percentage >= (0.35 if u.type_id == UnitTypeId.IMMORTAL else 0.50)
                )
                m = CombatManeuver()
                m.add(KeepUnitSafe(unit=u, grid=u_avoid))
                if valid:
                    focus_lurker: Unit | None = None
                    if near_rev_lurkers:
                        focus_lurker = min(
                            near_rev_lurkers,
                            key=lambda e: (
                                e.health + e.shield,
                                cy_distance_to_squared(u.position, e.position),
                            ),
                        )
                        m.add(ShootTargetInRange(u, [focus_lurker]))
                        m.add(ShootTargetInRange(u, near_rev_lurkers))
                    if shot := iwsp_shoot_in_range(self.ai, u, valid):
                        m.add(shot)
                    else:
                        m.add(ShootTargetInRange(u, valid))
                    if focus_lurker is not None and (
                        u.type_id == UnitTypeId.IMMORTAL
                        or cy_distance_to_squared(u.position, focus_lurker.position) <= 110.25
                    ):
                        focus = focus_lurker
                    else:
                        focus = iwsp_pick_target(self.ai, u, valid) or cy_closest_to(
                            u.position, valid
                        )
                    closest_e = cy_closest_to(u.position, valid)
                    dist_sq = cy_distance_to_squared(u.position, closest_e.position)
                    near_bat = (
                        cy_closest_to(u.position, ready_bats) if ready_bats else None
                    )
                    # Only duck back to a Shield Battery if it's RIGHT nearby (<=10 tiles) AND weapon
                    # is on cooldown — NEVER walk 18 tiles across two bases abandoning Immortals/Zealots!
                    if (
                        near_bat is not None
                        and u.shield_percentage < 0.45
                        and u.weapon_cooldown > 0
                        and not killing_home_lurker
                        and cy_distance_to_squared(u.position, near_bat.position) <= 100.0
                        and (
                            u.type_id not in {UnitTypeId.COLOSSUS, UnitTypeId.IMMORTAL}
                            or u.health_percentage < 0.35
                        )
                    ):
                        m.add(
                            PathUnitToTarget(
                                u, ground_grid, near_bat.position, success_at_distance=3.5
                            )
                        )
                    elif (
                        u.weapon_cooldown > 0
                        and dist_sq < 25.0
                        and not killing_home_lurker
                        and closest_e.type_id not in stationary_siege_home
                    ):
                        retreat_anchor = (
                            cy_closest_to(u.position, ready_bats).position
                            if ready_bats
                            else self.ai.start_location
                        )
                        kite_pt = Point2(
                            cy_towards(u.position, closest_e.position, -2.5)
                        )
                        if cy_distance_to_squared(u.position, retreat_anchor) > 25.0:
                            kite_pt = Point2(cy_towards(u.position, retreat_anchor, 3.0))
                        m.add(
                            PathUnitToTarget(
                                u, ground_grid, kite_pt, success_at_distance=1.5
                            )
                        )
                    else:
                        m.add(AMove(u, focus))
                else:
                    m.add(AMove(u, target))
                self.ai.register_behavior(m)
        if front_ranged:
            self._ground_combat.execute(front_ranged, target=target)

        # 2. Melee frontline: Charge Zealots + Archons
        #    Archons CAN hit air (Mutas/Corruptors/BroodLords!); never filter out air for Archons,
        #    never chase undetected burrowed units, and AMove directly through defended chokes/ramps!
        melee_units = [
            u
            for ut in (UnitTypeId.ZEALOT, UnitTypeId.ARCHON)
            for u in own_army[ut]
            if u.tag not in skip_tags and u.tag not in exp_clear_tags
        ]
        creep_tumors = {
            UnitTypeId.CREEPTUMOR,
            UnitTypeId.CREEPTUMORBURROWED,
            UnitTypeId.CREEPTUMORQUEEN,
        }
        ground_grid = self.ai.mediator.get_ground_grid
        melee_avoid_grid = self.ai.mediator.get_ground_avoidance_grid
        melee_prio_avoid = self.ai.mediator.get_priority_ground_avoidance_grid
        melee_lurker_types = {UnitTypeId.LURKERMPBURROWED, UnitTypeId.LURKERMP}
        strong_push = self.ai.supply_army >= 70
        for u in melee_units:
            near = [
                e
                for e in self.ai.enemy_units
                if (not e.is_flying or u.can_attack_air)
                and not e.is_memory
                and not e.is_snapshot
                and (
                    not e.is_cloaked
                    or e.is_revealed
                    or e.has_buff(BuffId.ORACLEREVELATION)
                )
                and (
                    not e.is_burrowed
                    or e.is_revealed
                    or e.has_buff(BuffId.ORACLEREVELATION)
                )
                and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                and cy_distance_to_squared(u.position, e.position) < 169.0
            ]
            if not near:
                near = [
                    s
                    for s in self.ai.enemy_structures
                    if not s.is_memory
                    and s.type_id not in creep_tumors
                    and (not s.is_burrowed or s.is_revealed)
                    and cy_distance_to_squared(u.position, s.position) < 169.0
                ]
            near_lurkers_m = [e for e in near if e.type_id in melee_lurker_types]
            m = CombatManeuver()
            # Use priority avoidance (no LURKER_SPINE) when charging revealed Lurkers!
            m.add(
                KeepUnitSafe(
                    unit=u,
                    grid=melee_prio_avoid if near_lurkers_m else melee_avoid_grid,
                )
            )
            if near_lurkers_m:
                focus_lm = min(
                    near_lurkers_m,
                    key=lambda e: (
                        e.health + e.shield,
                        cy_distance_to_squared(u.position, e.position),
                    ),
                )
                m.add(ShootTargetInRange(u, [focus_lm]))
                m.add(AMove(u, focus_lm.position))
            elif near:
                m.add(ShootTargetInRange(u, near))
                focus = cy_closest_to(u.position, near)
                m.add(AMove(u, focus.position))
            else:
                if cy_distance_to_squared(u.position, target) > 256.0:
                    m.add(
                        PathUnitToTarget(
                            u,
                            ground_grid,
                            target,
                            success_at_distance=4.0,
                            sense_danger=not strong_push,
                        )
                    )
                m.add(AMove(u, target))
            self.ai.register_behavior(m)
        # 2b. High Templar Psionic Storm controller (drops Storm on Bio/Hydra/Ling/Stalker clumps
        #     and keeps casters safely behind our ranged core until energy drains -> Archon morph!)
        self._manage_high_templars(
            [
                u
                for u in own_army[UnitTypeId.HIGHTEMPLAR]
                if u.tag not in skip_tags
                and not u.is_using_ability(AbilityId.MORPH_ARCHON)
            ],
            ranged_ground,
            target,
        )

        # 3. Air combat units: Oracles (Stasis Ward Traps + Revelation + Pulsar Beam!),
        #    Hallucinated Phoenix main-base scouts, real Phoenixes, Void Rays, Carriers, Tempests
        self._manage_hallucination_scouts(sentries)
        self._manage_oracles(
            [u for u in own_army[UnitTypeId.ORACLE] if u.tag not in skip_tags],
            ranged_ground,
            target,
        )
        air_units = [
            u
            for ut in (
                UnitTypeId.PHOENIX,
                UnitTypeId.VOIDRAY,
                UnitTypeId.CARRIER,
                UnitTypeId.TEMPEST,
            )
            for u in own_army[ut]
            if u.tag not in skip_tags and not u.is_hallucination
        ]
        lifted_tags: set[int] = set()
        for phx in own_army[UnitTypeId.PHOENIX]:
            if phx.tag in skip_tags or phx.is_hallucination or phx.energy < 50:
                continue
            # Never self-root a Phoenix with GravitonBeam while enemy air (Mutas/Vikings/Corruptors) is nearby!
            if any(
                e.is_flying
                and not e.is_memory
                and e.can_attack_air
                and cy_distance_to_squared(phx.position, e.position) < 121.0
                for e in self.ai.enemy_units
            ):
                continue
            lift_cands = [
                e
                for e in self.ai.enemy_units
                if e.type_id in LIFT_PRIORITY_TARGETS
                and not e.is_flying
                and not e.is_memory
                and not e.has_buff(BuffId.GRAVITONBEAM)
                and cy_distance_to_squared(phx.position, e.position) < 49.0
            ]
            if lift_cands:
                phx(AbilityId.GRAVITONBEAM_GRAVITONBEAM, lift_cands[0])
                lifted_tags.add(phx.tag)

        air_to_micro = [u for u in air_units if u.tag not in lifted_tags]
        if air_to_micro:
            # Anti-Muta Phoenix Home Intercept: when Mutalisks/Spire are active, keep Phoenixes
            # hunting visible Mutalisks or guarding our outer mineral lines instead of flying
            # 1-4 lone Phoenixes into 50 Hydralisks at `main_target`!
            phx_intercept = (
                [u for u in air_to_micro if u.type_id == UnitTypeId.PHOENIX]
                if self._mutas_seen
                else []
            )
            other_air = (
                [u for u in air_to_micro if u.type_id != UnitTypeId.PHOENIX]
                if phx_intercept
                else air_to_micro
            )
            if phx_intercept:
                vis_mutas = [
                    e
                    for e in self.ai.enemy_units
                    if not e.is_memory and e.type_id == UnitTypeId.MUTALISK
                ]
                home_mutas = [
                    e
                    for e in vis_mutas
                    if any(
                        cy_distance_to_squared(e.position, th.position) < 900.0
                        for th in self.ai.townhalls
                    )
                ]
                if home_mutas:
                    phx_target = cy_closest_to(self._macro_location, home_mutas).position
                elif vis_mutas and len(phx_intercept) >= 5:
                    phx_target = cy_closest_to(self._macro_location, vis_mutas).position
                elif len(phx_intercept) < 6 and self.ai.townhalls.ready:
                    outer_th = max(
                        self.ai.townhalls.ready,
                        key=lambda th: cy_distance_to_squared(
                            th.position, self.ai.start_location
                        ),
                    )
                    phx_target = outer_th.position
                else:
                    phx_target = target
                phx_center = Point2(cy_center(phx_intercept))
                phx_close_enemy = self.ai.mediator.get_units_in_range(
                    start_points=[phx_center],
                    distances=14.0,
                    query_tree=UnitTreeQueryType.AllEnemy,
                )[0].filter(lambda u: u.type_id not in COMMON_UNIT_IGNORE_TYPES)
                self._air_combat.execute(
                    units=phx_intercept,
                    all_close_enemy=phx_close_enemy,
                    target=phx_target,
                )
            if other_air:
                center = Point2(cy_center(other_air))
                q_dist = (
                    19.0
                    if (own_army[UnitTypeId.TEMPEST] or own_army[UnitTypeId.CARRIER])
                    else 12.5
                )
                close_enemy = self.ai.mediator.get_units_in_range(
                    start_points=[center],
                    distances=q_dist,
                    query_tree=UnitTreeQueryType.AllEnemy,
                )[0].filter(lambda u: u.type_id not in COMMON_UNIT_IGNORE_TYPES)
                self._air_combat.execute(
                    units=other_air,
                    all_close_enemy=close_enemy,
                    target=target,
                )

        # 4. Observers: layered anti-Lurker & stealth detection!
        #    - Priority 1: Live/remembered Lurkers + active `EffectId.LURKERMP` spines + Banshees/DTs/Mines
        #      (NEVER let 80 harmless burrowed Zerglings pull Observers away from active Lurkers!)
        #    - Observer #0 tracks Lurkers/stealth threats near our main army (hover 7.0 tiles back).
        #    - Observer #1 is our dedicated Home/Base Lurker Guard (snaps onto ANY Lurker within 30
        #      tiles of our townhalls, otherwise patrols our outermost ready base!).
        #    - Observer #2 backs up Observer #0 or covers our 2nd outermost base!
        observers = [u for u in own_army[UnitTypeId.OBSERVER] if u.tag not in skip_tags]
        if observers:
            air_grid = self.ai.mediator.get_air_grid
            air_avoid = self.ai.mediator.get_air_avoidance_grid
            home_air = self.ai.mediator.get_main_air_threats_near_townhall
            prio1_types = {
                UnitTypeId.BANSHEE,
                UnitTypeId.DARKTEMPLAR,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.LURKERMP,
                UnitTypeId.WIDOWMINEBURROWED,
            }
            lurker_pts = self._get_lurker_threat_positions()
            prio1_pts: list[Point2] = list(lurker_pts)
            for e in self.ai.enemy_units:
                if not e.is_memory and e.type_id in prio1_types:
                    prio1_pts.append(e.position)
            home_lurker_pts = [
                pt
                for pt in prio1_pts
                if any(
                    cy_distance_to_squared(pt, th.position) < 900.0
                    for th in self.ai.townhalls
                )
            ]
            prio2_pts = [
                e.position
                for e in self.ai.enemy_units
                if not e.is_memory
                and (e.is_cloaked or e.is_burrowed)
                and e.type_id
                not in {
                    UnitTypeId.CREEPTUMOR,
                    UnitTypeId.CREEPTUMORBURROWED,
                    UnitTypeId.CREEPTUMORQUEEN,
                }
            ]
            stealth_pts = prio1_pts or prio2_pts
            army_anchor = (
                Point2(cy_center(ranged_ground))
                if ranged_ground
                else (Point2(cy_center(air_units)) if air_units else target)
            )
            outer_bases = sorted(
                self.ai.townhalls.ready,
                key=lambda th: -cy_distance_to_squared(
                    th.position, self.ai.start_location
                ),
            )
            obs_exp_pos = (
                self._blocked_expand_pos
                if (self._blocked_expand_pos is not None and self._blocked_expand_needs_obs)
                else (
                    self._expand_hold_pos
                    if self.ai.time < self._expand_hold_until
                    else None
                )
            )
            # Pick which Observer sweeps a blocked expansion:
            # - If home Lurkers pin Observer #1 AND we have >=3 Observers, dispatch Observer #2!
            # - Otherwise dispatch Observer #1 (or Observer #0 if it's our only Observer & no stealth threats).
            obs_exp_idx = (
                2
                if (home_lurker_pts and len(observers) >= 3)
                else (1 if (not home_lurker_pts and len(observers) >= 2) else 0)
            )
            for idx, obs in enumerate(observers):
                obs_detect_urgent = False
                # Home-base Lurker emergency always keeps Observer #1 (or lone Observer #0) on Lurkers!
                if home_lurker_pts and (
                    (len(observers) >= 2 and idx == 1)
                    or len(observers) == 1
                ):
                    tgt_pt = cy_closest_to(self._macro_location, home_lurker_pts)
                    obs_target = Point2(
                        cy_towards(tgt_pt, self.ai.start_location, 6.5)
                    )
                    obs_detect_urgent = True
                elif obs_exp_pos is not None and (
                    idx == obs_exp_idx
                    and (len(observers) >= 2 or not stealth_pts)
                ):
                    obs_target = obs_exp_pos
                    obs_detect_urgent = True
                elif stealth_pts and (idx < 3 or len(observers) == 1):
                    # Hover 8.0 tiles back toward our army (inside 11-tile detection radius,
                    # outside 6-tile Hydralisk range!) — never drift sideways into Hydras!
                    if idx == 0:
                        tgt_pt = cy_closest_to(army_anchor, stealth_pts)
                        pull_ref = army_anchor
                    elif idx == 1:
                        tgt_pt = cy_closest_to(self._macro_location, stealth_pts)
                        pull_ref = self.ai.start_location
                    else:
                        # Observer #2 covers a 2nd distinct Lurker cluster if present, else backs up #0
                        tgt_pt = max(
                            stealth_pts,
                            key=lambda p: cy_distance_to_squared(p, army_anchor),
                        ) if len(stealth_pts) >= 2 else cy_closest_to(army_anchor, stealth_pts)
                        pull_ref = army_anchor
                    obs_target = Point2(
                        cy_towards(tgt_pt, pull_ref, 8.0)
                    )
                    obs_detect_urgent = True
                elif home_air and idx == 0:
                    obs_target = Point2(cy_center(home_air))
                    obs_detect_urgent = True
                else:
                    # PvT 3:50-5:30 anti-Banshee mineral-line guard when facing 1-base/StarportTechLab Terran!
                    pvt_banshee_guard = (
                        self.ai.enemy_race == Race.Terran
                        and 230.0 <= self.ai.time <= 345.0
                        and self._pvt_one_base_threat
                    )
                    if idx == 0:
                        if pvt_banshee_guard and len(observers) == 1:
                            nat_pt = self.ai.mediator.get_own_nat
                            obs_target = Point2(
                                (
                                    (self.ai.start_location.x + nat_pt.x) * 0.5,
                                    (self.ai.start_location.y + nat_pt.y) * 0.5,
                                )
                            )
                        elif pvt_banshee_guard:
                            obs_target = self._warp_target
                        else:
                            obs_target = Point2(
                                cy_towards(army_anchor, self.ai.start_location, 3.0)
                            )
                    elif idx == 1:
                        obs_target = (
                            self.ai.start_location
                            if pvt_banshee_guard
                            else (outer_bases[0].position if outer_bases else self._warp_target)
                        )
                    else:
                        obs_target = (
                            outer_bases[1].position
                            if len(outer_bases) >= 2
                            else self._macro_location
                        )
                m = CombatManeuver()
                m.add(KeepUnitSafe(unit=obs, grid=air_avoid))
                if self.ai.mediator.get_is_detected(unit=obs) or obs.shield_percentage < 0.70:
                    m.add(KeepUnitSafe(unit=obs, grid=air_grid))
                m.add(
                    PathUnitToTarget(
                        unit=obs,
                        grid=air_grid,
                        target=obs_target,
                        success_at_distance=2.5,
                        sense_danger=not obs_detect_urgent,
                    )
                )
                self.ai.register_behavior(m)
    def _find_offcenter_nexus_spot(
        self,
        base_pos: Point2,
        blocked_positions: set[Point2],
        ground_grid: np.ndarray,
    ) -> Point2 | None:
        """Option-2 fallback: when an expansion center is blocked ONLY by an unrevealed
        burrowed Zergling (no creep, no visible enemies) and no Observer is close, find a
        valid 5x5 Nexus spot shifted 3-4 tiles tangentially/outward so the Nexus clears the
        burrowed Zergling immediately while keeping >=5 mineral patches within Ares's 10-tile
        mining radius."""
        try:
            if self.ai.has_creep(base_pos):
                return None
        except Exception:
            pass
        if any(
            not e.is_memory
            and not e.is_flying
            and e.type_id not in COMMON_UNIT_IGNORE_TYPES
            and cy_distance_to_squared(e.position, base_pos) < 100.0
            for e in self.ai.enemy_units
        ):
            return None
        near_mins = [
            mf
            for mf in self.ai.mineral_field
            if cy_distance_to_squared(mf.position, base_pos) < 121.0
        ]
        if len(near_mins) < 5:
            return None
        min_center = Point2(cy_center(near_mins))
        # Integer (dx, dy) offsets preserve exact .5 Nexus grid alignment and shift the 5x5
        # footprint (>=3 tiles on at least one axis) completely off a dead-center burrowed Ling!
        offsets = (
            (3, 0), (-3, 0), (0, 3), (0, -3),
            (3, 1), (3, -1), (-3, 1), (-3, -1),
            (1, 3), (-1, 3), (1, -3), (-1, -3),
            (3, 2), (3, -2), (-3, 2), (-3, -2),
            (2, 3), (-2, 3), (2, -3), (-2, -3),
            (4, 0), (-4, 0), (0, 4), (0, -4),
        )
        cands = [Point2((base_pos.x + dx, base_pos.y + dy)) for dx, dy in offsets]
        # Prefer tangential shifts closest to the mineral line (best mining efficiency!)
        cands.sort(key=lambda p: cy_distance_to_squared(p, min_center))
        for cand in cands:
            if not self.ai.in_map_bounds(cand):
                continue
            if any(
                cy_distance_to_squared(cand, bp) < 2.25 for bp in blocked_positions
            ):
                continue
            if any(
                cy_distance_to_squared(cand, th.position) < 36.0
                for th in self.ai.townhalls
            ):
                continue
            try:
                if self.ai.has_creep(cand):
                    continue
            except Exception:
                pass
            if not self.ai.mediator.is_position_safe(
                grid=ground_grid, position=cand
            ):
                continue
            if self.ai.location_is_blocked(self.ai.mediator, cand):
                continue
            if not self.ai.mediator.can_place_structure(
                position=cand, structure_type=UnitTypeId.NEXUS
            ):
                continue
            min_in_range = sum(
                1
                for mf in near_mins
                if cy_distance_to_squared(mf.position, cand) < 100.0
            )
            if min_in_range < 5:
                continue
            return cand
        return None

    def _find_valid_trap_spot(
        self,
        desired: Point2,
        existing_traps: list[Unit],
        air_grid: np.ndarray,
    ) -> Point2 | None:
        """Finds a nearby buildable, pathable, air-safe tile for BUILD_STASISTRAP
        that isn't blocked by minerals, geysers, structures, or another Stasis Ward."""
        candidates: list[Point2] = [desired]
        for radius in (1.5, 3.0, 4.5):
            for dx, dy in (
                (1, 0), (-1, 0), (0, 1), (0, -1),
                (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7),
            ):
                candidates.append(Point2((desired.x + dx * radius, desired.y + dy * radius)))

        obstacles = (
            list(self.ai.mineral_field)
            + list(self.ai.vespene_geyser)
            + list(self.ai.structures)
            + list(self.ai.enemy_structures)
        )
        for pt in candidates:
            if not self.ai.in_map_bounds(pt):
                continue
            if not (self.ai.in_pathing_grid(pt) and self.ai.in_placement_grid(pt)):
                continue
            if any(cy_distance_to_squared(pt, tr.position) < 56.25 for tr in existing_traps):
                continue
            if not self.ai.mediator.is_position_safe(grid=air_grid, position=pt):
                continue
            if any(cy_distance_to_squared(pt, ob.position) < 6.25 for ob in obstacles):
                continue
            return pt
        return None

    def _compute_defensive_trap_spots(
        self,
        ranged_ground: list[Unit],
        existing_traps: list[Unit],
        air_grid: np.ndarray,
    ) -> list[Point2]:
        """Computes high-impact defensive Stasis Ward locations along real enemy attack paths:
        1. Ground attack chokes 7-11 tiles outside our outermost 2-3 bases (via find_raw_path).
        2. Runby entrance into our newest outer base's mineral line.
        3. Main base ramp bottom & staging army front."""
        now = self.ai.time
        enemy_main = self.ai.enemy_start_locations[0]
        if now - self._cached_def_traps_t >= 10.0 or not self._cached_def_traps:
            raw_spots: list[Point2] = []
            ground_grid = self.ai.mediator.get_ground_grid
            ready_ths = sorted(
                self.ai.townhalls.ready,
                key=lambda th: -cy_distance_to_squared(th.position, self.ai.start_location),
            )
            for th in ready_ths[:3]:
                choke_pt: Point2 | None = None
                try:
                    path = self.ai.mediator.find_raw_path(
                        start=th.position,
                        target=enemy_main,
                        grid=ground_grid,
                        sensitivity=4,
                    )
                    if path:
                        for wp in path:
                            d2 = cy_distance_to_squared(th.position, wp)
                            if 49.0 <= d2 <= 144.0:
                                choke_pt = Point2(wp)
                                break
                except Exception:
                    choke_pt = None
                if choke_pt is None:
                    choke_pt = Point2(cy_towards(th.position, enemy_main, 8.5))
                raw_spots.append(choke_pt)

            # Outer base mineral-line runby trap
            if ready_ths:
                outer = ready_ths[0]
                near_mins = [
                    m
                    for m in self.ai.mineral_field
                    if cy_distance_to_squared(m.position, outer.position) < 121.0
                ]
                if near_mins:
                    min_center = Point2(cy_center(near_mins))
                    mid_line = Point2(
                        (
                            (outer.position.x + min_center.x) * 0.5,
                            (outer.position.y + min_center.y) * 0.5,
                        )
                    )
                    raw_spots.append(Point2(cy_towards(mid_line, enemy_main, 2.5)))

            if hasattr(self.ai, "main_base_ramp"):
                raw_spots.append(self.ai.main_base_ramp.bottom_center)

            self._cached_def_traps = raw_spots
            self._cached_def_traps_t = now

        spots = list(self._cached_def_traps)
        if len(ranged_ground) >= 4:
            army_pos = Point2(cy_center(ranged_ground))
            spots.append(Point2(cy_towards(army_pos, enemy_main, 6.5)))

        valid_spots: list[Point2] = []
        for raw in spots:
            if valid := self._find_valid_trap_spot(raw, existing_traps, air_grid):
                if not any(cy_distance_to_squared(valid, v) < 49.0 for v in valid_spots):
                    valid_spots.append(valid)
        return valid_spots

    def _get_oracle_raid_targets(self) -> list[Point2]:
        """Returns prioritized enemy mineral-line raid targets (outermost expansions first,
        skipping bases with known static AA turrets/spores/cannons right on the mineral line)."""
        enemy_main = self.ai.enemy_start_locations[0]
        static_aa_types = {
            UnitTypeId.SPORECRAWLER,
            UnitTypeId.MISSILETURRET,
            UnitTypeId.PHOTONCANNON,
        }
        static_aa = [
            s for s in self.ai.enemy_structures if s.type_id in static_aa_types
        ]
        th_types = {
            UnitTypeId.HATCHERY,
            UnitTypeId.LAIR,
            UnitTypeId.HIVE,
            UnitTypeId.COMMANDCENTER,
            UnitTypeId.ORBITALCOMMAND,
            UnitTypeId.PLANETARYFORTRESS,
            UnitTypeId.NEXUS,
        }
        own_bases = [th.position for th in self.ai.townhalls] or [self.ai.start_location]

        enemy_ths = sorted(
            [s.position for s in self.ai.enemy_structures if s.type_id in th_types],
            key=lambda p: -cy_distance_to_squared(p, enemy_main),
        )
        # Early game (<6:00): nat & main are prime raid targets too; mid/late game: outer bases first!
        candidates: list[Point2] = list(enemy_ths)
        for pt in (
            self.ai.mediator.get_enemy_third,
            self.ai.mediator.get_enemy_nat,
            enemy_main,
        ):
            if pt and not any(cy_distance_to_squared(pt, c) < 64.0 for c in candidates):
                candidates.append(pt)
        # Add 2 nearest likely outer enemy expansions for active scouting
        for exp in sorted(
            self.ai.expansion_locations_list,
            key=lambda p: cy_distance_to_squared(p, enemy_main),
        )[:6]:
            if any(cy_distance_to_squared(exp, b) < 100.0 for b in own_bases):
                continue
            if any(cy_distance_to_squared(exp, c) < 64.0 for c in candidates):
                continue
            candidates.append(exp)

        safe_targets: list[Point2] = []
        for pos in candidates:
            # Skip bases fortified with static AA near the mineral line
            if any(cy_distance_to_squared(pos, aa.position) < 121.0 for aa in static_aa):
                continue
            safe_targets.append(pos)
        return safe_targets or candidates[:2]

    def _manage_oracles(
        self,
        oracles: list[Unit],
        ranged_ground: list[Unit],
        target: Point2,
    ) -> None:
        """5-Pillar Tactical Oracle Controller:
        0. NEVER cancel active BUILD_STASISTRAP channels!
        1. Shield Battery recharge loop (<45% shields -> recharge to >=88% at powered battery).
        2. Emergency Cloak/Burrow Revelation + Proactive Enemy Army Tagging (range 9, 15s vision!).
        3. Role Split:
           - Oracle #0 (Defensive Sentinel & Tagger): path-validated choke/runby Stasis Wards,
             army Revelation tagging, light runby Pulsar Beam defense (joins raids if traps set & full energy).
           - Oracle #1+ (Offensive Raider & Flank Scout): safe-flank outer mineral-line Drone/SCV/Probe
             Pulsar Beam raids + offensive mineral-line Stasis Wards + enemy rotation tagging."""
        if not oracles:
            return

        now = self.ai.time
        self._recent_revelations = [
            (ts, pt) for ts, pt in self._recent_revelations if now - ts < 3.5
        ]
        air_grid = self.ai.mediator.get_air_grid
        air_avoid = self.ai.mediator.get_air_avoidance_grid

        existing_traps = list(self.ai.units(UnitTypeId.ORACLESTASISTRAP)) + list(
            self.ai.structures(UnitTypeId.ORACLESTASISTRAP)
        )
        open_def_traps = self._compute_defensive_trap_spots(
            ranged_ground, existing_traps, air_grid
        )
        raid_targets = self._get_oracle_raid_targets()
        ready_bats = [
            s
            for s in self.ai.structures(UnitTypeId.SHIELDBATTERY).ready
            if s.is_powered and s.energy >= 10
        ]

        # Include live/remembered Lurkers + active `EffectId.LURKERMP` spines as Priority-1
        # Revelation targets (15s full detection from safe range 9 — un-snipeable by Hydras!)
        prio_stealth_pts: list[Point2] = [
            pt
            for pt in self._get_lurker_threat_positions()
            if not any(
                cy_distance_to_squared(pt, rp) < 36.0
                for _, rp in self._recent_revelations
            )
        ]
        for e in self.ai.enemy_units:
            if (
                not e.is_memory
                and not e.has_buff(BuffId.ORACLEREVELATION)
                and (
                    e.type_id == UnitTypeId.LURKERMPBURROWED
                    or (
                        not e.is_revealed
                        and e.type_id
                        in {
                            UnitTypeId.BANSHEE,
                            UnitTypeId.DARKTEMPLAR,
                            UnitTypeId.WIDOWMINEBURROWED,
                        }
                    )
                )
            ):
                prio_stealth_pts.append(e.position)
        other_stealth_pts: list[Point2] = [
            e.position
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_revealed
            and not e.has_buff(BuffId.ORACLEREVELATION)
            and (e.is_cloaked or e.is_burrowed)
        ]
        # Backup Oracle Revelation sweep on a blocked expansion if no Observer is nearby (<16 tiles):
        # MUST NOT be drowned out by `prio_stealth_pts` when Lurkers exist elsewhere on the map!
        exp_rev_needed = False
        exp_rev_pt: Point2 | None = None
        if (
            self._blocked_expand_pos is not None
            and self._blocked_expand_needs_obs
            and not any(
                cy_distance_to_squared(o.position, self._blocked_expand_pos) < 256.0
                for o in self.ai.mediator.get_own_army_dict[UnitTypeId.OBSERVER]
            )
            and not any(
                cy_distance_to_squared(rp, self._blocked_expand_pos) < 36.0
                for _, rp in self._recent_rev_clear
            )
        ):
            exp_rev_pt = self._blocked_expand_pos
            other_stealth_pts.append(exp_rev_pt)
            exp_rev_needed = True
            # If we have 2+ Oracles OR no home Lurker within 24 tiles, elevate to Priority-1 so
            # an Oracle actually flies over and drops a 15s Revelation on the burrowed Zergling!
            home_lurker_urgent = any(
                any(
                    cy_distance_to_squared(pt, th.position) < 576.0
                    for th in self.ai.townhalls
                )
                for pt in prio_stealth_pts
            )
            if len(oracles) >= 2 or not home_lurker_urgent:
                prio_stealth_pts.append(exp_rev_pt)
        cloaked_or_burrowed_pts: list[Point2] = prio_stealth_pts or other_stealth_pts

        # Untagged enemy combat units for proactive Revelation army tagging
        untagged_combat = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_snapshot
            and not e.is_structure
            and e.type_id not in COMMON_UNIT_IGNORE_TYPES
            and e.type_id not in WORKER_TYPES
            and e.type_id
            not in {
                UnitTypeId.OVERLORD,
                UnitTypeId.OVERSEER,
                UnitTypeId.OVERLORDTRANSPORT,
            }
            and not e.has_buff(BuffId.ORACLEREVELATION)
        ]

        static_aa_types = {
            UnitTypeId.SPORECRAWLER,
            UnitTypeId.MISSILETURRET,
            UnitTypeId.PHOTONCANNON,
        }
        detector_types = {
            UnitTypeId.SPORECRAWLER,
            UnitTypeId.MISSILETURRET,
            UnitTypeId.PHOTONCANNON,
            UnitTypeId.OVERSEER,
            UnitTypeId.OBSERVER,
            UnitTypeId.RAVEN,
        }

        army_anchor = (
            Point2(cy_center(ranged_ground))
            if ranged_ground
            else self._warp_target
        )

        for idx, ora in enumerate(oracles):
            # 0. CRITICAL: Never interrupt an Oracle currently placing a Stasis Ward!
            if ora.is_using_ability(AbilityId.BUILD_STASISTRAP):
                continue

            beam_active = ora.has_buff(BuffId.ORACLEWEAPON)
            near_aa_units = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory
                and not e.is_snapshot
                and e.can_attack_air
                and cy_distance_to_squared(ora.position, e.position) < 100.0
            ]
            near_static_aa = [
                s
                for s in self.ai.enemy_structures
                if s.type_id in static_aa_types
                and cy_distance_to_squared(ora.position, s.position) < 90.25
            ]
            aa_danger = len(near_aa_units) + len(near_static_aa) * 2

            near_workers = [
                e
                for e in self.ai.enemy_units
                if e.type_id in WORKER_TYPES
                and not e.is_memory
                and not e.is_snapshot
                and (not e.is_burrowed or e.is_revealed)
                and cy_distance_to_squared(ora.position, e.position) < 72.25
            ]
            near_ground_enemies = [
                e
                for e in self.ai.enemy_units
                if not e.is_flying
                and not e.is_memory
                and not e.is_snapshot
                and not e.is_structure
                and (not e.is_cloaked or e.is_revealed)
                and (not e.is_burrowed or e.is_revealed)
                and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                and cy_distance_to_squared(ora.position, e.position) < 49.0
            ]

            # 1. Shield Battery Recharge Loop & Emergency Evacuation
            if ora.shield_percentage < 0.45:
                self._oracle_recharging.add(ora.tag)
            elif ora.shield_percentage >= 0.88:
                self._oracle_recharging.discard(ora.tag)

            if beam_active and (
                (not near_ground_enemies and not near_workers)
                or ora.energy < 15
                or aa_danger >= 2
                or ora.shield_percentage < 0.45
            ):
                ora(AbilityId.BEHAVIOR_PULSARBEAMOFF)
                continue

            # 1b. Snap-cast Revelation from safe range 9 on unrevealed Lurkers/DTs/Banshees BEFORE
            #     evacuating so Hydras guarding Lurkers never stop an Oracle from revealing them!
            if (
                ora.energy >= 25
                and ora.shield_percentage >= 0.40
                and cloaked_or_burrowed_pts
            ):
                closest_cloak_pt = cy_closest_to(ora.position, cloaked_or_burrowed_pts)
                if cy_distance_to_squared(ora.position, closest_cloak_pt) <= 90.25:
                    ora(
                        AbilityId.ORACLEREVELATION_ORACLEREVELATION,
                        closest_cloak_pt,
                    )
                    self._recent_revelations.append((now, closest_cloak_pt))
                    self._recent_rev_clear.append((now, closest_cloak_pt))
                    continue

            if ora.tag in self._oracle_recharging or aa_danger >= 2:
                m = CombatManeuver()
                m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
                m.add(KeepUnitSafe(unit=ora, grid=air_grid))
                if ready_bats:
                    bat = cy_closest_to(ora.position, ready_bats)
                    m.add(
                        PathUnitToTarget(
                            unit=ora,
                            grid=air_grid,
                            target=bat.position,
                            success_at_distance=3.5,
                            sense_danger=True,
                        )
                    )
                else:
                    m.add(
                        PathUnitToTarget(
                            unit=ora,
                            grid=air_grid,
                            target=self._macro_location,
                            success_at_distance=5.0,
                            sense_danger=True,
                        )
                    )
                self.ai.register_behavior(m)
                continue

            # 2A. Emergency Revelation on nearby cloaked/burrowed threats (34-tile reach for Lurkers!)
            if ora.energy >= 25 and cloaked_or_burrowed_pts:
                closest_cloak_pt = cy_closest_to(ora.position, cloaked_or_burrowed_pts)
                d2 = cy_distance_to_squared(ora.position, closest_cloak_pt)
                if d2 <= 81.0:
                    ora(
                        AbilityId.ORACLEREVELATION_ORACLEREVELATION,
                        closest_cloak_pt,
                    )
                    self._recent_revelations.append((now, closest_cloak_pt))
                    self._recent_rev_clear.append((now, closest_cloak_pt))
                    continue
                chase_d2 = 1156.0 if (prio_stealth_pts or exp_rev_needed) else 256.0
                if d2 <= chase_d2 and aa_danger <= 1:
                    m = CombatManeuver()
                    m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
                    m.add(
                        PathUnitToTarget(
                            unit=ora,
                            grid=air_grid,
                            target=closest_cloak_pt,
                            success_at_distance=7.5,
                            sense_danger=True,
                        )
                    )
                    self.ai.register_behavior(m)
                    continue

            # 2B. Strategic Enemy Army Tagging (Revelation at safe range 9 -> 15s full vision!)
            if ora.energy >= 25 and not beam_active and len(untagged_combat) >= 3:
                nearby_untagged = [
                    e
                    for e in untagged_combat
                    if cy_distance_to_squared(ora.position, e.position) <= 324.0
                ]
                if len(nearby_untagged) >= 3:
                    best_tag_pt: Point2 | None = None
                    best_tag_cnt = 0
                    for cand in nearby_untagged:
                        if any(
                            cy_distance_to_squared(cand.position, rp) < 42.25
                            for _, rp in self._recent_revelations
                        ):
                            continue
                        cnt = sum(
                            1
                            for o in nearby_untagged
                            if cy_distance_to_squared(cand.position, o.position) <= 36.0
                        )
                        if cnt > best_tag_cnt:
                            best_tag_cnt = cnt
                            best_tag_pt = cand.position
                    if best_tag_pt is not None and best_tag_cnt >= 3:
                        d2_tag = cy_distance_to_squared(ora.position, best_tag_pt)
                        if d2_tag <= 81.0:
                            ora(AbilityId.ORACLEREVELATION_ORACLEREVELATION, best_tag_pt)
                            self._recent_revelations.append((now, best_tag_pt))
                            continue
                        if d2_tag <= 289.0 and ora.shield_percentage >= 0.60 and aa_danger == 0:
                            m = CombatManeuver()
                            m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
                            m.add(
                                PathUnitToTarget(
                                    unit=ora,
                                    grid=air_grid,
                                    target=best_tag_pt,
                                    success_at_distance=8.0,
                                    sense_danger=True,
                                )
                            )
                            self.ai.register_behavior(m)
                            continue

            # Determine tactical role:
            # Stop solo mineral-line raids once enemy has heavy mass AA (8+ Hydras, 6+ Vikings,
            # or 18+ Marines) so Oracles never feed 10 times into 313 Hydralisks — instead keep
            # all Oracles alive doing Safe Range-9 Army Tagging & Choke Stasis Wards!
            en_aa_heavy = False
            try:
                en_dict = self.ai.mediator.get_enemy_army_dict
                en_aa_heavy = (
                    len(en_dict[UnitTypeId.HYDRALISK]) >= 8
                    or len(en_dict[UnitTypeId.VIKINGFIGHTER]) >= 6
                    or len(en_dict[UnitTypeId.MARINE]) >= 18
                    or len(en_dict[UnitTypeId.CORRUPTOR]) >= 6
                    or len(en_dict[UnitTypeId.MUTALISK]) >= 6
                )
            except Exception:
                pass
            if not en_aa_heavy:
                en_aa_heavy = (
                    sum(1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.HYDRALISK) >= 6
                    or sum(1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.VIKINGFIGHTER) >= 5
                    or sum(1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.MARINE) >= 16
                )

            # Oracle #0 = Defensive Sentinel (unless all defensive traps are set, no home threat, & high energy)
            # Oracle #1+ = Offensive Worker-Line Raider & Flank Scout (while enemy AA is light)
            is_raider = (not en_aa_heavy) and (
                (idx >= 1)
                or (
                    not open_def_traps
                    and not self._under_early_pressure
                    and ora.energy >= 65
                    and ora.shield_percentage >= 0.85
                )
            )

            # 3. Offensive Raider Role: Drone/SCV/Probe Pulsar Beam Raids + Offensive Mineral-Line Stasis Wards!
            if is_raider and raid_targets:
                # Active worker massacre if workers are right here and AA is light!
                if near_workers and aa_danger <= 1 and (beam_active or ora.energy >= 40):
                    if not beam_active:
                        ora(AbilityId.BEHAVIOR_PULSARBEAMON)
                        continue
                    pick_w = min(near_workers, key=lambda w: w.health + w.shield)
                    ora.attack(pick_w)
                    continue

                # Pick/rotate raid destination
                r_idx = self._oracle_raid_idx.get(ora.tag, idx) % len(raid_targets)
                raid_pos = raid_targets[r_idx]
                dist_to_raid_sq = cy_distance_to_squared(ora.position, raid_pos)

                if dist_to_raid_sq <= 100.0:
                    # Arrived at enemy expansion! Drop offensive mineral-line Stasis Trap if no detector & >=50e
                    near_detectors = any(
                        u.type_id in detector_types
                        and cy_distance_to_squared(u.position, raid_pos) < 121.0
                        for u in list(self.ai.enemy_units) + list(self.ai.enemy_structures)
                    )
                    if (
                        ora.energy >= 50
                        and not beam_active
                        and not near_detectors
                        and aa_danger <= 1
                        and now >= self._stasis_cd_until.get(ora.tag, 0.0)
                    ):
                        near_mins = [
                            m
                            for m in self.ai.mineral_field
                            if cy_distance_to_squared(m.position, raid_pos) < 121.0
                        ]
                        trap_center = (
                            Point2(
                                (
                                    (raid_pos.x + cy_center(near_mins)[0]) * 0.5,
                                    (raid_pos.y + cy_center(near_mins)[1]) * 0.5,
                                )
                            )
                            if near_mins
                            else raid_pos
                        )
                        valid_off_trap = self._find_valid_trap_spot(
                            trap_center, existing_traps, air_grid
                        )
                        if valid_off_trap is not None:
                            if cy_distance_to_squared(ora.position, valid_off_trap) <= 16.0:
                                ora(AbilityId.BUILD_STASISTRAP, valid_off_trap)
                                self._stasis_cd_until[ora.tag] = now + 5.0
                                self._oracle_raid_idx[ora.tag] = (r_idx + 1) % len(raid_targets)
                                continue
                            m = CombatManeuver()
                            m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
                            m.add(
                                PathUnitToTarget(
                                    unit=ora,
                                    grid=air_grid,
                                    target=valid_off_trap,
                                    success_at_distance=3.0,
                                    sense_danger=True,
                                )
                            )
                            self.ai.register_behavior(m)
                            continue
                    # Nothing raidable here -> rotate to next outer expansion!
                    self._oracle_raid_idx[ora.tag] = (r_idx + 1) % len(raid_targets)
                    raid_pos = raid_targets[self._oracle_raid_idx[ora.tag]]

                m = CombatManeuver()
                m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
                if ora.shield_percentage < 0.65:
                    m.add(KeepUnitSafe(unit=ora, grid=air_grid))
                m.add(
                    PathUnitToTarget(
                        unit=ora,
                        grid=air_grid,
                        target=raid_pos,
                        success_at_distance=4.0,
                        sense_danger=True,
                    )
                )
                self.ai.register_behavior(m)
                continue

            # 4. Defensive Sentinel Role: Path-Validated Choke & Runby Stasis Wards
            if (
                ora.energy >= 50
                and not beam_active
                and open_def_traps
                and aa_danger <= 1
                and now >= self._stasis_cd_until.get(ora.tag, 0.0)
            ):
                spot = open_def_traps[idx % len(open_def_traps)]
                if cy_distance_to_squared(ora.position, spot) <= 16.0:
                    ora(AbilityId.BUILD_STASISTRAP, spot)
                    self._stasis_cd_until[ora.tag] = now + 5.0
                    continue
                m = CombatManeuver()
                m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
                if ora.shield_percentage < 0.55:
                    m.add(KeepUnitSafe(unit=ora, grid=air_grid))
                m.add(
                    PathUnitToTarget(
                        unit=ora,
                        grid=air_grid,
                        target=spot,
                        success_at_distance=3.0,
                        sense_danger=True,
                    )
                )
                self.ai.register_behavior(m)
                continue

            # 5. Defensive Pulsar Beam: melt light runbys (Zerglings/Zealots/Marines/Workers)
            if (
                near_ground_enemies
                and aa_danger <= 1
                and ora.shield_percentage >= 0.50
                and (beam_active or ora.energy >= 50)
            ):
                light_targets = [e for e in near_ground_enemies if e.is_light]
                if light_targets or beam_active:
                    if not beam_active:
                        ora(AbilityId.BEHAVIOR_PULSARBEAMON)
                        continue
                    pick = min(
                        light_targets or near_ground_enemies,
                        key=lambda e: e.health + e.shield,
                    )
                    ora.attack(pick)
                    continue

            # 6. Otherwise stay safely anchored behind army / natural Shield Batteries
            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
            m.add(KeepUnitSafe(unit=ora, grid=air_grid))
            m.add(
                PathUnitToTarget(
                    unit=ora,
                    grid=air_grid,
                    target=army_anchor,
                    success_at_distance=4.0,
                    sense_danger=True,
                )
            )
            self.ai.register_behavior(m)

    def _manage_high_templars(
        self,
        hts: list[Unit],
        ranged_ground: list[Unit],
        target: Point2,
    ) -> None:
        """Psionic Storm tactical controller for charged High Templars:
        - Casts Storm on the densest cluster of >=2 non-stormed enemy combat units within range 10.5.
        - Avoids double-storming the same area within 3.2 seconds.
        - Keeps casters safely tucked ~3.5 tiles behind our ranged core."""
        if not hts:
            return
        now = self.ai.time
        self._recent_storms = [
            (ts, pt) for ts, pt in self._recent_storms if now - ts < 3.2
        ]
        storm_ready = UpgradeId.PSISTORMTECH in self.ai.state.upgrades
        ground_grid = self.ai.mediator.get_ground_grid
        avoid_grid = self.ai.mediator.get_ground_avoidance_grid

        # Include unrevealed burrowed Lurkers (Psi Storm deals 80 spell damage even without detection!)
        lurker_storm_types = {UnitTypeId.LURKERMPBURROWED, UnitTypeId.LURKERMP}
        storm_targets = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_snapshot
            and not e.is_structure
            and e.type_id not in COMMON_UNIT_IGNORE_TYPES
            and e.type_id not in WORKER_TYPES
            and not e.has_buff(BuffId.PSISTORM)
            and (
                e.type_id in lurker_storm_types
                or (
                    (not e.is_cloaked or e.is_revealed)
                    and (not e.is_burrowed or e.is_revealed)
                )
            )
        ]

        if ranged_ground:
            army_center = Point2(cy_center(ranged_ground))
            safe_anchor = Point2(cy_towards(army_center, self.ai.start_location, 3.5))
        elif carriers := self.ai.mediator.get_own_army_dict[UnitTypeId.CARRIER]:
            army_center = Point2(cy_center(carriers))
            safe_anchor = Point2(cy_towards(army_center, self.ai.start_location, 3.5))
        else:
            safe_anchor = self._macro_location

        # High-value enemy spellcasters for instant Feedback (range 10, 50 energy):
        # shuts down Zerg Vipers/Infestors before Abduct/PBomb/Fungal and Terran Ghosts/Medivacs/Ravens!
        feedback_priority = {
            UnitTypeId.VIPER: 4,
            UnitTypeId.GHOST: 4,
            UnitTypeId.INFESTOR: 3,
            UnitTypeId.RAVEN: 3,
            UnitTypeId.HIGHTEMPLAR: 3,
            UnitTypeId.MEDIVAC: 2,
            UnitTypeId.ORACLE: 2,
        }
        feedback_targets = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and not e.is_snapshot
            and (not e.is_cloaked or e.is_revealed)
            and (not e.is_burrowed or e.is_revealed)
            and e.type_id in feedback_priority
            and e.energy >= (75.0 if e.type_id == UnitTypeId.MEDIVAC else 50.0)
        ]
        feedback_used_tags: set[int] = set()

        for ht in hts:
            cast_done = False
            # 1. Priority Feedback on charged Vipers / Ghosts / Infestors / Ravens / Medivacs
            if ht.energy >= 50 and feedback_targets:
                fb_cands = [
                    e
                    for e in feedback_targets
                    if e.tag not in feedback_used_tags
                    and cy_distance_to_squared(ht.position, e.position) <= 104.0
                ]
                if fb_cands:
                    best_fb = max(
                        fb_cands,
                        key=lambda e: (feedback_priority[e.type_id], float(e.energy)),
                    )
                    ht(AbilityId.FEEDBACK_FEEDBACK, best_fb)
                    feedback_used_tags.add(best_fb.tag)
                    cast_done = True
            if cast_done:
                continue
            # 2. Psionic Storm on densest enemy combat cluster
            if storm_ready and ht.energy >= 75 and storm_targets:
                in_cast_range = [
                    e
                    for e in storm_targets
                    if cy_distance_to_squared(ht.position, e.position) <= 110.25
                ]
                if in_cast_range:
                    best_spot: Point2 | None = None
                    best_score = 0
                    for cand in in_cast_range:
                        if any(
                            cy_distance_to_squared(cand.position, sp) < 9.0
                            for _, sp in self._recent_storms
                        ):
                            continue
                        score = sum(
                            2 if o.type_id in lurker_storm_types else 1
                            for o in in_cast_range
                            if cy_distance_to_squared(cand.position, o.position) <= 6.25
                        )
                        if score > best_score:
                            best_score = score
                            best_spot = cand.position
                    if best_spot is not None and best_score >= 2:
                        ht(AbilityId.PSISTORM_PSISTORM, best_spot)
                        self._recent_storms.append((now, best_spot))
                        cast_done = True
            if cast_done:
                continue

            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=ht, grid=avoid_grid))
            if not self.ai.mediator.is_position_safe(grid=ground_grid, position=ht.position):
                m.add(KeepUnitSafe(unit=ht, grid=ground_grid))
            m.add(
                PathUnitToTarget(
                    unit=ht,
                    grid=ground_grid,
                    target=safe_anchor,
                    success_at_distance=2.5,
                    sense_danger=True,
                )
            )
            self.ai.register_behavior(m)

    def _manage_hallucination_scouts(self, sentries: list[Unit]) -> None:
        """Proactive Sentry Hallucinated Phoenix scouting (4:05+, every 65s):
        Flies free over Spore Crawlers/Queens straight into the enemy main, natural, and 3rd
        to spot Spire, LurkerDen, FusionCore, DarkShrine, and FleetBeacon ~90s early!"""
        halluc_phx = [
            u
            for u in self.ai.units(UnitTypeId.PHOENIX)
            if u.is_hallucination
        ]
        enemy_main = self.ai.enemy_start_locations[0]
        waypoints: list[Point2] = [enemy_main]
        for pt in (
            self.ai.mediator.get_enemy_nat,
            self.ai.mediator.get_enemy_third,
        ):
            if pt is not None:
                waypoints.append(pt)
        if halluc_phx:
            air_grid = self.ai.mediator.get_air_grid
            tgt = waypoints[self._halluc_scout_idx % len(waypoints)]
            for hp in halluc_phx:
                if cy_distance_to_squared(hp.position, tgt) < 64.0:
                    self._halluc_scout_idx += 1
                    tgt = waypoints[self._halluc_scout_idx % len(waypoints)]
                m = CombatManeuver()
                m.add(
                    PathUnitToTarget(
                        unit=hp,
                        grid=air_grid,
                        target=tgt,
                        success_at_distance=4.0,
                        sense_danger=False,
                    )
                )
                self.ai.register_behavior(m)
            return

        scout_cd = 55.0 if self.ai.enemy_race == Race.Zerg else 65.0
        if self.ai.time < 245.0 or (self.ai.time - self._last_halluc_scout_t) < scout_cd:
            return
        for sen in sentries:
            if sen.energy < 75:
                continue
            # Keep 75 energy for Guardian Shield if actively fighting right now
            in_fight = any(
                not e.is_memory
                and e.type_id not in WORKER_TYPES
                and cy_distance_to_squared(sen.position, e.position) < 144.0
                for e in self.ai.enemy_units
            )
            if in_fight and sen.energy < 110:
                continue
            sen(AbilityId.HALLUCINATION_PHOENIX)
            self._last_halluc_scout_t = self.ai.time
            self._halluc_scout_idx = 0
            break
