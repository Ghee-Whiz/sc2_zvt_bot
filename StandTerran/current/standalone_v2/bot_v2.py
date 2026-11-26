"""
standalone_v2/bot_v2.py
Standalone v2 reactive StarCraft II bot.

Wraps the read-only race sub-bots (`bot/really`, `bot/why`, `bot/what`) via a
dynamic MRO subclass (`StandaloneV2Mixin` + `SubBotClass`) and mounts
`standalone_v2/helpers_v2.py` into `sys.modules["bot.iwsp_helpers"]` ONLY
within this standalone process — leaving all prior bot files untouched.
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path
from typing import Any, Optional

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "bot").is_dir() else _HERE.parent
for _p in (
    REPO_ROOT / "ares-sc2" / "src" / "ares",
    REPO_ROOT / "ares-sc2" / "src",
    REPO_ROOT / "ares-sc2",
    REPO_ROOT,
):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.insert(0, _ps)

import ares
import ares.consts as _ares_consts
from ares import AresBot

# Alias `src.ares` -> `ares` so legacy `from src.ares.consts import ...` in sub-bots
# works even when `ares` is packaged at top-level `/bot/ares` in a ladder zip.
if "src" not in sys.modules:
    _src_mod = types.ModuleType("src")
    _src_mod.__path__ = [str(REPO_ROOT)]
    _src_mod.ares = ares  # type: ignore[attr-defined]
    sys.modules["src"] = _src_mod
sys.modules.setdefault("src.ares", ares)
sys.modules.setdefault("src.ares.consts", _ares_consts)
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    AMove,
    KeepUnitSafe,
    PathUnitToTarget,
    ShootTargetInRange,
)
from ares.behaviors.macro import (
    BuildStructure,
    BuildWorkers,
    ExpansionController,
    GasBuildingController,
    MacroPlan,
    SpawnController,
    UpgradeController,
)
from ares.consts import WORKER_TYPES, UnitRole
from cython_extensions import cy_center, cy_closest_to, cy_distance_to_squared
from loguru import logger
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from standalone_v2 import helpers_v2
from standalone_v2.helpers_v2 import (
    GROUND_ONLY_OPENINGS,
    TOWNHALL_STRUCTURES,
    EnemyCompState,
    adapt_army_composition,
    analyze_enemy_composition,
    ensure_iwsp_telemetry,
    iwsp_pick_target,
    iwsp_shoot_in_range,
)
from standalone_v2.policy_v2 import IWSPPolicyV2

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "bot").is_dir() else _HERE.parent

RACE_TO_BOT_NAME = {
    Race.Protoss: "really",
    Race.Terran: "why",
    Race.Zerg: "what",
}

WORKER_RUSH_OPENINGS = {
    "ProbeRush",
    "ProbeRushFast",
    "WorkerRush",
    "WorkerRushFast",
    "DroneRush",
    "DroneRushFast",
    "DroneRushVariation",
    "LingDroneRush",
}

# Openings with tightly tuned internal macro & transition loops (OneBaseMuta -> Ultras
# at 46 supply; ProxyDarkShrine -> OneBaseTempest at 5:00; MacroLingHydra 3-hatch macro;
# MacroProtoss Deimos/negativeZero macro engine) where external worker/gas/expand
# overrides steal larvae/gas or block placement.
SELF_MANAGED_MACRO_OPENINGS = {
    "OneBaseMuta",
    "ProxyDarkShrine",
    "OneBaseTempest",
    "MacroLingHydra",
    "MacroProtoss",
    "GlaiveAdeptAllIn",
    "ProxyRoboImmortal",
    "ProxyDoubleOracle",
    "BanelingBust",
    "RavagerRush",
    "TwelvePool",
}

RUNBY_UNIT_TYPES: dict[Race, set[UnitTypeId]] = {
    Race.Zerg: {UnitTypeId.ZERGLING},
    Race.Protoss: {UnitTypeId.ZEALOT, UnitTypeId.ADEPT, UnitTypeId.DARKTEMPLAR},
    Race.Terran: {UnitTypeId.HELLION, UnitTypeId.REAPER},
}


class StandaloneV2Mixin:
    """Reactive macro/composition/scouting/upgrade mixin layered cleanly above sub-bots."""

    __slots__ = ()

    async def chat_send(self, message: str, team_only: bool = False) -> None:
        """Suppress build/debug `Tag:` chat messages in live games."""
        if str(message).lstrip().startswith("Tag:"):
            return
        await super().chat_send(message, team_only=team_only)

    def register_behavior(self, behavior: Any) -> None:
        enemy_state: Optional[EnemyCompState] = getattr(self, "_v2_enemy_state", None)
        if isinstance(behavior, MacroPlan):
            for sub in behavior.macros:
                self._v2_intercept_macro_item(sub, enemy_state)
        else:
            self._v2_intercept_macro_item(behavior, enemy_state)
        super().register_behavior(behavior)

    def _v2_intercept_macro_item(
        self, item: Any, enemy_state: Optional[EnemyCompState]
    ) -> None:
        chosen = getattr(
            getattr(self, "build_order_runner", None), "chosen_opening", ""
        )
        if chosen in SELF_MANAGED_MACRO_OPENINGS:
            return
        if isinstance(item, SpawnController) and enemy_state is not None:
            adapted = adapt_army_composition(self, item.army_composition_dict, enemy_state)
            if adapted is not item.army_composition_dict:
                item.army_composition_dict = adapted
        elif isinstance(item, BuildWorkers):
            # Atlas-style economic scaling: lift caps cleanly across 2-8 bases
            if self.townhalls.amount >= 2:
                desired_workers = min(78, self.townhalls.amount * 20)
                if item.to_count < desired_workers:
                    item.to_count = desired_workers

    async def on_step(self, iteration: int) -> None:
        # Refresh scouted enemy composition BEFORE sub-bot registers SpawnControllers
        self._v2_enemy_state = analyze_enemy_composition(self)

        chosen_pre = getattr(
            getattr(self, "build_order_runner", None), "chosen_opening", ""
        )
        # Prevent sub-bots from panicking into irreversible all-in WorkerRush/DroneRush/ProbeRush;
        # we instead handle early worker/ling rushes with composed local defense below.
        if chosen_pre and chosen_pre not in WORKER_RUSH_OPENINGS:
            self._switched_due_to_worker_rush = True

        await super().on_step(iteration)

        if self.supply_used < 1:
            return

        chosen = getattr(
            getattr(self, "build_order_runner", None), "chosen_opening", ""
        )
        if chosen in WORKER_RUSH_OPENINGS:
            return

        # 0. Composed anti-cheese local worker defense (hold worker/proxy rushes, resume macro)
        self._v2_composed_rush_defense()

        # 1. Early worker scout (~42s-110s) + periodic mid-game re-scout (3:15+, every 85s)
        self._v2_early_scout()
        self._v2_midgame_rescout(chosen)

        # 2. Mid-game anti-air pivot if a ground-only opening runs into enemy combat air
        await self._v2_check_aa_pivot(chosen)

        # 3. Proactive detection & per-base static anti-air (Turrets, Spores, Cannons, Queens)
        self._v2_reactive_aa_and_detection()

        # 4. Expand behind pressure + matchup-aware upgrade timing macro + Protoss chrono
        self._v2_expand_and_upgrades()
        self._v2_protoss_chrono(chosen)

        # 5. Cross-race multi-prong runby harass squad targeting exposed enemy expansions
        self._v2_multiprong_runby(chosen)

    def _v2_composed_rush_defense(self) -> None:
        """Atlas-style composed local defense against early worker/ling/proxy rushes.
        Pulls only enough workers locally to repel attackers, saves low-HP workers,
        and immediately resumes mining & macro once clear (instead of panicking into
        an irreversible WorkerRush/DroneRush/ProbeRush all-in)."""
        defenders = self.mediator.get_units_from_role(role=UnitRole.BASE_DEFENDER)
        if not self.townhalls or self.time > 240.0:
            if defenders:
                for w in defenders:
                    self.mediator.assign_role(tag=w.tag, role=UnitRole.GATHERING)
            self._v2_under_rush_defense = False
            return

        # Find enemy ground threats attacking near our townhalls.
        # Only pull workers against enemy workers or early melee rushes (Zerglings/Zealots).
        # NEVER suicide Probes/SCVs/Drones into armored/ranged rushes (Roaches, Ravagers,
        # Banelings, Hellions, Marauders, Stalkers, Marines) — keep mining for combat units!
        all_near_ground = [
            u
            for u in self.enemy_units
            if not u.is_flying
            and not u.is_memory
            and (u.can_attack_ground or u.type_id in WORKER_TYPES)
            and any(
                cy_distance_to_squared(u.position, th.position) < 256.0
                for th in self.townhalls
            )
        ]
        no_worker_pull_types = {
            UnitTypeId.ROACH,
            UnitTypeId.RAVAGER,
            UnitTypeId.BANELING,
            UnitTypeId.HELLION,
            UnitTypeId.HELLIONTANK,
            UnitTypeId.MARAUDER,
            UnitTypeId.MARINE,
            UnitTypeId.STALKER,
            UnitTypeId.ADEPT,
            UnitTypeId.IMMORTAL,
            UnitTypeId.SIEGETANK,
            UnitTypeId.SIEGETANKSIEGED,
            UnitTypeId.CYCLONE,
        }
        has_anti_worker_army = any(
            u.type_id in no_worker_pull_types for u in all_near_ground
        ) or any(
            s.type_id == UnitTypeId.BUNKER
            and any(
                cy_distance_to_squared(s.position, th.position) < 484.0
                for th in self.townhalls
            )
            for s in self.enemy_structures
        ) or any(
            u.type_id in no_worker_pull_types
            and not u.is_memory
            and any(
                cy_distance_to_squared(u.position, th.position) < 484.0
                for th in self.townhalls
            )
            for u in self.enemy_units
        )
        worker_pull_targets = WORKER_TYPES | {UnitTypeId.ZERGLING, UnitTypeId.ZEALOT}
        threats = (
            []
            if has_anti_worker_army
            else [u for u in all_near_ground if u.type_id in worker_pull_targets]
        )

        # Count our own non-worker combat units
        own_combat_cnt = sum(
            1
            for u in self.units
            if u.type_id not in WORKER_TYPES
            and u.type_id != UnitTypeId.OVERLORD
            and u.can_attack_ground
        )

        # Only trigger worker defense when facing real early aggression (3+ enemy units
        # or worker rush) and we don't yet have enough combat units to clean it up.
        enemy_worker_rushed = bool(getattr(self.mediator, "get_enemy_worker_rushed", False))
        need_worker_defense = bool(
            (len(threats) >= 3 or (enemy_worker_rushed and len(threats) >= 1))
            and own_combat_cnt < max(4, len(threats))
        )

        if not need_worker_defense:
            if defenders:
                for w in defenders:
                    self.mediator.assign_role(tag=w.tag, role=UnitRole.GATHERING)
            self._v2_under_rush_defense = False
            return

        if not getattr(self, "_v2_under_rush_defense", False):
            self._v2_under_rush_defense = True
            ensure_iwsp_telemetry(self)["rush_defenses"] += 1

        # Peel hurt defending workers back to minerals so we win worker trades cleanly.
        # Probes have 20 shields + 20 HP: once shields break, peel at <75% HP (<15 HP)
        # so 12-Pool Zerglings don't 2-shot them before they disengage!
        for w in list(defenders):
            peel_hp = 0.75 if w.type_id == UnitTypeId.PROBE else 0.35
            if w.health_percentage < peel_hp:
                self.mediator.assign_role(tag=w.tag, role=UnitRole.GATHERING)

        defenders = self.mediator.get_units_from_role(role=UnitRole.BASE_DEFENDER)
        desired_defenders = min(
            len(threats) + 2, max(0, self.workers.amount - 4)
        )
        if len(defenders) < desired_defenders:
            gathering = [
                w
                for w in self.mediator.get_units_from_role(role=UnitRole.GATHERING)
                if w.health_percentage >= 0.60
            ]
            if gathering:
                ref_pos = threats[0].position
                gathering.sort(
                    key=lambda w: cy_distance_to_squared(w.position, ref_pos)
                )
                for w in gathering[: desired_defenders - len(defenders)]:
                    self.mediator.assign_role(tag=w.tag, role=UnitRole.BASE_DEFENDER)
            defenders = self.mediator.get_units_from_role(role=UnitRole.BASE_DEFENDER)

        for w in defenders:
            target = cy_closest_to(w.position, threats)
            w.attack(target)

    def _v2_early_scout(self) -> None:
        if getattr(self, "_v2_scout_done", False):
            return
        if self.time < 42.0:
            return

        scout_tag: int = getattr(self, "_v2_scout_tag", 0)
        scout = self.workers.find_by_tag(scout_tag) if scout_tag else None

        # Finish scouting once we see air/cloak tech, an enemy expansion, or after 110s
        enemy_state: EnemyCompState = self._v2_enemy_state
        if (
            self.time > 110.0
            or enemy_state.air_tech_spotted
            or enemy_state.cloak_threat_spotted
            or (scout is not None and scout.health_percentage < 0.45)
        ):
            if scout is not None:
                self.mediator.assign_role(tag=scout.tag, role=UnitRole.GATHERING)
            self._v2_scout_done = True
            return

        if scout is None:
            if self.workers.amount < 15:
                return
            gathering = self.mediator.get_units_from_role(role=UnitRole.GATHERING)
            if not gathering:
                return
            scout = gathering.closest_to(self.enemy_start_locations[0])
            self._v2_scout_tag = scout.tag
            self.mediator.assign_role(tag=scout.tag, role=UnitRole.SCOUTING)

        # Patrol between enemy natural and enemy main
        if not getattr(self, "_v2_scout_reached_nat", False):
            target = getattr(self.mediator, "get_enemy_nat", self.enemy_start_locations[0])
            if scout.distance_to(target) < 5.0:
                self._v2_scout_reached_nat = True
            else:
                scout.move(target)
        else:
            target = self.enemy_start_locations[0]
            if scout.distance_to(target) < 6.0:
                self.mediator.assign_role(tag=scout.tag, role=UnitRole.GATHERING)
                self._v2_scout_done = True
            else:
                scout.move(target)

    def _v2_midgame_rescout(self, chosen: str) -> None:
        """Atlas-inspired periodic mid-game re-scouting (starting at 3:15, every 75s)
        cycling between enemy main (tech switches: Starport/Stargate/FusionCore/FleetBeacon/
        DarkShrine/Spire) and enemy natural/3rd/4th expansions (for expansion tracking & runbys)."""
        if chosen in SELF_MANAGED_MACRO_OPENINGS or self.time < 195.0:
            return
        last_rescout = float(getattr(self, "_v2_last_rescout_time", 0.0))
        scout_tag = int(getattr(self, "_v2_rescout_tag", 0))
        active_scout = self.units.find_by_tag(scout_tag) if scout_tag else None

        enemy_main = self.enemy_start_locations[0]
        exp_cands = sorted(
            self.expansion_locations_list,
            key=lambda p: cy_distance_to_squared(p, enemy_main),
        )[:4]
        rescout_targets = [enemy_main] + [
            p for p in exp_cands if cy_distance_to_squared(p, enemy_main) > 100.0
        ][:3]
        target_idx = int(getattr(self, "_v2_rescout_idx", 0)) % max(
            1, len(rescout_targets)
        )
        rescout_target = rescout_targets[target_idx]

        # Also route any spawned Changelings / Hallucinated Phoenixes automatically
        free_scouts = [
            u
            for u in self.units
            if (u.type_id == UnitTypeId.PHOENIX and u.is_hallucination)
            or u.type_id
            in {
                UnitTypeId.CHANGELING,
                UnitTypeId.CHANGELINGMARINE,
                UnitTypeId.CHANGELINGMARINESHIELD,
                UnitTypeId.CHANGELINGZEALOT,
                UnitTypeId.CHANGELINGZERGLING,
                UnitTypeId.CHANGELINGZERGLINGWINGS,
            }
        ]
        for fs in free_scouts:
            grid = self.mediator.get_air_grid if fs.is_flying else self.mediator.get_ground_grid
            self.register_behavior(
                PathUnitToTarget(fs, grid, rescout_target, sense_danger=False)
            )

        if active_scout is not None:
            if (
                active_scout.distance_to(rescout_target) < 8.0
                or self.time - last_rescout > 35.0
                or active_scout.health_percentage < 0.45
            ):
                restore_role = (
                    UnitRole.GATHERING
                    if active_scout.type_id in WORKER_TYPES
                    else UnitRole.ATTACKING
                )
                self.mediator.assign_role(tag=active_scout.tag, role=restore_role)
                self._v2_rescout_tag = 0
                self._v2_rescout_idx = target_idx + 1
            else:
                grid = (
                    self.mediator.get_air_grid
                    if active_scout.is_flying
                    else self.mediator.get_ground_grid
                )
                m = CombatManeuver()
                if active_scout.health_percentage < 0.70:
                    m.add(KeepUnitSafe(active_scout, grid))
                m.add(
                    PathUnitToTarget(
                        active_scout, grid, rescout_target, sense_danger=True
                    )
                )
                super().register_behavior(m)
            return

        if self.time - last_rescout < 75.0:
            return

        # 1. Terran: free Orbital Scanner Sweep when >= 100 energy (preserve 50 buffer)
        if self.race == Race.Terran:
            orbitals = [
                oc
                for oc in self.structures(UnitTypeId.ORBITALCOMMAND).ready
                if oc.energy >= 100
            ]
            if orbitals:
                orbitals[0](AbilityId.SCANNERSWEEP_SCAN, rescout_target)
                self._v2_last_rescout_time = self.time
                self._v2_rescout_idx = target_idx + 1
                ensure_iwsp_telemetry(self)["rescouts"] += 1
                return

        # 2. Protoss: zero-risk Hallucinated Phoenix scout if Sentry has >= 75 energy
        if self.race == Race.Protoss:
            sentries = [
                u for u in self.units(UnitTypeId.SENTRY) if u.energy >= 75
            ]
            if sentries:
                sentries[0](AbilityId.HALLUCINATION_PHOENIX)
                self._v2_last_rescout_time = self.time
                self._v2_rescout_idx = target_idx + 1
                ensure_iwsp_telemetry(self)["rescouts"] += 1
                return

        # 3. Zerg: free Overseer Changeling scout if Overseer has >= 50 energy
        if self.race == Race.Zerg:
            overseers = [
                u for u in self.units(UnitTypeId.OVERSEER) if u.energy >= 50
            ]
            if overseers:
                overseers[0](AbilityId.SPAWNCHANGELING_SPAWNCHANGELING)
                self._v2_last_rescout_time = self.time
                self._v2_rescout_idx = target_idx + 1
                ensure_iwsp_telemetry(self)["rescouts"] += 1
                return

        # 4. Fallback: send 1 expendable fast scout unit
        candidate = None
        if self.race == Race.Zerg:
            lings = self.units(UnitTypeId.ZERGLING)
            if len(lings) >= 6:
                candidate = lings.closest_to(rescout_target)
        elif self.race == Race.Protoss:
            obs = self.units(UnitTypeId.OBSERVER)
            if len(obs) >= 2:
                candidate = obs.closest_to(rescout_target)
            elif len(self.units(UnitTypeId.ZEALOT)) >= 5:
                candidate = self.units(UnitTypeId.ZEALOT).closest_to(rescout_target)
        elif self.race == Race.Terran:
            reapers = self.units(UnitTypeId.REAPER)
            if len(reapers) >= 3:
                candidate = reapers.closest_to(rescout_target)
            elif len(self.units(UnitTypeId.HELLION)) >= 3:
                candidate = self.units(UnitTypeId.HELLION).closest_to(rescout_target)

        if candidate is not None:
            self._v2_rescout_tag = candidate.tag
            self._v2_last_rescout_time = self.time
            self.mediator.assign_role(tag=candidate.tag, role=UnitRole.SCOUTING)
            ensure_iwsp_telemetry(self)["rescouts"] += 1

    async def _v2_check_aa_pivot(self, current_opening: str) -> None:
        if getattr(self, "_v2_pivoted_for_aa", False):
            return
        if current_opening not in GROUND_ONLY_OPENINGS:
            return

        enemy_state: EnemyCompState = self._v2_enemy_state
        threshold = getattr(self.iwsp, "pivot_to_aa_air_supply", 4.0)
        if enemy_state.combat_air_supply < threshold:
            return

        # Choose a clean anti-air capable opening for our race
        pivot_target: Optional[str] = None
        if self.race == Race.Protoss:
            pivot_target = "ProxyVoids"
        elif self.race == Race.Terran:
            pivot_target = "Bio"
        elif self.race == Race.Zerg:
            # Mutas lose to Void Rays, so never pivot into them against Protoss;
            # keep the ravager/roach pressure going instead.
            if self.enemy_race == Race.Protoss:
                return
            pivot_target = "OneBaseMuta"

        if not pivot_target:
            return

        try:
            self.load_opening(pivot_target)
            if hasattr(self.opening_handler, "on_start"):
                await self.opening_handler.on_start(self)
            self.build_order_runner.set_build_completed()
            self._v2_pivoted_for_aa = True
            telemetry = ensure_iwsp_telemetry(self)
            telemetry["aa_pivots"] += 1
            logger.info(
                f"{self.time_formatted} [StandaloneV2] Enemy combat air "
                f"({enemy_state.combat_air_supply:.1f} supply) spotted -> "
                f"pivoted from {current_opening} to {pivot_target}"
            )
        except Exception as exc:
            logger.warning(f"[StandaloneV2] Failed anti-air pivot to {pivot_target}: {exc}")

    def _v2_reactive_aa_and_detection(self) -> None:
        if self.time < 150.0 or not self.build_order_runner.build_completed:
            return

        chosen = getattr(
            getattr(self, "build_order_runner", None), "chosen_opening", ""
        )
        enemy_state: EnemyCompState = self._v2_enemy_state

        # Proactive detection (skip tight 1-base gas openings like OneBaseMuta so we
        # never steal 100 gas of Mutalisks at 4:00 in ZvZ unless cloak is threatened!)
        if self.race == Race.Zerg and self.time >= 240.0 and chosen not in {
            "OneBaseMuta",
            "ProxyDarkShrine",
            "OneBaseTempest",
        }:
            if (
                self.structures(UnitTypeId.LAIR).ready
                or self.structures(UnitTypeId.HIVE).ready
            ):
                want_ov = 2 if (enemy_state.cloak_threat_spotted or self.time >= 360.0) else 1
                if (
                    self.units(UnitTypeId.OVERSEER).amount
                    + self.already_pending(UnitTypeId.OVERSEER)
                    < want_ov
                    and self.can_afford(UnitTypeId.OVERSEER)
                ):
                    if ov := self.units(UnitTypeId.OVERLORD).idle:
                        ov.first(AbilityId.MORPH_OVERSEER)
        elif (
            self.race == Race.Protoss
            and self.time >= 200.0
            and chosen not in {"ProxyDarkShrine", "OneBaseTempest", "MacroProtoss"}
            and self.structures(UnitTypeId.ROBOTICSFACILITY).ready
        ):
            # Deimos/negativeZero timing: start Observer at 3:20 so it completes ~3:45-4:00,
            # well ahead of 4:32 Cloak Banshee & DTs, and add a 2nd by 5:30.
            want_obs = 2 if (enemy_state.cloak_threat_spotted or self.time >= 330.0) else 1
            if (
                self.units(UnitTypeId.OBSERVER).amount
                + self.already_pending(UnitTypeId.OBSERVER)
                < want_obs
            ):
                for robo in self.structures(UnitTypeId.ROBOTICSFACILITY).ready.idle:
                    if robo.is_powered and self.can_afford(UnitTypeId.OBSERVER):
                        robo.train(UnitTypeId.OBSERVER)
                        break

        # Phobos lesson: 1-base Terran (1-1-1) hits with Cloak Banshees at ~4:34 median;
        # start blind detection by 4:00 for Protoss/Zerg when Terran stays on 1 base
        # (Terran already relies on Orbital Scans + Ravens instead of spending 200m on blind Turrets).
        terran_1base_cloak_window = bool(
            self.race != Race.Terran
            and self.enemy_race == Race.Terran
            and self.time >= 240.0
            and enemy_state.enemy_bases <= 1
        )
        # Deimos/negativeZero lesson: Stargate Oracles arrive at 3:17-3:40 and shred Zerg
        # Drones (5-42 kills); start 1 Spore per ready base by 3:15 (195s) in ZvP.
        protoss_oracle_window = bool(
            self.race == Race.Zerg
            and self.enemy_race == Race.Protoss
            and self.time >= 195.0
            and self.workers.amount >= 22
        )
        effective_cloak_threat = bool(
            enemy_state.cloak_threat_spotted or terran_1base_cloak_window
        )

        # Deimos lesson (OlympusAres Proxy 3-Gate & Phobos Reaper losses with 0 Batteries):
        # ensure at least 1 Shield Battery when Protoss faces early aggression.
        if (
            self.race == Race.Protoss
            and chosen not in {"MacroProtoss", "OneBaseTempest"}
            and self.structures(UnitTypeId.CYBERNETICSCORE).ready
            and (
                self.mediator.get_did_enemy_rush
                or self.mediator.get_main_ground_threats_near_townhall
                or self.mediator.get_main_air_threats_near_townhall
            )
            and self.structures(UnitTypeId.SHIELDBATTERY).amount
            + self.already_pending(UnitTypeId.SHIELDBATTERY)
            < 1
            and self.minerals >= 100
        ):
            bat_macro = MacroPlan()
            bat_macro.add(
                BuildStructure(
                    base_location=(
                        self.mediator.get_own_nat
                        if self.townhalls.ready.amount >= 2
                        else self.start_location
                    ),
                    structure_id=UnitTypeId.SHIELDBATTERY,
                    static_defence=True,
                    to_count=1,
                )
            )
            super().register_behavior(bat_macro)

        # MacroProtoss manages its own Batteries, Cannons, and Observers internally.
        if chosen == "MacroProtoss":
            return

        # Tightly-tuned 1-base self-managed openings (OneBaseMuta, ProxyDarkShrine, OneBaseTempest)
        # handle air threats with their own units; react to actual cloak threats or 4:00 1-base Terran.
        # MacroLingHydra uses full per-base Spore Crawler protection like Atlas (3+ bases).
        if chosen in SELF_MANAGED_MACRO_OPENINGS and chosen != "MacroLingHydra":
            if not effective_cloak_threat:
                return
            macro = MacroPlan()
            if self.race == Race.Zerg:
                if (
                    (
                        self.structures(UnitTypeId.LAIR).ready
                        or self.structures(UnitTypeId.HIVE).ready
                    )
                    and self.units(UnitTypeId.OVERSEER).amount
                    + self.already_pending(UnitTypeId.OVERSEER)
                    < 1
                    and self.can_afford(UnitTypeId.OVERSEER)
                ):
                    if ov := self.units(UnitTypeId.OVERLORD).idle:
                        ov.first(AbilityId.MORPH_OVERSEER)
                elif (
                    self.structures(UnitTypeId.SPAWNINGPOOL).ready
                    and self.units(UnitTypeId.OVERSEER).amount
                    + self.already_pending(UnitTypeId.OVERSEER)
                    < 1
                    and self.workers.amount >= 14
                    and self.structures(UnitTypeId.SPORECRAWLER).amount
                    + self.already_pending(UnitTypeId.SPORECRAWLER)
                    < 1
                ):
                    macro.add(
                        BuildStructure(
                            base_location=self.start_location,
                            structure_id=UnitTypeId.SPORECRAWLER,
                            static_defence=True,
                            to_count=1,
                        )
                    )
            elif self.race == Race.Protoss:
                has_obs = (
                    self.units(UnitTypeId.OBSERVER).amount
                    + self.already_pending(UnitTypeId.OBSERVER)
                    >= 1
                )
                if not has_obs and not self.structures(UnitTypeId.ROBOTICSFACILITY).ready and self.workers.amount >= 16:
                    if (
                        not self.structures(UnitTypeId.FORGE)
                        and not self.already_pending(UnitTypeId.FORGE)
                        and self.can_afford(UnitTypeId.FORGE)
                    ):
                        macro.add(
                            BuildStructure(
                                base_location=self.start_location,
                                structure_id=UnitTypeId.FORGE,
                                to_count=1,
                            )
                        )
                    elif (
                        self.structures(UnitTypeId.FORGE).ready
                        and self.structures(UnitTypeId.PHOTONCANNON).amount
                        + self.already_pending(UnitTypeId.PHOTONCANNON)
                        < 1
                    ):
                        macro.add(
                            BuildStructure(
                                base_location=self.start_location,
                                structure_id=UnitTypeId.PHOTONCANNON,
                                static_defence=True,
                                to_count=1,
                            )
                        )
            if macro.macros:
                super().register_behavior(macro)
            return

        need_static = self.iwsp.should_build_static_aa(
            enemy_air_supply_frac=enemy_state.air_supply_frac,
            enemy_air_tech_spotted=(enemy_state.air_tech_spotted or protoss_oracle_window),
            enemy_cloak_threat=effective_cloak_threat,
        )
        if not need_static:
            return

        # Scale static AA/detection up to 1 per ready base (max 4, matching Atlas's per-base Spores)
        max_static = max(1, min(self.townhalls.amount, 4))
        macro = MacroPlan()

        def _unprotected_base(struct_id: UnitTypeId):
            existing = self.structures(struct_id)
            for th in self.townhalls.ready:
                if not any(
                    cy_distance_to_squared(s.position, th.position) < 196.0
                    for s in existing
                ):
                    return th.position
            return self.start_location

        if self.race == Race.Protoss:
            # Ensure Cyber Core exists so Stalkers can be produced against air
            if (
                self.structures(UnitTypeId.GATEWAY).ready
                and not self.structures(UnitTypeId.CYBERNETICSCORE)
                and not self.already_pending(UnitTypeId.CYBERNETICSCORE)
                and self.can_afford(UnitTypeId.CYBERNETICSCORE)
            ):
                macro.add(
                    BuildStructure(
                        base_location=self.start_location,
                        structure_id=UnitTypeId.CYBERNETICSCORE,
                        to_count=1,
                    )
                )
            # Detection vs cloak: Observer if Robo exists, else Forge + capped Cannons
            if effective_cloak_threat:
                if (
                    not self.structures(UnitTypeId.ROBOTICSFACILITY).ready
                    and not self.structures(UnitTypeId.FORGE)
                    and not self.already_pending(UnitTypeId.FORGE)
                    and self.can_afford(UnitTypeId.FORGE)
                ):
                    macro.add(
                        BuildStructure(
                            base_location=self.start_location,
                            structure_id=UnitTypeId.FORGE,
                            to_count=1,
                        )
                    )
                elif (
                    self.structures(UnitTypeId.FORGE).ready
                    and self.structures(UnitTypeId.PHOTONCANNON).amount
                    + self.already_pending(UnitTypeId.PHOTONCANNON)
                    < max_static
                ):
                    macro.add(
                        BuildStructure(
                            base_location=_unprotected_base(UnitTypeId.PHOTONCANNON),
                            structure_id=UnitTypeId.PHOTONCANNON,
                            static_defence=True,
                            to_count=max_static,
                            to_count_per_base=1,
                        )
                    )

        elif self.race == Race.Terran:
            if (
                not self.structures(UnitTypeId.ENGINEERINGBAY)
                and not self.already_pending(UnitTypeId.ENGINEERINGBAY)
                and self.minerals >= 175
            ):
                macro.add(
                    BuildStructure(
                        base_location=self.start_location,
                        structure_id=UnitTypeId.ENGINEERINGBAY,
                        to_count=1,
                        upgrade_structure=True,
                    )
                )
            elif (
                self.structures(UnitTypeId.ENGINEERINGBAY).ready
                and self.structures(UnitTypeId.MISSILETURRET).amount
                + self.already_pending(UnitTypeId.MISSILETURRET)
                < max_static
            ):
                macro.add(
                    BuildStructure(
                        base_location=_unprotected_base(UnitTypeId.MISSILETURRET),
                        structure_id=UnitTypeId.MISSILETURRET,
                        missile_turret=True,
                        to_count=max_static,
                        to_count_per_base=1,
                    )
                )

        elif self.race == Race.Zerg:
            if self.structures(UnitTypeId.SPAWNINGPOOL).ready:
                # MacroLingHydra manages its own Queens and air-safe Spores (avoids double-building Spores under Void Rays/Banshees!)
                if chosen == "MacroLingHydra":
                    return
                if (
                    self.workers.amount >= 14
                    and self.structures(UnitTypeId.SPORECRAWLER).amount
                    + max(
                        int(self.already_pending(UnitTypeId.SPORECRAWLER)),
                        int(self.structure_pending(UnitTypeId.SPORECRAWLER)),
                    )
                    < max_static
                ):
                    macro.add(
                        BuildStructure(
                            base_location=_unprotected_base(UnitTypeId.SPORECRAWLER),
                            structure_id=UnitTypeId.SPORECRAWLER,
                            static_defence=True,
                            to_count=max_static,
                            to_count_per_base=1,
                        )
                    )
                # Train extra defensive Queens against air
                desired_queens = min(7, self.townhalls.amount + 2)
                if (
                    self.units(UnitTypeId.QUEEN).amount
                    + self.already_pending(UnitTypeId.QUEEN)
                    < desired_queens
                    and self.can_afford(UnitTypeId.QUEEN)
                ):
                    for th in self.townhalls.ready.idle:
                        th.train(UnitTypeId.QUEEN)
                        break

        if macro.macros:
            super().register_behavior(macro)

    def _v2_expand_and_upgrades(self) -> None:
        if not self.build_order_runner.build_completed or self.time < 165.0:
            return
        if getattr(self, "_v2_under_rush_defense", False):
            return
        chosen = getattr(
            getattr(self, "build_order_runner", None), "chosen_opening", ""
        )
        if chosen in SELF_MANAGED_MACRO_OPENINGS:
            return

        enemy_state: EnemyCompState = self._v2_enemy_state
        supply_diff = float(self.supply_army - enemy_state.total_combat_supply)
        macro = MacroPlan()

        # 1. Atlas-style relentless expansion behind pressure (1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 8)
        current_bases = self.townhalls.amount + self.already_pending(
            self._v2_townhall_type()
        )
        if self.time < 220.0:
            max_bases = 2
        elif self.time < 320.0:
            max_bases = 3
        elif self.time < 430.0:
            max_bases = 4
        elif self.time < 540.0:
            max_bases = 5
        elif self.time < 660.0:
            max_bases = 6
        else:
            max_bases = 8

        # Never greed-expand while bases are actively under attack or before initial army pops
        home_threats = (
            self.mediator.get_main_ground_threats_near_townhall
            or self.mediator.get_main_air_threats_near_townhall
        )
        safe_to_expand = (
            not home_threats
            and self.supply_army >= 12
            and supply_diff >= -3.0
        )

        can_take_natural_on_bank = (
            safe_to_expand
            and current_bases == 1
            and self.time >= 250.0
            and self.minerals >= 400
        )
        can_take_extra_on_bank = (
            safe_to_expand
            and current_bases < max_bases
            and self.supply_army >= 20
            and supply_diff >= 4.0
            and self.minerals >= 600
        )
        if safe_to_expand and current_bases < max_bases and (
            can_take_natural_on_bank
            or can_take_extra_on_bank
            or self.iwsp.should_expand_behind_pressure(
                minerals=self.minerals,
                supply_diff=supply_diff,
                time_seconds=self.time,
            )
        ):
            target_bases = min(max_bases, current_bases + 1)
            macro.add(
                ExpansionController(
                    to_count=target_bases,
                    can_afford_check=True,
                    check_location_is_safe=True,
                    max_pending=1,
                )
            )
            if not getattr(self, "_v2_logged_expand", 0) >= target_bases:
                self._v2_logged_expand = target_bases
                telemetry = ensure_iwsp_telemetry(self)
                telemetry["expands_behind_pressure"] += 1
                logger.info(
                    f"{self.time_formatted} [StandaloneV2] Expanding behind pressure "
                    f"to {target_bases} base(s) (minerals={self.minerals}, supply_diff={supply_diff:+.1f})"
                )

        # Saturate gasses across expanded bases (up to 10 gases)
        if self.townhalls.ready.amount >= 2 and self.workers.amount >= 22:
            macro.add(
                GasBuildingController(
                    to_count=min(self.townhalls.ready.amount * 2, 10),
                    max_pending=2,
                )
            )

        # 2. Research race-appropriate core upgrades when we have economy/bank
        if self.time >= 210.0 and self.vespene >= 100 and (
            self.townhalls.amount >= 2 or self.minerals >= 350
        ):
            upgrades = self._v2_select_upgrades()
            if upgrades:
                macro.add(
                    UpgradeController(
                        upgrade_list=upgrades,
                        base_location=self.start_location,
                        auto_tech_up_enabled=True,
                        prioritize=False,
                    )
                )

        if macro.macros:
            super().register_behavior(macro)

    def _v2_townhall_type(self) -> UnitTypeId:
        if self.race == Race.Protoss:
            return UnitTypeId.NEXUS
        if self.race == Race.Terran:
            return UnitTypeId.COMMANDCENTER
        return UnitTypeId.HATCHERY

    def _v2_protoss_chrono(self, chosen: str) -> None:
        """Cross-opening Protoss Chrono Boost hygiene (Deimos/negativeZero discipline):
        never float Nexus energy once build order completes; boost active upgrades,
        tech production, and Probe production (< 66 workers)."""
        if self.race != Race.Protoss:
            return
        if chosen in {"MacroProtoss", "OneBaseTempest"}:
            return
        if not self.build_order_runner.build_completed:
            return
        available_nexuses = [
            th for th in self.townhalls if th.energy >= 50 and th.is_ready
        ]
        if not available_nexuses:
            return
        priority_types = (
            UnitTypeId.TWILIGHTCOUNCIL,
            UnitTypeId.ROBOTICSBAY,
            UnitTypeId.CYBERNETICSCORE,
            UnitTypeId.STARGATE,
            UnitTypeId.ROBOTICSFACILITY,
            UnitTypeId.FORGE,
            UnitTypeId.NEXUS,
        )
        idx = 0
        for ptype in priority_types:
            if idx >= len(available_nexuses):
                break
            if ptype == UnitTypeId.NEXUS and self.supply_workers >= 66:
                continue
            targets = [
                s
                for s in self.structures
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

    def _v2_select_upgrades(self) -> list[UpgradeId]:
        if self.race == Race.Protoss:
            upgs: list[UpgradeId] = [UpgradeId.WARPGATERESEARCH]
            if self.structures(UnitTypeId.ROBOTICSBAY).ready:
                upgs.append(UpgradeId.EXTENDEDTHERMALLANCE)
            if self.structures(UnitTypeId.STARGATE).ready:
                upgs.extend(
                    [
                        UpgradeId.PROTOSSAIRWEAPONSLEVEL1,
                        UpgradeId.PROTOSSAIRARMORSLEVEL1,
                        UpgradeId.PROTOSSAIRWEAPONSLEVEL2,
                        UpgradeId.PROTOSSAIRARMORSLEVEL2,
                    ]
                )
            if self.structures(UnitTypeId.TWILIGHTCOUNCIL).ready:
                if self.units(UnitTypeId.STALKER).amount >= 4:
                    upgs.append(UpgradeId.BLINKTECH)
                if self.units(UnitTypeId.ZEALOT).amount >= 4:
                    upgs.append(UpgradeId.CHARGE)
            if self.structures(UnitTypeId.FORGE).ready:
                upgs.extend(
                    [
                        UpgradeId.PROTOSSGROUNDWEAPONSLEVEL1,
                        UpgradeId.PROTOSSGROUNDARMORSLEVEL1,
                        UpgradeId.PROTOSSGROUNDWEAPONSLEVEL2,
                        UpgradeId.PROTOSSGROUNDARMORSLEVEL2,
                    ]
                )
            return upgs
        if self.race == Race.Terran:
            upgs = []
            if self.structures(UnitTypeId.STARPORTTECHLAB).ready and self.units(UnitTypeId.BANSHEE).amount >= 1:
                upgs.extend([UpgradeId.BANSHEECLOAK, UpgradeId.BANSHEESPEED])
            if self.structures(UnitTypeId.FACTORYTECHLAB).ready and self.units(UnitTypeId.CYCLONE).amount >= 1:
                upgs.append(UpgradeId.CYCLONELOCKONDAMAGEUPGRADE)
            if self.structures(UnitTypeId.BARRACKSTECHLAB).ready:
                upgs.extend([UpgradeId.STIMPACK, UpgradeId.SHIELDWALL])
            if self.structures(UnitTypeId.ENGINEERINGBAY).ready:
                upgs.extend(
                    [
                        UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
                        UpgradeId.TERRANINFANTRYARMORSLEVEL1,
                        UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
                        UpgradeId.TERRANINFANTRYARMORSLEVEL2,
                    ]
                )
            return upgs
        # Zerg: full matchup-aware Atlas upgrade tree (ground + tech + flyer)
        upgs = []
        if self.structures(UnitTypeId.SPAWNINGPOOL).ready:
            if self.units(UnitTypeId.ZERGLING).amount >= 4:
                upgs.append(UpgradeId.ZERGLINGMOVEMENTSPEED)
        if self.structures(UnitTypeId.EVOLUTIONCHAMBER).ready:
            if self.enemy_race == Race.Terran:
                upgs.extend(
                    [
                        UpgradeId.ZERGGROUNDARMORSLEVEL1,
                        UpgradeId.ZERGMELEEWEAPONSLEVEL1,
                        UpgradeId.ZERGMISSILEWEAPONSLEVEL1,
                        UpgradeId.ZERGGROUNDARMORSLEVEL2,
                        UpgradeId.ZERGMELEEWEAPONSLEVEL2,
                    ]
                )
            else:
                upgs.extend(
                    [
                        UpgradeId.ZERGMELEEWEAPONSLEVEL1,
                        UpgradeId.ZERGGROUNDARMORSLEVEL1,
                        UpgradeId.ZERGMISSILEWEAPONSLEVEL1,
                        UpgradeId.ZERGMELEEWEAPONSLEVEL2,
                        UpgradeId.ZERGGROUNDARMORSLEVEL2,
                    ]
                )
        if self.structures(UnitTypeId.BANELINGNEST).ready:
            upgs.append(UpgradeId.CENTRIFICALHOOKS)
        if self.structures(UnitTypeId.HYDRALISKDEN).ready:
            upgs.extend(
                [UpgradeId.EVOLVEGROOVEDSPINES, UpgradeId.EVOLVEMUSCULARAUGMENTS]
            )
        if self.structures(UnitTypeId.ROACHWARREN).ready:
            upgs.append(UpgradeId.GLIALRECONSTITUTION)
        if self.structures(UnitTypeId.HIVE).ready:
            upgs.append(UpgradeId.ZERGLINGATTACKSPEED)
        if (
            self.structures(UnitTypeId.LAIR).ready
            or self.structures(UnitTypeId.HIVE).ready
        ) and self.time >= 330.0:
            upgs.append(UpgradeId.OVERLORDSPEED)
        if (
            self.structures(UnitTypeId.SPIRE).ready
            or self.structures(UnitTypeId.GREATERSPIRE).ready
        ):
            upgs.extend(
                [
                    UpgradeId.ZERGFLYERARMORSLEVEL1,
                    UpgradeId.ZERGFLYERWEAPONSLEVEL1,
                    UpgradeId.ZERGFLYERARMORSLEVEL2,
                ]
            )
        return upgs

    def _v2_multiprong_runby(self, chosen: str) -> None:
        """Cross-race Atlas-inspired multi-prong harass squad: splits a small fast squad
        (Speedlings / Zealots-Adepts / Hellions-Reapers) to raid the enemy's exposed
        expansions & mineral lines while the main army fights elsewhere."""
        if chosen in SELF_MANAGED_MACRO_OPENINGS and chosen != "MacroProtoss":
            return
        if self.time < 260.0 or not self.build_order_runner.build_completed:
            return

        runby_units = self.mediator.get_units_from_role(role=UnitRole.HARASSING)
        # Recall runby if our own base is threatened and army is small
        home_threats = (
            self.mediator.get_main_ground_threats_near_townhall
            or self.mediator.get_main_air_threats_near_townhall
        )
        if home_threats and self.supply_army < 45:
            for u in runby_units:
                self.mediator.assign_role(tag=u.tag, role=UnitRole.ATTACKING)
            return

        eligible_types = RUNBY_UNIT_TYPES.get(self.race, set())
        enemy_state: EnemyCompState = self._v2_enemy_state
        if (
            eligible_types
            and self.supply_army >= 42
            and (enemy_state.enemy_bases >= 2 or self.time >= 360.0)
        ):
            want = 8 if self.race == Race.Zerg else (4 if self.race == Race.Protoss else 3)
            if len(runby_units) < want:
                pool = [
                    u
                    for u in self.units
                    if u.type_id in eligible_types and u.tag not in {r.tag for r in runby_units}
                ]
                # Never drain more than 20% of our fast units
                if len(pool) >= want + max(6, want):
                    need = want - len(runby_units)
                    for u in pool[:need]:
                        self.mediator.assign_role(tag=u.tag, role=UnitRole.HARASSING)
                    ensure_iwsp_telemetry(self)["runby_raids"] += 1
                    runby_units = self.mediator.get_units_from_role(
                        role=UnitRole.HARASSING
                    )

        if not runby_units:
            return

        # Pick enemy expansion furthest from the enemy's main army center of mass (true 2-prong!)
        enemy_bases = self.enemy_structures.filter(
            lambda s: s.type_id in TOWNHALL_STRUCTURES
        )
        enemy_main = self.enemy_start_locations[0]
        enemy_combat_all = [
            e
            for e in self.enemy_units
            if not e.is_structure and not e.is_memory and e.type_id not in WORKER_TYPES and e.can_attack_ground
        ]
        enemy_army_center = (
            Point2(cy_center(enemy_combat_all))
            if len(enemy_combat_all) >= 3
            else enemy_main
        )
        runby_candidates: list[Point2] = []
        if len(enemy_bases) >= 2:
            runby_candidates = [
                b.position
                for b in sorted(
                    enemy_bases,
                    key=lambda b: -cy_distance_to_squared(b.position, enemy_army_center),
                )
            ]
        else:
            exps = sorted(
                self.expansion_locations_list,
                key=lambda p: cy_distance_to_squared(p, enemy_main),
            )[:4]
            runby_candidates = sorted(
                exps,
                key=lambda p: -cy_distance_to_squared(p, enemy_army_center),
            ) or [enemy_main]

        # Rotate away if overwhelmed at the current target
        runby_idx = int(getattr(self, "_v2_runby_idx", 0)) % len(runby_candidates)
        target = runby_candidates[runby_idx]

        runby_center = Point2(cy_center(runby_units))
        local_enemy_combat = [
            e
            for e in enemy_combat_all
            if cy_distance_to_squared(e.position, runby_center) < 144.0
        ]
        local_enemy_workers = [
            e
            for e in self.enemy_units
            if e.type_id in WORKER_TYPES
            and not e.is_memory
            and cy_distance_to_squared(e.position, runby_center) < 144.0
        ]
        # Peel & rotate to next expansion if outnumbered locally and no free worker feast
        outnumbered = (
            len(local_enemy_combat) >= max(4, int(len(runby_units) * 1.4))
            and len(local_enemy_workers) < 3
        )
        if outnumbered and len(runby_candidates) > 1:
            last_rot = float(getattr(self, "_v2_last_runby_rot", 0.0))
            if self.time - last_rot > 8.0:
                self._v2_runby_idx = (runby_idx + 1) % len(runby_candidates)
                self._v2_last_runby_rot = self.time
                target = runby_candidates[self._v2_runby_idx]

        grid = self.mediator.get_ground_grid
        for u in runby_units:
            near = [
                e
                for e in self.enemy_units
                if not e.is_flying
                and not e.is_memory
                and cy_distance_to_squared(u.position, e.position) < 100.0
            ]
            # Also include in-progress enemy expansions within strike range (force cancels!)
            near_exp = [
                s
                for s in self.enemy_structures
                if s.type_id in TOWNHALL_STRUCTURES
                and s.build_progress < 0.99
                and cy_distance_to_squared(u.position, s.position) < 121.0
            ]
            near_workers = [e for e in near if e.type_id in WORKER_TYPES]
            m = CombatManeuver()
            if outnumbered:
                m.add(KeepUnitSafe(u, grid))
                m.add(
                    PathUnitToTarget(
                        u, grid, target, success_at_distance=3.0, sense_danger=True
                    )
                )
            elif near_workers or near_exp:
                pri = near_workers + near_exp
                if shot := iwsp_shoot_in_range(self, u, pri):
                    m.add(shot)
                else:
                    m.add(ShootTargetInRange(u, pri))
                focus = iwsp_pick_target(self, u, pri) or cy_closest_to(u.position, pri)
                m.add(AMove(u, focus))
            elif near and cy_distance_to_squared(u.position, target) < 196.0:
                if shot := iwsp_shoot_in_range(self, u, near):
                    m.add(shot)
                else:
                    m.add(ShootTargetInRange(u, near))
                focus = iwsp_pick_target(self, u, near) or cy_closest_to(u.position, near)
                m.add(AMove(u, focus))
            else:
                # Threat-aware flank routing around the enemy main army to reach exposed mineral lines
                m.add(
                    PathUnitToTarget(
                        u, grid, target, success_at_distance=3.0, sense_danger=True
                    )
                )
                m.add(AMove(u, target))
            super().register_behavior(m)


class StandaloneV2Bot(StandaloneV2Mixin, AresBot):
    """Entry-point AresBot class for StandaloneV2Bot."""

    def __init__(
        self,
        game_step_override: Optional[int] = None,
        ignore_disk_history: bool = True,
        policy: Optional[IWSPPolicyV2] = None,
        forced_opening: Optional[str] = None,
    ):
        # Bind v2 helpers into this process's sys.modules["bot.iwsp_helpers"] BEFORE sub-bots import it
        sys.modules["bot.iwsp_helpers"] = helpers_v2

        super().__init__(game_step_override)

        self.iwsp = policy if policy is not None else IWSPPolicyV2()
        self._iwsp_ignore_disk_history: bool = ignore_disk_history
        self._iwsp_telemetry: Optional[dict[str, Any]] = None
        self._v2_forced_opening: Optional[str] = forced_opening
        self._v2_enemy_state: EnemyCompState = EnemyCompState()
        self._v2_pivoted_for_aa: bool = False
        self._v2_scout_tag: int = 0
        self._v2_scout_done: bool = False
        self._v2_scout_reached_nat: bool = False
        self._v2_logged_expand: int = 0
        self._v2_under_rush_defense: bool = False
        self._v2_last_rescout_time: float = 0.0
        self._v2_rescout_tag: int = 0
        self._v2_rescout_idx: int = 0
        self._v2_runby_idx: int = 0
        self._v2_last_runby_rot: float = 0.0

        # Standard attributes expected by sub-bots (`really`, `why`, `what`)
        self.opening_handler: Optional[Any] = None
        self.opening_chat_tag: bool = False
        self._switched_to_prevent_tie: bool = False
        self.injured_general_unit_to_repairing_scvs: dict[int, set[int]] = {}
        self._terran_bunker_finder_activated: bool = False
        self._dino_tag: bool = False
        self._on_gas: bool = True
        self._switched_due_to_worker_rush: bool = False

        if ignore_disk_history and isinstance(getattr(self, "config", None), dict):
            self.config["UseData"] = False

    async def on_start(self) -> None:
        # Ensure our helpers_v2 stays mounted as bot.iwsp_helpers
        sys.modules["bot.iwsp_helpers"] = helpers_v2

        bot_name: str = RACE_TO_BOT_NAME[self.race]
        bot_dir = REPO_ROOT / "bot"
        sub_root = str(bot_dir / bot_name)
        sub_bot_pkg = str(bot_dir / bot_name / "bot")

        if sub_root in sys.path:
            sys.path.remove(sub_root)
        sys.path.insert(0, sub_root)

        # Ensure `bot` package is imported before adjusting its __path__
        import bot as bot_pkg  # noqa: F401

        if hasattr(bot_pkg, "__path__"):
            pkg_paths = list(bot_pkg.__path__)
            if sub_bot_pkg in pkg_paths:
                pkg_paths.remove(sub_bot_pkg)
            pkg_paths.insert(0, sub_bot_pkg)
            bot_pkg.__path__ = pkg_paths

        for mod_name in list(sys.modules):
            if mod_name.startswith(
                ("bot.consts", "bot.openings", "bot.combat", "bot.queen_manager")
            ):
                del sys.modules[mod_name]

        module_path = f"bot.{bot_name}.bot.main"
        module = importlib.import_module(module_path)
        sub_cls = getattr(module, "MyBot")

        dynamic_cls = type(
            f"StandaloneV2_{bot_name}",
            (StandaloneV2Mixin, sub_cls),
            {"__slots__": ()},
        )
        self.__class__ = dynamic_cls
        await self.on_start()
