"""
bot/really/bot/openings/glaive_adept_all_in.py
2-Base 4-5 Gate Resonating Glaives Adept + Warp Prism All-In:
  - Punishes greedy Hatch-first Zerg (Atlas/Eris/StandZerg) and greedy 1-Rax FE Terran
  - Chrono-boosts Resonating Glaives (ADEPTPIERCINGATTACK) nonstop -> finishes ~4:00
  - Warp Prism parks on a safe flank outside enemy main/natural to warp Reinforcements
    directly into mineral lines while Glaive Adepts shade onto Drones/SCVs/Probes
  - Clean 6:00 macro transition (3rd Nexus + Stalkers + Immortals + Charge) if enemy survives
"""
from __future__ import annotations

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
    SpawnController,
    TechUp,
)
from ares.consts import WORKER_TYPES, UnitRole
from cython_extensions import (
    cy_center,
    cy_closest_to,
    cy_distance_to_squared,
    cy_towards,
    cy_unit_pending,
)
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit

from bot.combat.base_combat import BaseCombat
from bot.combat.ground_range_combat import GroundRangeCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES
from bot.openings.opening_base import OpeningBase


class GlaiveAdeptAllIn(OpeningBase):
    _ground_combat: BaseCombat

    def __init__(self) -> None:
        super().__init__()
        self._shade_cd_until: dict[int, float] = {}
        self._prism_flank_pos: Point2 = Point2((0, 0))
        self._attack_committed: bool = False

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._ground_combat = GroundRangeCombat(ai, ai.config, ai.mediator)
        enemy_main = ai.enemy_start_locations[0]
        enemy_nat = ai.mediator.get_enemy_nat or enemy_main
        enemy_third = ai.mediator.get_enemy_third
        if enemy_third is not None:
            self._prism_flank_pos = Point2(cy_towards(enemy_third, enemy_main, 6.0))
        else:
            self._prism_flank_pos = Point2(
                cy_towards(enemy_nat, ai.game_info.map_center, 9.0)
            )

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id in {
            UnitTypeId.ADEPT,
            UnitTypeId.STALKER,
            UnitTypeId.ZEALOT,
            UnitTypeId.IMMORTAL,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    async def on_step(self) -> None:
        if not self.ai.build_order_runner.build_completed and (
            self.ai.time >= 175.0
            or bool(self.ai.mediator.get_main_ground_threats_near_townhall)
        ):
            self.ai.build_order_runner.set_build_completed()

        if self.ai.build_order_runner.build_completed:
            self._morph_warpgates()
            self._direct_upgrades()
            self._macro()
            self._chrono_boosts(
                {
                    UnitTypeId.TWILIGHTCOUNCIL,
                    UnitTypeId.CYBERNETICSCORE,
                    UnitTypeId.ROBOTICSFACILITY,
                    UnitTypeId.GATEWAY,
                }
            )
            self._heal_structures(
                {UnitTypeId.NEXUS, UnitTypeId.PYLON, UnitTypeId.GATEWAY}
            )

        self._micro()

    def _morph_warpgates(self) -> None:
        if UpgradeId.WARPGATERESEARCH not in self.ai.state.upgrades:
            return
        for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
            if gate.is_powered:
                gate(AbilityId.MORPH_WARPGATE)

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

    def _direct_upgrades(self) -> None:
        self._try_research(UnitTypeId.CYBERNETICSCORE, UpgradeId.WARPGATERESEARCH)
        if not self._try_research(
            UnitTypeId.TWILIGHTCOUNCIL, UpgradeId.ADEPTPIERCINGATTACK
        ):
            if self.ai.time >= 330.0:
                if not self._try_research(UnitTypeId.TWILIGHTCOUNCIL, UpgradeId.CHARGE):
                    self._try_research(UnitTypeId.TWILIGHTCOUNCIL, UpgradeId.BLINKTECH)

    @property
    def _prism_warp_target(self) -> Point2:
        phasing = self.ai.units(UnitTypeId.WARPPRISMPHASING)
        if phasing:
            return phasing[0].position
        if self.ai.townhalls.ready.amount >= 2:
            return self.ai.mediator.get_own_nat
        return self._macro_location

    def _macro(self) -> None:
        macro = MacroPlan()
        own_structs = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        transition = self.ai.time >= 360.0

        # 1. Supply hygiene
        macro.add(
            AutoSupply(
                base_location=self._macro_location, return_true_if_supply_required=True
            )
        )

        # 2. Tight 2-base worker cap (32 Probes during all-in -> 60 in fallback transition)
        worker_cap = min(60, self.ai.townhalls.amount * 20) if transition else 32
        macro.add(BuildWorkers(worker_cap))

        # 3. Core tech: Cyber -> Twilight -> Robo (for Warp Prism!)
        has_core = bool(own_structs[UnitTypeId.CYBERNETICSCORE]) or bool(
            self.ai.already_pending(UnitTypeId.CYBERNETICSCORE)
        )
        core_ready = any(s.is_ready for s in own_structs[UnitTypeId.CYBERNETICSCORE])
        if not has_core and self.ai.structures(UnitTypeId.GATEWAY).ready:
            macro.add(TechUp(UnitTypeId.CYBERNETICSCORE, self._macro_location))

        if core_ready:
            if (
                not own_structs[UnitTypeId.TWILIGHTCOUNCIL]
                and not self.ai.already_pending(UnitTypeId.TWILIGHTCOUNCIL)
            ):
                macro.add(TechUp(UnitTypeId.TWILIGHTCOUNCIL, self._macro_location))
            if (
                not own_structs[UnitTypeId.ROBOTICSFACILITY]
                and not self.ai.already_pending(UnitTypeId.ROBOTICSFACILITY)
                and self.ai.time >= 145.0
            ):
                macro.add(TechUp(UnitTypeId.ROBOTICSFACILITY, self._macro_location))

        # 4. Robo production: 1 Warp Prism FIRST, then Observer vs cloak, then Immortals!
        prisms = (
            len(own_army[UnitTypeId.WARPPRISM])
            + len(own_army[UnitTypeId.WARPPRISMPHASING])
            + int(cy_unit_pending(self.ai, UnitTypeId.WARPPRISM))
        )
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        cloak_spotted = bool(
            enemy_state is not None and enemy_state.cloak_threat_spotted
        )
        cur_obs = len(own_army[UnitTypeId.OBSERVER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.OBSERVER)
        )
        saving_for_prism = False
        for robo in self.ai.structures(UnitTypeId.ROBOTICSFACILITY).ready.idle:
            if not robo.is_powered:
                continue
            if prisms < 1 and self.ai.time < 420.0:
                if self.ai.can_afford(UnitTypeId.WARPPRISM):
                    robo.train(UnitTypeId.WARPPRISM)
                    prisms += 1
                elif self.ai.minerals >= 100:
                    saving_for_prism = True
            elif cloak_spotted and cur_obs < 1:
                if self.ai.can_afford(UnitTypeId.OBSERVER):
                    robo.train(UnitTypeId.OBSERVER)
                    cur_obs += 1
            elif transition and self.ai.can_afford(UnitTypeId.IMMORTAL):
                robo.train(UnitTypeId.IMMORTAL)

        # 5. Gateway scaling: rush 5-6 Gates on 2 bases (8 Gates in transition)
        num_gates = (
            len(own_structs[UnitTypeId.GATEWAY])
            + len(own_structs[UnitTypeId.WARPGATE])
            + self.ai.already_pending(UnitTypeId.GATEWAY)
        )
        want_gates = 8 if transition else (6 if self.ai.time >= 210.0 else 4)
        if core_ready and num_gates < want_gates and not saving_for_prism and self.ai.minerals >= 150:
            macro.add(
                BuildStructure(
                    base_location=self._macro_location,
                    structure_id=UnitTypeId.GATEWAY,
                    to_count=min(want_gates, num_gates + 2),
                )
            )

        # 6. 1 Shield Battery at natural for early defense
        if (
            core_ready
            and self.ai.townhalls.amount >= 2
            and not own_structs[UnitTypeId.SHIELDBATTERY]
            and not self.ai.already_pending(UnitTypeId.SHIELDBATTERY)
            and self.ai.time >= 140.0
            and not saving_for_prism
        ):
            macro.add(
                BuildStructure(
                    base_location=self.ai.mediator.get_own_nat,
                    structure_id=UnitTypeId.SHIELDBATTERY,
                    static_defence=True,
                    to_count=1,
                )
            )

        # 7. Gas control: strictly 2 gases during Adept flood (4-6 in transition)
        want_gas = min(self.ai.townhalls.ready.amount * 2, 6) if transition else 2
        if len(self.ai.gas_buildings) < want_gas and self.ai.supply_workers >= 16:
            macro.add(GasBuildingController(to_count=want_gas, max_pending=2))

        if transition and self.ai.townhalls.amount + self.ai.already_pending(UnitTypeId.NEXUS) < 3:
            macro.add(ExpansionController(to_count=3, can_afford_check=True))

        # 8. Gateway army composition: pure Glaive Adepts during all-in, Stalker/Adept/Zealot in transition
        if transition:
            comp = {
                UnitTypeId.STALKER: {"proportion": 0.45, "priority": 0},
                UnitTypeId.ADEPT: {"proportion": 0.30, "priority": 1},
                UnitTypeId.ZEALOT: {"proportion": 0.25, "priority": 2},
            }
        else:
            enemy_air = bool(enemy_state is not None and enemy_state.combat_air_supply >= 4.0)
            if enemy_air:
                comp = {
                    UnitTypeId.STALKER: {"proportion": 0.55, "priority": 0},
                    UnitTypeId.ADEPT: {"proportion": 0.45, "priority": 1},
                }
            else:
                comp = {
                    UnitTypeId.ADEPT: {"proportion": 0.88, "priority": 0},
                    UnitTypeId.STALKER: {"proportion": 0.12, "priority": 1},
                }

        if not saving_for_prism and core_ready:
            macro.add(
                SpawnController(
                    army_composition_dict=comp,
                    freeflow_mode=self.ai.minerals >= 350,
                    spawn_target=self._prism_warp_target,
                )
            )

        self.ai.register_behavior(macro)

    def _micro(self) -> None:
        own_army = self.ai.mediator.get_own_army_dict
        adepts = list(own_army[UnitTypeId.ADEPT])
        other_ground = [
            u
            for ut in (UnitTypeId.STALKER, UnitTypeId.IMMORTAL, UnitTypeId.ZEALOT)
            for u in own_army[ut]
        ]

        glaives_ready = (
            UpgradeId.ADEPTPIERCINGATTACK in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.ADEPTPIERCINGATTACK) >= 0.72
        )
        if not self._attack_committed and (
            (glaives_ready and len(adepts) >= 5)
            or len(adepts) >= 9
            or self.ai.time >= 265.0
        ):
            self._attack_committed = True

        home_threats = [
            e
            for e in self.ai.mediator.get_main_ground_threats_near_townhall
            if e.type_id not in COMMON_UNIT_IGNORE_TYPES
        ]
        if home_threats and not self._attack_committed:
            target = Point2(cy_center(home_threats))
        elif self._attack_committed:
            # Prefer enemy natural or main worker line
            enemy_workers = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory and e.type_id in WORKER_TYPES
            ]
            if enemy_workers:
                target = cy_closest_to(
                    self.ai.enemy_start_locations[0], enemy_workers
                ).position
            else:
                target = self.attack_target
        else:
            target = Point2(
                cy_towards(
                    self.ai.mediator.get_own_nat, self.ai.game_info.map_center, 5.0
                )
            )

        # 1. Warp Prism micro: fly along air-safe flank to enemy backyard -> deploy Phasing Mode!
        air_grid = self.ai.mediator.get_air_grid
        air_avoid = self.ai.mediator.get_air_avoidance_grid
        for prism in list(own_army[UnitTypeId.WARPPRISM]) + list(
            own_army[UnitTypeId.WARPPRISMPHASING]
        ):
            near_aa = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory
                and e.can_attack_air
                and cy_distance_to_squared(prism.position, e.position) < 81.0
            ]
            if prism.type_id == UnitTypeId.WARPPRISMPHASING:
                if (near_aa and prism.shield_percentage < 0.65) or prism.health_percentage < 0.75:
                    prism(AbilityId.MORPH_WARPPRISMTRANSPORTMODE)
                continue
            if near_aa and prism.shield_percentage < 0.55:
                m = CombatManeuver()
                m.add(KeepUnitSafe(unit=prism, grid=air_avoid))
                m.add(KeepUnitSafe(unit=prism, grid=air_grid))
                self.ai.register_behavior(m)
                continue
            if (
                cy_distance_to_squared(prism.position, self._prism_flank_pos) <= 25.0
                and not near_aa
                and self.ai.in_pathing_grid(prism.position)
            ):
                prism(AbilityId.MORPH_WARPPRISMPHASINGMODE)
                continue
            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=prism, grid=air_avoid))
            m.add(
                PathUnitToTarget(
                    unit=prism,
                    grid=air_grid,
                    target=self._prism_flank_pos,
                    success_at_distance=3.0,
                    sense_danger=True,
                )
            )
            self.ai.register_behavior(m)

        # 2. Glaive Adept micro: active Psionic Transfer Shade onto enemy worker lines + light-unit focus!
        ground_grid = self.ai.mediator.get_ground_grid
        avoid_grid = self.ai.mediator.get_ground_avoidance_grid
        enemy_workers_all = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory and not e.is_snapshot and e.type_id in WORKER_TYPES
        ]
        enemy_main = self.ai.enemy_start_locations[0]
        enemy_nat = self.ai.mediator.get_enemy_nat or enemy_main

        # Steer active Shades straight onto enemy mineral lines!
        for shade in self.ai.units(UnitTypeId.ADEPTPHASESHIFT):
            shade_tgt = (
                cy_closest_to(shade.position, enemy_workers_all).position
                if enemy_workers_all
                else enemy_main
            )
            shade.move(shade_tgt)

        for ad in adepts:
            # Cast Shade onto enemy worker line when approaching or blocked at natural choke
            if (
                self._attack_committed
                and self.ai.time >= self._shade_cd_until.get(ad.tag, 0.0)
            ):
                d_main = cy_distance_to_squared(ad.position, enemy_main)
                d_nat = cy_distance_to_squared(ad.position, enemy_nat)
                if min(d_main, d_nat) <= 484.0:
                    shade_dest = (
                        cy_closest_to(ad.position, enemy_workers_all).position
                        if enemy_workers_all
                        else (enemy_main if d_nat < 100.0 else enemy_nat)
                    )
                    if cy_distance_to_squared(ad.position, shade_dest) > 16.0:
                        ad(AbilityId.ADEPTPHASESHIFT_ADEPTPHASESHIFT, shade_dest)
                        self._shade_cd_until[ad.tag] = self.ai.time + 11.2

            near_ground = [
                e
                for e in self.ai.enemy_units
                if not e.is_flying
                and not e.is_memory
                and not e.is_snapshot
                and (not e.is_cloaked or e.is_revealed)
                and (not e.is_burrowed or e.is_revealed)
                and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                and cy_distance_to_squared(ad.position, e.position) < 121.0
            ]
            # Prioritize Light targets & Workers (+12 bonus damage vs Light!)
            light_or_workers = [
                e for e in near_ground if e.type_id in WORKER_TYPES or e.is_light
            ]
            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=ad, grid=avoid_grid))
            if light_or_workers:
                m.add(ShootTargetInRange(ad, light_or_workers))
                focus = min(
                    light_or_workers,
                    key=lambda e: (
                        0 if e.type_id in WORKER_TYPES else 1,
                        e.health + e.shield,
                    ),
                )
                if ad.weapon_cooldown > 0 and cy_distance_to_squared(
                    ad.position, focus.position
                ) < 9.0:
                    kite_pt = Point2(cy_towards(ad.position, focus.position, -2.0))
                    m.add(PathUnitToTarget(ad, ground_grid, kite_pt, success_at_distance=1.0))
                else:
                    m.add(AMove(ad, focus.position))
            elif near_ground:
                m.add(ShootTargetInRange(ad, near_ground))
                m.add(AMove(ad, cy_closest_to(ad.position, near_ground).position))
            else:
                m.add(
                    PathUnitToTarget(
                        ad,
                        ground_grid,
                        target,
                        success_at_distance=4.0,
                        sense_danger=not self._attack_committed,
                    )
                )
                m.add(AMove(ad, target))
            self.ai.register_behavior(m)

        if other_ground:
            self._ground_combat.execute(other_ground, target=target)
