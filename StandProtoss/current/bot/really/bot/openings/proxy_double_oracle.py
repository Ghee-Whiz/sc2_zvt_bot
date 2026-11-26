"""
bot/really/bot/openings/proxy_double_oracle.py
Proxy 2-Stargate Synchronized Double-Oracle Rush -> Void Ray Follow-Up:
  - Hidden Proxy Pylon -> 2 Proxy Stargates -> Proxy Shield Batteries outside enemy 3rd
  - Both Stargates chrono-boost simultaneous Oracles hitting at ~3:15-3:25 (BEFORE Phobos
    has Marines/Turrets or Atlas/Eris have Spores -> deletes 15-25 workers in 10 seconds!)
  - Oracles wait to hit as a synchronized pair, recharge at proxy Shield Batteries when
    shields <42%, drop mineral-line Stasis Wards, and follow up with Proxy Void Rays +
    home Stalkers + 5:00 Natural Nexus transition
"""
from __future__ import annotations

from ares import AresBot
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    AMove,
    KeepUnitSafe,
    PathUnitToTarget,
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
from ares.consts import WORKER_TYPES, UnitRole, UnitTreeQueryType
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
from sc2.units import Units

from bot.combat.air_combat import AirCombat
from bot.combat.base_combat import BaseCombat
from bot.combat.ground_range_combat import GroundRangeCombat
from bot.combat.probe_proxy_builder import ProbeProxyBuilder
from bot.consts import COMMON_UNIT_IGNORE_TYPES, PROXY_DOUBLE_ORACLE_PLAN
from bot.openings.opening_base import OpeningBase


class ProxyDoubleOracle(OpeningBase):
    probe_proxy_builder: BaseCombat
    _air_combat: BaseCombat
    _ground_combat: BaseCombat

    def __init__(self) -> None:
        super().__init__()
        self._begin_proxy: bool = False
        self._proxy_location: Point2 = Point2((0, 0))
        self._primary_builder_tag: int = 0
        self._oracles_built: int = 0
        self._recharging_tags: set[int] = set()
        self._raid_idx: dict[int, int] = {}
        self._stasis_cd: dict[int, float] = {}
        self._pair_released: bool = False

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        enemy_third = ai.mediator.get_enemy_third
        enemy_main = ai.enemy_start_locations[0]
        if enemy_third is not None:
            self._proxy_location = Point2(cy_towards(enemy_third, enemy_main, 2.0))
        else:
            self._proxy_location = Point2(
                cy_towards(enemy_main, ai.game_info.map_center, 22.0)
            )
        self.probe_proxy_builder = ProbeProxyBuilder(ai, ai.config, ai.mediator)
        self._air_combat = AirCombat(ai, ai.config, ai.mediator)
        self._ground_combat = GroundRangeCombat(ai, ai.config, ai.mediator)

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id == UnitTypeId.ORACLE:
            self._oracles_built += 1
        if unit.type_id in {
            UnitTypeId.ORACLE,
            UnitTypeId.VOIDRAY,
            UnitTypeId.TEMPEST,
            UnitTypeId.STALKER,
            UnitTypeId.ZEALOT,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    def on_unit_destroyed(self, unit_tag: int) -> None:
        if unit_tag == self._primary_builder_tag:
            self._primary_builder_tag = 0
        self._recharging_tags.discard(unit_tag)

    async def on_step(self) -> None:
        if not self._begin_proxy and any(
            s.build_progress > 0.45
            for s in self.ai.mediator.get_own_structures_dict[UnitTypeId.GATEWAY]
        ):
            self._begin_proxy = True

        if not self.ai.build_order_runner.build_completed and (
            self.ai.time >= 115.0
            or bool(self.ai.mediator.get_main_ground_threats_near_townhall)
        ):
            self.ai.build_order_runner.set_build_completed()

        if self._begin_proxy and self.ai.time < 320.0:
            proxy_probes = self._handle_proxy_probe_assignment(1, self._proxy_location)
            if proxy_probes:
                await self._handle_proxy_construction(proxy_probes)

        if self.ai.build_order_runner.build_completed:
            self._morph_warpgates()
            self._direct_upgrades()
            self._macro()
            self._chrono_boosts(
                {
                    UnitTypeId.STARGATE,
                    UnitTypeId.CYBERNETICSCORE,
                    UnitTypeId.GATEWAY,
                }
            )
            self._heal_structures(
                {UnitTypeId.STARGATE, UnitTypeId.PYLON, UnitTypeId.SHIELDBATTERY}
            )

        self._micro()

    def _morph_warpgates(self) -> None:
        if UpgradeId.WARPGATERESEARCH not in self.ai.state.upgrades:
            return
        for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
            if gate.is_powered:
                gate(AbilityId.MORPH_WARPGATE)

    def _direct_upgrades(self) -> None:
        if (
            UpgradeId.WARPGATERESEARCH not in self.ai.state.upgrades
            and self.ai.already_pending_upgrade(UpgradeId.WARPGATERESEARCH) == 0
            and self.ai.can_afford(UpgradeId.WARPGATERESEARCH)
            and self.ai.time >= 150.0
        ):
            for core in self.ai.structures(UnitTypeId.CYBERNETICSCORE).ready.idle:
                if core.is_powered:
                    core.research(UpgradeId.WARPGATERESEARCH)
                    break

    async def _handle_proxy_construction(self, proxy_probes: Units) -> None:
        if not self._primary_builder_tag and proxy_probes:
            self._primary_builder_tag = cy_closest_to(
                self._proxy_location, proxy_probes
            ).tag

        idle_sgs = [
            s
            for s in self.ai.mediator.get_own_structures_dict[UnitTypeId.STARGATE]
            if s.is_ready and s.is_idle and s.is_powered
        ]
        # Never block Stargate #2 for an idle Stargate #1 until we have 2 Stargates started!
        num_sgs = len(self.ai.mediator.get_own_structures_dict[UnitTypeId.STARGATE]) + int(
            self.ai.already_pending(UnitTypeId.STARGATE)
        )
        if idle_sgs and num_sgs >= 2 and self.ai.minerals < 275:
            next_item = None
        else:
            next_item = self._next_build_target(
                PROXY_DOUBLE_ORACLE_PLAN, self._proxy_location
            )

        build_loc: Point2 | None = None
        if worker := self.ai.unit_tag_dict.get(self._primary_builder_tag):
            if (
                next_item is not None
                and self.ai.tech_requirement_progress(next_item) >= 0.99
                and cy_distance_to_squared(worker.position, self._proxy_location) < 169.0
            ):
                build_loc = await self.ai.find_placement(
                    building=next_item, near=self._proxy_location
                )

        self.probe_proxy_builder.execute(
            proxy_probes,
            target=self._proxy_location,
            primary_builder_tag=self._primary_builder_tag,
            next_item_to_build=next_item,
            build_location=build_loc,
        )

    def _macro(self) -> None:
        macro = MacroPlan()
        own_structs = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        transition = self.ai.time >= 300.0

        # 1. Supply hygiene
        macro.add(
            AutoSupply(
                base_location=self._macro_location, return_true_if_supply_required=True
            )
        )

        # 2. Tight 20-Probe 1-base economy -> 44 Probes on 2 bases past 5:00
        worker_cap = min(44, max(22, self.ai.townhalls.amount * 20)) if transition else 21
        macro.add(BuildWorkers(worker_cap))

        core_ready = any(s.is_ready for s in own_structs[UnitTypeId.CYBERNETICSCORE])
        if (
            not own_structs[UnitTypeId.CYBERNETICSCORE]
            and not self.ai.already_pending(UnitTypeId.CYBERNETICSCORE)
            and self.ai.structures(UnitTypeId.GATEWAY).ready
        ):
            macro.add(TechUp(UnitTypeId.CYBERNETICSCORE, self._macro_location))

        # 3. Direct Stargate production: 3 Oracles FIRST (2 simultaneous @ 3:15!), then Void Rays!
        saving_for_sg = False
        pending_oracles = int(cy_unit_pending(self.ai, UnitTypeId.ORACLE))
        cur_oracles = len(own_army[UnitTypeId.ORACLE]) + pending_oracles
        want_more_oracles = self._oracles_built + pending_oracles < 3 and cur_oracles < 3
        for sg in self.ai.structures(UnitTypeId.STARGATE).ready.idle:
            if not sg.is_powered:
                continue
            if want_more_oracles:
                if self.ai.can_afford(UnitTypeId.ORACLE):
                    sg.train(UnitTypeId.ORACLE)
                    cur_oracles += 1
                    pending_oracles += 1
                    want_more_oracles = (
                        self._oracles_built + pending_oracles < 3 and cur_oracles < 3
                    )
                else:
                    saving_for_sg = True
            elif self.ai.structures(UnitTypeId.FLEETBEACON).ready and self.ai.can_afford(
                UnitTypeId.TEMPEST
            ):
                sg.train(UnitTypeId.TEMPEST)
            elif self.ai.can_afford(UnitTypeId.VOIDRAY):
                sg.train(UnitTypeId.VOIDRAY)
            elif self.ai.vespene >= 100 and self.ai.minerals < 250:
                saving_for_sg = True

        # Fallback: if proxy was found/killed past 2:45, drop Stargate at home
        if (
            core_ready
            and self.ai.time >= 165.0
            and not own_structs[UnitTypeId.STARGATE]
            and not self.ai.already_pending(UnitTypeId.STARGATE)
        ):
            macro.add(TechUp(UnitTypeId.STARGATE, self._macro_location))

        # 4. Home Shield Battery for safety against counterattacks
        if (
            core_ready
            and self.ai.time >= 165.0
            and not own_structs[UnitTypeId.SHIELDBATTERY]
            and not self.ai.already_pending(UnitTypeId.SHIELDBATTERY)
            and not saving_for_sg
        ):
            macro.add(
                BuildStructure(
                    base_location=self._macro_location,
                    structure_id=UnitTypeId.SHIELDBATTERY,
                    static_defence=True,
                    to_count=1,
                )
            )

        # 5. Transition macro past 5:00
        if transition:
            if (
                self.ai.townhalls.amount + self.ai.already_pending(UnitTypeId.NEXUS) < 2
                and self.ai.minerals >= 400
            ):
                macro.add(ExpansionController(to_count=2, can_afford_check=True))
            if len(self.ai.gas_buildings) < min(self.ai.townhalls.ready.amount * 2, 4):
                macro.add(
                    GasBuildingController(
                        to_count=min(self.ai.townhalls.ready.amount * 2, 4)
                    )
                )
            if (
                any(s.is_ready for s in own_structs[UnitTypeId.STARGATE])
                and not own_structs[UnitTypeId.FLEETBEACON]
                and not self.ai.already_pending(UnitTypeId.FLEETBEACON)
                and self.ai.time >= 360.0
            ):
                macro.add(TechUp(UnitTypeId.FLEETBEACON, self._macro_location))

        # 6. Home Gateway defense (Stalkers + Zealots) when Stargates aren't waiting for resources
        if core_ready and not saving_for_sg and (
            self.ai.minerals >= 225
            or bool(self.ai.mediator.get_main_ground_threats_near_townhall)
        ):
            comp = {
                UnitTypeId.STALKER: {"proportion": 0.70, "priority": 0},
                UnitTypeId.ZEALOT: {"proportion": 0.30, "priority": 1},
            }
            macro.add(
                SpawnController(
                    army_composition_dict=comp,
                    freeflow_mode=self.ai.minerals >= 350,
                    spawn_target=self._macro_location,
                )
            )

        self.ai.register_behavior(macro)

    def _raid_targets(self) -> list[Point2]:
        enemy_main = self.ai.enemy_start_locations[0]
        enemy_nat = self.ai.mediator.get_enemy_nat
        static_aa = [
            s
            for s in self.ai.enemy_structures
            if s.type_id
            in {
                UnitTypeId.SPORECRAWLER,
                UnitTypeId.MISSILETURRET,
                UnitTypeId.PHOTONCANNON,
            }
        ]
        cands: list[Point2] = []
        for pt in (enemy_main, enemy_nat, self.ai.mediator.get_enemy_third):
            if pt is not None and not any(
                cy_distance_to_squared(pt, c) < 64.0 for c in cands
            ):
                cands.append(pt)
        safe = [
            pt
            for pt in cands
            if not any(cy_distance_to_squared(pt, aa.position) < 100.0 for aa in static_aa)
        ]
        return safe or cands

    def _micro(self) -> None:
        own_army = self.ai.mediator.get_own_army_dict
        oracles = list(own_army[UnitTypeId.ORACLE])
        heavy_air = list(own_army[UnitTypeId.VOIDRAY]) + list(
            own_army[UnitTypeId.TEMPEST]
        )
        ground = list(own_army[UnitTypeId.STALKER]) + list(own_army[UnitTypeId.ZEALOT])

        # Wait until BOTH initial Oracles are ready (~3:15-3:25) so they hit simultaneously!
        if not self._pair_released and (len(oracles) >= 2 or self.ai.time >= 215.0):
            self._pair_released = True

        air_grid = self.ai.mediator.get_air_grid
        air_avoid = self.ai.mediator.get_air_avoidance_grid
        ready_bats = [
            s
            for s in self.ai.structures(UnitTypeId.SHIELDBATTERY).ready
            if s.is_powered and s.energy >= 10
        ]
        raid_pts = self._raid_targets()

        # 1. Synchronized Double-Oracle Worker-Delete Micro
        for idx, ora in enumerate(oracles):
            if ora.is_using_ability(AbilityId.BUILD_STASISTRAP):
                continue
            beam_on = ora.has_buff(BuffId.ORACLEWEAPON)
            near_aa = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory
                and e.can_attack_air
                and cy_distance_to_squared(ora.position, e.position) < 81.0
            ]
            near_static_aa = [
                s
                for s in self.ai.enemy_structures
                if s.type_id
                in {
                    UnitTypeId.SPORECRAWLER,
                    UnitTypeId.MISSILETURRET,
                    UnitTypeId.PHOTONCANNON,
                }
                and cy_distance_to_squared(ora.position, s.position) < 81.0
            ]
            aa_threat = len(near_aa) + len(near_static_aa) * 2
            near_workers = [
                e
                for e in self.ai.enemy_units
                if e.type_id in WORKER_TYPES
                and not e.is_memory
                and not e.is_snapshot
                and cy_distance_to_squared(ora.position, e.position) < 64.0
            ]
            near_light = [
                e
                for e in self.ai.enemy_units
                if not e.is_flying
                and not e.is_memory
                and not e.is_structure
                and e.is_light
                and cy_distance_to_squared(ora.position, e.position) < 49.0
            ]

            if ora.shield_percentage < 0.42:
                self._recharging_tags.add(ora.tag)
            elif ora.shield_percentage >= 0.88:
                self._recharging_tags.discard(ora.tag)

            if beam_on and (
                (not near_workers and not near_light)
                or ora.energy < 14
                or ora.shield_percentage < 0.42
                or aa_threat >= 4
            ):
                ora(AbilityId.BEHAVIOR_PULSARBEAMOFF)
                continue

            if ora.tag in self._recharging_tags or aa_threat >= 4:
                retreat_pos = (
                    cy_closest_to(ora.position, ready_bats).position
                    if ready_bats
                    else self._proxy_location
                )
                m = CombatManeuver()
                m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
                m.add(KeepUnitSafe(unit=ora, grid=air_grid))
                m.add(
                    PathUnitToTarget(
                        ora, air_grid, retreat_pos, success_at_distance=3.5, sense_danger=True
                    )
                )
                self.ai.register_behavior(m)
                continue

            if not self._pair_released:
                m = CombatManeuver()
                m.add(
                    PathUnitToTarget(
                        ora,
                        air_grid,
                        self._proxy_location,
                        success_at_distance=3.0,
                        sense_danger=True,
                    )
                )
                self.ai.register_behavior(m)
                continue

            # Worker massacre!
            if (near_workers or near_light) and (beam_on or ora.energy >= 35):
                if not beam_on:
                    ora(AbilityId.BEHAVIOR_PULSARBEAMON)
                    continue
                targets = near_workers or near_light
                pick = min(targets, key=lambda w: w.health + w.shield)
                ora.attack(pick)
                continue

            # Rotate between enemy mineral lines
            r_idx = self._raid_idx.get(ora.tag, 0) % len(raid_pts)
            raid_pos = raid_pts[r_idx]
            if cy_distance_to_squared(ora.position, raid_pos) < 81.0:
                if (
                    ora.energy >= 50
                    and not beam_on
                    and aa_threat <= 1
                    and self.ai.time >= self._stasis_cd.get(ora.tag, 0.0)
                    and self.ai.in_placement_grid(ora.position)
                ):
                    ora(AbilityId.BUILD_STASISTRAP, ora.position)
                    self._stasis_cd[ora.tag] = self.ai.time + 10.0
                    continue
                self._raid_idx[ora.tag] = (r_idx + 1) % len(raid_pts)
                raid_pos = raid_pts[self._raid_idx[ora.tag]]

            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=ora, grid=air_avoid))
            m.add(
                PathUnitToTarget(
                    ora, air_grid, raid_pos, success_at_distance=4.0, sense_danger=True
                )
            )
            self.ai.register_behavior(m)

        # 2. Proxy Void Rays / Tempests follow-up
        if heavy_air:
            center = Point2(cy_center(heavy_air))
            close_enemy = self.ai.mediator.get_units_in_range(
                start_points=[center],
                distances=14.0,
                query_tree=UnitTreeQueryType.AllEnemy,
            )[0].filter(lambda u: u.type_id not in COMMON_UNIT_IGNORE_TYPES)
            self._air_combat.execute(
                units=heavy_air, all_close_enemy=close_enemy, target=self.attack_target
            )

        # 3. Home Stalkers/Zealots defend main ramp or push once Void Rays lead
        if ground:
            home_threats = self.ai.mediator.get_main_ground_threats_near_townhall
            g_tgt = (
                Point2(cy_center(home_threats))
                if home_threats
                else (self.attack_target if len(heavy_air) >= 2 else self._macro_location)
            )
            self._ground_combat.execute(ground, target=g_tgt)
