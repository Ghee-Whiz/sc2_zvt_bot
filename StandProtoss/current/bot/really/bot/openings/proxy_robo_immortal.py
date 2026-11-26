"""
bot/really/bot/openings/proxy_robo_immortal.py
Proxy Robotics Facility Immortal + Stalker + Shield Battery Containment All-In:
  - Builds hidden Proxy Pylon -> Proxy Robo -> Shield Batteries -> 2 Proxy Gateways
    right outside the enemy 3rd / natural ramp
  - Chrono-boosts Immortals nonstop (Immortal #1 pops ~3:15!) to crush Phobos Cyclones,
    StandTerran Bunkers/Tanks, and negativeZer0 PvP Gate/Robo armies
  - Hurt Immortals & Stalkers automatically peel back to powered proxy Shield Batteries
    to recharge to >=80% shields and re-engage -> virtually unkillable push
  - Clean 5:30 macro transition (Natural Nexus + Blink/Charge + 2nd Robo) if enemy holds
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
from ares.consts import UnitRole
from cython_extensions import (
    cy_center,
    cy_closest_to,
    cy_distance_to_squared,
    cy_towards,
    cy_unit_pending,
)
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.combat.ground_range_combat import GroundRangeCombat
from bot.combat.probe_proxy_builder import ProbeProxyBuilder
from bot.consts import COMMON_UNIT_IGNORE_TYPES, PROXY_ROBO_PLAN
from bot.openings.opening_base import OpeningBase


class ProxyRoboImmortal(OpeningBase):
    probe_proxy_builder: BaseCombat
    _ground_combat: BaseCombat

    def __init__(self) -> None:
        super().__init__()
        self._begin_proxy: bool = False
        self._proxy_location: Point2 = Point2((0, 0))
        self._primary_builder_tag: int = 0
        self._recharging_tags: set[int] = set()
        self._push_started: bool = False

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        enemy_third = ai.mediator.get_enemy_third
        enemy_nat = ai.mediator.get_enemy_nat or ai.enemy_start_locations[0]
        if enemy_third is not None:
            self._proxy_location = Point2(cy_towards(enemy_third, enemy_nat, 4.0))
        else:
            self._proxy_location = Point2(
                cy_towards(enemy_nat, ai.game_info.map_center, 14.0)
            )
        self.probe_proxy_builder = ProbeProxyBuilder(ai, ai.config, ai.mediator)
        self._ground_combat = GroundRangeCombat(ai, ai.config, ai.mediator)

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id in {
            UnitTypeId.IMMORTAL,
            UnitTypeId.STALKER,
            UnitTypeId.ZEALOT,
            UnitTypeId.ADEPT,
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
            self.ai.time >= 120.0
            or bool(self.ai.mediator.get_main_ground_threats_near_townhall)
        ):
            self.ai.build_order_runner.set_build_completed()

        if self._begin_proxy and self.ai.time < 340.0:
            proxy_probes = self._handle_proxy_probe_assignment(1, self._proxy_location)
            if proxy_probes:
                await self._handle_proxy_construction(proxy_probes)

        if self.ai.build_order_runner.build_completed:
            self._morph_warpgates()
            self._direct_upgrades()
            self._macro()
            self._chrono_boosts(
                {
                    UnitTypeId.ROBOTICSFACILITY,
                    UnitTypeId.GATEWAY,
                    UnitTypeId.CYBERNETICSCORE,
                    UnitTypeId.TWILIGHTCOUNCIL,
                }
            )
            self._heal_structures(
                {
                    UnitTypeId.ROBOTICSFACILITY,
                    UnitTypeId.PYLON,
                    UnitTypeId.GATEWAY,
                    UnitTypeId.WARPGATE,
                    UnitTypeId.SHIELDBATTERY,
                }
            )

        self._micro()

    def _morph_warpgates(self) -> None:
        if UpgradeId.WARPGATERESEARCH not in self.ai.state.upgrades:
            return
        for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle:
            if gate.is_powered:
                gate(AbilityId.MORPH_WARPGATE)

    def _direct_upgrades(self) -> None:
        for struct_t, upg in (
            (UnitTypeId.CYBERNETICSCORE, UpgradeId.WARPGATERESEARCH),
            (UnitTypeId.TWILIGHTCOUNCIL, UpgradeId.BLINKTECH),
            (UnitTypeId.TWILIGHTCOUNCIL, UpgradeId.CHARGE),
        ):
            if (
                upg in self.ai.state.upgrades
                or self.ai.already_pending_upgrade(upg) > 0
                or not self.ai.can_afford(upg)
            ):
                continue
            for s in self.ai.structures(struct_t).ready.idle:
                if s.is_powered:
                    s.research(upg)
                    break

    async def _handle_proxy_construction(self, proxy_probes: Units) -> None:
        if not self._primary_builder_tag and proxy_probes:
            self._primary_builder_tag = cy_closest_to(
                self._proxy_location, proxy_probes
            ).tag

        idle_robo = any(
            r.is_ready and r.is_idle and r.is_powered
            for r in self.ai.mediator.get_own_structures_dict[
                UnitTypeId.ROBOTICSFACILITY
            ]
        )
        next_item = (
            None
            if idle_robo and self.ai.minerals < 375
            else self._next_build_target(PROXY_ROBO_PLAN, self._proxy_location)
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
        transition = self.ai.time >= 330.0

        # 1. Supply hygiene
        macro.add(
            AutoSupply(
                base_location=self._macro_location, return_true_if_supply_required=True
            )
        )

        # 2. Workers: stay crisp 22 Probes on 1 base during push -> 48 on 2-3 bases in transition
        worker_cap = min(48, max(22, self.ai.townhalls.amount * 20)) if transition else 22
        macro.add(BuildWorkers(worker_cap))

        core_ready = any(s.is_ready for s in own_structs[UnitTypeId.CYBERNETICSCORE])
        if (
            not own_structs[UnitTypeId.CYBERNETICSCORE]
            and not self.ai.already_pending(UnitTypeId.CYBERNETICSCORE)
            and self.ai.structures(UnitTypeId.GATEWAY).ready
        ):
            macro.add(TechUp(UnitTypeId.CYBERNETICSCORE, self._macro_location))

        # 3. Direct Robo production: Nonstop Immortals (+1 Observer if cloak spotted!)
        enemy_state = getattr(self.ai, "_v2_enemy_state", None)
        cloak_spotted = bool(
            enemy_state is not None and enemy_state.cloak_threat_spotted
        )
        cur_obs = len(own_army[UnitTypeId.OBSERVER]) + int(
            cy_unit_pending(self.ai, UnitTypeId.OBSERVER)
        )
        saving_for_immortal = False
        for robo in self.ai.structures(UnitTypeId.ROBOTICSFACILITY).ready.idle:
            if not robo.is_powered:
                continue
            if cloak_spotted and cur_obs < 1:
                if self.ai.can_afford(UnitTypeId.OBSERVER):
                    robo.train(UnitTypeId.OBSERVER)
                    cur_obs += 1
            elif self.ai.can_afford(UnitTypeId.IMMORTAL):
                robo.train(UnitTypeId.IMMORTAL)
            elif self.ai.vespene >= 100 and self.ai.minerals < 275:
                saving_for_immortal = True

        # Fallback: if proxy Robo was sniped/blocked past 2:45, drop Robo at home
        if (
            core_ready
            and self.ai.time >= 165.0
            and not own_structs[UnitTypeId.ROBOTICSFACILITY]
            and not self.ai.already_pending(UnitTypeId.ROBOTICSFACILITY)
        ):
            macro.add(TechUp(UnitTypeId.ROBOTICSFACILITY, self._macro_location))

        # 4. Transition macro past 5:30
        if transition:
            if (
                self.ai.townhalls.amount + self.ai.already_pending(UnitTypeId.NEXUS) < 2
                and self.ai.minerals >= 400
            ):
                macro.add(ExpansionController(to_count=2, can_afford_check=True))
            if (
                core_ready
                and not own_structs[UnitTypeId.TWILIGHTCOUNCIL]
                and not self.ai.already_pending(UnitTypeId.TWILIGHTCOUNCIL)
            ):
                macro.add(TechUp(UnitTypeId.TWILIGHTCOUNCIL, self._macro_location))
            if len(self.ai.gas_buildings) < min(self.ai.townhalls.ready.amount * 2, 4):
                macro.add(GasBuildingController(to_count=min(self.ai.townhalls.ready.amount * 2, 4)))
            num_gates = (
                len(own_structs[UnitTypeId.GATEWAY])
                + len(own_structs[UnitTypeId.WARPGATE])
                + self.ai.already_pending(UnitTypeId.GATEWAY)
            )
            if num_gates < 5 and not saving_for_immortal and self.ai.minerals >= 150:
                macro.add(
                    BuildStructure(
                        base_location=self._macro_location,
                        structure_id=UnitTypeId.GATEWAY,
                        to_count=5,
                    )
                )

        # 5. Gateway units: Stalkers + Zealots warped right onto proxy Pylon!
        comp = {
            UnitTypeId.STALKER: {"proportion": 0.72, "priority": 0},
            UnitTypeId.ZEALOT: {"proportion": 0.28, "priority": 1},
        }
        if core_ready and not saving_for_immortal:
            proxy_pylons = [
                p
                for p in self.ai.structures(UnitTypeId.PYLON).ready
                if cy_distance_to_squared(p.position, self._proxy_location) < 324.0
            ]
            spawn_tgt = proxy_pylons[0].position if proxy_pylons else self._macro_location
            macro.add(
                SpawnController(
                    army_composition_dict=comp,
                    freeflow_mode=self.ai.minerals >= 350,
                    spawn_target=spawn_tgt,
                )
            )

        self.ai.register_behavior(macro)

    def _micro(self) -> None:
        own_army = self.ai.mediator.get_own_army_dict
        immortals = list(own_army[UnitTypeId.IMMORTAL])
        stalkers = list(own_army[UnitTypeId.STALKER])
        zealots = list(own_army[UnitTypeId.ZEALOT])
        observers = list(own_army[UnitTypeId.OBSERVER])

        if not self._push_started and (
            (len(immortals) >= 1 and len(stalkers) >= 2)
            or len(immortals) >= 2
            or self.ai.time >= 225.0
        ):
            self._push_started = True

        home_threats = [
            e
            for e in self.ai.mediator.get_main_ground_threats_near_townhall
            if e.type_id not in COMMON_UNIT_IGNORE_TYPES
        ]
        if home_threats and not self._push_started:
            target = Point2(cy_center(home_threats))
        elif self._push_started:
            target = self.attack_target
        else:
            target = self._proxy_location

        ready_bats = [
            s
            for s in self.ai.structures(UnitTypeId.SHIELDBATTERY).ready
            if s.is_powered and s.energy >= 10
        ]
        ground_grid = self.ai.mediator.get_ground_grid
        avoid_grid = self.ai.mediator.get_ground_avoidance_grid

        # Shield-Battery recharge micro for hurt Immortals & Stalkers!
        fight_ranged: list[Unit] = []
        for u in immortals + stalkers:
            if u.shield_percentage < 0.30 and ready_bats:
                self._recharging_tags.add(u.tag)
            elif u.shield_percentage >= 0.80 or not ready_bats:
                self._recharging_tags.discard(u.tag)

            if u.tag in self._recharging_tags and ready_bats:
                bat = cy_closest_to(u.position, ready_bats)
                if cy_distance_to_squared(u.position, bat.position) < 900.0:
                    m = CombatManeuver()
                    m.add(KeepUnitSafe(unit=u, grid=avoid_grid))
                    m.add(
                        PathUnitToTarget(
                            u, ground_grid, bat.position, success_at_distance=3.5
                        )
                    )
                    self.ai.register_behavior(m)
                    continue
            fight_ranged.append(u)

        if fight_ranged:
            self._ground_combat.execute(fight_ranged, target=target)

        for z in zealots:
            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=z, grid=avoid_grid))
            m.add(AMove(z, target))
            self.ai.register_behavior(m)

        if observers:
            air_grid = self.ai.mediator.get_air_grid
            anchor = Point2(cy_center(fight_ranged)) if fight_ranged else target
            for obs in observers:
                m = CombatManeuver()
                m.add(
                    PathUnitToTarget(
                        obs, air_grid, anchor, success_at_distance=3.0, sense_danger=True
                    )
                )
                self.ai.register_behavior(m)
