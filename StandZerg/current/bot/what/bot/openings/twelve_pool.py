"""
bot/what/bot/openings/twelve_pool.py
Pro-style 12-Pool Macro / Speedling Pressure -> seamless MacroLingHydra transition.

Hits at ~1:50-2:00 with 8-12 Zerglings (ZERO Drone pulls!) to:
  - Snipe Protoss Natural Nexus / unfinished wall (StandProtoss, negativeZer0)
  - Cancel Terran 1:31 Proxy Bunkers & kill SCVs, or punish greedy 2-base Terran
  - Punish Hatch-First Zerg (Atlas, Eris) before Speedlings or Queens exist

Expands cleanly to Natural + Queen + Gas behind the pressure and hands full
control to our battle-tested `MacroLingHydra` engine by 2:45 (165s).
"""
from __future__ import annotations

from ares import AresBot
from ares.behaviors.macro import AutoSupply, BuildWorkers, MacroPlan, SpawnController
from ares.consts import UnitRole
from cython_extensions import cy_closest_to, cy_distance_to_squared
from loguru import logger
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit

from bot.combat.speedling_combat import SpeedlingCombat
from bot.openings.macro_ling_hydra import MacroLingHydra
from bot.openings.opening_base import OpeningBase


class TwelvePool(OpeningBase):
    _ling_combat: SpeedlingCombat
    _macro_fallback: MacroLingHydra

    def __init__(self) -> None:
        super().__init__()
        self._transitioned: bool = False
        self._rush_tag_sent: bool = False

    @property
    def workers_per_gas(self) -> int:
        if self._transitioned:
            return self._macro_fallback.workers_per_gas
        return 3

    @property
    def army_comp(self) -> dict:
        if self._transitioned:
            return self._macro_fallback.army_comp
        return {UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0}}

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._ling_combat = SpeedlingCombat(ai, ai.config, ai.mediator)
        self._macro_fallback = MacroLingHydra()
        await self._macro_fallback.on_start(ai)

    def _should_transition(self) -> bool:
        if self.ai.time >= 165.0:
            return True
        if self.ai.build_order_runner.build_completed and (
            len(self.ai.townhalls) >= 2 or self.ai.supply_used >= 24
        ):
            return True
        return False

    async def on_step(self, target: Point2 | None = None) -> None:
        if not self._rush_tag_sent and self.ai.time > 6.0:
            await self.ai.chat_send("Tag: TwelvePool", team_only=True)
            self._rush_tag_sent = True

        if not self._transitioned and self._should_transition():
            self._transitioned = True
            self.ai.build_order_runner.set_build_completed()
            for u in self.ai.units:
                if u.type_id == UnitTypeId.ZERGLING:
                    self.ai.mediator.assign_role(
                        tag=u.tag, role=UnitRole.CONTROL_GROUP_TWO
                    )
            logger.info(
                f"{self.ai.time_formatted} - TwelvePool transitioning to MacroLingHydra"
            )

        if self._transitioned:
            await self._macro_fallback.on_step(target)
            return

        # Early 12-Pool micro: send Zerglings straight to proxy Bunkers/Cannons,
        # else enemy Natural (snipe Nexus/Hatchery/wall), else enemy Main!
        lings = list(self.ai.mediator.get_own_army_dict[UnitTypeId.ZERGLING])
        if lings:
            grid = self.ai.mediator.get_ground_grid
            proxy_threats = [
                s
                for s in self.ai.enemy_structures
                if not s.is_memory
                and s.type_id
                in {UnitTypeId.BUNKER, UnitTypeId.PHOTONCANNON, UnitTypeId.PYLON, UnitTypeId.BARRACKS}
                and cy_distance_to_squared(s.position, self.ai.start_location) <= 2025.0
            ]
            home_threats = self.ai.mediator.get_main_ground_threats_near_townhall
            if home_threats:
                rush_target = cy_closest_to(
                    self.ai.start_location, home_threats
                ).position
            elif proxy_threats:
                rush_target = cy_closest_to(
                    self.ai.start_location, proxy_threats
                ).position
            else:
                enemy_nat = self.ai.mediator.get_enemy_nat
                nat_structs = [
                    s
                    for s in self.ai.enemy_structures
                    if not s.is_memory
                    and cy_distance_to_squared(s.position, enemy_nat) <= 225.0
                ]
                rush_target = (
                    nat_structs[0].position
                    if nat_structs
                    else (
                        enemy_nat
                        if self.ai.time < 125.0
                        else self.ai.enemy_start_locations[0]
                    )
                )
            self._ling_combat.execute(
                lings, target=rush_target, grid=grid, engage=True
            )

        # Keep drones & lings flowing if build_order_runner finishes slightly before 165s
        if self.ai.build_order_runner.build_completed:
            macro = MacroPlan()
            macro.add(AutoSupply(self.ai.start_location))
            macro.add(BuildWorkers(to_count=18))
            macro.add(
                SpawnController(
                    army_composition_dict=self.army_comp, freeflow_mode=True
                )
            )
            self.ai.register_behavior(macro)

    def on_unit_created(self, unit: Unit) -> None:
        if self._transitioned:
            self._macro_fallback.on_unit_created(unit)
        elif unit.type_id == UnitTypeId.OVERLORD:
            self.ai.mediator.assign_role(
                tag=unit.tag, role=UnitRole.OVERLORD_CREEP_SPOTTER
            )
        elif unit.type_id == UnitTypeId.ZERGLING:
            self.ai.mediator.assign_role(
                tag=unit.tag, role=UnitRole.CONTROL_GROUP_TWO
            )
