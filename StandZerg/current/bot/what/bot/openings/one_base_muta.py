import numpy as np
from ares import AresBot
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
from ares.consts import (
    ALL_STRUCTURES,
    LOSS_MARGINAL_OR_WORSE,
    VICTORY_CLOSE_OR_BETTER,
    EngagementResult,
    UnitRole,
    UnitTreeQueryType,
)
from ares.managers.squad_manager import UnitSquad
from cython_extensions import (
    cy_center,
    cy_dijkstra,
    cy_distance_to_squared,
    cy_unit_pending,
)
from cython_extensions.dijkstra import DijkstraPathing
from loguru import logger
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.combat.healing_mutas import HealingMutas
from bot.combat.mutas_combat import MutasCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES
from bot.openings.opening_base import OpeningBase
from bot.openings.ultras import Ultras

STATIC_DEFENCE: set[UnitTypeId] = {
    UnitTypeId.BUNKER,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.SPINECRAWLER,
    UnitTypeId.PHOTONCANNON,
}


class OneBaseMuta(OpeningBase):
    SQUAD_ENGAGE_THRESHOLD: set[EngagementResult] = VICTORY_CLOSE_OR_BETTER
    SQUAD_DISENGAGE_THRESHOLD: set[EngagementResult] = LOSS_MARGINAL_OR_WORSE

    MUTA_MIN_HEALTH_PERC: float = 0.65

    _mutas_combat: BaseCombat
    _healing_mutas: BaseCombat
    _ultras: OpeningBase

    def __init__(self):
        super().__init__()

        self._squad_id_to_engage_tracker: dict = dict()
        self._transitioned: bool = False
        self._harass_index: int = 0
        self._harass_stall_start: float = 0.0

    @property
    def _need_anti_reaper_lings(self) -> bool:
        """Phobos lesson: 2 Reapers killed 25 drones when OneBaseMuta had 0 Zerglings."""
        if (
            self.ai.enemy_race != Race.Terran
            or self.ai.structures(UnitTypeId.SPIRE).ready
            or not self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
        ):
            return False
        lings = len(self.ai.mediator.get_own_army_dict[UnitTypeId.ZERGLING]) + int(
            cy_unit_pending(self.ai, UnitTypeId.ZERGLING)
        )
        return lings < 4

    @property
    def army_comp(self) -> dict:
        if self._need_anti_reaper_lings:
            return {
                UnitTypeId.ZERGLING: {"proportion": 1.0, "priority": 0},
            }
        early_rush: bool = bool(
            not self.ai.structures(UnitTypeId.SPIRE).ready
            and (
                self.ai.mediator.get_did_enemy_rush
                or self.ai.mediator.get_main_ground_threats_near_townhall
            )
            and len(self.ai.mediator.get_own_army_dict[UnitTypeId.ZERGLING]) < 10
        )
        if early_rush:
            return {
                UnitTypeId.ZERGLING: {"proportion": 0.75, "priority": 0},
                UnitTypeId.QUEEN: {"proportion": 0.25, "priority": 1},
            }
        if len(self.ai.mediator.get_own_army_dict[UnitTypeId.QUEEN]) > 0:
            return {
                UnitTypeId.MUTALISK: {"proportion": 1.0, "priority": 0},
            }
        else:
            return {
                UnitTypeId.MUTALISK: {"proportion": 0.9, "priority": 0},
                UnitTypeId.QUEEN: {"proportion": 0.1, "priority": 1},
            }

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._mutas_combat = MutasCombat(ai, ai.config, ai.mediator)
        self._healing_mutas = HealingMutas(ai, ai.config, ai.mediator)

        self._ultras = Ultras()
        await self._ultras.on_start(ai)

    async def on_step(self, target: Point2 | None = None) -> None:
        self._micro(target)
        if not self._transitioned and self.ai.build_order_runner.build_completed:
            from bot.iwsp_helpers import iwsp_aggression_supply_target

            ultra_supply_target = iwsp_aggression_supply_target(self.ai, 46.0)
            if self.ai.supply_army >= ultra_supply_target:
                logger.info(f"{self.ai.time_formatted} - Transitioning to ultras")
                self._transitioned = True
            self._macro()
        elif self._transitioned:
            await self._ultras.on_step(target)

        if self.ai.state.game_loop % 8 == 0:
            spawn: Point2 = self.ai.start_location
            for ol in self.ai.mediator.get_own_army_dict[UnitTypeId.OVERLORD]:
                if cy_distance_to_squared(ol.position, spawn) > 25.0:
                    ol.move(spawn)

        if not self.ai.build_order_runner.build_completed and self.ai.minerals > 350:
            self.ai.build_order_runner.set_build_completed()

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id == UnitTypeId.MUTALISK:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.HARASSING_MUTAS)

        if self._transitioned:
            self._ultras.on_unit_created(unit)

    def _macro(self) -> None:
        num_non_gatherers: int = len(
            self.ai.mediator.get_units_from_roles(
                roles={UnitRole.ATTACKING, UnitRole.HARASSING},
                unit_type=UnitTypeId.DRONE,
            )
        )
        num_gatherers: int = len(
            self.ai.mediator.get_units_from_role(role=UnitRole.GATHERING)
        )
        macro_plan: MacroPlan = MacroPlan()

        skip_supply: bool = num_gatherers < 6 and self.ai.supply_left > 0
        if not skip_supply:
            macro_plan.add(AutoSupply(self.ai.start_location))
        if self.ai.townhalls(UnitTypeId.LAIR) or self._need_anti_reaper_lings or (
            self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and (
                self.ai.mediator.get_did_enemy_rush
                or self.ai.mediator.get_main_ground_threats_near_townhall
            )
        ):
            macro_plan.add(
                SpawnController(
                    army_composition_dict=self.army_comp, freeflow_mode=True
                )
            )

        # Phobos lesson: blind ~4:05 Spore Crawler vs Terran shuts down 4:34 Cloak Banshees
        if (
            self.ai.enemy_race == Race.Terran
            and self.ai.time >= 245.0
            and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready
            and self.ai.workers.amount >= 12
            and self.ai.structures(UnitTypeId.SPORECRAWLER).amount
            + self.ai.already_pending(UnitTypeId.SPORECRAWLER)
            < 1
            and self.ai.units(UnitTypeId.OVERSEER).amount
            + self.ai.already_pending(UnitTypeId.OVERSEER)
            < 1
        ):
            macro_plan.add(
                BuildStructure(
                    base_location=self.ai.start_location,
                    structure_id=UnitTypeId.SPORECRAWLER,
                    static_defence=True,
                    to_count=1,
                )
            )

        if self.ai.minerals >= 150:
            macro_plan.add(
                TechUp(
                    desired_tech=UnitTypeId.LAIR,
                    base_location=self.ai.start_location,
                )
            )
        macro_plan.add(
            TechUp(
                desired_tech=UnitTypeId.SPIRE,
                base_location=self.ai.start_location,
            )
        )
        macro_plan.add(
            BuildWorkers(
                to_count=16 + num_non_gatherers
                if len(self.ai.townhalls) < 2
                else min(80, len(self.ai.townhalls) * 22)
            )
        )
        if self.ai.supply_army >= 10 and self.ai.minerals >= 250:
            macro_plan.add(ExpansionController(to_count=16))
        if num_gatherers > 11 and self.ai.structures(UnitTypeId.SPAWNINGPOOL):
            macro_plan.add(GasBuildingController(to_count=32))
        self.ai.register_behavior(macro_plan)

    def _micro(self, attack_target: Point2 = None) -> None:
        from bot.iwsp_helpers import iwsp_retreat_hp_threshold

        ground_enemy = self.ai.mediator.get_main_ground_threats_near_townhall
        air_enemy = self.ai.mediator.get_main_air_threats_near_townhall
        base_threats = [
            u
            for u in self.ai.enemy_units
            if u.type_id not in COMMON_UNIT_IGNORE_TYPES
            and not u.is_memory
            and any(
                cy_distance_to_squared(u.position, th.position) < 324.0
                for th in self.ai.townhalls
            )
        ]
        defending_base: bool = bool(ground_enemy or air_enemy or base_threats)

        for muta in self.ai.mediator.get_own_army_dict[UnitTypeId.MUTALISK]:
            if defending_base:
                # Commit to defending our base; only peel off near death
                muta_retreat_hp = 0.25
            else:
                muta_retreat_hp = max(
                    self.MUTA_MIN_HEALTH_PERC * 0.75,
                    iwsp_retreat_hp_threshold(
                        self.ai,
                        muta,
                        self.ai.enemy_units,
                        has_heal_or_shield=True,
                        is_air_harasser=True,
                    ),
                )
            if muta.health_percentage < muta_retreat_hp:
                self.ai.mediator.assign_role(tag=muta.tag, role=UnitRole.HEALING)
            else:
                self.ai.mediator.assign_role(
                    tag=muta.tag, role=UnitRole.HARASSING_MUTAS
                )

        muta_target: Point2
        if ground_enemy:
            muta_target = Point2(cy_center(ground_enemy))
        elif air_enemy:
            muta_target = Point2(cy_center(air_enemy))
        elif base_threats:
            muta_target = Point2(cy_center(base_threats))
        else:
            muta_target = self._pick_harass_target(
                self.ai.mediator.get_own_army_dict[UnitTypeId.MUTALISK]
            )
        grid: np.ndarray = self.ai.mediator.get_air_grid
        if not self._transitioned:
            for ling in self.ai.mediator.get_own_army_dict[UnitTypeId.ZERGLING]:
                ling_target = (
                    muta_target
                    if defending_base
                    else self.ai.main_base_ramp.top_center
                )
                if cy_distance_to_squared(ling.position, ling_target) > 9.0:
                    ling.attack(ling_target)
        self._handle_muta_squads(
            UnitRole.HARASSING_MUTAS,
            muta_target,
            self._mutas_combat,
            grid,
            defending_base=defending_base,
        )
        self._handle_muta_squads(
            UnitRole.HEALING,
            self.ai.start_location,
            self._healing_mutas,
            grid,
            defending_base=False,
        )

    def _pick_harass_target(self, mutas: list[Unit]) -> Point2:
        """Rotates Mutalisks across enemy bases, remaining structures, and expansions
        so squads never stall circling an empty or heavily-guarded main."""
        enemy_main: Point2 = self.ai.enemy_start_locations[0]
        candidates: list[Point2] = []

        # 1. Known enemy structures (prioritize townhalls, then any other buildings)
        enemy_structs = [
            s for s in self.ai.enemy_structures if s.type_id not in COMMON_UNIT_IGNORE_TYPES
        ]
        if enemy_structs:
            for s in sorted(
                enemy_structs,
                key=lambda x: cy_distance_to_squared(x.position, enemy_main),
            ):
                if not any(cy_distance_to_squared(s.position, c) < 64.0 for c in candidates):
                    candidates.append(s.position)

        # 2. Always include enemy main & natural + nearest expansion locations as fallback
        for pt in (enemy_main, self.ai.mediator.get_enemy_nat):
            if not any(cy_distance_to_squared(pt, c) < 64.0 for c in candidates):
                candidates.append(pt)

        if not enemy_structs:
            # Hunt unscouted expansions when all known structures are gone
            exps = sorted(
                self.ai.expansion_locations_list,
                key=lambda p: cy_distance_to_squared(p, enemy_main),
            )
            for exp in exps[:6]:
                if not any(cy_distance_to_squared(exp, c) < 64.0 for c in candidates):
                    candidates.append(exp)

        if not candidates:
            return enemy_main

        self._harass_index %= len(candidates)
        target: Point2 = candidates[self._harass_index]

        if mutas and len(candidates) > 1:
            muta_center = Point2(cy_center(mutas))
            dist_sq = cy_distance_to_squared(muta_center, target)
            if dist_sq < 144.0:
                near_enemies = self.ai.mediator.get_units_in_range(
                    start_points=[target],
                    distances=12.0,
                    query_tree=UnitTreeQueryType.AllEnemy,
                    return_as_dict=False,
                )[0].filter(
                    lambda u: u.type_id not in COMMON_UNIT_IGNORE_TYPES
                    and not u.is_memory
                )
                if not near_enemies:
                    # Cleared this spot -> immediately rotate to next target
                    self._harass_index = (self._harass_index + 1) % len(candidates)
                    self._harass_stall_start = 0.0
                    target = candidates[self._harass_index]
                else:
                    # If stuck hovering outside AA at the same spot > 10s, rotate!
                    if self._harass_stall_start <= 0.0:
                        self._harass_stall_start = self.ai.time
                    elif self.ai.time - self._harass_stall_start > 10.0:
                        self._harass_index = (self._harass_index + 1) % len(candidates)
                        self._harass_stall_start = 0.0
                        target = candidates[self._harass_index]
            else:
                self._harass_stall_start = 0.0

        return target

    def _handle_muta_squads(
        self,
        role: UnitRole,
        target: Point2,
        combat_class: BaseCombat,
        grid: np.ndarray,
        defending_base: bool = False,
    ) -> None:
        squads: list[UnitSquad] = self.ai.mediator.get_squads(
            role=role, squad_radius=7.5
        )

        if len(squads) == 0:
            return

        pos_of_main_squad: Point2 = self.ai.mediator.get_position_of_main_squad(
            role=role
        )
        if not self.ai.townhalls:
            retreat_targets = [self.ai.start_location]
        else:
            retreat_targets = [th.position for th in self.ai.townhalls]

        retreat_priorities = np.array(
            [-(grid[pos.rounded] * 2.5) for pos in retreat_targets]
        )
        retreat_pathing: DijkstraPathing = cy_dijkstra(
            cost=grid,
            targets=np.array(retreat_targets, dtype=np.intp),
            priorities=retreat_priorities,
            checks_enabled=False,
        )

        targets: list[Point2] = [target]
        targets.extend(
            [
                u.position
                for u in self.ai.all_enemy_units
                if u.type_id not in COMMON_UNIT_IGNORE_TYPES
            ]
        )
        attack_priorities = np.array([-(grid[pos.rounded] * 2.5) for pos in targets])
        attack_pathing: DijkstraPathing = cy_dijkstra(
            cost=grid,
            targets=np.array(targets, dtype=np.intp),
            priorities=attack_priorities,
            checks_enabled=False,
        )

        for squad in squads:
            everything_near_squad: Units = (
                self.ai.mediator.get_units_in_range(
                    start_points=[squad.squad_position],
                    distances=16.0,
                    query_tree=UnitTreeQueryType.AllEnemy,
                    return_as_dict=False,
                )[0]
            ).filter(
                lambda u: (
                    u.type_id not in COMMON_UNIT_IGNORE_TYPES
                    or u.type_id == UnitTypeId.MULE
                )
                and (not u.is_cloaked or u.is_cloaked and u.is_revealed)
            )
            close_enemy_units_only: Units = everything_near_squad.filter(
                lambda u: u.type_id not in ALL_STRUCTURES
            )
            further_enemies_near_squad: Units = self.ai.mediator.get_units_in_range(
                start_points=[squad.squad_position],
                distances=20.0,
                query_tree=UnitTreeQueryType.AllEnemy,
                return_as_dict=False,
            )[0]

            combat_class.execute(
                squad.squad_units,
                close_enemies=everything_near_squad,
                close_enemy_units_only=close_enemy_units_only,
                further_enemies_near_squad=further_enemies_near_squad,
                target=target,
                squad_position=squad.squad_position,
                grid=grid,
                main_squad=squad.main_squad,
                attack_pathing=attack_pathing,
                retreat_pathing=retreat_pathing,
                pos_of_main_squad=pos_of_main_squad,
                squad_tags=squad.tags,
                defending_base=defending_base,
            )
