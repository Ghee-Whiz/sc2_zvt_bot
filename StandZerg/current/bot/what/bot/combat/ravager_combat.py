from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Union

import numpy as np
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    ShootTargetInRange,
    UseAbility,
    KeepUnitSafe,
)
from ares.behaviors.combat.individual.auto_use_aoe_ability import AutoUseAOEAbility
from ares.managers.manager_mediator import ManagerMediator
from cython_extensions import cy_attack_ready, cy_closest_to, cy_distance_to_squared, cy_towards
from cython_extensions.dijkstra import DijkstraPathing
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from ares.consts import ALL_STRUCTURES

from bot.combat.base_combat import BaseCombat

if TYPE_CHECKING:
    from ares import AresBot

BILE_PRIORITY: dict[UnitTypeId, int] = {
    UnitTypeId.SIEGETANKSIEGED: 12,
    UnitTypeId.LURKERMPBURROWED: 11,
    UnitTypeId.LIBERATORAG: 11,
    UnitTypeId.BUNKER: 10,
    UnitTypeId.PHOTONCANNON: 10,
    UnitTypeId.SHIELDBATTERY: 9,
    UnitTypeId.IMMORTAL: 9,
    UnitTypeId.COLOSSUS: 9,
    UnitTypeId.HIGHTEMPLAR: 8,
    UnitTypeId.ARCHON: 8,
    UnitTypeId.SENTRY: 8,
    UnitTypeId.THOR: 8,
    UnitTypeId.THORAP: 8,
    UnitTypeId.SPINECRAWLER: 8,
    UnitTypeId.PYLON: 7,
    UnitTypeId.STALKER: 5,
    UnitTypeId.ROACH: 4,
    UnitTypeId.RAVAGER: 5,
    UnitTypeId.ZEALOT: 3,
}

PRIORITY_BILE_TARGETS: set[UnitTypeId] = set(BILE_PRIORITY.keys())

MELEE_THREAT_TYPES: set[UnitTypeId] = {
    UnitTypeId.ZEALOT,
    UnitTypeId.ZERGLING,
    UnitTypeId.BANELING,
    UnitTypeId.ULTRALISK,
    UnitTypeId.DARKTEMPLAR,
}

GROUND_STATIC_DEFENCE_TYPES: set[UnitTypeId] = {
    UnitTypeId.BUNKER,
    UnitTypeId.PHOTONCANNON,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.SPINECRAWLER,
    UnitTypeId.SIEGETANKSIEGED,
}


@dataclass
class RavagerCombat(BaseCombat):
    """Ravager combat controller with targeted Corrosive Bile spreading & melee kiting."""

    ai: "AresBot"
    config: dict
    mediator: ManagerMediator
    _bile_cd: dict[int, float] = field(default_factory=dict)

    def execute(self, units: Union[list[Unit], Units], **kwargs) -> None:
        """Execute the behavior."""
        retreat_pathing: DijkstraPathing = kwargs["retreat_pathing"]
        everything_near_squad: Units = kwargs["everything_near_squad"]
        only_ground: list[Unit] = [u for u in everything_near_squad if not u.is_flying]
        priority_bile_targets: list[Unit] = [
            u for u in everything_near_squad if u.type_id in PRIORITY_BILE_TARGETS
        ]
        target: Point2 = kwargs["target"]
        squad_position: Point2 = kwargs["squad_position"]
        grid: np.ndarray = kwargs["grid"]
        avoid_grid: np.ndarray = kwargs["avoid_grid"]

        only_enemy_units: list[Unit] = [
            u for u in only_ground if u.type_id not in ALL_STRUCTURES
        ]
        melee_threats: list[Unit] = [
            u for u in only_enemy_units if u.type_id in MELEE_THREAT_TYPES
        ]
        static_def: list[Unit] = [
            u for u in only_ground if u.type_id in GROUND_STATIC_DEFENCE_TYPES
        ]
        should_commit: bool = (
            self.iwsp_should_engage(units, only_ground) if only_ground else True
        )
        now: float = float(getattr(self.ai, "time", 0.0) or 0.0)
        # Spread Biles across high-value targets (max 3 per target per volley) so 8 Ravagers
        # delete 2-3 Immortals/Tanks per volley instead of dumping 8 Biles on one unit!
        bile_assigned: dict[int, int] = {}

        for unit in units:
            unit_pos: Point2 = unit.position
            retreat_path: list[tuple] = retreat_pathing.get_path(unit_pos, 2)
            maneuver: CombatManeuver = CombatManeuver()
            if (
                not self.mediator.is_position_safe(grid=avoid_grid, position=unit_pos)
                and len(retreat_path) > 1
            ):
                maneuver.add(
                    UseAbility(AbilityId.MOVE_MOVE, unit, Point2(retreat_path[1]))
                )

            # Direct high-value Corrosive Bile (bypasses Immortal Barrier & Armor!)
            if now >= self._bile_cd.get(unit.tag, 0.0):
                bile_pool = [
                    e
                    for e in (priority_bile_targets if priority_bile_targets else only_enemy_units)
                    if not e.is_memory
                    and cy_distance_to_squared(unit_pos, e.position) <= 81.0
                    and bile_assigned.get(e.tag, 0) < 3
                ]
                if bile_pool:
                    bile_t = max(
                        bile_pool,
                        key=lambda e: (
                            BILE_PRIORITY.get(e.type_id, 2),
                            -bile_assigned.get(e.tag, 0),
                            -cy_distance_to_squared(unit_pos, e.position),
                        ),
                    )
                    bile_assigned[bile_t.tag] = bile_assigned.get(bile_t.tag, 0) + 1
                    self._bile_cd[unit.tag] = now + 7.2
                    unit(AbilityId.EFFECT_CORROSIVEBILE, bile_t.position)
                    continue
            elif priority_bile_targets:
                maneuver.add(AutoUseAOEAbility(unit, priority_bile_targets))
            elif everything_near_squad:
                maneuver.add(AutoUseAOEAbility(unit, everything_near_squad))

            if only_ground:
                if only_enemy_units:
                    if shot := self.iwsp_shoot_in_range(unit, only_enemy_units):
                        maneuver.add(shot)
                    else:
                        maneuver.add(ShootTargetInRange(unit, only_enemy_units))
                    target_enemy: Unit = self.iwsp_pick_target(
                        unit, only_enemy_units
                    ) or cy_closest_to(unit_pos, only_enemy_units)
                else:
                    if shot := self.iwsp_shoot_in_range(unit, only_ground):
                        maneuver.add(shot)
                    else:
                        maneuver.add(ShootTargetInRange(unit, only_ground))
                    target_enemy: Unit = self.iwsp_pick_target(
                        unit, only_ground
                    ) or cy_closest_to(unit_pos, only_ground)

                if static_def and not should_commit:
                    maneuver.add(KeepUnitSafe(unit, grid))
                else:
                    attack_ready: bool = cy_attack_ready(self.ai, unit, target_enemy)
                    if not attack_ready and melee_threats:
                        cl_m = cy_closest_to(unit_pos, melee_threats)
                        if cy_distance_to_squared(unit_pos, cl_m.position) <= 9.0:
                            kite_pt = Point2(cy_towards(unit_pos, cl_m.position, -3.5))
                            maneuver.add(UseAbility(AbilityId.MOVE_MOVE, unit, kite_pt))
                    if (
                        not attack_ready
                        and len(retreat_path) > 1
                        and (
                            not should_commit
                            or not self.mediator.is_position_safe(
                                grid=grid, position=unit_pos
                            )
                        )
                    ):
                        maneuver.add(
                            UseAbility(
                                AbilityId.MOVE_MOVE, unit, Point2(retreat_path[-1])
                            )
                        )

                    maneuver.add(
                        UseAbility(AbilityId.ATTACK_ATTACK, unit, target_enemy)
                    )

            maneuver.add(UseAbility(AbilityId.MOVE_MOVE, unit, target))

            self.ai.register_behavior(maneuver)
