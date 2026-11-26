from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

import numpy as np
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    AMove,
    KeepUnitSafe,
    PathUnitToTarget,
    ShootTargetInRange,
    StutterUnitBack,
)
from ares.consts import ALL_STRUCTURES, UnitTreeQueryType
from ares.managers.manager_mediator import ManagerMediator
from cython_extensions import cy_closest_to, cy_distance_to, cy_distance_to_squared
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as UnitID
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES

if TYPE_CHECKING:
    from ares import AresBot

CREEP_TUMOR_TYPES: set[UnitID] = {
    UnitID.CREEPTUMOR,
    UnitID.CREEPTUMORBURROWED,
    UnitID.CREEPTUMORQUEEN,
}

LURKER_TYPES: set[UnitID] = {
    UnitID.LURKERMPBURROWED,
    UnitID.LURKERMP,
}

STATIONARY_SIEGE_TYPES: set[UnitID] = {
    UnitID.LURKERMPBURROWED,
    UnitID.SIEGETANKSIEGED,
    UnitID.LIBERATORAG,
}

DANGER_TO_AIR: set[UnitID] = {
    UnitID.VOIDRAY,
    UnitID.PHOTONCANNON,
    UnitID.MISSILETURRET,
    UnitID.SPORECRAWLER,
    UnitID.BUNKER,
}


@dataclass
class GroundRangeCombat(BaseCombat):
    """Execute behavior for ranged ground combat units (Stalkers, Immortals, Colossi, etc.)."""

    ai: "AresBot"
    config: dict
    mediator: ManagerMediator

    def execute(self, units: Union[list[Unit], Units], **kwargs) -> None:
        target: Point2 = (
            kwargs["target"] if "target" in kwargs else self.ai.enemy_start_locations[0]
        )
        near_enemy: dict[int, Units] = self.mediator.get_units_in_range(
            start_points=units,
            distances=13,
            query_tree=UnitTreeQueryType.AllEnemy,
            return_as_dict=True,
        )
        avoid_grid: np.ndarray = self.mediator.get_ground_avoidance_grid
        prio_avoid_grid: np.ndarray = self.mediator.get_priority_ground_avoidance_grid
        grid: np.ndarray = self.mediator.get_ground_grid
        strong_army: bool = self.ai.supply_army >= 115

        for unit in units:
            # Filter strictly to targets this unit can actually detect & attack!
            # Include Oracle Revelation (`BuffId.ORACLEREVELATION`) explicitly so
            # Revelation-tagged burrowed Lurkers are ALWAYS engaged and deleted!
            close_enemy: list[Unit] = [
                u
                for u in near_enemy[unit.tag]
                if (
                    not u.is_cloaked
                    or u.is_revealed
                    or u.has_buff(BuffId.ORACLEREVELATION)
                )
                and (
                    not u.is_burrowed
                    or u.is_revealed
                    or u.has_buff(BuffId.ORACLEREVELATION)
                )
                and not u.is_memory
                and not u.is_snapshot
                and (not u.is_flying or unit.can_attack_air)
                and (u.is_flying or unit.can_attack_ground)
                and u.type_id not in COMMON_UNIT_IGNORE_TYPES
                and u.type_id not in CREEP_TUMOR_TYPES
            ]

            only_enemy_units: list[Unit] = [
                u for u in close_enemy if u.type_id not in ALL_STRUCTURES
            ]
            revealed_lurkers: list[Unit] = [
                u for u in only_enemy_units if u.type_id in LURKER_TYPES
            ]
            sieged_tanks: list[Unit] = [
                u for u in only_enemy_units if u.type_id == UnitID.SIEGETANKSIEGED
            ]
            # CRITICAL anti-Lurker engagement rule:
            # - Ares paints `LURKER_SPINE` onto `ground_avoidance_grid` (NOT `priority_ground_avoidance_grid`).
            # - When Lurkers are REVEALED (Observer or Oracle Revelation), use `prio_avoid_grid`
            #   (still dodges Storm/Bile/Nova/Nuke) so Immortals/Stalkers/Colossi NEVER walk backward
            #   off spine tiles while eating 10-range perpetual damage instead of killing the Lurker!
            # - When Lurkers are UNREVEALED, keep `avoid_grid` so units stay back until detection arrives.
            unit_avoid_grid = prio_avoid_grid if revealed_lurkers else avoid_grid
            killing_lurker = bool(revealed_lurkers) and (
                unit.health_percentage >= (0.35 if unit.type_id == UnitID.IMMORTAL else 0.50)
            )
            # Immortals deal 50 dmg vs Armored Sieged Tanks with Barrier: commit instead of
            # bouncing backward on Ares's tank-danger grid once shields drop!
            killing_tank = (
                bool(sieged_tanks)
                and unit.type_id == UnitID.IMMORTAL
                and unit.health_percentage >= 0.40
            )

            attacking_maneuver: CombatManeuver = CombatManeuver()
            attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=unit_avoid_grid))

            # Priority focus-fire on the weakest REVEALED Lurker (or Sieged Tank for Immortals!)
            focus_lurker: Unit | None = None
            if revealed_lurkers:
                focus_lurker = min(
                    revealed_lurkers,
                    key=lambda e: (
                        e.health + e.shield,
                        cy_distance_to_squared(unit.position, e.position),
                    ),
                )
                attacking_maneuver.add(ShootTargetInRange(unit, [focus_lurker]))
                attacking_maneuver.add(ShootTargetInRange(unit, revealed_lurkers))
            elif killing_tank:
                focus_tank = min(
                    sieged_tanks,
                    key=lambda e: (
                        e.health + e.shield,
                        cy_distance_to_squared(unit.position, e.position),
                    ),
                )
                attacking_maneuver.add(ShootTargetInRange(unit, [focus_tank]))
                attacking_maneuver.add(ShootTargetInRange(unit, sieged_tanks))

            # Always try shooting enemy combat units in range first, then fall back to structures
            # in range even when distant combat units exist (never freeze next to a Hatchery/Spine!).
            if only_enemy_units:
                if shot := self.iwsp_shoot_in_range(unit, only_enemy_units):
                    attacking_maneuver.add(shot)
                else:
                    attacking_maneuver.add(ShootTargetInRange(unit, only_enemy_units))
            if close_enemy:
                if shot := self.iwsp_shoot_in_range(unit, close_enemy):
                    attacking_maneuver.add(shot)
                else:
                    attacking_maneuver.add(ShootTargetInRange(unit, close_enemy))

            retreat_thresh = self.iwsp_retreat_hp_threshold(
                unit, close_enemy, has_heal_or_shield=True, is_air_harasser=False
            )
            in_danger = not self.mediator.is_position_safe(
                grid=grid, position=unit.position
            )
            if (
                close_enemy
                and unit.shield_percentage < retreat_thresh
                and in_danger
                and not strong_army
                and not killing_lurker
                and not killing_tank
            ):
                attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=grid))

            elif close_enemy:
                target_unit: Unit | None
                if focus_lurker is not None and (
                    unit.type_id == UnitID.IMMORTAL
                    or cy_distance_to_squared(unit.position, focus_lurker.position) <= 110.25
                ):
                    target_unit = focus_lurker
                elif killing_tank and len(only_enemy_units) <= len(sieged_tanks) + 6:
                    target_unit = min(
                        sieged_tanks,
                        key=lambda e: (
                            e.health + e.shield,
                            cy_distance_to_squared(unit.position, e.position),
                        ),
                    )
                elif only_enemy_units:
                    target_unit = self.iwsp_pick_target(
                        unit, only_enemy_units
                    ) or cy_closest_to(unit.position, only_enemy_units)
                else:
                    target_unit = self.iwsp_pick_target(
                        unit, close_enemy
                    ) or cy_closest_to(unit.position, close_enemy)

                if (
                    strong_army
                    or not only_enemy_units
                    or (killing_tank and len(only_enemy_units) <= len(sieged_tanks) + 3)
                    or self.iwsp_should_engage(units, close_enemy)
                ):
                    eff_range = (
                        (unit.air_range if target_unit.is_flying else unit.ground_range)
                        + unit.radius
                        + target_unit.radius
                    )
                    dist = cy_distance_to(unit.position, target_unit.position)
                    if dist > eff_range:
                        # Walk INTO weapon range instead of freezing/kiting backward!
                        attacking_maneuver.add(AMove(unit=unit, target=target_unit.position))
                    elif (
                        not target_unit.is_structure
                        and target_unit.type_id not in STATIONARY_SIEGE_TYPES
                        and unit.weapon_cooldown > 0
                        and dist < max(eff_range - 1.2, 2.5)
                    ):
                        attacking_maneuver.add(
                            StutterUnitBack(unit=unit, target=target_unit, grid=grid)
                        )
                    attacking_maneuver.add(AMove(unit=unit, target=target_unit.position))
                else:
                    if in_danger:
                        attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=grid))
                    else:
                        attacking_maneuver.add(
                            PathUnitToTarget(
                                unit=unit,
                                target=self.ai.start_location,
                                grid=grid,
                                success_at_distance=8.0,
                            )
                        )

            else:
                if cy_distance_to_squared(unit.position, target) > 256.0:
                    attacking_maneuver.add(
                        PathUnitToTarget(
                            unit=unit,
                            target=target,
                            grid=grid,
                            success_at_distance=4.0,
                            sense_danger=not strong_army,
                        )
                    )
                attacking_maneuver.add(AMove(unit=unit, target=target))
            self.ai.register_behavior(attacking_maneuver)
