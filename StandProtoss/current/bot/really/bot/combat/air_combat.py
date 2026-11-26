from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

import numpy as np
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    AMove,
    AttackTarget,
    KeepUnitSafe,
    PathUnitToTarget,
    ShootTargetInRange,
    StutterUnitBack,
    UseAbility,
)
from ares.consts import ALL_STRUCTURES
from ares.managers.manager_mediator import ManagerMediator
from cython_extensions import (
    cy_attack_ready,
    cy_center,
    cy_closest_to,
    cy_distance_to,
    cy_in_attack_range,
    cy_pick_enemy_target,
)
from cython_extensions.geometry import cy_distance_to_squared
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as UnitID
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat

if TYPE_CHECKING:
    from ares import AresBot

DANGER_TO_AIR: set[UnitID] = {
    UnitID.VOIDRAY,
    UnitID.PHOTONCANNON,
    UnitID.MISSILETURRET,
    UnitID.SPORECRAWLER,
    UnitID.BUNKER,
    UnitID.VIPER,
    UnitID.INFESTOR,
    UnitID.HIGHTEMPLAR,
}
TEMPEST_PRIORITY_TARGETS: set[UnitID] = {
    UnitID.SIEGETANKSIEGED,
    UnitID.LIBERATORAG,
    UnitID.BATTLECRUISER,
    UnitID.BROODLORD,
    UnitID.CARRIER,
    UnitID.TEMPEST,
    UnitID.COLOSSUS,
    UnitID.VIPER,
}
# prismatic alignment goes up when an armoured unit is this close to beam range
ALIGNMENT_REACH: float = 2.0
# armoured, but they can't hurt us and zerg nearly always have one about, so they'd
# use up the cooldown before anything that matters turns up
ALIGNMENT_IGNORE: set[UnitID] = {
    UnitID.OVERLORD,
    UnitID.OVERLORDCOCOON,
    UnitID.OVERLORDTRANSPORT,
    UnitID.OVERSEER,
    UnitID.OVERSEERSIEGEMODE,
}
SHIELD_BATTERY_RANGE: float = 6.0
# python-sc2 has no direct weapon for void ray beam or carrier interceptors, so ranges come back as 0
VOID_RAY_RANGE: float = 6.0
CARRIER_LAUNCH_RANGE: float = 8.0


@dataclass
class AirCombat(BaseCombat):
    """Execute behavior for Tempest Combat.

    Parameters
    ----------
    ai : AresBot
        Bot object that will be running the game
    config : Dict[Any, Any]
        Dictionary with the data from the configuration file
    mediator : ManagerMediator
        Used for getting information from managers in Ares.
    """

    ai: "AresBot"
    config: dict
    mediator: ManagerMediator

    def execute(self, units: Union[list[Unit], Units], **kwargs) -> None:
        close_enemy: Units = kwargs["all_close_enemy"]
        target: Point2 = (
            kwargs["target"] if "target" in kwargs else self.ai.enemy_start_locations[0]
        )
        avoid_grid: np.ndarray = self.mediator.get_air_avoidance_grid
        grid: np.ndarray = self.mediator.get_air_grid

        close_enemy: list[Unit] = [
            u
            for u in close_enemy
            if (not u.is_cloaked or u.is_revealed)
            and (not u.is_burrowed or u.is_revealed)
            and not u.is_memory
            and not u.is_snapshot
        ]

        only_enemy_units: list[Unit] = [
            u for u in close_enemy if u.type_id not in ALL_STRUCTURES
        ]

        close_batteries: list[Unit] = [
            s
            for s in self.ai.structures
            if s.type_id == UnitID.SHIELDBATTERY
            and s.is_powered
            and cy_distance_to_squared(s.position, cy_center(units)) < 400.0
        ]

        should_commit: bool = (
            self.iwsp_should_engage(units, close_enemy) if close_enemy else True
        )

        # Parasitic Bomb anti-splash split: separate any bombed air unit 5.5 tiles away from
        # the friendly air centroid so 1 Viper spell never deals 120x6=720 splash damage!
        bombed_units: list[Unit] = [
            u for u in units if u.has_buff(BuffId.PARASITICBOMB)
        ]
        air_centroid: Point2 = Point2(cy_center(units)) if len(units) >= 2 else (
            units[0].position if units else target
        )

        for unit in units:
            type_id: UnitID = unit.type_id
            attacking_maneuver: CombatManeuver = CombatManeuver()
            attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=avoid_grid))

            # Parasitic Bomb anti-splash split: ONLY nudge the bombed unit itself, and ONLY
            # while another friendly air unit is actually inside the 3.5-tile splash radius!
            # Never stop the rest of our healthy Skytoss fleet from attacking!
            if (
                bombed_units
                and len(units) >= 2
                and unit.has_buff(BuffId.PARASITICBOMB)
            ):
                near_allies = [
                    a
                    for a in units
                    if a.tag != unit.tag
                    and cy_distance_to_squared(unit.position, a.position) < 12.25
                ]
                if near_allies:
                    ally_c = Point2(cy_center(near_allies))
                    dx = unit.position.x - ally_c.x
                    dy = unit.position.y - ally_c.y
                    if dx * dx + dy * dy < 0.04:
                        dx, dy = 1.0, 0.0
                    norm = (dx * dx + dy * dy) ** 0.5
                    split_pt = Point2(
                        (
                            unit.position.x + (dx / norm) * 4.2,
                            unit.position.y + (dy / norm) * 4.2,
                        )
                    )
                    if not self.ai.in_map_bounds(split_pt):
                        split_pt = self.ai.start_location
                    unit.move(split_pt)
                    continue
            battery_retreat_thresh = self.iwsp_retreat_hp_threshold(
                unit, close_enemy, has_heal_or_shield=True, is_air_harasser=True
            )
            if len(close_batteries) > 0 and unit.shield_percentage < battery_retreat_thresh:
                target_battery: Unit = max(
                    close_batteries, key=lambda b: b.energy, default=close_batteries[0]
                )
                # alignment slows a void ray down, it gets back quicker without it,
                # unless a battery already reaches it
                if unit.has_buff(BuffId.VOIDRAYSWARMDAMAGEBOOST) and not any(
                    cy_distance_to(unit.position, b.position)
                    <= SHIELD_BATTERY_RANGE + unit.radius + b.radius
                    for b in close_batteries
                ):
                    attacking_maneuver.add(
                        UseAbility(AbilityId.CANCEL_VOIDRAYPRISMATICALIGNMENT, unit)
                    )
                attacking_maneuver.add(
                    PathUnitToTarget(
                        unit=unit,
                        target=target_battery.position,
                        grid=grid,
                        success_at_distance=4.0,
                    )
                )
                attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=grid))
                self.ai.register_behavior(attacking_maneuver)
                continue

            # `UseAbility` only casts when it's off cooldown, so never while it's up
            if type_id == UnitID.VOIDRAY and any(
                u.is_armored
                and u.type_id not in ALIGNMENT_IGNORE
                and cy_distance_to(u.position, unit.position)
                <= VOID_RAY_RANGE + unit.radius + u.radius + ALIGNMENT_REACH
                for u in close_enemy
            ):
                attacking_maneuver.add(
                    UseAbility(AbilityId.EFFECT_VOIDRAYPRISMATICALIGNMENT, unit)
                )

            extra_range: float = (
                VOID_RAY_RANGE
                if type_id == UnitID.VOIDRAY
                else (CARRIER_LAUNCH_RANGE if type_id == UnitID.CARRIER else 0.0)
            )
            is_virtual_weapon: bool = type_id in {UnitID.VOIDRAY, UnitID.CARRIER}

            # Tempest siege/capital sniper priority: delete Sieged Tanks, Liberators, Vipers,
            # Colossi, Carriers & BCs from 10-14 range BEFORE shooting Marines/Hydras!
            if type_id == UnitID.TEMPEST and only_enemy_units:
                siege_in_rng = [
                    u
                    for u in only_enemy_units
                    if u.type_id in TEMPEST_PRIORITY_TARGETS
                    and cy_distance_to(u.position, unit.position)
                    <= (
                        (unit.air_range if u.is_flying else unit.ground_range)
                        + unit.radius
                        + u.radius
                    )
                ]
                if siege_in_rng:
                    s_tgt = min(
                        siege_in_rng,
                        key=lambda u: (u.health + u.shield, cy_distance_to_squared(unit.position, u.position)),
                    )
                    if cy_attack_ready(self.ai, unit, s_tgt):
                        attacking_maneuver.add(AttackTarget(unit=unit, target=s_tgt))

            # if in range of anything that can harm air units, shoot them
            if danger_to_air := [
                u
                for u in close_enemy
                if (u.can_attack_air or u.type_id in DANGER_TO_AIR)
                and cy_distance_to(u.position, unit.position)
                <= (
                    (unit.ground_range if not u.is_flying else unit.air_range)
                    + extra_range
                    + unit.radius
                    + u.radius
                )
            ]:
                if f_danger := [e for e in danger_to_air if e.is_flying]:
                    e_target: Unit = self.iwsp_pick_target(
                        unit, f_danger
                    ) or cy_closest_to(unit.position, f_danger)
                else:
                    e_target: Unit = self.iwsp_pick_target(
                        unit, danger_to_air
                    ) or cy_closest_to(unit.position, danger_to_air)
                if type_id == UnitID.CARRIER:
                    closest_aa = cy_closest_to(unit.position, danger_to_air)
                    aa_dist = cy_distance_to(unit.position, closest_aa.position)
                    # Leash-kite hurt Carriers back from Hydras/Queens/Spores while Interceptors shred!
                    if aa_dist < 5.5 and unit.shield_percentage < 0.70:
                        raw_x = unit.position.x + (unit.position.x - closest_aa.position.x) * 0.65
                        raw_y = unit.position.y + (unit.position.y - closest_aa.position.y) * 0.65
                        kite_pt = Point2((raw_x, raw_y))
                        if not self.ai.in_map_bounds(kite_pt):
                            kite_pt = self.ai.start_location
                        attacking_maneuver.add(
                            PathUnitToTarget(
                                unit=unit,
                                target=kite_pt,
                                grid=grid,
                                success_at_distance=1.5,
                            )
                        )
                    else:
                        attacking_maneuver.add(
                            self._void_ray_attack(unit, f_danger or danger_to_air, e_target)
                        )
                elif type_id == UnitID.VOIDRAY:
                    attacking_maneuver.add(
                        self._void_ray_attack(unit, f_danger or danger_to_air, e_target)
                    )
                elif e_target and cy_attack_ready(self.ai, unit, e_target):
                    attacking_maneuver.add(AttackTarget(unit=unit, target=e_target))

            # Per-unit attackable filter (air-only Phoenix must not lock onto ground structures;
            # Void Rays & Carriers have virtual weapons and attack both air and ground!)
            u_close = [
                u
                for u in close_enemy
                if (not u.is_flying or unit.can_attack_air or is_virtual_weapon)
                and (u.is_flying or unit.can_attack_ground or is_virtual_weapon)
            ]
            u_only_units = [u for u in u_close if u.type_id not in ALL_STRUCTURES]

            # attack any units in range
            if u_close:
                # units first, then anything else
                if type_id == UnitID.CARRIER:
                    in_attack_range: list[Unit] = [
                        u
                        for u in u_only_units
                        if cy_distance_to(unit.position, u.position)
                        <= CARRIER_LAUNCH_RANGE + unit.radius + u.radius
                    ] or [
                        u
                        for u in u_close
                        if cy_distance_to(unit.position, u.position)
                        <= CARRIER_LAUNCH_RANGE + unit.radius + u.radius
                    ]
                else:
                    in_attack_range = cy_in_attack_range(
                        unit, u_only_units, extra_range
                    ) or cy_in_attack_range(unit, u_close, extra_range)

                if in_attack_range and is_virtual_weapon:
                    picked = self.iwsp_pick_target(
                        unit, in_attack_range
                    ) or cy_pick_enemy_target(in_attack_range)
                    attacking_maneuver.add(
                        self._void_ray_attack(unit, in_attack_range, picked)
                    )
                elif in_attack_range:
                    picked = self.iwsp_pick_target(unit, in_attack_range)
                    if picked and cy_attack_ready(self.ai, unit, picked):
                        attacking_maneuver.add(AttackTarget(unit=unit, target=picked))
                    else:
                        # `ShootTargetInRange` will check weapon is ready
                        # otherwise it will not execute
                        attacking_maneuver.add(
                            ShootTargetInRange(unit=unit, targets=in_attack_range)
                        )
                if type_id == UnitID.CARRIER:
                    focus_air = cy_closest_to(unit.position, u_only_units or u_close)
                    attacking_maneuver.add(AMove(unit=unit, target=focus_air.position))
                elif type_id == UnitID.VOIDRAY and should_commit:
                    attacking_maneuver.add(AMove(unit=unit, target=target))
                else:
                    # For Tempests, prioritize closing into 10-tile ground range on Sieged Tanks /
                    # siege targets and NEVER kite backward away from ground-only units that cannot shoot air!
                    siege_u = (
                        [u for u in u_only_units if u.type_id in TEMPEST_PRIORITY_TARGETS]
                        if type_id == UnitID.TEMPEST
                        else []
                    )
                    focus_air = cy_closest_to(unit.position, siege_u if siege_u else u_close)
                    if focus_air.can_attack_air or any(
                        u.can_attack_air
                        and cy_distance_to_squared(unit.position, u.position) < 100.0
                        for u in u_only_units
                    ):
                        attacking_maneuver.add(
                            StutterUnitBack(
                                unit=unit,
                                target=focus_air,
                                grid=grid,
                            )
                        )
                    attacking_maneuver.add(AMove(unit=unit, target=focus_air.position))

            else:
                attacking_maneuver.add(AMove(unit=unit, target=target))

            self.ai.register_behavior(attacking_maneuver)

    @staticmethod
    def _void_ray_attack(unit: Unit, targets: list[Unit], pick: Unit) -> AttackTarget:
        """`ShootTargetInRange` and `cy_attack_ready` never fire for a void ray, they
        think it has no weapon, so it's told to attack directly.

        It stays on a target it already has rather than being swapped every step.
        """
        return AttackTarget(
            unit=unit,
            target=next((t for t in targets if t.tag == unit.order_target), pick),
        )
