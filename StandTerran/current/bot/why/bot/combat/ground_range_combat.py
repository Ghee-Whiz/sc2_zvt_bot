import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Union

import numpy as np
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    AMove,
    KeepUnitSafe,
    PathUnitToTarget,
    ShootTargetInRange,
    StutterUnitBack,
    StutterUnitForward,
)
from ares.consts import ALL_STRUCTURES, TOWNHALL_TYPES, WORKER_TYPES, UnitTreeQueryType
from ares.managers.manager_mediator import ManagerMediator
from cython_extensions import cy_closest_to, cy_distance_to_squared, cy_is_facing, cy_towards
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as UnitID
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES

if TYPE_CHECKING:
    from ares import AresBot

DANGER_TO_AIR: set[UnitID] = {
    UnitID.VOIDRAY,
    UnitID.PHOTONCANNON,
    UnitID.MISSILETURRET,
    UnitID.SPORECRAWLER,
    UnitID.BUNKER,
}

DEFENSIVE_STRUCTURES: set[UnitID] = {
    UnitID.BUNKER,
    UnitID.PLANETARYFORTRESS,
    UnitID.SPINECRAWLER,
    UnitID.PHOTONCANNON,
    UnitID.MISSILETURRET,
    UnitID.SPORECRAWLER,
    UnitID.SHIELDBATTERY,
}

STRUCTURE_TARGETS: set[UnitID] = DEFENSIVE_STRUCTURES | {
    UnitID.PYLON,
    UnitID.SUPPLYDEPOT,
    UnitID.SUPPLYDEPOTLOWERED,
    UnitID.OVERLORD,
    UnitID.OVERLORDTRANSPORT,
    UnitID.OVERSEER,
    UnitID.OVERSEERSIEGEMODE,
    UnitID.OVERLORDCOCOON,
}

CREEP_TUMOR_TYPES: set[UnitID] = {
    UnitID.CREEPTUMOR,
    UnitID.CREEPTUMORBURROWED,
    UnitID.CREEPTUMORQUEEN,
}


@dataclass
class GroundRangeCombat(BaseCombat):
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
    _viking_morph_cd: dict[int, float] = field(default_factory=dict)
    _lib_morph_cd: dict[int, float] = field(default_factory=dict)
    _lib_zones: dict[int, tuple[Point2, float]] = field(default_factory=dict)
    _ghost_emp_cd: dict[int, float] = field(default_factory=dict)
    _home_pressure_since: float | None = None
    _last_home_threat_time: float = -99.0

    def execute(self, units: Union[list[Unit], Units], **kwargs) -> None:
        everything_near_squad: Units = kwargs["everything_near_squad"]
        target: Point2 = (
            kwargs["target"] if "target" in kwargs else self.ai.enemy_start_locations[0]
        )
        # Track ALL burrowed Lurkers (even unrevealed!) so Siege Tanks pre-siege at 13.8 tiles,
        # Liberators zone them, and Marines/Marauders NEVER march blindly into Lurker spines!
        all_burrowed_lurkers: list[Unit] = [
            u
            for u in everything_near_squad
            if u.type_id == UnitID.LURKERMPBURROWED
            and not u.is_memory
            and not u.is_snapshot
        ]
        close_enemy: list[Unit] = [
            u
            for u in everything_near_squad
            if (not u.is_cloaked or (u.is_cloaked and u.is_revealed))
            and (
                not u.is_burrowed
                or (u.is_burrowed and (u.is_visible or u.is_revealed or u.can_be_attacked))
            )
            and not u.is_memory
            and not u.is_snapshot
            and (
                u.type_id not in COMMON_UNIT_IGNORE_TYPES
                or (u.type_id in CREEP_TUMOR_TYPES and u.can_be_attacked)
            )
        ]
        combat_close_enemy: list[Unit] = [
            u for u in close_enemy if u.type_id not in CREEP_TUMOR_TYPES
        ]
        priority_units: list[Unit] = [
            u
            for u in combat_close_enemy
            if u.type_id not in ALL_STRUCTURES or u.type_id in STRUCTURE_TARGETS
        ]
        avoid_grid: np.ndarray = self.mediator.get_ground_avoidance_grid
        grid: np.ndarray = self.mediator.get_ground_grid
        air_grid: np.ndarray = self.mediator.get_air_grid
        has_stim: bool = UpgradeId.STIMPACK in self.ai.state.upgrades
        can_engage: bool = bool(kwargs["can_engage"])
        if combat_close_enemy:
            can_engage = can_engage and self.iwsp_should_engage(
                units, combat_close_enemy, currently_engaging=can_engage
            )
        squad_position: Point2 = kwargs["squad_position"]

        ground_combat_enemies: list[Unit] = [
            u
            for u in priority_units
            if not u.is_flying
            and u.type_id not in {UnitID.SCV, UnitID.PROBE, UnitID.DRONE}
            and (u.type_id not in ALL_STRUCTURES or u.type_id in DEFENSIVE_STRUCTURES)
        ]
        air_and_colossi_near: list[Unit] = [
            u
            for u in combat_close_enemy
            if (u.is_flying or u.type_id == UnitID.COLOSSUS)
            and u.type_id != UnitID.OVERLORD
        ]
        enemy_air_total: int = sum(
            1
            for e in self.ai.enemy_units
            if (e.is_flying or e.type_id == UnitID.COLOSSUS)
            and e.type_id != UnitID.OVERLORD
            and not e.is_memory
        )
        own_army_dict = self.mediator.get_own_army_dict
        total_own_vikings: int = len(own_army_dict[UnitID.VIKINGFIGHTER]) + len(
            own_army_dict[UnitID.VIKINGASSAULT]
        )
        air_guard_needed: int = (
            max(2, enemy_air_total) if enemy_air_total > 0 else 0
        )
        air_vikings_kept: int = 0
        squad_viking_count: int = sum(
            1
            for u in units
            if u.type_id in {UnitID.VIKINGFIGHTER, UnitID.VIKINGASSAULT}
        )

        # Sustained home-pressure metric:
        # Tanks ALWAYS march out to apply pressure unless enemy forces near our bases
        # persist for >=12s (sustained pressure existing defenses couldn't clear) OR
        # an overwhelming wave (>=10 combat enemies) crashes a base!
        now = self.ai.time
        real_home_enemies = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and e.type_id not in WORKER_TYPES
            and e.type_id not in CREEP_TUMOR_TYPES
            and e.type_id
            not in {
                UnitID.OVERLORD,
                UnitID.OVERSEER,
                UnitID.CHANGELING,
                UnitID.CHANGELINGMARINE,
                UnitID.CHANGELINGMARINESHIELD,
                UnitID.CHANGELINGZERGLING,
                UnitID.CHANGELINGZERGLINGWINGS,
            }
            and any(
                cy_distance_to_squared(e.position, th.position) <= 324.0
                for th in self.ai.townhalls
            )
        ]
        if len(real_home_enemies) >= 4:
            if self._home_pressure_since is None:
                self._home_pressure_since = now
            self._last_home_threat_time = now
        elif now - self._last_home_threat_time >= 4.0:
            self._home_pressure_since = None

        pressure_duration = (
            (now - self._home_pressure_since)
            if self._home_pressure_since is not None
            else 0.0
        )
        sustained_home_pressure: bool = (
            (len(real_home_enemies) >= 4 and pressure_duration >= 12.0)
            or len(real_home_enemies) >= 10
        )
        # Maru Defensive Stabilization Mode: when behind in army/economy, IMMEDIATELY
        # pre-siege Tanks & pre-zone Liberators over our defensive choke / PF (0s delay!)
        stabilizing: bool = bool(kwargs.get("stabilizing", False))
        defensive_hold: bool = sustained_home_pressure or stabilizing
        defensive_anchor: Point2 = (
            self._compute_strategic_tank_anchor()
            if defensive_hold
            else target
        )
        # Per-frame Ghost Snipe overkill reservation so 4 Ghosts never waste 4 Snipes on 1 Lurker!
        snipe_reserved: dict[int, float] = {}
        friendly_bio: list[Unit] = [
            u for u in units if u.type_id in {UnitID.MARINE, UnitID.MARAUDER}
        ]
        friendly_artillery: list[Unit] = [
            u
            for u in units
            if u.type_id
            in {UnitID.SIEGETANK, UnitID.SIEGETANKSIEGED, UnitID.LIBERATOR, UnitID.LIBERATORAG}
        ]
        if not friendly_artillery:
            friendly_artillery = (
                list(own_army_dict[UnitID.SIEGETANKSIEGED])
                + list(own_army_dict[UnitID.SIEGETANK])
                + list(own_army_dict[UnitID.LIBERATORAG])
            )

        for unit in units:
            if unit.type_id == UnitID.MEDIVAC:
                self._handle_medivac(unit, target, squad_position, units)
                continue

            # Liberator Defender-mode micro (hard counter vs Lurkers/Ultralisks + Maru defensive kill-boxes)
            if unit.type_id == UnitID.LIBERATOR:
                if self._handle_liberator(
                    unit=unit,
                    ground_combat_enemies=ground_combat_enemies,
                    burrowed_lurkers=all_burrowed_lurkers,
                    air_and_colossi=air_and_colossi_near,
                    squad_position=squad_position,
                    target=target,
                    air_grid=air_grid,
                    hold_defensive=defensive_hold,
                    defensive_anchor=defensive_anchor if defensive_hold else None,
                ):
                    continue
            elif unit.type_id == UnitID.LIBERATORAG:
                self._handle_liberator_ag(
                    unit=unit,
                    ground_combat_enemies=ground_combat_enemies,
                    burrowed_lurkers=all_burrowed_lurkers,
                    air_and_colossi=air_and_colossi_near,
                    hold_defensive=defensive_hold,
                    defensive_anchor=defensive_anchor if defensive_hold else None,
                )
                continue

            # Smart Viking air/ground transitions (TvT Tank-drop + excess unguarded base raid)
            if unit.type_id == UnitID.VIKINGFIGHTER:
                keep_air = air_vikings_kept < air_guard_needed
                if keep_air:
                    air_vikings_kept += 1
                if self._handle_viking_fighter(
                    unit=unit,
                    keep_air=keep_air,
                    air_and_colossi=air_and_colossi_near,
                    ground_combat_enemies=ground_combat_enemies,
                    close_enemy=close_enemy,
                    enemy_air_total=enemy_air_total,
                    total_own_vikings=total_own_vikings,
                    squad_viking_count=squad_viking_count,
                    can_engage=can_engage,
                    air_grid=air_grid,
                ):
                    continue
            elif unit.type_id == UnitID.VIKINGASSAULT:
                if self._handle_viking_assault(
                    unit=unit,
                    air_and_colossi=air_and_colossi_near,
                    ground_combat_enemies=ground_combat_enemies,
                    close_enemy=close_enemy,
                ):
                    continue

            # Siege Tank micro: push & apply pressure by default; immediately pre-siege in a
            # spread concave when holding under sustained home pressure OR Maru stabilizing mode!
            if unit.type_id == UnitID.SIEGETANK:
                tank_spot = (
                    self._tank_spread_spot(defensive_anchor, unit.tag)
                    if defensive_hold
                    else None
                )
                if self._handle_tank_unsieged(
                    unit,
                    ground_combat_enemies,
                    burrowed_lurkers=all_burrowed_lurkers,
                    hold_defensive=defensive_hold,
                    defensive_spot=tank_spot,
                    grid=grid,
                ):
                    continue
            elif unit.type_id == UnitID.SIEGETANKSIEGED:
                self._handle_tank_sieged(
                    unit,
                    ground_combat_enemies,
                    close_enemy,
                    burrowed_lurkers=all_burrowed_lurkers,
                    friendly_bio=friendly_bio,
                    hold_defensive=defensive_hold,
                    defensive_anchor=defensive_anchor if defensive_hold else None,
                )
                continue

            # Thor Anti-Air Payload Mode micro:
            # High-Impact Payload (11 range, bonus vs Massive) vs Battlecruisers/Carriers/Tempests/Broods;
            # Explosive Payload (10 range splash) vs Mutalisks/Phoenix!
            if unit.type_id in {UnitID.THOR, UnitID.THORAP}:
                massive_air = [
                    e
                    for e in air_and_colossi_near
                    if e.type_id
                    in {
                        UnitID.BATTLECRUISER,
                        UnitID.CARRIER,
                        UnitID.TEMPEST,
                        UnitID.BROODLORD,
                        UnitID.MOTHERSHIP,
                        UnitID.COLOSSUS,
                        UnitID.LIBERATOR,
                        UnitID.LIBERATORAG,
                    }
                ]
                light_air_swarm = [
                    e
                    for e in air_and_colossi_near
                    if e.type_id in {UnitID.MUTALISK, UnitID.PHOENIX}
                ]
                if massive_air and unit.type_id == UnitID.THOR:
                    unit(AbilityId.MORPH_THORHIGHIMPACTMODE)
                    continue
                if not massive_air and len(light_air_swarm) >= 2 and unit.type_id == UnitID.THORAP:
                    unit(AbilityId.MORPH_THOREXPLOSIVEMODE)
                    continue

            # Ghost EMP + Maru Steady Targeting (Snipe) micro:
            # Protects active Snipe channels, casts EMP vs Protoss/spellcasters, and Snipes
            # Lurkers/Ultralisks/BroodLords/Vipers/Infestors/Ravagers with overkill reservation!
            if unit.type_id == UnitID.GHOST:
                if self._handle_ghost_abilities(unit, combat_close_enemy, snipe_reserved):
                    continue

            # Active Stimpack for Marines & Marauders when engaging real combat threats (never just creep tumors)
            if has_stim and can_engage and combat_close_enemy:
                if (
                    unit.type_id == UnitID.MARINE
                    and unit.health > 22
                    and not unit.has_buff(BuffId.STIMPACK)
                    and any(
                        cy_distance_to_squared(unit.position, e.position) <= 64.0
                        for e in combat_close_enemy
                    )
                ):
                    unit(AbilityId.EFFECT_STIM_MARINE)
                elif (
                    unit.type_id == UnitID.MARAUDER
                    and unit.health > 45
                    and not unit.has_buff(BuffId.STIMPACKMARAUDER)
                    and any(
                        cy_distance_to_squared(unit.position, e.position) <= 64.0
                        for e in combat_close_enemy
                    )
                ):
                    unit(AbilityId.EFFECT_STIM_MARAUDER)

            unit_grid: np.ndarray = air_grid if unit.is_flying else grid
            # Strictly filter targets by attack domain: air-only units (VikingFighter) MUST only
            # target air units + Colossi (never ground Stalkers/Zealots they cannot shoot!)
            if unit.can_attack_air and not unit.can_attack_ground:
                unit_priority_units: list[Unit] = [
                    u
                    for u in priority_units
                    if u.is_flying or u.type_id == UnitID.COLOSSUS
                ]
                unit_close_enemy: list[Unit] = [
                    u
                    for u in close_enemy
                    if u.is_flying or u.type_id == UnitID.COLOSSUS
                ]
            elif unit.can_attack_air:
                unit_priority_units = priority_units
                unit_close_enemy = close_enemy
            else:
                unit_priority_units = [u for u in priority_units if not u.is_flying]
                unit_close_enemy = [u for u in close_enemy if not u.is_flying]
            attacking_maneuver: CombatManeuver = CombatManeuver()
            if not unit.is_flying:
                attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=avoid_grid))

            # VikingFighter: focus-fire Colossi & Massive Capital Air (BCs/Carriers/Tempests/Broods) first!
            if unit.type_id == UnitID.VIKINGFIGHTER:
                capital_targets = [
                    u
                    for u in unit_priority_units
                    if u.type_id
                    in {
                        UnitID.COLOSSUS,
                        UnitID.BATTLECRUISER,
                        UnitID.CARRIER,
                        UnitID.TEMPEST,
                        UnitID.BROODLORD,
                    }
                ]
                if capital_targets:
                    attacking_maneuver.add(ShootTargetInRange(unit, capital_targets))
                    capital_tgt = min(
                        capital_targets,
                        key=lambda c: (
                            c.health + c.shield,
                            cy_distance_to_squared(unit.position, c.position),
                        ),
                    )
                    attacking_maneuver.add(
                        StutterUnitBack(
                            unit=unit, target=capital_tgt, grid=air_grid
                        )
                    )
                    self.ai.register_behavior(attacking_maneuver)
                    continue

            # Separate live combat threats (units + defensive turrets/bunkers/batteries) from passive
            # buildings (Pylons, Gateways, CyberCore, Depots) so Marauders/Marines NEVER stop to shoot
            # a wall Pylon/Gateway while Stalkers shoot them from the top of the ramp!
            unit_combat_threats: list[Unit] = [
                u
                for u in unit_priority_units
                if (
                    (u.type_id not in ALL_STRUCTURES and u.type_id not in WORKER_TYPES and u.type_id != UnitID.OVERLORD)
                    or u.type_id in DEFENSIVE_STRUCTURES
                )
            ]
            combat_threat_nearby: bool = any(
                cy_distance_to_squared(unit.position, e.position) <= 121.0
                for e in unit_combat_threats
            )

            # 1. Always shoot live enemy combat units / defensive turrets in range FIRST!
            if unit_combat_threats:
                if shot := self.iwsp_shoot_in_range(unit, unit_combat_threats):
                    attacking_maneuver.add(shot)
                else:
                    attacking_maneuver.add(ShootTargetInRange(unit, unit_combat_threats))

            # 2. Only stop to shoot workers / passive buildings (Pylons, Gateways, Nexus) when NO live
            #    enemy combat unit is within 11 tiles — otherwise step forward to kill the Stalkers first!
            if not combat_threat_nearby:
                if shot := self.iwsp_shoot_in_range(unit, unit_priority_units):
                    attacking_maneuver.add(shot)
                else:
                    attacking_maneuver.add(ShootTargetInRange(unit, unit_priority_units))
                if shot := self.iwsp_shoot_in_range(unit, unit_close_enemy):
                    attacking_maneuver.add(shot)
                else:
                    attacking_maneuver.add(ShootTargetInRange(unit, unit_close_enemy))

            # Anti-Lurker Bio discipline: NEVER walk Marines/Marauders blindly into burrowed
            # Lurker spine lines (range 8-10)! Hold outside 10.5 tiles while Siege Tanks (13 range)
            # + Liberators + Scans/Ravens shell the Lurkers, and only shoot rushing Lings/Hydras!
            if (
                all_burrowed_lurkers
                and unit.type_id in {UnitID.MARINE, UnitID.MARAUDER}
            ):
                closest_lurker = cy_closest_to(unit.position, all_burrowed_lurkers)
                lurker_d2 = cy_distance_to_squared(unit.position, closest_lurker.position)
                has_artillery_support = any(
                    cy_distance_to_squared(a.position, closest_lurker.position) <= 324.0
                    for a in friendly_artillery
                )
                lurker_unrevealed = not closest_lurker.can_be_attacked
                if lurker_unrevealed or has_artillery_support:
                    # Shoot any non-Lurker enemy already in weapon range (e.g. Lings/Hydras rushing our Tanks)
                    non_lurker_near = [
                        e
                        for e in unit_priority_units
                        if e.type_id != UnitID.LURKERMPBURROWED
                        and cy_distance_to_squared(e.position, closest_lurker.position) > 49.0
                    ]
                    if lurker_d2 < 110.25:  # inside 10.5-tile Lurker danger zone -> pull back!
                        if unit.weapon_cooldown == 0 and non_lurker_near:
                            if shot := self.iwsp_shoot_in_range(unit, non_lurker_near):
                                attacking_maneuver.add(shot)
                            else:
                                attacking_maneuver.add(
                                    ShootTargetInRange(unit, non_lurker_near)
                                )
                        retreat_anchor = (
                            cy_closest_to(unit.position, friendly_artillery).position
                            if friendly_artillery
                            else self.ai.start_location
                        )
                        if (
                            cy_distance_to_squared(
                                closest_lurker.position, retreat_anchor
                            )
                            < 4.0
                        ):
                            retreat_anchor = self.ai.start_location
                        safe_step = Point2(
                            cy_towards(closest_lurker.position, retreat_anchor, 11.5)
                        )
                        attacking_maneuver.add(
                            PathUnitToTarget(
                                unit=unit,
                                target=safe_step,
                                grid=grid,
                                success_at_distance=1.5,
                            )
                        )
                        self.ai.register_behavior(attacking_maneuver)
                        continue
                    elif lurker_d2 <= 225.0:
                        # Safely outside Lurker spine range -> screen Tanks from Lings/Hydras, never charge Lurker!
                        if non_lurker_near:
                            if shot := self.iwsp_shoot_in_range(unit, non_lurker_near):
                                attacking_maneuver.add(shot)
                            else:
                                attacking_maneuver.add(
                                    ShootTargetInRange(unit, non_lurker_near)
                                )
                            screen_tgt = cy_closest_to(unit.position, non_lurker_near)
                            # Only chase rushing enemies if doing so stays outside Lurker range!
                            if (
                                cy_distance_to_squared(
                                    screen_tgt.position, closest_lurker.position
                                )
                                > 110.25
                            ):
                                attacking_maneuver.add(
                                    StutterUnitBack(
                                        unit=unit, target=screen_tgt, grid=unit_grid
                                    )
                                )
                                self.ai.register_behavior(attacking_maneuver)
                                continue
                        # Hold guard position near our sieged Tanks while artillery kills the Lurkers
                        guard_pos = (
                            Point2(
                                cy_towards(
                                    cy_closest_to(
                                        unit.position, friendly_artillery
                                    ).position,
                                    closest_lurker.position,
                                    2.0,
                                )
                            )
                            if friendly_artillery
                            else unit.position
                        )
                        if cy_distance_to_squared(unit.position, guard_pos) > 9.0:
                            attacking_maneuver.add(
                                PathUnitToTarget(
                                    unit=unit,
                                    target=guard_pos,
                                    grid=grid,
                                    success_at_distance=2.0,
                                )
                            )
                        self.ai.register_behavior(attacking_maneuver)
                        continue

            if can_engage:
                if unit_close_enemy:
                    target_unit: Unit | None
                    if unit_combat_threats:
                        target_unit = self.iwsp_pick_target(
                            unit, unit_combat_threats
                        ) or cy_closest_to(unit.position, unit_combat_threats)
                    elif unit_priority_units:
                        target_unit = self.iwsp_pick_target(
                            unit, unit_priority_units
                        ) or cy_closest_to(unit.position, unit_priority_units)
                    else:
                        target_unit = self.iwsp_pick_target(
                            unit, unit_close_enemy
                        ) or cy_closest_to(unit.position, unit_close_enemy)

                    if (
                        not unit.is_flying
                        and not target_unit.is_flying
                        and target_unit.type_id != UnitID.LURKERMPBURROWED
                        and target_unit.ground_range > unit.ground_range
                    ):
                        attacking_maneuver.add(
                            StutterUnitForward(unit=unit, target=target_unit)
                        )
                    else:
                        attacking_maneuver.add(
                            StutterUnitBack(
                                unit=unit, target=target_unit, grid=unit_grid
                            )
                        )

                else:
                    attacking_maneuver.add(
                        PathUnitToTarget(
                            unit=unit,
                            target=target,
                            grid=unit_grid,
                            success_at_distance=5.0,
                        )
                    )
            else:
                attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=unit_grid))
                attacking_maneuver.add(
                    PathUnitToTarget(
                        unit=unit,
                        target=target,
                        grid=unit_grid,
                        success_at_distance=5.0,
                    )
                )
            self.ai.register_behavior(attacking_maneuver)

    def _compute_strategic_tank_anchor(self) -> Point2:
        """Choose the strongest defensive Siege Tank anchor:
        1) Behind a threatened townhall (or high-ground main ramp if main is attacked)
        2) Behind our outermost Planetary Fortress (PF absorbs melee while Tanks splash)
        3) Behind our natural base choke on 2 bases, or high-ground main ramp on 1 base.
        """
        start = self.ai.start_location
        ramp_high = Point2(cy_towards(self.ai.main_base_ramp.top_center, start, 3.5))
        ready_ths = [th for th in self.ai.townhalls if th.is_ready and not th.is_flying]
        if len(ready_ths) <= 1:
            return ramp_high

        # Check if any outer base is actively under ground threat
        ground_enemies = [
            e
            for e in self.ai.enemy_units
            if not e.is_flying and not e.is_memory and e.type_id not in WORKER_TYPES
        ]
        if ground_enemies:
            threatened = [
                th
                for th in ready_ths
                if any(
                    cy_distance_to_squared(e.position, th.position) <= 400.0
                    for e in ground_enemies
                )
            ]
            if threatened:
                th = max(
                    threatened,
                    key=lambda t: cy_distance_to_squared(t.position, start),
                )
                if cy_distance_to_squared(th.position, start) < 64.0:
                    return ramp_high
                return Point2(cy_towards(th.position, start, 4.5))

        # Prefer anchoring behind our outermost Planetary Fortress on 3+ bases
        pfs = [th for th in ready_ths if th.type_id == UnitID.PLANETARYFORTRESS]
        if pfs:
            outer_pf = max(pfs, key=lambda t: cy_distance_to_squared(t.position, start))
            return Point2(cy_towards(outer_pf.position, start, 4.5))

        # On 2 bases, anchor behind our natural overlooking the natural entrance
        nat = max(ready_ths, key=lambda t: cy_distance_to_squared(t.position, start))
        return Point2(cy_towards(nat.position, start, 4.0))

    def _tank_spread_spot(self, anchor: Point2, tag: int) -> Point2:
        """Spread defensive Tanks in a ~2.8-tile concave arc so Ultralisk cleave/biles can't hit all."""
        slot = tag % 5
        if slot == 0:
            return anchor
        angle = (slot - 1) * (math.pi / 2.0) + 0.4
        cand = Point2((anchor.x + 2.8 * math.cos(angle), anchor.y + 2.8 * math.sin(angle)))
        try:
            if self.ai.in_pathing_grid(cand):
                return cand
        except Exception:
            pass
        return anchor

    def _handle_tank_unsieged(
        self,
        tank: Unit,
        ground_combat_enemies: list[Unit],
        burrowed_lurkers: list[Unit] | None = None,
        hold_defensive: bool = False,
        defensive_spot: Point2 | None = None,
        grid: np.ndarray | None = None,
    ) -> bool:
        # Pre-siege immediately at full 13.8-tile range against ANY burrowed Lurker
        # (even unrevealed!) so Tanks fire the instant Scan/Raven detection arrives!
        if burrowed_lurkers:
            closest_lurk = cy_closest_to(tank.position, burrowed_lurkers)
            lurk_d2 = cy_distance_to_squared(tank.position, closest_lurk.position)
            if 16.0 <= lurk_d2 <= 190.44:  # 4.0 - 13.8 tiles
                tank(AbilityId.SIEGEMODE_SIEGEMODE)
                return True

        if ground_combat_enemies:
            closest = cy_closest_to(tank.position, ground_combat_enemies)
            d2 = cy_distance_to_squared(tank.position, closest.position)
            # Siege slightly earlier (<= 13.5 tiles) against sieged Tanks / Lurkers / Bunkers / PFs
            max_d2 = (
                182.25
                if closest.type_id
                in {
                    UnitID.SIEGETANKSIEGED,
                    UnitID.LURKERMPBURROWED,
                    UnitID.LURKERMP,
                    UnitID.BUNKER,
                    UnitID.PLANETARYFORTRESS,
                }
                else 156.25
            )
            # Siege when ground combat enemies are in optimal artillery band (4.5 - 12.5/13.5 tiles)
            if 20.25 <= d2 <= max_d2:
                tank(AbilityId.SIEGEMODE_SIEGEMODE)
                return True

        # Strategic defensive pre-siege: take high-ground / PF / natural position BEFORE the wave hits!
        # Never re-siege right into enemies already swarming inside 4.5 tiles (e.g. Zergling runby on SCVs/Tanks)!
        enemy_swarmed_close = bool(
            ground_combat_enemies
            and cy_distance_to_squared(
                tank.position, cy_closest_to(tank.position, ground_combat_enemies).position
            )
            < 20.25
        )
        if hold_defensive and defensive_spot is not None and not enemy_swarmed_close:
            d2_spot = cy_distance_to_squared(tank.position, defensive_spot)
            if d2_spot <= 42.25:  # within 6.5 tiles of defensive anchor
                # Avoid sieging right on top of the narrowest ramp bottleneck tile
                if cy_distance_to_squared(tank.position, self.ai.main_base_ramp.top_center) >= 4.0:
                    tank(AbilityId.SIEGEMODE_SIEGEMODE)
                    return True
            elif grid is not None:
                m = CombatManeuver()
                m.add(
                    PathUnitToTarget(
                        unit=tank,
                        target=defensive_spot,
                        grid=grid,
                        success_at_distance=3.0,
                    )
                )
                self.ai.register_behavior(m)
                return True
        return False

    def _pick_tank_splash_target(
        self, candidates: list[Unit], friendly_bio: list[Unit]
    ) -> tuple[Unit, float, int, int, int]:
        """Pick the highest-value splash clump while avoiding real-radius (2.0-2.25 tile) friendly fire.

        Returns `(best_target, best_score, scv_hits, bio_hits, enemy_hits)` so callers can
        hold fire (`AbilityId.STOP`) rather than self-nuking friendly SCVs during mineral-line runbys.
        """
        high_val = {
            UnitID.SIEGETANKSIEGED,
            UnitID.ULTRALISK,
            UnitID.HYDRALISK,
            UnitID.ROACH,
            UnitID.RAVAGER,
            UnitID.BANELING,
            UnitID.LURKERMPBURROWED,
            UnitID.IMMORTAL,
            UnitID.COLOSSUS,
            UnitID.STALKER,
            UnitID.HIGHTEMPLAR,
            UnitID.ARCHON,
        }
        best = candidates[0]
        best_score = -1e9
        best_scv_hits = 0
        best_bio_hits = 0
        best_enemy_hits = 1
        for cand in candidates:
            cpos = cand.position
            score = 0.0
            enemy_hits = 0
            for other in candidates:
                if cy_distance_to_squared(cpos, other.position) <= 2.25:
                    enemy_hits += 1
                    score += 3.5 if other.is_armored else 2.0
                    if other.type_id in high_val:
                        score += 2.5
                    if other.type_id == UnitID.BANELING:
                        score += 3.5
                    if other.type_id in {UnitID.LURKERMPBURROWED, UnitID.LURKERMP}:
                        score += 9.0
            # Two-zone real SC2 Tank splash check (1.25 splash + unit radii + movement lead):
            # inner lethal zone (<= 1.35 tiles, d2<=1.82) + outer splash ring (1.35-2.15 tiles, d2<=4.62)
            friendly_inner = 0
            friendly_outer = 0
            if friendly_bio:
                for f in friendly_bio:
                    fd2 = cy_distance_to_squared(cpos, f.position)
                    if fd2 <= 1.82:
                        friendly_inner += 1
                    elif fd2 <= 4.62:
                        friendly_outer += 1
                score -= friendly_inner * 12.0 + friendly_outer * 5.5
            # Strict SCV splash avoidance during Zergling/Zealot mineral-line runbys!
            # Fast melee (Speedling/Baneling/Zealot) sprint ~2.0-2.5t between aim and impact,
            # so use a 3.2t velocity-lead guard ring vs fast melee (2.25t vs slower units).
            scv_inner = 0
            scv_outer = 0
            if self.ai.workers:
                fast_melee = cand.type_id in {
                    UnitID.ZERGLING,
                    UnitID.BANELING,
                    UnitID.ZEALOT,
                }
                scv_outer_d2 = 10.24 if fast_melee else 5.06  # 3.2t vs 2.25t
                for w in self.ai.workers:
                    wd2 = cy_distance_to_squared(cpos, w.position)
                    if wd2 <= 2.56:  # <= 1.6 tiles (lethal 40-dmg splash to 45-HP SCVs!)
                        scv_inner += 1
                    elif wd2 <= scv_outer_d2:
                        scv_outer += 1
                score -= scv_inner * 24.0 + scv_outer * 12.0
            # Massively reward clean zero-FF backline/approaching-wave splash!
            if (friendly_inner + friendly_outer + scv_inner + scv_outer) == 0:
                score += 20.0
                if cand.type_id in high_val:
                    score += 5.0
            if score > best_score:
                best_score = score
                best = cand
                best_scv_hits = scv_inner + scv_outer
                best_bio_hits = friendly_inner + friendly_outer
                best_enemy_hits = max(1, enemy_hits)
        return best, best_score, best_scv_hits, best_bio_hits, best_enemy_hits

    def _handle_tank_sieged(
        self,
        tank: Unit,
        ground_combat_enemies: list[Unit],
        close_enemy: list[Unit],
        burrowed_lurkers: list[Unit] | None = None,
        friendly_bio: list[Unit] | None = None,
        hold_defensive: bool = False,
        defensive_anchor: Point2 | None = None,
    ) -> None:
        all_ground = [u for u in close_enemy if not u.is_flying]
        in_range_combat = [
            u
            for u in ground_combat_enemies
            if 4.0 <= cy_distance_to_squared(tank.position, u.position) <= 169.0
        ]
        if in_range_combat:
            # Pre-aim BEFORE cooldown hits 0 (<= 6 loops covers game_step=4!)
            # so Tanks NEVER fall through to SC2's blind auto-acquire onto SCV/Bio-hugging melee!
            if tank.weapon_cooldown <= 6:
                best, best_score, scv_hits, bio_hits, enemy_hits = (
                    self._pick_tank_splash_target(in_range_combat, friendly_bio or [])
                )
                # Note: in SC2, AbilityId.STOP on a SIEGETANKSIEGED does NOT disable auto-acquire
                # (the engine immediately re-acquires the closest unit on the next frame!).
                # When enemies flood our SCV line with ZERO clean targets left (scv_hits >= 2),
                # UNSIEGE instead: silences 40-dmg splash immediately and lets Tank mode clear
                # point-blank Zerglings with 0% SCV friendly fire!
                if scv_hits >= 2 or (scv_hits >= 1 and enemy_hits <= 2):
                    tank(AbilityId.UNSIEGE_UNSIEGE)
                else:
                    tank.attack(best)
            return
        in_range_any = [
            u
            for u in all_ground
            if 4.0 <= cy_distance_to_squared(tank.position, u.position) <= 169.0
        ]
        if in_range_any:
            if tank.weapon_cooldown <= 6:
                best, best_score, scv_hits, bio_hits, enemy_hits = (
                    self._pick_tank_splash_target(in_range_any, friendly_bio or [])
                )
                if scv_hits >= 2:
                    tank(AbilityId.UNSIEGE_UNSIEGE)
                else:
                    tank.attack(best)
            return

        # Stay sieged if an unrevealed burrowed Lurker is within 14.5 tiles (waiting for Scan/Raven!)
        if burrowed_lurkers and any(
            cy_distance_to_squared(tank.position, l.position) <= 210.25
            for l in burrowed_lurkers
        ):
            return

        # Stay sieged when holding a strategic defensive position (unless swarmed inside min range with no bio!)
        swarmed_alone = not friendly_bio and any(
            cy_distance_to_squared(tank.position, e.position) < 5.29
            for e in ground_combat_enemies
        )
        if swarmed_alone:
            tank(AbilityId.UNSIEGE_UNSIEGE)
            return
        if (
            hold_defensive
            and defensive_anchor is not None
            and cy_distance_to_squared(tank.position, defensive_anchor) <= 81.0
        ):
            return

        # No ground targets within 14.5 tiles -> unsiege to advance with the army
        near_any = [
            u
            for u in all_ground
            if cy_distance_to_squared(tank.position, u.position) <= 210.25
        ]
        if not near_any:
            tank(AbilityId.UNSIEGE_UNSIEGE)

    def _handle_liberator(
        self,
        unit: Unit,
        ground_combat_enemies: list[Unit],
        burrowed_lurkers: list[Unit],
        air_and_colossi: list[Unit],
        squad_position: Point2,
        target: Point2,
        air_grid: np.ndarray,
        hold_defensive: bool = False,
        defensive_anchor: Point2 | None = None,
    ) -> bool:
        """Defender-mode Liberator micro: prioritize burrowed Lurkers (75 dmg/shot, immune to spines!),
        heavy ground armor (Ultralisks/Tanks/Hydras), and Maru overlapping defensive kill-boxes when stabilizing!"""
        now = self.ai.time
        # Pull back wounded Liberator safely on air_grid
        if unit.health_percentage < 0.35:
            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=unit, grid=air_grid))
            self.ai.register_behavior(m)
            return True

        # Respect morph cooldown after recently unsieging
        can_siege = now - self._lib_morph_cd.get(unit.tag, -99.0) >= 4.0
        heavy_ground_types = {
            UnitID.LURKERMPBURROWED,
            UnitID.LURKERMP,
            UnitID.ULTRALISK,
            UnitID.SIEGETANKSIEGED,
            UnitID.IMMORTAL,
            UnitID.THOR,
            UnitID.THORAP,
            UnitID.HYDRALISK,
            UnitID.ROACH,
            UnitID.RAVAGER,
        }
        zone_target: Unit | None = None
        if burrowed_lurkers:
            zone_target = cy_closest_to(unit.position, burrowed_lurkers)
        else:
            heavy = [e for e in ground_combat_enemies if e.type_id in heavy_ground_types]
            if heavy:
                zone_target = cy_closest_to(unit.position, heavy)
            elif len(ground_combat_enemies) >= 3:
                zone_target = cy_closest_to(unit.position, ground_combat_enemies)

        has_range = UpgradeId.LIBERATORAGRANGEUPGRADE in self.ai.state.upgrades
        cast_range = 8.0 if has_range else 5.0

        if can_siege and zone_target is not None:
            # Place circle centered slightly toward our side of the target so we stay safer from Hydras/Stalkers!
            zone_center = Point2(
                cy_towards(zone_target.position, unit.position, 1.5)
            )
            d2_zone = cy_distance_to_squared(unit.position, zone_center)
            if d2_zone <= (cast_range + 0.5) ** 2:
                unit(AbilityId.MORPH_LIBERATORAGMODE, zone_center)
                self._lib_morph_cd[unit.tag] = now
                self._lib_zones[unit.tag] = (zone_center, now)
                return True
            else:
                approach = Point2(
                    cy_towards(zone_center, squad_position, cast_range - 0.5)
                )
                unit.move(approach)
                return True

        # Maru Defensive Kill-Box: when stabilizing / holding home, pre-siege overlapping Liberator
        # circles directly across the approach in front of our outermost PF / choke!
        if can_siege and hold_defensive and defensive_anchor is not None:
            enemy_dir = self.ai.game_info.map_center
            slot = (unit.tag % 3) - 1  # -1, 0, +1 fan across the choke mouth
            base_zone = Point2(cy_towards(defensive_anchor, enemy_dir, 4.5))
            dx = enemy_dir.x - defensive_anchor.x
            dy = enemy_dir.y - defensive_anchor.y
            norm = max(1.0, math.hypot(dx, dy))
            px, py = -dy / norm, dx / norm
            zone_center = Point2(
                (base_zone.x + px * slot * 3.5, base_zone.y + py * slot * 3.5)
            )
            d2_zone = cy_distance_to_squared(unit.position, zone_center)
            if d2_zone <= (cast_range + 0.5) ** 2:
                unit(AbilityId.MORPH_LIBERATORAGMODE, zone_center)
                self._lib_morph_cd[unit.tag] = now
                self._lib_zones[unit.tag] = (zone_center, now)
                return True
            else:
                approach = Point2(
                    cy_towards(zone_center, self.ai.start_location, cast_range - 0.5)
                )
                unit.move(approach)
                return True

        # No siege target -> shoot air threats in range or escort main squad safely
        m = CombatManeuver()
        if air_and_colossi:
            m.add(ShootTargetInRange(unit, air_and_colossi))
        m.add(KeepUnitSafe(unit=unit, grid=air_grid))
        escort_pt = (
            Point2(cy_towards(squad_position, self.ai.start_location, 2.5))
            if cy_distance_to_squared(squad_position, target) > 64.0
            else target
        )
        m.add(
            PathUnitToTarget(
                unit=unit, target=escort_pt, grid=air_grid, success_at_distance=4.0
            )
        )
        self.ai.register_behavior(m)
        return True

    def _handle_liberator_ag(
        self,
        unit: Unit,
        ground_combat_enemies: list[Unit],
        burrowed_lurkers: list[Unit],
        air_and_colossi: list[Unit],
        hold_defensive: bool = False,
        defensive_anchor: Point2 | None = None,
    ) -> None:
        """Hold Defender zone while Lurkers/ground enemies remain inside (or while anchoring a Maru choke)."""
        now = self.ai.time
        zone_entry = self._lib_zones.get(unit.tag)
        zone_center = zone_entry[0] if zone_entry is not None else unit.position
        last_seen = zone_entry[1] if zone_entry is not None else now

        # Check if any ground combat enemy (or burrowed Lurker) is inside the 5.0-radius Defender circle
        in_zone = any(
            cy_distance_to_squared(e.position, zone_center) <= 30.25
            for e in ground_combat_enemies
        ) or any(
            cy_distance_to_squared(l.position, zone_center) <= 30.25
            for l in burrowed_lurkers
        )
        if in_zone:
            self._lib_zones[unit.tag] = (zone_center, now)
            # Stay sieged unless critically low HP (<30%) under fire
            if unit.health_percentage >= 0.30:
                return

        # Emergency unsiege if low HP or attacked by enemy air with nothing in our circle
        if unit.health_percentage < 0.35 or (
            not in_zone
            and any(
                cy_distance_to_squared(a.position, unit.position) <= 100.0
                for a in air_and_colossi
            )
        ):
            unit(AbilityId.MORPH_LIBERATORAAMODE)
            self._lib_morph_cd[unit.tag] = now
            return

        # Stay pre-zoned over our defensive choke during Maru stabilization mode!
        if (
            hold_defensive
            and defensive_anchor is not None
            and cy_distance_to_squared(zone_center, defensive_anchor) <= 121.0
        ):
            return

        # Unsiege to reposition once Defender circle has been empty for >= 4.0s
        if now - last_seen >= 4.0 and now - self._lib_morph_cd.get(unit.tag, -99.0) >= 4.0:
            unit(AbilityId.MORPH_LIBERATORAAMODE)
            self._lib_morph_cd[unit.tag] = now

    def _handle_ghost_abilities(
        self,
        ghost: Unit,
        combat_close_enemy: list[Unit],
        snipe_reserved: dict[int, float],
    ) -> bool:
        """Maru Ghost micro:
        1) NEVER interrupt an active Steady Targeting (Snipe) channel!
        2) Cast EMP on Protoss shield/energy clumps (HT, Archons, Immortals, Colossi) or Zerg spellcasters.
        3) Cast Steady Targeting (170 dmg vs Biological, 10 range) on Lurkers, Ultralisks, Brood Lords,
           Vipers, Infestors, Ravagers, and Overseers with per-frame anti-overkill reservation!
        """
        # Protect active Snipe channel (1.43s) so StutterUnitBack never cancels it!
        if ghost.is_using_ability(AbilityId.EFFECT_GHOSTSNIPE):
            return True

        now = self.ai.time
        if now - self._ghost_emp_cd.get(ghost.tag, -99.0) < 0.9:
            return False

        # 1. EMP (75 energy, 10 range): top priority vs Protoss & Zerg casters (Infestor/Viper)
        if ghost.energy >= 75:
            emp_candidates = [
                e
                for e in combat_close_enemy
                if not e.is_structure
                and cy_distance_to_squared(ghost.position, e.position) <= 132.25
                and (
                    e.shield > 20.0
                    or e.energy >= 45.0
                    or e.type_id
                    in {
                        UnitID.HIGHTEMPLAR,
                        UnitID.ARCHON,
                        UnitID.IMMORTAL,
                        UnitID.COLOSSUS,
                        UnitID.INFESTOR,
                        UnitID.VIPER,
                    }
                )
            ]
            if emp_candidates:
                emp_r2 = 2.25
                best_pos: Point2 | None = None
                best_score = 0.0
                for cand in emp_candidates:
                    cpos = cand.position
                    score = 0.0
                    for other in emp_candidates:
                        if cy_distance_to_squared(cpos, other.position) <= emp_r2:
                            t = other.type_id
                            if (
                                t in {UnitID.HIGHTEMPLAR, UnitID.INFESTOR, UnitID.VIPER}
                                and other.energy >= 45.0
                            ):
                                score += 10.0
                            elif t == UnitID.ARCHON and other.shield > 20.0:
                                score += 8.0
                            elif t == UnitID.IMMORTAL and other.shield > 20.0:
                                score += 6.0
                            elif t == UnitID.COLOSSUS and other.shield > 20.0:
                                score += 5.0
                            elif other.shield > 20.0:
                                score += 2.5
                    if score > best_score:
                        best_score = score
                        best_pos = cpos
                if best_pos is not None and best_score >= 5.0:
                    ghost(AbilityId.EMP_EMP, best_pos)
                    self._ghost_emp_cd[ghost.tag] = now
                    return True

        # 2. Steady Targeting / Snipe (50 energy, 10 range, 170 dmg vs Biological):
        #    Maru's #1 TvZ comeback tool vs Lurkers, Ultralisks, Brood Lords, Vipers, Infestors!
        if ghost.energy >= 50:
            snipe_prio: dict[UnitID, float] = {
                UnitID.LURKERMPBURROWED: 10.0,
                UnitID.LURKERMP: 10.0,
                UnitID.ULTRALISK: 9.5,
                UnitID.BROODLORD: 9.5,
                UnitID.VIPER: 9.0,
                UnitID.INFESTOR: 8.5,
                UnitID.INFESTORBURROWED: 8.5,
                UnitID.HIGHTEMPLAR: 8.0,
                UnitID.RAVAGER: 6.5,
                UnitID.OVERSEER: 6.0,
                UnitID.SWARMHOSTMP: 6.0,
                UnitID.HYDRALISK: 4.0,
                UnitID.ROACH: 3.5,
                UnitID.QUEEN: 3.5,
            }
            best_snipe: Unit | None = None
            best_val = 0.0
            for e in combat_close_enemy:
                prio = snipe_prio.get(e.type_id, 0.0)
                if prio <= 0.0 or not e.can_be_attacked:
                    continue
                # Save energy on low-tier bio (Hydra/Roach/Queen) unless Ghost has >=100 energy
                if prio < 6.0 and ghost.energy < 100:
                    continue
                d2 = cy_distance_to_squared(ghost.position, e.position)
                if d2 > 110.25:  # 10.5 tiles (Snipe cast range is 10.0)
                    continue
                # Anti-overkill: skip target if already reserved for lethal Snipe damage this frame!
                rem_hp = (e.health + e.shield) - snipe_reserved.get(e.tag, 0.0)
                if rem_hp <= 0.0:
                    continue
                val = prio - 0.01 * d2
                if val > best_val:
                    best_val = val
                    best_snipe = e
            if best_snipe is not None:
                ghost(AbilityId.EFFECT_GHOSTSNIPE, best_snipe)
                snipe_reserved[best_snipe.tag] = (
                    snipe_reserved.get(best_snipe.tag, 0.0) + 170.0
                )
                self._ghost_emp_cd[ghost.tag] = now
                return True

        return False

    def _handle_viking_fighter(
        self,
        unit: Unit,
        keep_air: bool,
        air_and_colossi: list[Unit],
        ground_combat_enemies: list[Unit],
        close_enemy: list[Unit],
        enemy_air_total: int,
        total_own_vikings: int,
        squad_viking_count: int,
        can_engage: bool,
        air_grid: np.ndarray,
    ) -> bool:
        """Smart Viking landing with 7.0s per-unit morph cooldown + hysteresis
        to prevent rapid land/lift oscillation:
        1) TvT Tank-drop: land directly on top of sieged Siege Tanks when air is clear
           (inside Tank's 2.0-tile minimum range, dealing bonus Mechanical DPS!).
        2) Excess Vikings (>=5): land on unguarded enemy bases/mineral lines or clean
           ground engagements when no anti-air is needed locally.
        """
        now = self.ai.time
        # Respect per-unit morph cooldown so Vikings commit cleanly instead of flip-flopping
        if now - self._viking_morph_cd.get(unit.tag, -99.0) < 7.0:
            return False

        # Never land if enemy combat air / Colossi are within 16 tiles
        if any(
            cy_distance_to_squared(unit.position, a.position) <= 256.0
            for a in air_and_colossi
        ):
            return False

        # 1. TvT Tank-drop: fly on top of truly isolated Sieged Tanks and land!
        #    NEVER dive into a heavily escorted Marine/Marauder ball (<=2 escorts within 8 tiles).
        if unit.health_percentage >= 0.55:
            sieged_tanks = [
                e
                for e in ground_combat_enemies
                if e.type_id == UnitID.SIEGETANKSIEGED
                and cy_distance_to_squared(unit.position, e.position) <= 121.0
            ]
            if sieged_tanks:
                tank = cy_closest_to(unit.position, sieged_tanks)
                escorts = sum(
                    1
                    for e in ground_combat_enemies
                    if e.tag != tank.tag
                    and cy_distance_to_squared(e.position, tank.position) <= 64.0
                )
                if escorts <= 2:
                    d2 = cy_distance_to_squared(unit.position, tank.position)
                    if d2 <= 6.25:
                        unit(AbilityId.MORPH_VIKINGASSAULTMODE)
                        self._viking_morph_cd[unit.tag] = now
                    else:
                        unit.move(tank.position)
                    return True

        # Keep required air-guard Vikings airborne when enemy still has air units
        if keep_air or total_own_vikings < 5 or unit.health_percentage < 0.55:
            return False

        # 2. Excess Vikings (>=5): land at unguarded enemy bases / worker lines (hysteresis <= 8 tiles)
        workers_or_bases = [
            e
            for e in close_enemy
            if not e.is_flying
            and (e.type_id in WORKER_TYPES or e.type_id in TOWNHALL_TYPES)
            and cy_distance_to_squared(unit.position, e.position) <= 64.0
        ]
        if workers_or_bases:
            raid_tgt = cy_closest_to(unit.position, workers_or_bases)
            defenders = sum(
                1
                for e in ground_combat_enemies
                if cy_distance_to_squared(e.position, raid_tgt.position) <= 100.0
            )
            if defenders <= 2:
                if cy_distance_to_squared(unit.position, raid_tgt.position) <= 25.0:
                    unit(AbilityId.MORPH_VIKINGASSAULTMODE)
                    self._viking_morph_cd[unit.tag] = now
                else:
                    unit.move(raid_tgt.position)
                return True

        # 3. Clean ground cleanup when enemy has zero air and army is engaging (<= 7.5 tiles)
        if (
            enemy_air_total == 0
            and can_engage
            and unit.health_percentage >= 0.65
            and any(
                not e.is_flying
                and cy_distance_to_squared(unit.position, e.position) <= 56.25
                for e in close_enemy
            )
        ):
            unit(AbilityId.MORPH_VIKINGASSAULTMODE)
            self._viking_morph_cd[unit.tag] = now
            return True

        # 4. If we have excess Vikings (>=6), zero enemy air, and nothing near main army,
        # send excess Vikings to raid the furthest unguarded enemy base!
        if enemy_air_total == 0 and total_own_vikings >= 6 and not close_enemy:
            enemy_bases = [
                s for s in self.ai.enemy_structures if s.type_id in TOWNHALL_TYPES
            ]
            if len(enemy_bases) >= 2:
                raid_base = max(
                    enemy_bases,
                    key=lambda b: cy_distance_to_squared(
                        b.position, self.ai.enemy_start_locations[0]
                    ),
                )
                m = CombatManeuver()
                m.add(
                    PathUnitToTarget(
                        unit=unit,
                        target=raid_base.position,
                        grid=air_grid,
                        success_at_distance=4.0,
                    )
                )
                self.ai.register_behavior(m)
                return True

        return False

    def _handle_viking_assault(
        self,
        unit: Unit,
        air_and_colossi: list[Unit],
        ground_combat_enemies: list[Unit],
        close_enemy: list[Unit],
    ) -> bool:
        """Lift off immediately for emergency escape/close air, otherwise respect 7s cooldown + 15-tile hysteresis."""
        now = self.ai.time
        # Emergency bypass: air threat within 11 tiles OR low HP (<35%) under ground fire
        if any(
            cy_distance_to_squared(unit.position, a.position) <= 121.0
            for a in air_and_colossi
        ):
            unit(AbilityId.MORPH_VIKINGFIGHTERMODE)
            self._viking_morph_cd[unit.tag] = now
            return True

        if unit.health_percentage < 0.35 and any(
            cy_distance_to_squared(unit.position, e.position) <= 64.0
            for e in ground_combat_enemies
        ):
            unit(AbilityId.MORPH_VIKINGFIGHTERMODE)
            self._viking_morph_cd[unit.tag] = now
            return True

        # Respect 7s cooldown before non-emergency liftoffs
        if now - self._viking_morph_cd.get(unit.tag, -99.0) < 7.0:
            return False

        # Air threat within 14 tiles or zero ground targets within 15 tiles -> lift off
        if any(
            cy_distance_to_squared(unit.position, a.position) <= 196.0
            for a in air_and_colossi
        ) or not any(
            not e.is_flying
            and cy_distance_to_squared(unit.position, e.position) <= 225.0
            for e in close_enemy
        ):
            unit(AbilityId.MORPH_VIKINGFIGHTERMODE)
            self._viking_morph_cd[unit.tag] = now
            return True

        return False

    def _handle_medivac(self, unit, target, squad_position, units):
        if unit.is_using_ability(AbilityId.MEDIVACHEAL_HEAL):
            return
        grid: np.ndarray = self.ai.mediator.get_air_grid
        other_units: list[Unit] = [
            u for u in units if u.type_id in {UnitID.MARINE, UnitID.MARAUDER}
        ]
        if len(other_units) > 0:
            _target: Point2 = squad_position
        else:
            _target: Point2 = target

        attacking_maneuver: CombatManeuver = CombatManeuver()
        if len(other_units) == 0:
            attacking_maneuver.add(KeepUnitSafe(unit=unit, grid=grid))
            attacking_maneuver.add(
                PathUnitToTarget(unit=unit, grid=grid, target=_target)
            )
        else:
            attacking_maneuver.add(AMove(unit, _target))
        self.ai.register_behavior(attacking_maneuver)
