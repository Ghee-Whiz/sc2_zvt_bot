from __future__ import annotations

from typing import TYPE_CHECKING

from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import KeepUnitSafe
from ares.consts import WORKER_TYPES, UnitRole
from cython_extensions import cy_center, cy_closest_to, cy_distance_to_squared, cy_towards
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

if TYPE_CHECKING:
    from ares import AresBot

CREEP_TUMOR_TYPES: set[UnitTypeId] = {
    UnitTypeId.CREEPTUMOR,
    UnitTypeId.CREEPTUMORBURROWED,
    UnitTypeId.CREEPTUMORQUEEN,
}

MATRIX_PRIORITY_TARGETS: set[UnitTypeId] = {
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.SIEGETANK,
    UnitTypeId.COLOSSUS,
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.THOR,
    UnitTypeId.THORAP,
    UnitTypeId.IMMORTAL,
    UnitTypeId.WARPPRISM,
    UnitTypeId.INFESTOR,
    UnitTypeId.VIPER,
}


def _safe_has_creep(ai: "AresBot", pos: Point2) -> bool:
    try:
        return bool(ai.has_creep(pos))
    except Exception:
        return False


def micro_ravens(
    ai: "AresBot",
    ravens: Units,
    army_target: Point2,
    cast_cd: dict[int, float],
) -> None:
    """Shared Terran Raven micro:
    - Safe positioning on air_grid (never feed to Queens/Hydras/Spores)
    - Interference Matrix on high-value targets, Anti-Armor Missile on dense clumps, Auto-Turrets
    - Active TvZ creep-clearing: sweeps creep edge & hovers safely over Creep Tumors within
      11-tile detection aura so Bio/Cyclones immediately snipe them!
    """
    air_grid = ai.mediator.get_air_grid
    now = ai.time
    attackers = ai.mediator.get_units_from_role(role=UnitRole.ATTACKING)
    cyclones = ai.mediator.get_units_from_role(role=UnitRole.CONTROL_GROUP_ONE)
    escort_units = [u for u in (list(attackers) + list(cyclones)) if not u.is_flying]
    if not escort_units:
        escort_units = list(attackers) + list(cyclones)
    if escort_units:
        escort_pos = Point2(cy_center(escort_units))
        lead_escort = min(
            escort_units,
            key=lambda u: cy_distance_to_squared(u.position, army_target),
        ).position
    else:
        escort_pos = army_target
        lead_escort = army_target

    default_hover = Point2(cy_towards(escort_pos, ai.start_location, 3.5))

    # Sustained home-pressure metric: Raven stays with the pushing army by default
    # (clearing creep & supporting attacks) and ONLY pulls back to drop defensive
    # Auto-Turret walls when home bases face sustained pressure (>=10s of >=4 combat
    # enemies) or an overwhelming wave (>=10 enemies) that existing defenses can't clear!
    real_home_threats = [
        u
        for u in ai.enemy_units
        if not u.is_memory
        and u.type_id not in CREEP_TUMOR_TYPES
        and u.type_id not in WORKER_TYPES
        and u.type_id
        not in {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.CHANGELING,
            UnitTypeId.CHANGELINGMARINE,
            UnitTypeId.CHANGELINGMARINESHIELD,
            UnitTypeId.CHANGELINGZERGLING,
            UnitTypeId.CHANGELINGZERGLINGWINGS,
        }
        and any(
            cy_distance_to_squared(u.position, th.position) <= 324.0
            for th in ai.townhalls
        )
    ]
    prev_since = cast_cd.get(-1, -1.0)
    prev_last = cast_cd.get(-2, -99.0)
    if len(real_home_threats) >= 4:
        if prev_since < 0.0:
            prev_since = now
            cast_cd[-1] = now
        cast_cd[-2] = now
    elif now - prev_last >= 4.0:
        prev_since = -1.0
        cast_cd[-1] = -1.0

    sustained_home = (
        (len(real_home_threats) >= 4 and prev_since >= 0.0 and (now - prev_since) >= 10.0)
        or len(real_home_threats) >= 10
    )
    defending_home = sustained_home
    if defending_home and real_home_threats:
        threat_center = Point2(cy_center(real_home_threats))
        default_hover = Point2(cy_towards(threat_center, ai.start_location, 4.5))

    # Gather known/visible Creep Tumors in TvZ for active creep clearing
    creep_tumors: list[Unit] = []
    if ai.enemy_race == Race.Zerg and not defending_home:
        seen_tags: set[int] = set()
        for src in (ai.enemy_structures, ai.enemy_units):
            for u in src:
                if u.type_id in CREEP_TUMOR_TYPES and u.tag not in seen_tags:
                    seen_tags.add(u.tag)
                    creep_tumors.append(u)

    # Track live/unrevealed burrowed Lurkers so Ravens prioritize mobile detection over creep clearing!
    burrowed_lurkers: list[Unit] = [
        u
        for u in ai.enemy_units
        if not u.is_memory and u.type_id == UnitTypeId.LURKERMPBURROWED
    ]

    for r_idx, raven in enumerate(ravens):
        near_enemies = [
            u
            for u in ai.enemy_units
            if not u.is_memory
            and u.type_id not in CREEP_TUMOR_TYPES
            and cy_distance_to_squared(u.position, raven.position) <= 100.0
        ]
        # Faster turret cadence (0.8s) when banking >=100 energy during home defense!
        cd_req = 0.8 if (defending_home and raven.energy >= 100) else 1.5
        can_cast = now - cast_cd.get(raven.tag, -99.0) >= cd_req

        # Safe parting defensive Auto-Turret before retreating if low HP / unsafe tile
        if raven.health_percentage < 0.45 or not ai.mediator.is_position_safe(
            grid=air_grid, position=raven.position
        ):
            if can_cast and raven.energy >= 50 and near_enemies:
                close_escape = [
                    e
                    for e in near_enemies
                    if cy_distance_to_squared(e.position, raven.position) <= 56.25
                ]
                if close_escape:
                    tgt = cy_closest_to(raven.position, close_escape)
                    turret_pos = Point2(cy_towards(raven.position, tgt.position, 1.8))
                    raven(AbilityId.BUILDAUTOTURRET_AUTOTURRET, turret_pos)
                    cast_cd[raven.tag] = now
                    continue
            m = CombatManeuver()
            m.add(KeepUnitSafe(unit=raven, grid=air_grid))
            ai.register_behavior(m)
            continue

        if can_cast and raven.energy >= 75 and near_enemies:
            mat_targets = [
                e
                for e in near_enemies
                if e.type_id in MATRIX_PRIORITY_TARGETS
                and not e.has_buff(BuffId.RAVENSCRAMBLERMISSILE)
            ]
            if mat_targets:
                tgt = cy_closest_to(raven.position, mat_targets)
                raven(AbilityId.EFFECT_INTERFERENCEMATRIX, tgt)
                cast_cd[raven.tag] = now
                continue

            # During home-base defense against swarms, prefer defensive Auto-Turrets
            # (body-block + 150 HP tank + 21.6 DPS) unless >=6 enemies are tightly clumped
            combat_clump = [
                e
                for e in near_enemies
                if e.type_id not in WORKER_TYPES and not e.is_structure
            ]
            clump_min = 6 if defending_home else 4
            if len(combat_clump) >= clump_min:
                clump_center = Point2(cy_center(combat_clump))
                tgt = cy_closest_to(clump_center, combat_clump)
                raven(AbilityId.EFFECT_ANTIARMORMISSILE, tgt)
                cast_cd[raven.tag] = now
                continue

        if can_cast and raven.energy >= 50 and near_enemies:
            # Auto-Turret has 6.0 attack range but 2.0 cast range: drop 2.0 tiles in front
            # of the Raven's OWN SAFE position so it never suicides into Hydras/Queens!
            close_targets = [
                e
                for e in near_enemies
                if cy_distance_to_squared(e.position, raven.position) <= 72.25
            ]
            if close_targets:
                tgt = cy_closest_to(raven.position, close_targets)
                turret_pos = Point2(cy_towards(raven.position, tgt.position, 2.0))
                raven(AbilityId.BUILDAUTOTURRET_AUTOTURRET, turret_pos)
                cast_cd[raven.tag] = now
                continue

        # Multi-Raven split: if we have >=2 Ravens and home bases have any threat (e.g. Lurkers),
        # keep Raven #1 covering our home bases while Raven #0 stays with the pushing Tank army!
        hover_pos = default_hover
        if r_idx >= 1 and real_home_threats:
            threat_center = Point2(cy_center(real_home_threats))
            home_lurkers = [
                l
                for l in burrowed_lurkers
                if any(
                    cy_distance_to_squared(l.position, th.position) <= 400.0
                    for th in ai.townhalls
                )
            ]
            if home_lurkers:
                hl = cy_closest_to(ai.start_location, home_lurkers)
                cand = Point2(cy_towards(hl.position, ai.start_location, 7.5))
                if ai.mediator.is_position_safe(grid=air_grid, position=cand):
                    hover_pos = cand
                else:
                    hover_pos = Point2(cy_towards(threat_center, ai.start_location, 5.5))
            else:
                hover_pos = Point2(cy_towards(threat_center, ai.start_location, 5.5))
        elif burrowed_lurkers and escort_units and not defending_home:
            # Priority #1 in TvZ: hover safely at ~8.0 tiles from the closest burrowed Lurker
            # near our army (inside 11-tile detector aura, outside Hydra/Spore reach!)
            near_lurkers = [
                l
                for l in burrowed_lurkers
                if cy_distance_to_squared(l.position, escort_pos) <= 484.0
            ]
            if near_lurkers:
                lurk = cy_closest_to(escort_pos, near_lurkers)
                for standoff in (8.0, 9.0, 10.0):
                    cand = Point2(cy_towards(lurk.position, escort_pos, standoff))
                    if ai.mediator.is_position_safe(grid=air_grid, position=cand):
                        hover_pos = cand
                        break
        elif ai.enemy_race == Race.Zerg and escort_units and not defending_home:
            # TvZ Active Creep-Clearing Positioning (when no burrowed Lurkers need immediate detection):
            # 1) Hover safely within 11-tile detection radius of any Creep Tumor near our army
            # 2) Sweep the forward creep edge ahead of our advancing Marines/Cyclones
            near_tumors = [
                t
                for t in creep_tumors
                if cy_distance_to_squared(t.position, escort_pos) <= 400.0
            ]
            if near_tumors:
                tumor = cy_closest_to(escort_pos, near_tumors)
                candidate = Point2(cy_towards(tumor.position, escort_pos, 4.5))
                if ai.mediator.is_position_safe(grid=air_grid, position=candidate):
                    hover_pos = candidate
                elif ai.mediator.is_position_safe(grid=air_grid, position=escort_pos):
                    hover_pos = escort_pos
            else:
                # If our army is on or approaching creep, sweep slightly forward so 11-tile
                # detection uncovers buried Creep Tumors ahead of our Marines!
                probe_ahead = Point2(cy_towards(lead_escort, army_target, 6.0))
                if _safe_has_creep(ai, lead_escort) or _safe_has_creep(ai, probe_ahead):
                    sweep_pos = Point2(cy_towards(lead_escort, ai.start_location, 2.0))
                    if ai.mediator.is_position_safe(grid=air_grid, position=sweep_pos):
                        hover_pos = sweep_pos

        if cy_distance_to_squared(raven.position, hover_pos) > 6.25:
            raven.move(hover_pos)
