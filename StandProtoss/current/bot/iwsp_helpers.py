"""
bot/iwsp_helpers.py
Shared runtime glue connecting AresBot sub-bots (`really`, `why`, `what`)
to `bot/iwsp_policy.py` and recording per-game diagnostic telemetry.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import yaml
from ares.behaviors.combat.individual import AttackTarget
from ares.consts import WORKER_TYPES
from cython_extensions import cy_attack_ready, cy_in_attack_range
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.unit import Unit
from sc2.units import Units

if TYPE_CHECKING:
    from ares import AresBot

ANTI_AIR_STATIC_DEFENSE: set[UnitTypeId] = {
    UnitTypeId.BUNKER,
    UnitTypeId.MISSILETURRET,
    UnitTypeId.SPORECRAWLER,
    UnitTypeId.PHOTONCANNON,
}
GROUND_STATIC_DEFENSE: set[UnitTypeId] = {
    UnitTypeId.BUNKER,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.SPINECRAWLER,
    UnitTypeId.PHOTONCANNON,
}
DETECTION_STRUCTURES: set[UnitTypeId] = {
    UnitTypeId.MISSILETURRET,
    UnitTypeId.SPORECRAWLER,
    UnitTypeId.PHOTONCANNON,
}
# python-sc2 reports 0 weapon DPS/range for beam units like Void Ray
VOID_RAY_EST_DPS: float = 20.0
VOID_RAY_ARMORED_DPS: float = 28.0
VOID_RAY_EST_RANGE: float = 6.0
MUTA_BOUNCE_MULTIPLIER: float = 1.35


def ensure_iwsp_telemetry(ai: "AresBot") -> dict[str, Any]:
    """Ensures `ai._iwsp_telemetry` exists and returns it."""
    telemetry = getattr(ai, "_iwsp_telemetry", None)
    if telemetry is None:
        telemetry = {
            "race": None,
            "enemy_race": None,
            "map_name": None,
            "chosen_opening": None,
            "build_order_synced": False,
            "context_features": None,
            "engage_calls": 0,
            "engage_commits": 0,
            "target_calls": 0,
            "retreat_threshold_calls": 0,
            "pivot_calls": 0,
        }
        ai._iwsp_telemetry = telemetry
    return telemetry


def _load_opponent_history(
    ai: "AresBot",
) -> tuple[float, float, float, dict[str, tuple[int, int, bool]]]:
    """Parses Ares's `data/{opponent_id}-{race}.json` into interpretable priors."""
    if getattr(ai, "_iwsp_ignore_disk_history", False) or not ai.config.get(
        "UseData", True
    ):
        return 0.0, 0.0, 0.5, {}
    opp_id = getattr(ai, "opponent_id", None)
    race_lower = ai.race.name.lower()
    data_path = Path("data") / f"{opp_id}-{race_lower}.json"
    if not data_path.exists():
        return 0.0, 0.0, 0.5, {}

    try:
        records = json.loads(data_path.read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            return 0.0, 0.0, 0.5, {}
    except Exception:
        return 0.0, 0.0, 0.5, {}

    enemy_race_str = str(ai.enemy_race)
    # Prefer history matching the same opponent race (important when opp_id is None locally)
    filtered = [r for r in records if r.get("EnemyRace") == enemy_race_str]
    if not filtered:
        filtered = records

    # Ignore 0-second aborted games when computing duration stats
    valid_dur = [r for r in filtered if (r.get("Duration") or 0) > 30]
    short_rate = (
        sum(1 for r in valid_dur if r["Duration"] < 300) / len(valid_dur)
        if valid_dur
        else 0.0
    )
    macro_rate = (
        sum(1 for r in valid_dur if r["Duration"] > 540) / len(valid_dur)
        if valid_dur
        else 0.0
    )

    # Ares DataManager encodes Result as: 2 = Victory, 0 = Defeat, 1 = Tie
    # and seeds a dummy record with Duration == 0 that should be skipped.
    wins_total = 0
    losses_total = 0
    build_stats: dict[str, list[Any]] = {}
    for r in filtered:
        if (r.get("Duration") or 0) <= 0:
            continue
        res = r.get("Result")
        strat = r.get("StrategyUsed")
        if not strat:
            continue
        is_win = res in (2, "Victory", "Result.Victory")
        is_loss = res in (0, "Defeat", "Result.Defeat")
        if not (is_win or is_loss):
            continue
        if strat not in build_stats:
            build_stats[strat] = [0, 0, False]
        if is_win:
            wins_total += 1
            build_stats[strat][0] += 1
            build_stats[strat][2] = False
        else:
            losses_total += 1
            build_stats[strat][1] += 1
            build_stats[strat][2] = True

    total = wins_total + losses_total
    loss_rate = (losses_total + 1.0) / (total + 2.0)
    history_map = {k: (v[0], v[1], v[2]) for k, v in build_stats.items()}
    return short_rate, macro_rate, loss_rate, history_map


def _compute_ground_rush_distance(ai: "AresBot") -> tuple[float, float]:
    """Returns (ground_path_distance, air_euclidean_distance)."""
    start = ai.start_location
    enemy_start = ai.enemy_start_locations[0]
    air_dist = float(start.distance_to(enemy_start))
    try:
        grid = ai.mediator.get_ground_grid
        path = ai.mediator.find_raw_path(
            start=start, target=enemy_start, grid=grid, sensitivity=5
        )
        if path and len(path) >= 2:
            ground_dist = sum(
                float(path[i].distance_to(path[i + 1])) for i in range(len(path) - 1)
            )
            return max(ground_dist, air_dist), air_dist
    except Exception:
        pass
    return air_dist, air_dist


def select_iwsp_opening(ai: "AresBot") -> str:
    """Computes real map/matchup/history features, scores candidate openings with
    `ai.iwsp`, and properly syncs Ares's `BuildOrderRunner`."""
    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["race"] = ai.race.name
    telemetry["enemy_race"] = ai.enemy_race.name
    telemetry["map_name"] = getattr(ai.game_info, "map_name", "unknown")

    # Prevent controlled evaluation runs from mutating local `data/*.json`
    if getattr(ai, "_iwsp_ignore_disk_history", False):
        hub = getattr(ai, "manager_hub", None)
        if hub is not None and hasattr(hub, "data_manager"):
            hub.data_manager.data_saved = True

    # Respect Debug: True -> test_123 override from {protoss,terran,zerg}_builds.yml
    if ai.config.get("Debug", False):
        chosen = ai.build_order_runner.chosen_opening
        telemetry["chosen_opening"] = chosen
        telemetry["build_order_synced"] = True
        return chosen

    ground_dist, air_dist = _compute_ground_rush_distance(ai)
    # Centered map geometry features so standard ~140-tile ladder maps stay near 0
    ground_dist_centered = float(np.clip((ground_dist - 140.0) / 60.0, -1.0, 1.0))
    # Higher value = longer winding ground path relative to direct air distance
    air_shortcut_adv = float(np.clip(1.0 - (air_dist / max(ground_dist, 1.0)), 0.0, 0.5))
    ramp_width = min(len(getattr(ai.main_base_ramp, "upper", [])) / 6.0, 1.0)
    try:
        nat_dist = float(ai.start_location.distance_to(ai.mediator.get_own_nat))
    except Exception:
        nat_dist = 30.0
    nat_dist_norm = min(nat_dist / 45.0, 1.0)

    opp_is_t = 1.0 if ai.enemy_race == Race.Terran else 0.0
    opp_is_p = 1.0 if ai.enemy_race == Race.Protoss else 0.0
    opp_is_z = 1.0 if ai.enemy_race == Race.Zerg else 0.0

    short_rate, macro_rate, loss_rate, build_history = _load_opponent_history(ai)

    context_features = np.array(
        [
            ground_dist_centered,
            air_shortcut_adv,
            ramp_width,
            nat_dist_norm,
            opp_is_t,
            opp_is_p,
            opp_is_z,
            short_rate,
            macro_rate,
            loss_rate,
        ],
        dtype=np.float32,
    )
    telemetry["context_features"] = [round(float(x), 4) for x in context_features]

    yml_path = f"{ai.race.name.lower()}_builds.yml"
    with open(yml_path, encoding="utf-8") as f:
        build_cfg = yaml.safe_load(f) or {}

    race_key = ai.enemy_race.name
    choices = build_cfg.get("BuildChoices", {})
    candidates = choices.get(race_key, {}).get("Cycle", [])
    if not candidates or not hasattr(ai, "iwsp"):
        chosen = ai.build_order_runner.chosen_opening
        telemetry["chosen_opening"] = chosen
        telemetry["build_order_synced"] = True
        return chosen

    scores = ai.iwsp.score_builds(
        candidates,
        context_features,
        my_race=ai.race.name,
        build_history=build_history,
    )
    best_opening = max(scores, key=scores.get)

    builds_dict = build_cfg.get("Builds", {})
    synced = True
    if best_opening != ai.build_order_runner.chosen_opening:
        if best_opening in builds_dict:
            # Properly update Ares BuildOrderRunner so YAML build order matches opening class
            ai.build_order_runner.switch_opening(best_opening, remove_completed=False)
            # Keep Ares DataManager aligned so post-game data/*.json logs the true opening
            hub = getattr(ai, "manager_hub", None)
            if hub is not None and hasattr(hub, "data_manager"):
                hub.data_manager.chosen_opening = best_opening
        else:
            synced = False

    telemetry["chosen_opening"] = best_opening
    telemetry["build_order_synced"] = synced
    return best_opening


def _unit_effective_dps(
    unit: Unit,
    against_air: bool,
    enemy_count: int = 1,
    enemy_has_armored: bool = False,
) -> float:
    if unit.type_id == UnitTypeId.VOIDRAY:
        return VOID_RAY_ARMORED_DPS if enemy_has_armored else VOID_RAY_EST_DPS
    mult = (
        MUTA_BOUNCE_MULTIPLIER
        if unit.type_id == UnitTypeId.MUTALISK and enemy_count >= 2
        else 1.0
    )
    if against_air:
        if unit.air_dps > 0:
            return float(unit.air_dps) * mult
        if unit.type_id == UnitTypeId.BUNKER:
            return 28.0
        if unit.type_id in ANTI_AIR_STATIC_DEFENSE:
            return 20.0
        return 0.0
    if unit.ground_dps > 0:
        return float(unit.ground_dps) * mult
    if unit.type_id == UnitTypeId.BUNKER:
        return 28.0
    if unit.type_id in GROUND_STATIC_DEFENSE:
        return 20.0
    return 0.0


def _unit_effective_range(unit: Unit, against_air: bool) -> float:
    if unit.type_id == UnitTypeId.VOIDRAY:
        return VOID_RAY_EST_RANGE
    return float(unit.air_range if against_air else unit.ground_range)


def _unit_supply(ai: "AresBot", unit: Unit) -> float:
    if unit.is_structure:
        if (
            unit.type_id in ANTI_AIR_STATIC_DEFENSE
            or unit.type_id in GROUND_STATIC_DEFENSE
        ):
            return 3.0
        return 0.0
    if unit.type_id in WORKER_TYPES:
        return 0.25
    try:
        return float(ai.calculate_supply_cost(unit.type_id))
    except Exception:
        return 1.0


def _local_threat_supply_diff(
    ai: "AresBot",
    squad_list: list[Unit],
    enemy_list: list[Unit],
    ally_is_air: bool,
) -> float:
    """Local threat-matched supply difference (avoids counting ground-only
    enemies across the map against flying harass squads)."""
    ally_supply = sum(_unit_supply(ai, u) for u in squad_list)
    enemy_threat_supply = 0.0
    for u in enemy_list:
        can_hit_squad = (
            (u.can_attack_air or u.type_id in ANTI_AIR_STATIC_DEFENSE)
            if ally_is_air
            else (u.can_attack_ground or u.type_id in GROUND_STATIC_DEFENSE)
        )
        if can_hit_squad:
            enemy_threat_supply += _unit_supply(ai, u)
    return ally_supply - enemy_threat_supply


def iwsp_should_engage(
    ai: "AresBot",
    squad_units: Units | list[Unit],
    nearby_enemies: Units | list[Unit],
    currently_engaging: bool = False,
) -> bool:
    """Computes domain-matched squad vs enemy features and queries `ai.iwsp.should_engage`."""
    if not hasattr(ai, "iwsp") or not squad_units:
        return True
    if not nearby_enemies:
        return True

    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["engage_calls"] += 1

    squad_list = list(squad_units)
    enemy_list = list(nearby_enemies)
    ally_air_frac = sum(1 for u in squad_list if u.is_flying) / len(squad_list)
    enemy_air_frac = sum(1 for u in enemy_list if u.is_flying) / len(enemy_list)
    ally_is_air = ally_air_frac >= 0.5
    enemy_is_air = enemy_air_frac >= 0.5
    enemy_has_armored = any(getattr(u, "is_armored", False) for u in enemy_list)

    ally_dps = sum(
        _unit_effective_dps(
            u,
            against_air=enemy_is_air,
            enemy_count=len(enemy_list),
            enemy_has_armored=enemy_has_armored,
        )
        for u in squad_list
    )
    enemy_dps = sum(
        _unit_effective_dps(u, against_air=ally_is_air, enemy_count=len(squad_list))
        for u in enemy_list
    )
    ally_hp = sum(u.health + u.shield for u in squad_list)
    enemy_hp = sum(u.health + u.shield for u in enemy_list)
    enemy_workers = sum(1 for u in enemy_list if u.type_id in WORKER_TYPES)
    low_hp_frac = sum(
        1
        for u in squad_list
        if (u.health + u.shield) / max(u.health_max + u.shield_max, 1.0) < 0.35
    ) / len(squad_list)

    ally_avg_range = sum(
        _unit_effective_range(u, against_air=enemy_is_air) for u in squad_list
    ) / len(squad_list)
    enemy_avg_range = sum(
        _unit_effective_range(u, against_air=ally_is_air) for u in enemy_list
    ) / len(enemy_list)

    cloaked_safe = 0
    for u in squad_list:
        if u.is_cloaked and not ai.mediator.get_is_detected(unit=u):
            cloaked_safe += 1
    cloaked_safe_frac = cloaked_safe / len(squad_list)

    supply_diff = _local_threat_supply_diff(ai, squad_list, enemy_list, ally_is_air)

    decision = ai.iwsp.should_engage(
        ally_dps=ally_dps,
        enemy_dps=enemy_dps,
        ally_hp=ally_hp,
        enemy_hp=enemy_hp,
        enemy_workers_near=enemy_workers,
        ally_low_hp_frac=low_hp_frac,
        supply_diff=supply_diff,
        time_seconds=ai.time,
        range_advantage=ally_avg_range - enemy_avg_range,
        cloaked_safe_frac=cloaked_safe_frac,
        currently_engaging=currently_engaging,
    )
    if decision:
        telemetry["engage_commits"] += 1
    return decision


def iwsp_pick_target(
    ai: "AresBot", attacker: Unit, targets: Units | list[Unit]
) -> Optional[Unit]:
    """Ranks candidate targets using `ai.iwsp.score_target`."""
    if not hasattr(ai, "iwsp") or not targets:
        return None

    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["target_calls"] += 1

    attacker_flying = attacker.is_flying
    attacker_cloaked_safe = bool(
        attacker.is_cloaked and not ai.mediator.get_is_detected(unit=attacker)
    )
    current_order_target = attacker.order_target

    def _score(t: Unit) -> float:
        ehp = float(t.health + t.shield)
        max_ehp = max(float(t.health_max + t.shield_max), 1.0)
        try:
            alpha = float(
                attacker.calculate_damage_vs_target(t, include_overkill_damage=True)[0]
            )
        except Exception:
            alpha = 0.0
        overkill = max(0.0, alpha - ehp) / max(alpha, 1.0) if alpha > 0.0 else 0.0
        can_hit_me = bool(
            (t.can_attack_air or t.type_id in ANTI_AIR_STATIC_DEFENSE)
            if attacker_flying
            else (t.can_attack_ground or t.type_id in GROUND_STATIC_DEFENSE)
        )
        is_det = bool(t.is_detector or t.type_id in DETECTION_STRUCTURES)
        is_static = bool(
            t.is_structure
            and (
                t.can_attack
                or t.type_id in ANTI_AIR_STATIC_DEFENSE
                or t.type_id in GROUND_STATIC_DEFENSE
            )
        )
        base_score = ai.iwsp.score_target(
            is_worker=(t.type_id in WORKER_TYPES),
            is_static_def=is_static,
            hp_fraction=ehp / max_ehp,
            distance=attacker.distance_to(t),
            is_detector=is_det,
            can_attack_attacker=can_hit_me,
            overkill_waste=overkill,
            is_current_target=(current_order_target == t.tag),
            attacker_cloaked_safe=attacker_cloaked_safe,
        )
        # High-value siege splash threats (Burrowed Lurkers, Siege Tanks) take top focus-fire priority
        if t.type_id in {
            UnitTypeId.LURKERMPBURROWED,
            UnitTypeId.LURKERMP,
            UnitTypeId.SIEGETANKSIEGED,
        }:
            base_score += 1.25
        return base_score

    return max(targets, key=_score)


def iwsp_shoot_in_range(
    ai: "AresBot",
    unit: Unit,
    targets: Units | list[Unit],
    extra_range: float = 0.0,
) -> Optional[AttackTarget]:
    """Returns an `AttackTarget` behavior for the highest-scoring in-range enemy
    when the unit's weapon is ready, or `None` if nothing can be shot."""
    if not targets:
        return None
    valid = [
        t
        for t in targets
        if not t.is_memory
        and (not t.is_cloaked or t.is_revealed)
        and (not t.is_burrowed or t.is_revealed)
        and (not t.is_flying or unit.can_attack_air or unit.type_id == UnitTypeId.VOIDRAY)
        and (t.is_flying or unit.can_attack_ground or unit.type_id == UnitTypeId.VOIDRAY)
    ]
    if not valid:
        return None
    in_range = cy_in_attack_range(unit, valid, extra_range)
    if not in_range:
        return None

    picked = iwsp_pick_target(ai, unit, in_range)
    if picked is None:
        return None
    if unit.type_id == UnitTypeId.VOIDRAY or cy_attack_ready(ai, unit, picked):
        return AttackTarget(unit=unit, target=picked)
    return None


def iwsp_retreat_hp_threshold(
    ai: "AresBot",
    unit: Unit,
    nearby_enemies: Units | list[Unit],
    has_heal_or_shield: bool = False,
    is_air_harasser: bool = False,
) -> float:
    """Computes dynamic retreat HP/shield threshold via `ai.iwsp`."""
    if not hasattr(ai, "iwsp"):
        return 0.35
    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["retreat_threshold_calls"] += 1

    enemy_list = [
        u for u in (nearby_enemies or ()) if u.distance_to(unit) <= 14.0
    ]
    threats = sum(
        _unit_effective_dps(u, against_air=unit.is_flying) for u in enemy_list
    )
    own_dps = max(_unit_effective_dps(unit, against_air=False), 8.0)
    threat_ratio = min(threats / (own_dps * 3.0), 1.5)
    return ai.iwsp.compute_retreat_hp_threshold(
        local_threat_ratio=threat_ratio,
        has_heal_or_shield=has_heal_or_shield,
        is_air_harasser=is_air_harasser,
    )


def iwsp_aggression_supply_target(ai: "AresBot", base_supply: float) -> float:
    """Scales a macro/harass army-supply pivot threshold via `ai.iwsp`."""
    if not hasattr(ai, "iwsp"):
        return base_supply
    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["pivot_calls"] += 1

    enemy_expanded = bool(getattr(ai.mediator, "get_enemy_expanded", False))
    scale = ai.iwsp.compute_aggression_supply_scale(
        enemy_has_expanded=enemy_expanded,
        time_seconds=ai.time,
    )
    return base_supply * scale
