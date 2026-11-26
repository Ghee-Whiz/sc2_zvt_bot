"""
standalone_v2/helpers_v2.py
Standalone v2 runtime glue for StandaloneV2Bot.

Mounted as `sys.modules["bot.iwsp_helpers"]` ONLY inside StandaloneV2Bot's
process so the original `bot/iwsp_helpers.py` and `bot/iwsp_policy.py` remain
100% untouched.

Upgrades over v1:
  1. Armor-, upgrade-, Stim-, Medivac-, Shield-Battery-, and Glaive-bounce-aware
     effective DPS + Rust `sc2_helper` combat sim integration (`mediator.can_win_fight`).
  2. Upgrade/tech structure denial (Barracks Tech Lab, E-Bay, Forge, Cyber Core,
     Spire, Dark Shrine, powering Pylon) & in-progress expansion denial.
  3. Live + remembered Enemy Composition Tracker (`analyze_enemy_composition`).
  4. Dynamic anti-air & counter-composition blending (`adapt_army_composition`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import yaml
from ares.behaviors.combat.individual import AttackTarget
from ares.consts import EngagementResult, WORKER_TYPES
from cython_extensions import cy_attack_ready, cy_in_attack_range
from sc2.data import Race
from sc2.ids.buff_id import BuffId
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
# Key tech / upgrade structures whose destruction cancels critical upgrades
# (Stim, Combat Shield, +1/+1, Blink, Air tech) or unpowers production.
KEY_TECH_UPGRADE_STRUCTURES: set[UnitTypeId] = {
    UnitTypeId.BARRACKSTECHLAB,
    UnitTypeId.FACTORYTECHLAB,
    UnitTypeId.STARPORTTECHLAB,
    UnitTypeId.ENGINEERINGBAY,
    UnitTypeId.ARMORY,
    UnitTypeId.FUSIONCORE,
    UnitTypeId.GHOSTACADEMY,
    UnitTypeId.FORGE,
    UnitTypeId.CYBERNETICSCORE,
    UnitTypeId.TWILIGHTCOUNCIL,
    UnitTypeId.DARKSHRINE,
    UnitTypeId.FLEETBEACON,
    UnitTypeId.ROBOTICSBAY,
    UnitTypeId.TEMPLARARCHIVE,
    UnitTypeId.SPIRE,
    UnitTypeId.GREATERSPIRE,
    UnitTypeId.BANELINGNEST,
    UnitTypeId.ROACHWARREN,
    UnitTypeId.HYDRALISKDEN,
    UnitTypeId.LURKERDENMP,
    UnitTypeId.INFESTATIONPIT,
    UnitTypeId.ULTRALISKCAVERN,
}
TOWNHALL_STRUCTURES: set[UnitTypeId] = {
    UnitTypeId.NEXUS,
    UnitTypeId.COMMANDCENTER,
    UnitTypeId.ORBITALCOMMAND,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.HATCHERY,
    UnitTypeId.LAIR,
    UnitTypeId.HIVE,
}
COMBAT_AIR_UNITS: set[UnitTypeId] = {
    UnitTypeId.VOIDRAY,
    UnitTypeId.ORACLE,
    UnitTypeId.PHOENIX,
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.MOTHERSHIP,
    UnitTypeId.BANSHEE,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.VIKINGFIGHTER,
    UnitTypeId.LIBERATOR,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.RAVEN,
    UnitTypeId.MUTALISK,
    UnitTypeId.CORRUPTOR,
    UnitTypeId.BROODLORD,
    UnitTypeId.VIPER,
}
AIR_TECH_STRUCTURES: set[UnitTypeId] = {
    UnitTypeId.STARGATE,
    UnitTypeId.FLEETBEACON,
    UnitTypeId.STARPORT,
    UnitTypeId.STARPORTTECHLAB,
    UnitTypeId.FUSIONCORE,
    UnitTypeId.SPIRE,
    UnitTypeId.GREATERSPIRE,
}
CLOAK_OR_BURROW_THREATS: set[UnitTypeId] = {
    UnitTypeId.DARKTEMPLAR,
    UnitTypeId.DARKSHRINE,
    UnitTypeId.BANSHEE,
    UnitTypeId.WIDOWMINE,
    UnitTypeId.WIDOWMINEBURROWED,
    UnitTypeId.LURKERMP,
    UnitTypeId.LURKERMPBURROWED,
    UnitTypeId.LURKERDENMP,
    UnitTypeId.GHOST,
    UnitTypeId.MOTHERSHIP,
}
GROUND_ONLY_UNIT_TYPES: set[UnitTypeId] = {
    UnitTypeId.ZEALOT,
    UnitTypeId.ADEPT,
    UnitTypeId.DARKTEMPLAR,
    UnitTypeId.IMMORTAL,
    UnitTypeId.COLOSSUS,
    UnitTypeId.DISRUPTOR,
    UnitTypeId.MARAUDER,
    UnitTypeId.REAPER,
    UnitTypeId.HELLION,
    UnitTypeId.HELLIONTANK,
    UnitTypeId.SIEGETANK,
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.ZERGLING,
    UnitTypeId.BANELING,
    UnitTypeId.ROACH,
    UnitTypeId.RAVAGER,
    UnitTypeId.LURKERMP,
    UnitTypeId.SWARMHOSTMP,
    UnitTypeId.ULTRALISK,
    UnitTypeId.BROODLORD,
}
GROUND_ONLY_OPENINGS: set[str] = {
    "ProxyZealot",
    "ProxyZealotInMain",
    "ProxyZealotWithProbes",
    "ProxyMarauder",
    "Reapers",
    "BanelingBust",
    "RavagerRush",
    "BroRush",
    "ProxyHatch",
    "ProxyHatchVariation",
    "SwarmHosts",
    "Ultras",
}

VOID_RAY_EST_DPS: float = 16.0
VOID_RAY_EST_RANGE: float = 6.0

ENGAGEMENT_RESULT_SCORE: dict[EngagementResult, float] = {
    EngagementResult.VICTORY_EMPHATIC: 1.0,
    EngagementResult.VICTORY_OVERWHELMING: 0.85,
    EngagementResult.VICTORY_DECISIVE: 0.65,
    EngagementResult.VICTORY_CLOSE: 0.40,
    EngagementResult.VICTORY_MARGINAL: 0.20,
    EngagementResult.TIE: 0.0,
    EngagementResult.LOSS_MARGINAL: -0.20,
    EngagementResult.LOSS_CLOSE: -0.40,
    EngagementResult.LOSS_DECISIVE: -0.65,
    EngagementResult.LOSS_OVERWHELMING: -0.85,
    EngagementResult.LOSS_EMPHATIC: -1.0,
}


@dataclass
class EnemyCompState:
    combat_air_supply: float = 0.0
    total_combat_supply: float = 0.0
    air_supply_frac: float = 0.0
    air_tech_spotted: bool = False
    cloak_threat_spotted: bool = False
    armored_frac: float = 0.0
    light_swarm_frac: float = 0.0
    enemy_bases: int = 1
    expanding_townhall_pos: Optional[Any] = None


def ensure_iwsp_telemetry(ai: "AresBot") -> dict[str, Any]:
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
            "sim_calls": 0,
            "aa_adapt_calls": 0,
            "aa_pivots": 0,
            "expands_behind_pressure": 0,
            "tech_denial_picks": 0,
            "expand_denial_picks": 0,
            "runby_raids": 0,
            "rescouts": 0,
            "rush_defenses": 0,
        }
        ai._iwsp_telemetry = telemetry
    return telemetry


def _load_opponent_history(
    ai: "AresBot",
) -> tuple[float, float, float, dict[str, tuple[int, int, bool]]]:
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
    filtered = [r for r in records if r.get("EnemyRace") == enemy_race_str] or records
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
    """Selects opening via `ai.iwsp` (or forced `--opening` override for testing)."""
    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["race"] = ai.race.name
    telemetry["enemy_race"] = ai.enemy_race.name
    telemetry["map_name"] = getattr(ai.game_info, "map_name", "unknown")

    if getattr(ai, "_iwsp_ignore_disk_history", False):
        hub = getattr(ai, "manager_hub", None)
        if hub is not None and hasattr(hub, "data_manager"):
            hub.data_manager.data_saved = True

    yml_path = f"{ai.race.name.lower()}_builds.yml"
    with open(yml_path, encoding="utf-8") as f:
        build_cfg = yaml.safe_load(f) or {}
    builds_dict = build_cfg.get("Builds", {})

    forced_opening = getattr(ai, "_v2_forced_opening", None)
    if forced_opening and forced_opening in builds_dict:
        if forced_opening != ai.build_order_runner.chosen_opening:
            ai.build_order_runner.switch_opening(forced_opening, remove_completed=False)
            hub = getattr(ai, "manager_hub", None)
            if hub is not None and hasattr(hub, "data_manager"):
                hub.data_manager.chosen_opening = forced_opening
        telemetry["chosen_opening"] = forced_opening
        telemetry["build_order_synced"] = True
        return forced_opening

    if ai.config.get("Debug", False):
        chosen = ai.build_order_runner.chosen_opening
        telemetry["chosen_opening"] = chosen
        telemetry["build_order_synced"] = True
        return chosen

    ground_dist, air_dist = _compute_ground_rush_distance(ai)
    ground_dist_centered = float(np.clip((ground_dist - 140.0) / 60.0, -1.0, 1.0))
    air_shortcut_adv = float(np.clip(1.0 - (air_dist / max(ground_dist, 1.0)), 0.0, 0.5))
    ramp_width = min(len(getattr(ai.main_base_ramp, "upper", [])) / 6.0, 1.0)
    try:
        nat_dist = float(ai.start_location.distance_to(ai.mediator.get_own_nat))
    except Exception:
        nat_dist = 30.0
    nat_dist_norm = min(nat_dist / 45.0, 1.0)

    if ai.enemy_race == Race.Random:
        opp_is_t = 1.0 / 3.0
        opp_is_p = 1.0 / 3.0
        opp_is_z = 1.0 / 3.0
    else:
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

    choices = build_cfg.get("BuildChoices", {})
    candidates = choices.get(ai.enemy_race.name, {}).get("Cycle", [])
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

    synced = True
    if best_opening != ai.build_order_runner.chosen_opening:
        if best_opening in builds_dict:
            ai.build_order_runner.switch_opening(best_opening, remove_completed=False)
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
    target_sample: Optional[Unit] = None,
    num_targets: int = 1,
) -> float:
    """Armor-, Stim-, bonus-damage-, and Glaive-bounce-aware effective DPS."""
    if unit.type_id == UnitTypeId.VOIDRAY:
        base = VOID_RAY_EST_DPS
        if unit.has_buff(BuffId.VOIDRAYSWARMDAMAGEBOOST) and target_sample and target_sample.is_armored:
            base = 28.0
        return base

    if unit.type_id == UnitTypeId.MUTALISK:
        # LotV Glaive Wurm: 9 -> 3 -> 1 minus target armor per bounce, 1.09s cooldown
        target_armor = float(getattr(target_sample, "armor", 0.0) or 0.0) if target_sample else 0.0
        upg = float(getattr(unit, "attack_upgrade_level", 0) or 0)
        b1 = max(0.5, (9.0 + upg) - target_armor)
        b2 = max(0.5, (3.0 + upg / 3.0) - target_armor) if num_targets >= 2 else 0.0
        b3 = max(0.5, (1.0 + upg / 9.0) - target_armor) if num_targets >= 3 else 0.0
        return (b1 + b2 + b3) / 1.09

    # Use python-sc2's armor/bonus-aware damage calculation against a sample target when available
    if target_sample is not None:
        try:
            dps = float(unit.calculate_dps_vs_target(target_sample))
            if dps > 0.0:
                if unit.has_buff(BuffId.STIMPACK) or unit.has_buff(BuffId.STIMPACKMARAUDER):
                    dps *= 1.5
                return dps
        except Exception:
            pass

    if against_air:
        if unit.air_dps > 0:
            dps = float(unit.air_dps)
            if unit.has_buff(BuffId.STIMPACK):
                dps *= 1.5
            return dps
        if unit.type_id == UnitTypeId.BUNKER:
            return 28.0
        if unit.type_id in ANTI_AIR_STATIC_DEFENSE:
            return 20.0
        return 0.0

    if unit.ground_dps > 0:
        dps = float(unit.ground_dps)
        if unit.has_buff(BuffId.STIMPACK) or unit.has_buff(BuffId.STIMPACKMARAUDER):
            dps *= 1.5
        return dps
    if unit.type_id == UnitTypeId.BUNKER:
        return 28.0
    if unit.type_id in GROUND_STATIC_DEFENSE:
        return 20.0
    return 0.0


def _unit_effective_range(unit: Unit, against_air: bool) -> float:
    if unit.type_id == UnitTypeId.VOIDRAY:
        return VOID_RAY_EST_RANGE
    return float(unit.air_range if against_air else unit.ground_range)


def _safe_supply_cost(ai: "AresBot", unit: Unit) -> float:
    try:
        return float(ai.calculate_supply_cost(unit.type_id))
    except Exception:
        return 1.0


def _estimate_enemy_combat_supply(ai: "AresBot") -> float:
    total = 0.0
    for u in ai.enemy_units:
        if u.type_id in WORKER_TYPES or u.is_structure:
            continue
        try:
            total += float(ai.calculate_supply_cost(u.type_id))
        except Exception:
            total += 1.0
    return total


def _estimate_upgrade_advantage(squad_list: list[Unit], enemy_list: list[Unit]) -> float:
    if not squad_list or not enemy_list:
        return 0.0
    my_upg = sum(
        (getattr(u, "attack_upgrade_level", 0) or 0)
        + (getattr(u, "armor_upgrade_level", 0) or 0)
        + (getattr(u, "shield_upgrade_level", 0) or 0)
        for u in squad_list
    ) / len(squad_list)
    enemy_combat = [u for u in enemy_list if not u.is_structure and u.type_id not in WORKER_TYPES]
    if not enemy_combat:
        return float(my_upg)
    en_upg = sum(
        (getattr(u, "attack_upgrade_level", 0) or 0)
        + (getattr(u, "armor_upgrade_level", 0) or 0)
        + (getattr(u, "shield_upgrade_level", 0) or 0)
        for u in enemy_combat
    ) / len(enemy_combat)
    return float(my_upg - en_upg)


def _query_combat_sim(
    ai: "AresBot", squad_list: list[Unit], enemy_list: list[Unit]
) -> float:
    """Queries Ares's Rust `sc2_helper` combat simulator and maps to [-1.0, +1.0]."""
    enemy_combat = [u for u in enemy_list if u.type_id not in WORKER_TYPES]
    if not squad_list or not enemy_combat:
        return 0.5
    try:
        own_u = Units(squad_list, ai)
        en_u = Units(enemy_combat, ai)
        res = ai.mediator.can_win_fight(
            own_units=own_u, enemy_units=en_u, timing_adjust=True
        )
        telemetry = ensure_iwsp_telemetry(ai)
        telemetry["sim_calls"] += 1
        return float(ENGAGEMENT_RESULT_SCORE.get(res, 0.0))
    except Exception:
        return 0.0


def iwsp_should_engage(
    ai: "AresBot",
    squad_units: Units | list[Unit],
    nearby_enemies: Units | list[Unit],
    currently_engaging: bool = False,
) -> bool:
    """Computes armor/Stim/Medivac-aware DPS + Rust combat sim + upgrade features."""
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

    enemy_combat = [u for u in enemy_list if u.type_id not in WORKER_TYPES]
    enemy_sample = enemy_combat[0] if enemy_combat else enemy_list[0]
    ally_sample = squad_list[0]

    ally_dps = sum(
        _unit_effective_dps(
            u,
            against_air=enemy_is_air,
            target_sample=enemy_sample,
            num_targets=len(enemy_list),
        )
        for u in squad_list
    )
    enemy_dps = sum(
        _unit_effective_dps(
            u,
            against_air=ally_is_air,
            target_sample=ally_sample,
            num_targets=len(squad_list),
        )
        for u in enemy_list
    )

    # Medivac heal sustain (~12.6 HP/s) offsets incoming DPS & boosts effective HP
    enemy_medivacs = sum(1 for u in enemy_list if u.type_id == UnitTypeId.MEDIVAC)
    ally_medivacs = sum(1 for u in squad_list if u.type_id == UnitTypeId.MEDIVAC)
    ally_dps = max(0.0, ally_dps - enemy_medivacs * 12.6)
    enemy_dps = max(0.0, enemy_dps - ally_medivacs * 12.6)

    ally_hp = sum(u.health + u.shield for u in squad_list) + ally_medivacs * 120.0
    enemy_hp = sum(u.health + u.shield for u in enemy_list) + enemy_medivacs * 120.0

    # Nearby powered Shield Battery sustain for Protoss squads
    if ai.race == Race.Protoss and squad_list:
        ref_pos = squad_list[0].position
        near_bats = sum(
            1
            for s in ai.structures
            if s.type_id == UnitTypeId.SHIELDBATTERY
            and s.is_ready
            and s.is_powered
            and s.energy >= 20
            and s.distance_to(ref_pos) <= 9.0
        )
        ally_hp += near_bats * 220.0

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

    cloaked_safe = sum(
        1
        for u in squad_list
        if u.is_cloaked and not ai.mediator.get_is_detected(unit=u)
    )
    cloaked_safe_frac = cloaked_safe / len(squad_list)

    # Local threat-matched supply difference (avoids penalizing flying squads
    # for ground-only enemies sitting across the map)
    ally_local_supply = sum(
        0.25 if u.type_id in WORKER_TYPES else _safe_supply_cost(ai, u)
        for u in squad_list
    )
    enemy_threat_supply = 0.0
    for u in enemy_list:
        can_hit_squad = (
            (u.can_attack_air or u.type_id in ANTI_AIR_STATIC_DEFENSE)
            if ally_is_air
            else (u.can_attack_ground or u.type_id in GROUND_STATIC_DEFENSE)
        )
        if can_hit_squad:
            if u.is_structure:
                enemy_threat_supply += 3.0
            elif u.type_id in WORKER_TYPES:
                enemy_threat_supply += 0.25
            else:
                enemy_threat_supply += _safe_supply_cost(ai, u)
    supply_diff = float(ally_local_supply - enemy_threat_supply)
    sim_adv = _query_combat_sim(ai, squad_list, enemy_list)
    # Ares's Rust combat sim is overly conservative for hit-and-run Mutalisks
    # (which already use `iwsp_should_engage` as their fallback gate). Let the
    # sim confirm favorable fights without vetoing Mutalisk skirmishes.
    muta_frac = sum(1 for u in squad_list if u.type_id == UnitTypeId.MUTALISK) / len(
        squad_list
    )
    if muta_frac >= 0.5 and sim_adv < 0.0:
        sim_adv = 0.0
    upg_adv = _estimate_upgrade_advantage(squad_list, enemy_list)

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
        combat_sim_advantage=sim_adv,
        upgrade_advantage=upg_adv,
    )
    if decision:
        telemetry["engage_commits"] += 1
    return decision


def iwsp_pick_target(
    ai: "AresBot", attacker: Unit, targets: Units | list[Unit]
) -> Optional[Unit]:
    """Focus-fire + upgrade/tech structure denial + expanding townhall denial."""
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
        is_tech_upg = bool(
            t.type_id in KEY_TECH_UPGRADE_STRUCTURES
            or (t.type_id == UnitTypeId.PYLON and t.is_ready)
        )
        is_researching = bool(is_tech_upg and getattr(t, "is_active", False))
        is_expanding_th = bool(
            t.type_id in TOWNHALL_STRUCTURES and t.build_progress < 0.99
        )
        return ai.iwsp.score_target(
            is_worker=(t.type_id in WORKER_TYPES),
            is_static_def=is_static,
            hp_fraction=ehp / max_ehp,
            distance=attacker.distance_to(t),
            is_detector=is_det,
            can_attack_attacker=can_hit_me,
            overkill_waste=overkill,
            is_current_target=(current_order_target == t.tag),
            attacker_cloaked_safe=attacker_cloaked_safe,
            is_key_tech_or_upgrade=is_tech_upg,
            is_actively_researching=is_researching,
            is_expanding_townhall=is_expanding_th,
        )

    best = max(targets, key=_score)
    if best.type_id in KEY_TECH_UPGRADE_STRUCTURES:
        telemetry["tech_denial_picks"] += 1
    elif best.type_id in TOWNHALL_STRUCTURES and best.build_progress < 0.99:
        telemetry["expand_denial_picks"] += 1
    return best


def iwsp_shoot_in_range(
    ai: "AresBot",
    unit: Unit,
    targets: Units | list[Unit],
    extra_range: float = 0.0,
) -> Optional[AttackTarget]:
    if not targets:
        return None
    valid = [
        t
        for t in targets
        if not t.is_memory and (not t.is_cloaked or t.is_revealed)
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
    if not hasattr(ai, "iwsp"):
        return 0.35
    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["retreat_threshold_calls"] += 1

    enemy_list = [
        u for u in (nearby_enemies or ()) if u.distance_to(unit) <= 14.0
    ]
    threats = sum(
        _unit_effective_dps(u, against_air=unit.is_flying, target_sample=unit)
        for u in enemy_list
    )
    own_dps = max(_unit_effective_dps(unit, against_air=False), 8.0)
    threat_ratio = min(threats / (own_dps * 3.0), 1.5)
    return ai.iwsp.compute_retreat_hp_threshold(
        local_threat_ratio=threat_ratio,
        has_heal_or_shield=has_heal_or_shield,
        is_air_harasser=is_air_harasser,
    )


def iwsp_aggression_supply_target(ai: "AresBot", base_supply: float) -> float:
    if not hasattr(ai, "iwsp"):
        return base_supply
    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["pivot_calls"] += 1

    enemy_expanded = bool(getattr(ai.mediator, "get_enemy_expanded", False))
    scale = ai.iwsp.compute_aggression_supply_scale(
        enemy_has_expanded=enemy_expanded,
        time_seconds=ai.time,
    )
    return max(2.0, base_supply * scale)


def analyze_enemy_composition(ai: "AresBot") -> EnemyCompState:
    """Aggregates live + remembered enemy units & structures into strategic signals."""
    state = EnemyCompState()

    seen_units: dict[int, Unit] = {}
    for u in ai.enemy_units:
        seen_units[u.tag] = u
    try:
        for units_list in ai.mediator.get_enemy_army_dict.values():
            for u in units_list:
                seen_units.setdefault(u.tag, u)
    except Exception:
        pass

    air_sup = 0.0
    tot_sup = 0.0
    arm_sup = 0.0
    light_sup = 0.0
    for u in seen_units.values():
        if u.type_id in WORKER_TYPES or u.is_structure:
            continue
        if u.type_id in {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.OBSERVER,
            UnitTypeId.WARPPRISM,
        }:
            continue
        try:
            sup = float(ai.calculate_supply_cost(u.type_id))
        except Exception:
            sup = 1.0
        tot_sup += sup
        if u.type_id in COMBAT_AIR_UNITS or (u.is_flying and u.can_attack):
            air_sup += sup
        if u.is_armored:
            arm_sup += sup
        if u.is_light:
            light_sup += sup
        if u.type_id in CLOAK_OR_BURROW_THREATS:
            state.cloak_threat_spotted = True

    seen_structs: dict[int, Unit] = {}
    for s in ai.enemy_structures:
        seen_structs[s.tag] = s
    try:
        for s_list in ai.mediator.get_enemy_structures_dict.values():
            for s in s_list:
                seen_structs.setdefault(s.tag, s)
    except Exception:
        pass

    base_count = 0
    for s in seen_structs.values():
        if s.type_id in AIR_TECH_STRUCTURES:
            state.air_tech_spotted = True
        if s.type_id in CLOAK_OR_BURROW_THREATS:
            state.cloak_threat_spotted = True
        if s.type_id in TOWNHALL_STRUCTURES:
            base_count += 1
            if s.build_progress < 0.99 and state.expanding_townhall_pos is None:
                state.expanding_townhall_pos = s.position

    state.combat_air_supply = air_sup
    state.total_combat_supply = tot_sup
    state.air_supply_frac = air_sup / max(tot_sup, 1.0) if tot_sup > 0 else 0.0
    state.armored_frac = arm_sup / max(tot_sup, 1.0) if tot_sup > 0 else 0.0
    state.light_swarm_frac = light_sup / max(tot_sup, 1.0) if tot_sup > 0 else 0.0
    state.enemy_bases = max(1, base_count)
    return state


def adapt_army_composition(
    ai: "AresBot",
    army_comp: dict[UnitTypeId, dict[str, float | int]],
    enemy_state: EnemyCompState,
) -> dict[UnitTypeId, dict[str, float | int]]:
    """Dynamically blends anti-air units into `army_comp` whenever enemy air is detected."""
    if not army_comp or not hasattr(ai, "iwsp"):
        return army_comp

    desired_aa = ai.iwsp.compute_anti_air_fraction(
        enemy_air_supply_frac=enemy_state.air_supply_frac,
        enemy_air_tech_spotted=enemy_state.air_tech_spotted,
        time_seconds=ai.time,
    )
    if desired_aa <= 0.05:
        return army_comp

    # Measure how much of the current composition already shoots air
    total_prop = sum(float(cfg.get("proportion", 0.0)) for cfg in army_comp.values())
    if total_prop <= 0.0:
        return army_comp
    current_aa_prop = sum(
        float(cfg.get("proportion", 0.0))
        for utype, cfg in army_comp.items()
        if utype not in GROUND_ONLY_UNIT_TYPES
    ) / total_prop
    if current_aa_prop >= desired_aa:
        return army_comp

    # Pick race-appropriate anti-air units we can actually produce (or tech toward)
    aa_units: list[UnitTypeId] = []
    if ai.race == Race.Protoss:
        if ai.structures(UnitTypeId.STARGATE).ready:
            # Deimos & negativeZero lesson: use Phoenixes vs light air (Mutas/Banshees/Oracles/Medivacs),
            # and Tempests/VoidRays vs armored capital air (BCs/Carriers/Tempests/Corruptors).
            if enemy_state.armored_frac >= 0.35:
                aa_units.append(
                    UnitTypeId.TEMPEST
                    if ai.structures(UnitTypeId.FLEETBEACON).ready
                    else UnitTypeId.VOIDRAY
                )
            else:
                aa_units.append(UnitTypeId.PHOENIX)
        if ai.structures(UnitTypeId.CYBERNETICSCORE).ready:
            aa_units.append(UnitTypeId.STALKER)
        if not aa_units:
            return army_comp
    elif ai.race == Race.Terran:
        if ai.structures(UnitTypeId.STARPORT).ready:
            aa_units.append(UnitTypeId.VIKINGFIGHTER)
        if ai.structures(UnitTypeId.FACTORY).ready and ai.structures(UnitTypeId.FACTORYTECHLAB).ready:
            aa_units.append(UnitTypeId.CYCLONE)
        if ai.structures(UnitTypeId.BARRACKS).ready:
            aa_units.append(UnitTypeId.MARINE)
        if not aa_units:
            return army_comp
    elif ai.race == Race.Zerg:
        if ai.structures(UnitTypeId.SPIRE).ready or ai.structures(UnitTypeId.GREATERSPIRE).ready:
            aa_units.append(UnitTypeId.CORRUPTOR if enemy_state.armored_frac >= 0.35 else UnitTypeId.MUTALISK)
        if ai.structures(UnitTypeId.HYDRALISKDEN).ready:
            aa_units.append(UnitTypeId.HYDRALISK)
        if not aa_units:
            return army_comp
    else:
        return army_comp

    telemetry = ensure_iwsp_telemetry(ai)
    telemetry["aa_adapt_calls"] += 1

    # Rescale existing ground-only entries down and inject anti-air proportions
    scale_existing = max(0.15, 1.0 - desired_aa)
    adapted: dict[UnitTypeId, dict[str, float | int]] = {}
    for utype, cfg in army_comp.items():
        new_cfg = dict(cfg)
        new_cfg["proportion"] = round(float(cfg.get("proportion", 0.0)) * scale_existing, 3)
        adapted[utype] = new_cfg

    per_aa = round(desired_aa / len(aa_units), 3)
    for idx, aa_u in enumerate(aa_units):
        if aa_u in adapted:
            adapted[aa_u]["proportion"] = round(float(adapted[aa_u]["proportion"]) + per_aa, 3)
            adapted[aa_u]["priority"] = 0
        else:
            adapted[aa_u] = {"proportion": per_aa, "priority": idx}
    return adapted
