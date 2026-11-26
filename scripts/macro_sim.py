"""
scripts/macro_sim.py
Fast 3-race (Protoss, Terran, Zerg) discrete-event SC2 early-game macro simulator
(0:00 -> 5:00) with dynamic enemy activity scenarios, reactive scouting/defense knobs,
sim-to-real calibration support, and evolutionary/Pareto optimization.

Why this exists:
  - Simulates 2,000-5,000+ five-minute games per second on CPU (no GPU needed).
  - Instead of sterile "gold-fishing", evaluates every candidate policy across a
    weighted Stress Suite of early-game enemy pressure scenarios (passive macro,
    12-pool/proxy rush, Reaper/Adept harass, Oracle/Hellion raid, 3:50 timing,
    and 4:35 heavy all-in) with scout arrival timing & reactive cut/defend knobs.
  - Exports winning `MacroKnobs` JSON directly to `scripts/macro_verify.py` so you
    can test the top candidates in real StarCraft II matches immediately.

Examples:
  # Optimize all 3 races under dynamic enemy pressure (~5-10 seconds total)
  .venv\\Scripts\\python.exe scripts\\macro_sim.py --race all --iters 1200 --out reports\\macro_sim_results.json

  # Optimize Protoss only with a custom calibration file from `macro_verify.py --calibrate`
  .venv\\Scripts\\python.exe scripts\\macro_sim.py --race Protoss --calibration reports\\macro_calibration.json --iters 2000

  # Compare greedy (passive-only) vs robust (all-scenarios) optimal policies
  .venv\\Scripts\\python.exe scripts\\macro_sim.py --race all --iters 1500 --show-pareto
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np


# =============================================================================
# 1. CALIBRATION CONSTANTS (LotV 4.10.0 defaults; overridden via --calibration)
# =============================================================================
@dataclass
class CalibrationConfig:
    """Empirical SC2 mining & execution constants (can be fitted from real games)."""

    # Effective mineral rate per worker (minerals/sec):
    #   Workers 1..16 on an 8-patch base: ~0.92-0.98 min/s (~55-59 min/min)
    #   Workers 17..24 (3rd worker on patch): ~0.40-0.45 min/s (~24-27 min/min)
    mineral_rate_1_to_16: float = 0.93
    mineral_rate_17_to_24: float = 0.42

    # Effective gas rate per worker (vespene/sec) on a 3-worker geyser:
    #   Workers 1..2: ~0.93 gas/s; Worker 3: ~0.78 gas/s (~158 gas/min saturated)
    gas_rate_1_to_2: float = 0.93
    gas_rate_3: float = 0.78

    # Worker walk/placement overhead when taking expansions (seconds)
    travel_nat_sec: float = 6.0
    travel_third_sec: float = 11.0
    travel_fourth_sec: float = 15.0

    # Average bot reaction / game_step / placement slack (seconds)
    build_latency_sec: float = 1.0

    # Defender's advantage multiplier (ramps, concave, reinforcements, no travel time)
    defender_advantage: float = 1.18


# =============================================================================
# 2. MACRO + REACTIVE POLICY KNOBS (Shared 1-to-1 with real SC2 macro_verify.py)
# =============================================================================
@dataclass
class MacroKnobs:
    """Interpretable reactive early-game macro parameters (0:00 -> 5:00).

    Every field maps directly to concrete bot rules in `macro_verify.py` / `ares-sc2`.
    """

    race: str = "Protoss"

    # --- Expansion & worker saturation ---
    nat_at_workers: int = 19          # Worker count when natural expansion starts
    third_at_workers: int = 38        # Worker count when 3rd base starts (99 = stay 2-base)
    fourth_at_workers: int = 62       # Worker count when 4th base starts (99 = skip before 5:00)
    max_workers_per_base: int = 18    # Soft saturation cap per mineral line (16..22)
    target_total_workers: int = 66    # Hard worker ceiling by 5:00

    # --- Gas timings ---
    gas1_at_workers: int = 15         # Worker count to take 1st geyser
    gas2_at_workers: int = 23         # Worker count to take 2nd geyser
    gas3_at_workers: int = 36         # Worker count to take 3rd/4th geysers
    workers_per_gas: int = 3          # 2 or 3 workers assigned per geyser early

    # --- Production & baseline safety ---
    first_prod_at_workers: int = 15   # Gateway / Barracks / Spawning Pool worker trigger
    prod_buildings_per_base: float = 2.0  # Gateways / Barracks / Macro Hatches scaling
    baseline_army_frac: float = 0.25  # Fraction of post-worker income for baseline safety army
    army_start_sec: float = 95.0      # When baseline safety unit production begins
    supply_buffer: int = 5            # Free supply margin before building Pylon/Depot/Overlord

    # --- Race-specific macro levers ---
    # Protoss: stop chrono-boosting Probes at this timestamp (switch to army/tech)
    chrono_workers_until_sec: float = 200.0
    # Terran: worker count to morph 1st Orbital Command (16..22)
    orbital_at_workers: int = 18
    # Zerg: target Queens per Hatchery (1.0..2.5; inject + anti-air/defense)
    queens_per_hatch: float = 1.5

    # --- Dynamic Enemy Response (Scouting + Reactive Defense) ---
    scout_time_sec: float = 50.0      # Send worker scout (0 = no scout; 40-75s typical)
    react_army_frac: float = 0.72     # Shift income to army when enemy aggression is scouted
    react_delay_third: bool = True    # Delay 3rd base when enemy aggression is scouted
    react_static_def: int = 1         # Extra Batteries/Bunkers/Spines built upon threat (0..2)
    react_cut_workers_sec: float = 25.0  # Pause workers for N seconds before heavy incoming wave


# =============================================================================
# 3. DYNAMIC ENEMY ACTIVITY SCENARIOS
# =============================================================================
@dataclass
class EnemyWave:
    """A single enemy attack/harass event hitting the player's bases."""

    arrival_sec: float
    power: float            # Effective combat value needed for a clean hold (resource-equiv)
    kind: str               # "rush" | "harass" | "timing" | "allin"
    targets_air: bool = False  # Needs anti-air (Oracle / Banshee / Muta)
    lethal: bool = False    # If defense collapses badly, game ends in defeat


@dataclass
class EnemyScenario:
    """An early-game opponent archetype with scouting & dynamic attack waves."""

    name: str
    weight: float
    description: str
    # Earliest time a scout in the enemy base can identify this aggression
    # (None = passive macro, never triggers emergency threat)
    detectable_after_sec: Optional[float]
    threat_level: float     # 0.0 (passive) .. 1.0 (all-in)
    waves: list[EnemyWave] = field(default_factory=list)


DEFAULT_SCENARIOS: list[EnemyScenario] = [
    EnemyScenario(
        name="passive_macro",
        weight=0.20,
        description="Greedy macro opponent (no pressure before 5:00)",
        detectable_after_sec=None,
        threat_level=0.0,
        waves=[],
    ),
    EnemyScenario(
        name="early_rush_12pool_proxy",
        weight=0.15,
        description="12-pool / Proxy 2-Gate / Proxy Rax hitting ~1:55 + follow-up ~2:45",
        detectable_after_sec=75.0,
        threat_level=0.95,
        waves=[
            EnemyWave(arrival_sec=115.0, power=185.0, kind="rush", lethal=True),
            EnemyWave(arrival_sec=165.0, power=230.0, kind="rush", lethal=True),
        ],
    ),
    EnemyScenario(
        name="early_harass_reaper_adept",
        weight=0.25,
        description="Reaper / 2-Adept / 6-Ling harass at ~2:30 + follow-up poke at ~3:25",
        detectable_after_sec=105.0,
        threat_level=0.45,
        waves=[
            EnemyWave(arrival_sec=150.0, power=160.0, kind="harass", lethal=False),
            EnemyWave(arrival_sec=205.0, power=245.0, kind="harass", lethal=False),
        ],
    ),
    EnemyScenario(
        name="air_or_fast_raid_330",
        weight=0.15,
        description="Stargate Oracle / Hellion runby / Banshee pressure at ~3:30",
        detectable_after_sec=145.0,
        threat_level=0.60,
        waves=[
            EnemyWave(
                arrival_sec=210.0,
                power=355.0,
                kind="harass",
                targets_air=True,
                lethal=False,
            ),
        ],
    ),
    EnemyScenario(
        name="two_base_timing_350",
        weight=0.15,
        description="Sharp 3:50 pressure timing (punishes unguarded 3rd base)",
        detectable_after_sec=165.0,
        threat_level=0.70,
        waves=[
            EnemyWave(arrival_sec=230.0, power=510.0, kind="timing", lethal=False),
        ],
    ),
    EnemyScenario(
        name="heavy_allin_435",
        weight=0.10,
        description="4:35 all-in (Roach-Ravager / 3-Rax Stim / Proxy Robo Immortal)",
        detectable_after_sec=180.0,
        threat_level=1.0,
        waves=[
            EnemyWave(arrival_sec=275.0, power=940.0, kind="allin", lethal=True),
        ],
    ),
]


# =============================================================================
# 4. SIMULATION RESULT STRUCTURES
# =============================================================================
@dataclass
class Checkpoint:
    time_sec: int
    workers: int
    bases: int
    minerals_mined: float
    gas_mined: float
    minerals_bank: float
    gas_bank: float
    army_value: float
    static_def: int
    supply_used: int
    supply_cap: int
    supply_blocked_sec: float


@dataclass
class ScenarioResult:
    scenario: str
    survived: bool
    workers_end: int
    bases_end: int
    minerals_mined: float
    gas_mined: float
    army_value_end: float
    static_def_end: int
    workers_lost: int
    army_lost_value: float
    supply_blocked_sec: float
    min_hold_ratio: float
    score: float
    checkpoints: list[Checkpoint] = field(default_factory=list)


# =============================================================================
# 5. DISCRETE-EVENT 3-RACE SIMULATOR (dt = 1.0s, 0 -> 300s)
# =============================================================================
@dataclass
class _BaseState:
    ready: bool = False
    remaining_sec: float = 0.0
    worker_train_rem: float = 0.0   # P/T active worker training timer
    chrono_rem: float = 0.0         # Protoss Chrono Boost remaining
    energy: float = 50.0            # Protoss Nexus / Terran Orbital energy
    is_orbital: bool = False        # Terran Orbital Command
    orbital_morph_rem: float = 0.0  # Terran CC -> OC morph timer (pauses SCVs)
    larva: int = 3                  # Zerg larva count (0..19)
    larva_timer: float = 11.0       # Zerg natural larva spawn countdown
    inject_rem: float = 0.0         # Zerg Queen inject timer


@dataclass
class _PendingItem:
    kind: str
    remaining_sec: float
    meta: dict[str, Any] = field(default_factory=dict)


def _compute_mining_income(
    workers_mining: int,
    ready_bases: int,
    ready_geysers: int,
    workers_per_gas: int,
    mules_active: int,
    cal: CalibrationConfig,
    disruption_mult: float,
) -> tuple[float, float, int, int]:
    """Computes per-second mineral and gas income with LotV saturation curves."""
    if workers_mining <= 0 or ready_bases <= 0:
        min_inc = mules_active * (225.0 / 64.0) * disruption_mult
        return min_inc, 0.0, 0, 0

    gas_cap = ready_geysers * max(0, min(3, workers_per_gas))
    # Keep at least 6 workers on minerals before pulling into gas
    gas_workers = min(gas_cap, max(0, workers_mining - 6))
    min_workers = max(0, workers_mining - gas_workers)

    # Distribute mineral workers evenly across ready bases
    base_min_inc = 0.0
    per_base_base = min_workers // ready_bases
    rem = min_workers % ready_bases
    for i in range(ready_bases):
        w = per_base_base + (1 if i < rem else 0)
        w_opt = min(w, 16)
        w_over = max(0, min(w - 16, 8))
        base_min_inc += (
            w_opt * cal.mineral_rate_1_to_16 + w_over * cal.mineral_rate_17_to_24
        )

    # Distribute gas workers evenly across ready geysers
    gas_inc = 0.0
    if ready_geysers > 0 and gas_workers > 0:
        per_g = gas_workers // ready_geysers
        g_rem = gas_workers % ready_geysers
        for i in range(ready_geysers):
            gw = per_g + (1 if i < g_rem else 0)
            g_opt = min(gw, 2)
            g_third = max(0, min(gw - 2, 1))
            gas_inc += g_opt * cal.gas_rate_1_to_2 + g_third * cal.gas_rate_3

    # MULEs mine 225 minerals over 64s (~3.515 min/s), unaffected by mineral cap
    mule_inc = mules_active * (225.0 / 64.0)

    return (
        (base_min_inc + mule_inc) * disruption_mult,
        gas_inc * disruption_mult,
        min_workers,
        gas_workers,
    )


def simulate_scenario(
    knobs: MacroKnobs,
    scenario: EnemyScenario,
    cal: CalibrationConfig,
    horizon_sec: int = 300,
    timing_jitter_sec: float = 0.0,
    rng: Optional[random.Random] = None,
) -> ScenarioResult:
    """Simulates 0:00 -> `horizon_sec` for one race + one dynamic enemy scenario."""
    race = knobs.race
    dt = 1.0

    # --- Initial LotV game state ---
    minerals = 50.0
    gas = 0.0
    minerals_mined = 50.0
    gas_mined = 0.0
    workers = 12
    workers_lost = 0

    if race == "Zerg":
        bases = [_BaseState(ready=True, larva=3, larva_timer=11.0)]
        supply_cap = 14
        overlords_pending = 0
    elif race == "Protoss":
        bases = [_BaseState(ready=True, energy=50.0)]
        supply_cap = 15
        overlords_pending = 0
    else:  # Terran
        bases = [_BaseState(ready=True, energy=0.0)]
        supply_cap = 15
        overlords_pending = 0

    ready_geysers = 0
    pending: list[_PendingItem] = []

    prod_ready = 0        # Gateways / Barracks / (Zerg uses Pool + Hatcheries)
    has_pool = False      # Zerg Spawning Pool
    has_cyber = False     # Protoss Cyber Core
    has_tech_aa = False   # Anti-air / tech readiness (Cyber/Stalker, Rax/Marine, Queen/Spore)
    queens = 0
    queen_energies: list[float] = []
    static_def = 0        # Shield Batteries / Bunkers / Spine+Spore Crawlers
    mules: list[float] = []  # Remaining duration of active Terran MULEs

    # Army state (abstracted in mineral+gas value, with supply ~ value/65)
    army_value = 0.0
    army_supply = 0.0
    army_lost_value = 0.0
    prod_queue_timers: list[float] = []  # Active unit build timers per production slot

    # Scouting & dynamic threat state
    scout_active_rem = 0.0
    scout_sent = False
    scout_arrived_time: Optional[float] = None
    threat_detected = False
    threat_level = 0.0
    disruption_rem = 0.0      # Worker mining disruption during/after enemy poke
    scv_busy_timers: list[float] = []  # Terran SCVs currently constructing buildings
    worker_travel_timers: list[float] = []  # Workers walking to build expansions

    # Prepare scenario waves (with optional Monte Carlo timing jitter)
    waves: list[EnemyWave] = []
    for w in scenario.waves:
        jit = 0.0
        if timing_jitter_sec > 0.0 and rng is not None:
            jit = rng.uniform(-timing_jitter_sec, timing_jitter_sec)
        waves.append(
            EnemyWave(
                arrival_sec=max(85.0, w.arrival_sec + jit),
                power=w.power,
                kind=w.kind,
                targets_air=w.targets_air,
                lethal=w.lethal,
            )
        )
    waves.sort(key=lambda x: x.arrival_sec)
    wave_idx = 0

    survived = True
    min_hold_ratio = 2.0
    supply_blocked_sec = 0.0
    checkpoints: list[Checkpoint] = []
    checkpoint_times = {60, 120, 180, 240, horizon_sec}

    def pending_count(kind: str) -> int:
        return sum(1 for item in pending if item.kind == kind)

    def current_supply_used() -> float:
        w_in_prod = (
            sum(1 for b in bases if b.ready and b.worker_train_rem > 0.0)
            + pending_count("drone")
        )
        q_in_prod = pending_count("queen")
        u_in_prod = len(prod_queue_timers) * (1.0 if race != "Protoss" else 2.0)
        return (
            workers
            + w_in_prod
            + (queens + q_in_prod) * 2.0
            + army_supply
            + u_in_prod
        )

    def next_wave_eta(now: float) -> Optional[float]:
        if wave_idx < len(waves):
            return waves[wave_idx].arrival_sec - now
        return None

    # --- Main simulation loop (1-second steps) ---
    for t_int in range(1, horizon_sec + 1):
        t = float(t_int)

        # 1. Scout departure & enemy-activity detection
        if (
            not scout_sent
            and knobs.scout_time_sec > 0.0
            and t >= knobs.scout_time_sec
        ):
            scout_sent = True
            scout_active_rem = 45.0  # Worker scouts enemy base for ~45s
            scout_arrived_time = t + 28.0  # ~28s cross-map travel

        if scout_active_rem > 0.0:
            scout_active_rem = max(0.0, scout_active_rem - dt)

        # Detect enemy aggression either via worker scout OR natural follow-up scout (~2:45).
        # Threat clears once all incoming waves have been deflected so the player resumes droning/macro!
        if wave_idx >= len(waves):
            threat_detected = False
            threat_level = 0.0
        elif not threat_detected and scenario.detectable_after_sec is not None:
            early_scout_sees = (
                scout_arrived_time is not None
                and t >= max(scout_arrived_time, scenario.detectable_after_sec)
            )
            # Even without an early worker scout, you notice an incoming attack ~15s
            # before it hits (watchtower / overlord / ramp vision)
            late_vision_sees = t >= waves[wave_idx].arrival_sec - 15.0
            if early_scout_sees or late_vision_sees:
                threat_detected = True
                threat_level = scenario.threat_level

        # 2. Advance timers: pending structures/units, bases, energy, MULEs, Queens
        still_pending: list[_PendingItem] = []
        for item in pending:
            item.remaining_sec -= dt
            if item.remaining_sec <= 0.0:
                if item.kind == "base":
                    if race == "Zerg":
                        bases.append(_BaseState(ready=True, larva=1, larva_timer=11.0))
                        supply_cap = min(200, supply_cap + 6)
                    elif race == "Protoss":
                        bases.append(_BaseState(ready=True, energy=50.0))
                        supply_cap = min(200, supply_cap + 15)
                    else:
                        bases.append(_BaseState(ready=True, energy=0.0))
                        supply_cap = min(200, supply_cap + 15)
                elif item.kind == "supply":
                    supply_cap = min(200, supply_cap + 8)
                elif item.kind == "geyser":
                    ready_geysers += 1
                elif item.kind == "prod":
                    prod_ready += 1
                    if race == "Terran":
                        has_tech_aa = True
                elif item.kind == "pool":
                    has_pool = True
                elif item.kind == "cyber":
                    has_cyber = True
                    has_tech_aa = True
                elif item.kind == "static_def":
                    static_def += 1
                elif item.kind == "drone":
                    workers += 1
                elif item.kind == "queen":
                    queens += 1
                    queen_energies.append(25.0)
                    has_tech_aa = True
            else:
                still_pending.append(item)
        pending = still_pending

        # Advance active Terran SCV construction & expansion walk timers
        scv_busy_timers = [x - dt for x in scv_busy_timers if x - dt > 0.0]
        worker_travel_timers = [x - dt for x in worker_travel_timers if x - dt > 0.0]
        mules = [x - dt for x in mules if x - dt > 0.0]

        # Advance active army production timers
        new_prod_timers: list[float] = []
        for rem_u in prod_queue_timers:
            rem_u -= dt
            if rem_u <= 0.0:
                if race == "Protoss":
                    # Gateway Stalker/Adept/Zealot average (~135 res, 2 supply)
                    army_value += 140.0 if has_cyber else 100.0
                    army_supply += 2.0
                elif race == "Terran":
                    # Marine / Marauder average (~65 res per unit cycle)
                    army_value += 65.0
                    army_supply += 1.0
                else:
                    # Zergling pair / Roach blend
                    if ready_geysers > 0 and t >= 150.0:
                        army_value += 90.0
                        army_supply += 1.5
                    else:
                        army_value += 50.0
                        army_supply += 1.0
            else:
                new_prod_timers.append(rem_u)
        prod_queue_timers = new_prod_timers

        # Per-base mechanics (energy, chrono, MULE, larva, injects, P/T worker training)
        for b in bases:
            if not b.ready:
                continue
            if race == "Protoss":
                b.energy = min(200.0, b.energy + 0.7875 * dt)
                if b.chrono_rem > 0.0:
                    b.chrono_rem = max(0.0, b.chrono_rem - dt)
                if b.worker_train_rem > 0.0:
                    speed = 1.5 if b.chrono_rem > 0.0 else 1.0
                    b.worker_train_rem -= speed * dt
                    if b.worker_train_rem <= 0.0:
                        b.worker_train_rem = 0.0
                        workers += 1
            elif race == "Terran":
                if b.orbital_morph_rem > 0.0:
                    b.orbital_morph_rem -= dt
                    if b.orbital_morph_rem <= 0.0:
                        b.orbital_morph_rem = 0.0
                        b.is_orbital = True
                        b.energy = 50.0
                else:
                    if b.is_orbital:
                        b.energy = min(200.0, b.energy + 0.5625 * dt)
                        if b.energy >= 50.0:
                            b.energy -= 50.0
                            mules.append(64.0)
                    if b.worker_train_rem > 0.0:
                        b.worker_train_rem -= dt
                        if b.worker_train_rem <= 0.0:
                            b.worker_train_rem = 0.0
                            workers += 1
            else:  # Zerg
                if b.larva < 3:
                    b.larva_timer -= dt
                    if b.larva_timer <= 0.0:
                        b.larva += 1
                        b.larva_timer = 11.0
                if b.inject_rem > 0.0:
                    b.inject_rem -= dt
                    if b.inject_rem <= 0.0:
                        b.inject_rem = 0.0
                        b.larva = min(19, b.larva + 3)

        # Zerg Queen energy & automated injects
        if race == "Zerg" and queens > 0:
            for qi in range(len(queen_energies)):
                queen_energies[qi] = min(200.0, queen_energies[qi] + 0.5625 * dt)
                if queen_energies[qi] >= 25.0:
                    # Find a ready hatchery without an active inject
                    for b in bases:
                        if b.ready and b.inject_rem <= 0.0:
                            queen_energies[qi] -= 25.0
                            b.inject_rem = 29.0
                            break

        # 3. Mining income for this second
        busy_workers = (
            len(scv_busy_timers)
            + len(worker_travel_timers)
            + (1 if scout_active_rem > 0.0 else 0)
        )
        mining_workers = max(0, workers - busy_workers)
        disruption_mult = 0.55 if disruption_rem > 0.0 else 1.0
        if disruption_rem > 0.0:
            disruption_rem = max(0.0, disruption_rem - dt)

        ready_base_count = sum(1 for b in bases if b.ready)
        d_min, d_gas, _, _ = _compute_mining_income(
            workers_mining=mining_workers,
            ready_bases=ready_base_count,
            ready_geysers=ready_geysers,
            workers_per_gas=knobs.workers_per_gas,
            mules_active=len(mules),
            cal=cal,
            disruption_mult=disruption_mult,
        )
        minerals += d_min * dt
        gas += d_gas * dt
        minerals_mined += d_min * dt
        gas_mined += d_gas * dt

        # 4. Resolve any Enemy Attack Wave arriving at this second!
        while wave_idx < len(waves) and t >= waves[wave_idx].arrival_sec:
            w = waves[wave_idx]
            wave_idx += 1

            # Static defense power (Batteries amplify army; Bunkers/Spines add raw power)
            if race == "Protoss":
                static_power = static_def * (95.0 + 0.25 * min(army_value, 400.0))
            elif race == "Terran":
                static_power = static_def * (135.0 + 0.20 * min(army_value, 350.0))
            else:
                static_power = static_def * 125.0

            queen_def_power = queens * (105.0 if w.targets_air else 80.0)
            # Air harass punishes lack of anti-air readiness
            aa_mult = 1.0
            if w.targets_air:
                if race == "Protoss" and not has_cyber and static_def == 0:
                    aa_mult = 0.25
                elif race == "Zerg" and queens == 0 and static_def == 0:
                    aa_mult = 0.20
                elif race == "Terran" and prod_ready == 0:
                    aa_mult = 0.25

            # Emergency worker pull only works against early ground rushes (< 2:30)
            worker_pull_power = 0.0
            if w.kind == "rush" and not w.targets_air:
                worker_pull_power = min(workers * 0.45, 8.0) * 14.0

            effective_defense = (
                (army_value * aa_mult + queen_def_power) * cal.defender_advantage
                + static_power
                + worker_pull_power
            )
            hold_ratio = effective_defense / max(w.power, 1.0)
            min_hold_ratio = min(min_hold_ratio, hold_ratio)

            if hold_ratio >= 1.15:
                # Clean hold: small army trade, minimal disruption
                trade = min(army_value, w.power * 0.28)
                army_value -= trade
                army_lost_value += trade
                army_supply = max(0.0, army_supply - trade / 65.0)
                disruption_rem = max(disruption_rem, 4.0)
            elif hold_ratio >= 0.78:
                # Scrappy hold: heavier trade + worker pull losses + disruption
                trade = min(army_value, w.power * 0.55)
                army_value -= trade
                army_lost_value += trade
                army_supply = max(0.0, army_supply - trade / 65.0)
                w_loss = int(round((1.15 - hold_ratio) * (10.0 if w.kind == "harass" else 7.0)))
                w_loss = max(1, min(workers - 4, w_loss))
                workers -= w_loss
                workers_lost += w_loss
                disruption_rem = max(disruption_rem, 14.0)
            else:
                # Defense broken!
                trade = min(army_value, w.power * 0.85)
                army_value -= trade
                army_lost_value += trade
                army_supply = max(0.0, army_supply - trade / 65.0)
                if w.lethal:
                    survived = False
                    workers_lost += min(workers, 10)
                    workers = max(0, workers - 10)
                    break
                else:
                    # Non-lethal harass/timing does severe economic damage
                    w_loss = int(round((0.95 - hold_ratio) * 12.0))
                    w_loss = max(3, min(max(0, workers - 4), w_loss))
                    workers -= w_loss
                    workers_lost += w_loss
                    disruption_rem = max(disruption_rem, 22.0)

        if not survived:
            break

        # 5. Macro Decision Engine (Executes `knobs` with reactive threat logic)
        total_bases = len(bases) + pending_count("base")
        total_geysers = ready_geysers + pending_count("geyser")
        total_prod = prod_ready + pending_count("prod")
        sup_used = current_supply_used()
        sup_pending = pending_count("supply") * 8
        sup_free = (supply_cap + sup_pending) - sup_used

        if sup_used >= supply_cap:
            supply_blocked_sec += dt

        # Check whether we are in an active reactive worker-cut window
        eta = next_wave_eta(t)
        in_worker_cut = (
            threat_detected
            and threat_level >= 0.55
            and eta is not None
            and 0.0 < eta <= knobs.react_cut_workers_sec
        )

        # (5a) Supply structure (Pylon / Depot / Overlord) — scale buffer with base count
        effective_sup_buf = knobs.supply_buffer + max(0, ready_base_count - 1) * (3 if race == "Zerg" else 2)
        want_supply = sup_free <= effective_sup_buf and (supply_cap + sup_pending) < 200
        if want_supply:
            if race == "Protoss" and minerals >= 100.0:
                minerals -= 100.0
                pending.append(_PendingItem("supply", 18.0 + cal.build_latency_sec))
            elif race == "Terran" and minerals >= 100.0:
                minerals -= 100.0
                pending.append(_PendingItem("supply", 21.0 + cal.build_latency_sec))
                scv_busy_timers.append(21.0)
            elif race == "Zerg" and minerals >= 100.0:
                for b in bases:
                    if b.ready and b.larva > 0:
                        b.larva -= 1
                        minerals -= 100.0
                        pending.append(_PendingItem("supply", 18.0 + cal.build_latency_sec))
                        break

        # (5b) First production / tech structure (Gateway / Barracks / Pool)
        if race == "Protoss":
            if total_prod == 0 and workers >= knobs.first_prod_at_workers and minerals >= 150.0:
                minerals -= 150.0
                pending.append(_PendingItem("prod", 46.0 + cal.build_latency_sec))
            elif (
                prod_ready >= 1
                and not has_cyber
                and pending_count("cyber") == 0
                and minerals >= 150.0
            ):
                minerals -= 150.0
                pending.append(_PendingItem("cyber", 36.0 + cal.build_latency_sec))
        elif race == "Terran":
            if total_prod == 0 and workers >= knobs.first_prod_at_workers and supply_cap >= 23 and minerals >= 150.0:
                minerals -= 150.0
                pending.append(_PendingItem("prod", 46.0 + cal.build_latency_sec))
                scv_busy_timers.append(46.0)
            # Orbital Command morph on main CC
            if prod_ready >= 1 and workers >= knobs.orbital_at_workers and minerals >= 150.0:
                for b in bases:
                    if b.ready and not b.is_orbital and b.orbital_morph_rem <= 0.0:
                        minerals -= 150.0
                        b.orbital_morph_rem = 25.0
                        break
        else:  # Zerg
            if not has_pool and pending_count("pool") == 0 and workers >= knobs.first_prod_at_workers and minerals >= 200.0:
                minerals -= 200.0
                workers = max(1, workers - 1)  # Drone morphs into Pool
                pending.append(_PendingItem("pool", 46.0 + cal.build_latency_sec))

        # (5c) Reactive static defense when enemy threat is detected
        want_static = knobs.react_static_def if (threat_detected and threat_level >= 0.40) else 0
        if (static_def + pending_count("static_def")) < want_static:
            if race == "Protoss" and has_cyber and minerals >= 100.0:
                minerals -= 100.0
                pending.append(_PendingItem("static_def", 29.0 + cal.build_latency_sec))
            elif race == "Terran" and prod_ready >= 1 and minerals >= 100.0:
                minerals -= 100.0
                pending.append(_PendingItem("static_def", 29.0 + cal.build_latency_sec))
                scv_busy_timers.append(29.0)
            elif race == "Zerg" and has_pool and minerals >= 100.0 and workers > 10:
                minerals -= 100.0
                workers -= 1
                pending.append(_PendingItem("static_def", 36.0 + cal.build_latency_sec))

        # (5d) Expansions (2nd, 3rd, 4th base)
        delay_third = threat_detected and knobs.react_delay_third and threat_level >= 0.50
        expand_cost = 300.0 if race == "Zerg" else 400.0
        want_expand = False
        travel_sec = cal.travel_nat_sec
        if total_bases == 1 and workers >= knobs.nat_at_workers:
            want_expand = True
            travel_sec = cal.travel_nat_sec
        elif total_bases == 2 and not delay_third and workers >= knobs.third_at_workers:
            want_expand = True
            travel_sec = cal.travel_third_sec
        elif total_bases == 3 and not delay_third and workers >= knobs.fourth_at_workers:
            want_expand = True
            travel_sec = cal.travel_fourth_sec

        if want_expand and minerals >= expand_cost:
            minerals -= expand_cost
            if race == "Zerg":
                workers = max(1, workers - 1)  # Drone morphs into Hatchery
            elif race == "Terran":
                scv_busy_timers.append(71.0 + travel_sec)
            else:
                worker_travel_timers.append(travel_sec * 1.5)
            pending.append(_PendingItem("base", 71.0 + travel_sec + cal.build_latency_sec))
            total_bases += 1

        # (5e) Gas buildings (Assimilator / Refinery / Extractor)
        gas_cost = 25.0 if race == "Zerg" else 75.0
        max_geysers = ready_base_count * 2
        want_geysers = 0
        if workers >= knobs.gas1_at_workers:
            want_geysers = 1
        if workers >= knobs.gas2_at_workers:
            want_geysers = 2
        if workers >= knobs.gas3_at_workers:
            want_geysers = min(max_geysers, 4)
        want_geysers = min(want_geysers, max_geysers)

        if total_geysers < want_geysers and minerals >= gas_cost:
            minerals -= gas_cost
            if race == "Zerg":
                workers = max(1, workers - 1)
            elif race == "Terran":
                scv_busy_timers.append(21.0)
            pending.append(_PendingItem("geyser", 21.0 + cal.build_latency_sec))

        # (5f) Zerg Queens (critical for injects AND early air/ground defense!)
        if race == "Zerg" and has_pool:
            target_queens = max(
                1, int(round(total_bases * knobs.queens_per_hatch))
            )
            if threat_detected and threat_level >= 0.45:
                target_queens += 1
            if (
                (queens + pending_count("queen")) < target_queens
                and minerals >= 150.0
                and sup_used + 2 <= supply_cap
                and pending_count("queen") < ready_base_count
            ):
                minerals -= 150.0
                pending.append(_PendingItem("queen", 36.0))

        # (5g) Scale production buildings (Gateways / Barracks) as economy grows
        if race in ("Protoss", "Terran") and total_prod >= 1:
            target_prod = max(
                1,
                int(round(total_bases * knobs.prod_buildings_per_base))
                + (1 if (threat_detected and threat_level >= 0.65) else 0),
            )
            if total_prod < target_prod and minerals >= 180.0 and t >= 85.0:
                minerals -= 150.0
                if race == "Terran":
                    scv_busy_timers.append(46.0)
                pending.append(_PendingItem("prod", 46.0 + cal.build_latency_sec))

        # (5h) Worker vs Army Spending Priority
        effective_army_frac = (
            knobs.react_army_frac if threat_detected else knobs.baseline_army_frac
        )
        worker_cap_now = min(
            knobs.target_total_workers,
            total_bases * knobs.max_workers_per_base + total_geysers * knobs.workers_per_gas,
        )

        # Build Army FIRST if threat detected OR post-army_start_sec with spare income
        can_make_army = (
            (race == "Protoss" and prod_ready >= 1)
            or (race == "Terran" and prod_ready >= 1)
            or (race == "Zerg" and has_pool)
        )
        army_active = can_make_army and (threat_detected or t >= knobs.army_start_sec)

        # Reserve minerals for expansion if we are close to expanding and not under lethal rush
        saving_for_expand = (
            want_expand
            and minerals < expand_cost
            and not (threat_detected and threat_level >= 0.80)
        )

        if army_active and not saving_for_expand:
            # Target cumulative army share of total mined resources
            target_army_budget = (
                (minerals_mined + gas_mined) * effective_army_frac
                - (army_value + army_lost_value + len(prod_queue_timers) * 90.0)
            )
            if threat_detected and threat_level >= 0.70:
                target_army_budget += 250.0

            if target_army_budget > 40.0:
                if race == "Protoss":
                    slots = max(1, prod_ready)
                    while (
                        len(prod_queue_timers) < slots
                        and sup_used + 2 <= supply_cap
                        and target_army_budget > 40.0
                    ):
                        if has_cyber and minerals >= 125.0 and gas >= 50.0:
                            minerals -= 125.0
                            gas -= 50.0
                            prod_queue_timers.append(25.0)
                            sup_used += 2.0
                            target_army_budget -= 175.0
                        elif minerals >= 100.0:
                            minerals -= 100.0
                            prod_queue_timers.append(27.0)
                            sup_used += 2.0
                            target_army_budget -= 100.0
                        else:
                            break
                elif race == "Terran":
                    slots = max(1, int(round(prod_ready * 1.4)))  # models Reactors
                    while (
                        len(prod_queue_timers) < slots
                        and sup_used + 1 <= supply_cap
                        and minerals >= 50.0
                        and target_army_budget > 40.0
                    ):
                        if gas >= 25.0 and minerals >= 100.0 and t >= 140.0:
                            minerals -= 100.0
                            gas -= 25.0
                            prod_queue_timers.append(21.0)
                            sup_used += 2.0
                            target_army_budget -= 125.0
                        else:
                            minerals -= 50.0
                            prod_queue_timers.append(18.0)
                            sup_used += 1.0
                            target_army_budget -= 50.0
                else:  # Zerg uses larva
                    for b in bases:
                        while (
                            b.ready
                            and b.larva > 0
                            and sup_used + 1 <= supply_cap
                            and target_army_budget > 40.0
                        ):
                            if gas >= 25.0 and minerals >= 75.0 and t >= 150.0 and sup_used + 2 <= supply_cap:
                                b.larva -= 1
                                minerals -= 75.0
                                gas -= 25.0
                                prod_queue_timers.append(19.0)
                                sup_used += 2.0
                                target_army_budget -= 100.0
                            elif minerals >= 50.0:
                                b.larva -= 1
                                minerals -= 50.0
                                prod_queue_timers.append(17.0)
                                sup_used += 1.0
                                target_army_budget -= 50.0
                            else:
                                break

        # (5i) Continuous Worker Production (unless paused by reactive worker cut)
        if not in_worker_cut and workers < worker_cap_now and not saving_for_expand:
            if race in ("Protoss", "Terran"):
                for b in bases:
                    if (
                        b.ready
                        and b.worker_train_rem <= 0.0
                        and b.orbital_morph_rem <= 0.0
                        and minerals >= 50.0
                        and sup_used + 1 <= supply_cap
                    ):
                        minerals -= 50.0
                        b.worker_train_rem = 12.0
                        sup_used += 1.0
                        # Protoss Chrono Boost on Probes until cutoff
                        if (
                            race == "Protoss"
                            and t <= knobs.chrono_workers_until_sec
                            and b.chrono_rem <= 0.0
                        ):
                            for donor in bases:
                                if donor.ready and donor.energy >= 50.0:
                                    donor.energy -= 50.0
                                    b.chrono_rem = 20.0
                                    break
            else:  # Zerg Drones from remaining larva
                for b in bases:
                    while (
                        b.ready
                        and b.larva > 0
                        and workers + pending_count("drone") < worker_cap_now
                        and minerals >= 50.0
                        and sup_used + 1 <= supply_cap
                    ):
                        b.larva -= 1
                        minerals -= 50.0
                        pending.append(_PendingItem("drone", 12.0))
                        sup_used += 1.0

        # 6. Record periodic checkpoint
        if t_int in checkpoint_times:
            checkpoints.append(
                Checkpoint(
                    time_sec=t_int,
                    workers=workers,
                    bases=ready_base_count,
                    minerals_mined=round(minerals_mined, 1),
                    gas_mined=round(gas_mined, 1),
                    minerals_bank=round(minerals, 1),
                    gas_bank=round(gas, 1),
                    army_value=round(army_value, 1),
                    static_def=static_def,
                    supply_used=int(round(current_supply_used())),
                    supply_cap=supply_cap,
                    supply_blocked_sec=round(supply_blocked_sec, 1),
                )
            )

    # Composite 5:00 strategic score:
    # Rewards total economy harvested, surviving worker count, army standing at 5:00,
    # and penalizes unspent bank / supply blocks / worker losses / death.
    if not survived:
        score = 0.0
    else:
        unspent_penalty = max(0.0, minerals - 350.0) * 0.45 + max(0.0, gas - 350.0) * 0.35
        score = (
            1.00 * minerals_mined
            + 1.25 * gas_mined
            + 42.0 * workers
            + 0.75 * army_value
            - 25.0 * supply_blocked_sec
            - 55.0 * workers_lost
            - unspent_penalty
        )
        score = max(1.0, score)

    return ScenarioResult(
        scenario=scenario.name,
        survived=survived,
        workers_end=workers,
        bases_end=sum(1 for b in bases if b.ready),
        minerals_mined=round(minerals_mined, 1),
        gas_mined=round(gas_mined, 1),
        army_value_end=round(army_value, 1),
        static_def_end=static_def,
        workers_lost=workers_lost,
        army_lost_value=round(army_lost_value, 1),
        supply_blocked_sec=round(supply_blocked_sec, 1),
        min_hold_ratio=round(min_hold_ratio, 3),
        score=round(score, 1),
        checkpoints=checkpoints,
    )


# =============================================================================
# 6. MULTI-SCENARIO EVALUATOR & EVOLUTIONARY / PARETO OPTIMIZER
# =============================================================================
def evaluate_policy(
    knobs: MacroKnobs,
    scenarios: list[EnemyScenario],
    cal: CalibrationConfig,
    jitter_trials: int = 1,
    timing_jitter_sec: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates `knobs` across the full dynamic scenario suite."""
    rng = random.Random(seed)
    per_scenario: list[dict[str, Any]] = []
    weighted_score = 0.0
    weighted_mined = 0.0
    weighted_workers = 0.0
    weighted_army = 0.0
    survival_rate = 0.0
    total_w = sum(s.weight for s in scenarios)
    worst_hold = 9.9

    for s in scenarios:
        trial_res = [
            simulate_scenario(
                knobs,
                s,
                cal,
                timing_jitter_sec=timing_jitter_sec if jitter_trials > 1 else 0.0,
                rng=rng,
            )
            for _ in range(max(1, jitter_trials))
        ]
        surv_frac = sum(1 for r in trial_res if r.survived) / len(trial_res)
        avg_score = sum(r.score for r in trial_res) / len(trial_res)
        avg_mined = sum(r.minerals_mined + r.gas_mined for r in trial_res) / len(trial_res)
        avg_workers = sum(r.workers_end for r in trial_res) / len(trial_res)
        avg_army = sum(r.army_value_end for r in trial_res) / len(trial_res)
        min_hold = min(r.min_hold_ratio for r in trial_res)

        w_norm = s.weight / max(total_w, 1e-9)
        weighted_score += w_norm * avg_score
        weighted_mined += w_norm * avg_mined
        weighted_workers += w_norm * avg_workers
        weighted_army += w_norm * avg_army
        survival_rate += w_norm * surv_frac
        worst_hold = min(worst_hold, min_hold)

        rep = trial_res[0]
        per_scenario.append(
            {
                "scenario": s.name,
                "weight": s.weight,
                "survived_rate": round(surv_frac, 3),
                "workers_end": round(avg_workers, 1),
                "bases_end": rep.bases_end,
                "resources_mined": round(avg_mined, 1),
                "army_value_end": round(avg_army, 1),
                "workers_lost": rep.workers_lost,
                "supply_blocked_sec": rep.supply_blocked_sec,
                "min_hold_ratio": round(min_hold, 3),
                "score": round(avg_score, 1),
                "checkpoints": [asdict(cp) for cp in rep.checkpoints],
            }
        )

    # Hard robustness penalty if any lethal scenario fails
    robust_objective = weighted_score * (survival_rate ** 3)
    return {
        "robust_objective": round(robust_objective, 1),
        "weighted_score": round(weighted_score, 1),
        "survival_rate": round(survival_rate, 4),
        "worst_hold_ratio": round(worst_hold, 3),
        "avg_resources_mined": round(weighted_mined, 1),
        "avg_workers_end": round(weighted_workers, 1),
        "avg_army_end": round(weighted_army, 1),
        "knobs": asdict(knobs),
        "scenarios": per_scenario,
    }


def _random_knobs(race: str, rng: random.Random) -> MacroKnobs:
    nat_w = rng.randint(15, 24)
    third_w = rng.choice([rng.randint(max(nat_w + 8, 28), 52), 99])
    fourth_w = rng.choice([rng.randint(50, 68), 99]) if third_w < 99 else 99
    gas1_w = rng.randint(13, 20)
    gas2_w = rng.randint(max(gas1_w + 2, 18), 32)
    gas3_w = rng.randint(max(gas2_w + 4, 28), 48)
    return MacroKnobs(
        race=race,
        nat_at_workers=nat_w,
        third_at_workers=third_w,
        fourth_at_workers=fourth_w,
        max_workers_per_base=rng.randint(16, 22),
        target_total_workers=rng.randint(46, 74),
        gas1_at_workers=gas1_w,
        gas2_at_workers=gas2_w,
        gas3_at_workers=gas3_w,
        workers_per_gas=rng.choice([2, 3]),
        first_prod_at_workers=rng.randint(13, 19),
        prod_buildings_per_base=round(rng.uniform(1.0, 3.0), 2),
        baseline_army_frac=round(rng.uniform(0.05, 0.42), 3),
        army_start_sec=float(rng.randint(60, 160)),
        supply_buffer=rng.randint(2, 8),
        chrono_workers_until_sec=float(rng.randint(90, 290)),
        orbital_at_workers=rng.randint(15, 22),
        queens_per_hatch=round(rng.uniform(1.0, 2.5), 2),
        scout_time_sec=float(rng.choice([0, 35, 45, 55, 65, 80])),
        react_army_frac=round(rng.uniform(0.45, 0.90), 3),
        react_delay_third=rng.choice([True, False]),
        react_static_def=rng.choice([0, 1, 2]),
        react_cut_workers_sec=float(rng.choice([0, 12, 20, 30, 40])),
    )


def _mutate_knobs(parent: MacroKnobs, rng: random.Random, scale: float = 1.0) -> MacroKnobs:
    c = copy.deepcopy(parent)
    fields_to_tweak = rng.sample(
        [
            "nat_at_workers",
            "third_at_workers",
            "fourth_at_workers",
            "max_workers_per_base",
            "target_total_workers",
            "gas1_at_workers",
            "gas2_at_workers",
            "gas3_at_workers",
            "workers_per_gas",
            "first_prod_at_workers",
            "prod_buildings_per_base",
            "baseline_army_frac",
            "army_start_sec",
            "supply_buffer",
            "chrono_workers_until_sec",
            "orbital_at_workers",
            "queens_per_hatch",
            "scout_time_sec",
            "react_army_frac",
            "react_delay_third",
            "react_static_def",
            "react_cut_workers_sec",
        ],
        k=rng.randint(1, 4),
    )
    for f in fields_to_tweak:
        if f == "nat_at_workers":
            c.nat_at_workers = int(np.clip(c.nat_at_workers + rng.randint(-2, 2), 14, 26))
        elif f == "third_at_workers":
            if c.third_at_workers >= 90 and rng.random() < 0.5:
                c.third_at_workers = rng.randint(30, 48)
            else:
                v = c.third_at_workers + rng.randint(-4, 4)
                c.third_at_workers = 99 if v > 56 else int(np.clip(v, c.nat_at_workers + 6, 56))
        elif f == "fourth_at_workers":
            if c.fourth_at_workers >= 90 and rng.random() < 0.35:
                c.fourth_at_workers = rng.randint(52, 68)
            else:
                v = c.fourth_at_workers + rng.randint(-5, 5)
                c.fourth_at_workers = 99 if v > 70 else int(np.clip(v, 48, 70))
        elif f == "max_workers_per_base":
            c.max_workers_per_base = int(np.clip(c.max_workers_per_base + rng.randint(-2, 2), 16, 22))
        elif f == "target_total_workers":
            c.target_total_workers = int(np.clip(c.target_total_workers + rng.randint(-5, 5), 40, 76))
        elif f == "gas1_at_workers":
            c.gas1_at_workers = int(np.clip(c.gas1_at_workers + rng.randint(-2, 2), 13, 22))
        elif f == "gas2_at_workers":
            c.gas2_at_workers = int(np.clip(c.gas2_at_workers + rng.randint(-3, 3), c.gas1_at_workers + 2, 36))
        elif f == "gas3_at_workers":
            c.gas3_at_workers = int(np.clip(c.gas3_at_workers + rng.randint(-4, 4), c.gas2_at_workers + 4, 54))
        elif f == "workers_per_gas":
            c.workers_per_gas = 2 if c.workers_per_gas == 3 else 3
        elif f == "first_prod_at_workers":
            c.first_prod_at_workers = int(np.clip(c.first_prod_at_workers + rng.randint(-2, 2), 12, 20))
        elif f == "prod_buildings_per_base":
            c.prod_buildings_per_base = round(float(np.clip(c.prod_buildings_per_base + rng.uniform(-0.4, 0.4) * scale, 1.0, 3.5)), 2)
        elif f == "baseline_army_frac":
            c.baseline_army_frac = round(float(np.clip(c.baseline_army_frac + rng.uniform(-0.08, 0.08) * scale, 0.0, 0.50)), 3)
        elif f == "army_start_sec":
            c.army_start_sec = float(int(np.clip(c.army_start_sec + rng.randint(-15, 15), 55, 180)))
        elif f == "supply_buffer":
            c.supply_buffer = int(np.clip(c.supply_buffer + rng.randint(-2, 2), 2, 9))
        elif f == "chrono_workers_until_sec":
            c.chrono_workers_until_sec = float(int(np.clip(c.chrono_workers_until_sec + rng.randint(-25, 25), 60, 300)))
        elif f == "orbital_at_workers":
            c.orbital_at_workers = int(np.clip(c.orbital_at_workers + rng.randint(-2, 2), 15, 24))
        elif f == "queens_per_hatch":
            c.queens_per_hatch = round(float(np.clip(c.queens_per_hatch + rng.uniform(-0.4, 0.4) * scale, 1.0, 2.8)), 2)
        elif f == "scout_time_sec":
            c.scout_time_sec = float(rng.choice([0, 35, 45, 55, 65, 80]))
        elif f == "react_army_frac":
            c.react_army_frac = round(float(np.clip(c.react_army_frac + rng.uniform(-0.1, 0.1) * scale, 0.35, 0.95)), 3)
        elif f == "react_delay_third":
            c.react_delay_third = not c.react_delay_third
        elif f == "react_static_def":
            c.react_static_def = int(np.clip(c.react_static_def + rng.choice([-1, 1]), 0, 2))
        elif f == "react_cut_workers_sec":
            c.react_cut_workers_sec = float(int(np.clip(c.react_cut_workers_sec + rng.randint(-10, 10), 0, 45)))
    return c


def _extract_pareto_front(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Non-dominated Pareto front over (avg_resources_mined, avg_army_end) for 100%-surviving configs."""
    viable = [c for c in candidates if c["survival_rate"] >= 0.999]
    if not viable:
        viable = sorted(candidates, key=lambda x: x["robust_objective"], reverse=True)[:10]
    front: list[dict[str, Any]] = []
    for c in viable:
        dominated = False
        for o in viable:
            if (
                o["avg_resources_mined"] >= c["avg_resources_mined"]
                and o["avg_army_end"] >= c["avg_army_end"]
                and (
                    o["avg_resources_mined"] > c["avg_resources_mined"]
                    or o["avg_army_end"] > c["avg_army_end"]
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(c)
    front.sort(key=lambda x: x["avg_resources_mined"], reverse=True)
    # Deduplicate close points
    dedup: list[dict[str, Any]] = []
    for item in front:
        if not dedup or abs(item["avg_resources_mined"] - dedup[-1]["avg_resources_mined"]) > 80.0:
            dedup.append(item)
    return dedup[:8]


def optimize_race(
    race: str,
    scenarios: list[EnemyScenario],
    cal: CalibrationConfig,
    iters: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    """Runs evolutionary search for both (a) Robust Dynamic policy and (b) Greedy Passive ceiling."""
    rng = random.Random(seed)
    t0 = time.time()

    # 1. Dynamic robust search (all 6 scenarios)
    pop_size = 24
    archive: list[dict[str, Any]] = []
    population: list[tuple[MacroKnobs, dict[str, Any]]] = []

    init_n = min(iters // 3, 250)
    for i in range(init_n):
        k = _random_knobs(race, rng)
        ev = evaluate_policy(k, scenarios, cal, seed=seed + i)
        archive.append(ev)
        population.append((k, ev))

    population.sort(key=lambda x: x[1]["robust_objective"], reverse=True)
    population = population[:pop_size]

    for step in range(init_n, iters):
        # Anneal mutation scale over iterations
        scale = max(0.35, 1.0 - (step - init_n) / max(1, iters - init_n))
        parent_k, _ = rng.choice(population[:10])
        child_k = _mutate_knobs(parent_k, rng, scale=scale)
        ev = evaluate_policy(child_k, scenarios, cal, seed=seed + step)
        archive.append(ev)
        if ev["robust_objective"] > population[-1][1]["robust_objective"]:
            population.append((child_k, ev))
            population.sort(key=lambda x: x[1]["robust_objective"], reverse=True)
            population = population[:pop_size]

    # Re-evaluate top 5 with Monte Carlo timing jitter (±8s) to ensure timing robustness
    finalists: list[dict[str, Any]] = []
    for k, _ in population[:5]:
        finalists.append(
            evaluate_policy(
                k, scenarios, cal, jitter_trials=5, timing_jitter_sec=8.0, seed=seed + 9999
            )
        )
    finalists.sort(key=lambda x: x["robust_objective"], reverse=True)
    best_robust = finalists[0]

    # 2. Pure greedy ceiling (passive_macro only) for comparison ("safety tax")
    passive_only = [s for s in scenarios if s.name == "passive_macro"] or scenarios[:1]
    greedy_best_k = _random_knobs(race, rng)
    greedy_best_ev = evaluate_policy(greedy_best_k, passive_only, cal, seed=seed)
    for i in range(max(300, iters // 3)):
        cand = (
            _random_knobs(race, rng)
            if i < 120
            else _mutate_knobs(greedy_best_k, rng, scale=0.7)
        )
        ev = evaluate_policy(cand, passive_only, cal, seed=seed + i)
        if ev["weighted_score"] > greedy_best_ev["weighted_score"]:
            greedy_best_k, greedy_best_ev = cand, ev
    # Also evaluate how the greedy ceiling fares against the dynamic stress suite!
    greedy_under_stress = evaluate_policy(greedy_best_k, scenarios, cal, seed=seed + 777)

    elapsed = round(time.time() - t0, 2)
    return {
        "race": race,
        "iters": iters,
        "elapsed_sec": elapsed,
        "games_simulated": iters * len(scenarios) + (max(300, iters // 3)) + 5 * 5 * len(scenarios),
        "best_robust": best_robust,
        "pareto_front": _extract_pareto_front(archive),
        "greedy_ceiling_passive": greedy_best_ev,
        "greedy_under_stress": greedy_under_stress,
    }


def _print_race_summary(res: dict[str, Any], show_pareto: bool) -> None:
    race = res["race"]
    br = res["best_robust"]
    k = br["knobs"]
    gs = res["greedy_under_stress"]
    gp = res["greedy_ceiling_passive"]

    print(f"\n{'=' * 78}")
    print(
        f" {race.upper()} | {res['games_simulated']:,} simulated 5:00 games in {res['elapsed_sec']}s"
    )
    print(f"{'=' * 78}")
    print(
        f" ROBUST WINNER  : survival={br['survival_rate']*100:.1f}% | "
        f"worst_hold={br['worst_hold_ratio']:.2f}x | "
        f"avg_mined={br['avg_resources_mined']:.0f} | "
        f"avg_workers={br['avg_workers_end']:.1f} | avg_army={br['avg_army_end']:.0f}"
    )
    print(
        f" GREEDY CEILING : passive_mined={gp['avg_resources_mined']:.0f} "
        f"(workers={gp['avg_workers_end']:.1f}) -> under stress: "
        f"survival={gs['survival_rate']*100:.1f}%, avg_mined={gs['avg_resources_mined']:.0f}"
    )
    print(
        f" Optimal Knobs  : nat@{k['nat_at_workers']}w | 3rd@{k['third_at_workers']}w | "
        f"max/base={k['max_workers_per_base']} | gas1@{k['gas1_at_workers']}w, "
        f"gas2@{k['gas2_at_workers']}w ({k['workers_per_gas']}/gas) | "
        f"1stProd@{k['first_prod_at_workers']}w | prod/base={k['prod_buildings_per_base']}"
    )
    race_extra = (
        f"chrono_workers_until={k['chrono_workers_until_sec']:.0f}s"
        if race == "Protoss"
        else (
            f"orbital@{k['orbital_at_workers']}w"
            if race == "Terran"
            else f"queens/hatch={k['queens_per_hatch']}"
        )
    )
    print(
        f" Dynamic React  : scout@{k['scout_time_sec']:.0f}s | "
        f"base_army={k['baseline_army_frac']*100:.0f}% -> react_army={k['react_army_frac']*100:.0f}% | "
        f"delay_3rd={k['react_delay_third']} | static_def={k['react_static_def']} | "
        f"cut_workers={k['react_cut_workers_sec']:.0f}s | {race_extra}"
    )
    print("\n Scenario Breakdown (Robust Winner @ 5:00):")
    print(
        f"  {'Scenario':<28} {'Surv':>5} {'Hold':>6} {'Wrk':>5} {'Base':>4} "
        f"{'Mined':>7} {'Army':>6} {'WLoss':>5} {'BlkS':>5}"
    )
    for sc in br["scenarios"]:
        print(
            f"  {sc['scenario']:<28} {sc['survived_rate']*100:>4.0f}% "
            f"{sc['min_hold_ratio']:>5.2f}x {sc['workers_end']:>5.1f} "
            f"{sc['bases_end']:>4d} {sc['resources_mined']:>7.0f} "
            f"{sc['army_value_end']:>6.0f} {sc['workers_lost']:>5d} "
            f"{sc['supply_blocked_sec']:>5.1f}"
        )

    if show_pareto and res["pareto_front"]:
        print("\n Pareto Frontier (100% Survival: Economy vs Army @ 5:00):")
        print(
            f"  {'#':>2} {'AvgMined':>9} {'AvgArmy':>8} {'Wrk':>5} "
            f"{'Nat@':>5} {'3rd@':>5} {'BaseArmy%':>10} {'StaticDef':>9}"
        )
        for idx, p in enumerate(res["pareto_front"], start=1):
            pk = p["knobs"]
            print(
                f"  {idx:>2} {p['avg_resources_mined']:>9.0f} {p['avg_army_end']:>8.0f} "
                f"{p['avg_workers_end']:>5.1f} {pk['nat_at_workers']:>4}w "
                f"{pk['third_at_workers']:>4}w {pk['baseline_army_frac']*100:>9.1f}% "
                f"{pk['react_static_def']:>9d}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast 3-race SC2 early-game macro simulator & dynamic-pressure optimizer"
    )
    parser.add_argument(
        "--race",
        default="all",
        choices=["all", "Protoss", "Terran", "Zerg", "P", "T", "Z"],
        help="Race to optimize (default: all).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=1200,
        help="Evolutionary iterations per race (default: 1200).",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="Optional JSON calibration file produced by `scripts/macro_verify.py --calibrate`.",
    )
    parser.add_argument(
        "--scenarios-file",
        default=None,
        help="Optional empirical scenarios JSON from `scripts/parse_ladder_replays.py` (overrides default scenarios + loads empirical mining rate).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sweeps.",
    )
    parser.add_argument(
        "--show-pareto",
        action="store_true",
        help="Print the Economy vs Army Pareto frontier table for each race.",
    )
    parser.add_argument(
        "--out",
        default="reports/macro_sim_results.json",
        help="Output JSON path (directly consumable by `scripts/macro_verify.py`).",
    )
    args = parser.parse_args()

    cal = CalibrationConfig()
    active_scenarios = DEFAULT_SCENARIOS

    if args.scenarios_file:
        sc_path = Path(args.scenarios_file)
        if not sc_path.is_file():
            raise FileNotFoundError(f"Scenarios file not found: {sc_path}")
        raw_sc = json.loads(sc_path.read_text(encoding="utf-8"))
        loaded_scenarios: list[EnemyScenario] = []
        for s in raw_sc.get("scenarios", []):
            loaded_scenarios.append(
                EnemyScenario(
                    name=str(s["name"]),
                    weight=float(s["weight"]),
                    description=str(s.get("description", "")),
                    detectable_after_sec=(
                        float(s["detectable_after_sec"])
                        if s.get("detectable_after_sec") is not None
                        else None
                    ),
                    threat_level=float(s.get("threat_level", 0.5)),
                    waves=[
                        EnemyWave(
                            arrival_sec=float(w["arrival_sec"]),
                            power=float(w["power"]),
                            kind=str(w.get("kind", "timing")),
                            targets_air=bool(w.get("targets_air", False)),
                            lethal=bool(w.get("lethal", False)),
                        )
                        for w in s.get("waves", [])
                    ],
                )
            )
        if loaded_scenarios:
            active_scenarios = loaded_scenarios
            print(
                f"[Scenarios] Loaded {len(active_scenarios)} empirical scenarios from {sc_path}"
            )
        # Also apply empirical mining calibration from replays unless --calibration overrides it
        for k, v in raw_sc.get("calibration", {}).items():
            if hasattr(cal, k) and isinstance(v, (int, float)):
                setattr(cal, k, float(v))

    if args.calibration:
        cal_path = Path(args.calibration)
        if cal_path.is_file():
            raw_cal = json.loads(cal_path.read_text(encoding="utf-8"))
            for k, v in raw_cal.items():
                if hasattr(cal, k) and isinstance(v, (int, float)):
                    setattr(cal, k, float(v))
            print(f"[Calibration] Loaded empirical constants from {cal_path}: {asdict(cal)}")

    race_map = {"P": "Protoss", "T": "Terran", "Z": "Zerg"}
    if args.race == "all":
        races = ["Protoss", "Terran", "Zerg"]
    else:
        races = [race_map.get(args.race, args.race)]

    all_results: dict[str, Any] = {
        "calibration": asdict(cal),
        "scenarios": [
            {"name": s.name, "weight": s.weight, "description": s.description}
            for s in active_scenarios
        ],
        "races": {},
    }

    for idx, r in enumerate(races):
        res = optimize_race(
            race=r,
            scenarios=active_scenarios,
            cal=cal,
            iters=args.iters,
            seed=args.seed + idx * 1000,
        )
        all_results["races"][r] = res
        _print_race_summary(res, show_pareto=args.show_pareto)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[Saved] Full results & exportable MacroKnobs written to: {out_path}")
    print(
        "Next step -> Verify in real SC2 (5:00 persistent workers):\n"
        f"  .venv\\Scripts\\python.exe scripts\\macro_verify.py "
        f"--sim-results {out_path} --mode param-bot --races P,T,Z --workers 2 --small-window"
    )


if __name__ == "__main__":
    main()
