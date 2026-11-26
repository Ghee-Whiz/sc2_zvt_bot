"""
scripts/macro_verify.py
Ultra-fast Headless Linux (and Windows) Persistent-SC2 5:00 macro verifier,
rapid knob sweeper, dynamic pressure tester, and simulator calibrator.

Implements ALL Option 2 real-SC2 speedups:
  1. Native Linux Headless SC2 (`SC2_x64`, ~400 MB RAM/worker, zero DirectX/GPU overhead)
  2. Persistent `SC2Process` pool (`--workers N`, 1 live SC2 binary per CPU core)
  3. True `RequestRestartGame` fast-path (~0.2-0.4s reset!) whenever consecutive jobs
     share `(map, race, opp_race, difficulty, ai_build)` — e.g. rapid `--sweep` over
     `nat_at_workers=15,16,17,18,19,20`! Falls back to `leave_game` + `create_game`
     on the SAME persistent `SC2Process` when switching race/map/AIBuild.
  4. Per-worker isolated port blocks so 6-12 parallel workers never collide.
  5. Hard 5:00 cutoff (`--time-limit 300`), zero replay overhead, zero Ares MapAnalyzer
     startup cost in `--mode param-bot`.
  6. Multi-fidelity `game_step`: sweep fast at `--game-step 8`, optionally re-verify
     winners at `--verify-top-step 4`.

Examples (Linux Headless via WSL2 — see `scripts/run_macro_verify_linux.ps1`):
  # Rapidly sweep `nat_at_workers` (15..20) across all 3 races in real headless SC2:
  bash scripts/run_macro_verify_linux.sh --sim-results reports/macro_sim_top_ladder.json ^
      --races P,T,Z --ai-builds Macro,Rush,Timing --difficulty VeryHard ^
      --sweep "nat_at_workers=16,17,18,19,20" --workers 6 --game-step 8

  # Verify Top_Ladder simulator winners across Macro/Rush/Timing/Air & auto-calibrate:
  bash scripts/run_macro_verify_linux.sh --sim-results reports/macro_sim_top_ladder.json ^
      --races P,T,Z --ai-builds Macro,Rush,Timing,Air --difficulty VeryHard ^
      --workers 6 --game-step 8 --verify-top-step 4 --calibrate
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import platform
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
# Append (do NOT insert at 0) so `.linux_vendor` on PYTHONPATH stays ahead of Windows `ares-sc2`!
for _p in (
    REPO_ROOT,
    REPO_ROOT / "ares-sc2" / "src" / "ares",
    REPO_ROOT / "ares-sc2" / "src",
    REPO_ROOT / "ares-sc2",
):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.append(_ps)

import portpicker
import sc2
import sc2.main
import sc2.paths as _sc2_paths
import sc2.portconfig as _sc2_portconfig
import sc2.sc2process as _sc2_sc2process

# Native Linux Headless SC2 detection inside WSL2 (mirrors play_match.py)
if _sc2_paths.PF in {"WSL1", "WSL2"}:
    _sc2_base = Path(os.environ.get("SC2PATH", "~/StarCraftII")).expanduser()
    _sc2_vers = _sc2_base / "Versions"
    if os.environ.get("SC2_NATIVE_LINUX") == "1" or (
        _sc2_vers.is_dir()
        and any((p / "SC2_x64").is_file() for p in _sc2_vers.iterdir() if p.is_dir())
    ):
        _sc2_paths.PF = "Linux"

from s2clientprotocol import sc2api_pb2 as sc_pb
from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.client import Client
from sc2.data import AIBuild, Difficulty, Race, Result, Status
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.player import Bot, Computer
from sc2.portconfig import Portconfig
from sc2.sc2process import SC2Process
try:
    from sc2.protocol import ConnectionAlreadyClosed, ProtocolError
except ImportError:
    from sc2.protocol import (
        ConnectionAlreadyClosedError as ConnectionAlreadyClosed,
        ProtocolError,
    )

from scripts.macro_sim import CalibrationConfig, DEFAULT_SCENARIOS, MacroKnobs, simulate_scenario


RACE_MAP = {
    "p": Race.Protoss,
    "protoss": Race.Protoss,
    "t": Race.Terran,
    "terran": Race.Terran,
    "z": Race.Zerg,
    "zerg": Race.Zerg,
}
CHECKPOINT_SECS = (60, 120, 180, 240, 300, 360, 480, 600, 720, 900, 1080, 1200)

KEY_MIDLATE_UNITS: tuple[UnitTypeId, ...] = (
    UnitTypeId.IMMORTAL,
    UnitTypeId.COLOSSUS,
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.VOIDRAY,
    UnitTypeId.PHOENIX,
    UnitTypeId.ORACLE,
    UnitTypeId.OBSERVER,
    UnitTypeId.HIGHTEMPLAR,
    UnitTypeId.ARCHON,
    UnitTypeId.SIEGETANK,
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.VIKINGFIGHTER,
    UnitTypeId.GHOST,
    UnitTypeId.LIBERATOR,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.MEDIVAC,
    UnitTypeId.RAVEN,
    UnitTypeId.THOR,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.HYDRALISK,
    UnitTypeId.LURKERMP,
    UnitTypeId.LURKERMPBURROWED,
    UnitTypeId.CORRUPTOR,
    UnitTypeId.VIPER,
    UnitTypeId.ULTRALISK,
    UnitTypeId.BROODLORD,
)
OPP_IPC_PREFIX = "__OPP_JSON__:"

# Curated 0:00->5:00 early-game cheese + macro regression suites per race
CHEESE_SUITES: dict[str, list[tuple[str, str]]] = {
    "Zerg": [
        ("Terran", "BunkerRush"),
        ("Terran", "ProxyMarauder"),
        ("Terran", "CloakBanshee"),
        ("Protoss", "GlaiveAdeptAllIn"),
        ("Protoss", "ProxyDoubleOracle"),
        ("Protoss", "MacroProtoss"),
        ("Zerg", "TwelvePool"),
        ("Zerg", "RavagerRush"),
    ],
    "Protoss": [
        ("Terran", "BunkerRush"),
        ("Terran", "ProxyMarauder"),
        ("Terran", "CloakBanshee"),
        ("Zerg", "TwelvePool"),
        ("Zerg", "BanelingBust"),
        ("Zerg", "RavagerRush"),
        ("Zerg", "MacroLingHydra"),
        ("Protoss", "ProxyRoboImmortal"),
    ],
    "Terran": [
        ("Zerg", "TwelvePool"),
        ("Zerg", "BanelingBust"),
        ("Zerg", "RavagerRush"),
        ("Zerg", "MacroLingHydra"),
        ("Protoss", "ProxyDoubleOracle"),
        ("Protoss", "ProxyRoboImmortal"),
        ("Protoss", "MacroProtoss"),
        ("Terran", "Reapers"),
    ],
}


# =============================================================================
# 0. PER-WORKER PORT ISOLATION (Prevents collisions with 6-12 parallel workers)
# =============================================================================
def _install_worker_port_block(slot: int) -> None:
    block_start = 19000 + (int(slot) % 300) * 50
    block_end = block_start + 50
    reserved: set[int] = set()

    def _safe_pick(*_args: Any, **_kwargs: Any) -> int:
        for p in range(block_start, block_end):
            if p not in reserved and portpicker.is_port_free(p):
                reserved.add(p)
                return p
        # Recycle block if all ports were previously used and released
        reserved.clear()
        for p in range(block_start, block_end):
            if portpicker.is_port_free(p):
                reserved.add(p)
                return p
        raise portpicker.NoFreePortFoundError(
            f"No free port in slot {slot} [{block_start}, {block_end})"
        )

    portpicker.pick_unused_port = _safe_pick
    sc2.main.portpicker.pick_unused_port = _safe_pick
    _sc2_sc2process.portpicker.pick_unused_port = _safe_pick
    _sc2_portconfig.portpicker.pick_unused_port = _safe_pick


# =============================================================================
# 1. TELEMETRY MIXIN (Records 1:00..5:00 checkpoints on ANY BotAI / AresBot)
# =============================================================================
class CheckpointTelemetryMixin:
    """Captures exact 1:00..5:00 macro & combat readiness checkpoints."""

    def _init_telemetry(self) -> None:
        self._cp_recorded: set[int] = set()
        self._cp_rows: list[dict[str, Any]] = []
        self._supply_blocked_sec: float = 0.0
        self._last_step_time: float = 0.0
        self._workers_lost: int = 0
        self._seen_worker_tags: set[int] = set()
        self._milestones: dict[str, float] = {}
        self._max_minerals_bank: int = 0
        self._max_gas_bank: int = 0

    def _update_telemetry(self) -> None:
        now = float(getattr(self, "time", 0.0) or 0.0)
        dt = max(0.0, now - self._last_step_time)
        self._last_step_time = now

        if getattr(self, "supply_left", 1) <= 0 and getattr(self, "supply_cap", 0) < 200:
            self._supply_blocked_sec += dt

        cur_m = int(getattr(self, "minerals", 0) or 0)
        cur_g = int(getattr(self, "vespene", 0) or 0)
        if cur_m > self._max_minerals_bank:
            self._max_minerals_bank = cur_m
        if cur_g > self._max_gas_bank:
            self._max_gas_bank = cur_g

        # Record first-occurrence mid/late macro & tech milestones
        n_bases = int(len(getattr(self, "townhalls", [])))
        for b_cnt in (2, 3, 4, 5, 6):
            k = f"base_{b_cnt}_sec"
            if k not in self._milestones and n_bases >= b_cnt:
                self._milestones[k] = round(now, 1)
        if "supply_180_sec" not in self._milestones and int(getattr(self, "supply_used", 0) or 0) >= 180:
            self._milestones["supply_180_sec"] = round(now, 1)
        units_all = getattr(self, "units", None)
        if units_all is not None:
            for ut, mkey in (
                (UnitTypeId.COLOSSUS, "colossus_1_sec"),
                (UnitTypeId.CARRIER, "carrier_1_sec"),
                (UnitTypeId.TEMPEST, "tempest_1_sec"),
                (UnitTypeId.SIEGETANK, "tank_1_sec"),
                (UnitTypeId.GHOST, "ghost_1_sec"),
                (UnitTypeId.LIBERATOR, "liberator_1_sec"),
                (UnitTypeId.THOR, "thor_1_sec"),
                (UnitTypeId.BATTLECRUISER, "bc_1_sec"),
                (UnitTypeId.LURKERMP, "lurker_1_sec"),
                (UnitTypeId.ULTRALISK, "ultra_1_sec"),
                (UnitTypeId.VIPER, "viper_1_sec"),
            ):
                if mkey not in self._milestones and units_all(ut).exists:
                    self._milestones[mkey] = round(now, 1)
        structs_all = getattr(self, "structures", None)
        if (
            structs_all is not None
            and "pf_1_sec" not in self._milestones
            and structs_all(UnitTypeId.PLANETARYFORTRESS).exists
        ):
            self._milestones["pf_1_sec"] = round(now, 1)

        for cp in CHECKPOINT_SECS:
            if cp not in self._cp_recorded and now >= float(cp):
                self._cp_recorded.add(cp)
                self._cp_rows.append(CheckpointTelemetryMixin._snapshot_state(self, cp))

    def _snapshot_state(self, label_sec: int) -> dict[str, Any]:
        score = getattr(getattr(self, "state", None), "score", None)
        min_mined = float(getattr(score, "collected_minerals", 0.0) or 0.0)
        gas_mined = float(getattr(score, "collected_vespene", 0.0) or 0.0)
        army_min = float(getattr(score, "total_value_units", 0.0) or 0.0)
        lost_econ = float(getattr(score, "lost_minerals_economy", 0.0) or 0.0)
        lost_army_m = float(getattr(score, "lost_minerals_army", 0.0) or 0.0)
        lost_army_g = float(getattr(score, "lost_vespene_army", 0.0) or 0.0)
        lost_units = lost_army_m + lost_army_g
        killed_econ = float(getattr(score, "killed_minerals_economy", 0.0) or 0.0)
        killed_units = float(getattr(score, "killed_value_units", 0.0) or 0.0)
        killed_structs = float(getattr(score, "killed_value_structures", 0.0) or 0.0)
        idle_wrk = float(getattr(score, "idle_worker_time", 0.0) or 0.0)
        n_workers = int(getattr(self, "supply_workers", 0) or 0)
        army_val = max(0.0, army_min - n_workers * 50.0)
        workers_lost_exact = (
            max(0, int(round(lost_econ / 50.0)))
            if score is not None
            else max(0, int(getattr(self, "_workers_lost", 0)))
        )

        # Mid/late base health: active mineral bases (>=4 patches within 11 tiles) & enemy-side bases
        ths = list(getattr(self, "townhalls", []))
        mfs = list(getattr(self, "mineral_field", []))
        active_min_bases = 0
        enemy_side_bases = 0
        own_start = getattr(self, "start_location", None)
        en_starts = getattr(self, "enemy_start_locations", None) or []
        en_start = en_starts[0] if en_starts else None
        for th in ths:
            near_m = sum(
                1 for mf in mfs if th.position._distance_squared(mf.position) < 121.0
            )
            if near_m >= 4:
                active_min_bases += 1
            if own_start is not None and en_start is not None:
                if th.position._distance_squared(en_start) < th.position._distance_squared(own_start):
                    enemy_side_bases += 1

        # Compact live mid/late unit counts (excluding hallucinations!)
        key_units: dict[str, int] = {}
        units_all = getattr(self, "units", None)
        if units_all is not None:
            for ut in KEY_MIDLATE_UNITS:
                cnt = sum(
                    1
                    for u in units_all(ut)
                    if not getattr(u, "is_hallucination", False)
                )
                if cnt > 0:
                    key_units[ut.name] = cnt

        upgrades_done = len(getattr(getattr(self, "state", None), "upgrades", set()) or set())
        trade_eff = round(killed_units / max(1.0, lost_units), 2) if (killed_units > 0 or lost_units > 0) else 0.0

        return {
            "time_sec": label_sec,
            "actual_time_sec": round(float(getattr(self, "time", 0.0) or 0.0), 1),
            "workers": n_workers,
            "bases": int(len(ths)),
            "bases_ready": int(len(getattr(self, "townhalls", []).ready)),
            "active_mining_bases": active_min_bases,
            "enemy_side_bases": enemy_side_bases,
            "minerals_mined": round(min_mined, 1),
            "gas_mined": round(gas_mined, 1),
            "collection_rate_minerals": round(
                float(getattr(score, "collection_rate_minerals", 0.0) or 0.0), 1
            ),
            "collection_rate_vespene": round(
                float(getattr(score, "collection_rate_vespene", 0.0) or 0.0), 1
            ),
            "minerals_bank": int(getattr(self, "minerals", 0) or 0),
            "gas_bank": int(getattr(self, "vespene", 0) or 0),
            "max_minerals_bank": int(getattr(self, "_max_minerals_bank", 0)),
            "max_gas_bank": int(getattr(self, "_max_gas_bank", 0)),
            "army_supply": int(getattr(self, "supply_army", 0) or 0),
            "army_value": round(army_val, 1),
            "supply_used": int(getattr(self, "supply_used", 0) or 0),
            "supply_cap": int(getattr(self, "supply_cap", 0) or 0),
            "supply_blocked_sec": round(self._supply_blocked_sec, 1),
            "workers_lost": workers_lost_exact,
            "enemy_workers_killed": int(round(killed_econ / 50.0)),
            "killed_value_units": round(killed_units, 1),
            "lost_value_units": round(lost_units, 1),
            "trade_eff": trade_eff,
            "killed_value_structures": round(killed_structs, 1),
            "idle_worker_time": round(idle_wrk, 1),
            "upgrades_done": upgrades_done,
            "key_units": key_units,
        }


# =============================================================================
# 2. PARAMETERIZED 3-RACE MACRO BOT (Zero Ares overhead — raw BotAI!)
# =============================================================================
class MacroKnobsBot(BotAI, CheckpointTelemetryMixin):
    """Lightweight, zero-Ares-overhead BotAI that directly executes `MacroKnobs`."""

    def __init__(self, knobs: MacroKnobs, game_step: int = 8) -> None:
        super().__init__()
        self.knobs = knobs
        self._target_game_step = game_step
        self._init_telemetry()
        self._scout_sent: bool = False
        self._threat_detected: bool = False
        self._worker_cut_until: float = 0.0
        self._expand_cd_until: float = 0.0

    async def on_start(self) -> None:
        self.client.game_step = self._target_game_step
        await self.distribute_workers()

    async def on_unit_destroyed(self, unit_tag: int) -> None:
        if unit_tag in self._seen_worker_tags:
            self._workers_lost += 1

    async def on_step(self, iteration: int) -> None:
        for w in self.workers:
            self._seen_worker_tags.add(w.tag)

        self._update_telemetry()
        if iteration % 4 == 0:
            await self.distribute_workers()

        self._manage_scouting_and_threat()
        self._manage_defense_micro()

        if self.race == Race.Protoss:
            await self._macro_protoss()
        elif self.race == Race.Terran:
            await self._macro_terran()
        else:
            await self._macro_zerg()

    def _manage_scouting_and_threat(self) -> None:
        k = self.knobs
        if (
            not self._scout_sent
            and k.scout_time_sec > 0.0
            and self.time >= k.scout_time_sec
            and self.workers
        ):
            scout = self.workers.closest_to(self.enemy_start_locations[0])
            self._scout_sent = True
            scout.move(self.enemy_start_locations[0])

        enemy_combat = [
            u
            for u in self.enemy_units
            if u.can_attack
            and u.type_id
            not in {
                UnitTypeId.PROBE,
                UnitTypeId.SCV,
                UnitTypeId.DRONE,
                UnitTypeId.OVERLORD,
            }
        ]
        near_home = any(
            u.distance_to(self.start_location) < 55.0 for u in enemy_combat
        )
        if near_home or len(enemy_combat) >= 4:
            if not self._threat_detected and k.react_cut_workers_sec > 0.0:
                self._worker_cut_until = self.time + k.react_cut_workers_sec
            self._threat_detected = True
        elif self._threat_detected and not enemy_combat:
            self._threat_detected = False

    def _manage_defense_micro(self) -> None:
        threats = [
            u
            for u in self.enemy_units
            if u.distance_to(self.start_location) < 50.0
            or (self.townhalls and u.distance_to(self.townhalls.closest_to(u)) < 25.0)
        ]
        army = self.units.exclude_type(
            {
                UnitTypeId.PROBE,
                UnitTypeId.SCV,
                UnitTypeId.DRONE,
                UnitTypeId.OVERLORD,
                UnitTypeId.LARVA,
                UnitTypeId.EGG,
            }
        )
        if threats:
            target = threats[0].position
            for u in army:
                if u.is_idle or u.distance_to(target) > 8.0:
                    u.attack(target)
        elif army:
            rally = (
                self.townhalls.furthest_to(self.start_location).position
                if len(self.townhalls) >= 2
                else self.main_base_ramp.top_center
            )
            for u in army.idle:
                if u.distance_to(rally) > 8.0:
                    u.attack(rally)

    def _want_expand_now(self, total_bases: int) -> bool:
        if self.time < self._expand_cd_until:
            return False
        k = self.knobs
        n_w = self.supply_workers
        delay_third = self._threat_detected and k.react_delay_third
        if total_bases == 1 and n_w >= k.nat_at_workers:
            return True
        if total_bases == 2 and not delay_third and n_w >= k.third_at_workers:
            return True
        if total_bases == 3 and not delay_third and n_w >= k.fourth_at_workers:
            return True
        return False

    def _worker_cap(self, total_bases: int, total_gas: int) -> int:
        k = self.knobs
        return min(
            k.target_total_workers,
            total_bases * k.max_workers_per_base + total_gas * k.workers_per_gas,
        )

    async def _macro_protoss(self) -> None:
        k = self.knobs
        total_bases = self.townhalls.amount + self.already_pending(UnitTypeId.NEXUS)
        total_gas = self.gas_buildings.amount + self.already_pending(UnitTypeId.ASSIMILATOR)
        n_w = self.supply_workers

        if (
            self.supply_left <= k.supply_buffer
            and self.supply_cap < 200
            and self.already_pending(UnitTypeId.PYLON) < 2
            and self.can_afford(UnitTypeId.PYLON)
            and self.townhalls
        ):
            await self.build(
                UnitTypeId.PYLON,
                near=self.townhalls.first.position.towards(self.game_info.map_center, 5.0),
            )

        if self._want_expand_now(total_bases) and self.can_afford(UnitTypeId.NEXUS):
            await self.expand_now()
            self._expand_cd_until = self.time + 10.0

        gates = self.structures(UnitTypeId.GATEWAY).amount + self.already_pending(UnitTypeId.GATEWAY)
        want_gates = (
            1
            if (gates == 0 and n_w >= k.first_prod_at_workers)
            else max(1, int(round(total_bases * k.prod_buildings_per_base)))
            if self.time >= 95.0
            else gates
        )
        if gates < want_gates and self.structures(UnitTypeId.PYLON).ready and self.can_afford(UnitTypeId.GATEWAY):
            await self.build(UnitTypeId.GATEWAY, near=self.structures(UnitTypeId.PYLON).ready.random)

        if (
            self.structures(UnitTypeId.GATEWAY).ready
            and self.structures(UnitTypeId.PYLON).ready
            and not self.structures(UnitTypeId.CYBERNETICSCORE)
            and not self.already_pending(UnitTypeId.CYBERNETICSCORE)
            and self.can_afford(UnitTypeId.CYBERNETICSCORE)
        ):
            await self.build(UnitTypeId.CYBERNETICSCORE, near=self.structures(UnitTypeId.PYLON).ready.random)

        if (
            self._threat_detected
            and self.structures(UnitTypeId.CYBERNETICSCORE).ready
            and self.structures(UnitTypeId.SHIELDBATTERY).amount + self.already_pending(UnitTypeId.SHIELDBATTERY) < k.react_static_def
            and self.can_afford(UnitTypeId.SHIELDBATTERY)
            and self.structures(UnitTypeId.PYLON).ready
        ):
            await self.build(UnitTypeId.SHIELDBATTERY, near=self.structures(UnitTypeId.PYLON).ready.random)

        want_gas = (
            (1 if n_w >= k.gas1_at_workers else 0)
            + (1 if n_w >= k.gas2_at_workers else 0)
            + (2 if n_w >= k.gas3_at_workers else 0)
        )
        if total_gas < min(want_gas, self.townhalls.ready.amount * 2) and self.can_afford(UnitTypeId.ASSIMILATOR):
            for th in self.townhalls.ready:
                for vg in self.vespene_geyser.closer_than(10.0, th):
                    if not self.gas_buildings.closer_than(1.0, vg) and self.workers:
                        self.workers.closest_to(vg).build_gas(vg)
                        break
                break

        if self.time >= self._worker_cut_until and n_w < self._worker_cap(total_bases, total_gas):
            for nexus in self.townhalls.ready.idle:
                if self.can_afford(UnitTypeId.PROBE) and self.supply_left >= 1:
                    nexus.train(UnitTypeId.PROBE)
                if (
                    self.time <= k.chrono_workers_until_sec
                    and nexus.energy >= 50
                    and not nexus.is_idle
                ):
                    nexus(AbilityId.EFFECT_CHRONOBOOSTENERGYCOST, nexus)

        if self._threat_detected or self.time >= k.army_start_sec:
            has_cyber = bool(self.structures(UnitTypeId.CYBERNETICSCORE).ready)
            for gw in self.structures(UnitTypeId.GATEWAY).ready.idle:
                if has_cyber and self.can_afford(UnitTypeId.STALKER) and self.supply_left >= 2:
                    gw.train(UnitTypeId.STALKER)
                elif self.can_afford(UnitTypeId.ZEALOT) and self.supply_left >= 2:
                    gw.train(UnitTypeId.ZEALOT)

    async def _macro_terran(self) -> None:
        k = self.knobs
        total_bases = self.townhalls.amount + self.already_pending(UnitTypeId.COMMANDCENTER)
        total_gas = self.gas_buildings.amount + self.already_pending(UnitTypeId.REFINERY)
        n_w = self.supply_workers

        if (
            self.supply_left <= k.supply_buffer
            and self.supply_cap < 200
            and self.already_pending(UnitTypeId.SUPPLYDEPOT) < 2
            and self.can_afford(UnitTypeId.SUPPLYDEPOT)
            and self.townhalls
        ):
            await self.build(
                UnitTypeId.SUPPLYDEPOT,
                near=self.townhalls.first.position.towards(self.game_info.map_center, 5.0),
            )

        if self._want_expand_now(total_bases) and self.can_afford(UnitTypeId.COMMANDCENTER):
            await self.expand_now()
            self._expand_cd_until = self.time + 10.0

        rax = self.structures(UnitTypeId.BARRACKS).amount + self.already_pending(UnitTypeId.BARRACKS)
        want_rax = (
            1
            if (rax == 0 and n_w >= k.first_prod_at_workers)
            else max(1, int(round(total_bases * k.prod_buildings_per_base)))
            if self.time >= 95.0
            else rax
        )
        if (
            rax < want_rax
            and self.structures(UnitTypeId.SUPPLYDEPOT).ready
            and self.townhalls
            and self.can_afford(UnitTypeId.BARRACKS)
        ):
            await self.build(
                UnitTypeId.BARRACKS,
                near=self.townhalls.first.position.towards(self.game_info.map_center, 6.0),
            )

        if self.structures(UnitTypeId.BARRACKS).ready and n_w >= k.orbital_at_workers:
            for cc in self.structures(UnitTypeId.COMMANDCENTER).ready.idle:
                if self.can_afford(UnitTypeId.ORBITALCOMMAND):
                    cc(AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND)
        for oc in self.structures(UnitTypeId.ORBITALCOMMAND).ready:
            if oc.energy >= 50 and self.mineral_field:
                mf = self.mineral_field.closest_to(oc)
                oc(AbilityId.CALLDOWNMULE_CALLDOWNMULE, mf)

        if (
            self._threat_detected
            and self.structures(UnitTypeId.BARRACKS).ready
            and self.structures(UnitTypeId.BUNKER).amount + self.already_pending(UnitTypeId.BUNKER) < k.react_static_def
            and self.can_afford(UnitTypeId.BUNKER)
            and self.townhalls
        ):
            await self.build(
                UnitTypeId.BUNKER,
                near=self.townhalls.furthest_to(self.start_location).position.towards(self.game_info.map_center, 5.0),
            )

        want_gas = (
            (1 if n_w >= k.gas1_at_workers else 0)
            + (1 if n_w >= k.gas2_at_workers else 0)
            + (2 if n_w >= k.gas3_at_workers else 0)
        )
        if total_gas < min(want_gas, self.townhalls.ready.amount * 2) and self.can_afford(UnitTypeId.REFINERY):
            for th in self.townhalls.ready:
                for vg in self.vespene_geyser.closer_than(10.0, th):
                    if not self.gas_buildings.closer_than(1.0, vg) and self.workers:
                        self.workers.closest_to(vg).build_gas(vg)
                        break
                break

        if self.time >= self._worker_cut_until and n_w < self._worker_cap(total_bases, total_gas):
            for th in self.townhalls.ready.idle:
                if self.can_afford(UnitTypeId.SCV) and self.supply_left >= 1:
                    th.train(UnitTypeId.SCV)

        if self._threat_detected or self.time >= k.army_start_sec:
            for br in self.structures(UnitTypeId.BARRACKS).ready.idle:
                if self.can_afford(UnitTypeId.MARINE) and self.supply_left >= 1:
                    br.train(UnitTypeId.MARINE)

    async def _macro_zerg(self) -> None:
        k = self.knobs
        total_bases = self.townhalls.amount + self.already_pending(UnitTypeId.HATCHERY)
        total_gas = self.gas_buildings.amount + self.already_pending(UnitTypeId.EXTRACTOR)
        n_w = self.supply_workers

        for q in self.units(UnitTypeId.QUEEN).idle:
            if q.energy >= 25 and self.townhalls.ready:
                th = self.townhalls.ready.closest_to(q)
                q(AbilityId.EFFECT_INJECTLARVA, th)

        if (
            self.supply_left <= k.supply_buffer
            and self.supply_cap < 200
            and self.already_pending(UnitTypeId.OVERLORD) < 2
            and self.larva
            and self.can_afford(UnitTypeId.OVERLORD)
        ):
            self.larva.random.train(UnitTypeId.OVERLORD)

        if self._want_expand_now(total_bases) and self.can_afford(UnitTypeId.HATCHERY):
            await self.expand_now()
            self._expand_cd_until = self.time + 10.0

        if (
            not self.structures(UnitTypeId.SPAWNINGPOOL)
            and not self.already_pending(UnitTypeId.SPAWNINGPOOL)
            and n_w >= k.first_prod_at_workers
            and self.can_afford(UnitTypeId.SPAWNINGPOOL)
            and self.townhalls
        ):
            await self.build(
                UnitTypeId.SPAWNINGPOOL,
                near=self.townhalls.first.position.towards(self.game_info.map_center, 4.0),
            )

        want_gas = (
            (1 if n_w >= k.gas1_at_workers else 0)
            + (1 if n_w >= k.gas2_at_workers else 0)
            + (2 if n_w >= k.gas3_at_workers else 0)
        )
        if total_gas < min(want_gas, self.townhalls.ready.amount * 2) and self.can_afford(UnitTypeId.EXTRACTOR):
            for th in self.townhalls.ready:
                for vg in self.vespene_geyser.closer_than(10.0, th):
                    if not self.gas_buildings.closer_than(1.0, vg) and self.workers:
                        self.workers.closest_to(vg).build_gas(vg)
                        break
                break

        if self.structures(UnitTypeId.SPAWNINGPOOL).ready:
            want_q = max(1, int(round(total_bases * k.queens_per_hatch)))
            if self._threat_detected:
                want_q += 1
            cur_q = self.units(UnitTypeId.QUEEN).amount + self.already_pending(UnitTypeId.QUEEN)
            if cur_q < want_q:
                for th in self.townhalls.ready.idle:
                    if self.can_afford(UnitTypeId.QUEEN) and self.supply_left >= 2:
                        th.train(UnitTypeId.QUEEN)
                        break

        if (
            self._threat_detected
            and self.structures(UnitTypeId.SPAWNINGPOOL).ready
            and self.structures(UnitTypeId.SPINECRAWLER).amount + self.already_pending(UnitTypeId.SPINECRAWLER) < k.react_static_def
            and self.can_afford(UnitTypeId.SPINECRAWLER)
            and self.townhalls
        ):
            await self.build(
                UnitTypeId.SPINECRAWLER,
                near=self.townhalls.furthest_to(self.start_location).position.towards(self.game_info.map_center, 4.0),
            )

        if (self._threat_detected or self.time >= k.army_start_sec) and self.structures(UnitTypeId.SPAWNINGPOOL).ready:
            want_lings = 12 if self._threat_detected else 6
            if self.units(UnitTypeId.ZERGLING).amount < want_lings:
                for larv in self.larva:
                    if self.can_afford(UnitTypeId.ZERGLING) and self.supply_left >= 1:
                        larv.train(UnitTypeId.ZERGLING)
                        if self.units(UnitTypeId.ZERGLING).amount >= want_lings:
                            break

        if self.time >= self._worker_cut_until and n_w < self._worker_cap(total_bases, total_gas):
            for larv in self.larva:
                if (
                    n_w + self.already_pending(UnitTypeId.DRONE) < self._worker_cap(total_bases, total_gas)
                    and self.can_afford(UnitTypeId.DRONE)
                    and self.supply_left >= 1
                ):
                    larv.train(UnitTypeId.DRONE)


# =============================================================================
# 3. PERSISTENT SC2 WORKER WITH `RequestRestartGame` FAST-PATH (~0.2-0.4s reset!)
# =============================================================================
def _build_bot_ai(job: dict[str, Any]) -> Any:
    if job["mode"] == "param-bot":
        return MacroKnobsBot(knobs=MacroKnobs(**job["knobs"]), game_step=job["game_step"])

    import inspect
    from standalone_v2.bot_v2 import StandaloneV2Bot

    bot_ai = StandaloneV2Bot(
        game_step_override=job["game_step"],
        ignore_disk_history=True,
        forced_opening=job.get("opening"),
    )
    bot_ai._cp_recorded = set()
    bot_ai._cp_rows = []
    bot_ai._supply_blocked_sec = 0.0
    bot_ai._last_step_time = 0.0
    bot_ai._workers_lost = 0
    if not hasattr(bot_ai, "_used_tumors"):
        bot_ai._used_tumors = set()

    # Compatibility shim: newer burnysc2 (in .venv-linux) returns `Attribute` Enum objects
    # from `UnitTypeData.attributes` (which panics Rust `sc2_helper` expecting protobuf ints),
    # calls `ai._prepare_step(...)` synchronously, and removed `_used_tumors`.
    from sc2.game_data import UnitTypeData

    if not getattr(UnitTypeData, "_ares_attr_patched", False):
        UnitTypeData.attributes = property(lambda self: self._proto.attributes)  # type: ignore[assignment]
        UnitTypeData.has_attribute = (  # type: ignore[assignment]
            lambda self, attr: getattr(attr, "value", attr) in self._proto.attributes
        )
        UnitTypeData._ares_attr_patched = True  # type: ignore[attr-defined]

    if not inspect.iscoroutinefunction(BotAI._prepare_step):
        def _sync_prepare_step(state: Any, proto_game_info: Any, _b: Any = bot_ai) -> Any:
            if not hasattr(_b, "_used_tumors"):
                _b._used_tumors = set()
            _b.last_game_loop = state.game_loop
            return BotAI._prepare_step(_b, state, proto_game_info)

        bot_ai._prepare_step = _sync_prepare_step

    async def _wrapped_step(iteration: int, _b: Any = bot_ai) -> None:
        CheckpointTelemetryMixin._update_telemetry(_b)
        # Dispatch through `type(_b).on_step` because `StandaloneV2Bot.on_start()`
        # swaps `self.__class__` to `StandaloneV2_{why,what,really}` at runtime!
        await type(_b).on_step(_b, iteration)

    bot_ai.on_step = _wrapped_step
    return bot_ai


def _match_key(job: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    return (
        job.get("opp_mode", "ai"),
        job["map"],
        job["race"],
        job["opp_race"],
        job.get("difficulty", "VeryHard"),
        job.get("opp_opening") or job.get("ai_build", "Macro"),
    )


class _PersistentOppGuest:
    """Isolated child process running a persistent SC2Process + StandaloneV2Bot opponent.

    Keeping the opponent in a dedicated subprocess avoids `sys.modules["bot.*"]`
    collisions when sparring two different-race `StandaloneV2Bot` instances while
    still keeping the opponent's `SC2Process` warm across consecutive games!
    """

    def __init__(self, slot: int, small_window: bool) -> None:
        self.slot = slot
        self.small_window = small_window
        self.proc: Optional[asyncio.subprocess.Process] = None

    async def ensure_started(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            return
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_opp-guest-slot",
            str(self.slot + 100),
        ]
        if self.small_window:
            cmd.append("--small-window")
        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=str(REPO_ROOT),
        )
        # Wait for guest SC2Process ready signal
        await self._read_reply(timeout=90.0)

    async def start_game(self, req: dict[str, Any]) -> None:
        await self.ensure_started()
        assert self.proc is not None and self.proc.stdin is not None
        line = (json.dumps(req) + "\n").encode("utf-8")
        self.proc.stdin.write(line)
        await self.proc.stdin.drain()

    async def wait_game_done(self, timeout: float = 240.0) -> dict[str, Any]:
        return await self._read_reply(timeout=timeout)

    async def _read_reply(self, timeout: float) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdout is not None
        deadline = time.time() + timeout
        while True:
            rem = max(0.1, deadline - time.time())
            raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=rem)
            if not raw:
                raise RuntimeError("Opponent guest subprocess exited unexpectedly")
            text = raw.decode("utf-8", errors="ignore").strip()
            if text.startswith(OPP_IPC_PREFIX):
                return json.loads(text[len(OPP_IPC_PREFIX) :])

    async def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.is_closing():
                self.proc.stdin.close()
            await asyncio.wait_for(self.proc.wait(), timeout=15.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None


async def _run_opp_guest_loop_async(slot: int, small_window: bool) -> None:
    """Internal entrypoint for `_PersistentOppGuest` child process."""
    _install_worker_port_block(slot)
    proc_kwargs: dict[str, Any] = {}
    if small_window and platform.system() != "Linux":
        proc_kwargs["resolution"] = (640, 480)

    async with SC2Process(**proc_kwargs) as server:
        await server.ping()
        sys.stdout.write(f"{OPP_IPC_PREFIX}{json.dumps({'ready': True})}\n")
        sys.stdout.flush()

        loop = asyncio.get_running_loop()
        while True:
            raw_line = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw_line:
                break
            req = json.loads(raw_line)
            res_name = "Crash"
            ok = True
            err_msg = ""
            opp_final: Optional[dict[str, Any]] = None
            opp_opening_actual: Optional[str] = None
            client: Optional[Client] = None
            try:
                opp_race = RACE_MAP[req["race"].lower()]
                opp_job = {
                    "mode": "standalone-v2",
                    "race": opp_race.name,
                    "game_step": int(req["game_step"]),
                    "opening": req.get("opening"),
                }
                opp_ai = _build_bot_ai(opp_job)
                opp_player = Bot(opp_race, opp_ai)
                pc = Portconfig.from_json(req["portconfig"])
                client = Client(server._ws)
                if getattr(opp_ai, "raw_affects_selection", None) is not None:
                    client.raw_affects_selection = opp_ai.raw_affects_selection
                res = await sc2.main._play_game(
                    opp_player,
                    client,
                    realtime=False,
                    portconfig=pc,
                    game_time_limit=int(req["time_limit"]),
                )
                res_name = res.name if isinstance(res, Result) else "None"
                opp_final = CheckpointTelemetryMixin._snapshot_state(
                    opp_ai, int(req["time_limit"])
                )
                opp_opening_actual = getattr(
                    getattr(opp_ai, "build_order_runner", None), "chosen_opening", None
                )
            except Exception as exc:
                ok = False
                err_msg = str(exc)
            finally:
                if client is not None:
                    try:
                        await client._execute(leave_game=sc_pb.RequestLeaveGame())
                    except Exception:
                        pass
            reply = {
                "ok": ok,
                "result": res_name,
                "error": err_msg,
                "opp_opening_actual": opp_opening_actual,
                "opp_final": opp_final,
            }
            sys.stdout.write(f"{OPP_IPC_PREFIX}{json.dumps(reply)}\n")
            sys.stdout.flush()


async def _run_worker_batch_async(
    slot: int,
    jobs: list[dict[str, Any]],
    small_window: bool,
    time_limit: int,
    recycle_every: int,
    stagger_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Runs queued 5:00 jobs on a single persistent SC2Process.

    - `opp_mode == "ai"`: Uses true `RequestRestartGame` (~0.3s) whenever consecutive
      jobs share `(map, race, opp_race, difficulty, ai_build)`, and `leave_game` +
      `create_game` on the same SC2Process otherwise.
    - `opp_mode == "standalone-v2"`: Runs forced-cheese / opening sparring against a
      persistent isolated `_PersistentOppGuest` subprocess (warm `SC2Process` on both
      sides, zero `sys.modules["bot.*"]` collisions!).
    """
    _install_worker_port_block(slot)
    if stagger_sec > 0.0 and slot > 0:
        await asyncio.sleep(min(stagger_sec * slot, 5.0))
    proc_kwargs: dict[str, Any] = {}
    if small_window and platform.system() != "Linux":
        w, h = 640, 480
        col = slot % 3
        row = (slot // 3) % 2
        proc_kwargs["resolution"] = (w, h)
        proc_kwargs["placement"] = (10 + col * (w + 8), 10 + row * (h + 36))

    results: list[dict[str, Any]] = []
    idx = 0
    while idx < len(jobs):
        chunk = jobs[idx : idx + max(1, recycle_every)]
        idx += len(chunk)

        opp_guest = _PersistentOppGuest(slot=slot, small_window=small_window)
        try:
            async with SC2Process(**proc_kwargs) as server:
                await server.ping()
                active_client: Any = None
                active_key: Optional[tuple[str, str, str, str, str, str]] = None
                active_player_id: Optional[int] = None

                for job in chunk:
                    t0 = time.time()
                    opp_mode = job.get("opp_mode", "ai")
                    my_race = RACE_MAP[job["race"].lower()]
                    opp_race = RACE_MAP[job["opp_race"].lower()]
                    bot_ai = _build_bot_ai(job)
                    bot_player = Bot(my_race, bot_ai)
                    key = _match_key(job)

                    used_fast_restart = False
                    res: Optional[Result] = None
                    opp_final_snap: Optional[dict[str, Any]] = None
                    opp_opening_actual: Optional[str] = None

                    if opp_mode == "standalone-v2":
                        # Leave any prior game on host SC2Process while keeping it alive
                        if active_client is not None:
                            try:
                                await active_client._execute(
                                    leave_game=sc_pb.RequestLeaveGame()
                                )
                            except Exception:
                                pass
                            active_client = None
                            active_key = None
                            active_player_id = None

                        opp_stub = Bot(opp_race, BotAI())
                        pc = Portconfig()
                        try:
                            await opp_guest.ensure_started()
                            client = await sc2.main._setup_host_game(
                                server,
                                maps.get(job["map"]),
                                [bot_player, opp_stub],
                                realtime=False,
                                random_seed=job.get("seed"),
                            )
                            if getattr(bot_ai, "raw_affects_selection", None) is not None:
                                client.raw_affects_selection = bot_ai.raw_affects_selection
                            await opp_guest.start_game(
                                {
                                    "race": opp_race.name,
                                    "opening": job.get("opp_opening"),
                                    "game_step": job["game_step"],
                                    "time_limit": time_limit,
                                    "portconfig": pc.as_json,
                                }
                            )
                            res_host, guest_reply = await asyncio.gather(
                                sc2.main._play_game(
                                    bot_player,
                                    client,
                                    realtime=False,
                                    portconfig=pc,
                                    game_time_limit=time_limit,
                                ),
                                opp_guest.wait_game_done(timeout=max(240.0, float(time_limit) * 0.75)),
                                return_exceptions=True,
                            )
                            if isinstance(res_host, Result):
                                res = res_host
                            else:
                                res = None
                            if isinstance(guest_reply, dict):
                                opp_final_snap = guest_reply.get("opp_final")
                                opp_opening_actual = guest_reply.get("opp_opening_actual")
                            try:
                                await client._execute(
                                    leave_game=sc_pb.RequestLeaveGame()
                                )
                            except Exception:
                                pass
                        except (ProtocolError, ConnectionAlreadyClosed, RuntimeError):
                            res = None
                            await opp_guest.close()
                        finally:
                            pc.clean()
                    else:
                        diff = Difficulty[job["difficulty"]]
                        ai_build = AIBuild[job["ai_build"]]
                        opp_player = Computer(opp_race, diff, ai_build=ai_build)

                        # Fast-path: true `RequestRestartGame` if same map/races/difficulty/AIBuild!
                        if (
                            active_client is not None
                            and active_key == key
                            and active_player_id is not None
                            and active_client.in_game
                        ):
                            try:
                                r_resp = await active_client._execute(
                                    restart_game=sc_pb.RequestRestartGame()
                                )
                                if not r_resp.restart_game.HasField("error"):
                                    active_client._game_result = None
                                    active_client._status = Status.in_game
                                    used_fast_restart = True
                                    res = await sc2.main._play_game_ai(
                                        active_client,
                                        active_player_id,
                                        bot_ai,
                                        realtime=False,
                                        game_time_limit=time_limit,
                                    )
                            except (ProtocolError, ConnectionAlreadyClosed):
                                active_client = None
                                active_key = None
                                active_player_id = None
                            except Exception as exc:
                                print(f"[Worker {slot}] Game error (fast-restart): {exc}", file=sys.stderr)
                                res = None
                                active_client = None
                                active_key = None
                                active_player_id = None

                        if not used_fast_restart:
                            # Leave any previous game cleanly while keeping `SC2Process` alive
                            if active_client is not None:
                                try:
                                    await active_client._execute(
                                        leave_game=sc_pb.RequestLeaveGame()
                                    )
                                except Exception:
                                    pass
                                active_client = None
                                active_key = None
                                active_player_id = None

                            client = await sc2.main._setup_host_game(
                                server,
                                maps.get(job["map"]),
                                [bot_player, opp_player],
                                realtime=False,
                                random_seed=job.get("seed"),
                            )
                            try:
                                player_id = await client.join_game(
                                    race=bot_player.race,
                                    name=bot_player.name,
                                )
                                active_client = client
                                active_key = key
                                active_player_id = player_id
                                res = await sc2.main._play_game_ai(
                                    client,
                                    player_id,
                                    bot_ai,
                                    realtime=False,
                                    game_time_limit=time_limit,
                                )
                            except ProtocolError as exc:
                                res = (
                                    Result.Defeat
                                    if "not in a game" in str(exc).lower()
                                    else None
                                )
                                active_client = None
                                active_key = None
                            except ConnectionAlreadyClosed:
                                res = None
                                active_client = None
                                active_key = None
                            except Exception as exc:
                                print(f"[Worker {slot}] Game error: {exc}", file=sys.stderr)
                                res = None
                                active_client = None
                                active_key = None

                    final_snap = CheckpointTelemetryMixin._snapshot_state(
                        bot_ai, time_limit
                    )
                    elapsed = round(time.time() - t0, 2)
                    survived = res == Result.Victory or (
                        res != Result.Defeat
                        and float(getattr(bot_ai, "time", 0.0) or 0.0)
                        >= (time_limit - 5.0)
                    )
                    rec_entry: dict[str, Any] = {
                        "job": {k: v for k, v in job.items() if k != "knobs"},
                        "knobs_tag": job.get("knobs_tag", "default"),
                        "fast_restart": used_fast_restart,
                        "result": res.name if isinstance(res, Result) else "Crash",
                        "survived_5m": survived,
                        "survived_cutoff": survived,
                        "wall_sec": elapsed,
                        "final": final_snap,
                        "milestones": dict(getattr(bot_ai, "_milestones", {})),
                        "checkpoints": getattr(bot_ai, "_cp_rows", []),
                    }
                    if opp_final_snap is not None:
                        rec_entry["opp_opening_actual"] = opp_opening_actual
                        rec_entry["opp_final"] = opp_final_snap
                    results.append(rec_entry)

                if active_client is not None:
                    try:
                        await active_client._execute(leave_game=sc_pb.RequestLeaveGame())
                    except Exception:
                        pass
        finally:
            await opp_guest.close()
    return results


def _worker_entry(
    slot: int,
    jobs: list[dict[str, Any]],
    small_window: bool,
    time_limit: int,
    recycle_every: int,
    stagger_sec: float = 0.0,
) -> list[dict[str, Any]]:
    return asyncio.run(
        _run_worker_batch_async(
            slot, jobs, small_window, time_limit, recycle_every, stagger_sec
        )
    )


def _discover_default_map() -> str:
    sc2_env = os.environ.get("SC2PATH")
    candidates = [
        Path(sc2_env) / "Maps" if sc2_env else None,
        Path(sc2_env) / "maps" if sc2_env else None,
        Path.home() / "StarCraftII" / "Maps",
        Path.home() / "StarCraftII" / "maps",
        Path("C:/Program Files (x86)/StarCraft II/Maps"),
    ]
    for root in candidates:
        if root and root.is_dir():
            maps_found = sorted(
                p.stem
                for p in root.rglob("*.SC2Map")
                if not p.stem.startswith("._")
            )
            if maps_found:
                # Prefer modern AI Arena ladder maps (e.g. IncorporealAIE_v4) over legacy maps
                aie = [m for m in maps_found if "AIE" in m]
                return aie[0] if aie else maps_found[0]
    return "IncorporealAIE_v4"


def _parse_sweep_spec(spec: Optional[str]) -> list[tuple[str, Any]]:
    """Parses e.g. `nat_at_workers=16,17,18,19,20` into `(field_name, typed_val)` list."""
    if not spec:
        return []
    if "=" not in spec:
        raise ValueError("Expected --sweep format: `knob_name=v1,v2,v3`")
    field_name, raw_vals = spec.split("=", 1)
    field_name = field_name.strip()
    sample = MacroKnobs()
    if not hasattr(sample, field_name):
        raise ValueError(f"Unknown MacroKnobs field '{field_name}'.")
    cur_val = getattr(sample, field_name)
    out: list[tuple[str, Any]] = []
    for tok in raw_vals.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if isinstance(cur_val, bool):
            val: Any = tok.lower() in ("1", "true", "yes")
        elif isinstance(cur_val, int):
            val = int(tok)
        else:
            val = float(tok)
        out.append((field_name, val))
    return out


def _fit_calibration(
    real_records: list[dict[str, Any]],
    sim_knobs_by_race: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    default_cal = CalibrationConfig()
    passive_sc = DEFAULT_SCENARIOS[0]
    ratios: list[float] = []
    comparisons: list[dict[str, Any]] = []

    for rec in real_records:
        if rec["job"]["ai_build"] != "Macro" or not rec["survived_5m"]:
            continue
        race = rec["job"]["race"]
        if race not in sim_knobs_by_race:
            continue
        k = MacroKnobs(**sim_knobs_by_race[race])
        sim_res = simulate_scenario(k, passive_sc, default_cal)
        real_min = float(rec["final"]["minerals_mined"])
        if sim_res.minerals_mined > 500 and real_min > 500:
            ratio = real_min / sim_res.minerals_mined
            ratios.append(ratio)
            comparisons.append(
                {
                    "race": race,
                    "knobs_tag": rec.get("knobs_tag", "default"),
                    "real_minerals_5m": real_min,
                    "sim_minerals_5m": sim_res.minerals_mined,
                    "real_workers_5m": rec["final"]["workers"],
                    "sim_workers_5m": sim_res.workers_end,
                    "ratio": round(ratio, 3),
                }
            )

    scale = float(sum(ratios) / len(ratios)) if ratios else 1.0
    scale = max(0.70, min(1.15, scale))
    return {
        "mineral_rate_1_to_16": round(default_cal.mineral_rate_1_to_16 * scale, 4),
        "mineral_rate_17_to_24": round(default_cal.mineral_rate_17_to_24 * scale, 4),
        "gas_rate_1_to_2": round(default_cal.gas_rate_1_to_2 * scale, 4),
        "gas_rate_3": round(default_cal.gas_rate_3 * scale, 4),
        "fitted_scale": round(scale, 4),
        "comparisons": comparisons,
    }


def _resolve_workers(requested: int, opp_mode: str) -> int:
    """Resolves `--workers 0` to an optimal default for the host vCPU count."""
    if requested > 0:
        return requested
    cpus = os.cpu_count() or 4
    if opp_mode == "standalone-v2":
        # Each bot-vs-bot worker runs 2 SC2_x64 processes (host + guest)
        return max(1, int(cpus * 0.45))
    return max(1, int(cpus * 0.85))


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _schedule_into_worker_buckets(
    jobs: list[dict[str, Any]], n_workers: int
) -> list[list[dict[str, Any]]]:
    """Groups AI-mode jobs by match key for `RequestRestartGame` (~0.3s) hits,
    splits large AI groups evenly across idle workers on high-vCPU hosts,
    and spreads bot-vs-bot sparring jobs evenly across all `n_workers`."""
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    ai_groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    spar_jobs: list[dict[str, Any]] = []
    for j in jobs:
        if j.get("opp_mode", "ai") == "standalone-v2":
            spar_jobs.append(j)
        else:
            ai_groups[_match_key(j)].append(j)

    # Convert AI groups into balanced contiguous slices so high-vCPU boxes (e.g. 32-44 vCPUs)
    # don't leave workers idle while still preserving RequestRestartGame within every slice!
    ai_chunks: list[list[dict[str, Any]]] = []
    if ai_groups:
        grp_list = sorted(ai_groups.values(), key=len, reverse=True)
        total_ai_jobs = sum(len(g) for g in grp_list)
        target_chunks = min(n_workers, total_ai_jobs)
        alloc = [1] * len(grp_list)
        while sum(alloc) < target_chunks:
            best_i = -1
            best_score = (0, 0.0)
            for i, g in enumerate(grp_list):
                if alloc[i] >= len(g):
                    continue
                ceil_per = (len(g) + alloc[i] - 1) // alloc[i]
                score = (ceil_per, len(g) / alloc[i])
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i < 0:
                break
            alloc[best_i] += 1

        for g, parts in zip(grp_list, alloc):
            base, rem = divmod(len(g), parts)
            pos = 0
            for p in range(parts):
                sz = base + (1 if p < rem else 0)
                if sz > 0:
                    ai_chunks.append(g[pos : pos + sz])
                    pos += sz

    for chunk in sorted(ai_chunks, key=len, reverse=True):
        target_b = min(range(n_workers), key=lambda i: len(buckets[i]))
        buckets[target_b].extend(chunk)
    for j in sorted(spar_jobs, key=lambda x: (x["race"], x["opp_race"], x.get("opp_opening") or "")):
        target_b = min(range(n_workers), key=lambda i: len(buckets[i]))
        buckets[target_b].append(j)
    return [b for b in buckets if b]


def _run_jobs_parallel(
    jobs: list[dict[str, Any]],
    workers: int,
    small_window: bool,
    time_limit: int,
    recycle_every: int,
    stagger_sec: float = -1.0,
) -> list[dict[str, Any]]:
    n_workers = max(1, min(workers, len(jobs)))
    buckets = _schedule_into_worker_buckets(jobs, n_workers)
    eff_stagger = (
        (0.15 if len(buckets) >= 8 else 0.0) if stagger_sec < 0.0 else stagger_sec
    )
    all_records: list[dict[str, Any]] = []
    if len(buckets) == 1:
        return _worker_entry(
            0, buckets[0], small_window, time_limit, recycle_every, 0.0
        )
    t_start = time.time()
    done_w = 0
    with ProcessPoolExecutor(max_workers=len(buckets)) as pool:
        futs = [
            pool.submit(
                _worker_entry,
                slot,
                bucket,
                small_window,
                time_limit,
                recycle_every,
                eff_stagger,
            )
            for slot, bucket in enumerate(buckets)
        ]
        for fut in as_completed(futs):
            res_batch = fut.result()
            all_records.extend(res_batch)
            done_w += 1
            if done_w == len(buckets) or done_w % max(1, len(buckets) // 4) == 0:
                print(
                    f"  [progress] {done_w}/{len(buckets)} workers finished "
                    f"({len(all_records)}/{len(jobs)} games, {time.time() - t_start:.1f}s)",
                    flush=True,
                )
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Headless Linux / Windows persistent-SC2 5:00 macro verifier & sweeper"
    )
    parser.add_argument(
        "--sim-results",
        default="reports/macro_sim_top_ladder.json",
        help="Path to JSON exported by `scripts/macro_sim.py`.",
    )
    parser.add_argument(
        "--mode",
        choices=["param-bot", "standalone-v2"],
        default="param-bot",
        help="Bot implementation to test (default: param-bot).",
    )
    parser.add_argument(
        "--openings",
        default=None,
        help="Comma-separated forced openings for our bot in standalone-v2 mode (e.g. MacroLingHydra,TwelvePool).",
    )
    parser.add_argument(
        "--opp-mode",
        choices=["ai", "standalone-v2"],
        default="ai",
        help="Opponent type: `ai` (Blizzard Computer) or `standalone-v2` (forced-cheese bot sparring).",
    )
    parser.add_argument(
        "--opp-openings",
        default=None,
        help="Comma-separated opponent openings for --opp-mode standalone-v2, e.g. `T:BunkerRush,T:ProxyMarauder,P:GlaiveAdeptAllIn,Z:TwelvePool`.",
    )
    parser.add_argument(
        "--cheese-suite",
        action="store_true",
        help="Shortcut: run curated 8-scenario early-game cheese + macro regression suite per race in standalone-v2 vs standalone-v2 mode.",
    )
    parser.add_argument("--races", default="P,T,Z", help="Races to verify (default: P,T,Z).")
    parser.add_argument("--opp-race", default="T", help="Opponent race (default: T).")
    parser.add_argument(
        "--ai-builds",
        default="Macro,Rush,Timing",
        help="Comma-separated SC2 AIBuild profiles (Macro,Rush,Timing,Power,Air).",
    )
    parser.add_argument(
        "--difficulty",
        default="VeryHard",
        help="SC2 AI Difficulty (VeryEasy for calibration, VeryHard/CheatInsane for pressure).",
    )
    parser.add_argument("--map", default=None, help="SC2 map name (auto-discovers if omitted).")
    parser.add_argument("--time-limit", type=int, default=300, help="Cutoff game time in sec (default: 300).")
    parser.add_argument("--workers", type=int, default=6, help="Persistent parallel SC2 workers (default: 6; 0 = auto-size from CPU count).")
    parser.add_argument(
        "--stagger-sec",
        type=float,
        default=-1.0,
        help="Per-worker SC2 launch stagger in seconds (-1 = auto 0.15s when workers>=8, capped at 5s).",
    )
    parser.add_argument("--game-step", type=int, default=8, help="Coarse sweep game_step (default: 8).")
    parser.add_argument(
        "--verify-top-step",
        type=int,
        default=0,
        help="Multi-fidelity: if >0 (e.g. 4), re-verify the top candidate per race at this finer game_step.",
    )
    parser.add_argument(
        "--sweep",
        default=None,
        help="Optional rapid knob sweep via RequestRestartGame, e.g. `nat_at_workers=15,16,17,18,19,20`.",
    )
    parser.add_argument("--recycle-every", type=int, default=50, help="Recycle SC2Process after N games.")
    parser.add_argument("--small-window", action="store_true", help="Tiled 640x480 on Windows (ignored on Linux).")
    parser.add_argument("--calibrate", action="store_true", help="Save empirical mining fit to --calibrate-out.")
    parser.add_argument(
        "--calibrate-out",
        default="reports/macro_calibration.json",
        help="Output path for --calibrate JSON (default: reports/macro_calibration.json).",
    )
    parser.add_argument("--show-checkpoints", action="store_true", help="Print 2:00..5:00 checkpoint breakdown per game.")
    parser.add_argument("--dry-run", action="store_true", help="Print scheduled jobs and exit without launching SC2.")
    parser.add_argument("--_opp-guest-slot", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", default="reports/macro_verify_results.json", help="Output JSON report.")
    args = parser.parse_args()

    if args._opp_guest_slot is not None:
        asyncio.run(_run_opp_guest_loop_async(args._opp_guest_slot, args.small_window))
        return

    if args.cheese_suite:
        args.mode = "standalone-v2"
        args.opp_mode = "standalone-v2"
    elif args.opp_openings:
        args.opp_mode = "standalone-v2"

    sim_knobs: dict[str, dict[str, Any]] = {}
    sim_path = Path(args.sim_results)
    if sim_path.is_file():
        raw = json.loads(sim_path.read_text(encoding="utf-8"))
        for r_name, r_data in raw.get("races", {}).items():
            sim_knobs[r_name] = r_data["best_robust"]["knobs"]

    map_name = args.map or _discover_default_map()
    races = [RACE_MAP[t.strip().lower()].name for t in args.races.split(",") if t.strip()]
    ai_builds = [b.strip() for b in args.ai_builds.split(",") if b.strip()]
    opp_race_name = RACE_MAP[args.opp_race.strip().lower()].name
    sweep_vals = _parse_sweep_spec(args.sweep)
    forced_openings = (
        [o.strip() for o in args.openings.split(",") if o.strip()]
        if args.openings
        else []
    )
    parsed_opp_openings: list[tuple[str, str]] = []
    if args.opp_openings:
        for tok in args.opp_openings.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                r_tok, o_tok = tok.split(":", 1)
                parsed_opp_openings.append(
                    (RACE_MAP[r_tok.strip().lower()].name, o_tok.strip())
                )
            else:
                parsed_opp_openings.append((opp_race_name, tok))

    default_v2_openings = {
        "Protoss": "MacroProtoss",
        "Terran": "CloakBanshee",
        "Zerg": "MacroLingHydra",
    }

    jobs: list[dict[str, Any]] = []
    for race in races:
        base_knobs = copy.deepcopy(sim_knobs.get(race) or MacroKnobs(race=race).__dict__)
        variants: list[tuple[str, dict[str, Any], Optional[str]]] = []
        if sweep_vals and args.mode == "param-bot":
            for fname, fval in sweep_vals:
                kd = copy.deepcopy(base_knobs)
                kd[fname] = fval
                variants.append((f"{fname}={fval}", kd, default_v2_openings.get(race)))
        elif args.mode == "standalone-v2":
            op_list = forced_openings or [default_v2_openings.get(race, "")]
            for op in op_list:
                variants.append((op or "auto", base_knobs, op or None))
        else:
            variants.append(("sim_winner", base_knobs, default_v2_openings.get(race)))

        if args.opp_mode == "standalone-v2":
            opp_specs = (
                parsed_opp_openings
                if parsed_opp_openings
                else CHEESE_SUITES.get(race, [(opp_race_name, default_v2_openings.get(opp_race_name, ""))])
            )
            for opp_r, opp_op in opp_specs:
                opp_label = f"{opp_r[0]}:{opp_op}"
                for tag, kd, my_op in variants:
                    jobs.append(
                        {
                            "mode": args.mode,
                            "opp_mode": "standalone-v2",
                            "race": race,
                            "opp_race": opp_r,
                            "opp_opening": opp_op,
                            "ai_build": opp_label,
                            "difficulty": "Bot",
                            "map": map_name,
                            "game_step": args.game_step,
                            "knobs": kd,
                            "knobs_tag": tag,
                            "opening": my_op,
                        }
                    )
        else:
            for bld in ai_builds:
                for tag, kd, my_op in variants:
                    jobs.append(
                        {
                            "mode": args.mode,
                            "opp_mode": "ai",
                            "race": race,
                            "opp_race": opp_race_name,
                            "opp_opening": None,
                            "ai_build": bld,
                            "difficulty": args.difficulty,
                            "map": map_name,
                            "game_step": args.game_step,
                            "knobs": kd,
                            "knobs_tag": tag,
                            "opening": my_op,
                        }
                    )

    eff_workers = _resolve_workers(args.workers, args.opp_mode)

    if args.dry_run:
        n_w = max(1, min(eff_workers, len(jobs)))
        buckets = _schedule_into_worker_buckets(jobs, n_w)
        max_per_w = max((len(b) for b in buckets), default=0)
        est_fast = sum(
            sum(
                1
                for i in range(1, len(b))
                if b[i].get("opp_mode", "ai") == "ai"
                and _match_key(b[i]) == _match_key(b[i - 1])
            )
            for b in buckets
        )
        print(
            f"[DRY-RUN] {len(jobs)} jobs across {len(buckets)} worker(s) "
            f"(max {max_per_w}/worker, ~{est_fast} RequestRestartGame hits | "
            f"mode={args.mode}, opp_mode={args.opp_mode}, map={map_name}, cutoff={args.time_limit}s, step={args.game_step})"
        )
        for bi, b in enumerate(buckets):
            summary = [f"{j['race']}:{j['knobs_tag']} vs {j['ai_build']}" for j in b]
            print(f"  worker-{bi}: {summary}")
        return

    t0 = time.time()
    plat_lbl = "Linux Headless SC2" if _sc2_paths.PF == "Linux" else f"{_sc2_paths.PF} SC2"
    print(
        f"[macro_verify | {plat_lbl}] {len(jobs)} games (cutoff={args.time_limit}s, "
        f"step={args.game_step}) across {min(eff_workers, len(jobs))} persistent worker(s) on {map_name}..."
    )

    all_records = _run_jobs_parallel(
        jobs,
        workers=eff_workers,
        small_window=args.small_window,
        time_limit=args.time_limit,
        recycle_every=args.recycle_every,
        stagger_sec=args.stagger_sec,
    )

    # Optional Multi-Fidelity Step-2 Confirmation at finer game_step (e.g. 4)
    confirm_records: list[dict[str, Any]] = []
    if args.verify_top_step > 0 and args.verify_top_step != args.game_step:
        # Pick best knobs_tag per race by average (minerals+gas+army) among surviving runs
        best_tag_by_race: dict[str, str] = {}
        for race in races:
            by_tag: dict[str, list[float]] = defaultdict(list)
            for rec in all_records:
                if rec["job"]["race"] == race:
                    f = rec["final"]
                    val = (
                        f["minerals_mined"] + f["gas_mined"] + 0.7 * f["army_value"]
                        if rec["survived_5m"]
                        else 0.0
                    )
                    by_tag[rec["knobs_tag"]].append(val)
            if by_tag:
                best_tag_by_race[race] = max(
                    by_tag, key=lambda t: sum(by_tag[t]) / len(by_tag[t])
                )

        confirm_jobs: list[dict[str, Any]] = []
        for j in jobs:
            if j["knobs_tag"] == best_tag_by_race.get(j["race"]):
                cj = copy.deepcopy(j)
                cj["game_step"] = args.verify_top_step
                cj["knobs_tag"] = f"{j['knobs_tag']}@step{args.verify_top_step}"
                confirm_jobs.append(cj)

        if confirm_jobs:
            print(
                f"\n[Multi-Fidelity] Re-verifying {len(confirm_jobs)} winner(s) at game_step={args.verify_top_step}..."
            )
            confirm_records = _run_jobs_parallel(
                confirm_jobs,
                workers=eff_workers,
                small_window=args.small_window,
                time_limit=args.time_limit,
                recycle_every=args.recycle_every,
                stagger_sec=args.stagger_sec,
            )

    elapsed = round(time.time() - t0, 1)
    combined = all_records + confirm_records
    fast_cnt = sum(1 for r in combined if r.get("fast_restart"))
    rate_gpm = len(combined) / max(elapsed / 60.0, 1e-3)

    print(f"\n{'=' * 116}")
    print(
        f" {plat_lbl.upper()} RESULTS | {len(combined)} games in {elapsed}s "
        f"({rate_gpm:.1f} games/min | {fast_cnt} via RequestRestartGame)"
    )
    print(f"{'=' * 116}")
    print(
        f" {'Race':<7} {'Variant/Opening':<18} {'Opponent':<20} {'Res':<7} {'Surv':>4} {'Wrk':>4} {'WLst':>4} "
        f"{'Base':>4} {'MinMined':>8} {'GasMined':>8} {'ArmyVal':>7} {'BlkS':>5} {'WallS':>5}"
    )
    for rec in sorted(combined, key=lambda r: (r["job"]["race"], r["job"]["ai_build"], r["knobs_tag"])):
        f = rec["final"]
        print(
            f" {rec['job']['race']:<7} {rec['knobs_tag'][:18]:<18} {rec['job']['ai_build'][:20]:<20} "
            f"{rec['result'][:7]:<7} {'YES' if rec['survived_5m'] else 'NO':>4} {f['workers']:>4d} "
            f"{f['workers_lost']:>4d} {f['bases_ready']:>4d} {f['minerals_mined']:>8.0f} "
            f"{f['gas_mined']:>8.0f} {f['army_value']:>7.0f} "
            f"{f['supply_blocked_sec']:>5.1f} {rec['wall_sec']:>5.1f}"
        )
        if args.show_checkpoints and rec.get("checkpoints"):
            cp_str = " | ".join(
                f"{c['time_sec']//60}m:{c['workers']}w/{c['bases_ready']}b/{c['army_value']:.0f}A/{c['workers_lost']}wl"
                for c in rec["checkpoints"]
            )
            print(f"    checkpoints: {cp_str}")

    payload: dict[str, Any] = {
        "platform": plat_lbl,
        "elapsed_sec": elapsed,
        "games_per_min": round(rate_gpm, 1),
        "fast_restarts": fast_cnt,
        "map": map_name,
        "records": combined,
    }

    if args.calibrate and sim_knobs:
        cal_fit = _fit_calibration(all_records, sim_knobs)
        cal_path = Path(args.calibrate_out)
        _atomic_write_json(cal_path, cal_fit)
        payload["calibration_fit"] = cal_fit
        print(f"\n[Calibration] Saved empirical fit -> {cal_path} (scale={cal_fit['fitted_scale']})")

    out_path = Path(args.out)
    _atomic_write_json(out_path, payload)
    print(f"[Saved] Verification report -> {out_path}")


if __name__ == "__main__":
    main()
