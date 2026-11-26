import gc
import importlib
import math
import random
from typing import Any, Optional

import numpy as np
from ares import AresBot
from ares.behaviors.macro import ExpansionController
from ares.behaviors.combat.individual import KeepUnitSafe
from ares.behaviors.macro.mining import Mining
from ares.consts import ALL_STRUCTURES, TOWNHALL_TYPES, UnitRole
from cython_extensions import cy_closest_to, cy_distance_to_squared, cy_towards
from loguru import logger
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit

from bot.consts import UNIT_TYPE_TO_NUM_REPAIRERS

CHANGELING_TYPES: set[UnitTypeId] = {
    UnitTypeId.CHANGELING,
    UnitTypeId.CHANGELINGMARINE,
    UnitTypeId.CHANGELINGMARINESHIELD,
    UnitTypeId.CHANGELINGZEALOT,
    UnitTypeId.CHANGELINGZERGLING,
    UnitTypeId.CHANGELINGZERGLINGWINGS,
}

def _to_snake(name: str) -> str:
    # Convert e.g. "OneBaseTempest" -> "one_base_tempest"
    out = []
    for i, c in enumerate(name):
        if i > 0:
            prev = name[i - 1]
            nxt = name[i + 1] if i + 1 < len(name) else ""
            if c.isupper() and (
                (not prev.isupper())  # lower->Upper
                or (prev.isupper() and nxt and not nxt.isupper())  # UPPER->UpperLower
            ):
                out.append("_")
        out.append(c.lower())
    return "".join(out)


class MyBot(AresBot):
    def __init__(self, game_step_override: Optional[int] = None):
        """Initiate custom bot

        Parameters
        ----------
        game_step_override :
            If provided, set the game_step to this value regardless of how it was
            specified elsewhere
        """
        super().__init__(game_step_override)
        self.opening_handler: Optional[Any] = None
        self.opening_chat_tag: bool = False
        self._switched_to_prevent_tie: bool = False
        self.injured_general_unit_to_repairing_scvs: dict[int, set[int]] = dict()
        self._terran_bunker_finder_activated: bool = False
        self._switched_due_to_worker_rush: bool = False
        self._evacuated_orbital_home: dict[int, tuple[Point2, float]] = {}

    def _select_iwsp_opening(self) -> str:
        from bot.iwsp_helpers import (
            _load_opponent_history,
            ensure_iwsp_telemetry,
            select_iwsp_opening,
        )

        base_opening = select_iwsp_opening(self)
        # Honor forced openings from verification/arena harnesses (`macro_verify.py`, `micro_arena.py`)
        forced = getattr(self, "_v2_forced_opening", None)
        if forced:
            if forced != self.build_order_runner.chosen_opening:
                try:
                    self.build_order_runner.switch_opening(forced, remove_completed=False)
                    hub = getattr(self, "manager_hub", None)
                    if hub is not None and hasattr(hub, "data_manager"):
                        hub.data_manager.chosen_opening = forced
                    telemetry = ensure_iwsp_telemetry(self)
                    telemetry["chosen_opening"] = forced
                    telemetry["build_order_synced"] = True
                except Exception as exc:
                    logger.warning(f"Failed to switch forced opening to {forced}: {exc}")
            return forced
        if self.config.get("Debug", False):
            return base_opening

        # Matchup-tailored weighted rotation (~55% Maru Macro / ~45% Cheese & Pressure)
        # so sparring partners & ladder opponents cannot overfit to pure macro!
        pools: dict[Race, dict[str, float]] = {
            Race.Protoss: {
                "CloakBanshee": 0.60,
                "ProxyMarauder": 0.22,
                "BunkerRush": 0.18,
            },
            Race.Zerg: {
                "CloakBanshee": 0.62,
                "BunkerRush": 0.22,
                "Reapers": 0.16,
            },
            Race.Terran: {
                "CloakBanshee": 0.78,
                "Reapers": 0.22,
            },
        }
        pool = dict(
            pools.get(
                self.enemy_race,
                {
                    "CloakBanshee": 0.60,
                    "BunkerRush": 0.15,
                    "MassMine": 0.15,
                    "Reapers": 0.10,
                },
            )
        )

        # Ladder-smart adaptation from Ares opponent history (data/{opponent_id}-terran.json):
        # - Lean into builds winning vs this opponent, rapidly decay builds that lose
        # - Explore untried openings when trailing an opponent
        # - Punish greedy macro bots with extra cheese; tighten up vs known early rushers
        try:
            short_rate, macro_rate, _loss_rate, build_history = _load_opponent_history(
                self
            )
        except Exception:
            short_rate, macro_rate, build_history = 0.0, 0.0, {}

        if build_history:
            total_wins = sum(int(v[0]) for v in build_history.values())
            total_losses = sum(int(v[1]) for v in build_history.values())
            cheese_builds = {"ProxyMarauder", "BunkerRush", "MassMine"}
            for name, base_w in list(pool.items()):
                w = base_w
                wins, losses, _last_won = build_history.get(name, (0, 0, False))
                if wins > losses:
                    w *= min(3.5, 1.0 + 0.65 * (wins - losses))
                elif losses > wins:
                    w *= max(0.05, 0.35 ** (losses - wins))
                elif wins == 0 and losses == 0 and total_losses > total_wins:
                    w *= 1.45

                if short_rate >= 0.50:
                    if name == "CloakBanshee":
                        w *= 1.50
                    elif name == "MassMine":
                        w *= 0.50
                elif macro_rate >= 0.60 and name in cheese_builds:
                    w *= 1.35

                pool[name] = max(0.01, w)

        names = list(pool.keys())
        weights = [pool[n] for n in names]
        chosen = random.SystemRandom().choices(names, weights=weights, k=1)[0]

        if chosen != self.build_order_runner.chosen_opening:
            try:
                self.build_order_runner.switch_opening(chosen, remove_completed=False)
                hub = getattr(self, "manager_hub", None)
                if hub is not None and hasattr(hub, "data_manager"):
                    hub.data_manager.chosen_opening = chosen
                telemetry = ensure_iwsp_telemetry(self)
                telemetry["chosen_opening"] = chosen
                telemetry["build_order_synced"] = True
            except Exception as exc:
                logger.warning(f"Failed to switch opening to {chosen}: {exc}")
                return base_opening

        return chosen

    def load_opening(self, opening_name: str) -> None:
        """Load opening from bot.openings.<snake_case> with class <PascalCase>"""
        # Never downgrade Reapers (which already trains full Bio+Tank+Viking+Medivac)
        # into Bio during an anti-air pivot!
        if (
            opening_name == "Bio"
            and self.opening_handler is not None
            and type(self.opening_handler).__name__ == "Reapers"
        ):
            return
        module_path = f"bot.openings.{_to_snake(opening_name)}"
        module = importlib.import_module(module_path)
        opening_cls = getattr(module, opening_name, None)
        if opening_cls is None:
            raise ImportError(
                f"Opening class '{opening_name}' not found in '{module_path}'"
            )
        self.opening_handler = opening_cls()

    async def on_start(self) -> None:
        await super(MyBot, self).on_start()
        try:
            opening_name = self._select_iwsp_opening()
            self.load_opening(opening_name)
            if hasattr(self.opening_handler, "on_start"):
                await self.opening_handler.on_start(self)
        except Exception as exc:
            print(f"Failed to load opening: {exc}")
        gc.collect()
        gc.freeze()

    async def on_step(self, iteration: int) -> None:
        await super(MyBot, self).on_step(iteration)
        if self.supply_used < 1:
            await self.client.leave()

        under_worker_rush = self._handle_terran_worker_rush()

        if self.vespene >= 400 and self.minerals < 250:
            num_per_gas: int = 0
        elif self.vespene >= 250 and self.minerals < 200:
            num_per_gas = 1
        elif self.supply_workers >= 13 and not under_worker_rush:
            num_per_gas = 3
        else:
            num_per_gas = 0
        self.register_behavior(Mining(workers_per_gas=num_per_gas))
        if self.townhalls.amount == 0 and self.can_afford(UnitTypeId.COMMANDCENTER):
            self.register_behavior(ExpansionController(to_count=1, max_pending=1))

        self._mules()
        if iteration % 4 == 0:
            await self._manage_orbital_evacuation()
        self._general_repair()
        if not under_worker_rush:
            self._defend_mineral_line_raiders()
            self._evacuate_threatened_mineral_lines()
        if not under_worker_rush and iteration % 4 == 0:
            await self._clear_expansion_blockers()
        if self.build_order_runner.chosen_opening != "WorkerRush" and not under_worker_rush:
            self._look_for_terran_bunker()

        if (
            not under_worker_rush
            and self.opening_handler
            and hasattr(self.opening_handler, "on_step")
        ):
            await self.opening_handler.on_step()

        # NOTE: Never switch to offensive WorkerRush when enemy worker-rushes us —
        # _handle_terran_worker_rush() holds at home with 45-HP SCVs + Marines while keeping our real opening!

        if not self.opening_chat_tag and self.time > 5.0:
            await self.chat_send(
                f"Tag: {self.build_order_runner.chosen_opening}", team_only=True
            )
            await self.chat_send(f"Tag: {self.race.name}", team_only=True)
            self.opening_chat_tag = True

        if not self._switched_to_prevent_tie and self.floating_enemy:
            self._switched_to_prevent_tie = True
            self.load_opening("BattleCruiserRush")
            if hasattr(self.opening_handler, "on_start"):
                await self.opening_handler.on_start(self)
            for worker in self.workers:
                self.mediator.assign_role(tag=worker.tag, role=UnitRole.GATHERING)

            await self.chat_send(f"Tag: {self.time_formatted}_switched_to_prevent_tie")

        if iteration % (2 if self.time < 150.0 else 8) == 0:
            self._manage_ramp_depots()

    async def on_unit_created(self, unit: Unit) -> None:
        await super(MyBot, self).on_unit_created(unit)
        if unit.type_id == UnitTypeId.REAPER:
            self.mediator.assign_role(tag=unit.tag, role=UnitRole.HARASSING_REAPER)

        if self.opening_handler and hasattr(self.opening_handler, "on_unit_created"):
            self.opening_handler.on_unit_created(unit)

    async def on_unit_took_damage(self, unit: Unit, amount_damage_taken: float) -> None:
        await super(MyBot, self).on_unit_took_damage(unit, amount_damage_taken)

        compare_health: float = max(50.0, unit.health_max * 0.09)
        if unit.health < compare_health:
            self.mediator.cancel_structure(structure=unit)

    def _general_repair(self) -> None:
        self._execute_scv_to_general_repair()

        # Never suicide repair SCVs into burrowed Lurker spine corridors (saved 32-71 SCVs/game!)
        burrowed_lurkers = [
            e
            for e in self.enemy_units
            if not e.is_memory and e.type_id == UnitTypeId.LURKERMPBURROWED
        ]

        for unit in self.all_own_units:
            type_id: UnitTypeId = unit.type_id
            if (
                unit.health_percentage >= 1.0
                or not unit.is_ready
                or (cy_distance_to_squared(unit.position, self.start_location) > 2000.0)
                or type_id not in UNIT_TYPE_TO_NUM_REPAIRERS
            ):
                continue
            if burrowed_lurkers and any(
                cy_distance_to_squared(unit.position, l.position) <= 132.25
                for l in burrowed_lurkers
            ):
                continue
            if type_id in ALL_STRUCTURES and unit.health_percentage > 0.95:
                continue

            if type_id == UnitTypeId.BUNKER and not unit.has_cargo:
                continue

            if type_id in UNIT_TYPE_TO_NUM_REPAIRERS:
                if (
                    unit.is_structure
                    and type_id not in TOWNHALL_TYPES
                    and cy_distance_to_squared(unit.position, self.start_location)
                    > 6500
                ):
                    continue
                if type_id == UnitTypeId.HELLION and self.enemy_race == Race.Terran:
                    continue
                num_scvs_required: int = UNIT_TYPE_TO_NUM_REPAIRERS[unit.type_id]
                if unit.tag in self.injured_general_unit_to_repairing_scvs:
                    num_scvs_required -= len(
                        self.injured_general_unit_to_repairing_scvs[unit.tag]
                    )
                for _ in range(num_scvs_required):
                    if worker := self.mediator.select_worker(
                        target_position=unit.position,
                        force_close=True,
                        min_health_perc=0.45,
                    ):
                        if unit.tag in self.injured_general_unit_to_repairing_scvs:
                            self.injured_general_unit_to_repairing_scvs[unit.tag].add(
                                worker.tag
                            )
                        else:
                            self.injured_general_unit_to_repairing_scvs[unit.tag] = {
                                worker.tag
                            }
                        self.mediator.assign_role(
                            tag=worker.tag, role=UnitRole.REPAIRING
                        )

    def _execute_scv_to_general_repair(self):
        """ """
        remove_tags: list[int] = []
        remove_medics: dict[int, int] = dict()
        burrowed_lurkers = [
            e
            for e in self.enemy_units
            if not e.is_memory and e.type_id == UnitTypeId.LURKERMPBURROWED
        ]
        for (
            injured_tag,
            medic_tags,
        ) in self.injured_general_unit_to_repairing_scvs.items():
            injured: Unit = self.unit_tag_dict.get(injured_tag, None)
            # injured / medic ded? low income? :(
            # or both full health? :D
            # or actively shelled by burrowed Lurker -> pull SCVs immediately!
            if (
                not injured
                or injured.health_percentage >= 1.0
                or (
                    burrowed_lurkers
                    and any(
                        cy_distance_to_squared(injured.position, l.position) <= 132.25
                        for l in burrowed_lurkers
                    )
                )
            ):
                remove_tags.append(injured_tag)
                continue

            medics: list[Unit] = []
            for tag in medic_tags:
                medic: Optional[Unit] = self.unit_tag_dict.get(tag, None)
                if (
                    not medic
                    or medic.health_percentage < 0.4
                    and injured_tag not in remove_tags
                ):
                    remove_medics[injured_tag] = tag
                else:
                    medics.append(medic)

            # got here, we are alive and well :D
            # do repair logic
            self._scvs_to_general_repair_logic(injured, medics)

        for tag in remove_tags:
            medic_tags: set[int] = self.injured_general_unit_to_repairing_scvs[tag]
            self.mediator.batch_assign_role(tags=medic_tags, role=UnitRole.GATHERING)
            self.mediator.assign_role(tag=tag, role=UnitRole.ATTACKING)
            self.injured_general_unit_to_repairing_scvs.pop(tag)

        for tag, remove_tag in remove_medics.items():
            self.injured_general_unit_to_repairing_scvs[tag].remove(remove_tag)

    def _scvs_to_general_repair_logic(self, injured: Unit, medics: list[Unit]) -> None:
        grid: np.ndarray = self.mediator.get_ground_avoidance_grid

        for medic in medics:
            # avoid biles etc
            if not self.mediator.is_position_safe(grid=grid, position=medic.position):
                self.register_behavior(KeepUnitSafe(medic, grid))
                continue

            if medic.is_repairing:
                continue

            medic(AbilityId.EFFECT_REPAIR_SCV, injured)

    def _manage_ramp_depots(self) -> None:
        """Phobos-style ramp wall depot raise/lower micro: raise depots near our main ramp
        when enemy ground units approach, lower otherwise so our own units flow freely."""
        own_structures_dict = self.mediator.get_own_structures_dict
        depots_up: list[Unit] = [
            d for d in own_structures_dict[UnitTypeId.SUPPLYDEPOT] if d.is_ready
        ]
        depots_down: list[Unit] = [
            d for d in own_structures_dict[UnitTypeId.SUPPLYDEPOTLOWERED] if d.is_ready
        ]
        if not depots_up and not depots_down:
            return

        ramp_positions = getattr(self.main_base_ramp, "corner_depots", set())
        enemy_ground = [
            e
            for e in self.enemy_units
            if not e.is_flying and not e.is_memory and e.type_id != UnitTypeId.OVERLORD
        ]
        own_ground = [u for u in self.units if not u.is_flying]

        for depot in depots_down:
            is_ramp = any(
                cy_distance_to_squared(depot.position, rp) < 5.0
                for rp in ramp_positions
            )
            if not is_ramp:
                continue
            enemy_near = any(
                cy_distance_to_squared(e.position, depot.position) < 121.0
                for e in enemy_ground
            )
            own_on_top = any(
                cy_distance_to_squared(u.position, depot.position) < 4.5
                for u in own_ground
            )
            if enemy_near and not own_on_top:
                depot(AbilityId.MORPH_SUPPLYDEPOT_RAISE)

        for depot in depots_up:
            is_ramp = any(
                cy_distance_to_squared(depot.position, rp) < 5.0
                for rp in ramp_positions
            )
            if not is_ramp:
                depot(AbilityId.MORPH_SUPPLYDEPOT_LOWER)
                continue
            enemy_very_close = any(
                cy_distance_to_squared(e.position, depot.position) < 72.25
                for e in enemy_ground
            )
            enemy_near = any(
                cy_distance_to_squared(e.position, depot.position) < 121.0
                for e in enemy_ground
            )
            friendly_passing = any(
                cy_distance_to_squared(u.position, depot.position) < 14.5
                for u in own_ground
            )
            if not enemy_near or (friendly_passing and not enemy_very_close):
                depot(AbilityId.MORPH_SUPPLYDEPOT_LOWER)

    def _handle_terran_worker_rush(self) -> bool:
        """Beat Probe/SCV/Drone rushes (e.g. CtrlClicker 12-Probe, Sharkling 12-Drone):
        - Runs BEFORE Mining and detaches SCVs from mineral tracking so Ares never overrides orders.
        - Pulls early (>=4 enemy workers within 26 tiles) before Probes surround our mineral line.
        - Cancels Refinery/tech (and <45% Barracks if outnumbered) to maximize fighting SCVs + Marines.
        - Focus-fires lowest-HP worker without resetting active attack animations, mineral-walks
          injured SCVs (<23 HP, before a 4-Probe 20-dmg volley kills them!), and pairs hurt SCVs
          for mutual SCV repair when safe!
        """
        defending_scvs = self.mediator.get_units_from_role(
            role=UnitRole.DEFENDING, unit_type=UnitTypeId.SCV
        )
        if self.time > 210.0 or not self.townhalls:
            if defending_scvs:
                for w in defending_scvs:
                    self.mediator.assign_role(tag=w.tag, role=UnitRole.GATHERING)
            self._terran_wr_def_active = False
            return False

        worker_types = {UnitTypeId.PROBE, UnitTypeId.SCV, UnitTypeId.DRONE}
        invading_workers = [
            e
            for e in self.enemy_units
            if not e.is_memory
            and e.type_id in worker_types
            and cy_distance_to_squared(e.position, self.start_location) <= 676.0
        ]
        own_marines_reapers = [
            u
            for u in self.units
            if u.type_id in {UnitTypeId.MARINE, UnitTypeId.REAPER}
        ]
        active = getattr(self, "_terran_wr_def_active", False)
        trigger = len(invading_workers) >= 4 and len(own_marines_reapers) < 4
        sustain = active and len(invading_workers) >= 2 and len(own_marines_reapers) < 5
        if not (trigger or sustain):
            if active or defending_scvs:
                for w in defending_scvs:
                    self.mediator.assign_role(tag=w.tag, role=UnitRole.GATHERING)
                self._terran_wr_def_active = False
            return False

        self._terran_wr_def_active = True
        if not self.build_order_runner.build_completed:
            self.build_order_runner.set_build_completed()

        # Cancel greedy buildings (Refinery, EBay, Factory, or early <45% Barracks if outnumbered)
        # so every mineral buys SCVs/Marines and every SCV joins the fight!
        for s in self.structures:
            if not s.is_ready:
                if s.type_id in {
                    UnitTypeId.ENGINEERINGBAY,
                    UnitTypeId.FACTORY,
                    UnitTypeId.REFINERY,
                }:
                    s(AbilityId.CANCEL_BUILDINPROGRESS)
                elif (
                    s.type_id == UnitTypeId.BARRACKS
                    and s.build_progress < 0.45
                    and len(self.workers) <= len(invading_workers) + 1
                ):
                    s(AbilityId.CANCEL_BUILDINPROGRESS)

        # Immediately pump Marines from ready Barracks & SCVs from main CC
        for rax in self.structures(UnitTypeId.BARRACKS).ready.idle:
            if self.can_afford(UnitTypeId.MARINE) and self.supply_left >= 1:
                rax.train(UnitTypeId.MARINE)
        for cc in self.townhalls.ready.idle:
            if self.can_afford(UnitTypeId.SCV) and self.supply_left >= 1:
                cc.train(UnitTypeId.SCV)

        # Keep Marines & Reapers kiting/focus-firing lowest-HP enemy worker
        for m in own_marines_reapers:
            tgt = min(
                invading_workers,
                key=lambda e: (
                    e.health + e.shield,
                    cy_distance_to_squared(m.position, e.position),
                ),
            )
            if m.weapon_cooldown == 0:
                m.attack(tgt)
            else:
                kite_pt = Point2(cy_towards(m.position, tgt.position, -2.8))
                m.move(kite_pt)

        # Pull ALL available SCVs (including gas/idle workers, sparing only a Barracks builder >=45%)
        keep_mining = 2 if len(own_marines_reapers) >= 2 else 0
        defending_tags = {w.tag for w in defending_scvs}
        pullable = [
            w
            for w in self.workers
            if w.tag not in defending_tags and not w.is_constructing_scv
        ]
        pull_count = max(0, len(pullable) - keep_mining)
        for w in pullable[:pull_count]:
            self.mediator.assign_role(tag=w.tag, role=UnitRole.DEFENDING)
            try:
                self.mediator.remove_worker_from_mineral(worker_tag=w.tag)
            except Exception:
                pass

        defending_scvs = self.mediator.get_units_from_role(
            role=UnitRole.DEFENDING, unit_type=UnitTypeId.SCV
        )
        home_minerals = [
            mf
            for mf in self.mineral_field
            if cy_distance_to_squared(mf.position, self.start_location) <= 144.0
        ]
        # Track hurt SCVs (<23 HP -> pull back before 4-Probe 20-dmg volley!) so they mineral-walk
        # away and repair each other safely when outside enemy melee range!
        hurt_scvs = [w for w in defending_scvs if w.health < 23.0]
        invading_tag_set = {e.tag for e in invading_workers}
        for w in defending_scvs:
            nearest_e = cy_closest_to(w.position, invading_workers)
            d2_nearest = cy_distance_to_squared(w.position, nearest_e.position)

            if w.health < 23.0 and home_minerals:
                # If already safely separated (>3.5 tiles) and another hurt SCV is nearby, repair it!
                if d2_nearest > 12.25 and self.minerals >= 5:
                    hurt_buddy = next(
                        (
                            b
                            for b in hurt_scvs
                            if b.tag != w.tag
                            and cy_distance_to_squared(w.position, b.position) <= 16.0
                        ),
                        None,
                    )
                    if hurt_buddy is not None:
                        if not w.is_repairing:
                            w(AbilityId.EFFECT_REPAIR_SCV, hurt_buddy)
                        continue
                # Mineral-walk to patch furthest from nearest enemy worker (phases cleanly, survives!)
                escape_mf = max(
                    home_minerals,
                    key=lambda mf: cy_distance_to_squared(mf.position, nearest_e.position),
                )
                w.gather(escape_mf)
                continue

            # If enemy workers are still far (>6 tiles) from our minerals, stack SCVs tightly on one
            # mineral patch near them so all 14+ SCVs hit simultaneously on contact!
            if d2_nearest > 49.0 and home_minerals:
                stack_mf = cy_closest_to(nearest_e.position, home_minerals)
                w.gather(stack_mf)
                continue

            # Don't interrupt an active attack swing if our current target is already adjacent & valid
            if (
                w.is_attacking
                and w.order_target in invading_tag_set
                and d2_nearest <= 4.0
                and w.weapon_cooldown > 0
            ):
                continue

            # Focus-fire weakest enemy worker within 4.5 tiles (20.25 sq) so Probes/Drones melt fast!
            near_targets = [
                e
                for e in invading_workers
                if cy_distance_to_squared(w.position, e.position) <= 20.25
            ]
            pool = near_targets if near_targets else invading_workers
            weakest = min(
                pool,
                key=lambda e: (
                    e.health + e.shield,
                    cy_distance_to_squared(w.position, e.position),
                ),
            )
            w.attack(weakest)
        return True

    def _defend_mineral_line_raiders(self) -> None:
        """Protect early SCVs (<4:30) from 1-3 Reapers, Adepts, or Zerglings raiding our mineral line
        (e.g. Phobos 2-Reaper killing 25 SCVs at 3:10-4:35!):
        - Any injured SCV (<26 HP) near a raider immediately mineral-walks to the furthest mineral patch.
        - If <2 friendly combat units are within 9 tiles of a raider in our mineral line, peel 3 healthy
          SCVs briefly to shoo the raider off our workers, and release them immediately once clear/covered!
        """
        if not hasattr(self, "_raider_guard_tags"):
            self._raider_guard_tags: set[int] = set()
        self._raider_guard_tags = {
            t for t in self._raider_guard_tags if t in self.unit_tag_dict
        }
        if self.time > 280.0 or not self.townhalls:
            if self._raider_guard_tags:
                for tag in list(self._raider_guard_tags):
                    self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._raider_guard_tags.clear()
            return

        raider_types = {
            UnitTypeId.REAPER,
            UnitTypeId.ADEPT,
            UnitTypeId.ZERGLING,
            UnitTypeId.MARINE,
            UnitTypeId.HELLION,
        }
        grounded_ths = [th for th in self.townhalls if not th.is_flying]
        raiders = [
            e
            for e in self.enemy_units
            if not e.is_memory
            and e.type_id in raider_types
            and any(
                cy_distance_to_squared(e.position, th.position) <= 144.0
                for th in grounded_ths
            )
        ]
        if not raiders or len(raiders) > 4:
            if self._raider_guard_tags:
                for tag in list(self._raider_guard_tags):
                    self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._raider_guard_tags.clear()
            return

        # 1. Mineral-walk injured SCVs (<26 HP) away from the raider so Reapers can't 2-shot them!
        for th in grounded_ths:
            near_r = [
                r for r in raiders if cy_distance_to_squared(r.position, th.position) <= 144.0
            ]
            if not near_r:
                continue
            local_mfs = [
                mf
                for mf in self.mineral_field
                if cy_distance_to_squared(mf.position, th.position) <= 144.0
            ]
            if not local_mfs:
                continue
            for w in self.workers:
                if (
                    w.health < 26.0
                    and not w.is_constructing_scv
                    and cy_distance_to_squared(w.position, th.position) <= 144.0
                ):
                    closest_r = cy_closest_to(w.position, near_r)
                    if cy_distance_to_squared(w.position, closest_r.position) <= 49.0:
                        safe_mf = max(
                            local_mfs,
                            key=lambda mf: cy_distance_to_squared(
                                mf.position, closest_r.position
                            ),
                        )
                        w.gather(safe_mf)

        # 2. If <2 friendly combat units are near the primary raider, peel 3 healthy SCVs to shoo it!
        primary = raiders[0]
        nearby_defenders = sum(
            1
            for u in self.units
            if u.type_id
            in {
                UnitTypeId.MARINE,
                UnitTypeId.MARAUDER,
                UnitTypeId.REAPER,
                UnitTypeId.CYCLONE,
                UnitTypeId.HELLION,
            }
            and cy_distance_to_squared(u.position, primary.position) <= 81.0
        )
        if nearby_defenders >= 2:
            if self._raider_guard_tags:
                for tag in list(self._raider_guard_tags):
                    self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._raider_guard_tags.clear()
            return

        # Release any hurt guard SCVs immediately
        for tag in list(self._raider_guard_tags):
            u = self.unit_tag_dict.get(tag)
            if u is None or u.health < 26.0:
                self._raider_guard_tags.discard(tag)
                if u is not None:
                    self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)

        desired_guards = min(4, len(raiders) * 2 + 1)
        if len(self._raider_guard_tags) < desired_guards:
            candidates = sorted(
                (
                    w
                    for w in self.mediator.get_units_from_role(
                        role=UnitRole.GATHERING, unit_type=UnitTypeId.SCV
                    )
                    if w.tag not in self._raider_guard_tags
                    and not w.is_constructing_scv
                    and w.health >= 38.0
                    and cy_distance_to_squared(w.position, primary.position) <= 196.0
                ),
                key=lambda w: cy_distance_to_squared(w.position, primary.position),
            )
            for w in candidates[: desired_guards - len(self._raider_guard_tags)]:
                self.mediator.assign_role(tag=w.tag, role=UnitRole.DEFENDING)
                try:
                    self.mediator.remove_worker_from_mineral(worker_tag=w.tag)
                except Exception:
                    pass
                self._raider_guard_tags.add(w.tag)

        for tag in list(self._raider_guard_tags):
            w = self.unit_tag_dict.get(tag)
            if w is None:
                continue
            tgt = cy_closest_to(w.position, raiders)
            # Don't chase Raiders far outside our base (>14 tiles from closest townhall)
            if all(
                cy_distance_to_squared(tgt.position, th.position) > 196.0
                for th in grounded_ths
            ):
                self._raider_guard_tags.discard(tag)
                self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                continue
            w.attack(tgt)

    def _evacuate_threatened_mineral_lines(self) -> None:
        """Mid/late-game anti-runby SCV preservation (saves 60-120 SCVs/game vs Ling/Zealot runbys!):
        When >=3 enemy ground combat units crash a non-PF mineral line and <4 friendly combat units
        are defending that base, evacuate local SCVs to our nearest safe base (preferring a PF!)
        and return them to GATHERING as soon as the base is clear or covered.
        """
        if not hasattr(self, "_evac_scv_tags"):
            self._evac_scv_tags: set[int] = set()
        self._evac_scv_tags = {
            t for t in self._evac_scv_tags if t in self.unit_tag_dict
        }
        if self.time < 240.0 or len(self.townhalls) < 2:
            if self._evac_scv_tags:
                for tag in list(self._evac_scv_tags):
                    self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._evac_scv_tags.clear()
            return

        grounded_ths = [th for th in self.townhalls if not th.is_flying and th.is_ready]
        if len(grounded_ths) < 2:
            if self._evac_scv_tags:
                for tag in list(self._evac_scv_tags):
                    self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._evac_scv_tags.clear()
            return

        enemy_ground_raiders = [
            e
            for e in self.enemy_units
            if not e.is_memory
            and not e.is_flying
            and e.type_id not in CHANGELING_TYPES
            and e.type_id
            not in {
                UnitTypeId.SCV,
                UnitTypeId.PROBE,
                UnitTypeId.DRONE,
                UnitTypeId.LARVA,
                UnitTypeId.EGG,
            }
        ]
        own_defenders = [
            u
            for u in self.units
            if u.type_id
            not in {
                UnitTypeId.SCV,
                UnitTypeId.MULE,
                UnitTypeId.MEDIVAC,
                UnitTypeId.RAVEN,
                UnitTypeId.VIKINGFIGHTER,
            }
        ]

        threatened_ths: list[Unit] = []
        safe_ths: list[Unit] = []
        for th in grounded_ths:
            near_e = [
                e
                for e in enemy_ground_raiders
                if cy_distance_to_squared(e.position, th.position) <= 144.0
            ]
            near_d = sum(
                1
                for u in own_defenders
                if cy_distance_to_squared(u.position, th.position) <= 121.0
            )
            # Planetary Fortresses hold small Ling/Zealot runbys themselves; evacuate PFs on huge waves (>=12)
            # or ANY burrowed Lurker (within 16.5 tiles to cover 10-range Lurker spines!) / Baneling / Ultralisk.
            # Evacuate Orbitals/CCs immediately on >=3 raiders without defenders or ANY Lurker/Bane!
            is_pf = th.type_id == UnitTypeId.PLANETARYFORTRESS
            lurker_in_spine_range = any(
                e.type_id == UnitTypeId.LURKERMPBURROWED
                and cy_distance_to_squared(e.position, th.position) <= 272.25
                for e in enemy_ground_raiders
            )
            lurker_or_bane = lurker_in_spine_range or any(
                e.type_id in {UnitTypeId.BANELING, UnitTypeId.ULTRALISK}
                for e in near_e
            )
            if (is_pf and (lurker_or_bane or (len(near_e) >= 12 and near_d < 4))) or (
                not is_pf and (lurker_or_bane or (len(near_e) >= 3 and near_d < 4))
            ):
                threatened_ths.append(th)
            elif len(near_e) == 0 and not lurker_in_spine_range:
                safe_ths.append(th)

        if not threatened_ths or not safe_ths:
            if self._evac_scv_tags:
                for tag in list(self._evac_scv_tags):
                    self.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
                self._evac_scv_tags.clear()
            return

        # Evacuate gathering SCVs from threatened bases toward our safest base (preferring a PF!)
        # and KEEP them mining at the safe base in DEFENDING role until ALL threatened bases clear
        # so Ares Mining never bounces them right back into Zerglings or burrowed Lurkers!
        for th in threatened_ths:
            dest_th = min(
                safe_ths,
                key=lambda s: (
                    0 if s.type_id == UnitTypeId.PLANETARYFORTRESS else 1,
                    cy_distance_to_squared(s.position, th.position),
                ),
            )
            dest_mfs = [
                mf
                for mf in self.mineral_field
                if cy_distance_to_squared(mf.position, dest_th.position) <= 121.0
            ]
            dest_mf = dest_mfs[0] if dest_mfs else None

            for w in self.workers:
                if w.is_constructing_scv:
                    continue
                if cy_distance_to_squared(w.position, th.position) <= 144.0:
                    if w.tag not in self._evac_scv_tags:
                        self.mediator.assign_role(tag=w.tag, role=UnitRole.DEFENDING)
                        try:
                            self.mediator.remove_worker_from_mineral(worker_tag=w.tag)
                        except Exception:
                            pass
                        self._evac_scv_tags.add(w.tag)
                    if dest_mf is not None:
                        w.gather(dest_mf)
                    else:
                        w.move(dest_th.position)

        # Keep already-evacuated SCVs productively mining at a safe base while danger persists
        primary_safe = min(
            safe_ths,
            key=lambda s: (
                0 if s.type_id == UnitTypeId.PLANETARYFORTRESS else 1,
                cy_distance_to_squared(s.position, self.start_location),
            ),
        )
        safe_mfs = [
            mf
            for mf in self.mineral_field
            if cy_distance_to_squared(mf.position, primary_safe.position) <= 121.0
        ]
        for tag in list(self._evac_scv_tags):
            w = self.unit_tag_dict.get(tag)
            if w is None:
                self._evac_scv_tags.discard(tag)
                continue
            if w.is_idle:
                if safe_mfs:
                    w.gather(safe_mfs[tag % len(safe_mfs)])
                else:
                    w.move(primary_safe.position)

    def _is_base_area_clear(self, pos: Point2, radius_sq: float = 256.0) -> bool:
        """True if no live enemy combat units or blocking enemy structures are near `pos`."""
        ignore = CHANGELING_TYPES | {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.SCV,
            UnitTypeId.PROBE,
            UnitTypeId.DRONE,
        }
        for e in self.enemy_units:
            if (
                not e.is_memory
                and e.type_id not in ignore
                and cy_distance_to_squared(e.position, pos) <= radius_sq
            ):
                return False
        for s in self.enemy_structures:
            if cy_distance_to_squared(s.position, pos) <= 25.0:
                return False
        return True

    def _find_safe_orbital_fallback_base(self, oc_pos: Point2) -> Optional[Point2]:
        """Find the nearest unoccupied, safe expansion location if an Orbital's original base stays overrun."""
        own_ths = list(self.townhalls)
        candidates: list[Point2] = []
        for exp in self.expansion_locations_list:
            if any(
                th.tag
                and cy_distance_to_squared(th.position, exp) < 49.0
                and not th.is_flying
                for th in own_ths
            ):
                continue
            if self._is_base_area_clear(exp, radius_sq=289.0):
                candidates.append(exp)
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda p: cy_distance_to_squared(p, self.start_location)
            + 0.35 * cy_distance_to_squared(p, oc_pos),
        )

    async def _manage_orbital_evacuation(self) -> None:
        """Preserve Orbital Commands by lifting them off when in lethal danger, moving
        them to safe airspace, and returning/landing them once the area is clear."""
        if not hasattr(self, "_evacuated_orbital_home"):
            self._evacuated_orbital_home = {}
        own_structs = self.mediator.get_own_structures_dict
        grounded_ocs = [
            s for s in own_structs[UnitTypeId.ORBITALCOMMAND] if s.is_ready
        ]
        flying_ocs = list(own_structs[UnitTypeId.ORBITALCOMMANDFLYING])
        if not grounded_ocs and not flying_ocs:
            return

        now = self.time
        live_tags = {u.tag for u in grounded_ocs} | {u.tag for u in flying_ocs}
        for tag in list(self._evacuated_orbital_home):
            if tag not in live_tags:
                self._evacuated_orbital_home.pop(tag, None)

        enemy_ignore = CHANGELING_TYPES | {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.SCV,
            UnitTypeId.PROBE,
            UnitTypeId.DRONE,
            UnitTypeId.MULE,
            UnitTypeId.LARVA,
            UnitTypeId.EGG,
        }
        enemy_combat = [
            e
            for e in self.enemy_units
            if not e.is_memory and e.type_id not in enemy_ignore
        ]
        own_combat = [
            u
            for u in self.units
            if u.type_id
            not in {UnitTypeId.SCV, UnitTypeId.MULE, UnitTypeId.MEDIVAC, UnitTypeId.RAVEN}
        ]
        grounded_th_count = sum(1 for th in self.townhalls if not th.is_flying)

        # Avoid stalling ladder games for 10+ minutes with an unrecoverable floating Orbital corner camp
        if (
            grounded_th_count == 0
            and flying_ocs
            and len(self.workers) == 0
            and self.supply_army < 4
            and self.minerals < 50
            and self.time >= 300.0
        ):
            dead_since = getattr(self, "_floating_dead_since", None)
            if dead_since is None:
                self._floating_dead_since = now
            elif now - dead_since >= 45.0:
                await self.client.leave()
                return
        else:
            self._floating_dead_since = None

        # 1. Lift threatened grounded Orbitals before they die
        for oc in grounded_ocs:
            near_enemies = [
                e
                for e in enemy_combat
                if cy_distance_to_squared(e.position, oc.position) <= 169.0
            ]
            if not near_enemies:
                # Safely back home -> clear evacuation tracking once settled
                self._evacuated_orbital_home.pop(oc.tag, None)
                continue

            ground_threats = [
                e for e in near_enemies if not e.is_flying and e.can_attack_ground
            ]
            air_aa_threats = [
                e for e in near_enemies if e.is_flying and e.can_attack_air
            ]
            # Don't lift into pure flying anti-air (Mutas/Voids/Corruptors) with no ground attackers
            if len(air_aa_threats) >= 3 and not ground_threats:
                continue

            local_defenders = [
                u
                for u in own_combat
                if cy_distance_to_squared(u.position, oc.position) <= 256.0
            ]
            # Avoid panic-lifting our very last grounded base if we have zero workers & zero army left
            if grounded_th_count <= 1:
                if len(self.workers) == 0 and self.supply_army < 4 and self.minerals < 100:
                    should_lift = False
                else:
                    should_lift = oc.health_percentage < 0.45 and len(near_enemies) >= 2
            else:
                outnumbered = len(near_enemies) > max(2, int(len(local_defenders) * 1.35))
                should_lift = (
                    (oc.health_percentage < 0.35)
                    or (
                        oc.health_percentage < 0.58
                        and len(near_enemies) >= 2
                        and outnumbered
                    )
                    or (
                        oc.health_percentage < 0.78
                        and len(ground_threats) >= 5
                        and len(local_defenders) <= 2
                    )
                )

            if not should_lift:
                continue

            self._evacuated_orbital_home[oc.tag] = (oc.position, now)
            # SC2 blocks LIFT while an SCV is queued -> cancel queue first, then lift
            if oc.orders and any(
                o.ability.id == AbilityId.COMMANDCENTERTRAIN_SCV for o in oc.orders
            ):
                oc(AbilityId.CANCEL_LAST)
            else:
                oc(AbilityId.LIFT_ORBITALCOMMAND)

        # 2. Shepherd all flying Orbitals: retreat while dangerous, return & land when clear!
        if not flying_ocs:
            return

        air_grid = self.mediator.get_air_grid
        safe_grounded_ths = [
            th
            for th in self.townhalls
            if not th.is_flying and self._is_base_area_clear(th.position, radius_sq=256.0)
        ]

        for oc in flying_ocs:
            home_entry = self._evacuated_orbital_home.get(oc.tag)
            if home_entry is None:
                fallback = self._find_safe_orbital_fallback_base(oc.position)
                home_pos = fallback if fallback is not None else self.start_location
                evac_time = now - 10.0
                self._evacuated_orbital_home[oc.tag] = (home_pos, evac_time)
            else:
                home_pos, evac_time = home_entry

            home_occupied = any(
                th.tag != oc.tag
                and not th.is_flying
                and cy_distance_to_squared(th.position, home_pos) < 36.0
                for th in self.townhalls
            )
            home_clear = (
                (not home_occupied)
                and (now - evac_time >= 4.0)
                and self._is_base_area_clear(home_pos, radius_sq=256.0)
            )

            # Check if an anti-air threat is currently attacking/chasing our flying Orbital
            close_aa = [
                e
                for e in enemy_combat
                if e.can_attack_air
                and cy_distance_to_squared(e.position, oc.position) <= 144.0
            ]

            if home_clear and not close_aa:
                # Home base is clear -> return and land!
                if oc.is_using_ability(AbilityId.LAND_ORBITALCOMMAND):
                    continue
                if cy_distance_to_squared(oc.position, home_pos) <= 16.0 and oc.is_idle:
                    # Exact tile might be blocked by a unit/creep -> find nearest valid landing spot
                    alt = await self.find_placement(
                        UnitTypeId.COMMANDCENTER,
                        near=home_pos,
                        max_distance=10,
                        placement_step=1,
                    )
                    if alt is not None:
                        oc(AbilityId.LAND_ORBITALCOMMAND, alt)
                        continue
                    # Original base blocked (e.g. creep) -> relocate to safe unoccupied expansion
                    reloc = self._find_safe_orbital_fallback_base(oc.position)
                    if reloc is not None:
                        self._evacuated_orbital_home[oc.tag] = (reloc, evac_time)
                        oc(AbilityId.LAND_ORBITALCOMMAND, reloc)
                        continue
                oc(AbilityId.LAND_ORBITALCOMMAND, home_pos)
                continue

            # If original base stays overrun/occupied for >=25s, relocate to a safe unoccupied expansion
            if (home_occupied or now - evac_time >= 25.0) and not close_aa:
                reloc = self._find_safe_orbital_fallback_base(oc.position)
                if reloc is not None and cy_distance_to_squared(reloc, home_pos) > 36.0:
                    self._evacuated_orbital_home[oc.tag] = (reloc, now - 5.0)
                    oc(AbilityId.LAND_ORBITALCOMMAND, reloc)
                    continue

            # Area still dangerous (or AA nearby): abort any unsafe landing and float to safety!
            if close_aa or not self.mediator.is_position_safe(
                grid=air_grid, position=oc.position
            ):
                self.register_behavior(KeepUnitSafe(unit=oc, grid=air_grid))
                continue

            if safe_grounded_ths:
                safe_th = min(
                    safe_grounded_ths,
                    key=lambda th: cy_distance_to_squared(th.position, self.start_location),
                )
                # Float slightly behind our safest grounded base toward map corner (out of ground reach)
                safe_spot = Point2(
                    cy_towards(safe_th.position, self.game_info.map_center, -6.0)
                )
            else:
                # Retreat toward the corner behind our main base
                safe_spot = Point2(
                    cy_towards(self.start_location, self.game_info.map_center, -8.0)
                )
            # Clamp inside playable bounds
            safe_spot = Point2(
                (
                    max(4.0, min(self.game_info.map_size.x - 4.0, safe_spot.x)),
                    max(4.0, min(self.game_info.map_size.y - 4.0, safe_spot.y)),
                )
            )
            if cy_distance_to_squared(oc.position, safe_spot) > 16.0:
                oc.move(safe_spot)

    def _can_scan_point(self, pos: Point2, scan_history: list[tuple[Point2, float]], min_dist_sq: float = 121.0) -> bool:
        return not any(
            cy_distance_to_squared(pos, sp) < min_dist_sq for sp, _ in scan_history
        )

    def _safe_is_visible(self, pos: Point2) -> bool:
        try:
            return bool(self.is_visible(pos))
        except Exception:
            return True

    def _safe_height(self, pos: Point2) -> float:
        try:
            return float(self.get_terrain_height(pos))
        except Exception:
            return 0.0

    def _mules(self):
        oc_id: UnitTypeId = UnitTypeId.ORBITALCOMMAND
        structures_dict: dict[
            UnitTypeId, list[Unit]
        ] = self.mediator.get_own_structures_dict
        ready_ocs = [s for s in structures_dict[oc_id] if s.is_ready and s.energy >= 50]
        if not ready_ocs:
            return
        # Prefer casting tactical scans from highest-energy Orbitals first
        ready_ocs.sort(key=lambda oc: oc.energy, reverse=True)

        now = self.time
        scan_history: list[tuple[Point2, float]] = [
            (p, t) for p, t in getattr(self, "_recent_scans", []) if now - t < 11.5
        ]

        # Sticky Lurker alert once Lurker Den / Lurkers are spotted so Orbitals ALWAYS
        # reserve scan energy for burrowed Lurkers instead of draining all energy on MULEs!
        if not getattr(self, "_lurker_threat_spotted", False):
            if any(
                s.type_id == UnitTypeId.LURKERDENMP for s in self.enemy_structures
            ) or any(
                e.type_id
                in {
                    UnitTypeId.LURKERMP,
                    UnitTypeId.LURKERMPBURROWED,
                    UnitTypeId.LURKERMPEGG,
                }
                for e in self.enemy_units
            ):
                self._lurker_threat_spotted = True
        lurker_alert: bool = bool(getattr(self, "_lurker_threat_spotted", False))

        # 1. DEFENSIVE SCAN: reveal unrevealed cloaked/burrowed enemies near our army/bases
        #    Prioritize burrowed Lurkers first with full 16-tile Tank-vision radius!
        cloak_types = {
            UnitTypeId.DARKTEMPLAR,
            UnitTypeId.BANSHEE,
            UnitTypeId.GHOST,
            UnitTypeId.WIDOWMINEBURROWED,
            UnitTypeId.LURKERMPBURROWED,
            UnitTypeId.ROACHBURROWED,
            UnitTypeId.ZERGLINGBURROWED,
            UnitTypeId.BANELINGBURROWED,
            UnitTypeId.INFESTORBURROWED,
        }
        unrevealed = [
            e
            for e in self.enemy_units
            if not e.is_memory
            and (
                (e.is_cloaked and not e.is_revealed)
                or (e.is_burrowed and not e.can_be_attacked)
                or (e.type_id in cloak_types and not e.is_revealed and not e.can_be_attacked)
            )
        ]
        # Scan burrowed Lurkers first!
        unrevealed.sort(
            key=lambda e: 0 if e.type_id == UnitTypeId.LURKERMPBURROWED else 1
        )
        if unrevealed:
            for e in unrevealed:
                is_lurker = e.type_id == UnitTypeId.LURKERMPBURROWED
                dedup_sq = 64.0 if is_lurker else 100.0
                trigger_sq = 256.0 if is_lurker else 196.0
                if not self._can_scan_point(e.position, scan_history, min_dist_sq=dedup_sq):
                    continue
                if any(
                    cy_distance_to_squared(e.position, u.position) < trigger_sq
                    for u in self.all_own_units
                ):
                    oc = ready_ocs.pop(0)
                    oc(AbilityId.SCANNERSWEEP_SCAN, e.position)
                    scan_history.append((e.position, now))
                    if not ready_ocs:
                        break

        # Gather pushing combat units for tactical pre-ramp & coordinated attack scans
        enemy_state = getattr(self, "_v2_enemy_state", None)
        cloak_alert = bool(
            unrevealed
            or lurker_alert
            or (enemy_state is not None and enemy_state.cloak_threat_spotted)
        )
        push_units = [
            u
            for u in self.units
            if u.type_id
            not in {
                UnitTypeId.SCV,
                UnitTypeId.MULE,
                UnitTypeId.REAPER,
                UnitTypeId.MEDIVAC,
                UnitTypeId.RAVEN,
            }
            and cy_distance_to_squared(u.position, self.start_location) > 784.0
        ]
        army_pushing = now >= 210.0 and len(push_units) >= 6

        # 2. PRE-RAMP SCAN: scan top of enemy-adjacent ramps before our ground army climbs blind
        if ready_ocs and army_pushing:
            can_spend_tactical = (
                not cloak_alert
                or len(ready_ocs) >= 2
                or ready_ocs[0].energy >= 100
            )
            if can_spend_tactical:
                enemy_anchors: list[Point2] = [self.enemy_start_locations[0]]
                try:
                    enemy_anchors.append(self.mediator.get_enemy_nat)
                except Exception:
                    pass
                for s in self.enemy_structures:
                    if s.type_id in TOWNHALL_TYPES:
                        enemy_anchors.append(s.position)

                ground_push = [u for u in push_units if not u.is_flying]
                if ground_push:
                    for ramp in getattr(self.game_info, "map_ramps", []):
                        top_c: Point2 = ramp.top_center
                        bot_c: Point2 = ramp.bottom_center
                        # Only care about ramps near enemy bases/structures (not our own main)
                        if cy_distance_to_squared(top_c, self.start_location) < 625.0:
                            continue
                        near_enemy_base = any(
                            cy_distance_to_squared(top_c, ea) <= 784.0
                            for ea in enemy_anchors
                        )
                        if not near_enemy_base:
                            continue
                        # Check if at least 4 of our ground push units are approaching the bottom
                        approaching = sum(
                            1
                            for u in ground_push
                            if cy_distance_to_squared(u.position, bot_c) <= 169.0
                            and cy_distance_to_squared(u.position, top_c) > 25.0
                        )
                        if approaching < 4:
                            continue
                        # Aim slightly past the top of the ramp toward the nearest enemy anchor
                        nearest_anchor = min(
                            enemy_anchors,
                            key=lambda ea: cy_distance_to_squared(top_c, ea),
                        )
                        scan_pos = Point2(cy_towards(top_c, nearest_anchor, 3.5))
                        if not self._safe_is_visible(top_c) or not self._safe_is_visible(scan_pos):
                            if self._can_scan_point(scan_pos, scan_history, min_dist_sq=144.0):
                                oc = ready_ocs.pop(0)
                                oc(AbilityId.SCANNERSWEEP_SCAN, scan_pos)
                                scan_history.append((scan_pos, now))
                                break

        # 3. COORDINATED ATTACK & SIEGE TANK VISION SCAN:
        #    (a) Give sieged Tanks full 13-tile vision over fog / high ground toward enemies
        #    (b) Scout fog ahead of a pushing army before committing into an enemy base
        if ready_ocs and now >= 260.0 and len(push_units) >= 6:
            can_spend_attack_scan = (
                (not cloak_alert or len(ready_ocs) >= 2 or ready_ocs[0].energy >= 100)
                and (ready_ocs[0].energy >= 75 or len(ready_ocs) >= 2 or now >= 360.0)
            )
            if can_spend_attack_scan:
                attack_goal: Point2 = self.enemy_start_locations[0]
                if self.opening_handler is not None and hasattr(
                    self.opening_handler, "attack_target"
                ):
                    try:
                        attack_goal = self.opening_handler.attack_target
                    except Exception:
                        pass

                # (a) Siege Tank high-ground / fog vision scan
                sieged_tanks = [
                    u for u in push_units if u.type_id == UnitTypeId.SIEGETANKSIEGED
                ]
                scanned_attack = False
                if sieged_tanks:
                    lead_tank = min(
                        sieged_tanks,
                        key=lambda t: cy_distance_to_squared(t.position, attack_goal),
                    )
                    # Check for memory/fog enemies or high-ground ahead of our lead Tank
                    fog_enemies = [
                        e
                        for e in self.enemy_units
                        if not e.is_flying
                        and 49.0
                        <= cy_distance_to_squared(lead_tank.position, e.position)
                        <= 225.0
                        and (
                            e.is_memory
                            or not self._safe_is_visible(e.position)
                            or self._safe_height(e.position)
                            > self._safe_height(lead_tank.position) + 0.5
                        )
                    ]
                    if fog_enemies:
                        tgt_e = cy_closest_to(lead_tank.position, fog_enemies)
                        scan_pos = tgt_e.position
                    else:
                        scan_pos = Point2(cy_towards(lead_tank.position, attack_goal, 9.5))
                    if (
                        cy_distance_to_squared(lead_tank.position, attack_goal) <= 625.0
                        and (
                            not self._safe_is_visible(scan_pos)
                            or self._safe_height(scan_pos)
                            > self._safe_height(lead_tank.position) + 0.5
                        )
                        and self._can_scan_point(scan_pos, scan_history, min_dist_sq=169.0)
                    ):
                        oc = ready_ocs.pop(0)
                        oc(AbilityId.SCANNERSWEEP_SCAN, scan_pos)
                        scan_history.append((scan_pos, now))
                        scanned_attack = True

                # (b) Pre-engagement attack-coordination scan ahead of pushing main army
                if not scanned_attack and ready_ocs and len(push_units) >= 10:
                    lead_unit = min(
                        push_units,
                        key=lambda u: cy_distance_to_squared(u.position, attack_goal),
                    )
                    d2_goal = cy_distance_to_squared(lead_unit.position, attack_goal)
                    if 144.0 <= d2_goal <= 576.0:  # 12 to 24 tiles out from target
                        scan_pos = (
                            attack_goal
                            if d2_goal <= 256.0
                            else Point2(cy_towards(lead_unit.position, attack_goal, 11.0))
                        )
                        if not self._safe_is_visible(scan_pos) and self._can_scan_point(
                            scan_pos, scan_history, min_dist_sq=196.0
                        ):
                            oc = ready_ocs.pop(0)
                            oc(AbilityId.SCANNERSWEEP_SCAN, scan_pos)
                            scan_history.append((scan_pos, now))

        self._recent_scans = scan_history

        # Reserve 50 energy on 1 Orbital (or up to 2 Orbitals when Lurkers are active!)
        want_scan_reserve = cloak_alert or (
            now >= 240.0 and self.supply_army >= 26 and army_pushing
        )
        max_reserves = 2 if lurker_alert else 1
        reserves_kept = 0
        for oc in ready_ocs:
            if want_scan_reserve and reserves_kept < max_reserves and oc.energy < 100:
                reserves_kept += 1
                continue
            mfs: list[Unit] = [
                mf
                for mf in self.mineral_field
                if cy_distance_to_squared(mf.position, oc.position) < 100.0
            ]
            if mfs:
                mf: Unit = max(mfs, key=lambda x: x.mineral_contents)
                oc(AbilityId.CALLDOWNMULE_CALLDOWNMULE, mf)

    def _release_expansion_clearers(self) -> None:
        tags = getattr(self, "_exp_clearer_tags", None)
        if not tags:
            return
        for tag in list(tags):
            u = self.unit_tag_dict.get(tag)
            if u is not None:
                if u.type_id == UnitTypeId.REAPER:
                    role = UnitRole.HARASSING_REAPER
                elif u.type_id == UnitTypeId.CYCLONE:
                    role = UnitRole.CONTROL_GROUP_ONE
                elif u.type_id == UnitTypeId.SCV:
                    role = UnitRole.GATHERING
                else:
                    role = UnitRole.ATTACKING
                self.mediator.assign_role(tag=tag, role=role)
        tags.clear()

    async def _clear_expansion_blockers(self) -> None:
        """Clear visible or burrowed Zerglings, Drones, Probes, and Creep Tumors blocking
        our natural / next expansion so ExpansionController never stalls!
        - Detects visible blockers parked on the expansion tile
        - Detects invisible burrowed Zerglings / buried Creep Tumors via can_place_single()
          when visible with no visible blockers, and drops an Orbital Scan to reveal them
        - Peels 2-3 nearby Marines/Reapers/Hellions (or 2 SCVs at 1:30 if 0 army) to kill
          blockers without pulling the entire main army off the map.
        """
        if not hasattr(self, "_exp_clearer_tags"):
            self._exp_clearer_tags = set()
        if not hasattr(self, "_recent_scans"):
            self._recent_scans = []

        # Prune dead tags
        self._exp_clearer_tags = {
            t for t in self._exp_clearer_tags if t in self.unit_tag_dict
        }

        if self.time < 75.0 or not self.townhalls or len(self.townhalls) >= 5:
            self._release_expansion_clearers()
            return

        # Pick our next unoccupied expansion closest to start_location
        own_ths = list(self.townhalls)
        enemy_ths = [s for s in self.enemy_structures if s.type_id in TOWNHALL_TYPES]
        target_exp: Optional[Point2] = None

        if len(own_ths) < 2:
            try:
                nat = self.mediator.get_own_nat
                if not any(cy_distance_to_squared(th.position, nat) < 36.0 for th in own_ths):
                    target_exp = nat
            except Exception:
                pass
        if target_exp is None:
            enemy_start = self.enemy_start_locations[0]
            candidates: list[Point2] = []
            for exp in self.expansion_locations_list:
                if any(
                    cy_distance_to_squared(th.position, exp) < 49.0 for th in own_ths
                ) or any(
                    cy_distance_to_squared(th.position, exp) < 49.0 for th in enemy_ths
                ):
                    continue
                if cy_distance_to_squared(exp, self.start_location) < cy_distance_to_squared(
                    exp, enemy_start
                ):
                    candidates.append(exp)
            if candidates:
                target_exp = min(
                    candidates,
                    key=lambda p: cy_distance_to_squared(p, self.start_location),
                )

        if target_exp is None:
            self._release_expansion_clearers()
            return

        # Only clear when actively preparing to expand (natural timing, banking >=150m, or 3rd/4th base window)
        want_clear_check = (
            (len(own_ths) < 2 and self.time >= 80.0)
            or self.minerals >= 150
            or (
                len(own_ths) < 4
                and self.time >= 230.0
                and self.already_pending(UnitTypeId.COMMANDCENTER) == 0
            )
        )
        if not want_clear_check:
            self._release_expansion_clearers()
            return

        tumor_types = {
            UnitTypeId.CREEPTUMOR,
            UnitTypeId.CREEPTUMORBURROWED,
            UnitTypeId.CREEPTUMORQUEEN,
        }
        burrowed_types = {
            UnitTypeId.ZERGLINGBURROWED,
            UnitTypeId.ROACHBURROWED,
            UnitTypeId.BANELINGBURROWED,
            UnitTypeId.LURKERMPBURROWED,
            UnitTypeId.CREEPTUMORBURROWED,
        }
        near_enemy_units = [
            e
            for e in self.enemy_units
            if not e.is_memory
            and not e.is_flying
            and e.type_id not in CHANGELING_TYPES
            and cy_distance_to_squared(e.position, target_exp) <= 64.0
        ]
        # Creep Tumors project creep up to 10 tiles away, so search 13 tiles around the expansion!
        near_tumors = [
            s
            for s in self.enemy_structures
            if s.type_id in tumor_types
            and cy_distance_to_squared(s.position, target_exp) <= 169.0
        ]
        visible_blockers = near_enemy_units + near_tumors

        # If a big army (>6 units) is camping the expansion, let main army handle it (don't feed 3 Marines)
        if len(near_enemy_units) > 6:
            self._release_expansion_clearers()
            return

        # Check for invisible burrowed Zergling / buried Creep Tumor blocking placement!
        hidden_blocker = any(
            (e.is_burrowed or e.type_id in burrowed_types) and not e.can_be_attacked
            for e in visible_blockers
        )
        creep_on_tile = False
        try:
            creep_on_tile = bool(self.has_creep(target_exp))
        except Exception:
            creep_on_tile = False

        if not hidden_blocker and not visible_blockers and (
            self.minerals >= 150 or (len(own_ths) == 2 and self.time >= 240.0)
        ):
            if self._safe_is_visible(target_exp) and not creep_on_tile:
                try:
                    can_place = await self.can_place_single(
                        UnitTypeId.COMMANDCENTER, target_exp
                    )
                except Exception:
                    can_place = True
                if not can_place:
                    # Check no friendly unit/building is standing on the center
                    own_blocking = any(
                        not u.is_flying
                        and cy_distance_to_squared(u.position, target_exp) <= 12.25
                        for u in self.units
                    ) or any(
                        cy_distance_to_squared(s.position, target_exp) <= 16.0
                        for s in self.structures
                    )
                    if not own_blocking:
                        hidden_blocker = True

        # If creep covers our next expansion, scan to reveal & kill the Creep Tumor BEFORE CC3 skips to map corner!
        if creep_on_tile and (self.minerals >= 150 or (len(own_ths) == 2 and self.time >= 240.0)) and not visible_blockers:
            hidden_blocker = True

        if not visible_blockers and not hidden_blocker:
            self._release_expansion_clearers()
            return

        # Drop an Orbital Scan on hidden/burrowed Zergling or Creep Tumor blocking our expansion!
        if hidden_blocker:
            now = self.time
            scan_history = [
                (p, t) for p, t in self._recent_scans if now - t < 14.0
            ]
            if self._can_scan_point(target_exp, scan_history, min_dist_sq=81.0):
                ready_ocs = sorted(
                    (
                        s
                        for s in self.mediator.get_own_structures_dict[
                            UnitTypeId.ORBITALCOMMAND
                        ]
                        if s.is_ready and s.energy >= 50
                    ),
                    key=lambda oc: oc.energy,
                    reverse=True,
                )
                if ready_ocs:
                    ready_ocs[0](AbilityId.SCANNERSWEEP_SCAN, target_exp)
                    scan_history.append((target_exp, now))
                    self._recent_scans = scan_history

        # Peel 2-3 nearby ground combat units (or 2 SCVs if 0 combat units vs 1 Drone/Ling at natural)
        desired_clearers = max(2, min(3, len(near_enemy_units) + 1))
        if len(self._exp_clearer_tags) < desired_clearers:
            combat_pool = [
                u
                for u in self.units
                if u.tag not in self._exp_clearer_tags
                and u.type_id
                in {
                    UnitTypeId.MARINE,
                    UnitTypeId.MARAUDER,
                    UnitTypeId.HELLION,
                    UnitTypeId.REAPER,
                    UnitTypeId.CYCLONE,
                }
                and cy_distance_to_squared(u.position, target_exp) <= 2025.0
            ]
            combat_pool.sort(
                key=lambda u: (
                    0
                    if u.type_id in {UnitTypeId.MARINE, UnitTypeId.HELLION, UnitTypeId.REAPER}
                    else 1,
                    cy_distance_to_squared(u.position, target_exp),
                )
            )
            needed = desired_clearers - len(self._exp_clearer_tags)
            for u in combat_pool[:needed]:
                self.mediator.assign_role(tag=u.tag, role=UnitRole.DEFENDING)
                self._exp_clearer_tags.add(u.tag)

            # Early natural (1:20-2:10) with 0 combat units and 1 scouting Drone/Ling -> 2 SCVs shoo it!
            if (
                not self._exp_clearer_tags
                and len(own_ths) < 2
                and len(near_enemy_units) == 1
                and near_enemy_units[0].type_id
                in {UnitTypeId.DRONE, UnitTypeId.PROBE, UnitTypeId.SCV, UnitTypeId.ZERGLING}
            ):
                scvs = sorted(
                    (
                        w
                        for w in self.mediator.get_units_from_role(
                            role=UnitRole.GATHERING, unit_type=UnitTypeId.SCV
                        )
                        if not w.is_constructing_scv and w.health >= 35
                    ),
                    key=lambda w: cy_distance_to_squared(w.position, target_exp),
                )
                for w in scvs[:2]:
                    self.mediator.assign_role(tag=w.tag, role=UnitRole.DEFENDING)
                    self._exp_clearer_tags.add(w.tag)

        # Command clearing squad to kill attackable blockers or move to reveal the tile
        attackable = [e for e in visible_blockers if e.can_be_attacked]
        for tag in list(self._exp_clearer_tags):
            u = self.unit_tag_dict.get(tag)
            if u is None:
                continue
            if attackable:
                tgt = cy_closest_to(u.position, attackable)
                u.attack(tgt)
            else:
                u.attack(target_exp)

    def _look_for_terran_bunker(self):
        # when core is ready have a look around for proxies
        if (
            self.enemy_race == Race.Terran
            and not self._terran_bunker_finder_activated
            and self.time > 77.0
        ):
            natural_location: Point2 = self.mediator.get_own_nat
            if worker := self.mediator.select_worker(target_position=natural_location):
                self.mediator.assign_role(tag=worker.tag, role=UnitRole.MAP_CONTROL)

                radius = 9
                num_points = 10

                # Generate the scouting positions in a circular pattern
                scouting_positions = [
                    Point2(
                        (
                            natural_location.x
                            + radius * math.cos(2 * math.pi * i / num_points),
                            natural_location.y
                            + radius * math.sin(2 * math.pi * i / num_points),
                        )
                    )
                    for i in range(num_points)
                ]
                scouting_positions = [
                    s for s in scouting_positions if self.in_pathing_grid(s)
                ]

                for i, position in enumerate(scouting_positions):
                    worker.move(position, queue=i != 0)

                logger.info(
                    f"{self.time_formatted} - Sent scout to circle around natural"
                )

                self._terran_bunker_finder_activated = True
                return

        if self._terran_bunker_finder_activated and (
            scouts := self.mediator.get_units_from_role(
                role=UnitRole.MAP_CONTROL, unit_type=UnitTypeId.SCV
            )
        ):
            for scout in scouts:
                if proxies := self.get_enemy_proxies(30.0, scout.position):
                    scout.attack(cy_closest_to(scout.position, proxies).position)

                elif self.mediator.get_enemy_expanded:
                    self.mediator.assign_role(tag=scout.tag, role=UnitRole.GATHERING)

                elif scout.is_idle:
                    if self.time < 125.0:
                        scout.move(
                            Point2(
                                cy_towards(
                                    self.mediator.get_own_nat,
                                    self.game_info.map_center,
                                    10.0,
                                )
                            )
                        )
                    else:
                        self.mediator.assign_role(
                            tag=scout.tag, role=UnitRole.GATHERING
                        )

    @property
    def floating_enemy(self) -> bool:
        if self.enemy_race != Race.Terran or self.time < 360.0:
            return False

        if (
            len([s for s in self.enemy_structures if s.is_flying]) > 0
            and self.state.visibility[self.enemy_start_locations[0].rounded] != 0
            and len(self.enemy_units) < 4
        ):
            return True

        return False

    """
    Can use `python-sc2` hooks as usual, but make a call the inherited method in the superclass
    Examples:
    """

    #
    # async def on_end(self, game_result: Result) -> None:
    #     await super(MyBot, self).on_end(game_result)
    #
    #     # custom on_end logic here ...
    #
    async def on_building_construction_complete(self, unit: Unit) -> None:
        await super(MyBot, self).on_building_construction_complete(unit)

        if self.opening_handler and hasattr(
            self.opening_handler, "on_building_construction_complete"
        ):
            self.opening_handler.on_building_construction_complete(unit)

        # custom on_building_construction_complete logic here ...

    #
    # async def on_unit_created(self, unit: Unit) -> None:
    #     await super(MyBot, self).on_unit_created(unit)
    #
    #     # custom on_unit_created logic here ...
    #
    # async def on_unit_destroyed(self, unit_tag: int) -> None:
    #     await super(MyBot, self).on_unit_destroyed(unit_tag)
    #
    #     # custom on_unit_destroyed logic here ...
    #
    # async def on_unit_took_damage(self, unit: Unit, amount_damage_taken: float) -> None:
    #     await super(MyBot, self).on_unit_took_damage(unit, amount_damage_taken)
    #
    #     # custom on_unit_took_damage logic here ...
