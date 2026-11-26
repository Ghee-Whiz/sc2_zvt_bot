import gc
import importlib
from typing import Any, Optional

import numpy as np
from loguru import logger

from ares import AresBot
from ares.behaviors.macro import Mining
from sc2.data import Race
from sc2.unit import Unit
from ares.consts import UnitRole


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
        self._switched_due_to_worker_rush: bool = False

    def _select_iwsp_opening(self) -> str:
        from bot.iwsp_helpers import select_iwsp_opening

        return select_iwsp_opening(self)

    def load_opening(self, opening_name: str) -> None:
        """Load opening from bot.openings.<snake_case> with class <PascalCase>"""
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
        # Dynamic gas-to-mineral rebalance under mineral starvation:
        # - Only pull early gas Probes once 2+ ready bases exist (or >=350g) so we NEVER
        #   eject 4 Probes onto a saturated 16/16 single base and spike idle_worker_time!
        # - Late-game mined-out bases (e.g. 5m / 2,734g): free gas Probes at 600-900g.
        workers_per_gas = 3
        if (self.vespene >= 900 and self.minerals < 300) or (
            self.supply_workers < 36
            and self.minerals < 175
            and self.vespene >= 350
            and self.townhalls.ready.amount >= 2
        ):
            workers_per_gas = 0
        elif (self.vespene >= 600 and self.minerals < 250) or (
            self.supply_workers < 36
            and self.minerals < 175
            and self.vespene >= 275
            and self.townhalls.ready.amount >= 2
        ):
            workers_per_gas = 1
        self.register_behavior(Mining(workers_per_gas=workers_per_gas))

        # Idle-Probe recovery sweep: reclaim any orphaned idle Probe not actively scouting/
        # building/defending back into GATHERING so idle_worker_time stays minimal!
        if self.workers and self.mineral_field and self.townhalls.ready:
            busy_roles = {
                UnitRole.SCOUTING,
                UnitRole.BUILDING,
                UnitRole.DEFENDING,
                UnitRole.BASE_DEFENDER,
            }
            busy_tags = set()
            for r in busy_roles:
                for u in self.mediator.get_units_from_role(role=r):
                    busy_tags.add(u.tag)
            for w in self.workers.idle:
                if w.tag not in busy_tags:
                    self.mediator.assign_role(tag=w.tag, role=UnitRole.GATHERING)
                    near_th = self.townhalls.ready.closest_to(w.position)
                    mfs = self.mineral_field.closer_than(11.0, near_th.position)
                    if mfs:
                        w.gather(mfs.closest_to(w.position))

        if not self._switched_to_prevent_tie and self.floating_enemy:
            self._switched_to_prevent_tie = True
            self.load_opening("OneBaseTempest")
            if hasattr(self.opening_handler, "on_start"):
                await self.opening_handler.on_start(self)
            for worker in self.workers:
                self.mediator.assign_role(tag=worker.tag, role=UnitRole.GATHERING)
            logger.info(f"{self.time_formatted} - Switched to preventing tie")

        if (
            not self._switched_due_to_worker_rush
            and self.mediator.get_enemy_worker_rushed
        ):
            self.load_opening("ProbeRush")
            self.build_order_runner.set_build_completed()
            self.mediator.get_building_tracker_dict.clear()
            if hasattr(self.opening_handler, "on_start"):
                await self.opening_handler.on_start(self)
            self._switched_due_to_worker_rush = True

        if self.opening_handler and hasattr(self.opening_handler, "on_step"):
            await self.opening_handler.on_step()

        if not self.opening_chat_tag and self.time > 5.0:
            await self.chat_send(
                f"Tag: {self.build_order_runner.chosen_opening}", team_only=True
            )
            await self.chat_send(f"Tag: {self.race.name}", team_only=True)
            self.opening_chat_tag = True

    async def on_unit_created(self, unit: Unit) -> None:
        await super(MyBot, self).on_unit_created(unit)
        if self.opening_handler and hasattr(self.opening_handler, "on_unit_created"):
            self.opening_handler.on_unit_created(unit)

    async def on_unit_destroyed(self, unit_tag: int) -> None:
        await super(MyBot, self).on_unit_destroyed(unit_tag)
        if self.opening_handler and hasattr(self.opening_handler, "on_unit_destroyed"):
            self.opening_handler.on_unit_destroyed(unit_tag)

    async def on_unit_took_damage(self, unit: Unit, amount_damage_taken: float) -> None:
        await super(MyBot, self).on_unit_took_damage(unit, amount_damage_taken)
        if unit.build_progress < 0.08:
            return
        compare_health: float = max(50.0, (unit.health_max + unit.shield_max) * 0.09)
        if unit.health < compare_health:
            self.mediator.cancel_structure(structure=unit)
            if self.opening_handler and hasattr(
                self.opening_handler, "on_unit_cancelled"
            ):
                self.opening_handler.on_unit_cancelled(unit)

    async def on_building_construction_complete(self, unit: Unit) -> None:
        await super(MyBot, self).on_building_construction_complete(unit)
        if self.opening_handler and hasattr(
            self.opening_handler, "on_building_construction_complete"
        ):
            self.opening_handler.on_building_construction_complete(unit)

    @property
    def floating_enemy(self) -> bool:
        if self.enemy_race != Race.Terran or self.time < 270.0:
            return False

        if (
            len([s for s in self.enemy_structures if s.is_flying]) > 0
            and self.state.visibility[self.enemy_start_locations[0].rounded] != 0
            and len(self.enemy_units) < 4
        ):
            return True

        return False
