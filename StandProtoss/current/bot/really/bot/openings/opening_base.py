from abc import ABCMeta, abstractmethod
from itertools import cycle

from ares import AresBot
from ares.consts import UnitRole
from cython_extensions import (
    cy_closest_to,
    cy_distance_to_squared,
    cy_find_units_center_mass,
)
from cython_extensions.geometry import cy_distance_to
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.consts import ATTACK_TARGET_IGNORE


class OpeningBase(metaclass=ABCMeta):
    ai: AresBot

    def __init__(self):
        super().__init__()
        self.expansions_generator = None
        self.current_base_target: Point2 = Point2((0, 0))

    @abstractmethod
    async def on_start(self, ai: AresBot) -> None:
        self.ai = ai
        self.current_base_target = ai.enemy_start_locations[0]

    @abstractmethod
    async def on_step(self) -> None:
        pass

    def _handle_proxy_probe_assignment(
        self, max_proxy_workers: int, proxy_location: Point2
    ) -> Units:
        proxy_workers: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.PROXY_WORKER
        )
        if len(proxy_workers) > max_proxy_workers:
            for worker in proxy_workers:
                self.ai.mediator.assign_role(tag=worker.tag, role=UnitRole.GATHERING)

        if len(proxy_workers) < max_proxy_workers:
            if worker := self.ai.mediator.select_worker(target_position=proxy_location):
                self.ai.mediator.assign_role(tag=worker.tag, role=UnitRole.PROXY_WORKER)

        return proxy_workers

    @property
    def _macro_location(self) -> Point2:
        """Our main, or whichever base is closest to it if the main has died."""
        if self.ai.townhalls:
            return cy_closest_to(self.ai.start_location, self.ai.townhalls).position
        return self.ai.start_location

    @property
    def attack_target(self) -> Point2:
        enemy_units: Units = self.ai.enemy_units.filter(
            lambda u: u.type_id not in ATTACK_TARGET_IGNORE
            and not u.is_flying
            and (not u.is_cloaked or u.is_revealed)
            and (not u.is_burrowed or u.is_revealed)
            and not u.is_hallucination
        )
        num_units: int = 0
        center_mass: Point2 = self.ai.start_location
        if enemy_units:
            center_mass, num_units = cy_find_units_center_mass(enemy_units, 12.5)
        # Never target Creep Tumors (which are often burrowed/unattackable!)
        creep_tumors = {
            UnitTypeId.CREEPTUMOR,
            UnitTypeId.CREEPTUMORBURROWED,
            UnitTypeId.CREEPTUMORQUEEN,
        }
        enemy_structures: Units = self.ai.enemy_structures.filter(
            lambda s: s.type_id not in creep_tumors
            and (not s.is_burrowed or s.is_revealed)
        )
        if num_units > 5:
            return Point2(center_mass)
        elif enemy_structures and self.ai.time > 120.0:
            # Past 10:00, finish enemy main/core structures closest to enemy start instead of
            # endlessly ping-ponging back to newly dropped middle-map Hatcheries!
            anchor = (
                self.ai.enemy_start_locations[0]
                if self.ai.time >= 600.0
                else self.ai.start_location
            )
            return cy_closest_to(anchor, enemy_structures).position
        elif (
            self.ai.time < 150.0
            or self.ai.state.visibility[self.ai.enemy_start_locations[0].rounded] == 0
        ):
            return self.ai.enemy_start_locations[0]
        else:
            # Check remembered enemy structures (e.g. scouted 3rd/4th Hatchery in fog)
            remembered_structs = [
                s
                for s in self.ai.enemy_structures
                if not self.ai.is_visible(s.position)
            ]
            if remembered_structs:
                return cy_closest_to(
                    self.ai.enemy_start_locations[0], remembered_structs
                ).position

            # Cycle through likely enemy expansions sorted closest to enemy main,
            # skipping our own bases so air squads never wander back to our side.
            if self.ai.is_visible(self.current_base_target):
                if not self.expansions_generator:
                    enemy_main = self.ai.enemy_start_locations[0]
                    own_bases = [th.position for th in self.ai.townhalls] or [
                        self.ai.start_location
                    ]
                    base_locations: list[Point2] = []
                    for pt in (
                        self.ai.mediator.get_enemy_nat,
                        self.ai.mediator.get_enemy_third,
                    ):
                        if pt and not any(
                            cy_distance_to_squared(pt, b) < 100.0 for b in own_bases
                        ):
                            base_locations.append(pt)
                    for exp in sorted(
                        self.ai.expansion_locations_list,
                        key=lambda p: cy_distance_to_squared(p, enemy_main),
                    ):
                        if any(
                            cy_distance_to_squared(exp, b) < 100.0 for b in own_bases
                        ):
                            continue
                        if any(
                            cy_distance_to_squared(exp, b) < 64.0
                            for b in base_locations
                        ):
                            continue
                        base_locations.append(exp)
                    if not base_locations:
                        base_locations = [enemy_main]
                    self.expansions_generator = cycle(base_locations)

                self.current_base_target = next(self.expansions_generator)

            return self.current_base_target

    def _chrono_boosts(self, target_structures: set[UnitTypeId]):
        if available_nexuses := [
            th for th in self.ai.townhalls if th.energy >= 50 and th.is_ready
        ]:
            if targets := sorted(
                [
                    s
                    for s in self.ai.structures
                    if s.is_ready
                    and s.type_id in target_structures
                    and not s.is_idle
                    and not s.has_buff(BuffId.CHRONOBOOSTENERGYCOST)
                    and s.orders
                    and s.orders[0].progress < 0.7
                    and s.is_powered
                ],
                key=lambda x: x.orders[0].progress,
            ):
                target = targets[0]
                available_nexuses[0](AbilityId.EFFECT_CHRONOBOOSTENERGYCOST, target)

    def _heal_structures(self, structure_types: set[UnitTypeId]) -> None:
        require_healing: list[Unit] = [
            s
            for s in self.ai.structures
            if s.shield_percentage < 1.0 and s.type_id in structure_types
        ]
        for battery in self.ai.mediator.get_own_structures_dict[
            UnitTypeId.SHIELDBATTERY
        ]:
            if battery.is_using_ability(
                AbilityId.SHIELDBATTERYRECHARGEEX5_SHIELDBATTERYRECHARGE
            ):
                continue
            if not battery.is_powered or battery.energy < 1:
                continue
            can_heal: list[Unit] = [
                r
                for r in require_healing
                if cy_distance_to_squared(r.position, battery.position) <= 36.0
            ]
            if can_heal:
                battery(
                    AbilityId.SHIELDBATTERYRECHARGEEX5_SHIELDBATTERYRECHARGE,
                    cy_closest_to(battery.position, can_heal),
                )

    def _count_started_at_proxy(
        self, unit_id: UnitTypeId, target: Point2, radius: float = 18.0
    ) -> int:
        """Counts structures of type unit_id that are started (under construction or ready) near target."""
        structures = self.ai.mediator.get_own_structures_dict[unit_id]
        if len(structures) == 0:
            return 0
        return len(
            [s for s in structures if cy_distance_to(target, s.position) < radius]
        )

    def _next_build_target(
        self, plan: list[tuple[UnitTypeId, int]], target: Point2
    ) -> UnitTypeId | None:
        """Given a normalized plan, returns the next (unit_id, remaining_for_this_step).
        Ensures all previous steps are satisfied before moving on.
        """
        # cumulative approach: for each step, ensure that total built of that type at proxy
        # meets the sum of counts up to that step for that same type
        progress_per_type: dict[UnitTypeId, int] = {}
        for unit_id, count in plan:
            current_built = self._count_started_at_proxy(unit_id, target)
            already_required = progress_per_type.get(unit_id, 0)
            step_goal_total = already_required + count
            if current_built < step_goal_total:
                # still need to build for this step
                return unit_id
            progress_per_type[unit_id] = step_goal_total
        return None
