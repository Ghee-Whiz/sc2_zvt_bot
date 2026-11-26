from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ares.cache import property_cache_once_per_frame
from ares.consts import DEBUG, UnitRole
from cython_extensions.units_utils import cy_closest_to
from loguru import logger
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.unit import Unit
from sc2.units import Units

if TYPE_CHECKING:
    from ares import AresBot

STEAL_FROM_ROLES: set[UnitRole] = {UnitRole.QUEEN_DEFENCE}


@dataclass
class QueenRoleController:
    ai: "AresBot"
    inject_queen_to_th: dict[int, int] = field(default_factory=dict)
    aggressive: bool = False
    detected_rush: bool = False

    @property_cache_once_per_frame
    def required_creep_spreaders(self) -> int:
        if (
            self.ai.mediator.get_creep_coverage > 85.0
            or len(
                self.ai.mediator.get_own_structures_dict[UnitTypeId.CREEPTUMORBURROWED]
            )
            > 25
        ):
            return 0

        ground_threats = self.ai.mediator.get_main_ground_threats_near_townhall
        if ground_threats and (
            self.ai.get_total_supply(ground_threats) >= 4.0
            or ground_threats({UnitTypeId.ADEPT, UnitTypeId.REAPER})
        ):
            return 0

        if (
            self.ai.mediator.get_main_air_threats_near_townhall
            and self.ai.get_total_supply(
                self.ai.mediator.get_main_air_threats_near_townhall
            )
            >= 6.0
        ):
            return 0

        num_queens: int = len(self.ai.mediator.get_own_army_dict[UnitTypeId.QUEEN])
        known_enemy_supply: float = self.ai.get_total_supply(
            self.ai.mediator.get_cached_enemy_army
        )
        if (
            known_enemy_supply / 0.8
        ) > num_queens * 2 or self.ai.mediator.get_did_enemy_rush:
            if num_queens > 12 or (
                self.ai.enemy_race == Race.Zerg and self.ai.mediator.get_enemy_expanded
            ):
                return 1
            else:
                return 0
        elif self.aggressive:
            return 1

        return 5

    @property_cache_once_per_frame
    def required_defenders(self) -> int:
        if self.aggressive:
            return 0
        num_queens: int = len(self.ai.mediator.get_own_army_dict[UnitTypeId.QUEEN])
        if self.ai.mediator.get_did_enemy_rush:
            if not self.detected_rush:
                self.detected_rush = True
                logger.info(f"{self.ai.time_formatted} - Detected rush")
            return num_queens

        known_enemy_supply: float = self.ai.get_total_supply(
            self.ai.mediator.get_cached_enemy_army
        )
        if known_enemy_supply >= 10 and known_enemy_supply > num_queens * 2:
            return num_queens

        return 0

    @property_cache_once_per_frame
    def required_injectors(self) -> int:
        if self.ai.build_order_runner.chosen_opening in {
            "ProxyHatch",
            "ProxyHatchVariation",
            "DroneRush",
            "DroneRushFast",
            "DroneRushVariation",
            "LingDroneRush",
        }:
            return 0
        # Emergency base defense: release ALL inject Queens into QUEEN_DEFENCE when enemy air
        # (Void Rays, Banshees, Oracles, Mutas) or a major ground rush is attacking our bases —
        # EXCEPT once HydraliskDen is ready vs Terran, NEVER suicide inject Queens into ground
        # Cyclones/Marines/Tanks (which burned 26 Queens = 3,900m and halted larva injects!).
        has_hydra_den = any(
            s.is_ready
            for s in self.ai.mediator.get_own_structures_dict[UnitTypeId.HYDRALISKDEN]
        )
        air_threats = self.ai.mediator.get_main_air_threats_near_townhall
        ground_threats = self.ai.mediator.get_main_ground_threats_near_townhall
        if self.ai.enemy_race == Race.Terran and has_hydra_den:
            if air_threats and not ground_threats:
                return 0
        else:
            if air_threats:
                return 0
            if ground_threats and self.ai.get_total_supply(ground_threats) >= 6.0:
                return 0
        ready_ths = len(
            [th for th in self.ai.townhalls if th.build_progress > 0.95]
        )
        return min(max(1, ready_ths), 4) if ready_ths > 0 else 0

    @property_cache_once_per_frame
    def required_nydus_queens(self) -> int:
        structures_dict: dict[
            UnitTypeId, list[Unit]
        ] = self.ai.mediator.get_own_structures_dict
        if (
            self.ai.supply_army > 30
            and len([structures_dict[UnitTypeId.NYDUSCANAL]]) > 0
            and len([s for s in structures_dict[UnitTypeId.NYDUSNETWORK] if s.is_ready])
            > 0
        ):
            return 6

        return 0

    def update(
        self,
        inject_queens: Units,
        defensive_queens: Units,
        creep_queens: Units | None = None,
    ) -> None:
        self._prune_dead_inject_mappings()
        self._manage_inject_role(defensive_queens, inject_queens, creep_queens)
        self._manage_creep_role(defensive_queens, creep_queens)

        if self.ai.config[DEBUG]:
            self._draw_debug_info()

    def _prune_dead_inject_mappings(self) -> None:
        alive_units = self.ai.unit_tag_dict
        for q_tag, th_tag in list(self.inject_queen_to_th.items()):
            if q_tag not in alive_units or th_tag not in alive_units:
                del self.inject_queen_to_th[q_tag]

    def assign_new_queen(self, queen: Unit) -> None:
        """
        Assign a new queen to a role
        Called from `bot/main.py -> bot/queen_manager.py -> QueenManager.assign_new_queen`
        """
        chosen = self.ai.build_order_runner.chosen_opening
        if chosen in {"ProxyHatch", "ProxyHatchVariation", "Ultras"}:
            self.ai.mediator.assign_role(tag=queen.tag, role=UnitRole.QUEEN_OFFENSIVE)
        else:
            self.ai.mediator.assign_role(tag=queen.tag, role=UnitRole.QUEEN_DEFENCE)

    def _manage_inject_role(
        self,
        defensive_queens: Units,
        inject_queens: Units,
        creep_queens: Units | None = None,
    ) -> None:
        # assign injectors (1 per ready Hatchery, up to required_injectors)
        num_required_injectors: int = self.required_injectors
        candidate_pool: list[Unit] = list(defensive_queens)
        if creep_queens:
            candidate_pool.extend(creep_queens)

        if (
            num_required_injectors
            and len(inject_queens) < num_required_injectors
            and candidate_pool
        ):
            assigned_th_tags = set(self.inject_queen_to_th.values())
            townhalls_without_queen = [
                th
                for th in self.ai.townhalls
                if th.build_progress > 0.95 and th.tag not in assigned_th_tags
            ]
            if townhalls_without_queen:
                th_target: Unit = townhalls_without_queen[0]
                queen_target: Unit = cy_closest_to(
                    th_target.position, candidate_pool
                )
                self.ai.mediator.assign_role(
                    tag=queen_target.tag, role=UnitRole.QUEEN_INJECT
                )
                self.inject_queen_to_th[queen_target.tag] = th_target.tag

        # unassign injectors
        if len(inject_queens) > num_required_injectors:
            num_to_unassign: int = len(inject_queens) - num_required_injectors
            for i in range(num_to_unassign):
                tag: int = inject_queens[i].tag
                self.ai.mediator.assign_role(tag=tag, role=UnitRole.QUEEN_DEFENCE)
                if tag in self.inject_queen_to_th:
                    del self.inject_queen_to_th[tag]

    def _manage_creep_role(
        self, defensive_queens: Units, creep_queens: Units | None
    ) -> None:
        if creep_queens is None:
            return
        chosen = self.ai.build_order_runner.chosen_opening
        if chosen in {"ProxyHatch", "ProxyHatchVariation", "Ultras"}:
            return

        desired_creep: int = min(3, self.required_creep_spreaders)
        current_creep: int = len(creep_queens)

        # Pull creep queens back to base defense when enemies threaten our townhalls
        if desired_creep < current_creep:
            for q in creep_queens[: current_creep - desired_creep]:
                self.ai.mediator.assign_role(tag=q.tag, role=UnitRole.QUEEN_DEFENCE)
        elif desired_creep > current_creep and defensive_queens:
            # Leave injectors untouched (only promote from QUEEN_DEFENCE)
            need = desired_creep - current_creep
            for q in defensive_queens[:need]:
                self.ai.mediator.assign_role(tag=q.tag, role=UnitRole.QUEEN_CREEP)

    def _draw_debug_info(self):
        # get queens based on roles
        creep_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_CREEP
        )
        for q in creep_queens:
            self.ai.draw_text_on_world(q.position3d, f"CREEP")
        inject_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_INJECT
        )
        for q in inject_queens:
            self.ai.draw_text_on_world(q.position3d, f"INJECT")
        defensive_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_DEFENCE
        )
        for q in defensive_queens:
            self.ai.draw_text_on_world(q.position3d, f"DEFENSIVE")
        offensive_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_OFFENSIVE
        )
        for q in offensive_queens:
            self.ai.draw_text_on_world(q.position3d, f"OFFENSIVE")
        nydus_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_NYDUS
        )
        for q in nydus_queens:
            self.ai.draw_text_on_world(q.position3d, f"NYDUS")
