from ares import AresBot
from ares.consts import UnitRole
from cython_extensions import cy_center
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.combat.inject_queens import InjectQueens
from bot.combat.queen_combat import QueenCombat
from bot.queen_role_controller import QueenRoleController


class QueenManager:
    STEAL_FROM_ROLES: set[UnitRole] = {UnitRole.QUEEN_CREEP}
    STEAL_FROM_OL_ROLES: set[UnitRole] = {UnitRole.OVERLORD_CREEP_SPOTTER}

    def __init__(self, ai: "AresBot"):
        self.ai: AresBot = ai
        # controller to manage the queen roles
        self._queen_role_controller = QueenRoleController(ai)

        # combat classes
        self._defence_queens_control: BaseCombat = QueenCombat(
            ai, ai.config, ai.mediator
        )
        self._inject_queens_control: BaseCombat = InjectQueens(
            ai, ai.config, ai.mediator
        )

    def update(self) -> None:
        # get queens based on roles
        offensive_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_OFFENSIVE
        )
        defence_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_DEFENCE
        )
        creep_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_CREEP
        )
        inject_queens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.QUEEN_INJECT
        )

        # Pool non-inject queens for role balancing (respect openings that use QUEEN_OFFENSIVE)
        role_pool: Units = defence_queens if defence_queens else offensive_queens

        # dynamically adjust existing queen roles
        self._queen_role_controller.update(inject_queens, role_pool, creep_queens)

        # control inject queens (1 per ready hatchery, up to 4)
        self._inject_queens_control.execute(
            inject_queens,
            inject_q_to_th_tags=self._queen_role_controller.inject_queen_to_th,
        )

        # control creep & base-defense queens (Atlas-style creep highway + home anti-air/transfuse)
        ground_threats = self.ai.mediator.get_main_ground_threats_near_townhall
        air_threats = self.ai.mediator.get_main_air_threats_near_townhall
        home_threats = ground_threats or air_threats
        if home_threats:
            defend_target = Point2(cy_center(home_threats))
        else:
            defend_target = self.ai.mediator.get_own_nat

        if creep_queens:
            self._defence_queens_control.execute(
                creep_queens,
                target=defend_target,
                queens_can_fight=bool(home_threats),
            )
        if defence_queens:
            self._defence_queens_control.execute(
                defence_queens,
                target=defend_target,
                queens_can_fight=bool(home_threats),
            )

    def assign_new_queen(self, queen: Unit) -> None:
        """
        Assign a new queen to a role
        Called from `bot/main.py`
        """
        self._queen_role_controller.assign_new_queen(queen)
