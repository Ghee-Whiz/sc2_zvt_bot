from ares import AresBot
from ares.behaviors.macro import BuildStructure
from ares.consts import (
    ALL_STRUCTURES,
    LOSS_MARGINAL_OR_WORSE,
    VICTORY_CLOSE_OR_BETTER,
    WORKER_TYPES,
    EngagementResult,
    UnitRole,
    UnitTreeQueryType,
)
from ares.managers.squad_manager import UnitSquad
from cython_extensions import (
    cy_center,
    cy_distance_to,
    cy_distance_to_squared,
    cy_unit_pending,
)
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.combat.cyclone_combat import CycloneCombat
from bot.combat.ground_range_combat import GroundRangeCombat
from bot.combat.raven_micro import CREEP_TUMOR_TYPES, micro_ravens
from bot.consts import BIO_FORCES, COMMON_UNIT_IGNORE_TYPES
from bot.openings.opening_base import OpeningBase

STATIC_DEFENCE: set[UnitTypeId] = {
    UnitTypeId.BUNKER,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.SPINECRAWLER,
    UnitTypeId.PHOTONCANNON,
}


class Bio(OpeningBase):
    _ground_range_combat: BaseCombat
    _cyclone_combat: BaseCombat

    SQUAD_ENGAGE_THRESHOLD: set[EngagementResult] = VICTORY_CLOSE_OR_BETTER
    SQUAD_DISENGAGE_THRESHOLD: set[EngagementResult] = LOSS_MARGINAL_OR_WORSE

    def __init__(self):
        super().__init__()

        self._squad_id_to_engage_tracker: dict = dict()
        self._addon_cooldown: dict[int, float] = {}
        self._raven_cast_cd: dict[int, float] = {}

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._ground_range_combat = GroundRangeCombat(ai, ai.config, ai.mediator)
        self._cyclone_combat = CycloneCombat(ai, ai.config, ai.mediator)

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id == UnitTypeId.CYCLONE:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.CONTROL_GROUP_ONE)
        elif unit.type_id == UnitTypeId.RAVEN:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.CONTROL_GROUP_TWO)
        elif unit.type_id in {
            UnitTypeId.MARINE,
            UnitTypeId.MARAUDER,
            UnitTypeId.GHOST,
            UnitTypeId.SIEGETANK,
            UnitTypeId.THOR,
            UnitTypeId.THORAP,
            UnitTypeId.VIKINGFIGHTER,
            UnitTypeId.LIBERATOR,
            UnitTypeId.MEDIVAC,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    async def on_step(
        self, target: Point2 | None = None, stabilizing: bool = False
    ) -> None:
        # When Bio is promoted to top-level opening_handler (e.g. anti-air pivot),
        # run full Terran Bio+Tank+Viking+Medivac+Raven macro so production NEVER freezes!
        if self.ai.opening_handler is self and target is None:
            for cyc in self.ai.mediator.get_units_from_role(
                role=UnitRole.ATTACKING, unit_type=UnitTypeId.CYCLONE
            ):
                self.ai.mediator.assign_role(
                    tag=cyc.tag, role=UnitRole.CONTROL_GROUP_ONE
                )
            for raven in self.ai.mediator.get_units_from_role(
                role=UnitRole.ATTACKING, unit_type=UnitTypeId.RAVEN
            ):
                self.ai.mediator.assign_role(
                    tag=raven.tag, role=UnitRole.CONTROL_GROUP_TWO
                )
            self._standalone_macro()
            home_threats = (
                self.ai.mediator.get_main_ground_threats_near_townhall
                or self.ai.mediator.get_main_air_threats_near_townhall
            )
            if home_threats:
                target = Point2(cy_center(home_threats))
            elif self.ai.supply_army >= 32:
                target = self.attack_target
            elif len(self.ai.townhalls) >= 2:
                target = self.ai.mediator.get_own_nat
            else:
                target = self.ai.main_base_ramp.top_center
            if cyclones := self.ai.mediator.get_units_from_role(
                role=UnitRole.CONTROL_GROUP_ONE
            ):
                self._cyclone_combat.execute(cyclones, target=target)
            if ravens := self.ai.mediator.get_units_from_role(
                role=UnitRole.CONTROL_GROUP_TWO
            ):
                micro_ravens(self.ai, ravens, target, self._raven_cast_cd)

        self._micro(target, stabilizing=stabilizing)

    def _is_addon_safe(self, structure: Unit) -> bool:
        now = self.ai.time
        if now - self._addon_cooldown.get(structure.tag, -99.0) < 12.0:
            return False
        if structure.health_percentage < 0.85:
            return False
        return not any(
            not e.is_memory
            and e.type_id not in WORKER_TYPES
            and cy_distance_to_squared(e.position, structure.position) < 81.0
            for e in self.ai.enemy_units
        )

    def _standalone_macro(self) -> None:
        own_structs = self.ai.mediator.get_own_structures_dict
        for fac in own_structs[UnitTypeId.FACTORY]:
            if (
                fac.is_ready
                and fac.is_idle
                and not fac.has_add_on
                and self._is_addon_safe(fac)
                and self.ai.can_afford(UnitTypeId.FACTORYTECHLAB)
            ):
                fac.build(UnitTypeId.FACTORYTECHLAB)
                self._addon_cooldown[fac.tag] = self.ai.time
                break
        rax_list = own_structs[UnitTypeId.BARRACKS]
        has_rax_tl = any(r.has_techlab for r in rax_list) or bool(
            own_structs[UnitTypeId.BARRACKSTECHLAB]
        )
        for rax in rax_list:
            if (
                rax.is_ready
                and rax.is_idle
                and not rax.has_add_on
                and self._is_addon_safe(rax)
            ):
                if not has_rax_tl and self.ai.can_afford(UnitTypeId.BARRACKSTECHLAB):
                    rax.build(UnitTypeId.BARRACKSTECHLAB)
                    self._addon_cooldown[rax.tag] = self.ai.time
                    break
                if has_rax_tl and self.ai.can_afford(UnitTypeId.BARRACKSREACTOR):
                    rax.build(UnitTypeId.BARRACKSREACTOR)
                    self._addon_cooldown[rax.tag] = self.ai.time
                    break
        if (
            own_structs[UnitTypeId.FACTORY]
            and not own_structs[UnitTypeId.STARPORT]
            and not self.ai.already_pending(UnitTypeId.STARPORT)
            and self.ai.can_afford(UnitTypeId.STARPORT)
        ):
            self.ai.register_behavior(
                BuildStructure(self.ai.start_location, UnitTypeId.STARPORT, to_count=1)
            )
        # In TvZ, put a Tech Lab on 1 Starport for a creep-clearing & detection Raven
        if self.ai.enemy_race == Race.Zerg:
            sp_list = own_structs[UnitTypeId.STARPORT]
            has_sp_tl = any(sp.has_techlab for sp in sp_list) or bool(
                own_structs[UnitTypeId.STARPORTTECHLAB]
            )
            if not has_sp_tl and self.ai.can_afford(UnitTypeId.STARPORTTECHLAB):
                for sp in sp_list:
                    if (
                        sp.is_ready
                        and sp.is_idle
                        and not sp.has_add_on
                        and self._is_addon_safe(sp)
                    ):
                        sp.build(UnitTypeId.STARPORTTECHLAB)
                        self._addon_cooldown[sp.tag] = self.ai.time
                        break
        if (
            len(self.ai.townhalls) >= 2
            and self.ai.minerals >= 600
            and self.ai.vespene < 200
            and self.ai.can_afford(UnitTypeId.BARRACKS)
        ):
            total_rax = len(rax_list) + int(self.ai.already_pending(UnitTypeId.BARRACKS))
            if total_rax < 5:
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.BARRACKS,
                        to_count=total_rax + 1,
                    )
                )

        own_army = self.ai.mediator.get_own_army_dict
        n_medis = len(own_army[UnitTypeId.MEDIVAC]) + int(
            cy_unit_pending(self.ai, UnitTypeId.MEDIVAC)
        )
        n_vikings = (
            len(own_army[UnitTypeId.VIKINGFIGHTER])
            + len(own_army[UnitTypeId.VIKINGASSAULT])
            + int(cy_unit_pending(self.ai, UnitTypeId.VIKINGFIGHTER))
        )
        enemy_air = sum(
            1
            for u in self.ai.enemy_units
            if (u.is_flying and u.type_id != UnitTypeId.OVERLORD)
            or u.type_id == UnitTypeId.COLOSSUS
        )
        desired_vikings = (
            min(14, max(4, enemy_air + 3))
            if (enemy_air >= 1 or self.ai.enemy_race == Race.Terran)
            else 0
        )
        has_sp = any(s.is_ready for s in own_structs[UnitTypeId.STARPORT])
        has_fac_tl = bool(self.ai.structures(UnitTypeId.FACTORYTECHLAB).ready)
        want_marauders = has_rax_tl and self.ai.enemy_race == Race.Protoss

        comp: dict = {
            UnitTypeId.MARINE: {
                "proportion": 0.42 if want_marauders else 0.56,
                "priority": 2,
            },
        }
        if want_marauders:
            comp[UnitTypeId.MARAUDER] = {"proportion": 0.18, "priority": 1}
        if has_fac_tl:
            comp[UnitTypeId.SIEGETANK] = {"proportion": 0.24, "priority": 0}
        if has_sp:
            n_ravens = len(own_army[UnitTypeId.RAVEN]) + int(
                cy_unit_pending(self.ai, UnitTypeId.RAVEN)
            )
            if (
                self.ai.enemy_race == Race.Zerg
                and n_ravens < 1
                and bool(self.ai.structures(UnitTypeId.STARPORTTECHLAB).ready)
            ):
                comp[UnitTypeId.RAVEN] = {"proportion": 0.08, "priority": 0}
            if n_vikings < desired_vikings:
                comp[UnitTypeId.VIKINGFIGHTER] = {"proportion": 0.16, "priority": 0}
            if n_medis < 6:
                comp[UnitTypeId.MEDIVAC] = {"proportion": 0.12, "priority": 1}

        upgrades = [
            UpgradeId.STIMPACK,
            UpgradeId.SHIELDWALL,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
            UpgradeId.TERRANINFANTRYARMORSLEVEL1,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
            UpgradeId.TERRANINFANTRYARMORSLEVEL2,
        ]
        if want_marauders and (
            UpgradeId.STIMPACK in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.STIMPACK) > 0
        ):
            upgrades.append(UpgradeId.PUNISHERGRENADES)

        self._generic_macro_plan(
            comp,
            self.ai.start_location,
            upgrades,
            add_hellions=False,
            add_upgrades=True,
            freeflow_mode=True,
            can_expand=True,
            upgrade_to_pfs=True,
            max_workers=66,
            add_production_at_bank=(550, 550),
        )

    def _micro(
        self, attack_target: Point2 = None, stabilizing: bool = False
    ) -> None:
        if attack_target:
            squad_target = attack_target
        else:
            squad_target: Point2 = self.attack_target

        squads: list[UnitSquad] = self.ai.mediator.get_squads(
            role=UnitRole.ATTACKING, squad_radius=7.5
        )
        attackers: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.ATTACKING, unit_type=BIO_FORCES
        )
        if len(squads) > 0:
            pos_of_main_squad: Point2 = self.ai.mediator.get_position_of_main_squad(
                role=UnitRole.ATTACKING
            )

            # Detect active runbys near our townhalls so reinforcement squads NEVER march past
            # Zerglings/Zealots slaughtering our SCVs to rally to main_squad across the map!
            home_runby_enemies = [
                e
                for e in self.ai.enemy_units
                if not e.is_memory
                and not e.is_flying
                and e.type_id not in COMMON_UNIT_IGNORE_TYPES
                and e.type_id not in WORKER_TYPES
                and e.type_id
                not in {
                    UnitTypeId.CHANGELING,
                    UnitTypeId.CHANGELINGMARINE,
                    UnitTypeId.CHANGELINGMARINESHIELD,
                    UnitTypeId.CHANGELINGZEALOT,
                    UnitTypeId.CHANGELINGZERGLING,
                    UnitTypeId.CHANGELINGZERGLINGWINGS,
                }
                and any(
                    cy_distance_to_squared(e.position, th.position) <= 256.0
                    for th in self.ai.townhalls
                )
            ]

            for squad in squads:
                target: Point2
                if not squad.main_squad:
                    # Intercept nearby home runbys BEFORE rallying across the map!
                    local_runby = [
                        e
                        for e in home_runby_enemies
                        if cy_distance_to_squared(squad.squad_position, e.position) <= 900.0
                    ]
                    if local_runby:
                        target = Point2(cy_center(local_runby))
                    else:
                        target = pos_of_main_squad
                else:
                    target = squad_target
                everything_near_squad: Units = (
                    self.ai.mediator.get_units_in_range(
                        start_points=[squad.squad_position],
                        distances=17.0,
                        query_tree=UnitTreeQueryType.AllEnemy,
                        return_as_dict=False,
                    )[0]
                ).filter(
                    lambda u: u.type_id not in COMMON_UNIT_IGNORE_TYPES
                    or u.type_id == UnitTypeId.MULE
                    or (u.type_id in CREEP_TUMOR_TYPES and u.can_be_attacked)
                )
                self._track_squad_engagement(attackers, squad)
                can_engage: bool = self._squad_id_to_engage_tracker[squad.squad_id]
                self._ground_range_combat.execute(
                    squad.squad_units,
                    everything_near_squad=everything_near_squad,
                    target=target,
                    can_engage=can_engage,
                    squad_position=squad.squad_position,
                    stabilizing=stabilizing,
                )

    def _track_squad_engagement(self, attackers: Units, squad: UnitSquad) -> None:
        close_enemy: Units = self.ai.mediator.get_units_in_range(
            start_points=[squad.squad_position],
            distances=25.5,
            query_tree=UnitTreeQueryType.AllEnemy,
        )[0]
        only_units: list[Unit] = [
            u
            for u in close_enemy
            if u.type_id not in ALL_STRUCTURES or u.type_id in STATIC_DEFENCE
        ]
        squad_id: str = squad.squad_id
        if squad_id not in self._squad_id_to_engage_tracker:
            self._squad_id_to_engage_tracker[squad_id] = False

        # no enemy nearby, makes no sense to engage
        if not close_enemy:
            self._squad_id_to_engage_tracker[squad_id] = False
            return

        enemy_pos: Point2 = close_enemy.center
        tanks: list[Unit] = [
            u for u in squad.squad_units if u.type_id == UnitTypeId.SIEGETANKSIEGED
        ]

        # something near a sieged tank, engage
        for t in tanks:
            close_threats: list[Unit] = [
                e for e in only_units if cy_distance_to(e.position, t.position) < 8.5
            ]
            if len(close_threats) > 0:
                self._squad_id_to_engage_tracker[squad_id] = True
                return

        own_attackers_nearby: Units = attackers.filter(
            lambda a: cy_distance_to(a.position, enemy_pos) < 15.5
            and a.type_id not in {UnitTypeId.SIEGETANKSIEGED, UnitTypeId.SIEGETANK}
            and not a.is_flying
        )

        fight_result: EngagementResult = self.ai.mediator.can_win_fight(
            own_units=own_attackers_nearby, enemy_units=only_units
        )

        # currently engaging, see if we should disengage
        if self._squad_id_to_engage_tracker[squad.squad_id]:
            if fight_result in self.SQUAD_DISENGAGE_THRESHOLD:
                self._squad_id_to_engage_tracker[squad.squad_id] = False
        # not engaging, check if we can
        elif fight_result in self.SQUAD_ENGAGE_THRESHOLD:
            self._squad_id_to_engage_tracker[squad.squad_id] = True
