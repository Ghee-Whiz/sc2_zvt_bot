from random import choice

from ares import AresBot
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import DropCargo, KeepUnitSafe, PathUnitToTarget
from ares.behaviors.macro import BuildStructure
from ares.consts import TOWNHALL_TYPES
from cython_extensions import (
    cy_center,
    cy_distance_to_squared,
    cy_in_pathing_grid_ma,
    cy_sorted_by_distance_to,
    cy_towards,
    cy_unit_pending,
)
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from ares.consts import UnitRole

from bot.combat.base_combat import BaseCombat
from bot.combat.medivac_mine_drops import MedivacMineDrops
from bot.combat.mine_combat import MineCombat
from bot.openings.bio import Bio
from bot.openings.opening_base import OpeningBase
from bot.openings.reapers import Reapers

ARMY_TYPES: set[UnitTypeId] = {
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.MEDIVAC,
    UnitTypeId.WIDOWMINE,
    UnitTypeId.MARINE,
    UnitTypeId.MARAUDER,
    UnitTypeId.SIEGETANK,
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.VIKINGFIGHTER,
    UnitTypeId.GHOST,
}
CHANGELING_TYPES: set[UnitTypeId] = {
    UnitTypeId.CHANGELING,
    UnitTypeId.CHANGELINGMARINE,
    UnitTypeId.CHANGELINGMARINESHIELD,
    UnitTypeId.CHANGELINGZEALOT,
    UnitTypeId.CHANGELINGZERGLING,
    UnitTypeId.CHANGELINGZERGLINGWINGS,
}
DROP_ROLES: set[UnitRole] = {
    UnitRole.DROP_SHIP,
    UnitRole.DROP_UNITS_TO_LOAD,
    UnitRole.DROP_UNITS_ATTACKING,
}
MINE_TYPES: set[UnitTypeId] = {UnitTypeId.WIDOWMINE, UnitTypeId.WIDOWMINEBURROWED}
STEAL_FROM_ROLES: set[UnitRole] = {UnitRole.ATTACKING, UnitRole.CONTROL_GROUP_FIVE}


class MassMine(OpeningBase):
    _bio: OpeningBase
    _reapers: OpeningBase
    _mine_combat: BaseCombat
    _mine_drops: BaseCombat
    _natural_position: Point2
    _main_ramp_pos: Point2

    def __init__(self):
        super().__init__()
        # {med_tag: {"mine_tags": {tag1, tag2, ...}, "target": Point2(...)}}
        self._medivac_tag_to_mine_tracker: dict[int, dict] = dict()
        self.MIN_HEALTH_MEDIVAC_PERC: float = 0.3
        # Track which bases have defense mines: {townhall_tag: [mine_tag1, mine_tag2]}
        self._base_defense_mines: dict[int, list[int]] = dict()

        self._defensive_mine_positions: dict[Point2, Point2] = dict()
        self._main_ramp_mines: list[int] = []
        self.defensive: bool = True

    def _enemy_armored_ground_threat(self) -> bool:
        return any(
            u.type_id
            in {
                UnitTypeId.ROACH,
                UnitTypeId.RAVAGER,
                UnitTypeId.HYDRALISK,
                UnitTypeId.LURKERMP,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.STALKER,
                UnitTypeId.IMMORTAL,
                UnitTypeId.MARAUDER,
                UnitTypeId.SIEGETANK,
                UnitTypeId.SIEGETANKSIEGED,
            }
            for u in self.ai.enemy_units
        ) or any(
            s.type_id in {UnitTypeId.ROACHWARREN, UnitTypeId.HYDRALISKDEN}
            for s in self.ai.enemy_structures
        )

    @property
    def army_comp(self) -> dict:
        own_army = self.ai.mediator.get_own_army_dict
        n_mines = (
            len(own_army[UnitTypeId.WIDOWMINE])
            + len(own_army[UnitTypeId.WIDOWMINEBURROWED])
            + int(cy_unit_pending(self.ai, UnitTypeId.WIDOWMINE))
        )
        n_medis = len(own_army[UnitTypeId.MEDIVAC]) + int(
            cy_unit_pending(self.ai, UnitTypeId.MEDIVAC)
        )
        n_tanks = (
            len(own_army[UnitTypeId.SIEGETANK])
            + len(own_army[UnitTypeId.SIEGETANKSIEGED])
            + int(cy_unit_pending(self.ai, UnitTypeId.SIEGETANK))
        )
        has_fac_tl = bool(self.ai.structures(UnitTypeId.FACTORYTECHLAB).ready)
        has_rax_tl = bool(self.ai.structures(UnitTypeId.BARRACKSTECHLAB).ready)
        armored_threat = self._enemy_armored_ground_threat()

        # Stay pure Mine+Medivac ONLY for the opening drop wave (<4:30, 1 base, <8 mines, no Roaches/Hydras/Stalkers);
        # then IMMEDIATELY layer Marines, Marauders, and Siege Tanks so Roach/Hydra counterattacks never walk over us!
        if (
            len(self.ai.townhalls) < 2
            and self.ai.time < 270.0
            and n_mines < 8
            and not armored_threat
        ):
            return {
                UnitTypeId.WIDOWMINE: {"proportion": 0.78, "priority": 1},
                UnitTypeId.MEDIVAC: {"proportion": 0.22, "priority": 0},
            }

        comp: dict = {
            UnitTypeId.MARINE: {
                "proportion": 0.34 if has_rax_tl else 0.48,
                "priority": 0,
            },
        }
        if has_rax_tl:
            comp[UnitTypeId.MARAUDER] = {
                "proportion": 0.22 if armored_threat else 0.16,
                "priority": 0,
            }
        if has_fac_tl:
            comp[UnitTypeId.SIEGETANK] = {
                "proportion": 0.24 if armored_threat else 0.18,
                "priority": 0 if n_tanks < 6 else 1,
            }
        if n_mines < 14:
            comp[UnitTypeId.WIDOWMINE] = {"proportion": 0.16, "priority": 1}
        if n_medis < 5:
            comp[UnitTypeId.MEDIVAC] = {
                "proportion": 0.14,
                "priority": 0 if n_medis < 2 else 1,
            }
        enemy_air = sum(
            1
            for u in self.ai.enemy_units
            if u.is_flying and u.type_id not in {UnitTypeId.OVERLORD, UnitTypeId.OVERSEER}
        )
        if enemy_air >= 2:
            n_vikings = len(own_army[UnitTypeId.VIKINGFIGHTER]) + int(
                cy_unit_pending(self.ai, UnitTypeId.VIKINGFIGHTER)
            )
            if n_vikings < min(10, enemy_air + 2):
                comp[UnitTypeId.VIKINGFIGHTER] = {"proportion": 0.18, "priority": 0}
        return comp

    @property
    def upgrade_list(self) -> list[UpgradeId]:
        if len(self.ai.townhalls) < 2:
            return [UpgradeId.DRILLCLAWS]
        return [
            UpgradeId.DRILLCLAWS,
            UpgradeId.STIMPACK,
            UpgradeId.SHIELDWALL,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
            UpgradeId.TERRANINFANTRYARMORSLEVEL1,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
            UpgradeId.TERRANINFANTRYARMORSLEVEL2,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
            UpgradeId.TERRANINFANTRYARMORSLEVEL3,
            UpgradeId.HISECAUTOTRACKING,
        ]

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._reapers = Reapers()
        await self._reapers.on_start(ai)
        self._bio = Bio()
        await self._bio.on_start(ai)

        self._mine_combat = MineCombat(ai, ai.config, ai.mediator)
        self._mine_drops = MedivacMineDrops(ai, ai.config, ai.mediator)
        self._natural_position: Point2 = Point2(
            cy_towards(self.ai.mediator.get_own_nat, self.ai.game_info.map_center, 7.0)
        )
        self._main_ramp_pos = Point2(
            cy_towards(
                self.ai.main_base_ramp.top_center,
                self.ai.main_base_ramp.bottom_center,
                2.5,
            )
        )

        # Cache defensive mine positions IN FRONT of each base toward map_center (NEVER inside
        # our own mineral line where Widow Mine splash kills 8+ of our own SCVs!)
        for el in self.ai.expansion_locations_list:
            position: Point2 = Point2(
                cy_towards(el, self.ai.game_info.map_center, 5.5)
            )
            self._defensive_mine_positions[el] = position

    async def on_step(self) -> None:
        if self.ai.build_order_runner.build_completed:
            self._macro()

        self._manage_bunkers()
        await self._bio.on_step()
        await self._reapers.on_step()

        real_home_threats = [
            e
            for e in self.ai.mediator.get_main_ground_threats_near_townhall
            if e.type_id not in CHANGELING_TYPES
        ]
        if (
            not self.ai.mediator.get_did_enemy_rush
            and self.ai.time > 300.0
            and not real_home_threats
        ):
            self.defensive = False

        # leave a couple mines on the main ramp for defense
        self._handle_main_ramp_mines()
        # assign a couple mines to go in each base for defense
        self._assign_base_defense_mines()
        # aggressive drops
        self._handle_drops()
        # handle mines that have lost their medivac
        self._cleanup_orphaned_drop_mines()

        # handle all left over mines
        main_force: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.ATTACKING
        )
        _target: Point2 = (
            self._natural_position if self.ai.time < 300.0 else self.attack_target
        )
        self._mine_combat.execute(
            main_force(MINE_TYPES), target=_target, stay_burrowed=self.defensive
        )
        medivacs: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.CONTROL_GROUP_FIVE
        )

        # handle medivacs not currently dropping
        air_grid = self.ai.mediator.get_air_grid
        for medivac in medivacs:
            medivac_maneuver: CombatManeuver = CombatManeuver()
            medivac_maneuver.add(KeepUnitSafe(medivac, grid=air_grid))
            if medivac.has_cargo and cy_in_pathing_grid_ma(air_grid, medivac.position):
                medivac_maneuver.add(DropCargo(medivac, medivac.position))
            medivac_maneuver.add(
                PathUnitToTarget(medivac, air_grid, self._natural_position)
            )
            self.ai.register_behavior(medivac_maneuver)

        # send base defence mines to their positions
        for th_tag, mine_tags in self._base_defense_mines.items():
            th: Unit | None = self.ai.unit_tag_dict.get(th_tag, None)
            if not th:
                continue

            position: Point2 | None = self._defensive_mine_positions.get(th.position)
            if position is None:
                continue
            for mine_tag in mine_tags:
                mine: Unit | None = self.ai.unit_tag_dict.get(mine_tag, None)
                if not mine or mine.is_burrowed:
                    continue

                self._mine_combat.execute(
                    [mine],
                    target=position,
                    stay_burrowed=True,
                    burrow_at_distance_sq=3.0,
                )

    def _manage_bunkers(self) -> None:
        own_s = self.ai.mediator.get_own_structures_dict
        bunkers = [b for b in own_s[UnitTypeId.BUNKER] if b.is_ready]
        if not bunkers:
            return
        enemy_combat = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and e.type_id not in CHANGELING_TYPES
            and e.type_id not in {UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.DRONE, UnitTypeId.OVERLORD}
        ]
        own_army = self.ai.mediator.get_own_army_dict
        bio_loaders = list(own_army[UnitTypeId.MARAUDER]) + list(own_army[UnitTypeId.MARINE])
        for bunker in bunkers:
            near_threats = any(
                cy_distance_to_squared(e.position, bunker.position) <= 256.0
                for e in enemy_combat
            )
            if near_threats and bunker.cargo_left > 0:
                nearby_bio = sorted(
                    (
                        u
                        for u in bio_loaders
                        if cy_distance_to_squared(u.position, bunker.position) <= 144.0
                    ),
                    key=lambda u: (
                        0 if u.type_id == UnitTypeId.MARAUDER else 1,
                        cy_distance_to_squared(u.position, bunker.position),
                    ),
                )
                for u in nearby_bio[: bunker.cargo_left]:
                    bunker(AbilityId.LOAD_BUNKER, u)
            elif not near_threats and bunker.cargo_used > 0:
                if not any(
                    cy_distance_to_squared(e.position, bunker.position) <= 361.0
                    for e in enemy_combat
                ):
                    bunker(AbilityId.UNLOADALL_BUNKER)

    def _handle_drops(self) -> None:
        self._execute_drops()
        if not self.ai.mediator.get_main_ground_threats_near_townhall:
            self._assign_mine_drops()
        self._unassign_mine_drops(UnitRole.ATTACKING)

    def _assign_base_defense_mines(self) -> None:
        """Assign 2 widow mines to defend each base mineral line, spaced apart."""

        for townhall in self.ai.townhalls:
            th_tag: int = townhall.tag
            if townhall.position not in self._defensive_mine_positions:
                continue

            # Clean up dead mines from tracking
            if th_tag in self._base_defense_mines:
                self._base_defense_mines[th_tag] = [
                    tag
                    for tag in self._base_defense_mines[th_tag]
                    if tag in self.ai.unit_tag_dict
                ]
            else:
                self._base_defense_mines[th_tag] = []

            # Check how many defense mines this base has
            current_count: int = len(self._base_defense_mines[th_tag])

            if current_count >= 2:
                continue

            # Need more defense mines
            needed: int = 2 - current_count

            # Get available mines from STEAL_FROM_ROLES
            available_units: Units = self.ai.mediator.get_units_from_roles(
                roles=STEAL_FROM_ROLES
            )
            available_mines: list[Unit] = [
                u for u in available_units if u.type_id in MINE_TYPES
            ]

            if not available_mines:
                continue

            # Get closest mines to this townhall
            closest_mines: list[Unit] = cy_sorted_by_distance_to(
                available_mines, townhall.position
            )[:needed]

            # Assign each mine to defense
            for i, mine in enumerate(closest_mines):
                if not self.ai.mediator.is_position_safe(
                    grid=self.ai.mediator.get_air_grid, position=mine.position
                ):
                    continue
                self.ai.mediator.assign_role(tag=mine.tag, role=UnitRole.BASE_DEFENDER)
                self._base_defense_mines[th_tag].append(mine.tag)
                if mine.is_burrowed:
                    mine(AbilityId.BURROWUP_WIDOWMINE)

    def _cleanup_orphaned_drop_mines(self) -> None:
        """Reassign any DROP_UNITS_TO_LOAD mines not in tracker back to ATTACKING."""
        # Get all mine tags that are currently in active drops
        tracked_mine_tags: set[int] = set()
        for tracker_info in self._medivac_tag_to_mine_tracker.values():
            tracked_mine_tags.update(tracker_info["mine_tags"])

        # Get all units with DROP_UNITS_TO_LOAD role
        units_to_load: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.DROP_UNITS_TO_LOAD
        )

        # Reassign any that aren't in the tracker
        for unit in units_to_load:
            if unit.type_id in MINE_TYPES and unit.tag not in tracked_mine_tags:
                self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    def on_unit_created(self, unit: Unit) -> None:
        if (
            unit.type_id == UnitTypeId.MEDIVAC
            and len(self._medivac_tag_to_mine_tracker) < 4
        ):
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.CONTROL_GROUP_FIVE)
        elif unit.type_id in ARMY_TYPES:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    def _execute_drops(self) -> None:
        self._mine_drops.execute(
            self.ai.mediator.get_units_from_roles(roles=DROP_ROLES),
            medivac_tag_to_mine_tracker=self._medivac_tag_to_mine_tracker,
        )

    def _macro(self):
        own_army = self.ai.mediator.get_own_army_dict
        own_s = self.ai.mediator.get_own_structures_dict
        n_mines = len(own_army[UnitTypeId.WIDOWMINE]) + len(
            own_army[UnitTypeId.WIDOWMINEBURROWED]
        )
        real_home_threats = [
            e
            for e in self.ai.mediator.get_main_ground_threats_near_townhall
            if e.type_id not in CHANGELING_TYPES
        ]
        # Expand to CC2 cleanly around 3:15-3:45 behind our first 4-mine drop (not 5:08!)
        total_ccs = len(self.ai.townhalls) + int(
            self.ai.already_pending(UnitTypeId.COMMANDCENTER)
        )
        saving_cc2 = (
            total_ccs < 2
            and self.ai.time >= 195.0
            and (n_mines >= 4 or self.ai.time >= 230.0)
            and not real_home_threats
        )
        if saving_cc2:
            if self.ai.minerals >= 400:
                from ares.behaviors.macro import ExpansionController

                self.ai.register_behavior(ExpansionController(to_count=2, max_pending=1))
            return

        # Priority Siege Tank training on FactoryTechLab once expanded or facing Roaches/Hydras/Stalkers
        # so 75m Widow Mines never starve 150m/125g Siege Tanks!
        hold_freeflow = False
        armored_threat = self._enemy_armored_ground_threat()
        if (len(self.ai.townhalls) >= 2 or self.ai.time >= 270.0 or armored_threat) and self.ai.supply_left >= 3:
            n_tanks = (
                len(own_army[UnitTypeId.SIEGETANK])
                + len(own_army[UnitTypeId.SIEGETANKSIEGED])
                + int(cy_unit_pending(self.ai, UnitTypeId.SIEGETANK))
            )
            desired_tanks = 6 if armored_threat else 4
            if n_tanks < desired_tanks:
                for fac in own_s[UnitTypeId.FACTORY]:
                    if fac.is_ready and fac.is_idle and fac.has_techlab:
                        if self.ai.minerals >= 150 and self.ai.vespene >= 125:
                            fac.train(UnitTypeId.SIEGETANK)
                            break
                        elif self.ai.vespene >= 125 and self.ai.minerals >= 50:
                            hold_freeflow = True
                            break

        # Scale Barracks + TechLab/Reactor on 2+ bases so Bio+Tank transition actually spends minerals!
        if len(self.ai.townhalls) >= 2:
            rax_list = own_s[UnitTypeId.BARRACKS]
            total_rax = len(rax_list) + int(self.ai.already_pending(UnitTypeId.BARRACKS))
            target_rax = 4 if len(self.ai.townhalls) >= 3 else 3
            if (
                total_rax < target_rax
                and self.ai.minerals >= 220
                and self.ai.can_afford(UnitTypeId.BARRACKS)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.BARRACKS,
                        to_count=total_rax + 1,
                    )
                )
            has_rax_tl = any(r.has_techlab for r in rax_list) or bool(
                own_s[UnitTypeId.BARRACKSTECHLAB]
            )
            for rax in rax_list:
                if rax.is_ready and rax.is_idle and not rax.has_add_on:
                    if not has_rax_tl and self.ai.can_afford(UnitTypeId.BARRACKSTECHLAB):
                        rax.build(UnitTypeId.BARRACKSTECHLAB)
                        break
                    if has_rax_tl and self.ai.can_afford(UnitTypeId.BARRACKSREACTOR):
                        rax.build(UnitTypeId.BARRACKSREACTOR)
                        break
            # Natural Bunker vs Roach/Hydra/Stalker counterattack
            bunkers_total = len(own_s[UnitTypeId.BUNKER]) + int(
                self.ai.already_pending(UnitTypeId.BUNKER)
            )
            if (
                armored_threat
                and bunkers_total < 1
                and any(r.is_ready for r in rax_list)
                and self.ai.can_afford(UnitTypeId.BUNKER)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.BUNKER,
                        closest_to=self._natural_position,
                        to_count=1,
                        bunker=True,
                    )
                )

        freeflow_mode: bool = True
        if self.ai.time < 300.0 and not cy_unit_pending(self.ai, UnitTypeId.MEDIVAC):
            freeflow_mode = False
        production_controller_enabled: bool = True
        if self.ai.mediator.get_own_structures_dict[UnitTypeId.BARRACKSFLYING]:
            production_controller_enabled = False
        self._generic_macro_plan(
            self.army_comp,
            self.ai.start_location,
            self.upgrade_list,
            add_hellions=False,
            add_upgrades=True,
            can_expand=True,
            freeflow_mode=freeflow_mode,
            upgrade_to_pfs=True,
            production_controller_enabled=production_controller_enabled,
            num_one_base_workers=22,
            hold_freeflow=hold_freeflow,
        )

        # Build missile turrets at each base
        if self.ai.minerals > 300.0 and not self.ai.structure_pending(
            UnitTypeId.MISSILETURRET
        ):
            eng_bay_ready: bool = (
                len(
                    [
                        s
                        for s in self.ai.mediator.get_own_structures_dict[
                            UnitTypeId.ENGINEERINGBAY
                        ]
                        if s.is_ready
                    ]
                )
                > 0
            )
            if not eng_bay_ready:
                return

            for townhall in self.ai.townhalls:
                if not self.ai.can_afford(
                    UnitTypeId.MISSILETURRET
                ) or self.ai.structure_pending(UnitTypeId.MISSILETURRET):
                    break

                location: Point2 = min(
                    self.ai.expansion_locations_list,
                    key=lambda p: cy_distance_to_squared(p, townhall.position),
                )
                existing_turrets: list[Unit] = [
                    s
                    for s in self.ai.structures
                    if s.type_id == UnitTypeId.MISSILETURRET
                    and cy_distance_to_squared(location, s.position) < 200.0
                ]
                if len(existing_turrets) < 2:
                    self.ai.register_behavior(
                        BuildStructure(
                            location, UnitTypeId.MISSILETURRET, closest_to=location
                        )
                    )

    def _assign_mine_drops(self) -> None:
        """Assign available medivacs and mines to new drop operations."""
        # Get units with ATTACKING or DEFENDING roles only
        available_units: Units = self.ai.mediator.get_units_from_roles(
            roles=STEAL_FROM_ROLES
        )
        if not available_units:
            return

        # Find available medivacs (not already assigned to a drop)
        medivacs: list[Unit] = [
            m
            for m in available_units
            if m.type_id == UnitTypeId.MEDIVAC
            and m.tag not in self._medivac_tag_to_mine_tracker
            and m.health_percentage >= 1.0
        ]
        if not medivacs:
            return

        # Find available widow mines (not already assigned to a drop)
        already_assigned_mine_tags: set[int] = set()
        for tracker in self._medivac_tag_to_mine_tracker.values():
            already_assigned_mine_tags.update(tracker["mine_tags"])

        mines: list[Unit] = [
            m
            for m in available_units
            if m.type_id in MINE_TYPES and m.tag not in already_assigned_mine_tags
        ]

        # Need at least 1 medivac and 4 mines
        if not mines or len(mines) < 4:
            return

        # Pick the first available medivac and closest 4 mines
        medivac: Unit = medivacs[0]
        selected_mines: list[Unit] = cy_sorted_by_distance_to(mines, medivac.position)[
            :4
        ]

        # Assign roles
        self.ai.mediator.assign_role(tag=medivac.tag, role=UnitRole.DROP_SHIP)
        for mine in selected_mines:
            self.ai.mediator.assign_role(tag=mine.tag, role=UnitRole.DROP_UNITS_TO_LOAD)
            if mine.is_burrowed:
                mine(AbilityId.BURROWUP_WIDOWMINE)

        # Calculate drop target
        target_base: Point2 = self.ai.enemy_start_locations[0]
        if self.ai.enemy_structures(TOWNHALL_TYPES):
            target_base = choice(
                [th.position for th in self.ai.enemy_structures(TOWNHALL_TYPES)]
            )

        drop_target: Point2 = Point2(
            cy_towards(target_base, self.ai.game_info.map_center, -4.0)
        )

        # Create tracker entry (store initial tags only - never modify)
        self._medivac_tag_to_mine_tracker[medivac.tag] = {
            "mine_tags": frozenset({mine.tag for mine in selected_mines}),
            "target": drop_target,
        }

    def _unassign_mine_drops(self, switch_to: UnitRole) -> None:
        """Clean up drop tracker entries when drops complete or fail."""
        if not self._medivac_tag_to_mine_tracker:
            return

        tags_to_remove: list[int] = []
        grid = self.ai.mediator.get_air_grid

        for med_tag, tracker in list(self._medivac_tag_to_mine_tracker.items()):
            medivac: Unit | None = self.ai.unit_tag_dict.get(med_tag, None)

            # Medivac died - remove tracker only
            if not medivac:
                tags_to_remove.append(med_tag)
                continue

            # Low health medivac - emergency drop and remove tracker
            if (
                medivac.health_percentage <= self.MIN_HEALTH_MEDIVAC_PERC
                and cy_in_pathing_grid_ma(grid, medivac.position)
            ):
                self.ai.mediator.assign_role(tag=medivac.tag, role=switch_to)
                self.ai.register_behavior(
                    DropCargo(unit=medivac, target=medivac.position)
                )
                tags_to_remove.append(med_tag)
                continue

            # Medivac has cargo - drop in progress, don't touch
            if medivac.has_cargo:
                continue

            # No cargo - check if any of the original mines still exist with DROP roles
            original_mine_tags: set[int] = set(tracker["mine_tags"])
            mines_with_drop_roles: list[Unit] = [
                u
                for u in self.ai.mediator.get_units_from_roles(roles=DROP_ROLES)
                if u.tag in original_mine_tags and u.type_id in MINE_TYPES
            ]

            # All original mines are gone or no longer have DROP roles - mission complete
            if not mines_with_drop_roles:
                self.ai.mediator.assign_role(tag=medivac.tag, role=switch_to)
                tags_to_remove.append(med_tag)

        # Clean up completed drops
        for tag in tags_to_remove:
            del self._medivac_tag_to_mine_tracker[tag]

    def _handle_main_ramp_mines(self):
        """Assign 2 widow mines to defend the main ramp."""
        # Cleanup dead mine tags
        self._main_ramp_mines = [
            tag for tag in self._main_ramp_mines if tag in self.ai.unit_tag_dict
        ]

        # Return if we already have enough mines
        if len(self._main_ramp_mines) >= 1:
            # Handle existing ramp mines
            for mine_tag in self._main_ramp_mines:
                mine = self.ai.unit_tag_dict.get(mine_tag)
                if not mine:
                    continue
                self._mine_combat.execute(
                    [mine],
                    target=self._main_ramp_pos,
                    burrow_at_distance_sq=1.5,
                    stay_burrowed=True,
                )

        # Need more mines
        needed = 2 - len(self._main_ramp_mines)
        if needed <= 0:
            return
        available_units = self.ai.mediator.get_units_from_roles(roles=STEAL_FROM_ROLES)
        available_mines = [u for u in available_units if u.type_id in MINE_TYPES]

        if not available_mines:
            return

        # Get closest mines to ramp
        closest_mines = cy_sorted_by_distance_to(available_mines, self._main_ramp_pos)[
            :needed
        ]

        # Assign each mine to ramp defense
        for mine in closest_mines:
            self.ai.mediator.assign_role(tag=mine.tag, role=UnitRole.CONTROL_GROUP_ONE)
            self._main_ramp_mines.append(mine.tag)
            if mine.is_burrowed:
                mine(AbilityId.BURROWUP_WIDOWMINE)
