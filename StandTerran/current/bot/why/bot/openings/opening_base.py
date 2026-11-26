from abc import ABCMeta, abstractmethod
from itertools import cycle

import numpy as np
from ares.consts import UnitRole

from ares import AresBot
from ares.behaviors.macro import (
    AutoSupply,
    BuildStructure,
    BuildWorkers,
    ExpansionController,
    GasBuildingController,
    MacroPlan,
    ProductionController,
    SpawnController,
    UpgradeCCs,
    UpgradeController,
)
from ares.cache import property_cache_once_per_frame
from cython_extensions import cy_distance_to_squared, cy_find_units_center_mass
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.units import Units

from bot.openings.proxy_construction_manager import ProxyConstructionManager
from bot.consts import ATTACK_TARGET_IGNORE


class OpeningBase(metaclass=ABCMeta):
    ai: AresBot

    def __init__(self):
        super().__init__()
        self.expansions_generator = None
        self.current_base_target: Point2 = Point2((0, 0))
        self.proxy_construction_manager: ProxyConstructionManager | None = None

    @abstractmethod
    async def on_start(self, ai: AresBot) -> None:
        self.ai = ai
        self.current_base_target = ai.enemy_start_locations[0]
        self.proxy_construction_manager = ProxyConstructionManager(ai)

    @abstractmethod
    async def on_step(self, target: Point2 | None = None) -> None:
        pass

    def _calculate_proxy_location(self) -> Point2:
        potential_locations: list[
            tuple[Point2, float]
        ] = self.ai.mediator.get_enemy_expansions[2:6]

        closest = potential_locations[0]
        closest_dist: float = 998000.0
        grid: np.ndarray = self.ai.mediator.get_ground_grid
        target: Point2 = self.ai.enemy_start_locations[0]

        for loc in potential_locations:
            if path := self.ai.mediator.find_raw_path(
                start=target, target=loc[0], grid=grid, sensitivity=2
            ):
                dist: int = len(path)
                if dist < closest_dist:
                    closest_dist = dist
                    closest = loc[0]

        return closest

    def _generic_macro_plan(
        self,
        army_comp: dict,
        build_location: Point2,
        upgrades: list[UpgradeId],
        add_hellions: bool = True,
        add_upgrades: bool = True,
        freeflow_mode: bool = True,
        can_expand: bool = True,
        upgrade_to_pfs: bool = True,
        production_controller_enabled: bool = True,
        num_one_base_workers: int = 20,
        max_workers: int = 60,
        num_gas_buildings: int = 100,
        max_pending_gas_buildings: int = 1,
        can_add_orbital: bool = True,
        add_production_at_bank: tuple[int, int] = (700, 700),
        hold_freeflow: bool = False,
    ) -> None:
        # Delay Engineering Bay until 2+ bases AND >=3:50 (or >=14 army supply) so early defense
        # minerals buy Marines/Marauders/Tanks instead of a 1:40 EBay!
        if (
            upgrade_to_pfs
            and len(self.ai.townhalls) > 1
            and (self.ai.time >= 230.0 or self.ai.supply_army >= 14)
        ):
            ebays_total = len(
                self.ai.mediator.get_own_structures_dict[UnitTypeId.ENGINEERINGBAY]
            ) + int(self.ai.already_pending(UnitTypeId.ENGINEERINGBAY))
            desired_ebays = 2 if (len(self.ai.townhalls) >= 3 and self.ai.time >= 420.0) else 1
            if ebays_total < desired_ebays and self.ai.can_afford(
                UnitTypeId.ENGINEERINGBAY
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        build_location,
                        UnitTypeId.ENGINEERINGBAY,
                        to_count=desired_ebays,
                    )
                )

        # Proactive Armory once +1 Infantry Weapons is >=45% (or 7:00) on 2+ bases AND >=5:30
        # so we NEVER sink 150m/100g into a 3:16 Armory while defending early 2-Gate/Roach pushes!
        if (
            add_upgrades
            and len(self.ai.townhalls) >= 2
            and self.ai.time >= 330.0
            and self.ai.mediator.get_own_structures_dict[UnitTypeId.FACTORY]
            and not self.ai.structure_present_or_pending(UnitTypeId.ARMORY)
            and (
                UpgradeId.TERRANINFANTRYWEAPONSLEVEL1 in self.ai.state.upgrades
                or self.ai.already_pending_upgrade(
                    UpgradeId.TERRANINFANTRYWEAPONSLEVEL1
                )
                >= 0.45
                or self.ai.time >= 420.0
            )
            and self.ai.can_afford(UnitTypeId.ARMORY)
        ):
            self.ai.register_behavior(
                BuildStructure(build_location, UnitTypeId.ARMORY, to_count=1)
            )

        # Normalize army_comp proportions so SpawnController never trips assert isclose(sum, 1.0)
        norm_comp: dict = army_comp
        if army_comp:
            total_prop = sum(float(v.get("proportion", 0.0)) for v in army_comp.values())
            if total_prop > 0.0 and abs(total_prop - 1.0) > 1e-4:
                norm_comp = {
                    k: {**v, "proportion": float(v["proportion"]) / total_prop}
                    for k, v in army_comp.items()
                }

        macro_plan: MacroPlan = MacroPlan()

        # Rotate Supply Depot build base once main has >=10 nearby depots so AutoSupply
        # never exhausts main placement slots and freezes MacroPlan!
        supply_base: Point2 = self.ai.start_location
        own_depots = (
            self.ai.mediator.get_own_structures_dict[UnitTypeId.SUPPLYDEPOT]
            + self.ai.mediator.get_own_structures_dict[UnitTypeId.SUPPLYDEPOTLOWERED]
        )
        main_depots = sum(
            1
            for d in own_depots
            if cy_distance_to_squared(d.position, self.ai.start_location) < 400.0
        )
        if main_depots >= 10 and len(self.ai.townhalls.ready) >= 2:
            supply_base = min(
                self.ai.townhalls.ready,
                key=lambda th: sum(
                    1
                    for d in own_depots
                    if cy_distance_to_squared(d.position, th.position) < 400.0
                ),
            ).position
        # Never let AutoSupply permanently short-circuit MacroPlan when we already have minerals!
        macro_plan.add(
            AutoSupply(
                supply_base,
                return_true_if_supply_required=(
                    self.ai.supply_left <= 2 and self.ai.minerals < 150
                ),
            )
        )
        # Proactive extra depot buffer (Colab 12_sweep_supply_buffer winner: supply_buffer=7!)
        pending_depots = int(self.ai.structure_pending(UnitTypeId.SUPPLYDEPOT))
        max_pending_depots = 2 if self.ai.supply_used >= 34 else 1
        depot_margin = 7 if self.ai.supply_used >= 34 else 6
        if (
            self.ai.supply_cap < 200
            and self.ai.supply_used >= 24
            and self.ai.supply_left <= depot_margin
            and pending_depots < max_pending_depots
            and self.ai.can_afford(UnitTypeId.SUPPLYDEPOT)
        ):
            macro_plan.add(
                BuildStructure(
                    supply_base,
                    UnitTypeId.SUPPLYDEPOT,
                    to_count=len(own_depots) + pending_depots + 1,
                )
            )

        # Phobos base-index CC policy: Base 1-2 = Orbital Command (MULE/Scan), Base 3+ = Planetary Fortress.
        # Count ORBITALCOMMANDFLYING too so lifting an Orbital NEVER turns Base 3 into a 3rd Orbital instead of PF!
        # Use prioritize=False on PF so low gas (<150g) NEVER blocks BuildWorkers/SpawnController!
        own_structs = self.ai.mediator.get_own_structures_dict
        orbitals_count: int = (
            len(own_structs[UnitTypeId.ORBITALCOMMAND])
            + len(own_structs[UnitTypeId.ORBITALCOMMANDFLYING])
            + int(self.ai.already_pending(UnitTypeId.ORBITALCOMMAND))
        )
        pfs_count: int = len(own_structs[UnitTypeId.PLANETARYFORTRESS]) + int(
            self.ai.already_pending(UnitTypeId.PLANETARYFORTRESS)
        )
        # Maru comeback macro: Base 1-2 = Orbital, Base 3-4 = PF, and once >=2 PFs shield
        # our outer bases allow a 3rd macro Orbital for triple MULE economy + unlimited Scans!
        desired_orbitals = 3 if pfs_count >= 2 else 2
        has_ready_ebay = any(
            eb.is_ready for eb in own_structs[UnitTypeId.ENGINEERINGBAY]
        )
        naked_ready_ccs = [
            cc
            for cc in own_structs[UnitTypeId.COMMANDCENTER]
            if cc.is_ready and cc.is_idle
        ]
        # Prevent BuildWorkers/SpawnController from locking a finished CC3/CC4 into SCV queues
        # when gas is 75-149g (~2-3s away from Planetary Fortress!) so CC3/CC4 ALWAYS morph PF!
        saving_for_pf = (
            upgrade_to_pfs
            and orbitals_count >= desired_orbitals
            and has_ready_ebay
            and bool(naked_ready_ccs)
            and self.ai.minerals >= 150
            and 75 <= self.ai.vespene < 150
        )
        if can_add_orbital and orbitals_count < desired_orbitals:
            macro_plan.add(
                UpgradeCCs(
                    UnitTypeId.ORBITALCOMMAND,
                    prioritize=(orbitals_count < 2 and self.ai.minerals < 250),
                )
            )
        elif upgrade_to_pfs and has_ready_ebay:
            macro_plan.add(UpgradeCCs(UnitTypeId.PLANETARYFORTRESS, prioritize=False))
        elif can_add_orbital:
            macro_plan.add(UpgradeCCs(UnitTypeId.ORBITALCOMMAND, prioritize=False))

        # Prioritize SCVs BEFORE army so 2+ bases saturate cleanly (Phobos: 36-39 SCVs @ 5m)
        num_workers: int = (
            num_one_base_workers
            if len(self.ai.townhalls) <= 1
            else (min(max_workers, len(self.ai.townhalls) * 22))
        )
        if not saving_for_pf:
            macro_plan.add(BuildWorkers(num_workers))

        # Early Natural CC priority (before 5:20 when <2 CCs, matching Phobos's ~3:50 CC2)
        # + Mid-game 3rd/4th CC priority so we NEVER get stuck on 2 bases (45 SCVs) vs 5-base Zerg!
        total_ccs = len(self.ai.townhalls) + int(
            self.ai.already_pending(UnitTypeId.COMMANDCENTER)
        )
        home_ground_threats = self.ai.mediator.get_main_ground_threats_near_townhall
        home_air_threats = self.ai.mediator.get_main_air_threats_near_townhall
        under_home_attack = bool(home_ground_threats or home_air_threats)
        serious_home_attack = (
            len(home_ground_threats) + len(home_air_threats) >= 4
        )
        is_tvp = self.ai.enemy_race == Race.Protoss
        want_early_nat = can_expand and total_ccs < 2 and self.ai.time < 320.0
        # Also trigger expansion if an existing base is nearly mined out (<6 patches nearby)
        mined_out_base = any(
            sum(
                1
                for mf in self.ai.mineral_field
                if cy_distance_to_squared(mf.position, th.position) <= 121.0
            )
            < 6
            for th in self.ai.townhalls
            if th.is_ready and not th.is_flying
        )
        want_mid_expand = (
            can_expand
            and (not serious_home_attack or (mined_out_base and self.ai.minerals >= 550))
            and (
                (
                    total_ccs == 2
                    and self.ai.supply_workers >= 44
                    and self.ai.time >= 300.0
                    and (self.ai.supply_army >= 22 or self.ai.minerals >= 850)
                )
                or (
                    total_ccs == 3
                    and (
                        (
                            self.ai.supply_workers >= 44
                            and self.ai.time >= 450.0
                            and (self.ai.supply_army >= 32 or self.ai.minerals >= 900)
                        )
                        or (mined_out_base and self.ai.time >= 420.0)
                    )
                )
                or (
                    total_ccs == 4
                    and (
                        (self.ai.supply_workers >= 54 and self.ai.time >= 600.0)
                        or (mined_out_base and self.ai.time >= 540.0)
                    )
                )
            )
        )
        if want_early_nat and self.ai.minerals >= 400:
            macro_plan.add(ExpansionController(to_count=2, max_pending=1))
        elif want_mid_expand and self.ai.minerals >= 400:
            macro_plan.add(ExpansionController(to_count=total_ccs + 1, max_pending=1))

        # SpawnController runs BEFORE ProductionController/UpgradeController so building spam
        # never starves army training. Pause briefly when saving for CC2 (~1:45-3:00) or CC3/CC4.
        saving_early_nat = (
            want_early_nat
            and not under_home_attack
            and self.ai.time >= (150.0 if is_tvp else 185.0)
            and self.ai.minerals >= 220
        )
        # Brief ~8-10s save for CC3/CC4 when safe & army >= 26 so freeflow 5-Rax Marine production
        # never traps us on 2 bases (45 SCVs) for 20+ minutes!
        saving_mid_expand = (
            want_mid_expand
            and not under_home_attack
            and self.ai.minerals < 400
        )
        hold_spawn_for_mid_cc = (
            want_mid_expand
            and not under_home_attack
            and self.ai.supply_army >= 26
            and self.ai.minerals < 400
        )
        if not saving_early_nat and not hold_spawn_for_mid_cc and not saving_for_pf:
            if hold_freeflow and self.ai.minerals < 220:
                effective_freeflow = False
            else:
                effective_freeflow = (
                    True
                    if self.ai.minerals >= 600
                    else (
                        freeflow_mode
                        and not (self.ai.vespene >= 250 and self.ai.minerals < 150)
                    )
                )
            macro_plan.add(
                SpawnController(
                    army_composition_dict=norm_comp, freeflow_mode=effective_freeflow
                )
            )

            if add_hellions:
                macro_plan.add(
                    SpawnController(
                        army_composition_dict={
                            UnitTypeId.HELLION: {"proportion": 1.0, "priority": 0}
                        },
                        freeflow_mode=effective_freeflow,
                    )
                )

        # Cap Refineries by SCV count (macro_sim: gas1@20, gas2@27, gas3@34, gas4@44),
        # townhall count, game time, AND gas bank so we NEVER starve early mineral economy!
        current_refineries = len(own_structs[UnitTypeId.REFINERY]) + len(
            own_structs[UnitTypeId.REFINERYRICH]
        )
        if self.ai.time < 225.0:
            time_scaled_gas = 2
        elif self.ai.time < 285.0:
            time_scaled_gas = 3
        elif self.ai.time < 360.0:
            time_scaled_gas = 4
        else:
            time_scaled_gas = 100
        if self.ai.supply_workers < 20:
            worker_scaled_gas = 1
        elif self.ai.supply_workers < 27:
            worker_scaled_gas = 2
        elif self.ai.supply_workers < 34:
            worker_scaled_gas = 3
        elif self.ai.supply_workers < 44:
            worker_scaled_gas = 4
        else:
            worker_scaled_gas = max(4, (self.ai.supply_workers - 4) // 10)
        th_scaled_gas = max(2, len(self.ai.townhalls) * 2)
        effective_gas_cap = min(
            num_gas_buildings, worker_scaled_gas, th_scaled_gas, time_scaled_gas
        )
        if self.ai.vespene >= 220 and self.ai.minerals < 350:
            effective_gas_cap = min(effective_gas_cap, current_refineries)
        macro_plan.add(
            GasBuildingController(
                effective_gas_cap, max_pending=max_pending_gas_buildings
            )
        )

        if production_controller_enabled and not saving_early_nat and not saving_mid_expand:
            macro_plan.add(
                ProductionController(
                    norm_comp,
                    build_location,
                    add_production_at_bank=add_production_at_bank,
                )
            )

        if add_upgrades and not saving_early_nat:
            macro_plan.add(UpgradeController(upgrades, build_location))

        # Strictly gate fallback ExpansionController so a momentary 400m spike during TechLab morphs
        # NEVER drops a suicidal 3:05 3rd CC on 0 army!
        if can_expand:
            if self.ai.time < 285.0 or (self.ai.supply_army < 20 and self.ai.minerals < 850):
                max_allowed_ccs = 2
            elif self.ai.time < 450.0 or (self.ai.supply_army < 34 and self.ai.minerals < 950):
                max_allowed_ccs = 3
            elif self.ai.time < 600.0 and not mined_out_base and self.ai.minerals < 1050:
                max_allowed_ccs = 4
            else:
                max_allowed_ccs = 100
            macro_plan.add(ExpansionController(to_count=max_allowed_ccs, max_pending=1))
        self.ai.register_behavior(macro_plan)

    def _handle_proxy_scv_assignment(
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

    @property_cache_once_per_frame
    def attack_target(self) -> Point2:
        enemy_units: Units = self.ai.enemy_units.filter(
            lambda u: u.type_id not in ATTACK_TARGET_IGNORE
            and not u.is_flying
            and not u.is_cloaked
            and not u.is_hallucination
        )
        num_units: int = 0
        center_mass: Point2 = self.ai.start_location
        if enemy_units:
            center_mass, num_units = cy_find_units_center_mass(enemy_units, 12.5)
        enemy_structures: Units = self.ai.enemy_structures
        if num_units > 5:
            return Point2(center_mass)
        elif enemy_structures and self.ai.time > 120.0:
            return enemy_structures.closest_to(self.ai.start_location).position
        elif (
            self.ai.time < 150.0
            or self.ai.state.visibility[self.ai.enemy_start_locations[0].rounded] == 0
        ):
            return self.ai.enemy_start_locations[0]
        else:
            # cycle through base locations
            if self.ai.is_visible(self.current_base_target):
                if not self.expansions_generator:
                    base_locations: list[Point2] = [
                        i for i in self.ai.expansion_locations_list
                    ]
                    self.expansions_generator = cycle(base_locations)

                self.current_base_target = next(self.expansions_generator)

            return self.current_base_target
