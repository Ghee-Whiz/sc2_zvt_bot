from ares import AresBot
from ares.behaviors.macro import BuildStructure
from ares.managers.squad_manager import UnitSquad
from cython_extensions import cy_center, cy_closest_to, cy_distance_to_squared, cy_unit_pending
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from ares.consts import (
    TOWNHALL_TYPES,
    WORKER_TYPES,
    EngagementResult,
    UnitRole,
    UnitTreeQueryType,
)

from bot.combat.base_combat import BaseCombat
from bot.combat.cyclone_combat import CycloneCombat
from bot.combat.raven_micro import micro_ravens
from bot.combat.reaper_harass import ReaperHarass
from bot.consts import COMMON_UNIT_IGNORE_TYPES
from bot.openings.bio import Bio
from bot.openings.opening_base import OpeningBase


class Reapers(OpeningBase):
    _reaper_harass: BaseCombat
    _cyclone_combat: BaseCombat
    _bio: OpeningBase
    reaper_harass_target: Point2

    def __init__(self):
        super().__init__()
        self.reaper_retreat_threshold: float = 0.6
        self._addon_cooldown: dict[int, float] = {}
        self._raven_cast_cd: dict[int, float] = {}

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._reaper_harass = ReaperHarass(ai, ai.config, ai.mediator)
        self._cyclone_combat = CycloneCombat(ai, ai.config, ai.mediator)
        self._bio = Bio()
        await self._bio.on_start(ai)
        self.reaper_harass_target = ai.enemy_start_locations[0]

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
            UnitTypeId.VIKINGFIGHTER,
            UnitTypeId.LIBERATOR,
            UnitTypeId.MEDIVAC,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    async def on_step(self) -> None:
        if (
            self.ai.build_order_runner.build_completed
            and self.ai.build_order_runner.chosen_opening == "Reapers"
        ):
            # Reclaim repaired Cyclones & Ravens handed back as ATTACKING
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

            self._macro()
            changeling_types = {
                UnitTypeId.CHANGELING,
                UnitTypeId.CHANGELINGMARINE,
                UnitTypeId.CHANGELINGMARINESHIELD,
                UnitTypeId.CHANGELINGZEALOT,
                UnitTypeId.CHANGELINGZERGLING,
                UnitTypeId.CHANGELINGZERGLINGWINGS,
            }
            raw_home_threats = (
                self.ai.mediator.get_main_ground_threats_near_townhall
                or self.ai.mediator.get_main_air_threats_near_townhall
            )
            home_threats = (
                [e for e in raw_home_threats if e.type_id not in changeling_types]
                if raw_home_threats
                else []
            )
            from bot.iwsp_helpers import iwsp_aggression_supply_target

            base_push = 44.0 if self.ai.enemy_race == Race.Zerg else 32.0
            push_supply = iwsp_aggression_supply_target(self.ai, base_push)
            if home_threats:
                in_main = [
                    e
                    for e in home_threats
                    if cy_distance_to_squared(e.position, self.ai.start_location) <= 256.0
                ]
                target: Point2 = Point2(
                    cy_center(in_main) if in_main else cy_center(home_threats)
                )
            elif self.ai.supply_army >= push_supply:
                target = self.attack_target
            elif len(self.ai.townhalls) >= 2:
                target = self.ai.mediator.get_own_nat
            else:
                target = self.ai.main_base_ramp.top_center
            for hellion in self.ai.mediator.get_own_army_dict[UnitTypeId.HELLION]:
                hellion.attack(target)
            if cyclones := self.ai.mediator.get_units_from_role(
                role=UnitRole.CONTROL_GROUP_ONE
            ):
                self._cyclone_combat.execute(cyclones, target=target)
            if ravens := self.ai.mediator.get_units_from_role(
                role=UnitRole.CONTROL_GROUP_TWO
            ):
                micro_ravens(self.ai, ravens, target, self._raven_cast_cd)
            await self._bio.on_step(target=target)

        self._micro()

    @property
    def required_upgrades(self) -> list[UpgradeId]:
        own_army = self.ai.mediator.get_own_army_dict
        n_cycs = len(own_army[UnitTypeId.CYCLONE]) + int(
            cy_unit_pending(self.ai, UnitTypeId.CYCLONE)
        )
        upgs = [
            UpgradeId.STIMPACK,
            UpgradeId.SHIELDWALL,
        ]
        # Only research Mag-Field if actually running Cyclones (skip in TvZ Tank+Bio!)
        if self.ai.enemy_race == Race.Terran and n_cycs >= 2:
            upgs.append(UpgradeId.CYCLONELOCKONDAMAGEUPGRADE)
        if (
            len(self.ai.townhalls) >= 2
            and self.ai.time >= 240.0
            and self.ai.supply_army >= 12
        ):
            upgs.extend(
                [
                    UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
                    UpgradeId.TERRANINFANTRYARMORSLEVEL1,
                ]
            )
        if len(self.ai.townhalls) >= 2 and (
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL1 in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.TERRANINFANTRYWEAPONSLEVEL1) > 0
        ):
            upgs.extend(
                [
                    UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
                    UpgradeId.TERRANINFANTRYARMORSLEVEL2,
                    UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
                    UpgradeId.TERRANINFANTRYARMORSLEVEL3,
                ]
            )
        # Never delay Stimpack with 50/50 Concussive Shells (nor waste it in TvT with 0 Marauders!)
        stim_started = (
            UpgradeId.STIMPACK in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.STIMPACK) > 0
        )
        uses_marauders = (
            self.ai.enemy_race == Race.Protoss
            or any(
                u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER, UnitTypeId.ULTRALISK}
                for u in self.ai.enemy_units
            )
            or any(
                s.type_id == UnitTypeId.ULTRALISKCAVERN
                for s in self.ai.enemy_structures
            )
        )
        if stim_started and uses_marauders:
            upgs.insert(2, UpgradeId.PUNISHERGRENADES)
        if len(self.ai.townhalls) >= 3 and any(
            th.type_id == UnitTypeId.PLANETARYFORTRESS for th in self.ai.townhalls
        ):
            upgs.append(UpgradeId.TERRANBUILDINGARMOR)
            upgs.append(UpgradeId.HISECAUTOTRACKING)
        if self.ai.structures(UnitTypeId.FUSIONCORE).ready:
            upgs.append(UpgradeId.LIBERATORAGRANGEUPGRADE)
        return upgs

    def _is_addon_safe(self, structure: Unit) -> bool:
        now = self.ai.time
        if now - self._addon_cooldown.get(structure.tag, -99.0) < 12.0:
            return False
        if structure.health_percentage < 0.85:
            return False
        near_enemies = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and e.type_id not in WORKER_TYPES
            and cy_distance_to_squared(e.position, structure.position) < 81.0
        ]
        return not near_enemies

    def _manage_addons_and_starport(self) -> None:
        own_structs = self.ai.mediator.get_own_structures_dict
        # 1. Factory Tech Labs for Siege Tanks + Cyclones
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

        # 2. Barracks addons: 1st Tech Lab (Stim/Shield), scale extra Tech Labs vs P / armored Z
        rax_list = own_structs[UnitTypeId.BARRACKS]
        n_rax_tl = sum(1 for r in rax_list if r.has_techlab)
        heavy_armored_enemy = (
            self.ai.enemy_race == Race.Protoss
            or any(
                u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER, UnitTypeId.ULTRALISK}
                for u in self.ai.enemy_units
            )
            or any(
                s.type_id == UnitTypeId.ULTRALISKCAVERN
                for s in self.ai.enemy_structures
            )
        )
        if self.ai.enemy_race == Race.Protoss:
            desired_rax_tl = min(len(rax_list), max(2, min(4, (len(rax_list) * 2) // 3)))
        else:
            desired_rax_tl = (
                max(1, min(3, (len(rax_list) + 1) // 2)) if heavy_armored_enemy else 1
            )
        for rax in rax_list:
            if (
                rax.is_ready
                and rax.is_idle
                and not rax.has_add_on
                and self._is_addon_safe(rax)
            ):
                if n_rax_tl < desired_rax_tl and self.ai.can_afford(
                    UnitTypeId.BARRACKSTECHLAB
                ):
                    rax.build(UnitTypeId.BARRACKSTECHLAB)
                    self._addon_cooldown[rax.tag] = self.ai.time
                    break
                elif (
                    n_rax_tl >= desired_rax_tl
                    and self.ai.time >= 240.0
                    and self.ai.can_afford(UnitTypeId.BARRACKSREACTOR)
                ):
                    rax.build(UnitTypeId.BARRACKSREACTOR)
                    self._addon_cooldown[rax.tag] = self.ai.time
                    break

        # 3. Guarantee a Starport for Medivacs/Vikings once Factory is ready & past 4:00
        if (
            self.ai.time >= 240.0
            and own_structs[UnitTypeId.FACTORY]
            and not own_structs[UnitTypeId.STARPORT]
            and not self.ai.already_pending(UnitTypeId.STARPORT)
            and self.ai.can_afford(UnitTypeId.STARPORT)
        ):
            self.ai.register_behavior(
                BuildStructure(self.ai.start_location, UnitTypeId.STARPORT, to_count=1)
            )

        # 4. In TvZ, add 1 Starport Tech Lab for a creep-clearing & burrow-detecting Raven
        #    (wait for >=2 Medivacs or 5:00 so initial Bio Medivac timing is never delayed)
        if self.ai.enemy_race == Race.Zerg and self.ai.time >= 270.0:
            sp_list = own_structs[UnitTypeId.STARPORT]
            has_sp_tl = any(sp.has_techlab for sp in sp_list) or bool(
                own_structs[UnitTypeId.STARPORTTECHLAB]
            )
            n_medis = len(self.ai.mediator.get_own_army_dict[UnitTypeId.MEDIVAC])
            if (
                not has_sp_tl
                and (n_medis >= 2 or len(sp_list) >= 2 or self.ai.time >= 320.0)
                and self.ai.can_afford(UnitTypeId.STARPORTTECHLAB)
            ):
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

    def _train_priority_tech_units(self) -> bool:
        """Directly train Siege Tanks (150m/125g), Marauders vs Roaches/Protoss, Vikings, and Liberators
        before SpawnController(freeflow_mode=True) can starve them into 50m Marines!"""
        own_s = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        rem_m = int(self.ai.minerals)
        rem_g = int(self.ai.vespene)
        rem_sup = int(self.ai.supply_left)
        hold_freeflow = False

        # 0. Priority Planetary Fortress morph BEFORE 125g Tanks starve CC3/CC4!
        #    If BuildWorkers already queued an SCV on CC3/CC4, CANCEL_LAST so PF morphs immediately!
        orbitals_count = (
            len(own_s[UnitTypeId.ORBITALCOMMAND])
            + len(own_s[UnitTypeId.ORBITALCOMMANDFLYING])
            + int(self.ai.already_pending(UnitTypeId.ORBITALCOMMAND))
        )
        has_ready_ebay = any(eb.is_ready for eb in own_s[UnitTypeId.ENGINEERINGBAY])
        ready_naked_ccs = [
            cc for cc in own_s[UnitTypeId.COMMANDCENTER] if cc.is_ready and not cc.is_flying
        ]
        if orbitals_count >= 2 and has_ready_ebay and ready_naked_ccs:
            cc = ready_naked_ccs[0]
            if rem_m >= 150 and rem_g >= 150:
                if cc.is_idle:
                    cc(AbilityId.UPGRADETOPLANETARYFORTRESS_PLANETARYFORTRESS)
                    rem_m -= 150
                    rem_g -= 150
                elif any(o.ability.id == AbilityId.COMMANDCENTERTRAIN_SCV for o in cc.orders):
                    cc(AbilityId.CANCEL_LAST)
                    return True
            elif rem_m >= 100 and 75 <= rem_g < 150:
                return True

        # 0b. Brief ~8s save when ready to drop CC3 so priority unit training never blocks our 3rd base!
        total_ccs = len(self.ai.townhalls) + int(
            self.ai.already_pending(UnitTypeId.COMMANDCENTER)
        )
        if (
            total_ccs == 2
            and self.ai.time >= 285.0
            and self.ai.supply_workers >= 32
            and self.ai.supply_army >= 26
            and rem_m < 400
            and not self.ai.mediator.get_main_ground_threats_near_townhall
        ):
            return True

        # 1. Priority Siege Tanks (150m/125g, 3 sup) in TvZ / TvP / TvT!
        n_tanks = (
            len(own_army[UnitTypeId.SIEGETANK])
            + len(own_army[UnitTypeId.SIEGETANKSIEGED])
            + int(cy_unit_pending(self.ai, UnitTypeId.SIEGETANK))
        )
        has_lurkers = bool(getattr(self, "_lurker_seen", False))
        tank_target = 10 if has_lurkers else (8 if self.ai.enemy_race == Race.Zerg else 6)
        if n_tanks < tank_target and rem_sup >= 3:
            for fac in own_s[UnitTypeId.FACTORY]:
                if fac.is_ready and fac.is_idle and fac.has_techlab:
                    if rem_m >= 150 and rem_g >= 125:
                        fac.train(UnitTypeId.SIEGETANK)
                        rem_m -= 150
                        rem_g -= 125
                        rem_sup -= 3
                        break
                    elif rem_g >= 125 and rem_m >= 50:
                        hold_freeflow = True
                        break

        # 2. Priority Marauders (100m/25g, 2 sup) vs Roaches/Ravagers/Ultras in TvZ or vs Protoss!
        n_armored = sum(
            1
            for u in self.ai.enemy_units
            if u.type_id
            in {
                UnitTypeId.ROACH,
                UnitTypeId.RAVAGER,
                UnitTypeId.ULTRALISK,
                UnitTypeId.STALKER,
                UnitTypeId.IMMORTAL,
            }
        )
        if (self.ai.enemy_race == Race.Protoss or n_armored >= 3) and rem_sup >= 2:
            n_marauders = len(own_army[UnitTypeId.MARAUDER]) + int(
                cy_unit_pending(self.ai, UnitTypeId.MARAUDER)
            )
            desired_m = min(14, max(4, n_armored // 2 + 2))
            if n_marauders < desired_m:
                for rax in own_s[UnitTypeId.BARRACKS]:
                    if rax.is_ready and rax.is_idle and rax.has_techlab:
                        if rem_m >= 100 and rem_g >= 25:
                            rax.train(UnitTypeId.MARAUDER)
                            rem_m -= 100
                            rem_g -= 25
                            rem_sup -= 2
                            break
                        elif rem_g >= 25 and rem_m >= 50:
                            hold_freeflow = True
                            break

        return hold_freeflow

    def _macro(self):
        # Phobos ProxyReapers-into-FE pattern: open 2-Rax Reapers with built-in ~2:20 CC2,
        # then transition cleanly into Bio + Medivacs + Siege Tanks (and Marauders vs Roach/Protoss!).
        hold_freeflow = False
        if self.ai.time >= 200.0 or len(self.ai.townhalls) >= 2:
            self._manage_addons_and_starport()
            hold_freeflow = self._train_priority_tech_units()
            own_army = self.ai.mediator.get_own_army_dict
            n_tanks = (
                len(own_army[UnitTypeId.SIEGETANK])
                + len(own_army[UnitTypeId.SIEGETANKSIEGED])
                + int(cy_unit_pending(self.ai, UnitTypeId.SIEGETANK))
            )
            n_cycs = len(own_army[UnitTypeId.CYCLONE]) + int(
                cy_unit_pending(self.ai, UnitTypeId.CYCLONE)
            )
            n_medis = len(own_army[UnitTypeId.MEDIVAC]) + int(
                cy_unit_pending(self.ai, UnitTypeId.MEDIVAC)
            )
            n_vikings = (
                len(own_army[UnitTypeId.VIKINGFIGHTER])
                + len(own_army[UnitTypeId.VIKINGASSAULT])
                + int(cy_unit_pending(self.ai, UnitTypeId.VIKINGFIGHTER))
            )
            has_sp = any(
                s.is_ready
                for s in self.ai.mediator.get_own_structures_dict[UnitTypeId.STARPORT]
            )
            heavy_air_types = {
                UnitTypeId.TEMPEST,
                UnitTypeId.CARRIER,
                UnitTypeId.VOIDRAY,
                UnitTypeId.BATTLECRUISER,
                UnitTypeId.MUTALISK,
                UnitTypeId.BROODLORD,
                UnitTypeId.COLOSSUS,
            }
            enemy_heavy_air = sum(
                1 for u in self.ai.enemy_units if u.type_id in heavy_air_types
            )
            enemy_air = sum(
                1
                for u in self.ai.enemy_units
                if (u.is_flying and u.type_id != UnitTypeId.OVERLORD)
                or u.type_id == UnitTypeId.COLOSSUS
            )
            has_robo_bay = any(
                s.type_id == UnitTypeId.ROBOTICSBAY for s in self.ai.enemy_structures
            )
            has_colossus = any(
                u.type_id == UnitTypeId.COLOSSUS for u in self.ai.enemy_units
            )
            if enemy_heavy_air >= 1:
                desired_vikings = min(14, max(6 if has_colossus else 4, enemy_heavy_air * 2 + 2))
            elif has_robo_bay and self.ai.time >= 240.0:
                desired_vikings = 6
            elif self.ai.enemy_race == Race.Terran:
                desired_vikings = (
                    min(12, max(2, enemy_air + 2)) if enemy_air >= 1 else 2
                )
            elif enemy_air >= 2:
                desired_vikings = min(8, enemy_air + 2)
            else:
                desired_vikings = 0
            need_vikings = has_sp and n_vikings < desired_vikings
            has_rax_tl = bool(self.ai.structures(UnitTypeId.BARRACKSTECHLAB).ready)
            has_ultra_tech = any(
                u.type_id == UnitTypeId.ULTRALISK for u in self.ai.enemy_units
            ) or any(
                s.type_id == UnitTypeId.ULTRALISKCAVERN
                for s in self.ai.enemy_structures
            )
            want_marauders = has_rax_tl and (
                self.ai.enemy_race == Race.Protoss
                or has_ultra_tech
                or any(
                    u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER}
                    for u in self.ai.enemy_units
                )
            )

            # Proactive Starport #1 (fixes 5:31 late Starport in Reapers!) + 3->5 Rax + 2nd Factory scaling
            total_ccs = len(self.ai.townhalls) + int(
                self.ai.already_pending(UnitTypeId.COMMANDCENTER)
            )
            saving_for_cc3 = (
                total_ccs == 2
                and self.ai.time >= 285.0
                and self.ai.supply_workers >= 38
                and self.ai.supply_army >= 20
                and self.ai.minerals < 520
            )
            if len(self.ai.townhalls) >= 2 and not saving_for_cc3:
                own_s = self.ai.mediator.get_own_structures_dict
                has_ready_fac = any(f.is_ready for f in own_s[UnitTypeId.FACTORY])
                total_sp = len(own_s[UnitTypeId.STARPORT]) + int(
                    self.ai.already_pending(UnitTypeId.STARPORT)
                )
                if has_ready_fac and total_sp < 1 and self.ai.can_afford(UnitTypeId.STARPORT):
                    self.ai.register_behavior(
                        BuildStructure(
                            self.ai.start_location,
                            UnitTypeId.STARPORT,
                            to_count=1,
                        )
                    )
                total_rax = len(own_s[UnitTypeId.BARRACKS]) + int(
                    self.ai.already_pending(UnitTypeId.BARRACKS)
                )
                target_rax = 5 if len(self.ai.townhalls) >= 3 else 3
                if (
                    total_rax < target_rax
                    and self.ai.time >= 240.0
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
                total_fac = len(own_s[UnitTypeId.FACTORY]) + int(
                    self.ai.already_pending(UnitTypeId.FACTORY)
                )
                if (
                    len(self.ai.townhalls) >= 3
                    and total_rax >= 3
                    and total_fac < 2
                    and self.ai.can_afford(UnitTypeId.FACTORY)
                ):
                    self.ai.register_behavior(
                        BuildStructure(
                            self.ai.start_location,
                            UnitTypeId.FACTORY,
                            to_count=2,
                        )
                    )

            if self.ai.enemy_race == Race.Protoss and len(self.ai.townhalls) >= 2:
                if (
                    self.ai.time >= 360.0
                    and not self.ai.structure_present_or_pending(UnitTypeId.GHOSTACADEMY)
                    and self.ai.can_afford(UnitTypeId.GHOSTACADEMY)
                ):
                    self.ai.register_behavior(
                        BuildStructure(
                            self.ai.start_location, UnitTypeId.GHOSTACADEMY, to_count=1
                        )
                    )

            if self.ai.structures(UnitTypeId.FACTORYTECHLAB).ready:
                # Detect Zerg Lurker tech to shift Factory to pure Siege Tanks + Liberators + 2 Ravens
                has_lurkers = getattr(self, "_lurker_seen", False) or (
                    self.ai.enemy_race == Race.Zerg
                    and (
                        any(
                            s.type_id == UnitTypeId.LURKERDENMP
                            for s in self.ai.enemy_structures
                        )
                        or any(
                            u.type_id
                            in {
                                UnitTypeId.LURKERMP,
                                UnitTypeId.LURKERMPBURROWED,
                                UnitTypeId.LURKERMPEGG,
                            }
                            for u in self.ai.enemy_units
                        )
                    )
                )
                if has_lurkers:
                    self._lurker_seen = True
                n_libs = (
                    len(own_army[UnitTypeId.LIBERATOR])
                    + len(own_army[UnitTypeId.LIBERATORAG])
                    + int(cy_unit_pending(self.ai, UnitTypeId.LIBERATOR))
                )
                n_ghosts = len(own_army[UnitTypeId.GHOST]) + int(
                    cy_unit_pending(self.ai, UnitTypeId.GHOST)
                )
                has_ghost_acad = bool(self.ai.structures(UnitTypeId.GHOSTACADEMY).ready)
                # Omit Cyclone whenever we want a Siege Tank next so 100g Cyclones NEVER
                # starve 125g Siege Tanks (critical in TvZ vs Roaches/Hydras/Lurkers, TvT, and TvP!).
                if has_lurkers:
                    want_tank_next = n_tanks < 10
                elif self.ai.enemy_race == Race.Zerg:
                    want_tank_next = n_tanks < 8
                elif self.ai.enemy_race == Race.Protoss and self.ai.time >= 300.0:
                    want_tank_next = n_tanks < 8
                elif self.ai.enemy_race == Race.Terran:
                    want_tank_next = n_tanks < 5 or n_tanks < n_cycs + 2
                else:
                    want_tank_next = n_tanks < 6
                tank_prio = 0 if want_tank_next else 1
                cyc_prio = 1 if tank_prio == 0 else 0
                army_comp = {
                    UnitTypeId.SIEGETANK: {
                        "proportion": 0.34 if has_lurkers else (0.20 if self.ai.enemy_race == Race.Protoss else 0.28),
                        "priority": tank_prio,
                    },
                    UnitTypeId.MARINE: {
                        "proportion": 0.26 if (want_marauders or has_lurkers) else 0.44,
                        "priority": 2,
                    },
                }
                if not want_tank_next and self.ai.enemy_race != Race.Zerg:
                    army_comp[UnitTypeId.CYCLONE] = {
                        "proportion": 0.16,
                        "priority": cyc_prio,
                    }
                if want_marauders or (has_lurkers and has_rax_tl):
                    army_comp[UnitTypeId.MARAUDER] = {
                        "proportion": 0.30 if self.ai.enemy_race == Race.Protoss else 0.18,
                        "priority": 0,
                    }
                if self.ai.enemy_race == Race.Protoss and has_rax_tl and has_ghost_acad and n_ghosts < 4:
                    army_comp[UnitTypeId.GHOST] = {
                        "proportion": 0.12,
                        "priority": 0 if n_ghosts < 2 else 1,
                    }
                if has_sp:
                    n_ravens = len(own_army[UnitTypeId.RAVEN]) + int(
                        cy_unit_pending(self.ai, UnitTypeId.RAVEN)
                    )
                    desired_ravens = 2 if has_lurkers else 1
                    if (
                        self.ai.enemy_race == Race.Zerg
                        and n_ravens < desired_ravens
                        and bool(self.ai.structures(UnitTypeId.STARPORTTECHLAB).ready)
                    ):
                        army_comp[UnitTypeId.RAVEN] = {
                            "proportion": 0.08,
                            "priority": 0,
                        }
                    if has_lurkers and n_libs < 6:
                        army_comp[UnitTypeId.LIBERATOR] = {
                            "proportion": 0.18,
                            "priority": 0 if n_libs < 4 else 1,
                        }
                    if need_vikings:
                        army_comp[UnitTypeId.VIKINGFIGHTER] = {
                            "proportion": 0.18,
                            "priority": 0 if (has_colossus or has_robo_bay) else 1,
                        }
                    # Hard-cap Medivacs at 5-6 by omitting completely once reached
                    medi_cap = 5 if has_lurkers else 6
                    if n_medis < medi_cap:
                        army_comp[UnitTypeId.MEDIVAC] = {
                            "proportion": 0.10,
                            "priority": 1 if (has_colossus or has_robo_bay) else (0 if n_medis < 3 else 2),
                        }
            else:
                army_comp = {
                    UnitTypeId.MARINE: {"proportion": 0.65, "priority": 1},
                    UnitTypeId.REAPER: {"proportion": 0.35, "priority": 0},
                }
        else:
            army_comp = {UnitTypeId.REAPER: {"proportion": 1.0, "priority": 0}}
            if self.ai.minerals > 500 and self.ai.vespene < 42:
                army_comp = {UnitTypeId.MARINE: {"proportion": 1.0, "priority": 0}}

        self._generic_macro_plan(
            army_comp,
            self.ai.start_location,
            self.required_upgrades,
            add_hellions=self.ai.time < 220.0,
            add_upgrades=len(self.ai.gas_buildings) >= 2 or self.ai.time >= 220.0,
            freeflow_mode=True,
            can_expand=self.ai.time >= 135.0 or self.ai.minerals >= 400,
            upgrade_to_pfs=True,
            max_workers=70,
            add_production_at_bank=(550, 550),
            hold_freeflow=hold_freeflow,
        )

    def _micro(self):
        if reapers := self.ai.mediator.get_units_from_role(
            role=UnitRole.HARASSING_REAPER
        ):
            self._update_harass_target(reapers)
            self._execute_harass(reapers)

    def _execute_harass(self, reapers: Units) -> None:
        if reapers:
            squads: list[UnitSquad] = self.ai.mediator.get_squads(
                role=UnitRole.HARASSING_REAPER, squad_radius=7.5
            )
            for squad in squads:
                everything_near_reapers: Units = (
                    self.ai.mediator.get_units_in_range(
                        start_points=[squad.squad_position],
                        distances=12.0,
                        query_tree=UnitTreeQueryType.EnemyGround,
                        return_as_dict=False,
                    )[0]
                ).filter(
                    lambda u: u.type_id not in COMMON_UNIT_IGNORE_TYPES
                    or u.type_id == UnitTypeId.MULE
                )
                self._reaper_harass.execute(
                    squad.squad_units,
                    everything_near_reapers=everything_near_reapers,
                    harass_target=self.reaper_harass_target,
                    heal_threshold=self.reaper_retreat_threshold,
                )

    def _update_harass_target(self, reapers: Units) -> None:
        if not self.ai.mediator.get_enemy_roach_rushed and (
            main_threats := self.ai.mediator.get_main_ground_threats_near_townhall
        ):
            if self.ai.get_total_supply(main_threats) >= 2:
                self.reaper_harass_target = Point2(cy_center(main_threats))
                return

        if self.ai.mediator.get_enemy_ling_rushed and self.ai.mediator.get_enemy_ground:
            ground: Units = self.ai.mediator.get_enemy_ground
            self.reaper_harass_target = cy_closest_to(
                self.ai.start_location, ground
            ).position
            return

        if self.ai.enemy_race == Race.Terran:
            unfinished_bunkers = [
                s
                for s in self.ai.get_enemy_proxies(60.0, self.ai.start_location)
                if s.type_id == UnitTypeId.BUNKER and s.is_ready
            ]
            if len(unfinished_bunkers) > 0:
                self.reaper_harass_target = unfinished_bunkers[0].position
                return

        if self.ai.time < 150.0:
            self.reaper_harass_target = self.ai.enemy_start_locations[0]
            return

        if self.ai.time > 240.0 and not self.ai.enemy_structures:
            self.reaper_harass_target = self.attack_target
            return

        enemy_townhalls: list[Unit] = [
            th
            for th in self.ai.enemy_structures
            if th.type_id in TOWNHALL_TYPES and th.build_progress > 0.95
        ]
        best_engagement_result: EngagementResult = EngagementResult.LOSS_EMPHATIC
        potential_harass_target: Point2 = self.ai.enemy_start_locations[0]

        # this first if block allows the reaper to clear the map
        if self.ai.time > 300.0 and not enemy_townhalls and self.ai.enemy_structures:
            self.reaper_harass_target = cy_closest_to(
                self.ai.start_location, self.ai.enemy_structures
            ).position
            return

        positions_to_check: list[Point2] = [th.position for th in enemy_townhalls]
        positions_to_check.append(self.ai.enemy_start_locations[0])

        reaper_center: Point2 = Point2(cy_center(reapers))
        best_distance: float = float("inf")

        for position_to_check in positions_to_check:
            result: EngagementResult = self.ai.mediator.can_win_fight(
                own_units=reapers,
                enemy_units=self.ai.mediator.get_units_in_range(
                    start_points=[position_to_check],
                    distances=[15.0],
                    query_tree=UnitTreeQueryType.EnemyGround,
                )[0].filter(lambda u: u.type_id not in WORKER_TYPES),
            )

            # Only update if strictly better, or if equal then choose closer target
            if result.value > best_engagement_result.value:
                potential_harass_target = position_to_check
                best_engagement_result = result
                best_distance = reaper_center.distance_to(position_to_check)
            elif result.value == best_engagement_result.value:
                distance = reaper_center.distance_to(position_to_check)
                if distance < best_distance:
                    potential_harass_target = position_to_check
                    best_distance = distance

        self.reaper_harass_target = potential_harass_target
