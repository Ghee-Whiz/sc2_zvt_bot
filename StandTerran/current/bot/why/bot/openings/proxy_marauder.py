from ares import AresBot
from ares.behaviors.macro import BuildStructure
from ares.consts import (
    LOSS_MARGINAL_OR_WORSE,
    VICTORY_CLOSE_OR_BETTER,
    EngagementResult,
    UnitRole,
)
from cython_extensions import cy_unit_pending
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit

from bot.combat.base_combat import BaseCombat
from bot.combat.battle_cruiser_combat import BattleCruiserCombat
from bot.combat.ground_range_combat import GroundRangeCombat
from bot.combat.scv_proxy_builder import SCVProxyBuilder
from bot.consts import BIO_FORCES
from bot.openings.bio import Bio
from bot.openings.opening_base import OpeningBase

PATH_THRESHOLD: int = 100

STATIC_DEFENCE: set[UnitTypeId] = {
    UnitTypeId.BUNKER,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.SPINECRAWLER,
    UnitTypeId.PHOTONCANNON,
}


class ProxyMarauder(OpeningBase):
    _proxy_complete: bool
    _proxy_location: Point2
    _bio: OpeningBase
    _battle_cruiser_combat: BaseCombat
    _ground_range_combat: BaseCombat
    _scv_proxy_builder: BaseCombat

    SQUAD_ENGAGE_THRESHOLD: set[EngagementResult] = VICTORY_CLOSE_OR_BETTER
    SQUAD_DISENGAGE_THRESHOLD: set[EngagementResult] = LOSS_MARGINAL_OR_WORSE

    def __init__(self):
        super().__init__()
        self._attack_started: bool = False
        self._squad_id_to_engage_tracker: dict = dict()

    @property
    def army_comp(self) -> dict:
        if self.ai.supply_workers < 26 and self.ai.time < 390.0:
            return {
                UnitTypeId.MARAUDER: {"proportion": 1.0, "priority": 0},
            }
        else:
            own_army = self.ai.mediator.get_own_army_dict
            has_fac_tl = bool(self.ai.structures(UnitTypeId.FACTORYTECHLAB).ready)
            n_medis = len(own_army[UnitTypeId.MEDIVAC]) + int(
                cy_unit_pending(self.ai, UnitTypeId.MEDIVAC)
            )
            n_vikings = (
                len(own_army[UnitTypeId.VIKINGFIGHTER])
                + len(own_army[UnitTypeId.VIKINGASSAULT])
                + int(cy_unit_pending(self.ai, UnitTypeId.VIKINGFIGHTER))
            )
            colossi = sum(
                1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.COLOSSUS
            )
            has_robo_bay = any(
                s.type_id == UnitTypeId.ROBOTICSBAY for s in self.ai.enemy_structures
            )
            enemy_air = sum(
                1
                for u in self.ai.enemy_units
                if (u.is_flying and u.type_id != UnitTypeId.OVERLORD)
                or u.type_id == UnitTypeId.COLOSSUS
            )
            desired_vikings = (
                min(14, max(6, colossi * 3 + enemy_air))
                if (colossi >= 1 or has_robo_bay)
                else (min(10, enemy_air * 2 + 2) if enemy_air >= 1 else 0)
            )
            need_vikings = n_vikings < desired_vikings
            n_ghosts = len(own_army[UnitTypeId.GHOST]) + int(
                cy_unit_pending(self.ai, UnitTypeId.GHOST)
            )
            has_ghost_acad = bool(self.ai.structures(UnitTypeId.GHOSTACADEMY).ready)
            comp: dict = {
                UnitTypeId.MARAUDER: {"proportion": 0.34, "priority": 0},
                UnitTypeId.MARINE: {"proportion": 0.28, "priority": 1},
            }
            if has_ghost_acad and n_ghosts < 6:
                comp[UnitTypeId.GHOST] = {
                    "proportion": 0.14,
                    "priority": 0 if n_ghosts < 3 else 1,
                }
            if has_fac_tl:
                comp[UnitTypeId.SIEGETANK] = {"proportion": 0.20, "priority": 0}
            if need_vikings:
                comp[UnitTypeId.VIKINGFIGHTER] = {"proportion": 0.24, "priority": 0}
            medi_cap = 2 if need_vikings else 4
            if n_medis < medi_cap:
                comp[UnitTypeId.MEDIVAC] = {
                    "proportion": 0.12,
                    "priority": 1 if need_vikings else 0,
                }
            return comp

    @property
    def upgrade_list(self) -> list[UpgradeId]:
        if len(self.ai.townhalls) < 2:
            if not cy_unit_pending(self.ai, UnitTypeId.MARAUDER):
                return []
            return [UpgradeId.PUNISHERGRENADES]
        else:
            upgrades = [
                UpgradeId.STIMPACK,
                UpgradeId.SHIELDWALL,
                UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
                UpgradeId.TERRANINFANTRYARMORSLEVEL1,
            ]
            if self.ai.supply_workers >= 48:
                upgrades.extend(
                    [
                        UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
                        UpgradeId.TERRANINFANTRYARMORSLEVEL2,
                        UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
                        UpgradeId.TERRANINFANTRYARMORSLEVEL3,
                    ]
                )
            return upgrades

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._proxy_complete = False
        self._proxy_location = self._calculate_proxy_location()
        self._battle_cruiser_combat = BattleCruiserCombat(ai, ai.config, ai.mediator)
        self._ground_range_combat = GroundRangeCombat(ai, ai.config, ai.mediator)
        self._scv_proxy_builder = SCVProxyBuilder(ai, ai.config, ai.mediator)

        self._bio = Bio()
        await self._bio.on_start(ai)

    async def on_step(self) -> None:
        # Handle proxy construction
        proxy_scvs_amount: int = 2 if not self._proxy_complete else 0
        proxy_scvs = self._handle_proxy_scv_assignment(
            proxy_scvs_amount, self._proxy_location
        )
        if proxy_scvs:
            await self.proxy_construction_manager.handle_construction(
                proxy_scvs, self._proxy_location, UnitTypeId.BARRACKS, 2
            )

        if (
            len(
                [
                    b
                    for b in self.ai.mediator.get_own_structures_dict[
                        UnitTypeId.BARRACKS
                    ]
                    if b.is_ready
                ]
            )
            >= 2
        ):
            self._proxy_complete = True

        if self.ai.build_order_runner.build_completed and (
            len(self.ai.mediator.get_own_structures_dict[UnitTypeId.BARRACKS]) >= 1
            or self.ai.time > 180.0
        ):
            self._macro()

        await self._bio.on_step()

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id in BIO_FORCES or unit.type_id in {
            UnitTypeId.GHOST,
            UnitTypeId.SIEGETANK,
            UnitTypeId.VIKINGFIGHTER,
            UnitTypeId.LIBERATOR,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    def _train_priority_tech_units(self) -> bool:
        """Directly train PF morphs, Vikings vs Colossi, Ghosts (EMP vs HT/Immortal/Archon),
        and Siege Tanks so 50m Marines / 100m Medivacs never starve key TvP counters!"""
        own_s = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        rem_m = int(self.ai.minerals)
        rem_g = int(self.ai.vespene)
        rem_sup = int(self.ai.supply_left)
        hold_freeflow = False

        # 0. Priority PF morph on CC3/CC4 (cancel queued SCV if BuildWorkers locked it!)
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

        # 1. Priority Vikings vs Colossi / air (fill all Starport slots!)
        colossi = sum(1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.COLOSSUS)
        has_robo_bay = any(
            s.type_id == UnitTypeId.ROBOTICSBAY for s in self.ai.enemy_structures
        )
        desired_vikings = min(14, max(6, colossi * 3 + 2)) if (colossi >= 1 or has_robo_bay) else 0
        n_vikings = (
            len(own_army[UnitTypeId.VIKINGFIGHTER])
            + len(own_army[UnitTypeId.VIKINGASSAULT])
            + int(cy_unit_pending(self.ai, UnitTypeId.VIKINGFIGHTER))
        )
        vik_need = desired_vikings - n_vikings
        if vik_need > 0 and rem_sup >= 2:
            for sp in own_s[UnitTypeId.STARPORT]:
                if vik_need <= 0 or rem_sup < 2:
                    break
                if not sp.is_ready:
                    continue
                cap = 2 if sp.has_reactor else 1
                free = cap - len(sp.orders)
                while free > 0 and vik_need > 0 and rem_sup >= 2:
                    if rem_m >= 150 and rem_g >= 75:
                        sp.train(UnitTypeId.VIKINGFIGHTER)
                        rem_m -= 150
                        rem_g -= 75
                        rem_sup -= 2
                        free -= 1
                        vik_need -= 1
                    elif rem_g >= 75 and rem_m >= 50:
                        hold_freeflow = True
                        break
                    else:
                        break

        # 2. Priority Ghosts (EMP vs HT/Immortal/Archon)
        if any(ga.is_ready for ga in own_s[UnitTypeId.GHOSTACADEMY]) and rem_sup >= 2:
            n_ghosts = len(own_army[UnitTypeId.GHOST]) + int(
                cy_unit_pending(self.ai, UnitTypeId.GHOST)
            )
            if n_ghosts < 6:
                for rax in own_s[UnitTypeId.BARRACKS]:
                    if rax.is_ready and rax.is_idle and rax.has_techlab:
                        if rem_m >= 150 and rem_g >= 125:
                            rax.train(UnitTypeId.GHOST)
                            rem_m -= 150
                            rem_g -= 125
                            rem_sup -= 2
                            break
                        elif rem_g >= 125 and rem_m >= 50:
                            hold_freeflow = True
                            break

        # 3. Priority Siege Tanks
        n_tanks = (
            len(own_army[UnitTypeId.SIEGETANK])
            + len(own_army[UnitTypeId.SIEGETANKSIEGED])
            + int(cy_unit_pending(self.ai, UnitTypeId.SIEGETANK))
        )
        if n_tanks < 8 and rem_sup >= 3:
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

        return hold_freeflow

    def _macro(self):
        own_s = self.ai.mediator.get_own_structures_dict
        num_rax: int = len(own_s[UnitTypeId.BARRACKS])
        hold_freeflow = False
        if len(self.ai.townhalls) >= 2 or self.ai.time >= 330.0:
            hold_freeflow = self._train_priority_tech_units()
            fac_list = own_s[UnitTypeId.FACTORY]
            if (
                not fac_list
                and not self.ai.already_pending(UnitTypeId.FACTORY)
                and self.ai.can_afford(UnitTypeId.FACTORY)
            ):
                self.ai.register_behavior(
                    BuildStructure(self.ai.start_location, UnitTypeId.FACTORY, to_count=1)
                )
            for fac in fac_list:
                if (
                    fac.is_ready
                    and fac.is_idle
                    and not fac.has_add_on
                    and self.ai.can_afford(UnitTypeId.FACTORYTECHLAB)
                ):
                    fac.build(UnitTypeId.FACTORYTECHLAB)
                    break
            sp_list = own_s[UnitTypeId.STARPORT]
            has_colossus = any(
                u.type_id == UnitTypeId.COLOSSUS for u in self.ai.enemy_units
            ) or any(
                s.type_id == UnitTypeId.ROBOTICSBAY for s in self.ai.enemy_structures
            )
            desired_sp = 2 if (has_colossus and len(self.ai.townhalls) >= 2) else 1
            total_sp = len(sp_list) + int(self.ai.already_pending(UnitTypeId.STARPORT))
            if (
                any(f.is_ready for f in fac_list)
                and total_sp < desired_sp
                and self.ai.can_afford(UnitTypeId.STARPORT)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.STARPORT,
                        to_count=total_sp + 1,
                    )
                )
            for sp in sp_list:
                if (
                    sp.is_ready
                    and sp.is_idle
                    and not sp.has_add_on
                    and self.ai.can_afford(UnitTypeId.STARPORTREACTOR)
                ):
                    sp.build(UnitTypeId.STARPORTREACTOR)
                    break
            # Build Ghost Academy in PvT mid-game so EMP crushes HT/Immortal/Archon!
            if (
                self.ai.enemy_race == Race.Protoss
                and len(self.ai.townhalls) >= 2
                and self.ai.time >= 330.0
                and not self.ai.structure_present_or_pending(UnitTypeId.GHOSTACADEMY)
                and self.ai.can_afford(UnitTypeId.GHOSTACADEMY)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location, UnitTypeId.GHOSTACADEMY, to_count=1
                    )
                )
        self._generic_macro_plan(
            self.army_comp,
            self.ai.start_location,
            self.upgrade_list,
            add_hellions=False,
            add_upgrades=True,
            can_expand=(len(self.ai.townhalls) >= 2) or (self.ai.minerals > 400),
            freeflow_mode=True,
            upgrade_to_pfs=True,
            max_workers=68,
            num_gas_buildings=0
            if num_rax < 1
            else (1 if len(self.ai.townhalls) < 2 else (2 if len(self.ai.townhalls) == 2 else 6)),
            num_one_base_workers=13
            if num_rax < 2
            else (16 if self.ai.supply_used < 22 else 19),
            hold_freeflow=hold_freeflow,
        )
