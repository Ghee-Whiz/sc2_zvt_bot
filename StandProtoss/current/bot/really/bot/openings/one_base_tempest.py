from ares import AresBot, UnitRole
from ares.behaviors.macro import (
    AutoSupply,
    BuildStructure,
    BuildWorkers,
    ExpansionController,
    GasBuildingController,
    MacroPlan,
    ProductionController,
    SpawnController,
    TechUp,
    UpgradeController,
)
from ares.consts import UnitTreeQueryType
from ares.managers.squad_manager import UnitSquad
from cython_extensions import cy_closest_to, cy_distance_to_squared, cy_unit_pending
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as UnitID
from sc2.ids.upgrade_id import UpgradeId
from sc2.units import Units

from bot.combat.air_combat import AirCombat
from bot.combat.base_combat import BaseCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES
from bot.openings.opening_base import OpeningBase


class OneBaseTempest(OpeningBase):
    """Deimos-inspired Fast-Expand Tempest opening:
    - Hits ~4:00 1st Tempest while taking a fast ~2:15-2:30 Natural Nexus behind it
      (fixes the 1-base mineral float & eco stall seen in Deimos vs JimmyBotP G1)
    - Scales into 3-6 bases, 5 Stargates, Shield Batteries, Air +1/+2 & Tectonic Destabilizers
    - Upgrades WarpGate + Charge on 2+ bases so mineral-dump Zealots actually trade cleanly
    """

    tempest_combat: BaseCombat

    def __init__(self):
        super().__init__()
        # a wrapper can take zealots over, it can't unload ones being told to attack
        self.controls_zealots: bool = True

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self.tempest_combat = AirCombat(ai, ai.config, ai.mediator)

    async def on_step(self) -> None:
        if (
            self.ai.minerals > 650 or self.ai.time > 255.0
        ) and not self.ai.build_order_runner.build_completed:
            self.ai.build_order_runner.set_build_completed()

        # role assignment
        for tempest in self.ai.mediator.get_own_army_dict[UnitID.TEMPEST]:
            self.ai.mediator.assign_role(tag=tempest.tag, role=UnitRole.ATTACKING)
        for void in self.ai.mediator.get_own_army_dict[UnitID.VOIDRAY]:
            self.ai.mediator.assign_role(tag=void.tag, role=UnitRole.ATTACKING)
        for phoenix in self.ai.mediator.get_own_army_dict[UnitID.PHOENIX]:
            self.ai.mediator.assign_role(tag=phoenix.tag, role=UnitRole.ATTACKING)

        # macro based stuff
        if self.ai.build_order_runner.build_completed:
            self._do_tempest_macro_plan()
            self._handle_chrono_boosts()
            self._heal_structures(
                {UnitID.STARGATE, UnitID.PYLON, UnitID.NEXUS, UnitID.FLEETBEACON}
            )
        else:
            early_rush: bool = bool(
                self.ai.mediator.get_did_enemy_rush
                or self.ai.mediator.get_main_ground_threats_near_townhall
            )
            if early_rush and self.ai.structures(UnitID.CYBERNETICSCORE).ready:
                early_comp = {
                    UnitID.STALKER: {"proportion": 0.65, "priority": 0},
                    UnitID.ZEALOT: {"proportion": 0.35, "priority": 1},
                }
            else:
                early_comp = {
                    UnitID.ZEALOT: {"proportion": 1.0, "priority": 1},
                }
            self.ai.register_behavior(
                SpawnController(
                    army_composition_dict=early_comp,
                    freeflow_mode=True,
                )
            )
            if self.ai.supply_workers >= 16:
                self.ai.register_behavior(BuildWorkers(22))

            # Deimos lesson (5140235 vs 5138414): once Stargate + FleetBeacon are down
            # (or 1st Tempest started), drop Natural Nexus at ~2:15-2:30 instead of floating
            has_beacon = bool(
                self.ai.structures(UnitID.FLEETBEACON)
                or self.ai.already_pending(UnitID.FLEETBEACON)
            )
            if (
                has_beacon
                and self.ai.townhalls.amount + self.ai.already_pending(UnitID.NEXUS) < 2
                and self.ai.minerals >= 400
                and not early_rush
            ):
                self.ai.register_behavior(
                    ExpansionController(
                        to_count=2,
                        can_afford_check=True,
                        check_location_is_safe=True,
                        max_pending=1,
                    )
                )

        # micro
        squads: list[UnitSquad] = self.ai.mediator.get_squads(
            role=UnitRole.ATTACKING, squad_radius=9.0
        )
        if len(squads) > 0:
            for squad in squads:
                all_close_enemy: Units = self.ai.mediator.get_units_in_range(
                    start_points=[squad.squad_position],
                    distances=15.5,
                    query_tree=UnitTreeQueryType.AllEnemy,
                )[0].filter(lambda u: u.type_id not in COMMON_UNIT_IGNORE_TYPES)
                self.tempest_combat.execute(
                    units=squad.squad_units,
                    all_close_enemy=all_close_enemy,
                    target=self.attack_target,
                )

        if self.controls_zealots:
            home_threats = self.ai.mediator.get_main_ground_threats_near_townhall
            zealot_target = (
                home_threats.center if home_threats else self.attack_target
            )
            for z in list(self.ai.mediator.get_own_army_dict[UnitID.ZEALOT]) + list(
                self.ai.mediator.get_own_army_dict[UnitID.STALKER]
            ):
                z.attack(zealot_target)

    def _do_tempest_macro_plan(self):
        self._macro_plan = MacroPlan()
        pylon_loc = (
            self.ai.mediator.get_own_nat
            if self.ai.townhalls.ready.amount >= 2
            and self.ai.structures(UnitID.PYLON).amount >= 7
            else self._macro_location
        )
        self._macro_plan.add(
            AutoSupply(
                base_location=pylon_loc,
                return_true_if_supply_required=True,
            )
        )
        if (
            self.ai.supply_cap < 200
            and self.ai.supply_used >= 28
            and self.ai.supply_left <= 6
            and self.ai.already_pending(UnitID.PYLON) < 1
            and self.ai.minerals >= 100
        ):
            self._macro_plan.add(
                BuildStructure(
                    base_location=pylon_loc,
                    structure_id=UnitID.PYLON,
                    production=False,
                    to_count=self.ai.structures(UnitID.PYLON).amount + 1,
                )
            )
        self._macro_plan.add(BuildWorkers(min(80, 22 * self.ai.townhalls.amount)))

        own_army = self.ai.mediator.get_own_army_dict
        num_tempests = len(own_army[UnitID.TEMPEST]) + cy_unit_pending(
            self.ai, UnitID.TEMPEST
        )
        num_bases = self.ai.townhalls.amount + self.ai.already_pending(UnitID.NEXUS)

        # Deimos-style Fast-Expand Tempest curve (runs BEFORE Zealot freeflow dump!):
        # 2nd base right after 1st Tempest (~2:15-3:00), 3rd @ ~4:10, 4th @ ~6:00, 5th @ ~8:00, up to 7 bases
        if self.ai.time < 245.0:
            desired_bases = 2 if (num_tempests >= 1 or self.ai.minerals >= 350) else 1
        elif self.ai.time < 360.0:
            desired_bases = 3
        elif self.ai.time < 480.0:
            desired_bases = 4
        elif self.ai.time < 600.0:
            desired_bases = 5
        else:
            desired_bases = 7

        early_rush = bool(
            self.ai.mediator.get_did_enemy_rush
            or self.ai.mediator.get_main_ground_threats_near_townhall
        )
        want_expand = num_bases < desired_bases and not early_rush
        saving_for_nexus = bool(
            want_expand
            and self.ai.minerals < 400
            and (
                (num_bases == 1 and num_tempests >= 1 and self.ai.minerals >= 180)
                or (num_bases >= 2 and self.ai.minerals >= 225)
            )
        )
        if want_expand:
            self._macro_plan.add(
                ExpansionController(
                    to_count=min(desired_bases, num_bases + 1),
                    can_afford_check=True,
                    check_location_is_safe=True,
                    max_pending=1,
                    prioritize=True,
                )
            )

        if self.ai.build_order_runner.chosen_opening == "OneBaseTempest":
            if saving_for_nexus:
                army_comp = {
                    UnitID.TEMPEST: {"proportion": 1.0, "priority": 0},
                }
            elif num_tempests >= 3 and (num_bases >= 2 or self.ai.minerals >= 450):
                army_comp = {
                    UnitID.TEMPEST: {"proportion": 0.72, "priority": 0},
                    UnitID.ZEALOT: {"proportion": 0.28, "priority": 1},
                }
            else:
                army_comp = {
                    UnitID.TEMPEST: {"proportion": 0.88, "priority": 0},
                    UnitID.ZEALOT: {"proportion": 0.12, "priority": 1},
                }
        else:
            army_comp = {
                UnitID.TEMPEST: {"proportion": 1.0, "priority": 0},
            }

        self._macro_plan.add(
            SpawnController(
                army_composition_dict=army_comp,
                freeflow_mode=not saving_for_nexus,
            )
        )
        if not saving_for_nexus:
            self._macro_plan.add(
                ProductionController(
                    army_composition_dict=army_comp, base_location=self._macro_location
                )
            )

        # Shield Battery sustain: 2 Batteries on 2+ bases (main/natural front) so Tempests heal & kite
        desired_bats = min(4, max(1, self.ai.townhalls.ready.amount))
        cur_bats = self.ai.structures(UnitID.SHIELDBATTERY).amount + self.ai.already_pending(
            UnitID.SHIELDBATTERY
        )
        if cur_bats < desired_bats and self.ai.structures(UnitID.CYBERNETICSCORE).ready:
            bat_base = (
                self.ai.mediator.get_own_nat
                if self.ai.townhalls.amount >= 2
                else self.ai.start_location
            )
            self._macro_plan.add(
                BuildStructure(
                    base_location=bat_base,
                    structure_id=UnitID.SHIELDBATTERY,
                    static_defence=True,
                    to_count=desired_bats,
                )
            )

        # JimmyBotP lesson: add TwilightCouncil for Charge once on 2+ bases with Zealots
        if (
            self.ai.townhalls.amount >= 2
            and num_tempests >= 2
            and not self.ai.structures(UnitID.TWILIGHTCOUNCIL)
            and not self.ai.already_pending(UnitID.TWILIGHTCOUNCIL)
        ):
            self._macro_plan.add(
                TechUp(
                    desired_tech=UnitID.TWILIGHTCOUNCIL,
                    base_location=self._macro_location,
                )
            )

        # Upgrades start as soon as we have 2 gases + either 2nd base or 2 Tempests
        if len(self.ai.gas_buildings) >= 2 and (
            self.ai.townhalls.amount >= 2 or num_tempests >= 2
        ):
            upgs: list[UpgradeId] = [
                UpgradeId.TEMPESTGROUNDATTACKUPGRADE,
                UpgradeId.PROTOSSAIRWEAPONSLEVEL1,
                UpgradeId.PROTOSSAIRARMORSLEVEL1,
                UpgradeId.WARPGATERESEARCH,
            ]
            if self.ai.structures(UnitID.TWILIGHTCOUNCIL).ready:
                upgs.append(UpgradeId.CHARGE)
            upgs.extend(
                [
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL2,
                    UpgradeId.PROTOSSAIRARMORSLEVEL2,
                    UpgradeId.PROTOSSAIRWEAPONSLEVEL3,
                    UpgradeId.PROTOSSAIRARMORSLEVEL3,
                ]
            )
            self._macro_plan.add(
                UpgradeController(
                    upgs,
                    self._macro_location,
                )
            )

        self._macro_plan.add(
            GasBuildingController(
                to_count=min(self.ai.townhalls.ready.amount * 2, 10), max_pending=2
            )
        )

        self.ai.register_behavior(self._macro_plan)

    def _handle_chrono_boosts(self):
        if not self.ai.build_order_runner.build_completed:
            return
        available_nexuses = [
            th for th in self.ai.townhalls if th.energy >= 50 and th.is_ready
        ]
        if not available_nexuses:
            return

        # Priority order: active rush Gateways -> Stargates -> FleetBeacon/Twilight/Cyber upgrades -> Nexus Probes
        priority_types: list[UnitID] = (
            [UnitID.GATEWAY, UnitID.STARGATE, UnitID.NEXUS]
            if self.ai.mediator.get_did_enemy_rush
            else [
                UnitID.STARGATE,
                UnitID.FLEETBEACON,
                UnitID.TWILIGHTCOUNCIL,
                UnitID.CYBERNETICSCORE,
                UnitID.NEXUS,
            ]
        )

        used_nexuses = 0
        for ptype in priority_types:
            if used_nexuses >= len(available_nexuses):
                break
            if ptype == UnitID.NEXUS and self.ai.supply_workers >= 66:
                continue
            targets = [
                s
                for s in self.ai.structures
                if s.is_ready
                and not s.is_idle
                and s.type_id == ptype
                and not s.has_buff(BuffId.CHRONOBOOSTENERGYCOST)
                and s.orders
                and s.orders[0].progress < 0.7
                and (s.is_powered or s.type_id == UnitID.NEXUS)
            ]
            for tgt in targets:
                if used_nexuses >= len(available_nexuses):
                    break
                available_nexuses[used_nexuses](
                    AbilityId.EFFECT_CHRONOBOOSTENERGYCOST, tgt
                )
                used_nexuses += 1
