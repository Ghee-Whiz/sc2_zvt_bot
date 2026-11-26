from ares import AresBot
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import KeepUnitSafe
from ares.behaviors.macro import BuildStructure
from ares.consts import TOWNHALL_TYPES, WORKER_TYPES, UnitRole, UnitTreeQueryType
from cython_extensions import (
    cy_center,
    cy_closest_to,
    cy_distance_to_squared,
    cy_towards,
    cy_unit_pending,
)
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.banshee_harass import BansheeHarass
from bot.combat.base_combat import BaseCombat
from bot.combat.cyclone_combat import CycloneCombat
from bot.combat.raven_micro import micro_ravens
from bot.openings.bio import Bio
from bot.openings.opening_base import OpeningBase
from bot.openings.reapers import Reapers

CLOAK_PROGRESS_TO_HARASS: float = 0.3
MARINE_ATTACK_SUPPLY: int = 30

# True capital air threats that warrant a pure-air Viking surge (excludes Colossus,
# which is countered by layering Vikings onto full TvP Marauder+Marine+Tank+Medivac+Ghost!)
TRUE_HEAVY_AIR_ENEMIES: set[UnitTypeId] = {
    UnitTypeId.TEMPEST,
    UnitTypeId.CARRIER,
    UnitTypeId.VOIDRAY,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.MUTALISK,
    UnitTypeId.BROODLORD,
}

HEAVY_AIR_ENEMIES: set[UnitTypeId] = TRUE_HEAVY_AIR_ENEMIES | {
    UnitTypeId.COLOSSUS,
}

ALL_AIR_THREATS: set[UnitTypeId] = HEAVY_AIR_ENEMIES | {
    UnitTypeId.VIKINGFIGHTER,
    UnitTypeId.VIKINGASSAULT,
    UnitTypeId.BANSHEE,
    UnitTypeId.LIBERATOR,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.MEDIVAC,
    UnitTypeId.RAVEN,
    UnitTypeId.CORRUPTOR,
    UnitTypeId.VIPER,
    UnitTypeId.PHOENIX,
    UnitTypeId.ORACLE,
    UnitTypeId.WARPPRISM,
    UnitTypeId.MOTHERSHIP,
}

MATRIX_PRIORITY_TARGETS: set[UnitTypeId] = {
    UnitTypeId.SIEGETANKSIEGED,
    UnitTypeId.SIEGETANK,
    UnitTypeId.COLOSSUS,
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.THOR,
    UnitTypeId.THORAP,
    UnitTypeId.IMMORTAL,
    UnitTypeId.WARPPRISM,
    UnitTypeId.INFESTOR,
}


class CloakBanshee(OpeningBase):
    """Phobos-inspired OneOneOneCyclone opening:
    - 1-base 2-gas 1-1-1: 2 Reapers -> Cyclones (+Mag-Field) + Cloak/Speed Banshees + proactive Raven
    - Reactive Hellion branch when scouting early Zergling/Baneling pressure
    - Reactive Viking/Tank scaling against TvT Tank-Viking and heavy air (Tempest/Void/BC/Muta)
    - Expands at ~3:45 behind pressure with Base 1-2 Orbital, Base 3+ Planetary Fortress
    - Threat-guarded addon construction (avoids Phobos's addon cancel-spam bug under attack)
    """

    _bio: OpeningBase
    _reapers: OpeningBase
    _banshee_harass: BaseCombat
    _cyclone_combat: BaseCombat
    _repair_spot: Point2

    def __init__(self):
        super().__init__()
        self._harass_started: bool = False
        self._harass_index: int = 0
        self._addon_cooldown: dict[int, float] = {}
        self._raven_cast_cd: dict[int, float] = {}
        self._lurker_seen: bool = False
        self._stabilizing: bool = False
        self._stabilize_since: float = -99.0
        self._peak_army_supply: float = 0.0

    def _is_behind_stabilizing(self) -> bool:
        """Maru 'Playing From Behind' state with clean hysteresis:
        Refuse bad open-map fights when behind in army supply, base count, or right after
        heavy army losses—anchor behind our PF/choke + Bunkers + Tanks + Liberators until
        we stabilize or crush an incoming wave!
        """
        now = self.ai.time
        own_army_sup = float(self.ai.supply_army)
        peak = float(getattr(self, "_peak_army_supply", 0.0))
        if own_army_sup > peak:
            self._peak_army_supply = own_army_sup
        elif now >= 300.0:
            # Slow peak decay so recovery isn't stuck forever after a 15-minute peak
            self._peak_army_supply = max(own_army_sup, peak - 0.15)

        if now < 210.0 or own_army_sup >= 92.0:
            self._stabilizing = False
            return False

        ignore_types = WORKER_TYPES | {
            UnitTypeId.OVERLORD,
            UnitTypeId.OVERSEER,
            UnitTypeId.CHANGELING,
            UnitTypeId.CHANGELINGMARINE,
            UnitTypeId.CHANGELINGMARINESHIELD,
            UnitTypeId.CHANGELINGZERGLING,
            UnitTypeId.CHANGELINGZERGLINGWINGS,
            UnitTypeId.LARVA,
            UnitTypeId.EGG,
            UnitTypeId.CREEPTUMOR,
            UnitTypeId.CREEPTUMORBURROWED,
            UnitTypeId.CREEPTUMORQUEEN,
        }
        enemy_combat = [
            e for e in self.ai.enemy_units if e.type_id not in ignore_types
        ]
        enemy_sup = float(self.ai.get_total_supply(enemy_combat)) if enemy_combat else 0.0
        own_bases = len(self.ai.townhalls)
        enemy_bases = sum(
            1 for s in self.ai.enemy_structures if s.type_id in TOWNHALL_TYPES
        )
        recent_wipe = (
            float(getattr(self, "_peak_army_supply", 0.0)) >= 40.0
            and own_army_sup < float(getattr(self, "_peak_army_supply", 0.0)) * 0.58
        )
        base_behind = (
            (self.ai.enemy_race == Race.Protoss and enemy_bases >= own_bases + 1 and own_army_sup < 65.0)
            or (self.ai.enemy_race == Race.Zerg and enemy_bases >= own_bases + 2 and own_army_sup < 65.0)
        )
        outnumbered = enemy_sup >= max(18.0, own_army_sup * 1.20) and own_army_sup < 82.0

        active = bool(getattr(self, "_stabilizing", False))
        since = float(getattr(self, "_stabilize_since", -99.0))
        if not active:
            if outnumbered or base_behind or recent_wipe:
                self._stabilizing = True
                self._stabilize_since = now
                return True
            return False
        else:
            # Hold at least 12s once entered so Tanks & Liberators actually lock down the choke
            if now - since < 12.0:
                return True
            recovered = (
                own_army_sup >= 86.0
                or (
                    own_army_sup >= max(38.0, enemy_sup * 1.15)
                    and not base_behind
                    and not recent_wipe
                )
            )
            if recovered:
                self._stabilizing = False
                return False
            return True

    def _defensive_choke_anchor(self) -> Point2:
        """Defensive rally anchor behind our outermost PF (or natural front on 2 bases, main ramp on 1)."""
        start = self.ai.start_location
        ready_ths = [th for th in self.ai.townhalls if th.is_ready and not th.is_flying]
        if len(ready_ths) <= 1:
            return Point2(cy_towards(self.ai.main_base_ramp.top_center, start, 3.0))
        pfs = [th for th in ready_ths if th.type_id == UnitTypeId.PLANETARYFORTRESS]
        if pfs:
            outer_pf = max(pfs, key=lambda t: cy_distance_to_squared(t.position, start))
            return Point2(cy_towards(outer_pf.position, self.ai.game_info.map_center, 3.0))
        nat = max(ready_ths, key=lambda t: cy_distance_to_squared(t.position, start))
        return Point2(cy_towards(nat.position, self.ai.game_info.map_center, 4.5))

    def _enemy_zerg_ghost_worthy(self) -> bool:
        """True in TvZ once Lurkers, Ultralisks, Hive, Brood Lords, Vipers, or Infestors are spotted."""
        if self.ai.enemy_race != Race.Zerg:
            return False
        if self._enemy_lurker_tech():
            return True
        return any(
            s.type_id in {UnitTypeId.HIVE, UnitTypeId.ULTRALISKCAVERN, UnitTypeId.GREATERSPIRE, UnitTypeId.INFESTATIONPIT}
            for s in self.ai.enemy_structures
        ) or any(
            u.type_id in {UnitTypeId.ULTRALISK, UnitTypeId.BROODLORD, UnitTypeId.VIPER, UnitTypeId.INFESTOR}
            for u in self.ai.enemy_units
        )

    def _enemy_lurker_tech(self) -> bool:
        """Sticky Lurker detection once Lurker Den, Lurker Eggs, or Lurkers are spotted."""
        if getattr(self, "_lurker_seen", False):
            return True
        if self.ai.enemy_race != Race.Zerg:
            return False
        if any(
            s.type_id == UnitTypeId.LURKERDENMP for s in self.ai.enemy_structures
        ) or any(
            u.type_id
            in {
                UnitTypeId.LURKERMP,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.LURKERMPEGG,
            }
            for u in self.ai.enemy_units
        ):
            self._lurker_seen = True
            return True
        return False

    def _tvt_tank_viking_mode(self) -> bool:
        if self.ai.enemy_race != Race.Terran:
            return False
        if self.ai.time >= 300.0:
            return True
        return any(
            u.type_id
            in {
                UnitTypeId.VIKINGFIGHTER,
                UnitTypeId.VIKINGASSAULT,
                UnitTypeId.SIEGETANK,
                UnitTypeId.SIEGETANKSIEGED,
            }
            for u in self.ai.enemy_units
        )

    def _own_viking_count(self) -> int:
        own_army = self.ai.mediator.get_own_army_dict
        return (
            len(own_army[UnitTypeId.VIKINGFIGHTER])
            + len(own_army[UnitTypeId.VIKINGASSAULT])
            + int(cy_unit_pending(self.ai, UnitTypeId.VIKINGFIGHTER))
        )

    def _desired_vikings(self) -> int:
        """Dynamic enemy-composition-driven Viking cap: never build Vikings when no AA is needed."""
        colossi = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.COLOSSUS
        )
        true_heavy_air = sum(
            1 for u in self.ai.enemy_units if u.type_id in TRUE_HEAVY_AIR_ENEMIES
        )
        all_air = sum(
            1 for u in self.ai.enemy_units if u.type_id in ALL_AIR_THREATS
        )
        light_air = max(0, all_air - true_heavy_air - colossi)
        has_capital_air_tech = any(
            s.type_id in {UnitTypeId.FLEETBEACON, UnitTypeId.FUSIONCORE}
            for s in self.ai.enemy_structures
        )
        has_robo_bay = any(
            s.type_id == UnitTypeId.ROBOTICSBAY for s in self.ai.enemy_structures
        )

        if true_heavy_air >= 1:
            cap = 24 if true_heavy_air >= 4 else 18
            return min(cap, max(6, true_heavy_air * 2 + colossi * 3 + light_air + 2))
        if colossi >= 1:
            return min(14, max(6, colossi * 3 + light_air))
        if has_robo_bay and self.ai.time >= 240.0:
            return 6
        if has_capital_air_tech and self.ai.time >= 240.0:
            return 10
        if self.ai.enemy_race == Race.Terran:
            if all_air == 0:
                return 2 if self.ai.time >= 300.0 else 0
            return min(16, max(4, all_air + 3))
        if all_air >= 2:
            return min(8, all_air + 2)
        return 0

    def _enemy_heavy_air(self) -> bool:
        """Pure-air Viking surge ONLY for true capital air fleets (Tempest/Carrier/VoidRay/BC/Muta/BL).
        NEVER triggers for Protoss RoboticsBay/Colossus (handled by full TvP MMM+Tank+Viking+Ghost!)."""
        true_heavy_air = sum(
            1 for u in self.ai.enemy_units if u.type_id in TRUE_HEAVY_AIR_ENEMIES
        )
        has_capital_air_tech = any(
            s.type_id in {UnitTypeId.FLEETBEACON, UnitTypeId.FUSIONCORE}
            for s in self.ai.enemy_structures
        )
        if true_heavy_air == 0 and not (has_capital_air_tech and self.ai.time >= 240.0):
            return False
        desired = self._desired_vikings()
        if desired < 4:
            return False
        return self._own_viking_count() < desired

    def _protoss_has_robo_or_observer(self) -> bool:
        if self.ai.enemy_race != Race.Protoss:
            return False
        return any(
            s.type_id in {UnitTypeId.ROBOTICSFACILITY, UnitTypeId.ROBOTICSBAY}
            for s in self.ai.enemy_structures
        ) or any(
            u.type_id in {UnitTypeId.OBSERVER, UnitTypeId.IMMORTAL, UnitTypeId.COLOSSUS}
            for u in self.ai.enemy_units
        )

    def _enemy_ling_bane_rush(self) -> bool:
        if self.ai.enemy_race != Race.Zerg or self.ai.time > 360.0:
            return False
        ling_bane = sum(
            1
            for u in self.ai.enemy_units
            if u.type_id in {UnitTypeId.ZERGLING, UnitTypeId.BANELING}
        )
        has_bnest = any(
            s.type_id == UnitTypeId.BANELINGNEST for s in self.ai.enemy_structures
        )
        return ling_bane >= 10 or (has_bnest and self.ai.time < 270.0)

    def _early_proxy_emergency(self) -> bool:
        """Detect early proxy Bunker / 3-Rax Marine / Proxy Gateway rushes (<4:30)
        so we drop a ramp Bunker + pump pure Marines/Cyclones instead of dying on 4 Marines!"""
        if self.ai.time > 270.0 or len(self.ai.townhalls) >= 2:
            return False
        start = self.ai.start_location
        proxy_bunker_or_cannon = any(
            s.type_id in {UnitTypeId.BUNKER, UnitTypeId.PHOTONCANNON}
            and cy_distance_to_squared(s.position, start) <= 1600.0
            for s in self.ai.enemy_structures
        )
        if proxy_bunker_or_cannon:
            return True
        proxy_prod = sum(
            1
            for s in self.ai.enemy_structures
            if s.type_id in {UnitTypeId.BARRACKS, UnitTypeId.GATEWAY, UnitTypeId.FACTORY}
            and cy_distance_to_squared(s.position, start) <= 2025.0
        )
        if proxy_prod >= 2:
            return True
        near_combat = sum(
            1
            for u in self.ai.enemy_units
            if not u.is_memory
            and not u.is_flying
            and u.type_id not in WORKER_TYPES
            and cy_distance_to_squared(u.position, start) <= 900.0
        )
        return near_combat >= 5

    def _manage_defensive_bunkers(self) -> None:
        """Maru Bunker micro: load Marauders + Marines when enemies approach, unload when clear,
        and auto-salvage obsolete main-ramp Bunkers late-game once we're ahead on 3+ bases!"""
        own_structs = self.ai.mediator.get_own_structures_dict
        bunkers = [b for b in own_structs[UnitTypeId.BUNKER] if b.is_ready]
        if not bunkers:
            return
        enemy_combat = [
            e
            for e in self.ai.enemy_units
            if not e.is_memory
            and e.type_id not in WORKER_TYPES
            and e.type_id != UnitTypeId.OVERLORD
        ]
        own_army = self.ai.mediator.get_own_army_dict
        # Load Marauders first (125 HP + +Armored bonus!), then Marines
        bio_loaders = list(own_army[UnitTypeId.MARAUDER]) + list(own_army[UnitTypeId.MARINE])
        ramp_top = self.ai.main_base_ramp.top_center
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
                far_clear = not any(
                    cy_distance_to_squared(e.position, bunker.position) <= 361.0
                    for e in enemy_combat
                )
                if far_clear:
                    bunker(AbilityId.UNLOADALL_BUNKER)
            elif (
                not near_threats
                and bunker.cargo_used == 0
                and len(self.ai.townhalls) >= 3
                and self.ai.supply_army >= 90
                and not getattr(self, "_stabilizing", False)
                and cy_distance_to_squared(bunker.position, ramp_top) <= 64.0
                and not any(
                    cy_distance_to_squared(e.position, bunker.position) <= 576.0
                    for e in enemy_combat
                )
            ):
                # Reclaim 75 minerals from obsolete 1-base main-ramp Bunker once stabilized late game
                bunker(AbilityId.SALVAGEEFFECT_SALVAGE)

    def _want_proactive_raven(self) -> bool:
        # In TvP we run Reactor Starports (2x Medivac + 2x Viking); only build a Raven if DT/DarkShrine seen!
        if self.ai.enemy_race == Race.Protoss:
            dt_threat = any(
                s.type_id == UnitTypeId.DARKSHRINE for s in self.ai.enemy_structures
            ) or any(
                u.type_id == UnitTypeId.DARKTEMPLAR for u in self.ai.enemy_units
            )
            if not dt_threat:
                return False
        num_ravens = len(self.ai.mediator.get_own_army_dict[UnitTypeId.RAVEN]) + int(
            cy_unit_pending(self.ai, UnitTypeId.RAVEN)
        )
        num_banshees = len(
            self.ai.mediator.get_own_army_dict[UnitTypeId.BANSHEE]
        ) + int(cy_unit_pending(self.ai, UnitTypeId.BANSHEE))
        desired_ravens = 2 if self._enemy_lurker_tech() else 1
        if num_ravens >= desired_ravens:
            return False
        # In TvZ get 1 early Raven to clear Creep Tumors & reveal burrowed Zerg units
        # (scale to 2 Ravens once Lurkers are spotted so army + home both keep mobile detection!)
        if self.ai.enemy_race == Race.Zerg:
            return num_banshees >= 1 or self.ai.time >= 230.0
        return num_banshees >= 2 or self.ai.time >= 290.0

    @property
    def army_comp(self) -> dict:
        has_fac_tl = bool(self.ai.structures(UnitTypeId.FACTORYTECHLAB).ready)
        need_raven = self._want_proactive_raven()

        # Reactive branch 0: Early Proxy 3-Rax Marine / Bunker / Gateway rush -> pure Marine + Cyclone/Tank hold!
        if self._early_proxy_emergency():
            if has_fac_tl:
                return {
                    UnitTypeId.MARINE: {"proportion": 0.65, "priority": 0},
                    UnitTypeId.CYCLONE: {"proportion": 0.20, "priority": 1},
                    UnitTypeId.SIEGETANK: {"proportion": 0.15, "priority": 1},
                }
            return {UnitTypeId.MARINE: {"proportion": 1.0, "priority": 0}}

        # Reactive branch 1: Early Zergling/Baneling pressure -> Hellions + Cloak Banshee + Marines
        if self._enemy_ling_bane_rush():
            comp: dict = {
                UnitTypeId.BANSHEE: {"proportion": 0.30, "priority": 0},
                UnitTypeId.HELLION: {"proportion": 0.35, "priority": 0},
                UnitTypeId.MARINE: {"proportion": 0.35, "priority": 1},
            }
            if need_raven:
                comp[UnitTypeId.RAVEN] = {"proportion": 0.10, "priority": 0}
            return comp

        # Reactive branch 2: Heavy enemy capital air (Battlecruisers/Tempests/VoidRays/Carriers/Mutas/Broods)
        # Works in ALL matchups INCLUDING TvT (e.g. Roro 17-BC mass!) -> Viking + Thor + Marine surge!
        if self._enemy_heavy_air():
            has_armory = bool(self.ai.structures(UnitTypeId.ARMORY).ready)
            own_army = self.ai.mediator.get_own_army_dict
            n_thors = (
                len(own_army[UnitTypeId.THOR])
                + len(own_army[UnitTypeId.THORAP])
                + int(cy_unit_pending(self.ai, UnitTypeId.THOR))
            )
            n_medis = len(own_army[UnitTypeId.MEDIVAC]) + int(
                cy_unit_pending(self.ai, UnitTypeId.MEDIVAC)
            )
            comp = {
                UnitTypeId.VIKINGFIGHTER: {"proportion": 0.44, "priority": 0},
                UnitTypeId.MARINE: {"proportion": 0.30, "priority": 1},
            }
            if has_fac_tl and has_armory and n_thors < 5:
                comp[UnitTypeId.THOR] = {"proportion": 0.18, "priority": 0}
            elif has_fac_tl:
                comp[UnitTypeId.CYCLONE] = {"proportion": 0.16, "priority": 1}
            if n_medis < 3:
                comp[UnitTypeId.MEDIVAC] = {"proportion": 0.08, "priority": 2}
            if need_raven:
                comp[UnitTypeId.RAVEN] = {"proportion": 0.08, "priority": 0}
            return comp

        # Reactive branch 3: TvT Tank / Viking / Bio backbone (scales Marauders vs Thors, respects caps!)
        if self._tvt_tank_viking_mode():
            own_army = self.ai.mediator.get_own_army_dict
            has_rax_tl = bool(self.ai.structures(UnitTypeId.BARRACKSTECHLAB).ready)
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
            n_banshees = len(own_army[UnitTypeId.BANSHEE]) + int(
                cy_unit_pending(self.ai, UnitTypeId.BANSHEE)
            )
            need_vikings = self._own_viking_count() < self._desired_vikings()
            enemy_heavy_mech = any(
                u.type_id in {UnitTypeId.THOR, UnitTypeId.THORAP, UnitTypeId.MARAUDER}
                for u in self.ai.enemy_units
            )
            # TvT Tank-Viking backbone: omit Cyclone whenever we need more Siege Tanks
            # so 100g Cyclones never drain gas before 125g Siege Tanks can train!
            want_tank_next = n_tanks < 6 or n_tanks < n_cycs + 2
            tank_prio = 0 if want_tank_next else 1
            cyc_prio = 1 if tank_prio == 0 else 0
            enemy_aa_tvt = any(
                u.type_id in {UnitTypeId.VIKINGFIGHTER, UnitTypeId.RAVEN, UnitTypeId.THOR, UnitTypeId.THORAP}
                for u in self.ai.enemy_units
            )
            banshee_cap_tvt = 2 if (enemy_aa_tvt and self.ai.time >= 360.0) else 4
            if has_fac_tl:
                comp = {
                    UnitTypeId.SIEGETANK: {"proportion": 0.28, "priority": tank_prio},
                    UnitTypeId.MARINE: {"proportion": 0.30 if enemy_heavy_mech else 0.36, "priority": 1},
                }
                if has_rax_tl and enemy_heavy_mech:
                    comp[UnitTypeId.MARAUDER] = {"proportion": 0.16, "priority": 0}
                if not want_tank_next and not enemy_heavy_mech:
                    comp[UnitTypeId.CYCLONE] = {"proportion": 0.12, "priority": cyc_prio}
                if n_banshees < banshee_cap_tvt:
                    comp[UnitTypeId.BANSHEE] = {"proportion": 0.10, "priority": 2}
                if need_vikings:
                    comp[UnitTypeId.VIKINGFIGHTER] = {"proportion": 0.22, "priority": 0}
                if n_medis < 6:
                    comp[UnitTypeId.MEDIVAC] = {"proportion": 0.12, "priority": 1}
            else:
                comp = {
                    UnitTypeId.MARINE: {"proportion": 0.45, "priority": 1},
                }
                if has_rax_tl and enemy_heavy_mech:
                    comp[UnitTypeId.MARAUDER] = {"proportion": 0.20, "priority": 0}
                if n_banshees < banshee_cap_tvt:
                    comp[UnitTypeId.BANSHEE] = {"proportion": 0.25, "priority": 1}
                if need_vikings:
                    comp[UnitTypeId.VIKINGFIGHTER] = {"proportion": 0.25, "priority": 0}
            if need_raven:
                comp[UnitTypeId.RAVEN] = {"proportion": 0.10, "priority": 0}
            return comp

        # Core Phobos OneOneOneCyclone composition:
        # Early 1-1-1: Banshee + Cyclone + Raven + Marine
        # Mid/Late (2+ bases, >=6m): add Siege Tanks + Marauders (vs P/armored Z) + hard-capped Medivacs!
        own_army = self.ai.mediator.get_own_army_dict
        has_rax_tl = bool(self.ai.structures(UnitTypeId.BARRACKSTECHLAB).ready)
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
        n_banshees = len(own_army[UnitTypeId.BANSHEE]) + int(
            cy_unit_pending(self.ai, UnitTypeId.BANSHEE)
        )
        n_libs = (
            len(own_army[UnitTypeId.LIBERATOR])
            + len(own_army[UnitTypeId.LIBERATORAG])
            + int(cy_unit_pending(self.ai, UnitTypeId.LIBERATOR))
        )
        n_ghosts = len(own_army[UnitTypeId.GHOST]) + int(
            cy_unit_pending(self.ai, UnitTypeId.GHOST)
        )
        has_ghost_acad = bool(self.ai.structures(UnitTypeId.GHOSTACADEMY).ready)
        need_vikings = self._own_viking_count() < self._desired_vikings()

        # Dedicated TvP Core (right from 1-Rax FE completion ~2:50!):
        # Heavy Marauder + Marine + Medivac + Siege Tanks + Ghost EMP + Reactor Vikings vs Colossi!
        # Zero wasted Banshees or Cyclones against Protoss Robo/Observer/Immortal!
        if self.ai.enemy_race == Race.Protoss:
            comp = {
                UnitTypeId.MARINE: {"proportion": 0.24 if has_rax_tl else 0.55, "priority": 2},
            }
            if has_rax_tl:
                comp[UnitTypeId.MARAUDER] = {"proportion": 0.34, "priority": 0}
                protoss_heavy_casters = sum(
                    1
                    for u in self.ai.enemy_units
                    if u.type_id in {UnitTypeId.HIGHTEMPLAR, UnitTypeId.ARCHON, UnitTypeId.IMMORTAL}
                )
                tvp_ghost_cap = 8 if protoss_heavy_casters >= 6 else 5
                if has_ghost_acad and n_ghosts < tvp_ghost_cap:
                    comp[UnitTypeId.GHOST] = {
                        "proportion": 0.16 if protoss_heavy_casters >= 6 else 0.14,
                        "priority": 0 if n_ghosts < 4 else 1,
                    }
            if has_fac_tl:
                # Siege Tanks crush Blink Stalkers, Zealots, and HTs; omit Cyclones completely!
                comp[UnitTypeId.SIEGETANK] = {
                    "proportion": 0.18,
                    "priority": 0 if n_tanks < 6 else 1,
                }
            if need_vikings:
                comp[UnitTypeId.VIKINGFIGHTER] = {"proportion": 0.26, "priority": 0}
            # Cap Medivacs at 4 (or omit past 2 while behind on Colossus Vikings) so 100m Medivacs
            # NEVER starve 150m Vikings or flood 11 Medivacs!
            medi_cap = 2 if need_vikings else 4
            if n_medis < medi_cap:
                comp[UnitTypeId.MEDIVAC] = {
                    "proportion": 0.12,
                    "priority": 1 if need_vikings else 0,
                }
            if need_raven and bool(self.ai.structures(UnitTypeId.STARPORTTECHLAB).ready):
                comp[UnitTypeId.RAVEN] = {"proportion": 0.08, "priority": 0}
            return comp

        has_lurkers = self._enemy_lurker_tech()
        enemy_lurkers_live = sum(
            1
            for u in self.ai.enemy_units
            if u.type_id
            in {
                UnitTypeId.LURKERMP,
                UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.LURKERMPEGG,
            }
        )
        has_ultra_tech = any(
            u.type_id == UnitTypeId.ULTRALISK for u in self.ai.enemy_units
        ) or any(
            s.type_id in {UnitTypeId.ULTRALISKCAVERN, UnitTypeId.HIVE}
            for s in self.ai.enemy_structures
        )
        has_hydra_or_roach = any(
            u.type_id in {UnitTypeId.HYDRALISK, UnitTypeId.ROACH, UnitTypeId.RAVAGER, UnitTypeId.BANELING}
            for u in self.ai.enemy_units
        ) or any(
            s.type_id in {UnitTypeId.HYDRALISKDEN, UnitTypeId.ROACHWARREN}
            for s in self.ai.enemy_structures
        )
        enemy_zerg_aa = (
            self.ai.enemy_race == Race.Zerg
            and (
                any(
                    s.type_id in {UnitTypeId.SPORECRAWLER, UnitTypeId.HYDRALISKDEN, UnitTypeId.SPIRE}
                    for s in self.ai.enemy_structures
                )
                or any(
                    u.type_id in {UnitTypeId.HYDRALISK, UnitTypeId.MUTALISK, UnitTypeId.CORRUPTOR}
                    for u in self.ai.enemy_units
                )
            )
        )
        want_marauders = has_rax_tl and (
            self.ai.enemy_race == Race.Protoss
            or has_ultra_tech
            or has_lurkers
            or (self.ai.enemy_race == Race.Zerg and self.ai.time >= 540.0)
            or any(
                u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER}
                for u in self.ai.enemy_units
            )
        )
        if has_fac_tl:
            if has_lurkers and len(self.ai.townhalls) >= 2:
                # Hard Anti-Lurker Pivot: PURE Siege Tanks (13 range) + Liberators (capped at 4, 0 vs >=4 Corruptors)
                # + 2 Ravens + Bio screening (omit Cyclones so every Factory builds Siege Tanks!)
                enemy_corruptors = sum(
                    1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.CORRUPTOR
                )
                desired_tanks = max(10, enemy_lurkers_live + 5)
                desired_libs = 0 if enemy_corruptors >= 4 else max(3, min(4, enemy_lurkers_live + 1))
                want_tank_next = n_tanks < desired_tanks
                comp = {
                    UnitTypeId.SIEGETANK: {"proportion": 0.34, "priority": 0},
                    UnitTypeId.MARINE: {
                        "proportion": 0.22 if want_marauders else 0.32,
                        "priority": 2,
                    },
                }
                if not want_tank_next:
                    comp[UnitTypeId.CYCLONE] = {"proportion": 0.10, "priority": 2}
                if want_marauders:
                    comp[UnitTypeId.MARAUDER] = {
                        "proportion": 0.16 if has_ultra_tech else 0.12,
                        "priority": 1,
                    }
                # Maru TvZ late-game equalizer: 4-5 Ghosts for Steady Targeting (Snipe) on Lurkers/Ultras/Broods!
                if has_rax_tl and has_ghost_acad and n_ghosts < 5:
                    comp[UnitTypeId.GHOST] = {
                        "proportion": 0.14,
                        "priority": 0 if n_ghosts < 3 else 1,
                    }
                if n_libs < desired_libs:
                    comp[UnitTypeId.LIBERATOR] = {
                        "proportion": 0.22,
                        "priority": 0 if n_libs < 4 else 1,
                    }
                if n_banshees < 1 and not enemy_zerg_aa:
                    comp[UnitTypeId.BANSHEE] = {"proportion": 0.08, "priority": 2}
                # Cap Medivacs at 2 while behind on Liberators (4 max) so 100m Medivacs never starve 150m Liberators!
                lurker_medi_cap = 2 if n_libs < 4 else 4
                if n_medis < lurker_medi_cap:
                    comp[UnitTypeId.MEDIVAC] = {
                        "proportion": 0.08,
                        "priority": 1 if n_libs < 4 else 2,
                    }
            elif self.ai.enemy_race == Race.Zerg and (
                len(self.ai.townhalls) >= 2 or self.ai.time >= 210.0
            ):
                # Dedicated TvZ Bio + Siege Tank + Medivac + 1 Raven backbone (right from ~3:30!):
                # Siege Tanks hard-counter Hydralisks, Roaches, Banelings, and Lurkers;
                # cap Banshees at 1-2 (never feed 4 Banshees into Spore Crawlers + Hydras!)
                # and stop building Cyclones (they melt to Zerglings/Hydras & starve Tanks of gas!)
                tvz_tank_cap = 10 if has_hydra_or_roach else 7
                tvz_banshee_cap = 1 if (enemy_zerg_aa or self.ai.time >= 330.0) else 2
                marauder_prop = 0.26 if has_ultra_tech else (0.16 if want_marauders else 0.0)
                marine_prop = (
                    0.24 if has_ultra_tech else (0.34 if want_marauders else 0.44)
                )
                comp = {
                    UnitTypeId.SIEGETANK: {
                        "proportion": 0.28,
                        "priority": 0 if n_tanks < tvz_tank_cap else 1,
                    },
                    UnitTypeId.MARINE: {"proportion": marine_prop, "priority": 1},
                }
                if want_marauders and marauder_prop > 0.0:
                    has_roach_ravager = any(
                        u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER}
                        for u in self.ai.enemy_units
                    )
                    comp[UnitTypeId.MARAUDER] = {
                        "proportion": marauder_prop,
                        "priority": 0 if (has_ultra_tech or has_roach_ravager) else 1,
                    }
                if has_rax_tl and has_ghost_acad and self._enemy_zerg_ghost_worthy() and n_ghosts < 5:
                    comp[UnitTypeId.GHOST] = {
                        "proportion": 0.14,
                        "priority": 0 if n_ghosts < 3 else 1,
                    }
                if need_vikings:
                    comp[UnitTypeId.VIKINGFIGHTER] = {"proportion": 0.20, "priority": 0}
                if n_banshees < tvz_banshee_cap:
                    comp[UnitTypeId.BANSHEE] = {
                        "proportion": 0.10,
                        "priority": 1 if n_banshees == 0 else 2,
                    }
                if n_medis < 6:
                    comp[UnitTypeId.MEDIVAC] = {
                        "proportion": 0.14,
                        "priority": 0 if n_medis < 3 else 1,
                    }
            elif len(self.ai.townhalls) >= 2 and self.ai.time >= 360.0:
                want_tank_next = n_tanks < n_cycs or (n_cycs >= 3 and n_tanks < 3)
                tank_prio = 0 if want_tank_next else 1
                cyc_prio = 1 if tank_prio == 0 else 0
                marauder_prop = 0.28 if has_ultra_tech else 0.16
                marine_prop = (
                    0.18 if has_ultra_tech else (0.28 if want_marauders else 0.36)
                )
                comp = {
                    UnitTypeId.SIEGETANK: {"proportion": 0.24, "priority": tank_prio},
                    UnitTypeId.MARINE: {"proportion": marine_prop, "priority": 2},
                }
                if not want_tank_next:
                    comp[UnitTypeId.CYCLONE] = {"proportion": 0.18, "priority": cyc_prio}
                if want_marauders:
                    comp[UnitTypeId.MARAUDER] = {
                        "proportion": marauder_prop,
                        "priority": 0 if has_ultra_tech else 1,
                    }
                if n_banshees < 6:
                    comp[UnitTypeId.BANSHEE] = {
                        "proportion": 0.14,
                        "priority": 0 if n_banshees < 3 else 2,
                    }
                # Hard-cap Medivacs at 6 by omitting completely once reached!
                if n_medis < 6:
                    comp[UnitTypeId.MEDIVAC] = {
                        "proportion": 0.10,
                        "priority": 0 if n_medis < 3 else 2,
                    }
            else:
                comp = {
                    UnitTypeId.BANSHEE: {"proportion": 0.32, "priority": 0},
                    UnitTypeId.CYCLONE: {"proportion": 0.30, "priority": 0},
                    UnitTypeId.MARINE: {"proportion": 0.38, "priority": 1},
                }
        else:
            comp = {
                UnitTypeId.BANSHEE: {"proportion": 0.50, "priority": 0},
                UnitTypeId.MARINE: {"proportion": 0.50, "priority": 1},
            }
        if need_raven:
            comp[UnitTypeId.RAVEN] = {"proportion": 0.10, "priority": 0}
        return comp

    @property
    def upgrade_list(self) -> list[UpgradeId]:
        own_army = self.ai.mediator.get_own_army_dict
        n_banshees = len(own_army[UnitTypeId.BANSHEE]) + int(
            cy_unit_pending(self.ai, UnitTypeId.BANSHEE)
        )
        n_cycs = len(own_army[UnitTypeId.CYCLONE]) + int(
            cy_unit_pending(self.ai, UnitTypeId.CYCLONE)
        )
        # Gate Engineering Bay + Infantry +1/+1 behind 2+ bases, >=4:00, and >=12 army supply
        # so UpgradeController NEVER drops a 1:40 EBay or 3:16 Armory ahead of CC2 & defending army!
        upgs = [
            UpgradeId.STIMPACK,
            UpgradeId.SHIELDWALL,
        ]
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
        # Never waste 100m/100g on BansheeCloak/Speed for 0 Banshees (e.g. PvT) or Mag-Field for 0-2 Cyclones!
        # Also skip 150m/150g BansheeSpeed in TvZ once we pivot to Bio+Tank (unless >=3 Banshees)!
        if self.ai.enemy_race != Race.Protoss and n_banshees >= 1:
            if self.ai.enemy_race != Race.Zerg or self.ai.time < 330.0:
                upgs.insert(0, UpgradeId.BANSHEECLOAK)
            if (self.ai.enemy_race == Race.Terran and n_banshees >= 2) or n_banshees >= 3:
                upgs.append(UpgradeId.BANSHEESPEED)
        if (
            self.ai.enemy_race == Race.Terran
            and n_cycs >= 2
        ) or (
            self.ai.enemy_race == Race.Zerg
            and not self._enemy_lurker_tech()
            and n_cycs >= 3
        ):
            upgs.append(UpgradeId.CYCLONELOCKONDAMAGEUPGRADE)
        # Only queue +2/+2 and +3/+3 once on 2+ bases & +1/+1 started so UpgradeController
        # NEVER drops an Armory on 1 base before CC2!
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
        # Only research Concussive Shells AFTER Stimpack is started/done AND when Marauders are used
        stim_started = (
            UpgradeId.STIMPACK in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.STIMPACK) > 0
        )
        uses_marauders = (
            self.ai.enemy_race == Race.Protoss
            or (self.ai.enemy_race == Race.Zerg and self.ai.time >= 540.0)
            or any(
                u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER, UnitTypeId.ULTRALISK}
                for u in self.ai.enemy_units
            )
            or any(
                s.type_id in {UnitTypeId.ULTRALISKCAVERN, UnitTypeId.HIVE}
                for s in self.ai.enemy_structures
            )
        )
        if stim_started and uses_marauders:
            upgs.append(UpgradeId.PUNISHERGRENADES)
        # Maru Tower Defense upgrades: +2 PF/Bunker/Turret Armor & +1 PF/Turret Range on 3+ bases (or stabilizing)!
        has_pf = any(
            th.type_id == UnitTypeId.PLANETARYFORTRESS for th in self.ai.townhalls
        )
        if (
            (len(self.ai.townhalls) >= 3 and has_pf)
            or (getattr(self, "_stabilizing", False) and len(self.ai.townhalls) >= 2)
        ) and (
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL1 in self.ai.state.upgrades
            or self.ai.already_pending_upgrade(UpgradeId.TERRANINFANTRYWEAPONSLEVEL1) > 0
        ):
            upgs.append(UpgradeId.TERRANBUILDINGARMOR)
            upgs.append(UpgradeId.HISECAUTOTRACKING)
        # Advanced Ballistics (+3 Liberator AG range) once Fusion Core completes!
        if self.ai.structures(UnitTypeId.FUSIONCORE).ready:
            upgs.append(UpgradeId.LIBERATORAGRANGEUPGRADE)
        return upgs

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._bio = Bio()
        await self._bio.on_start(ai)
        self._reapers = Reapers()
        await self._reapers.on_start(ai)
        self._banshee_harass = BansheeHarass(ai, ai.config, ai.mediator)
        self._cyclone_combat = CycloneCombat(ai, ai.config, ai.mediator)
        self._repair_spot = Point2(
            cy_towards(ai.start_location, ai.game_info.map_center, 4.0)
        )

    async def on_step(self) -> None:
        # Failsafe: never stall inside BuildOrderRunner if a REAL early rush disrupts tech/addons
        # (Ignore 1-2 scouting workers so a single Zerg Drone never aborts Starport @ 2:19!)
        if not self.ai.build_order_runner.build_completed:
            main_threats = self.ai.mediator.get_main_ground_threats_near_townhall
            real_rush = (
                sum(1 for u in main_threats if u.type_id not in WORKER_TYPES) >= 3
                or sum(1 for u in main_threats if u.type_id in WORKER_TYPES) >= 4
                or self._early_proxy_emergency()
            )
            if self.ai.time >= 235.0 or self.ai.minerals >= 750 or real_rush:
                self.ai.build_order_runner.set_build_completed()

        if self.ai.build_order_runner.build_completed:
            self._macro()
        self._manage_defensive_bunkers()

        # Reclaim healed units returned by _general_repair as UnitRole.ATTACKING
        for banshee in self.ai.mediator.get_units_from_role(
            role=UnitRole.ATTACKING, unit_type=UnitTypeId.BANSHEE
        ):
            self.ai.mediator.assign_role(
                tag=banshee.tag, role=UnitRole.HARASSING_BANSHEE
            )
        for cyclone in self.ai.mediator.get_units_from_role(
            role=UnitRole.ATTACKING, unit_type=UnitTypeId.CYCLONE
        ):
            self.ai.mediator.assign_role(
                tag=cyclone.tag, role=UnitRole.CONTROL_GROUP_ONE
            )
        for raven in self.ai.mediator.get_units_from_role(
            role=UnitRole.ATTACKING, unit_type=UnitTypeId.RAVEN
        ):
            self.ai.mediator.assign_role(
                tag=raven.tag, role=UnitRole.CONTROL_GROUP_TWO
            )

        # 1. Early 2-Reaper harass & scouting
        await self._reapers.on_step()

        # 2. Cloak/Speed Banshee mineral-line harass
        if (
            not self._harass_started
            and self.ai.already_pending_upgrade(UpgradeId.BANSHEECLOAK)
            > CLOAK_PROGRESS_TO_HARASS
        ):
            self._harass_started = True

        banshees: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.HARASSING_BANSHEE
        )
        banshee_target: Point2 = (
            self._harass_target(banshees)
            if self._harass_started
            else self.ai.main_base_ramp.top_center
        )
        self._banshee_harass.execute(
            banshees, target=banshee_target, repair_spot=self._repair_spot
        )

        # 3. Ground/air army staging & attack target
        from bot.iwsp_helpers import iwsp_aggression_supply_target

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
        home_threats = [
            e for e in raw_home_threats if e.type_id not in changeling_types
        ] if raw_home_threats else []
        # Don't yank a huge 60+ supply pushing army back home for 1-3 Zerglings poking a PF!
        # Always pull back for real threats (>=5 units, Lurkers/Ultras/Banes/Tanks, or non-PF base).
        serious_home_threat = False
        if home_threats:
            if self.ai.supply_army < 60 or len(home_threats) >= 5:
                serious_home_threat = True
            elif any(
                e.type_id
                in {
                    UnitTypeId.LURKERMP,
                    UnitTypeId.LURKERMPBURROWED,
                    UnitTypeId.ULTRALISK,
                    UnitTypeId.BANELING,
                    UnitTypeId.BROODLORD,
                    UnitTypeId.SIEGETANKSIEGED,
                    UnitTypeId.DARKTEMPLAR,
                }
                for e in home_threats
            ):
                serious_home_threat = True
            else:
                non_pfs = [
                    th
                    for th in self.ai.townhalls
                    if th.type_id != UnitTypeId.PLANETARYFORTRESS
                ]
                serious_home_threat = any(
                    any(
                        cy_distance_to_squared(e.position, th.position) <= 225.0
                        for th in non_pfs
                    )
                    for e in home_threats
                )

        base_push_supply = (
            44.0 if self.ai.enemy_race == Race.Zerg else float(MARINE_ATTACK_SUPPLY)
        )
        marine_push_supply = iwsp_aggression_supply_target(self.ai, base_push_supply)
        stabilizing = self._is_behind_stabilizing()
        if serious_home_threat:
            # Prioritize raiders INSIDE our main mineral line (e.g. Phobos 2-Reaper!) before
            # chasing units outside our natural!
            in_main_threats = [
                e
                for e in home_threats
                if cy_distance_to_squared(e.position, self.ai.start_location) <= 256.0
            ]
            army_target: Point2 = Point2(
                cy_center(in_main_threats) if in_main_threats else cy_center(home_threats)
            )
        elif stabilizing:
            # Maru Playing-From-Behind discipline: hold & pre-siege at our choke/PF instead of
            # feeding 40 supply across the map into a much larger enemy army!
            army_target = self._defensive_choke_anchor()
        elif self.ai.supply_army >= marine_push_supply:
            army_target = self.attack_target
        else:
            army_target = self._defensive_choke_anchor()

        # 4. Cyclone Lock-On kiting micro
        cyclones: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.CONTROL_GROUP_ONE
        )
        if cyclones:
            self._cyclone_combat.execute(cyclones, target=army_target)

        # 5. Proactive Raven micro (Interference Matrix, Auto-Turrets, mobile detection)
        ravens: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.CONTROL_GROUP_TWO
        )
        if ravens:
            self._micro_ravens(ravens, army_target)

        # 6. Core Bio / Tank / Viking / Liberator / Ghost combat
        await self._bio.on_step(target=army_target, stabilizing=stabilizing)

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id == UnitTypeId.BANSHEE:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.HARASSING_BANSHEE)
        elif unit.type_id == UnitTypeId.CYCLONE:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.CONTROL_GROUP_ONE)
        elif unit.type_id == UnitTypeId.RAVEN:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.CONTROL_GROUP_TWO)
        elif unit.type_id in {
            UnitTypeId.MARINE,
            UnitTypeId.MARAUDER,
            UnitTypeId.GHOST,
            UnitTypeId.HELLION,
            UnitTypeId.VIKINGFIGHTER,
            UnitTypeId.LIBERATOR,
            UnitTypeId.SIEGETANK,
            UnitTypeId.THOR,
            UnitTypeId.THORAP,
            UnitTypeId.MEDIVAC,
        }:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    def _is_addon_safe(self, structure: Unit) -> bool:
        """Guard against Phobos's addon cancel-spam bug when a building is under attack."""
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

    def _train_priority_tech_units(self) -> bool:
        """Directly train high-priority 150m counters (Vikings vs Colossi/Air, Ghosts in PvT,
        Liberators & Siege Tanks vs Lurkers/Protoss) before SpawnController(freeflow_mode=True)
        can drain our mineral bank into 50m Marines / 100m Medivacs!
        Returns True if we should pause freeflow for ~1-2s while minerals cross 150m.
        """
        own_structs = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        rem_m = int(self.ai.minerals)
        rem_g = int(self.ai.vespene)
        rem_sup = int(self.ai.supply_left)
        hold_freeflow = False

        # 0. Priority Planetary Fortress morph BEFORE 125g Tanks/Libs/Ghosts can starve CC3/CC4!
        #    If BuildWorkers already queued an SCV on CC3/CC4, CANCEL_LAST so PF morphs immediately!
        orbitals_count = (
            len(own_structs[UnitTypeId.ORBITALCOMMAND])
            + len(own_structs[UnitTypeId.ORBITALCOMMANDFLYING])
            + int(self.ai.already_pending(UnitTypeId.ORBITALCOMMAND))
        )
        has_ready_ebay = any(eb.is_ready for eb in own_structs[UnitTypeId.ENGINEERINGBAY])
        ready_naked_ccs = [
            cc for cc in own_structs[UnitTypeId.COMMANDCENTER] if cc.is_ready and not cc.is_flying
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
            and self.ai.time >= 300.0
            and self.ai.supply_workers >= 44
            and self.ai.supply_army >= 26
            and rem_m < 400
            and not self.ai.mediator.get_main_ground_threats_near_townhall
        ):
            return True

        # 1. Priority Vikings (150m/75g, 2 sup) vs Battlecruisers / Colossi / Heavy Air / TvT
        #    Fill ALL idle Starport slots (don't break after 1!) so 2-3 Reactored Starports pump 4-6 at once!
        vikings_needed = self._desired_vikings() - self._own_viking_count()
        if vikings_needed > 0 and rem_sup >= 2:
            for sp in own_structs[UnitTypeId.STARPORT]:
                if vikings_needed <= 0 or rem_sup < 2:
                    break
                if not sp.is_ready:
                    continue
                cap = 2 if sp.has_reactor else 1
                free_slots = cap - len(sp.orders)
                while free_slots > 0 and vikings_needed > 0 and rem_sup >= 2:
                    if rem_m >= 150 and rem_g >= 75:
                        sp.train(UnitTypeId.VIKINGFIGHTER)
                        rem_m -= 150
                        rem_g -= 75
                        rem_sup -= 2
                        free_slots -= 1
                        vikings_needed -= 1
                    elif rem_g >= 75 and rem_m >= 50:
                        hold_freeflow = True
                        break
                    else:
                        break

        # 1b. Priority Thors (300m/200g, 6 sup) vs Mass Battlecruisers / Carriers / Tempests / Mutas / Broods!
        true_heavy_air = sum(
            1 for u in self.ai.enemy_units if u.type_id in TRUE_HEAVY_AIR_ENEMIES
        )
        has_armory = bool(self.ai.structures(UnitTypeId.ARMORY).ready)
        if true_heavy_air >= 2 and has_armory and rem_sup >= 6:
            n_thors = (
                len(own_army[UnitTypeId.THOR])
                + len(own_army[UnitTypeId.THORAP])
                + int(cy_unit_pending(self.ai, UnitTypeId.THOR))
            )
            desired_thors = min(5, max(2, true_heavy_air // 2))
            if n_thors < desired_thors:
                for fac in own_structs[UnitTypeId.FACTORY]:
                    if fac.is_ready and fac.is_idle and fac.has_techlab:
                        if rem_m >= 300 and rem_g >= 200:
                            fac.train(UnitTypeId.THOR)
                            rem_m -= 300
                            rem_g -= 200
                            rem_sup -= 6
                            break
                        elif rem_g >= 200 and rem_m >= 150:
                            hold_freeflow = True
                            break

        # 2a. Priority TvP Ghosts (150m/125g, 2 sup) AHEAD of Tanks #4-6 once GhostAcademy is ready
        #     and we have >=3 Tanks! Fixes PvT g03 (GhostAcademy @ 5:17 -> only 1 Ghost by 11:58 vs 14 HT!)
        want_ghosts = (
            self.ai.enemy_race == Race.Protoss or self._enemy_zerg_ghost_worthy()
        )
        has_ready_ghost_acad = bool(own_structs[UnitTypeId.GHOSTACADEMY]) and any(
            ga.is_ready for ga in own_structs[UnitTypeId.GHOSTACADEMY]
        )
        n_tanks = (
            len(own_army[UnitTypeId.SIEGETANK])
            + len(own_army[UnitTypeId.SIEGETANKSIEGED])
            + int(cy_unit_pending(self.ai, UnitTypeId.SIEGETANK))
        )
        if (
            self.ai.enemy_race == Race.Protoss
            and has_ready_ghost_acad
            and n_tanks >= 3
            and rem_sup >= 2
        ):
            n_ghosts = len(own_army[UnitTypeId.GHOST]) + int(
                cy_unit_pending(self.ai, UnitTypeId.GHOST)
            )
            protoss_heavy_casters = sum(
                1
                for u in self.ai.enemy_units
                if u.type_id in {UnitTypeId.HIGHTEMPLAR, UnitTypeId.ARCHON, UnitTypeId.IMMORTAL}
            )
            desired_ghosts = 8 if protoss_heavy_casters >= 6 else 5
            if n_ghosts < desired_ghosts:
                for rax in own_structs[UnitTypeId.BARRACKS]:
                    if n_ghosts >= desired_ghosts or rem_sup < 2:
                        break
                    if rax.is_ready and rax.is_idle and rax.has_techlab:
                        if rem_m >= 150 and rem_g >= 125:
                            rax.train(UnitTypeId.GHOST)
                            rem_m -= 150
                            rem_g -= 125
                            rem_sup -= 2
                            n_ghosts += 1
                        elif rem_g >= 100 and rem_m >= 50:
                            hold_freeflow = True
                            break

        # 2. Priority Siege Tanks (150m/125g, 3 sup) AHEAD OF Liberators & late TvZ Ghosts!
        #    Tanks crush Lings + Banes + Hydras + Lurkers together (never let 15 Liberators starve Tanks!)
        has_lurkers = self._enemy_lurker_tech()
        has_zerg_ground_tech = self.ai.enemy_race == Race.Zerg and (
            any(
                u.type_id in {UnitTypeId.HYDRALISK, UnitTypeId.ROACH, UnitTypeId.RAVAGER, UnitTypeId.BANELING}
                for u in self.ai.enemy_units
            )
            or any(
                s.type_id in {UnitTypeId.HYDRALISKDEN, UnitTypeId.ROACHWARREN}
                for s in self.ai.enemy_structures
            )
        )
        if has_lurkers:
            tank_target = 10
        elif has_zerg_ground_tech:
            tank_target = 8
        elif self.ai.enemy_race == Race.Zerg and (len(self.ai.townhalls) >= 2 or self.ai.time >= 210.0):
            tank_target = 6
        elif self.ai.enemy_race == Race.Terran and (len(self.ai.townhalls) >= 2 or self.ai.time >= 195.0):
            tank_target = 6
        elif self.ai.enemy_race == Race.Protoss or self._tvt_tank_viking_mode():
            tank_target = 6
        else:
            tank_target = 0
        if tank_target > 0 and n_tanks < tank_target and rem_sup >= 3:
            for fac in own_structs[UnitTypeId.FACTORY]:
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

        # 3. Priority Liberators (150m/125g, 3 sup) vs Zerg Lurkers — capped at 4 max & 0 vs >=4 Corruptors!
        enemy_corruptors = sum(
            1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.CORRUPTOR
        )
        n_libs = (
            len(own_army[UnitTypeId.LIBERATOR])
            + len(own_army[UnitTypeId.LIBERATORAG])
            + int(cy_unit_pending(self.ai, UnitTypeId.LIBERATOR))
        )
        if has_lurkers and enemy_corruptors < 4 and n_libs < 4 and n_tanks >= 4 and rem_sup >= 3:
            for sp in own_structs[UnitTypeId.STARPORT]:
                if not sp.is_ready:
                    continue
                cap = 2 if sp.has_reactor else 1
                if len(sp.orders) >= cap:
                    continue
                if rem_m >= 150 and rem_g >= 125:
                    sp.train(UnitTypeId.LIBERATOR)
                    rem_m -= 150
                    rem_g -= 125
                    rem_sup -= 3
                    break
                elif rem_g >= 125 and rem_m >= 50:
                    hold_freeflow = True
                    break

        # 4. Priority Ghosts (150m/125g, 2 sup) in PvT (EMP) & late-game TvZ (Maru Snipe vs Lurker/Ultra/Brood)!
        want_ghosts = (
            self.ai.enemy_race == Race.Protoss or self._enemy_zerg_ghost_worthy()
        )
        if (
            want_ghosts
            and bool(own_structs[UnitTypeId.GHOSTACADEMY])
            and any(ga.is_ready for ga in own_structs[UnitTypeId.GHOSTACADEMY])
            and rem_sup >= 2
        ):
            n_ghosts = len(own_army[UnitTypeId.GHOST]) + int(
                cy_unit_pending(self.ai, UnitTypeId.GHOST)
            )
            if self.ai.enemy_race == Race.Protoss:
                protoss_heavy_casters = sum(
                    1
                    for u in self.ai.enemy_units
                    if u.type_id in {UnitTypeId.HIGHTEMPLAR, UnitTypeId.ARCHON, UnitTypeId.IMMORTAL}
                )
                desired_ghosts = 8 if protoss_heavy_casters >= 6 else 5
            else:
                desired_ghosts = 6
            if n_ghosts < desired_ghosts:
                for rax in own_structs[UnitTypeId.BARRACKS]:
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

        # 5. Priority Marauders (100m/25g, 2 sup) in TvZ vs mass Roaches/Ravagers (prevents 50m Marine
        #    freeflow from starving BarracksTechLabs while facing 167 Roaches!)
        if self.ai.enemy_race == Race.Zerg and rem_sup >= 2:
            n_roaches = sum(
                1
                for u in self.ai.enemy_units
                if u.type_id in {UnitTypeId.ROACH, UnitTypeId.RAVAGER, UnitTypeId.ULTRALISK}
            )
            if n_roaches >= 4:
                n_marauders = len(own_army[UnitTypeId.MARAUDER]) + int(
                    cy_unit_pending(self.ai, UnitTypeId.MARAUDER)
                )
                desired_marauders = min(14, max(4, n_roaches // 2))
                if n_marauders < desired_marauders:
                    for rax in own_structs[UnitTypeId.BARRACKS]:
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

    def _manage_maru_tower_defense(self) -> None:
        """Maru 'Playing From Behind' defensive infrastructure (strictly capped, never bankrupts macro):
        1) 1 natural/choke Bunker in PvT (>=3:20) or 1-2 Bunkers when stabilizing behind!
        2) Reactive Mineral-Line Missile Turrets (<=1/base, cap 3) vs Oracles/Prisms/DTs/Mutas/Banshees.
        3) 1 defensive Sensor Tower on 3+ bases (or stabilizing on 2+ bases after 5:00).
        4) TvZ Ghost Academy (Snipe vs Lurker/Ultra/Hive) + Late-game Fusion Core (Advanced Ballistics).
        """
        own_s = self.ai.mediator.get_own_structures_dict
        own_army = self.ai.mediator.get_own_army_dict
        ready_ths = [th for th in self.ai.townhalls if th.is_ready and not th.is_flying]
        if len(self.ai.townhalls) < 2:
            return

        stabilizing = bool(getattr(self, "_stabilizing", False))
        has_ready_rax = any(r.is_ready for r in own_s[UnitTypeId.BARRACKS])
        has_ready_ebay = any(eb.is_ready for eb in own_s[UnitTypeId.ENGINEERINGBAY])

        # 1. Natural / outer-choke Bunker (Colab 17_sweep_react_static_def winner: react_static_def=1!)
        #    Drop at TvP >=3:05, TvT >=3:10, TvZ >=3:45 (minerals >=100 so Marines don't starve Bunker vs Rush/ProxyRobo!)
        want_bunkers = 0
        if self.ai.enemy_race == Race.Protoss and self.ai.time >= 185.0:
            want_bunkers = 2 if (stabilizing and len(ready_ths) >= 3) else 1
        elif self.ai.enemy_race == Race.Terran and self.ai.time >= 190.0:
            want_bunkers = 2 if (stabilizing and len(ready_ths) >= 3) else 1
        elif self.ai.enemy_race == Race.Zerg and self.ai.time >= 225.0:
            want_bunkers = 2 if (stabilizing and len(ready_ths) >= 3) else 1
        elif stabilizing and self.ai.time >= 220.0:
            want_bunkers = 2 if len(ready_ths) >= 3 else 1
        total_bunkers = len(own_s[UnitTypeId.BUNKER]) + int(
            self.ai.already_pending(UnitTypeId.BUNKER)
        )
        if (
            has_ready_rax
            and total_bunkers < want_bunkers
            and self.ai.can_afford(UnitTypeId.BUNKER)
        ):
            choke_pt = self._defensive_choke_anchor()
            self.ai.register_behavior(
                BuildStructure(
                    self.ai.start_location,
                    UnitTypeId.BUNKER,
                    closest_to=choke_pt,
                    to_count=total_bunkers + 1,
                    bunker=True,
                )
            )

        # 2. Reactive Mineral-Line Missile Turrets (placed at ACTUAL mineral-line center!)
        #    Protects against Banshees, BC Tactical Jump, Mutas, Oracles, Warp Prisms, DTs!
        air_harass_or_cloak = any(
            s.type_id
            in {
                UnitTypeId.STARGATE,
                UnitTypeId.DARKSHRINE,
                UnitTypeId.SPIRE,
                UnitTypeId.LURKERDENMP,
                UnitTypeId.FUSIONCORE,
                UnitTypeId.STARPORTTECHLAB,
            }
            for s in self.ai.enemy_structures
        ) or any(
            u.type_id
            in {
                UnitTypeId.ORACLE,
                UnitTypeId.WARPPRISM,
                UnitTypeId.DARKTEMPLAR,
                UnitTypeId.MUTALISK,
                UnitTypeId.BANSHEE,
                UnitTypeId.BATTLECRUISER,
                UnitTypeId.PHOENIX,
            }
            for u in self.ai.enemy_units
        )
        if has_ready_ebay and air_harass_or_cloak and self.ai.minerals >= 200:
            turrets = list(own_s[UnitTypeId.MISSILETURRET])
            total_turrets = len(turrets) + int(
                self.ai.structure_pending(UnitTypeId.MISSILETURRET)
            )
            max_turrets = min(4, len(ready_ths))
            if total_turrets < max_turrets and self.ai.can_afford(UnitTypeId.MISSILETURRET):
                # Pick a ready townhall that doesn't already have a turret within 10 tiles
                for th in ready_ths:
                    if not any(
                        cy_distance_to_squared(t.position, th.position) <= 100.0
                        for t in turrets
                    ):
                        base_key = min(
                            self.ai.expansion_locations_list,
                            key=lambda p: cy_distance_to_squared(p, th.position),
                        )
                        base_minerals = [
                            mf
                            for mf in self.ai.mineral_field
                            if cy_distance_to_squared(mf.position, th.position) <= 100.0
                        ]
                        if base_minerals:
                            mineral_center = Point2(cy_center(base_minerals))
                            turret_spot = Point2(
                                cy_towards(mineral_center, th.position, 2.0)
                            )
                        else:
                            turret_spot = Point2(
                                cy_towards(base_key, self.ai.game_info.map_center, -2.5)
                            )
                        self.ai.register_behavior(
                            BuildStructure(
                                base_key,
                                UnitTypeId.MISSILETURRET,
                                closest_to=turret_spot,
                                to_count=total_turrets + 1,
                            )
                        )
                        break

        # NOTE: Do NOT build SensorTower — SC2 emits Hidden unit_type=0 radar blips in
        # enemy_units that trigger KeyError: 0 inside standalone_v2/helpers_v2.py:830!

        # 3. Maru TvZ Ghost Academy (Snipe vs Lurkers, Ultralisks, Hive, Vipers, Infestors)
        if (
            self._enemy_zerg_ghost_worthy()
            and len(own_s[UnitTypeId.BARRACKS]) >= 2
            and not self.ai.structure_present_or_pending(UnitTypeId.GHOSTACADEMY)
            and self.ai.can_afford(UnitTypeId.GHOSTACADEMY)
        ):
            self.ai.register_behavior(
                BuildStructure(
                    self.ai.start_location,
                    UnitTypeId.GHOSTACADEMY,
                    to_count=1,
                )
            )

        # 5. Late-game Fusion Core for Advanced Ballistics (+3 Liberator AG range) when >=3 Liberators
        n_libs = len(own_army[UnitTypeId.LIBERATOR]) + len(own_army[UnitTypeId.LIBERATORAG])
        if (
            len(ready_ths) >= 3
            and n_libs >= 3
            and bool(own_s[UnitTypeId.STARPORT])
            and not self.ai.structure_present_or_pending(UnitTypeId.FUSIONCORE)
            and self.ai.minerals >= 250
            and self.ai.vespene >= 150
            and self.ai.can_afford(UnitTypeId.FUSIONCORE)
        ):
            self.ai.register_behavior(
                BuildStructure(
                    self.ai.start_location,
                    UnitTypeId.FUSIONCORE,
                    to_count=1,
                )
            )

    def _macro(self) -> None:
        # Emergency Proxy-Rush Hold (e.g. VoidReaver 3-Rax Proxy Marine + Bunker):
        # Drop 1 defensive Bunker at main ramp + 2nd Barracks, pause greedy expansions/upgrades!
        proxy_hold = self._early_proxy_emergency()
        if proxy_hold:
            own_structs = self.ai.mediator.get_own_structures_dict
            has_rax = any(r.is_ready for r in own_structs[UnitTypeId.BARRACKS])
            bunkers_total = len(own_structs[UnitTypeId.BUNKER]) + int(
                self.ai.already_pending(UnitTypeId.BUNKER)
            )
            if has_rax and bunkers_total < 1 and self.ai.can_afford(UnitTypeId.BUNKER):
                bunker_spot = Point2(
                    cy_towards(
                        self.ai.main_base_ramp.top_center,
                        self.ai.start_location,
                        4.0,
                    )
                )
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.BUNKER,
                        closest_to=bunker_spot,
                        to_count=1,
                        bunker=True,
                    )
                )
            rax_total = len(own_structs[UnitTypeId.BARRACKS]) + int(
                self.ai.already_pending(UnitTypeId.BARRACKS)
            )
            if rax_total < 2 and self.ai.minerals >= 200 and self.ai.can_afford(UnitTypeId.BARRACKS):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.BARRACKS,
                        to_count=2,
                    )
                )
            self._generic_macro_plan(
                self.army_comp,
                self.ai.start_location,
                [],
                add_hellions=False,
                add_upgrades=False,
                can_expand=False,
                production_controller_enabled=False,
                upgrade_to_pfs=False,
                max_workers=22,
                num_gas_buildings=1,
            )
            return

        # Detect early main-base raid (e.g. Phobos 2-Reaper at 2:45-4:00) -> keep Barracks pumping
        # Marines instead of sinking minerals into extra buildings while <4 combat units defend!
        main_raid_early = (
            self.ai.time < 270.0
            and self.ai.supply_army < 10
            and any(
                not e.is_memory
                and e.type_id not in WORKER_TYPES
                and cy_distance_to_squared(e.position, self.ai.start_location) <= 324.0
                for e in self.ai.enemy_units
            )
        )
        # Pause proactive extra Barracks/Factories briefly when ready for CC3 (~4:45-5:30)
        # so 3rd CommandCenter lands reliably instead of being starved by 5-Rax/3-Fac spam!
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

        # Ensure 1st Starport starts immediately when Factory completes (~3:03-3:10)!
        # Reserve 150m/100g BEFORE _train_priority_tech_units() so Siege Tanks can't starve Starport #1
        # for 90 seconds (fixes PvT g03/g06 Starport @ 4:30 instead of 3:08!).
        saving_for_starport1 = False
        if not main_raid_early and not saving_for_cc3:
            own_s_sp = self.ai.mediator.get_own_structures_dict
            has_ready_fac = any(f.is_ready for f in own_s_sp[UnitTypeId.FACTORY])
            total_sp = len(own_s_sp[UnitTypeId.STARPORT]) + int(
                self.ai.already_pending(UnitTypeId.STARPORT)
            )
            if has_ready_fac and total_sp < 1:
                if self.ai.can_afford(UnitTypeId.STARPORT):
                    self.ai.register_behavior(
                        BuildStructure(
                            self.ai.start_location,
                            UnitTypeId.STARPORT,
                            to_count=1,
                        )
                    )
                else:
                    saving_for_starport1 = True

        self._add_starport_techlabs()
        self._add_factory_techlabs()
        self._add_barracks_addons()
        self._manage_maru_tower_defense()
        hold_freeflow = (
            True
            if saving_for_starport1
            else self._train_priority_tech_units()
        )
        # Proactive Heavy-Air Counter Infrastructure (2-3 Reactored Starports vs Mass BCs/Carriers/Tempests/Mutas!)
        if not main_raid_early and len(self.ai.townhalls) >= 2 and self._enemy_heavy_air():
            own_s = self.ai.mediator.get_own_structures_dict
            true_heavy_air = sum(
                1 for u in self.ai.enemy_units if u.type_id in TRUE_HEAVY_AIR_ENEMIES
            )
            target_sp = 3 if (true_heavy_air >= 4 or len(self.ai.townhalls) >= 3) else 2
            total_sp = len(own_s[UnitTypeId.STARPORT]) + int(
                self.ai.already_pending(UnitTypeId.STARPORT)
            )
            if total_sp < target_sp and self.ai.can_afford(UnitTypeId.STARPORT):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.STARPORT,
                        to_count=total_sp + 1,
                    )
                )

        # Proactive TvT Bio+Tank+Viking infrastructure on 2+ bases (prevents 3-Rax vs 8-Rax macro losses!)
        if (
            not main_raid_early
            and not saving_for_cc3
            and self.ai.enemy_race == Race.Terran
            and len(self.ai.townhalls) >= 2
        ):
            own_s = self.ai.mediator.get_own_structures_dict
            total_rax = len(own_s[UnitTypeId.BARRACKS]) + int(
                self.ai.already_pending(UnitTypeId.BARRACKS)
            )
            target_rax = 7 if len(self.ai.townhalls) >= 4 else (5 if len(self.ai.townhalls) >= 3 else 3)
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
            total_sp = len(own_s[UnitTypeId.STARPORT]) + int(
                self.ai.already_pending(UnitTypeId.STARPORT)
            )
            if (
                len(self.ai.townhalls) >= 3
                and total_sp < 2
                and self.ai.can_afford(UnitTypeId.STARPORT)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.STARPORT,
                        to_count=2,
                    )
                )

        # Proactive TvZ Bio+Tank infrastructure on 2+ bases:
        # Build Barracks #2 & #3 EARLY (>=2:45, >=150m) BEFORE ProductionController wastes
        # minerals on 2-3 Factories & 2 Starports while stuck on 1 Barracks until 6:00!
        if (
            not main_raid_early
            and not saving_for_cc3
            and self.ai.enemy_race == Race.Zerg
            and len(self.ai.townhalls) >= 2
        ):
            own_s = self.ai.mediator.get_own_structures_dict
            total_rax = len(own_s[UnitTypeId.BARRACKS]) + int(
                self.ai.already_pending(UnitTypeId.BARRACKS)
            )
            target_rax = 5 if len(self.ai.townhalls) >= 3 else 3
            if (
                total_rax < target_rax
                and self.ai.time >= 165.0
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
            want_fac2_tvz = (
                total_rax >= 3
                and (
                    len(self.ai.townhalls) >= 3
                    or (
                        self.ai.time >= 330.0
                        and (
                            any(
                                s.type_id in {UnitTypeId.HYDRALISKDEN, UnitTypeId.ROACHWARREN}
                                for s in self.ai.enemy_structures
                            )
                            or any(
                                u.type_id in {UnitTypeId.HYDRALISK, UnitTypeId.ROACH, UnitTypeId.RAVAGER}
                                for u in self.ai.enemy_units
                            )
                        )
                    )
                )
            )
            if (
                want_fac2_tvz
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

        # Proactive 2nd Factory + 2nd Starport once Lurkers are spotted on 2+ bases
        # so double Tank + double Liberator/Raven production outpaces Zerg Lurker morphs!
        if self._enemy_lurker_tech() and len(self.ai.townhalls) >= 2:
            own_s = self.ai.mediator.get_own_structures_dict
            total_fac = len(own_s[UnitTypeId.FACTORY]) + int(
                self.ai.already_pending(UnitTypeId.FACTORY)
            )
            if total_fac < 2 and self.ai.can_afford(UnitTypeId.FACTORY):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.FACTORY,
                        to_count=2,
                    )
                )
            total_sp = len(own_s[UnitTypeId.STARPORT]) + int(
                self.ai.already_pending(UnitTypeId.STARPORT)
            )
            if (
                total_fac >= 2
                and total_sp < 2
                and len(self.ai.townhalls) >= 3
                and self.ai.can_afford(UnitTypeId.STARPORT)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.STARPORT,
                        to_count=2,
                    )
                )

        # Proactive TvP infrastructure on 2+ bases:
        # - Scale to 3+ Barracks (Marauders/Marines/Ghosts), 2nd Starport (Reactor Vikings+Medivacs),
        #   and Ghost Academy (EMP vs Immortals, Archons, High Templars)!
        if self.ai.enemy_race == Race.Protoss and len(self.ai.townhalls) >= 2:
            own_s = self.ai.mediator.get_own_structures_dict
            total_rax = len(own_s[UnitTypeId.BARRACKS]) + int(
                self.ai.already_pending(UnitTypeId.BARRACKS)
            )
            target_rax = 5 if len(self.ai.townhalls) >= 3 else 3
            if (
                total_rax < target_rax
                and self.ai.time >= 200.0
                and self.ai.can_afford(UnitTypeId.BARRACKS)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.BARRACKS,
                        to_count=total_rax + 1,
                    )
                )
            has_colossus_threat = (
                self.ai.time >= 320.0
                or any(
                    s.type_id == UnitTypeId.ROBOTICSBAY for s in self.ai.enemy_structures
                )
                or any(u.type_id == UnitTypeId.COLOSSUS for u in self.ai.enemy_units)
            )
            total_sp = len(own_s[UnitTypeId.STARPORT]) + int(
                self.ai.already_pending(UnitTypeId.STARPORT)
            )
            if (
                has_colossus_threat
                and total_sp < 2
                and self.ai.can_afford(UnitTypeId.STARPORT)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.STARPORT,
                        to_count=2,
                    )
                )
            want_ghost_acad = (
                self.ai.time >= 315.0
                or any(
                    s.type_id == UnitTypeId.TEMPLARARCHIVE
                    for s in self.ai.enemy_structures
                )
                or any(
                    u.type_id in {UnitTypeId.HIGHTEMPLAR, UnitTypeId.ARCHON}
                    for u in self.ai.enemy_units
                )
                or sum(
                    1 for u in self.ai.enemy_units if u.type_id == UnitTypeId.IMMORTAL
                )
                >= 2
            )
            if (
                want_ghost_acad
                and total_rax >= 2
                and not self.ai.structure_present_or_pending(UnitTypeId.GHOSTACADEMY)
                and self.ai.can_afford(UnitTypeId.GHOSTACADEMY)
            ):
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.GHOSTACADEMY,
                        to_count=1,
                    )
                )

        # Mineral-dump Barracks when mineral-heavy & gas-light on 2+ bases (prevents 1,700m float on 1 Rax!)
        if (
            len(self.ai.townhalls) >= 2
            and self.ai.minerals >= 600
            and self.ai.vespene < 200
            and self.ai.can_afford(UnitTypeId.BARRACKS)
        ):
            total_rax = len(
                self.ai.mediator.get_own_structures_dict[UnitTypeId.BARRACKS]
            ) + int(self.ai.already_pending(UnitTypeId.BARRACKS))
            if total_rax < 5:
                self.ai.register_behavior(
                    BuildStructure(
                        self.ai.start_location,
                        UnitTypeId.BARRACKS,
                        to_count=total_rax + 1,
                    )
                )
        banshees_or_cyclones_present: bool = bool(
            cy_unit_pending(self.ai, UnitTypeId.BANSHEE)
            or self.ai.mediator.get_own_army_dict[UnitTypeId.BANSHEE]
            or self.ai.mediator.get_own_army_dict[UnitTypeId.CYCLONE]
            or self.ai.time >= (150.0 if self.ai.enemy_race == Race.Protoss else 190.0)
        )
        # Keep 2-base production lean before 5:20 (macro_sim: prod/base ~1.04 — our proactive
        # matchup blocks already handle exact 3-Rax 1-1-1 + reactive Lurker/Colossus tech, so
        # gate ProductionController until 3rd base, 5:20, or >=650m bank to prevent 3:48 2nd Starport!)
        has_second_cc = (
            len(self.ai.townhalls)
            + int(self.ai.already_pending(UnitTypeId.COMMANDCENTER))
            >= 2
        )
        own_s_now = self.ai.mediator.get_own_structures_dict
        tvz_rax_ready = (
            self.ai.enemy_race != Race.Zerg
            or self.ai.time >= 300.0
            or (
                len(own_s_now[UnitTypeId.BARRACKS])
                + int(self.ai.already_pending(UnitTypeId.BARRACKS))
                >= 3
            )
        )
        allow_prod_ctrl = (
            has_second_cc
            and tvz_rax_ready
            and (
                len(self.ai.townhalls) >= 3
                or self.ai.time >= 320.0
                or self.ai.minerals >= 650
            )
        ) or self.ai.minerals >= 750
        self._generic_macro_plan(
            self.army_comp,
            self.ai.start_location,
            self.upgrade_list,
            add_hellions=self._enemy_ling_bane_rush(),
            can_expand=banshees_or_cyclones_present,
            production_controller_enabled=allow_prod_ctrl,
            upgrade_to_pfs=True,
            max_workers=70,
            add_production_at_bank=(550, 550),
            hold_freeflow=hold_freeflow,
        )

    def _add_barracks_addons(self) -> None:
        # Don't sink minerals/gas into Barracks addons before CC2 is started!
        if len(self.ai.townhalls) < 2 and self.ai.time < 270.0:
            return
        own_structs = self.ai.mediator.get_own_structures_dict
        rax_list = own_structs[UnitTypeId.BARRACKS]
        # Don't lock ALL our Barracks into addons simultaneously early (<10 army supply) so at least
        # 1 Barracks keeps pumping Marines non-stop from 2:25->3:15 (prevents 4-Marine @ 3:00 vs Rush!)
        if self.ai.time < 225.0 and self.ai.supply_army < 10:
            if len(rax_list) <= 1 and len(self.ai.mediator.get_own_army_dict[UnitTypeId.MARINE]) < 3:
                return
            rax_building_addon = sum(
                1
                for r in rax_list
                if r.orders
                and r.orders[0].ability.id
                in {AbilityId.BUILD_TECHLAB_BARRACKS, AbilityId.BUILD_REACTOR_BARRACKS}
            )
            if rax_building_addon >= 1:
                return
        n_rax_tl = sum(1 for r in rax_list if r.has_techlab)
        # Scale up to multiple Tech Lab Barracks vs Protoss or armored Zerg (Ultralisks/Roaches)
        heavy_armored_enemy = (
            self.ai.enemy_race == Race.Protoss
            or (self.ai.enemy_race == Race.Zerg and self.ai.time >= 540.0)
            or any(
                u.type_id
                in {
                    UnitTypeId.ROACH,
                    UnitTypeId.RAVAGER,
                    UnitTypeId.ULTRALISK,
                    UnitTypeId.THOR,
                    UnitTypeId.THORAP,
                }
                for u in self.ai.enemy_units
            )
            or any(
                s.type_id in {UnitTypeId.ULTRALISKCAVERN, UnitTypeId.HIVE}
                for s in self.ai.enemy_structures
            )
        )
        if self.ai.enemy_race == Race.Protoss:
            # In TvP, put Tech Labs on Barracks #1 AND #2 so Rax #2 pumps Marauders/Ghosts
            # immediately while Rax #1 researches Stim/Shields/Shells!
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
                    return
                if n_rax_tl >= desired_rax_tl and self.ai.can_afford(
                    UnitTypeId.BARRACKSREACTOR
                ):
                    rax.build(UnitTypeId.BARRACKSREACTOR)
                    self._addon_cooldown[rax.tag] = self.ai.time
                    return

    def _add_factory_techlabs(self) -> None:
        if self._enemy_ling_bane_rush():
            return
        if not self.ai.can_afford(UnitTypeId.FACTORYTECHLAB):
            return
        factories = self.ai.mediator.get_own_structures_dict[UnitTypeId.FACTORY]
        for factory in factories:
            if (
                factory.is_ready
                and factory.is_idle
                and not factory.has_add_on
                and self._is_addon_safe(factory)
            ):
                factory.build(UnitTypeId.FACTORYTECHLAB)
                self._addon_cooldown[factory.tag] = self.ai.time
                return

    def _add_starport_techlabs(self) -> None:
        # In TvP: put REACTOR on Starport #1 & #2 for instant 2x Medivacs + 2x Vikings vs Colossi
        # (only build Tech Lab in TvP if Dark Shrine / Dark Templar is spotted).
        # In TvZ & TvT: 1st Starport gets Tech Lab (Banshee + Raven), 2nd+ gets Reactor!
        own_structs = self.ai.mediator.get_own_structures_dict
        starports = own_structs[UnitTypeId.STARPORT]
        has_sp_tl = any(sp.has_techlab for sp in starports) or bool(
            own_structs[UnitTypeId.STARPORTTECHLAB]
        )
        dt_threat = self.ai.enemy_race == Race.Protoss and (
            any(s.type_id == UnitTypeId.DARKSHRINE for s in self.ai.enemy_structures)
            or any(u.type_id == UnitTypeId.DARKTEMPLAR for u in self.ai.enemy_units)
        )
        want_sp_tl = (not has_sp_tl) and (
            self.ai.enemy_race != Race.Protoss or dt_threat
        )
        for starport in starports:
            if (
                starport.is_ready
                and starport.is_idle
                and not starport.has_add_on
                and self._is_addon_safe(starport)
            ):
                if want_sp_tl and self.ai.can_afford(UnitTypeId.STARPORTTECHLAB):
                    starport.build(UnitTypeId.STARPORTTECHLAB)
                    self._addon_cooldown[starport.tag] = self.ai.time
                    return
                if not want_sp_tl and self.ai.can_afford(UnitTypeId.STARPORTREACTOR):
                    starport.build(UnitTypeId.STARPORTREACTOR)
                    self._addon_cooldown[starport.tag] = self.ai.time
                    return
                return

    def _micro_ravens(self, ravens: Units, army_target: Point2) -> None:
        micro_ravens(self.ai, ravens, army_target, self._raven_cast_cd)

    def _harass_target(self, banshees: Units) -> Point2:
        candidates: list[Point2] = self._mineral_line_candidates()
        undetected: list[Point2] = [
            c for c in candidates if not self.ai.mediator.get_is_detected(unit=c)
        ]
        if not undetected:
            return self.attack_target

        self._harass_index %= len(undetected)
        target: Point2 = undetected[self._harass_index]

        # arrived and nothing left to shoot here, try the next base or hunt remaining targets
        if banshees:
            closest: Unit = cy_closest_to(target, banshees)
            if cy_distance_to_squared(closest.position, target) < 49.0:
                near_ground: list[Unit] = [
                    u
                    for u in self.ai.mediator.get_units_in_range(
                        start_points=[target],
                        distances=12.0,
                        query_tree=UnitTreeQueryType.EnemyGround,
                    )[0]
                    if not u.is_memory
                ]
                near_workers: list[Unit] = [
                    u for u in near_ground if u.type_id in WORKER_TYPES
                ]
                if not near_workers:
                    if len(undetected) > 1:
                        self._harass_index = (self._harass_index + 1) % len(undetected)
                        target = undetected[self._harass_index]
                    elif not near_ground:
                        # Only 1 undetected base and it's completely cleared -> hunt remaining targets
                        return self.attack_target

        return target

    def _mineral_line_candidates(self) -> list[Point2]:
        enemy_main: Point2 = self.ai.enemy_start_locations[0]
        bases: list[Point2] = [
            th.position
            for th in self.ai.enemy_structures
            if th.type_id in TOWNHALL_TYPES
        ]
        if not bases:
            bases = [enemy_main, self.ai.mediator.get_enemy_nat]
            # Also include remaining enemy ground structures or nearest expansions
            extra_structs = [
                s.position for s in self.ai.enemy_structures if not s.is_flying
            ]
            for pos in extra_structs:
                if not any(cy_distance_to_squared(pos, b) < 64.0 for b in bases):
                    bases.append(pos)
            if not extra_structs:
                for exp in sorted(
                    self.ai.expansion_locations_list,
                    key=lambda p: cy_distance_to_squared(p, enemy_main),
                )[:5]:
                    if not any(cy_distance_to_squared(exp, b) < 64.0 for b in bases):
                        bases.append(exp)
        bases.sort(key=lambda b: cy_distance_to_squared(b, enemy_main))

        candidates: list[Point2] = []
        for base in bases:
            minerals: list[Unit] = [
                mf
                for mf in self.ai.mineral_field
                if cy_distance_to_squared(mf.position, base) < 100.0
            ]
            candidates.append(Point2(cy_center(minerals)) if minerals else base)
        return candidates
