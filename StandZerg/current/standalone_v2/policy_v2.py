"""
standalone_v2/policy_v2.py
Interpretable Weight-Space Programming (iWSP) Policy v2 for StandaloneV2Bot.

Extends the interpretable weight-space policy (<= 256 explicit parameters, pure
Python + NumPy, zero black-box weights) with four strategic SC2 layers:
  1. Unit-vs-unit combat math (Rust sc2_helper combat sim + armor/Stim/Medivac DPS + upgrades)
  2. Upgrade/tech structure denial (Barracks Tech Lab, E-Bay, Forge, Spire, Cyber Core)
     & in-progress expansion denial (forcing cancels on enemy natural/3rd)
  3. Reactive enemy-composition blending & mid-game anti-air pivoting (never pumping
     ground-only units into enemy air armies)
  4. Expand-behind-pressure macro & upgrade timing gates
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np


class IWSPPolicyV2:
    def __init__(self) -> None:
        # ---------------------------------------------------------------------
        # 1. BUILD SELECTION WEIGHTS (Map + Matchup + Opponent History -> Score)
        # Context features (10) — synced with helpers_v2.py centered map features:
        #   [0] ground_dist_centered     (clip((ground_dist - 140) / 60, -1, 1))
        #   [1] air_shortcut_adv         (1.0 - air_dist/ground_dist; higher = strong air shortcut)
        #   [2] main_ramp_choke_norm     (narrow ramp = 0.0, wide/open = 1.0)
        #   [3] nat_distance_norm        (main-to-natural dist / 45.0)
        #   [4] opp_is_terran            (1.0 if enemy is Terran else 0.0)
        #   [5] opp_is_protoss           (1.0 if enemy is Protoss else 0.0)
        #   [6] opp_is_zerg              (1.0 if enemy is Zerg else 0.0)
        #   [7] opp_past_short_game_rate (frac of prior games vs opp ending < 300s)
        #   [8] opp_past_macro_rate      (frac of prior games vs opp lasting > 540s)
        #   [9] opp_overall_loss_rate    (empirical loss rate vs opp; 0.5 prior)
        # ---------------------------------------------------------------------
        self.build_archetype_weights: Dict[str, np.ndarray] = {
            "worker_or_ling_rush": np.array(
                [-0.95, -0.20, 0.55, 0.25, -0.35, 0.15, -0.25, -0.50, 0.85, 0.10],
                dtype=np.float32,
            ),
            "proxy_allin": np.array(
                [-0.35, -0.10, 0.20, 0.50, 0.10, 0.20, 0.05, -0.30, 0.70, 0.15],
                dtype=np.float32,
            ),
            "air_timing": np.array(
                [0.45, 1.20, -0.25, 0.10, 0.30, 0.25, 0.35, 0.25, 0.30, 0.20],
                dtype=np.float32,
            ),
            "macro_tech": np.array(
                [0.65, -0.05, -0.20, -0.15, 0.15, 0.15, 0.05, -1.00, 0.45, 0.05],
                dtype=np.float32,
            ),
        }
        self.build_archetype_bias: Dict[str, float] = {
            "worker_or_ling_rush": -0.15,
            "proxy_allin": 0.15,
            "air_timing": 0.30,
            "macro_tech": 0.05,
        }

        # Per-(race, build) matchup residuals: [vs_Terran, vs_Protoss, vs_Zerg]
        self.build_matchup_bonus: Dict[str, np.ndarray] = {
            # Protoss (really) — MacroProtoss leads Game 1 across all matchups (~2.50-2.60),
            # while top cheeses sit ~0.25-0.35 behind (~2.25-2.35) so a single loss immediately
            # triggers adaptive rotation via opponent history/UCB (GlaiveAdeptAllIn / ProxyDoubleOracle /
            # ProxyDarkShrine vs Zerg; ProxyRoboImmortal / ProxyDoubleOracle / OneBaseTempest vs
            # Terran & Protoss; ProbeRush on short maps vs greedy macro opponents!).
            "Protoss:MacroProtoss": np.array([2.25, 2.20, 2.25], dtype=np.float32),
            "Protoss:GlaiveAdeptAllIn": np.array([0.85, 0.70, 1.32], dtype=np.float32),
            "Protoss:ProxyRoboImmortal": np.array([1.22, 1.20, 0.75], dtype=np.float32),
            "Protoss:ProxyDoubleOracle": np.array([1.15, 0.85, 1.15], dtype=np.float32),
            "Protoss:ProbeRush": np.array([0.90, 1.00, 0.85], dtype=np.float32),
            "Protoss:ProbeRushFast": np.array([0.55, 0.65, 0.45], dtype=np.float32),
            "Protoss:ProxyZealot": np.array([0.35, 0.45, 0.75], dtype=np.float32),
            "Protoss:ProxyZealotInMain": np.array([0.15, 0.35, 0.05], dtype=np.float32),
            "Protoss:ProxyZealotWithProbes": np.array([0.25, 0.30, 0.30], dtype=np.float32),
            "Protoss:ProxyNexus": np.array([-0.15, -0.10, -0.15], dtype=np.float32),
            "Protoss:ProxyDarkShrine": np.array([0.95, 0.80, 1.10], dtype=np.float32),
            "Protoss:ProxyVoids": np.array([0.90, 0.95, 0.90], dtype=np.float32),
            "Protoss:OneBaseTempest": np.array([1.05, 1.15, 0.55], dtype=np.float32),
            "Protoss:Carriers": np.array([0.25, -0.15, -0.45], dtype=np.float32),
            "Protoss:NaturalTakeover": np.array([-0.10, -0.10, 0.05], dtype=np.float32),
            "Protoss:MightBeAWorkerRush": np.array([0.00, 0.05, 0.00], dtype=np.float32),
            # Terran (why)
            "Terran:WorkerRush": np.array([-0.10, 0.00, -0.15], dtype=np.float32),
            "Terran:WorkerRushFast": np.array([-0.05, 0.05, -0.10], dtype=np.float32),
            "Terran:MightBeAWorkerRush": np.array([0.00, 0.00, -0.05], dtype=np.float32),
            "Terran:BunkerRush": np.array([0.45, 0.25, 0.50], dtype=np.float32),
            "Terran:ProxyMarine": np.array([0.20, 0.15, 0.20], dtype=np.float32),
            "Terran:ProxyMarauder": np.array([0.15, 0.55, -0.15], dtype=np.float32),
            "Terran:ProxyReaperWithPf": np.array([0.45, 0.20, 0.20], dtype=np.float32),
            "Terran:Reapers": np.array([0.55, 0.10, 0.25], dtype=np.float32),
            "Terran:MassMine": np.array([0.10, 0.25, 0.20], dtype=np.float32),
            "Terran:CloakBanshee": np.array([0.70, 0.85, 0.65], dtype=np.float32),
            "Terran:BattleCruiserRush": np.array([0.35, 0.30, 0.35], dtype=np.float32),
            "Terran:ThorDrop": np.array([0.15, 0.15, 0.10], dtype=np.float32),
            "Terran:Turtle": np.array([0.05, 0.00, 0.10], dtype=np.float32),
            # Zerg (what) — MacroLingHydra leads macro/long maps; BanelingBust, RavagerRush,
            # and TwelvePool rotate in on short maps and automatically via UCB after losses!
            "Zerg:DroneRush": np.array([-0.10, -0.05, -0.10], dtype=np.float32),
            "Zerg:DroneRushFast": np.array([-0.05, 0.00, -0.05], dtype=np.float32),
            "Zerg:DroneRushVariation": np.array([-0.05, -0.05, 0.00], dtype=np.float32),
            "Zerg:LingDroneRush": np.array([0.05, 0.15, 0.10], dtype=np.float32),
            "Zerg:TwelvePool": np.array([0.95, 1.25, 1.35], dtype=np.float32),
            "Zerg:ProxyHatch": np.array([0.15, 0.25, 0.05], dtype=np.float32),
            "Zerg:ProxyHatchVariation": np.array([0.10, 0.20, 0.05], dtype=np.float32),
            "Zerg:BanelingBust": np.array([1.08, 1.05, 0.55], dtype=np.float32),
            "Zerg:RavagerRush": np.array([1.02, 0.92, 1.08], dtype=np.float32),
            "Zerg:BroRush": np.array([0.20, 0.45, 0.25], dtype=np.float32),
            "Zerg:OneBaseMuta": np.array([-0.25, -0.45, -0.25], dtype=np.float32),
            "Zerg:MacroLingHydra": np.array([2.05, 2.05, 2.15], dtype=np.float32),
            "Zerg:SwarmHosts": np.array([-0.55, -0.50, -0.55], dtype=np.float32),
            "Zerg:Ultras": np.array([-0.95, -0.95, -0.95], dtype=np.float32),
        }

        # Opponent history blending: [centered_laplace_winrate, ucb_explore_bonus, recent_loss_penalty]
        self.history_weights = np.array([1.25, 0.40, -0.55], dtype=np.float32)

        self.build_to_archetype: Dict[str, str] = {
            "Protoss:MacroProtoss": "macro_tech",
            "Protoss:GlaiveAdeptAllIn": "proxy_allin",
            "Protoss:ProxyRoboImmortal": "proxy_allin",
            "Protoss:ProxyDoubleOracle": "air_timing",
            "Protoss:ProbeRush": "worker_or_ling_rush",
            "Protoss:ProbeRushFast": "worker_or_ling_rush",
            "Protoss:ProxyZealot": "proxy_allin",
            "Protoss:ProxyZealotInMain": "proxy_allin",
            "Protoss:ProxyZealotWithProbes": "proxy_allin",
            "Protoss:ProxyNexus": "proxy_allin",
            "Protoss:MightBeAWorkerRush": "proxy_allin",
            # Warp Prism DT drop + OneBaseTempest transition behaves as an air/cloak timing
            "Protoss:ProxyDarkShrine": "air_timing",
            "Protoss:ProxyVoids": "air_timing",
            "Protoss:OneBaseTempest": "air_timing",
            "Protoss:Carriers": "macro_tech",
            "Protoss:NaturalTakeover": "macro_tech",
            "Terran:WorkerRush": "worker_or_ling_rush",
            "Terran:WorkerRushFast": "worker_or_ling_rush",
            "Terran:MightBeAWorkerRush": "worker_or_ling_rush",
            "Terran:BunkerRush": "proxy_allin",
            "Terran:ProxyMarine": "proxy_allin",
            "Terran:ProxyMarauder": "proxy_allin",
            "Terran:ProxyReaperWithPf": "proxy_allin",
            "Terran:Reapers": "proxy_allin",
            "Terran:MassMine": "proxy_allin",
            "Terran:CloakBanshee": "air_timing",
            "Terran:BattleCruiserRush": "air_timing",
            "Terran:ThorDrop": "air_timing",
            "Terran:Turtle": "macro_tech",
            "Zerg:DroneRush": "worker_or_ling_rush",
            "Zerg:DroneRushFast": "worker_or_ling_rush",
            "Zerg:DroneRushVariation": "worker_or_ling_rush",
            "Zerg:LingDroneRush": "worker_or_ling_rush",
            "Zerg:TwelvePool": "worker_or_ling_rush",
            "Zerg:ProxyHatch": "proxy_allin",
            "Zerg:ProxyHatchVariation": "proxy_allin",
            "Zerg:BanelingBust": "proxy_allin",
            "Zerg:RavagerRush": "proxy_allin",
            "Zerg:BroRush": "proxy_allin",
            "Zerg:OneBaseMuta": "air_timing",
            "Zerg:MacroLingHydra": "macro_tech",
            "Zerg:SwarmHosts": "macro_tech",
            "Zerg:Ultras": "macro_tech",
        }

        # ---------------------------------------------------------------------
        # 2. TACTICAL COMMITMENT & HYSTERESIS GATE (Live Combat + Combat Sim -> Score)
        # Features (10):
        #   [0] effective_dps_ratio_log  (armor/Stim/Medivac-adjusted log DPS ratio)
        #   [1] effective_hp_ratio_log   (log((ally_hp + battery_sustain) / (enemy_hp + medivac_sustain)))
        #   [2] enemy_workers_exposed    (nearby enemy workers / 16.0, capped 1.5)
        #   [3] ally_low_hp_frac         (fraction of ally squad below 35% HP+shields)
        #   [4] army_supply_diff_norm    (clip((ally_supply - enemy_combat_supply) / 20, -1.5, 1.5))
        #   [5] range_advantage_norm     (clip((ally_avg_range - enemy_avg_range) / 5, -1, 1))
        #   [6] is_cloaked_safe_frac     (fraction of ally squad cloaked & undetected)
        #   [7] game_time_norm           (min(time_seconds / 480.0, 1.5))
        #   [8] combat_sim_advantage     (Rust sc2_helper EngagementResult mapped to [-1.0, +1.0])
        #   [9] upgrade_advantage_norm   (clip((my_upgrades - enemy_upgrades) / 3.0, -1.0, 1.0))
        # Domain hypothesis: Combining Rust combat-sim win probability and upgrade
        # power-spike advantage with armor/Stim/Medivac-adjusted DPS keeps air units
        # (Mutas vs stimmed Marines, Void Rays vs Cyclones) kiting when out-traded
        # while committing decisively during pre-Stim or +1/+1 timing windows.
        # ---------------------------------------------------------------------
        self.engage_weights = np.array(
            [1.35, 1.05, 0.40, -1.55, 0.45, 0.45, 1.60, -0.05, 1.15, 0.55],
            dtype=np.float32,
        )
        self.engage_enter_threshold: float = 0.06
        self.engage_exit_threshold: float = -0.22

        # ---------------------------------------------------------------------
        # 3. CONTEXT-AWARE FOCUS-FIRE + UPGRADE/EXPANSION DENIAL TARGET SCORER
        # Features (10):
        #   [0] is_worker                (1.0 if worker)
        #   [1] is_static_def            (1.0 if armed static defense structure)
        #   [2] missing_hp_frac          (1.0 - hp_fraction; finish hurt targets)
        #   [3] inverse_dist             (min(1.0 / max(distance, 0.5), 2.0))
        #   [4] is_detector              (1.0 if detector unit/structure)
        #   [5] can_attack_attacker      (1.0 if target can shoot back at this attacker)
        #   [6] overkill_waste           (excess alpha damage wasted, [0, 1])
        #   [7] is_current_target        (1.0 if attacker is already targeting this unit)
        #   [8] is_key_tech_or_upgrade   (1.0 if Tech Lab, E-Bay, Forge, Cyber, Spire, Dark Shrine, powering Pylon)
        #   [9] is_expanding_townhall    (1.0 if enemy Nexus/CC/Hatchery under construction)
        # Domain hypothesis: Active combat threats still take top priority during fights,
        # but when harassing or breaking into a base, sniping a Barracks Tech Lab
        # (canceling Stim/Combat Shield) or forcing a 400m expansion cancel yields
        # huge strategic leverage over hitting random depots/buildings.
        # ---------------------------------------------------------------------
        self.target_weights = np.array(
            [0.65, 1.15, 1.45, 0.55, 1.15, 2.35, -0.85, 0.50, 0.90, 0.95],
            dtype=np.float32,
        )
        # Extra priority when an enemy tech/upgrade building is visibly active (researching!)
        self.active_research_bonus: float = 0.50
        # Extra detector focus bonus when the attacker relies on cloak
        self.cloaked_detector_bonus: float = 1.60

        # ---------------------------------------------------------------------
        # 4. HARASS RETREAT & MACRO PIVOT THRESHOLDS
        # Retreat HP features (4): [bias=1.0, local_threat_ratio, has_heal_or_shield, is_air_harasser]
        # Domain hypothesis: Void Rays near Shield Batteries & Mutas/Banshees under
        # anti-air fire peel back at ~62-70% shields/HP to preserve permanent hull HP.
        # ---------------------------------------------------------------------
        self.retreat_hp_weights = np.array([0.22, 0.18, 0.14, 0.10], dtype=np.float32)

        # Aggression pivot supply multiplier features (3):
        # [bias=1.0, enemy_has_expanded (0/1), game_time_norm]
        self.aggression_pivot_weights = np.array([1.00, -0.10, -0.05], dtype=np.float32)

        # ---------------------------------------------------------------------
        # 5. REACTIVE ENEMY-COMPOSITION & ANTI-AIR / EXPAND-BEHIND-PRESSURE LAYER
        # Anti-air blend features (4):
        #   [enemy_air_supply_frac, enemy_air_tech_spotted, game_time_norm, bias=1.0]
        # Maps via linear score clipped to [0.0, 0.80] = target fraction of our
        # SpawnController production dedicated to anti-air units.
        # ---------------------------------------------------------------------
        self.aa_blend_weights = np.array([0.95, 0.35, 0.05, -0.05], dtype=np.float32)

        # Minimum scouted enemy combat-air supply (e.g. 2 Void Rays = 8, 2 Banshees = 6,
        # 3 Mutas = 6) before pivoting a pure ground-only opening to an anti-air opening.
        self.pivot_to_aa_air_supply: float = 4.0

        # Trigger score for building 1 static anti-air/detection structure per base
        # (Missile Turret / Spore Crawler / Photon Cannon) when enemy air or cloak spotted.
        self.static_aa_trigger: float = 0.30

        # Expand-behind-pressure gate features (4):
        #   [minerals_over_350_norm, army_supply_advantage_norm, time_after_180s_norm, bias=1.0]
        # Domain hypothesis: After ~3:00, if we are banking minerals (>350-400m),
        # take a Natural (and 3rd past 6:30) behind our pressure without letting
        # global supply lag trap 1-base openings into permanent 1-base economy.
        self.expand_behind_weights = np.array([1.20, 0.30, 0.65, -0.60], dtype=np.float32)

    def _get_archetype(self, my_race: str, build_name: str) -> str:
        scoped = f"{my_race}:{build_name}"
        if scoped in self.build_to_archetype:
            return self.build_to_archetype[scoped]
        for key, arch in self.build_to_archetype.items():
            if key.endswith(f":{build_name}"):
                return arch
        return "proxy_allin"

    def score_builds(
        self,
        candidate_builds: List[str],
        context_features: np.ndarray,
        my_race: str = "",
        build_history: Optional[Dict[str, Tuple[int, int, bool]]] = None,
    ) -> Dict[str, float]:
        feats = np.asarray(context_features, dtype=np.float32)
        if feats.size < 10:
            padded = np.zeros(10, dtype=np.float32)
            padded[: feats.size] = feats
            feats = padded

        opp_race_vec = feats[4:7]
        if float(np.sum(opp_race_vec)) <= 0.0:
            # Against Race.Random (feats[4:7] == [0, 0, 0]), use uniform 1/3 prior
            # across [Terran, Protoss, Zerg] instead of zeroing out matchup bonuses!
            opp_race_vec = np.array(
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32
            )
        total_games = 0
        if build_history:
            total_games = sum(w + l for (w, l, _) in build_history.values())

        scores: Dict[str, float] = {}
        for build in candidate_builds:
            arch = self._get_archetype(my_race, build)
            w = self.build_archetype_weights[arch]
            b = self.build_archetype_bias[arch]
            score = float(np.dot(w, feats) + b)

            scoped = f"{my_race}:{build}"
            matchup_vec = self.build_matchup_bonus.get(scoped)
            if matchup_vec is not None:
                score += float(np.dot(matchup_vec, opp_race_vec))

            if build_history and total_games > 0:
                wins, losses, last_lost = build_history.get(build, (0, 0, False))
                games = wins + losses
                centered_wr = ((wins + 1.0) / (games + 2.0)) - 0.5
                ucb = float(np.sqrt(np.log(total_games + 2.0) / (games + 1.0)))
                hist_feats = np.array(
                    [centered_wr, ucb, 1.0 if last_lost else 0.0],
                    dtype=np.float32,
                )
                score += float(np.dot(self.history_weights, hist_feats))

            scores[build] = score
        return scores

    def compute_engage_score(
        self,
        ally_dps: float,
        enemy_dps: float,
        ally_hp: float,
        enemy_hp: float,
        enemy_workers_near: int,
        ally_low_hp_frac: float,
        supply_diff: float,
        time_seconds: float,
        range_advantage: float = 0.0,
        cloaked_safe_frac: float = 0.0,
        combat_sim_advantage: float = 0.0,
        upgrade_advantage: float = 0.0,
    ) -> float:
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9 = self.engage_weights.tolist()
        f0 = math.log((ally_dps + 1.0) / (enemy_dps + 1.0))
        f1 = math.log((ally_hp + 1.0) / (enemy_hp + 1.0))
        f2 = enemy_workers_near / 16.0
        if f2 > 1.5:
            f2 = 1.5
        f3 = 0.0 if ally_low_hp_frac < 0.0 else (1.0 if ally_low_hp_frac > 1.0 else ally_low_hp_frac)
        f4 = supply_diff / 20.0
        if f4 < -1.5:
            f4 = -1.5
        elif f4 > 1.5:
            f4 = 1.5
        f5 = range_advantage / 5.0
        if f5 < -1.0:
            f5 = -1.0
        elif f5 > 1.0:
            f5 = 1.0
        f6 = 0.0 if cloaked_safe_frac < 0.0 else (1.0 if cloaked_safe_frac > 1.0 else cloaked_safe_frac)
        f7 = time_seconds / 480.0
        if f7 > 1.5:
            f7 = 1.5
        f8 = -1.0 if combat_sim_advantage < -1.0 else (1.0 if combat_sim_advantage > 1.0 else combat_sim_advantage)
        f9 = upgrade_advantage / 3.0
        if f9 < -1.0:
            f9 = -1.0
        elif f9 > 1.0:
            f9 = 1.0
        return (
            w0 * f0
            + w1 * f1
            + w2 * f2
            + w3 * f3
            + w4 * f4
            + w5 * f5
            + w6 * f6
            + w7 * f7
            + w8 * f8
            + w9 * f9
        )

    def should_engage(
        self,
        ally_dps: float,
        enemy_dps: float,
        ally_hp: float,
        enemy_hp: float,
        enemy_workers_near: int,
        ally_low_hp_frac: float,
        supply_diff: float,
        time_seconds: float,
        range_advantage: float = 0.0,
        cloaked_safe_frac: float = 0.0,
        currently_engaging: bool = False,
        combat_sim_advantage: float = 0.0,
        upgrade_advantage: float = 0.0,
    ) -> bool:
        score = self.compute_engage_score(
            ally_dps=ally_dps,
            enemy_dps=enemy_dps,
            ally_hp=ally_hp,
            enemy_hp=enemy_hp,
            enemy_workers_near=enemy_workers_near,
            ally_low_hp_frac=ally_low_hp_frac,
            supply_diff=supply_diff,
            time_seconds=time_seconds,
            range_advantage=range_advantage,
            cloaked_safe_frac=cloaked_safe_frac,
            combat_sim_advantage=combat_sim_advantage,
            upgrade_advantage=upgrade_advantage,
        )
        threshold = (
            self.engage_exit_threshold
            if currently_engaging
            else self.engage_enter_threshold
        )
        return score > threshold

    def score_target(
        self,
        is_worker: bool,
        is_static_def: bool,
        hp_fraction: float,
        distance: float,
        is_detector: bool,
        can_attack_attacker: bool = False,
        overkill_waste: float = 0.0,
        is_current_target: bool = False,
        attacker_cloaked_safe: bool = False,
        is_key_tech_or_upgrade: bool = False,
        is_actively_researching: bool = False,
        is_expanding_townhall: bool = False,
    ) -> float:
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9 = self.target_weights.tolist()
        hp_clamped = 0.0 if hp_fraction < 0.0 else (1.0 if hp_fraction > 1.0 else hp_fraction)
        inv_dist = 1.0 / (distance if distance > 0.5 else 0.5)
        if inv_dist > 2.0:
            inv_dist = 2.0
        ok_clamped = 0.0 if overkill_waste < 0.0 else (1.0 if overkill_waste > 1.0 else overkill_waste)

        score = w2 * (1.0 - hp_clamped) + w3 * inv_dist + w6 * ok_clamped
        if is_worker:
            score += w0
        if is_static_def:
            score += w1
        if is_detector:
            score += w4
            if attacker_cloaked_safe:
                score += self.cloaked_detector_bonus
        if can_attack_attacker:
            score += w5
        if is_current_target:
            score += w7
        if is_key_tech_or_upgrade:
            score += w8
            if is_actively_researching:
                score += self.active_research_bonus
        if is_expanding_townhall:
            score += w9
        return score

    def compute_retreat_hp_threshold(
        self,
        local_threat_ratio: float,
        has_heal_or_shield: bool,
        is_air_harasser: bool,
    ) -> float:
        w0, w1, w2, w3 = self.retreat_hp_weights.tolist()
        tr = 0.0 if local_threat_ratio < 0.0 else (1.5 if local_threat_ratio > 1.5 else local_threat_ratio)
        raw = w0 + w1 * tr
        if has_heal_or_shield:
            raw += w2
        if is_air_harasser:
            raw += w3
        return 0.15 if raw < 0.15 else (0.72 if raw > 0.72 else raw)

    def compute_aggression_supply_scale(
        self,
        enemy_has_expanded: bool,
        time_seconds: float,
    ) -> float:
        w0, w1, w2 = self.aggression_pivot_weights.tolist()
        t_norm = time_seconds / 480.0
        if t_norm > 1.5:
            t_norm = 1.5
        raw = w0 + w2 * t_norm
        if enemy_has_expanded:
            raw += w1
        return 0.65 if raw < 0.65 else (1.40 if raw > 1.40 else raw)

    def compute_anti_air_fraction(
        self,
        enemy_air_supply_frac: float,
        enemy_air_tech_spotted: bool,
        time_seconds: float,
    ) -> float:
        """Returns desired fraction [0.0, 0.80] of army production dedicated to anti-air."""
        if enemy_air_supply_frac <= 0.0 and not enemy_air_tech_spotted:
            return 0.0
        w0, w1, w2, w3 = self.aa_blend_weights.tolist()
        af = 0.0 if enemy_air_supply_frac < 0.0 else (1.0 if enemy_air_supply_frac > 1.0 else enemy_air_supply_frac)
        t_norm = time_seconds / 600.0
        if t_norm > 1.5:
            t_norm = 1.5
        raw = w0 * af + w2 * t_norm + w3
        if enemy_air_tech_spotted:
            raw += w1
        return 0.0 if raw < 0.0 else (0.80 if raw > 0.80 else raw)

    def should_build_static_aa(
        self,
        enemy_air_supply_frac: float,
        enemy_air_tech_spotted: bool,
        enemy_cloak_threat: bool,
    ) -> bool:
        threat = max(
            enemy_air_supply_frac,
            0.40 if enemy_air_tech_spotted else 0.0,
            0.50 if enemy_cloak_threat else 0.0,
        )
        return threat >= self.static_aa_trigger

    def should_expand_behind_pressure(
        self,
        minerals: int,
        supply_diff: float,
        time_seconds: float,
    ) -> bool:
        if time_seconds < 165.0:
            return False
        w0, w1, w2, w3 = self.expand_behind_weights.tolist()
        f0 = (minerals - 350.0) / 300.0
        if f0 < -1.0:
            f0 = -1.0
        elif f0 > 2.0:
            f0 = 2.0
        f1 = supply_diff / 15.0
        if f1 < -1.5:
            f1 = -1.5
        elif f1 > 1.5:
            f1 = 1.5
        f2 = (time_seconds - 180.0) / 240.0
        if f2 < 0.0:
            f2 = 0.0
        elif f2 > 1.5:
            f2 = 1.5
        return (w0 * f0 + w1 * f1 + w2 * f2 + w3) > 0.0
