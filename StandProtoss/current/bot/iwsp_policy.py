"""
bot/iwsp_policy.py
Editable target for Interpretable Weight-Space Programming (iWSP).
CONSTRAINTS:
  - Pure Python + NumPy only (no gradient optimizers, no external black-box weights).
  - Total explicit parameters <= 256.
  - Every weight matrix/vector must document its domain hypothesis.
"""
import math
from typing import Dict, List, Optional, Tuple
import numpy as np


class IWSPPolicy:
    def __init__(self) -> None:
        # ---------------------------------------------------------------------
        # 1. BUILD SELECTION WEIGHTS (Map + Matchup + Opponent History -> Score)
        # Context features (10):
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
            # Fast worker/ling rushes thrive on short rush dists, wide ramps & macro foes
            "worker_or_ling_rush": np.array(
                [-0.95, -0.20, 0.55, 0.25, -0.35, 0.15, -0.25, -0.50, 0.85, 0.10],
                dtype=np.float32,
            ),
            # Proxy all-ins thrive on short-to-medium maps, far naturals & greedy foes
            "proxy_allin": np.array(
                [-0.35, -0.10, 0.20, 0.50, 0.10, 0.20, 0.05, -0.30, 0.70, 0.15],
                dtype=np.float32,
            ),
            # Air/cloak timings shine on winding/longer maps (high air_shortcut_adv)
            "air_timing": np.array(
                [0.45, 1.20, -0.25, 0.10, 0.30, 0.25, 0.35, 0.25, 0.30, 0.20],
                dtype=np.float32,
            ),
            # Macro/turtle tech only preferred on very long maps vs non-rushing foes
            "macro_tech": np.array(
                [0.55, -0.15, -0.60, -0.35, -0.10, -0.15, -0.10, -1.10, 0.20, -0.15],
                dtype=np.float32,
            ),
        }
        self.build_archetype_bias: Dict[str, float] = {
            "worker_or_ling_rush": -0.15,
            "proxy_allin": 0.15,
            "air_timing": 0.30,
            "macro_tech": -0.35,
        }

        # Per-(race, build) matchup residuals: [vs_Terran, vs_Protoss, vs_Zerg]
        # Breaks archetype ties and encodes SC2 matchup-specific tactical priors.
        self.build_matchup_bonus: Dict[str, np.ndarray] = {
            # Protoss (really)
            "Protoss:ProbeRush": np.array([0.05, 0.10, -0.15], dtype=np.float32),
            "Protoss:ProbeRushFast": np.array([0.10, 0.15, -0.10], dtype=np.float32),
            "Protoss:ProxyZealot": np.array([0.15, 0.20, 0.45], dtype=np.float32),
            "Protoss:ProxyZealotInMain": np.array([0.05, 0.25, -0.10], dtype=np.float32),
            "Protoss:ProxyZealotWithProbes": np.array([0.10, 0.15, 0.15], dtype=np.float32),
            "Protoss:ProxyNexus": np.array([-0.15, -0.10, -0.15], dtype=np.float32),
            "Protoss:ProxyDarkShrine": np.array([0.45, 0.40, 0.30], dtype=np.float32),
            "Protoss:ProxyVoids": np.array([0.35, 0.50, 0.65], dtype=np.float32),
            "Protoss:OneBaseTempest": np.array([0.75, 0.70, 0.20], dtype=np.float32),
            # Carriers beat Terran macro but gets overrun early by Zerg
            "Protoss:Carriers": np.array([0.35, 0.25, -0.45], dtype=np.float32),
            "Protoss:NaturalTakeover": np.array([-0.10, -0.10, 0.05], dtype=np.float32),
            "Protoss:MightBeAWorkerRush": np.array([0.00, 0.05, 0.00], dtype=np.float32),
            # Terran (why) - preserves 6/6 baseline winners (CloakBanshee, ProxyMarauder, BunkerRush, ProxyReaperWithPf)
            "Terran:WorkerRush": np.array([-0.10, 0.00, -0.15], dtype=np.float32),
            "Terran:WorkerRushFast": np.array([-0.05, 0.05, -0.10], dtype=np.float32),
            "Terran:MightBeAWorkerRush": np.array([0.00, 0.00, -0.05], dtype=np.float32),
            "Terran:BunkerRush": np.array([0.05, 0.25, 0.50], dtype=np.float32),
            "Terran:ProxyMarine": np.array([0.20, 0.15, 0.20], dtype=np.float32),
            "Terran:ProxyMarauder": np.array([0.15, 0.55, -0.15], dtype=np.float32),
            "Terran:ProxyReaperWithPf": np.array([0.45, 0.20, 0.20], dtype=np.float32),
            "Terran:Reapers": np.array([0.20, 0.10, 0.25], dtype=np.float32),
            "Terran:MassMine": np.array([0.10, 0.25, 0.20], dtype=np.float32),
            "Terran:CloakBanshee": np.array([0.55, 0.50, 0.50], dtype=np.float32),
            "Terran:BattleCruiserRush": np.array([0.35, 0.30, 0.35], dtype=np.float32),
            "Terran:ThorDrop": np.array([0.15, 0.15, 0.10], dtype=np.float32),
            "Terran:Turtle": np.array([0.05, 0.00, 0.10], dtype=np.float32),
            # Zerg (what) - RavagerRush (2-0 vs P) + OneBaseMuta (strong vs T/Z); penalize Ultras
            "Zerg:DroneRush": np.array([-0.10, -0.05, -0.10], dtype=np.float32),
            "Zerg:DroneRushFast": np.array([-0.05, 0.00, -0.05], dtype=np.float32),
            "Zerg:DroneRushVariation": np.array([-0.05, -0.05, 0.00], dtype=np.float32),
            "Zerg:LingDroneRush": np.array([0.05, 0.15, 0.10], dtype=np.float32),
            "Zerg:ProxyHatch": np.array([0.15, 0.25, 0.05], dtype=np.float32),
            "Zerg:ProxyHatchVariation": np.array([0.10, 0.20, 0.05], dtype=np.float32),
            "Zerg:BanelingBust": np.array([0.30, 0.55, 0.30], dtype=np.float32),
            "Zerg:RavagerRush": np.array([0.45, 0.95, 0.35], dtype=np.float32),
            "Zerg:BroRush": np.array([0.20, 0.45, 0.25], dtype=np.float32),
            "Zerg:OneBaseMuta": np.array([0.65, -0.30, 0.65], dtype=np.float32),
            "Zerg:SwarmHosts": np.array([-0.15, -0.10, -0.20], dtype=np.float32),
            # Standalone Ultras opening caps supply on Infestors before Ultras pop; strongly penalize
            "Zerg:Ultras": np.array([-0.80, -0.80, -0.80], dtype=np.float32),
        }

        # Opponent history blending: [centered_laplace_winrate, ucb_explore_bonus, recent_loss_penalty]
        # Encourages sticking with winning builds while exploring alternatives after losses.
        self.history_weights = np.array([1.20, 0.35, -0.45], dtype=np.float32)

        # Map each concrete (race, build) in {protoss,terran,zerg}_builds.yml to an archetype.
        # Scoped by race so Protoss & Terran "MightBeAWorkerRush" never collide.
        self.build_to_archetype: Dict[str, str] = {
            # Protoss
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
            # Terran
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
            # Zerg
            "Zerg:DroneRush": "worker_or_ling_rush",
            "Zerg:DroneRushFast": "worker_or_ling_rush",
            "Zerg:DroneRushVariation": "worker_or_ling_rush",
            "Zerg:LingDroneRush": "worker_or_ling_rush",
            "Zerg:ProxyHatch": "proxy_allin",
            "Zerg:ProxyHatchVariation": "proxy_allin",
            "Zerg:BanelingBust": "proxy_allin",
            "Zerg:RavagerRush": "proxy_allin",
            "Zerg:BroRush": "proxy_allin",
            "Zerg:OneBaseMuta": "air_timing",
            "Zerg:SwarmHosts": "macro_tech",
            "Zerg:Ultras": "macro_tech",
        }

        # ---------------------------------------------------------------------
        # 2. TACTICAL COMMITMENT & HYSTERESIS GATE (Live Combat State -> Score)
        # Features (8):
        #   [0] effective_dps_ratio_log  (log((ally_eff_dps + 1) / (enemy_eff_dps + 1)))
        #   [1] effective_hp_ratio_log   (log((ally_hp + 1) / (enemy_hp + 1)))
        #   [2] enemy_workers_exposed    (count of nearby enemy workers / 16.0, capped 1.5)
        #   [3] ally_low_hp_frac         (fraction of ally squad below 35% HP+shields)
        #   [4] local_supply_diff_norm   (clip((ally_squad_supply - local_threat_supply) / 20, -1.5, 1.5))
        #   [5] range_advantage_norm     (clip((ally_avg_range - enemy_avg_range) / 5, -1, 1))
        #   [6] is_cloaked_safe_frac     (fraction of ally squad cloaked & undetected)
        #   [7] game_time_norm           (min(time_seconds / 480.0, 1.5))
        # ---------------------------------------------------------------------
        # Domain hypothesis (refined from PvT Arena logs vs SmoothBrainBot + iter1):
        # Keep `enemy_workers_exposed` conservative (0.45) and injured-ally penalty strong (-1.65)
        # so squads don't blindly dive Marines/Cyclones, while local threat-matched supply_diff
        # and balanced hysteresis (0.10 / -0.22) let winning air skirmishes commit cleanly.
        self.engage_weights = np.array(
            [1.55, 1.15, 0.45, -1.65, 0.50, 0.45, 1.60, -0.15],
            dtype=np.float32,
        )
        # Hysteresis thresholds prevent micro oscillation around the commit boundary:
        # Must exceed engage_enter_threshold to initiate a dive, and drop below
        # engage_exit_threshold to disengage once committed.
        self.engage_enter_threshold: float = 0.10
        self.engage_exit_threshold: float = -0.22

        # ---------------------------------------------------------------------
        # 3. CONTEXT-AWARE FOCUS-FIRE TARGET SCORER
        # Features (8):
        #   [0] is_worker            (1.0 if worker)
        #   [1] is_static_def        (1.0 if armed static defense structure)
        #   [2] missing_hp_frac      (1.0 - hp_fraction; prefers finishing hurt targets)
        #   [3] inverse_dist         (min(1.0 / max(distance, 0.5), 2.0))
        #   [4] is_detector          (1.0 if detector unit/structure)
        #   [5] can_attack_attacker  (1.0 if target can shoot back at this attacker)
        #   [6] overkill_waste       (excess alpha damage wasted on low-HP target, [0, 1])
        #   [7] is_current_target    (1.0 if attacker is already targeting this unit)
        # ---------------------------------------------------------------------
        # Domain hypothesis: Prioritize units that actively shoot back (Cyclones,
        # Marines, Turrets) and finish damaged current targets cleanly before
        # switching onto workers, reducing incoming burst DPS during skirmishes.
        self.target_weights = np.array(
            [0.65, 1.15, 1.45, 0.55, 1.15, 1.95, -0.85, 0.50],
            dtype=np.float32,
        )
        # Extra detector focus bonus when the attacker relies on cloak
        self.cloaked_detector_bonus: float = 1.60

        # ---------------------------------------------------------------------
        # 4. HARASS RETREAT & MACRO PIVOT THRESHOLDS
        # Retreat HP features (4): [bias=1.0, local_threat_ratio, has_heal_or_shield, is_air_harasser]
        # Domain hypothesis: Void Rays near Shield Batteries (and air harassers under
        # anti-air fire) should peel back around 62-70% shields before Cyclone Lock-On
        # or Marine focus strips shields into permanent hull HP.
        # ---------------------------------------------------------------------
        self.retreat_hp_weights = np.array([0.22, 0.18, 0.14, 0.10], dtype=np.float32)

        # Aggression pivot supply multiplier features (3):
        # [bias=1.0, enemy_has_expanded (0/1), game_time_norm]
        # Values < 1.0 trigger earlier commitment; > 1.0 wait for a larger army.
        self.aggression_pivot_weights = np.array([1.00, -0.10, -0.05], dtype=np.float32)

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
        """Scores each candidate build using map/matchup features, per-build matchup
        residuals, and opponent history adaptation."""
        feats = np.asarray(context_features, dtype=np.float32)
        if feats.size < 10:
            padded = np.zeros(10, dtype=np.float32)
            padded[: feats.size] = feats
            feats = padded

        # Extract opponent race one-hot [T, P, Z] from features[4:7]
        opp_race_vec = feats[4:7]
        total_games = 0
        if build_history:
            total_games = sum(w + l for (w, l, _) in build_history.values())

        scores: Dict[str, float] = {}
        for build in candidate_builds:
            arch = self._get_archetype(my_race, build)
            w = self.build_archetype_weights[arch]
            b = self.build_archetype_bias[arch]
            score = float(np.dot(w, feats) + b)

            # Add per-build matchup residual so builds within an archetype differentiate
            scoped = f"{my_race}:{build}"
            matchup_vec = self.build_matchup_bonus.get(scoped)
            if matchup_vec is not None:
                score += float(np.dot(matchup_vec, opp_race_vec))

            # Add empirical opponent-history adaptation when prior games exist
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
    ) -> float:
        """Returns scalar engagement advantage score."""
        w0, w1, w2, w3, w4, w5, w6, w7 = self.engage_weights.tolist()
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
        return (
            w0 * f0
            + w1 * f1
            + w2 * f2
            + w3 * f3
            + w4 * f4
            + w5 * f5
            + w6 * f6
            + w7 * f7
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
    ) -> bool:
        """Hysteresis-gated engagement decision."""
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
    ) -> float:
        """Scores an enemy unit for context-aware focus-fire selection."""
        w0, w1, w2, w3, w4, w5, w6, w7 = self.target_weights.tolist()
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
        return score

    def compute_retreat_hp_threshold(
        self,
        local_threat_ratio: float,
        has_heal_or_shield: bool,
        is_air_harasser: bool,
    ) -> float:
        """Computes clamped HP/shield fraction below which a unit pulls back to recover."""
        w0, w1, w2, w3 = self.retreat_hp_weights.tolist()
        tr = 0.0 if local_threat_ratio < 0.0 else (1.5 if local_threat_ratio > 1.5 else local_threat_ratio)
        raw = w0 + w1 * tr
        if has_heal_or_shield:
            raw += w2
        if is_air_harasser:
            raw += w3
        return 0.15 if raw < 0.15 else (0.70 if raw > 0.70 else raw)

    def compute_aggression_supply_scale(
        self,
        enemy_has_expanded: bool,
        time_seconds: float,
    ) -> float:
        """Computes a clamped multiplier for macro/harass supply pivot thresholds."""
        w0, w1, w2 = self.aggression_pivot_weights.tolist()
        t_norm = time_seconds / 480.0
        if t_norm > 1.5:
            t_norm = 1.5
        raw = w0 + w2 * t_norm
        if enemy_has_expanded:
            raw += w1
        return 0.65 if raw < 0.65 else (1.40 if raw > 1.40 else raw)
