# StandZerg Changelog

## v0.1.0 (2026-11-22)
- Initial standalone Zerg-only package (`MyBotName: StandZerg`, `MyBotRace: Zerg`).
- Flagship `MacroLingHydra` opening with Atlas-inspired 3-hatch macro scaling (up to 10 bases / 80 drones), multi-Queen inject/creep/defense controller (releasing all Queens on air or heavy base attacks), and Hive Ultralisk + Hydralisk + Infestor + Adrenal Ling transition.
- Targeted ZvT counter-package vs `StandTerran` (`CloakBanshee` 1-1-1 Cyclone/Banshee/Tank/Bio):
  - Step-forward ranged micro against Cyclones, Siege Tanks, and Banshees (no `StutterUnitBack` into Lock-On).
  - 3 Overseers vs Terran (`#0` on main army, `#1–#2` actively hunting Cloak Banshees at bases).
  - Faster ZvT timing (3:15 gas resume, 3:30 Lair, 3:50 blind Spores, 4:10 Hydralisk Den, skipping blind Roach Warren unless Hellions are spotted).
  - ZvT Baneling cap raised to 18 pre-Ultralisk, Infestation Pit → Hive → Ultralisk gate lowered to 5:40 / 38+ workers, and 3:40 Speedling counter-runbys.
- Situational `RavagerRush` on short/rush maps and standard ZvZ.

## v0.2.0 (2026-11-22)
- v0.2.0 ZvT overhaul: direct Ultralisk/Infestor/Baneling production (fixes 0 Banes / 0 Ultras SpawnController deadlock), 6:40 Hive (no Lair Queen lock), post-Hydra Queen cap (5), unblock Bases 4-8 vs single-Banshee harass, up to 4 air-safe Spores vs Terran

## v0.3.0 (2026-11-22)
- v0.3.0 ZvT fixes: remove 140m saving_for_ultra deadlock (guarantees Ultralisks on 4 bases), bridge Banelings until 3+ Ultras, cap Infestors at 2 with 45s cooldown + backline rally (fixes 1,350g Infestor bleed), unblock Bases 4-6 & 66w droning on even armies, fix global AA-aware Overseers + 3:35/10s Spores, stop duplicate Lair/4:45 RoachWarren, ranged shoot-while-retreating vs Cyclones

## v0.4.0 (2026-11-22)
- v0.4.0 ZvT fixes vs StandTerran v2: stop 01:26 build-order abort on 1-base Terran/scouting SCV (restores 1:45 3rd Hatch + Queens + Ling Speed on LeyLines/Pylon), skip blind 2:18 Spine vs Terran, 6s pulse/18s cooldown on saving_for_expand (eliminates Min 5-8 Hydra/Drone freeze), balance Ultralisks (cap 6) with >= 8 Hydralisks vs Hellions/Cyclones/Marauders, save loss replays cleanly and prevent false post-Defeat crash in run.py

## v0.4.1 (2026-11-22)
- v0.4.1 hotfix: replace u.supply_cost with self.ai.calculate_supply_cost(u.type_id) in MacroLingHydra

## v0.5.0 (2026-11-22)
- v0.5.0 ZvT overhaul vs StandTerran v3: fix 18-worker early drone freeze (10 army gate vs 1-base Terran), remove 150m floor on saving_for_expand (7.5s pulse/16s cd restores on-time Bases 4-7), direct Hydralisk backbone priority (12 Hydras before Banelings, cap Banes at 10/6 instead of 58), unlock 3-6 Ultralisks without Hydra deadlock (vespene >= 350 or hydras >= 5), earlier 3:25/8s Spores up to 5 bases + 6 Queens vs Banshees

## v0.6.0 (2026-11-24)
- v0.6.0 ZvT combat & wave discipline overhaul vs StandTerran v4: cohesive ZvT wave push/regroup gate (fixes permanent Pressuring trickle-feed), squad_radius 18 + fix reinforcing Hydras/Ultras rallying to pos_of_main instead of own_nat, stop Hydralisk StutterUnitBack vs Terran Bio/Medivac, delay ZvT Ling runbys until 3+ Terran CCs/55 army, balance Ling/Bane/Hydra meatshield (6 direct Hydra floor -> 12 once >=14 Lings, up to 14 Banes), pause Queens/tech/upgrades during <=7.5s expand pulse + fix duplicate Lair during Hive morph

## v0.7.0 (2026-11-24)
- v0.7.0 ZvT overhaul vs StandTerran v6: stop 26-Queen Cyclone bleed (keep inject Queens injecting once HydraDen ready, cap post-Hydra Queens at 4 with 15s cd), dedicated 3-5 Hydralisk anti-Banshee home interceptor squad (stops 29-61 Banshee Drone kills), cap Extractors at 7 max / 220 gas cutoff for 3.5:1 mineral:gas ratio (fixes 500 gas rotting with 24m minerals), scale home defense drone-pause to actual threat supply (fixes 2-Reaper 32-Ling panic)

## v0.8.0 (2026-11-24)
- v0.8.0 ZvT breakthrough vs StandTerran v6: unleash Lurkers (5:15 LurkerDenMP, 8-10 Lurkers w/ Seismic Spines 10-range + Adaptive Talons, leapfrog burrow/unburrow micro vs Bio/Marauders/Cyclones), park Overlords safely in ZvT (fixes 132-Overlord 13,900m bleed), 4 round-robin anti-Banshee Overseers + safe unrevealed-Banshee Hydra spacing, raise gas cap to 8 Extractors/280g so Lurkers + Ultralisks both flow

## v0.9.0 (2026-11-24)
- Fix ZvT Min 3-7 drone stall (2-Reaper/Banshee freeze + premature 3rd Extractor), unlock fast safe 6:35 Lurkers (workers>=26, Hydra reserve 4, 11-tile morph safety, wide burrow hysteresis), stagger/protect Overseers from Cyclones, and land Base 4 by 5:00

## v0.10.0 (2026-11-24)
- Serral trade-efficiency & closing upgrades: direct Hive LurkerRange/DiggingClaws + Cavern gas pulse, PF-avoiding & move-out-triggered Ling runbys, Siege Tank pincer flank splits, and Hive Vipers (Consume/Abduct/Parasitic Bomb/Blinding Cloud)

## v0.11.0 (2026-11-24)
- Serral ZvP upgrades: 10-range Lurkers (12 cap) + Hive Vipers (Abduct Colossus/Immortal/Archon/Carrier/HT) + instant RoboticsBay/1-Colossus Spire & direct Corruptor counter (fixing Colossus is_flying target bug) + ZvP cohesive wave discipline + safe Overlord parking + skip Ultralisks into >=3 Immortals

## v0.12.0 (2026-11-24)
- Fix 200g Spire & Hive Viper gas starvation: include Spire (vs Colossi/Carriers/BCs) in bounded 3c gas pulse, prioritize Vipers (with brief 200g reserve once >=5 Lurkers) and Corruptors ahead of extra Lurkers/Hydras

## v0.13.0 (2026-11-24)
- Unlock 7:30 anti-Colossus Spire & Hive Vipers by pausing UpgradeController/SpawnController gas spend during bounded 3c pulse and Zergling-only mineral spend during saving_for_viper; raise early ZvT anti-Reaper safety Lings to 8 (10 under home pressure); raise runner watchdog to 1200s

## v0.14.0 (2026-11-24)
- Fix Spire & UltraliskCavern 120s building_tracker gas-pulse deadlock (drop cy_structure_pending_ares check) and add Hive to 3c gas pulse (fixes 0-Spire/0-Hive g02 & g03 PvZ losses); focus-fire Carriers/Colossi with up to 18 Corruptors ignoring Interceptors, trigger Spire on 2+ Stargates after 5:30, and add Carrier/Interceptor Parasitic Bomb

## v0.14.1 (2026-11-24)
- Fix Race.Random opening selection (uniform [1/3,1/3,1/3] prior in helpers_v2.py + raise Zerg:MacroLingHydra matchup weights to [2.05,2.05,2.15] so StandZerg never falls back to OneBaseMuta vs Random) and add live _enemy_race resolution in MacroLingHydra when opponent starts as Race.Random

## v0.15.0 (2026-11-24)
- Serral ZvZ overhaul: unblock ZvZ droning to 66w (fix 27-38w stall), lower Evo/InfestationPit worker gates to 32, extend 10-range Lurkers (12 cap) + Hive Vipers (Abduct Lurkers/BroodLords/Vipers/Infestors/Ravagers + Blinding Cloud Roach/Hydra) + cohesive wave discipline + post-4:00 safe Overlord parking to ZvZ, shift Roach+Hydra ZvZ comp to 55/37/8 Hydra/Roach/Ling, and skip building Spores on bases under ground attack

## v0.16.0 (2026-11-24)
- Anti-Atlas early ZvZ defense & expansion anti-block: cut early ZvZ gas bleed (throttle gas workers at 160g/180m pre-5:00 & hold extra Extractors pre-5:00 when floating 140g+ or under home attack), fast 2:45 RoachWarren + 2:55 BanelingNest before 3:45 Evo with 4-6 early ZvZ Banelings, skip Lair/Overseer spend during active home ground crisis, hold ZvZ drones at 28 vs 10+ early Speedlings, and add _handle_expansion_blockers (shoo own units off pending Hatcheries + dispatch units/Overseers to clear visible & burrowed enemy expansion blockers)

## v0.17.0 (2026-11-24)
- Add explicit is_burrowed / burrowed-raider detection (InfestorBurrowed/RoachBurrowed/ZerglingBurrowed/LurkerMPBurrowed) to home Overseers + Eris-style offensive burrowed-Zergling expansion blocking (research Burrow after 5:20 & 44w on idle Hatchery and burrow up to 3 Zerglings on untaken enemy outer expansions)

## v0.18.0 (2026-11-24)
- Crush Atlas 3:45 ZvZ Speedling flood: move Ling Speed ahead of 20 Lings in zerg_builds.yml (finishes ~3:33 vs Atlas 3:37), build 2:25 BanelingNest FIRST (finishes 3:08, 6-8 Banelings before 3:45) and delay blind ZvZ RoachWarren to 3:50 (still instant vs scouted Roaches) + Evo to 4:15, pull all 3 Drones off gas in ZvZ once LingSpeed+Bane gas is banked until 4:05/36w, skip blind 2:59 Spine, and reserve minerals for 3rd Queen (3x Inject Larvae)

## v0.19.0 (2026-11-25)
- Fix 4 Atlas/Eris ZvZ bugs: remove 70m floor on Queen #3/#4 pulse (4s pulse/10s cd -> 4 Queens by 3:15), add 10-tile Baneling morph safety filter + stop ZvZ Banelings vs Roaches + cap early ZvZ Banelings at 6 active / 12 total (keeps >=6 Lings), move ZvZ RoachWarren to 3:25 ahead of Extractors #2/#3, and cap early ZvZ drones at 32w pre-4:30 until 26 army supply

## v0.20.0 (2026-11-25)
- Fix 4 round-robin v19 loss causes: fix 88w gas-geyser drone overshoot (cap 74w using supply_workers -> +14 army supply), add Spire Flyer Carapace/Weapons + scale Corruptors to 24 + cap Ling freeflow vs Skytoss (0.22 retreat HP vs capitals), add 2+ Liberator Spire/Corruptor counter & target priority, and add bounded 5s Ultralisk gas-save pulse + urgent first Hive Viper vs 3+ Tanks/Liberators/Capitals

## v0.21.0 (2026-11-25)
- Add Corruptor Caustic Spray base/structure sniping: uninterrupted 35 DPS channeling with 45s per-unit cooldown tracking, Planetary Fortress -> Townhall -> tech focus-fire priority, map-wide outer base hunting when 5+ Corruptors are free, and live AA safety gate

## v0.22.0 (2026-11-25)
- Fix 4 Phobos 1-2-1 ZvT losses: extend ZvT Queen #3-#5 pulse to 6:20 & <6.0 home ground threat (always when <2 Queens or enemy air), trigger ZvT RoachWarren vs 1-base/Hellion/Cyclone/2-Factory Terran pre-Hydra with 75/25 Roach/Ling comp & cap safety Lings at 4 vs Hellions, scale 1-base ZvT blind Spores to 3 bases from 3:15 with tightened 9-tile >=2 ground block, and keep 1 Drone on gas vs 1-base Terran for 4:22 Lair ahead of 4:34 Banshee Cloak

## v0.23.0 (2026-11-25)
- Add Serral anti-Bunker-Rush (early Drone pull, skip Nat Spine, instant RoachWarren + Ravagers + 9-range Corrosive Bile, stop Ling suicide into Bunkers), add 50-99g Corruptor gas reserve vs Skytoss/Colossi, and add full versatile Burrow suite: Drone raid-survival burrow, low-HP Roach/Ravager/Infestor/Hydra burrow-heal, Burrowed Baneling landmine scouts (instant EXPLODE_EXPLODE on clumps/light/workers), and Burrowed Infestor underground flank ambushes (popup Fungal Growth + re-burrow escape)

## v0.23.1 (2026-11-25)
- Refine Burrow micro to be context-aware (no rigid HP stall): remove slow-regen Hydralisks from passive burrow, cap combat burrow at <=35% of local squad with 12s re-enter cooldown, add early unburrow triggers (max 6.5s Roach / 4.0s Ravager cap, support outnumbered/base-defending allies after 2.5s, anti-isolation when army moves away, fast Drone return to mining), add Burrowed Zergling Runby Hide-and-Re-Raid in enemy mineral lines, and add Scan/Detector evade-and-return (14s flee) for expansion-blocking burrowed Zerglings

## v0.23.2 (2026-11-25)
- Combine defensive Scan/detector evade-and-return with rapid replacement (1.5s cd, priority on exact lost expansion, 15s per-spot rate-limit, skips static-detector-covered bases) when an expansion-blocking burrowed Zergling falls

## v0.24.0 (2026-11-25)
- Fix all 4 v0.22-v0.23 regressions: remove un-scouted 1-base Terran RoachWarren/3-Spore/gas false positives & require >=2 Hellions (keeps Phobos Cyclone/2-Factory/Hellion & BunkerRush counters clean), exit BuildOrderRunner early on proxy Bunkers (1:55 RW) and skip blind Spores during BunkerRush, tighten Drone burrow to <45% HP within 5.5 tiles with 5s max cap so mining never stalls, and block cross-map Corruptor Caustic Spray whenever enemy_army_dict remembers alive air threats in fog of war

## v0.25.0 (2026-11-25)
- Fix ZvT/ZvP/BunkerRush losses vs Terran v25 & Protoss v24: split _enemy_capital_air from _enemy_heavy_air so ZvT Liberators build 6-10 targeted 9b3 Corruptors instead of spamming 41 Corruptors into Marines, remove 2-Factory ZvT RoachWarren false positive & delay ZvT Burrow to 6:30/62w+HydraDen so 7:00 army stays strong, guard early BunkerRush Drone pull against >=2 Marines or finished Bunkers (keeps 18 Drones alive for 1:55 RW/Ravagers), and add proactive 7:00 ZvP Spire against hidden Fleet Beacons

## v0.26.0 (2026-11-25)
- Add 4-build Zerg cheese+macro rotation: create TwelvePool (12-Pool 8-12 Ling rush into MacroLingHydra, zero Drone pulls), upgrade BanelingBust & RavagerRush to transition cleanly into MacroLingHydra instead of legacy Ultras, add all 3 to SELF_MANAGED_MACRO_OPENINGS, and tune IWSPPolicyV2 Zerg weights (217/256 params) so cheeses rotate in on short maps and via UCB after losses without leaking into legacy OneBaseMuta

## v0.27.0 (2026-11-25)
- Fix 4 losses from rr_20261125_124137 (v0.25.0): (1) sticky proxy-Bunker latch + instant 1:54 RoachWarren + 4.5-tile Ravager morph & gas reserve (fixes 0-Ravager/3-Spore BunkerRush loss); (2) fix saving_for_corruptor SpawnController gas leak, run Liberator Corruptors before Ultralisk save, and extend Ultralisk gas-save pulse to 7.5s/70g (fixes 0-Corruptor/0-Ultra Bio-Tank-Liberator loss); (3) Natural fallback for Evolution Chambers on cramped Mains + direct Spire Flyer Carapace/Weapons research kick (fixes 0/0 ZvP upgrades); (4) Corruptor Carrier-volley grouping, shared lowest-HP focus-fire, and Psi Storm dodge

## v0.27.1 (2026-11-25)
- Upgrade Zergling scout: keep 2:45-3:40 Natural check, repurpose 3:40+ pre-Burrow Lings (up to 2) into enemy 3rd/4th expansion blockers & spotters (bite lone builder workers, evade combat escorts & return), and hand them off in-place into _burrow_blocker_map when Burrow finishes instead of suiciding Lings into walled Mains

## v0.27.2 (2026-11-25)
- Cleanup last 2 losses from 10-2 (83.3%) rr_20261125_134523: (1) guard _morphing_this_frame in _sync_army_roles so _micro never overwrites MORPHTORAVAGER/MORPH_LURKER/MORPHTOBANELING on the same step (fixes 0-Ravager vs BunkerRush); (2) block blind ZvT Spores during home ground crisis or post-BunkerRush <36w recovery; (3) Natural fallback placement for Spire on cramped Mains (PylonAIE_v4), 11s Spire save pulse, and pause expansion saves once >=5 bases need Spire

## v0.28.0 (2026-11-25)
- Add macro_sim-inspired 1:00 early Drone scout + BunkerRush Roach/Ling discipline: (1) single 1:00 Drone sweeps own Natural/3rd perimeter then enemy Natural to spot 0:36 Proxy Barracks / 1:30 Bunkers ~40-90s earlier or confirm 2-base macro; (2) Proxy Barracks within 48 tiles pre-4:00 triggers _enemy_bunker_rush latch for 1:54 RoachWarren; (3) cap Zerglings at 8 while RoachWarren builds vs BunkerRush and shift to 85/15 Roach/Ling once ready; (4) trim blind ZvT safety Lings 8->4 when 2-base Terran is confirmed

## v0.28.1 (2026-11-25)
- Polish from cheese sparring runs: (1) exclude ProxyMarauder (Marauder/BarracksTechLab with 0 Bunkers) from _enemy_bunker_rush so Speedlings+Queens shred Marauders instead of Armored Roaches; (2) stop main.py from hijacking MacroLingHydra into DroneRushVariation on early ZvZ Lings and add zvz_early_ling_crisis emergency Ling training vs 12-Pool; (3) move 15 overlord before 15 expand in BanelingBust to remove 66s opening supply block

## v0.28.2 (2026-11-25)
- Colab 1400-game early-game suite fixes: (1) remove premature hardcoded 19 expand from MacroLingHydra OpeningBuildOrder so 2 Queens + Ling Speed + 6 Lings finish 25s faster and 3rd Hatchery lands dynamically at 2:05 ZvP/ZvT or 2:45 ZvZ when safe; (2) add _enemy_proxy_marauder (100% Speedlings even with RoachWarren, 2 Spines, immediate Drone cut) + Colab 20-30s rush Drone cut; (3) harden ZvZ anti-12-Pool (spot Lings within 55 tiles, 16-Ling emergency floor, immediate Spine, gas pull-off); (4) add proactive 8-12 supply Overlord buffer from 12_sweep_supply_buffer winner

## v0.28.3 (2026-11-25)
- Combat arena ZvP Roach-Ravager micro upgrade: direct priority Corrosive Bile targeting & 3-per-target volley spreading onto Immortals/Colossi/Lurkers/Archons/HT/Sentries/Tanks + Zealot melee stutter-step kiting in RavagerCombat and MacroLingHydra

## v0.28.4 (2026-11-26)
- MacroLingHydra Corruptor Carrier-first capital weighting + mid-fight commitment, Viper Psionic Storm dodge, multi-Viper Abduct/PBomb deduplication, and Blinding Cloud priority on clustered Sieged Tanks/Lurkers; fix micro_arena 2/3 badge rounding
