# StandProtoss Changelog

## v1 (2026-11-22)
- Initial StandProtoss v1 release: Deimos/negativeZero hybrid MacroProtoss & Fast-Expand OneBaseTempest engines, proactive saving_for_nexus 3rd/4th/5th-8th base expansion curve (up to 80 Probes), Oracle Stasis Ward trap / Revelation / Pulsar Beam controller, direct un-starvable upgrade dispatcher, COMBINEABLE_ABILITIES Archon morphing, and decoupled Robo/Stargate/WarpGate production.

## v2 (2026-11-24)
- Fix PvZ 24-Probe freeze, stop idle Stargates from leaking gas into fallback Void Rays/Air upgrades after Stasis-Trap Oracles, and remove air-only Corruptor from HEAVY_AIR_ENEMIES so Robo keeps pumping Colossi/Immortals vs Zerg ground.

## v3 (2026-11-24)
- Never pull workers into armored/ranged rushes (Roaches/Ravagers/Hellions/Stalkers), prioritize 2:10 PvZ RoboticsFacility & emergency Immortals, and throttle non-Robo tech structures to 1 at a time when recovering from early pressure.

## v4 (2026-11-24)
- Place Pylon #3 and stacked Shield Batteries at natural, enable 2:05-2:15 Robo in all matchups + delay PvZ natural gases, switch PvP MacroProtoss to Immortal/Colossus/Archon (no premature 5:55 FleetBeacon), direct paired HT->Archon warping, army-gated expansions without 5th+ Nexus WarpGate freeze, and battery kite-back micro.

## v5 (2026-11-24)
- Exclude Terran Vikings/Liberators from heavy-air VoidRay switch and _enemy_air_any so PvT stays on Immortal/Archon/Charge Zealot/Blink Stalker vs Bio+Vikings, and warp High Templars safely at main-base Pylons.

## v6 (2026-11-24)
- Prioritize PvT RoboticsFacility at 2:05 and RoboticsBay ahead of Forge (4:00) so 2+ Thermal-Lance Colossi are ready before 7:00 Stim Bio pushes, hold TemplarArchive/utility Stargate in PvT until 2+ Colossi, and block expansions when enemy combat units are near any townhall.

## v7 (2026-11-24)
- Fix late-game stuck/non-attacking units: filter air & undetected burrowed/CreepTumor targets per unit in GroundRangeCombat/AirCombat/iwsp_helpers, eliminate KeepUnitSafe dead-end freeze, advance into range + AMove up defended ramps, let Archons attack air, and keep pushing deathballs from recalling over tiny runbys or middle-map Hatcheries.

## v8 (2026-11-24)
- Cap Immortals (7-9 PvT / 9 PvZ-PvP) and prevent midgame saving_for_robo from starving WarpGate Stalkers/Zealots/HTs, add Psionic Storm research & dense-cluster casting (keeping up to 3 charged HTs and morphing drained/excess HTs into Archons), and tighten GroundRangeCombat strong_army override to >=115 or structure-only.

## v9 (2026-11-24)
- Add situational scout-driven early Stargate Oracle window (2-base vs expanded non-rushing opponents, safe 3-base fallback vs rushes) and full 5-pillar Oracle engine: zero-cancel path-validated choke/runby & offensive mineral-line Stasis Wards, proactive range-9 Revelation army tagging, safe outer-expansion worker-line Pulsar Beam raids, 2-Oracle role split, and Shield Battery recharge loops.

## v10 (2026-11-24)
- Rebalance Protoss PolicyV2 matchup bonuses so MacroProtoss actually leads PvT and PvZ (eliminating 0-unit ProxyDarkShrine vs Zerg RavagerRush and Cyclone-vulnerable OneBaseTempest vs Terran) while staying tightly paired with OneBaseTempest in PvP.

## v11 (2026-11-24)
- Allow 2-base mineral-line Photon Cannons + Stalker staging against Cloak Banshee/DT harass, raise Phoenix light-AA trigger to >=3 so 2 Banshees never waste 750m/550g on Phoenixes+Air upgrades, and add late-game Oracle anti-feed guard (switch to Safe Army Tagging & Choke Stasis Wards vs mass Hydras/Vikings/Marines + 4-Oracle cap).

## v12 (2026-11-24)
- Full anti-Lurker suite vs StandZerg v0.11.0: fix Observer controller to detect burrowed Lurkers (hovering 6.5 tiles out to stay outside Hydra range) and scale to 3 Observers + 14 Immortals + per-base Cannons on LurkerDen/Lurker spotted, snap-cast Oracle Revelation from range 9 before fleeing Hydras, allow Psi Storm on unrevealed burrowed Lurkers, prioritize revealed Lurkers/Siege Tanks in focus-fire, and delay Oracle #2 until 75 army supply.

## v13 (2026-11-24)
- v13: Reactive anti-Lurker PvZ Skytoss (2-3 Stargate Carriers + FleetBeacon + Air Weapons +1/+2/+3 + Storm/Archons), full Carrier launch/leash-kite micro in AirCombat, unblock 4th-8th Nexuses from stray Ling pokes, fix 23s early CyberneticsCore delay

## v14 (2026-11-24)
- v14: Fix v13 accidental 3:13 PvT Stargate (want_sgs default 0), prioritize Stargate Carriers ahead of HT/Robo gas drain so every PvZ gets Carriers at 8:30-9:30, blend anti-Corruptor Void Rays at >=4 Corruptors, skip unused Tempest upgrade, boost PvT Charge Zealots vs Siege Tanks

## v15 (2026-11-24)
- v15: Use uniform 1/3 prior for Race.Random in IWSPPolicyV2.score_builds so MacroProtoss leads cleanly against Random opponents (zero extra params, 205/256)

## v16 (2026-11-24)
- v16: Add KeepUnitSafe AoE dodge (Disruptor Novas, Psi Storms, Ravager Biles) to Zealots & Archons, plus reactive PvP anti-Disruptor/Colossus Skytoss transition (2-3 Stargates -> FleetBeacon -> Tempests + Carriers with gas priority)

## v17 (2026-11-24)
- v17: Anti-Mutalisk suite (react to Spire/Mutas, pause ground Colossi/cap Immortals at 4, 2-Stargate Phoenixes cap 10 + Air Weapons + Blink first + Archon priority cap 8 + 2 Cannons/base + no Phoenix GravitonBeam near enemy air) + Zergling/burrowed-Ling/Creep-Tumor expansion blocker sweeper (unblock 3rd Nexus past 2:30, dispatch 2 Stalkers + spare Observer)

## v18 (2026-11-24)
- v18: Proxy/5-Rax Marine rush defense (skip blind Observer & Robo Immortal reserve under early Marine rush, scale 3-4 Gateways + 3 Batteries + Adepts/Stalkers) + rock-solid burrowed-Ling expansion sweeper (latch _expand_wait_since across mineral dips + auto-build Observer #2 when expansion needs detection)

## v19 (2026-11-24)
- v19: Unified Army Expansion Escort (rally entire staging army + Observer onto blocked expansion instead of fragmenting 2 Stalkers), fix PvZ gas over-mining (stay 2 gases until 3rd Nexus & vespene < 225), fast PvZ Charge timing vs greedy Zerg (3:15 Twilight -> 5:20 Charge + Archons + 5:45 unified push), Sentry Hallucinated Phoenix main-base scouting every 65s, fix 4 HT -> 0 Archon stall

## v20 (2026-11-25)
- v20: Fix anti-Carrier Spire false-triggering muta_defense (stopped wasting 1500m/1000g on 10 Phoenixes into 24 Corruptors/0 Mutas), fix BunkerRush Probe-pull and blind Observer, tighten early-pressure Probe pause so 1-2 poking Marauders never freeze Probes at 22 workers

## v21 (2026-11-25)
- v21: PvP 2-Gate Cyber Robo opener (MacroProtossPvP), PvT gas-float cap + 1-base anti-Banshee Observer mineral-line guard + 5:30+ punish push, PvZ persistent 2-Sentry Hallucination scouting (55s) + 9:00 non-Lurker Spire window

## v22 (2026-11-25)
- v22: Fix PvT _pvt_one_base_threat false-positive (restores 4:15 RoboBay / 6:15 Colossus #1), gate PvT push on >=2 Colossi or >=3 enemy CCs, exclude BunkerRush from _early_marine_rush for immediate Immortals, reserve gas from 125g for Colossus/Carrier #1, trigger anti-Corruptor Void Rays at >=6 Corruptors + >=1 Carrier, cap post-Lurker Sentries at 1, scale late-game runby Cannons to 2/base

## v23 (2026-11-25)
- v23: Crisp ~4:00 PvZ 3rd Nexus (12 army gate vs macro Zerg, 34 for 4th) + Phoenix anti-Muta home-intercept routing so 1-4 Phoenixes guard mineral lines and hunt Mutalisks instead of suiciding into Hydralisks

## v24 (2026-11-25)
- v24: Dynamic Mining(workers_per_gas) gas-to-mineral rebalance vs early cheese, immediate 2 Immortals before blind PvT Observer vs BunkerRush/ProxyMarauder + pause_probes down to 12w for idle Robo Immortal, remove 225m deadlock on 3:45 3rd Nexus, 6:00 anti-Lurker Skytoss with 3 Stargates on 3 bases & HT gas guard to 7 capital ships

## v25 (2026-11-25)
- v25: Include proxy Bunkers/Cannons/Spines + repairing SCVs in home_enemies and main_target so Immortals/Stalkers demolish BunkerRushes immediately, extend Bunker Immortal priority to 8:00 (3 Immortals), extend Mining(workers_per_gas) gas-to-mineral rebalance to late-game starvation (600-900g), add 5th/6th Nexus overdue priority when bases mine out

## v26 (2026-11-25)
- v26: Add GlaiveAdeptAllIn (2-base 5-6 Gate Glaives + Warp Prism), ProxyRoboImmortal (Proxy Robo + Shield Battery Immortal/Stalker), and ProxyDoubleOracle (Proxy 2-SG synchronized Double Oracle -> Void Rays); upgrade ProbeRush with mineral-walk escape & 70% shield-regen cycling; calibrate iWSP rotation so MacroProtoss leads Game 1 and rotates smoothly into matchup/map cheeses after a loss

## v27 (2026-11-25)
- v27: Layered anti-Lurker detection via live+memory+EffectId.LURKERMP spine tracking (Observer #1 dedicated Home Lurker Guard + Priority-1 Lurkers over burrowed Zerglings + 2 Oracles w/ 34-tile safe-range Revelation + immediate home army response), un-starve 4th-6th PvZ Nexus expansions (remove 200m/150m deadlocks & raise runby threshold to 8/12), lower Carrier #1-#3 mineral reserve floor to 50m, lower BunkerRush idle-Robo pause_probes floor to 8w

## v28 (2026-11-25)
- v28: clear burrowed/visible Zerglings blocking 4th/5th bases even while Pressuring (4-unit escort + Observer/Oracle Revelation + 14s post-clear hold), immediately unlock Ares _blocked_positions instead of 3-min lockout, prevent suicidal enemy-side 4th Nexuses, and add 3-tile off-center Nexus placement fallback when burrowed Zerglings block center without nearby detection.

## v29 (2026-11-25)
- v29: Lurker engagement micro overhaul (priority_ground_avoidance_grid without LURKER_SPINE, lowest-HP revealed Lurker focus-fire, suppress Immortal shield-retreat and stationary-siege StutterUnitBack, explicit ORACLEREVELATION support); move early Stalkers after Robo so Immortals #1-#3 always train vs ProxyMarauder/BunkerRush + Emergency Repower Pylon; fix Corruptor-Spire false Muta trigger shutting off Colossi + faster PvZ 4:10 RoboBay & Skytoss fast-track; add active Probe evacuation + crisis worker throttle; direct our-side expansion placement; PvT 14-Gate & anti-Tank Tempest scaling.

## v30 (2026-11-25)
- v30: fix 3 v29 regressions (structure_pending + 8s cd on Repower Pylon stopping 8-11 Pylon spam; keep saving_for_nexus active while direct Nexus Probe walks + dispatch at 250m restoring 4th Nexuses & Carriers; stop killing_lurker overriding iwsp_should_engage when outnumbered mid-map); keep want_skytoss active on 2 bases once FleetBeacon is ready & drop 50m Carrier save floor; hold PvZ Pressuring past 5:45 until >=2 Colossi / >=3 Carriers / 110 army; enable saving_for_core under BunkerRush; hold main high-ground ramp with main Shield Batteries vs ProxyMarauder until Immortal #1 pops.

## v31 (2026-11-25)
- v31 Colab telemetry fixes: 13-pylon/21-pylon & supply_buffer=8 (cut 25s supply block), Gas2@24w + idle-Probe recovery (cut 116s idle spike), Chrono Probes to 4:00, 3rd@38w, Bunker/Marauder Probe evac + ramp hold, PvZ safety Zealot + Probe peel, bounded 22s rush Probe pause

## v32 (2026-11-25)
- v32 Mid/Late combat arena upgrades: AirCombat Parasitic Bomb split + Viper/Infestor/HT priority + Tempest siege/capital sniping; Observer 8-tile army_anchor anti-Hydra hover + hurt pullback; Oracle proactive Revelation on burrowed Lurkers even while Observer alive

## v33 (2026-11-26)
- v33 Mid/Late arena fixes: fix clearing squad self-blocking Nexus 5x5 footprint (perimeter 5.5-tile guard + pending Nexus step-off); fix Parasitic Bomb split only nudging bombed unit while <3.5 tiles from allies (no Skytoss fleet DPS pause); Tempests hold ground range vs Sieged Tanks + Immortal Sieged Tank focus-fire

## v34 (2026-11-26)
- v34: fix root protoss_builds.yml sync (13-pylon/21-pylon, no premature 21-gas) + auto-sync StandProtoss into sc2_zvt_bot git repo

## v35 (2026-11-26)
- v35: fix Skytoss regression (remove VIPER/INFESTOR/HT from DANGER_TO_AIR & restrict Parasitic Bomb split to Phoenix so Carriers never lose DPS); gate permanent Ares get_did_enemy_rush latch behind supply_army<16 (fixes post-clear expansion lock); Tempest 19-tile tank sight & Immortal undefended-Tank engage

## v36 (2026-11-26)
- v36: fix 0-6 PvZ (delay Skytoss to 9:30/4-base/85-army; loop all idle Robos & rush 2 Colossi before Zerg 7:00 wave; stop Air upgrade gas drain before Carriers; power & fortify outer bases with Pylons+Cannons+Batteries+threatened-base warp-ins; fix _evacuate_probes ping-pong death loop; add HT Feedback vs Vipers/Ghosts/Infestors/Medivacs; cancel Ares enemy-side Nexus hijack; fix ProxyMarauder 1-base pressure lock)

## v37 (2026-11-26)
- v37: fix PvT Bio-Tank losses (stop saving_for_robo from freezing 8-12 WarpGates & HTs past 6:00; cap PvT Immortals 5-7 instead of 17; keep 2 Colossi vs 4-7 Vikings until PsiStorm finishes; drop PvT TemplarArchive at 200g & hold blind PvT Stargate until TA/8:00 for faster Blink+Charge+Storm; fix home_ranged 18-tile Battery abandonment)
