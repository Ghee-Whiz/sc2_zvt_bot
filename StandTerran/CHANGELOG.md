# StandTerran Changelog

## v1 (2026-11-22)
- Initial versioned standalone Terran release: Phobos-inspired OneOneOneCyclone + Reapers FE macro, TvT Siege Tank priority & AA-pivot fix, smart Viking landing/caps with 7s cooldown, 3-tier tactical Orbital Scans (cloak/pre-ramp/Siege Tank & attack vision), proactive TvZ creep-clearing Raven, and emergency Orbital lift-off & return preservation. (4W-2L vs StandZerg v0.2.0)

## v2 (2026-11-22)
- Fix BuildOrderRunner premature abort on 1 scouting worker (restores 2:19 Starport / 3:55 CC2 / 4:32 Cloak), reliable CC3/CC4 mid-game expansion priority, +2/+2 & +3/+3 Infantry upgrades with 2nd EBay, and multi-Tech-Lab Marauder scaling vs Ultralisks.

## v3 (2026-11-22)
- Keep 1-base CC2 crisp at ~3:50 (block 2nd Factory & 4:57 Armory on 1 base), count flying Orbitals so Base 3+ always morphs to Planetary Fortress, and proactively scale Marauders/Tech Labs at Hive or 9:00 in TvZ.

## v4 (2026-11-24)
- Proactive Armory once +1 Infantry Weapons >= 45% on 2+ bases (brings +2/+2 online ~9:30 instead of 14:00-16:00) and tighter CC3/CC4 mid-game expand timing (~6:45-7:15).

## v5 (2026-11-24)
- Defensive Raven Auto-Turrets (safe 2.0-tile edge casting, back-to-back home-defense turret wall, parting turret on retreat) and strategic defensive Siege Tank positioning (pre-siege high-ground ramps, natural chokes & behind Planetary Fortresses, concave spread, 1-2 outer PF guard Tanks, and splash-clump friendly-fire-aware targeting).

## v6 (2026-11-24)
- Fix v5 over-defensive Tanks/Ravens: gate defensive pre-siege Tank positions and home-defense Raven Auto-Turrets strictly on sustained home pressure (>=4 combat enemies near bases for >=12s/10s or >=10 enemy wave); otherwise clear and immediately resume full-army pressure.

## v7 (2026-11-24)
- Live-ladder anti-cheese & PF upgrades from AI Arena replays: dedicated Terran anti-worker-rush defense (focus-fire weakest Probe + mineral-walk hurt SCVs + instant Marine production), early proxy 3-Rax/Bunker emergency ramp-Bunker & raised-wall hold, and guaranteed Base 3+ Planetary Fortress morph (brief gas reserve at 95-149g).

## v8 (2026-11-24)
- Anti-Lurker v8: 17-tile Tank vision + pre-siege on unrevealed Lurkers, Bio Lurker-spine standoff, Defender-mode Liberator + pure Siege Tank + 2-Raven Lurker pivot, sticky Orbital Lurker scan reserve (16-tile radius), stop PF repair SCV suicide into Lurker spines, 4th/5th CC + mined-out expansion scaling, ignore trivial PF Ling pokes at 60+ army supply

## v9 (2026-11-24)
- TvP v9 overhaul: fix VikingFighter air-only targeting + Colossus focus-fire, decouple Colossus/RoboBay from pure-air Viking override so Marauders/Tanks/Medivacs stay active, dedicated TvP Marauder+Marine+Tank+Medivac+Viking+Ghost EMP core, proactive Ghost Academy + 2nd Starport + 3-5 Barracks, skip BansheeSpeed vs Robo/Observer, tighter TvP CC2 (~3:00) & CC3 (~5:45) timing

## v10 (2026-11-24)
- Fix v9 GhostAcademy EnhancedShockwaves crash (removed in SC2 5.0.12), put Tech Labs on BOTH Rax #1 & #2 in TvP so Marauders/Ghosts train nonstop while Rax #1 researches Stim/Shields/Shells, earlier 2nd Rax (3:20) + proactive 2nd Starport (5:20) in TvP for instant Reactor Vikings + Medivacs

## v11 (2026-11-24)
- Pro Reaper-FE v11: switch CloakBanshee opening to 1-Rax Reaper Fast Expand (~1:45 CC2, ConstantWorkerProductionTill=24, CC3 @ 4:45, CC4 @ 7:30) doubling 6m economy; direct _train_priority_tech_units() + brief freeflow hold so 50m Marines/100m Medivacs never starve 150m Vikings/Ghosts/Liberators/Tanks; Reactor-first Starports in TvP (2x Vikings + 2x Medivacs); Stim/+1/+1 first & skip unused BansheeCloak/Mag-Field upgrades

## v12 (2026-11-24)
- Maru Tower Defense v12: dynamic Behind/Stabilization Mode with instant choke Tank pre-siege & staggered Liberator kill-boxes, choke Bunkers (loading Marauders+Marines & late-game Salvage), Neosteel Armor + Hi-Sec Auto Tracking PF upgrades, reactive mineral-line Missile Turrets + 1 defensive Sensor Tower, TvZ Ghost Steady Targeting (Snipe) with channel protection & anti-overkill reservation, late-game Fusion Core + Advanced Ballistics, and 3rd macro Orbital once >=2 PFs are up

## v13 (2026-11-24)
- Hotfix v13: remove SensorTower (whose unit_type=0 radar blips crashed standalone_v2/helpers_v2.py with KeyError: 0 while v12 Maru Ghosts+Tanks+Liberators were crushing ZvT 40.7k vs 18.7k!) and use structure_pending for exact MissileTurret cap

## v14 (2026-11-24)
- Ladder-Smart Cheese Rotation v14: matchup-weighted ~55% Maru Macro / ~45% Cheese & Pressure (TvP: CloakBanshee/ProxyMarauder/BunkerRush/MassMine; TvZ: CloakBanshee/BunkerRush/MassMine/Reapers; TvT: CloakBanshee/Reapers/MassMine/ProxyMarauder) using OS-entropy RNG + AI Arena opponent history adaptation (boost winners, decay losers, explore untried builds, extra cheese vs macro bots, tighten up vs rushers); hardened MassMine floated-CC safety and added Stimpack follow-up to ProxyMarauder & BunkerRush

## v15 (2026-11-24)
- Fix critical 1:40 BuildOrderRunner stall/abort: switch post-orbital Reaper-FE steps to 0 supply triggers (so CC2 lands cleanly at ~1:40 every game instead of stalling at 19 supply -> 550m abort), raise failsafe to 750m, gate EBay/+1/+1 behind 2+ bases >=4:00 & >=12 army supply, gate Armory behind >=5:30, and cap Refineries by both SCVs and townhalls

## v16 (2026-11-24)
- Fix MassMine 1-base expansion stall (pause mine freeflow at >=4:00 & >=6 mines to land CC2 cleanly, add Stimpack + PFs), remove weak MassMine from TvT rotation (keep strong in TvP & TvZ; TvT now 65% CloakBanshee / 20% Reapers / 15% ProxyMarauder), and cap TvT Banshees at 3 once enemy Vikings/Ravens appear

## v17 (2026-11-24)
- Ladder Atlas review v17: fix BunkerRush & ProxyMarauder post-rush macro transitions — add Rax TechLab (Stim/Shields) + Reactors, Factory+TechLab (Siege Tanks), Starport+Reactor (Medivacs+Vikings), Planetary Fortresses on 3+ bases, and register Tank/Viking/Medivac/Marauder roles in on_unit_created instead of floating 800 gas on 31 naked Marines

## v18 (2026-11-24)
- Anti-Expansion-Blocker v18: dedicated _clear_expansion_blockers() squad peels 2-3 nearby Marines/Reapers/Hellions (or 2 SCVs at natural if 0 army) to kill Zerglings/Drones/Probes/Creep Tumors blocking our natural or next expansion, auto-detects invisible burrowed Zerglings & buried Creep Tumors via can_place_single() + drops Orbital Scan, and adds ZERGLINGBURROWED & BANELINGBURROWED to tactical defensive scans

## v19 (2026-11-24)
- TvZ immediate Siege Tanks + 3-5 Rax scaling + Banshee cap; MassMine Bio+Tank+Bunker transition; Changeling ignore, 13-tile Creep Tumor 3rd-base clear, and no dead corner floating

## v20 (2026-11-25)
- Worker-rush defense overhaul (no offensive swap, pre-Mining pull, 23-HP mineral-walk + mutual SCV repair); Mass BC/Muta counter (TvT heavy-air enabled, 24 Vikings, multi-slot Starports, High-Impact/Explosive Thors, mineral-center Turrets); TvT 3-7 Rax scaling + anti-Thor Marauders; burrowed Infestor scan+snipe

## v21 (2026-11-25)
- Gate ExpansionController(max_allowed_ccs) & time/bank GasBuildingController (fixes 3:05 CC3 + 6 Refineries vs negativeZer0); early mineral-line Raider guard + 3-Marine before Rax1 TechLab + main-threat priority (fixes Phobos 2-Reaper); TvZ CC3 save + anti-Roach Marauder priority + 44-sup push (fixes Eris)

## v22 (2026-11-25)
- Anti-Runby Fortress: Bio reinforcement runby interception, mid/late SCV evacuation to safe/PF bases, TvZ natural Bunker, wider PF gas save & mined-out CC4/CC5 resilience, Tank SCV friendly-fire guard, and TvP Ghost cap 4->8 vs HT/Archon

## v23 (2026-11-25)
- Remove ProxyMarauder from TvT pool (78% CloakBanshee / 22% Reapers); upgrade Reapers TvZ transition with priority Siege Tanks + Marauders (fixes 0-Tank/0-Marauder vs Eris), Changeling ignore, and 44-sup TvZ push

## v24 (2026-11-25)
- Stop SCV evacuation bounce-back into Zerglings/Lurkers; fix 280m freeflow trap blocking CC3/CC4 on 2 bases; prioritize Planetary Fortress morph ahead of 125g Tank/Lib/Ghost training

## v25 (2026-11-25)
- Move MassMine defensive mines in front of bases (stops SCV splash friendly fire) + earlier 3:15 CC2; earlier 5:15 TvP GhostAcademy vs Immortal/HT; lower MassMine rotation weight to 6%

## v26 (2026-11-25)
- Remove MassMine from PvT rotation (60% CloakBanshee / 22% ProxyMarauder / 18% BunkerRush); widen burrowed Lurker SCV evacuation radius to 16.5 tiles to cover 10-range Lurker spines

## v27 (2026-11-25)
- Upgrade ProxyMarauder PvT mid-game with GhostAcademy + Ghosts, priority Vikings/Tanks/PF morph, capped Medivacs, and proper CC3 expansion; add 3->5 Rax + 2nd Factory scaling to Reapers; remove 0-6 MassMine from ZvT default rotation

## v28 (2026-11-25)
- Fix TvZ 1-Rax-until-6:00 stall (build Rax #2/#3 at 2:45 before ProductionController drops Factory #2/#3); prioritize Siege Tanks ahead of Liberators + cap Liberators at 4 (0 vs >=4 Corruptors); cancel queued SCV on ready CC3/CC4 for instant Planetary Fortress morph

## v29 (2026-11-25)
- Prioritize live combat units over passive buildings (fixes Proxy Marauder shooting wall Pylons/Gateways while Stalkers fire from ramp); exclude passive buildings from Tank/Liberator combat targets; refine Siege Tank splash anti-FF (-6.5 bio/-8.0 SCV, +6/+9 clean backline bonus)

## v30 (2026-11-25)
- Align CloakBanshee early macro with macro_sim_results.json: 15 Rax -> 16 Expand -> 17 Gas -> 2-Rax 1-1-1 (~25s faster CC2, ConstantWorkerProductionTill 24->30, zero 43s Factory SCV stall, instant Starport on Factory ready); supply_buffer=5 from 24 sup; macro_sim gas/CC3 worker gates; gate ProductionController until 3rd base/5:20/650m

## v31 (2026-11-25)
- Reserve Starport #1 before priority Tanks (fixes 85s Starport delay 3:05->4:30 in CloakBanshee and 5:31 in Reapers); prioritize TvP Ghosts ahead of Tanks #4-6 once GhostAcademy is ready (fixes PvT g03 1-Ghost starvation vs 14 HT); upgrade Siege Tank splash anti-FF to real 2.0-tile two-zone radius (+HT/Archon priority)

## v32 (2026-11-25)
- Eliminate 13.6s opening supply block (CloakBanshee 14->13 supply) and 10s 4:00 supply block (proactive 2-depot buffer at >=38 supply, margin=7) caught by macro_verify_linux

## v33 (2026-11-25)
- Fix CheatInsane Rush collapse exposed by macro_verify_linux: stagger Barracks addons (<10 army sup) so 1 Rax always pumps Marines 2:25->3:15; enable immediate TvT Siege Tanks on 2+ bases (stops 311g gas bank @ 4:00); add proactive TvT natural Bunker @ 3:15

## v34 (2026-11-25)
- Colab 29-suite: honor _v2_forced_opening, Reapers ConstantWorkerProductionTill=24, CC3@44w, supply_buffer=7@34sup, earlier natural Bunker

## v35 (2026-11-25)
- CombatArena runby_fortress fix: pre-aim Sieged Tanks at weapon_cooldown<=8, 2.25t SCV splash guard, hold-fire AbilityId.STOP vs severe SCV/bio FF

## v36 (2026-11-26)
- Replace SIEGETANKSIEGED STOP with UNSIEGE when SCV-line flooded (0% SCV FF + kills min-range lings) and guard defensive re-siege when swarmed <4.5t

## v37 (2026-11-26)
- Fix swarmed_alone tank unsiege bug (previously fell through to near_any) + 3.2t velocity-lead SCV guard ring vs fast melee
