"""
standalone_v2/run.py
Standalone launcher & test harness for `StandaloneV2Bot`.

Never modifies or overrides `bot/iwsp_policy.py`, `bot/iwsp_helpers.py`,
`bot/main.py`, or `evaluate_iwsp.py`.

Examples (run from repo root C:\\Users\\shado\\Downloads\\who-main\\who-main):
  # Audit v2 policy interpretability & parameter count (<= 256)
  .venv\\Scripts\\python.exe standalone_v2\\run.py audit

  # Pit StandaloneV2Bot against downloaded AI Arena bots (SmoothBrain, Thssprtssbt)
  .venv\\Scripts\\python.exe standalone_v2\\run.py vs-arena ^
      --bots SmoothBrain --races P --maps IncorporealAIE_v4 --games 4 --log-dir logs/v2_arena

  # Pit StandaloneV2Bot head-to-head against prior v1 (`bot/iwsp_policy.py` or baseline snapshot)
  .venv\\Scripts\\python.exe standalone_v2\\run.py vs-v1 ^
      --v1-policy bot/iwsp_policy.py --races-v2 P,T,Z --races-v1 P,T,Z --maps IncorporealAIE_v4 --games 1

  # Test StandaloneV2Bot vs built-in SC2 Computer (e.g. CheatInsane)
  .venv\\Scripts\\python.exe standalone_v2\\run.py vs-ai --race P --opp-race T --difficulty CheatInsane --map IncorporealAIE_v4

  # Force a ground-only opening (e.g. ProxyZealot) to verify live anti-air reaction & pivot
  .venv\\Scripts\\python.exe standalone_v2\\run.py vs-v1 ^
      --opening ProxyZealot --races-v2 P --races-v1 P --maps IncorporealAIE_v4 --games 1
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "bot").is_dir() else _HERE.parent

# Ensure repo root & ares-sc2 resolve regardless of cwd
for _p in (
    REPO_ROOT / "ares-sc2" / "src" / "ares",
    REPO_ROOT / "ares-sc2" / "src",
    REPO_ROOT / "ares-sc2",
    REPO_ROOT,
):
    _p_str = str(_p)
    if _p_str not in sys.path:
        sys.path.append(_p_str)

import aiohttp
import numpy as np
import sc2
import sc2.paths as _sc2_paths

# Force native Linux Headless SC2 inside WSL2 when `SC2PATH/Versions/Base*/SC2_x64` is installed
if _sc2_paths.PF in {"WSL1", "WSL2"}:
    _sc2_base = Path(os.environ.get("SC2PATH", "~/StarCraftII")).expanduser()
    _sc2_vers = _sc2_base / "Versions"
    if os.environ.get("SC2_NATIVE_LINUX") == "1" or (
        _sc2_vers.is_dir()
        and any((p / "SC2_x64").is_file() for p in _sc2_vers.iterdir() if p.is_dir())
    ):
        _sc2_paths.PF = "Linux"

from sc2 import maps
from sc2.client import Client
from sc2.data import Difficulty, Race, Result
from sc2.main import GameMatch, run_game
from sc2.player import Bot, BotProcess, Computer
try:
    from sc2.protocol import ConnectionAlreadyClosed, ProtocolError
except ImportError:
    from sc2.protocol import ConnectionAlreadyClosedError as ConnectionAlreadyClosed, ProtocolError

from standalone_v2.bot_v2 import StandaloneV2Bot
from standalone_v2.policy_v2 import IWSPPolicyV2

MAX_PARAMS = 256


def _count_numeric_params(obj: Any) -> int:
    if isinstance(obj, np.ndarray):
        return int(obj.size)
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return 1
    if isinstance(obj, dict):
        return sum(_count_numeric_params(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_numeric_params(v) for v in obj)
    return 0


def audit_v2_policy() -> dict[str, Any]:
    policy_path = Path(__file__).resolve().parent / "policy_v2.py"
    source = policy_path.read_text(encoding="utf-8")
    policy = IWSPPolicyV2()
    breakdown: dict[str, int] = {}
    total = 0
    for attr, val in policy.__dict__.items():
        n = _count_numeric_params(val)
        if n > 0:
            breakdown[attr] = n
            total += n
    if total > MAX_PARAMS:
        raise RuntimeError(
            f"IWSPPolicyV2 parameter count {total} exceeds budget {MAX_PARAMS}"
        )
    return {
        "valid": True,
        "param_count": total,
        "param_budget": MAX_PARAMS,
        "policy_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()[:12],
        "param_breakdown": breakdown,
    }


def _extract_v2_telemetry(bot_instance: Any, result: Optional[Result]) -> dict[str, Any]:
    tel = getattr(bot_instance, "_iwsp_telemetry", None) or {}
    score = getattr(getattr(bot_instance, "state", None), "score", None)
    race_obj = getattr(bot_instance, "race", None)
    enemy_race_obj = getattr(bot_instance, "enemy_race", None)
    return {
        "result": result.name if isinstance(result, Result) else "Unknown",
        "actual_race": race_obj.name if isinstance(race_obj, Race) else None,
        "enemy_race": enemy_race_obj.name if isinstance(enemy_race_obj, Race) else None,
        "chosen_opening": tel.get("chosen_opening")
        or getattr(
            getattr(bot_instance, "build_order_runner", None), "chosen_opening", "unknown"
        ),
        "duration_sec": round(float(getattr(bot_instance, "time", 0.0) or 0.0), 1),
        "end_supply_army": int(getattr(bot_instance, "supply_army", 0) or 0),
        "end_supply_workers": int(getattr(bot_instance, "supply_workers", 0) or 0),
        "killed_value_units": int(getattr(score, "killed_value_units", 0) or 0),
        "killed_value_structures": int(
            getattr(score, "killed_value_structures", 0) or 0
        ),
        "engage_calls": int(tel.get("engage_calls", 0)),
        "engage_commits": int(tel.get("engage_commits", 0)),
        "sim_calls": int(tel.get("sim_calls", 0)),
        "target_calls": int(tel.get("target_calls", 0)),
        "aa_adapt_calls": int(tel.get("aa_adapt_calls", 0)),
        "aa_pivots": int(tel.get("aa_pivots", 0)),
        "expands_behind_pressure": int(tel.get("expands_behind_pressure", 0)),
        "tech_denial_picks": int(tel.get("tech_denial_picks", 0)),
        "expand_denial_picks": int(tel.get("expand_denial_picks", 0)),
        "runby_raids": int(tel.get("runby_raids", 0)),
        "rescouts": int(tel.get("rescouts", 0)),
        "rush_defenses": int(tel.get("rush_defenses", 0)),
    }


async def _ladder_join(
    host: str,
    port: int,
    bot_player: Bot,
    realtime: bool,
    portconfig: sc2.portconfig.Portconfig,
    save_replay_as: Optional[str] = None,
) -> Optional[Result]:
    ws_url = f"ws://{host}:{port}/sc2api"
    ws_timeout: Any = (
        aiohttp.ClientWSTimeout(ws_close=120)
        if hasattr(aiohttp, "ClientWSTimeout")
        else 120
    )
    async with aiohttp.ClientSession() as session:
        ws_connection = await session.ws_connect(ws_url, timeout=ws_timeout)
        client = Client(ws_connection)
        try:
            result = await sc2.main._play_game(
                bot_player, client, realtime, portconfig
            )
            if save_replay_as:
                rp = Path(save_replay_as)
                rp.parent.mkdir(parents=True, exist_ok=True)
                try:
                    await client.save_replay(str(rp))
                except Exception:
                    pass
            return result
        except ProtocolError as exc:
            msg = str(exc).lower()
            if "not in a game" in msg or (
                "not been started" in msg
                and float(getattr(bot_player.ai, "time", 0.0) or 0.0) > 30.0
            ):
                return Result.Defeat
            raise
        except ConnectionAlreadyClosed:
            return None
        finally:
            await ws_connection.close()


def _parse_race_str(race_str: str) -> Race:
    s = (race_str or "Random").strip().lower()
    mapping = {
        "p": Race.Protoss,
        "protoss": Race.Protoss,
        "t": Race.Terran,
        "terran": Race.Terran,
        "z": Race.Zerg,
        "zerg": Race.Zerg,
        "r": Race.Random,
        "random": Race.Random,
    }
    return mapping.get(s, Race.Random)


def _run_ladder_worker(argv: list[str]) -> None:
    """Runs StandaloneV2Bot as a ladder / BotProcess participant."""
    os.chdir(REPO_ROOT)
    import yaml

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--race", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--opening", default=None)
    parser.add_argument("--use-disk-history", action="store_true")
    parser.add_argument("--game-step", type=int, default=None)
    parser.add_argument("--telemetry-out", default=None)
    parser.add_argument("--save-replay-as", default=None)
    parser.add_argument("--GamePort", type=int, required=True)
    parser.add_argument("--StartPort", type=int, required=True)
    parser.add_argument("--LadderServer", type=str, default="127.0.0.1")
    parser.add_argument("--OpponentId", type=str, default=None)
    parser.add_argument("--RealTime", action="store_true")
    args, _unknown = parser.parse_known_args(argv)

    bot_name = args.name or "Stand"
    race_str = args.race or "Random"
    cfg_path = REPO_ROOT / "config.yml"
    if cfg_path.is_file():
        try:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if not args.name and "MyBotName" in cfg:
                bot_name = str(cfg["MyBotName"])
            if not args.race and "MyBotRace" in cfg:
                race_str = str(cfg["MyBotRace"])
        except Exception:
            pass

    race = _parse_race_str(race_str)
    # On live AI Arena ladder (no --telemetry-out), enable disk history by default
    use_history = bool(args.use_disk_history or not args.telemetry_out)
    bot_instance = StandaloneV2Bot(
        game_step_override=args.game_step,
        ignore_disk_history=not use_history,
        forced_opening=args.opening,
    )
    if args.OpponentId:
        bot_instance.opponent_id = args.OpponentId
    bot_player = Bot(race, bot_instance, bot_name)

    ports = [args.StartPort + p for p in range(1, 6)]
    portconfig = sc2.portconfig.Portconfig(
        server_ports=[ports[1], ports[2]],
        player_ports=[[ports[3], ports[4]]],
    )
    portconfig.shared = ports[0]

    crash_info: Optional[str] = None
    try:
        result = asyncio.run(
            _ladder_join(
                host=args.LadderServer or "127.0.0.1",
                port=args.GamePort,
                bot_player=bot_player,
                realtime=args.RealTime,
                portconfig=portconfig,
                save_replay_as=args.save_replay_as,
            )
        )
    except Exception as exc:  # SC2 / websocket dropped mid-join or mid-game
        result = None
        crash_info = f"{type(exc).__name__}: {exc}"
        print(f"[StandaloneV2] worker crashed: {crash_info}", file=sys.stderr)

    if args.telemetry_out:
        payload = _extract_v2_telemetry(bot_instance, result)
        if crash_info is not None:
            # Mark infrastructure failures explicitly so the harness voids the
            # game instead of scoring it as a loss for StandaloneV2.
            payload["result"] = "Crash"
            payload["crash"] = crash_info
        Path(args.telemetry_out).write_text(json.dumps(payload), encoding="utf-8")


def _make_v2_cmd(
    race: Race,
    name: str,
    use_disk_history: bool,
    telemetry_out: Path,
    forced_opening: Optional[str] = None,
    save_replay_as: Optional[Path] = None,
    opponent_id: Optional[str] = None,
    game_step: Optional[int] = None,
    v2_root: Optional[Path] = None,
) -> list[str]:
    script_path = (
        (v2_root / "standalone_v2" / "run.py").resolve()
        if v2_root is not None
        else Path(__file__).resolve()
    )
    cmd = [
        sys.executable,
        str(script_path),
        "--race",
        race.name,
        "--name",
        name,
        "--telemetry-out",
        str(telemetry_out),
    ]
    if forced_opening:
        cmd.extend(["--opening", forced_opening])
    if use_disk_history:
        cmd.append("--use-disk-history")
    if game_step is not None:
        cmd.extend(["--game-step", str(game_step)])
    if opponent_id:
        cmd.extend(["--OpponentId", opponent_id])
    if save_replay_as is not None:
        cmd.extend(["--save-replay-as", str(save_replay_as.resolve())])
    return cmd


def _make_v2_bot_process(
    race: Race,
    name: str,
    use_disk_history: bool,
    telemetry_out: Path,
    forced_opening: Optional[str] = None,
    save_replay_as: Optional[Path] = None,
    opponent_id: Optional[str] = None,
    stdout_log: Optional[Path] = None,
    game_step: Optional[int] = None,
) -> BotProcess:
    cmd = _make_v2_cmd(
        race=race,
        name=name,
        use_disk_history=use_disk_history,
        telemetry_out=telemetry_out,
        forced_opening=forced_opening,
        save_replay_as=save_replay_as,
        opponent_id=opponent_id,
        game_step=game_step,
    )
    return BotProcess(
        path=REPO_ROOT,
        launch_list=cmd,
        race=race,
        name=name,
        stdout=str(stdout_log) if stdout_log is not None else None,
    )


def _print_v2_telemetry_totals(records: list[dict[str, Any]]) -> None:
    tels = [r.get("telemetry_a") or {} for r in records]
    if not any(tels):
        return
    print(
        "StandaloneV2 Activity: "
        f"sim_calls={sum(t.get('sim_calls', 0) for t in tels)} | "
        f"aa_adapt={sum(t.get('aa_adapt_calls', 0) for t in tels)} | "
        f"aa_pivots={sum(t.get('aa_pivots', 0) for t in tels)} | "
        f"expands={sum(t.get('expands_behind_pressure', 0) for t in tels)} | "
        f"tech_denial={sum(t.get('tech_denial_picks', 0) for t in tels)} | "
        f"expand_denial={sum(t.get('expand_denial_picks', 0) for t in tels)}"
    )


def _cmd_audit(_args: argparse.Namespace) -> None:
    print(json.dumps({"audit": audit_v2_policy()}, indent=2))


def _cmd_vs_arena(args: argparse.Namespace) -> None:
    import play_match

    audit = audit_v2_policy()
    arena_dir = Path(args.arena_dir).resolve()
    discovered = play_match.discover_arena_bots(arena_dir)

    selected = (
        {tok.strip().lower() for tok in args.bots.split(",") if tok.strip()}
        if args.bots
        else None
    )
    opponents = []
    for b in discovered:
        if selected and b["folder"].lower() not in selected and b["name"].lower() not in selected:
            continue
        if b["runnable"]:
            opponents.append(b)
        else:
            print(f"Skipping {b['folder']}: {b['reason']}")

    if not opponents:
        raise RuntimeError(f"No runnable bots matched in {arena_dir}.")

    t0 = time.time()
    map_list = play_match._resolve_maps(args.maps)
    my_races = play_match._parse_races(args.races)
    workers = max(1, int(args.workers))
    replay_dir = Path(args.replay_dir).resolve() if args.replay_dir else None
    if replay_dir:
        replay_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir).resolve() if args.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    my_name = args.name
    print(
        f"StandaloneV2: {my_name} (params={audit['param_count']}/{audit['param_budget']}, "
        f"sha256={audit['policy_sha256']})"
    )
    print("Opponents: " + ", ".join(f"{o['name']} ({o['race'].name})" for o in opponents))
    print(
        f"Maps: {', '.join(map_list)} | Workers: {workers}"
        + (" | Small window: ON" if args.small_window else "")
        + (f" | GameStep: {args.game_step}" if args.game_step else "")
    )

    with tempfile.TemporaryDirectory(prefix="standalone_v2_arena_") as tmp_str:
        tmp_dir = Path(tmp_str)
        jobs: list[dict[str, Any]] = []
        meta: list[dict[str, Any]] = []
        game_idx = 0
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

        for opp in opponents:
            opp_name = opp["name"]
            opp_race = opp["race"]
            for map_name in map_list:
                for r_me in my_races:
                    for _ in range(args.games):
                        game_idx += 1
                        tel_me = tmp_dir / f"g{game_idx}_v2.json"
                        replay_path = (
                            replay_dir
                            / f"{ts}_g{game_idx:02d}_{play_match._sanitize_filename(map_name)}_{play_match._sanitize_filename(my_name)}_vs_{play_match._sanitize_filename(opp_name)}.SC2Replay"
                            if replay_dir
                            else None
                        )
                        log_me = (
                            log_dir / f"{ts}_g{game_idx:02d}_{play_match._sanitize_filename(my_name)}.log"
                            if log_dir
                            else None
                        )
                        log_opp = (
                            log_dir / f"{ts}_g{game_idx:02d}_{play_match._sanitize_filename(opp_name)}.log"
                            if log_dir
                            else None
                        )
                        v2_cmd = _make_v2_cmd(
                            race=r_me,
                            name=my_name,
                            use_disk_history=args.use_disk_history,
                            telemetry_out=tel_me,
                            forced_opening=args.opening,
                            save_replay_as=replay_path,
                            opponent_id=opp_name,
                            game_step=args.game_step,
                        )
                        if opp["kind"] == "python":
                            pb_spec: dict[str, Any] = {
                                "type": "ext_py",
                                "opp_dir": str(opp["dir"]),
                                "script": opp["script"],
                                "race": opp_race.name,
                                "name": opp_name,
                                "stdout_log": str(log_opp) if log_opp else None,
                            }
                        else:
                            pb_spec = {
                                "type": "ext_cmd",
                                "opp_dir": str(opp["dir"]),
                                "cmd": list(opp["cmd"]),
                                "race": opp_race.name,
                                "name": opp_name,
                                "stdout_log": str(log_opp) if log_opp else None,
                            }
                        jobs.append(
                            {
                                "kind": "ext",
                                "map": map_name,
                                "realtime": args.realtime,
                                "time_limit": args.time_limit or None,
                                "random_seed": (
                                    args.seed + game_idx - 1
                                    if args.seed is not None
                                    else None
                                ),
                                "small_window": args.small_window,
                                "game_step": args.game_step,
                                "player_a": {
                                    "type": "cmd",
                                    "cwd": str(REPO_ROOT),
                                    "cmd": v2_cmd,
                                    "race": r_me.name,
                                    "name": my_name,
                                    "telemetry_out": str(tel_me),
                                    "stdout_log": str(log_me) if log_me else None,
                                },
                                "player_b": pb_spec,
                            }
                        )
                        meta.append(
                            {
                                "opp_name": opp_name,
                                "map": map_name,
                                "race_me": r_me,
                                "race_opp": opp_race,
                                "replay": str(replay_path) if replay_path else None,
                            }
                        )

        print(f"Launching {len(jobs)} Arena match(es) with {workers} worker(s)...")
        labels = [
            f"{m['map']}: {my_name} ({m['race_me'].name}) vs {m['opp_name']} ({m['race_opp'].name})"
            for m in meta
        ]
        raw_results = play_match._run_match_jobs(
            jobs, labels, tmp_dir=tmp_dir, workers=workers
        )

        records_by_opp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_records: list[dict[str, Any]] = []
        for out, m in zip(raw_results, meta):
            if out is None:
                continue
            res_a = out["result_a"]
            res_b = out["result_b"]
            t_me = out.get("telemetry_a") or {}
            actual_ra = t_me.get("actual_race") or m["race_me"].name
            actual_rb = t_me.get("enemy_race") or m["race_opp"].name
            char_a = actual_ra[0].upper()
            char_b = actual_rb[0].upper()
            rec = {
                "opponent": m["opp_name"],
                "map": m["map"],
                "matchup": f"{char_a}v{char_b}",
                "race_a": actual_ra,
                "race_b": actual_rb,
                "result_a": res_a,
                "result_b": res_b,
                "opening_a": t_me.get("chosen_opening"),
                "opening_b": None,
                "duration_sec": round(float(t_me.get("duration_sec") or 0.0), 1),
                "replay": m["replay"] if m["replay"] and Path(m["replay"]).exists() else None,
                "telemetry_a": t_me,
            }
            records_by_opp[m["opp_name"]].append(rec)
            all_records.append(rec)

    for opp_name, recs in records_by_opp.items():
        s = play_match._summarize_series(my_name, opp_name, recs)
        play_match._print_scorecard(s)
        _print_v2_telemetry_totals(recs)

    if args.save_report:
        overall = play_match._summarize_series(my_name, "ArenaGauntlet", all_records)
        overall["audit"] = audit
        overall["elapsed_sec"] = round(time.time() - t0, 1)
        out = Path(args.save_report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(overall, indent=2), encoding="utf-8")
        print(f"Saved report to: {out.resolve()}")


def _cmd_vs_v1(args: argparse.Namespace) -> None:
    """Head-to-head match: StandaloneV2Bot vs untouched v1 (`bot/iwsp_policy.py` or snapshot)."""
    import play_match

    v2_root = Path(args.v2_root).resolve() if getattr(args, "v2_root", None) else REPO_ROOT
    if not (v2_root / "standalone_v2" / "run.py").is_file():
        raise FileNotFoundError(
            f"--v2-root does not contain standalone_v2/run.py: {v2_root}"
        )
    v2_b_root = (
        Path(args.v2_b_root).resolve() if getattr(args, "v2_b_root", None) else None
    )
    if v2_b_root is not None and not (v2_b_root / "standalone_v2" / "run.py").is_file():
        raise FileNotFoundError(
            f"--v2-b-root does not contain standalone_v2/run.py: {v2_b_root}"
        )
    audit = audit_v2_policy()
    t0 = time.time()
    map_list = play_match._resolve_maps(args.maps)
    races_v2 = play_match._parse_races(args.races_v2)
    races_v1 = play_match._parse_races(args.races_v1)
    workers = max(1, int(args.workers))
    replay_dir = Path(args.replay_dir).resolve() if args.replay_dir else None
    if replay_dir:
        replay_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir).resolve() if args.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="standalone_v2_vs_v1_") as tmp_str:
        tmp_dir = Path(tmp_str)
        v1_path, v1_label, v1_sha = play_match._materialize_policy(
            args.v1_policy, tmp_dir, "v1_policy"
        )
        play_match.load_iwsp_policy_from_file(v1_path)

        name_v2 = args.name_v2
        name_v1 = args.name_v1 or (v2_b_root.name if v2_b_root is not None else f"v1_{v1_label}")
        print(
            f"Player A (v2): {name_v2} (root={v2_root.name}, params={audit['param_count']}/{audit['param_budget']}, "
            f"sha256={audit['policy_sha256']})"
        )
        if v2_b_root is not None:
            print(f"Player B (v2): {name_v1} (root={v2_b_root})")
        else:
            print(f"Player B (v1): {name_v1} ({args.v1_policy}, sha256={v1_sha})")
        print(
            f"Maps: {', '.join(map_list)} | Workers: {workers}"
            + (" | Small window: ON" if args.small_window else "")
            + (f" | GameStep: {args.game_step}" if args.game_step else "")
        )

        jobs: list[dict[str, Any]] = []
        meta: list[dict[str, Any]] = []
        game_idx = 0
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

        for map_name in map_list:
            for r2 in races_v2:
                for r1 in races_v1:
                    for _ in range(args.games):
                        game_idx += 1
                        tel_v2 = tmp_dir / f"g{game_idx}_v2.json"
                        tel_v1 = tmp_dir / f"g{game_idx}_v1.json"
                        replay_path = (
                            replay_dir
                            / f"{ts}_g{game_idx:02d}_{play_match._sanitize_filename(map_name)}_{play_match._sanitize_filename(name_v2)}_vs_{play_match._sanitize_filename(name_v1)}.SC2Replay"
                            if replay_dir
                            else None
                        )
                        log_v2 = (
                            log_dir / f"{ts}_g{game_idx:02d}_{play_match._sanitize_filename(name_v2)}.log"
                            if log_dir
                            else None
                        )
                        log_v1 = (
                            log_dir / f"{ts}_g{game_idx:02d}_{play_match._sanitize_filename(name_v1)}.log"
                            if log_dir
                            else None
                        )
                        v2_cmd = _make_v2_cmd(
                            race=r2,
                            name=name_v2,
                            use_disk_history=args.use_disk_history,
                            telemetry_out=tel_v2,
                            forced_opening=args.opening,
                            save_replay_as=replay_path,
                            opponent_id=name_v1,
                            game_step=args.game_step,
                            v2_root=v2_root,
                        )
                        replay_path_b = (
                            replay_path.with_suffix(".b.SC2Replay")
                            if replay_path is not None
                            else None
                        )
                        if v2_b_root is not None:
                            v2_b_cmd = _make_v2_cmd(
                                race=r1,
                                name=name_v1,
                                use_disk_history=args.use_disk_history,
                                telemetry_out=tel_v1,
                                forced_opening=None,
                                save_replay_as=replay_path_b,
                                opponent_id=name_v2,
                                game_step=args.game_step,
                                v2_root=v2_b_root,
                            )
                            player_b_spec: dict[str, Any] = {
                                "type": "cmd",
                                "cwd": str(v2_b_root),
                                "opp_dir": str(v2_b_root),
                                "cmd": v2_b_cmd,
                                "race": r1.name,
                                "name": name_v1,
                                "telemetry_out": str(tel_v1),
                                "stdout_log": str(log_v1) if log_v1 else None,
                            }
                        else:
                            player_b_spec = {
                                "type": "local",
                                "policy": str(v1_path),
                                "race": r1.name,
                                "name": name_v1,
                                "use_disk_history": args.use_disk_history,
                                "telemetry_out": str(tel_v1),
                                "replay": None,
                                "opponent_id": name_v2,
                                "stdout_log": str(log_v1) if log_v1 else None,
                            }
                        jobs.append(
                            {
                                "kind": "pvp",
                                "map": map_name,
                                "realtime": args.realtime,
                                "time_limit": args.time_limit or None,
                                "random_seed": (
                                    args.seed + game_idx - 1
                                    if args.seed is not None
                                    else None
                                ),
                                "small_window": args.small_window,
                                "game_step": args.game_step,
                                "player_a": {
                                    "type": "cmd",
                                    "cwd": str(v2_root),
                                    "cmd": v2_cmd,
                                    "race": r2.name,
                                    "name": name_v2,
                                    "telemetry_out": str(tel_v2),
                                    "stdout_log": str(log_v2) if log_v2 else None,
                                },
                                "player_b": player_b_spec,
                            }
                        )
                        meta.append(
                            {
                                "map": map_name,
                                "r2": r2,
                                "r1": r1,
                                "replay": str(replay_path) if replay_path else None,
                                "replay_b": str(replay_path_b) if replay_path_b else None,
                            }
                        )

        print(f"Launching {len(jobs)} v2-vs-v1 match(es) with {workers} worker(s)...")
        labels = [
            f"{m['map']}: {name_v2} ({m['r2'].name}) vs {name_v1} ({m['r1'].name})"
            for m in meta
        ]
        raw_results = play_match._run_match_jobs(
            jobs, labels, tmp_dir=tmp_dir, workers=workers
        )

        records: list[dict[str, Any]] = []
        for out, m in zip(raw_results, meta):
            if out is None:
                continue
            res_a = out["result_a"]
            res_b = out["result_b"]
            t_a = out.get("telemetry_a") or {}
            t_b = out.get("telemetry_b") or {}
            actual_ra = t_a.get("actual_race") or m["r2"].name
            actual_rb = t_b.get("actual_race") or m["r1"].name
            dur = max(
                float(t_a.get("duration_sec") or 0.0),
                float(t_b.get("duration_sec") or 0.0),
            )
            rp_main = Path(m["replay"]) if m["replay"] else None
            rp_b = Path(m["replay_b"]) if m.get("replay_b") else None
            if rp_main and rp_b and rp_b.exists():
                if not rp_main.exists():
                    try:
                        rp_b.replace(rp_main)
                    except Exception:
                        pass
                else:
                    try:
                        rp_b.unlink()
                    except Exception:
                        pass
            records.append(
                {
                    "map": m["map"],
                    "matchup": f"{actual_ra[0].upper()}v{actual_rb[0].upper()}",
                    "race_a": actual_ra,
                    "race_b": actual_rb,
                    "result_a": res_a,
                    "result_b": res_b,
                    "opening_a": t_a.get("chosen_opening"),
                    "opening_b": t_b.get("chosen_opening"),
                    "duration_sec": round(dur, 1),
                    "replay": str(rp_main) if rp_main and rp_main.exists() else None,
                    "telemetry_a": t_a,
                    "telemetry_b": t_b,
                }
            )

    summary = play_match._summarize_series(name_v2, name_v1, records)
    summary["audit_v2"] = audit
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    play_match._print_scorecard(summary)
    _print_v2_telemetry_totals(records)

    if args.save_report:
        out = Path(args.save_report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved report to: {out.resolve()}")


def _cmd_vs_ai(args: argparse.Namespace) -> None:
    import play_match

    os.chdir(REPO_ROOT)
    my_race = play_match._parse_race(args.race)
    opp_race = play_match._parse_race(args.opp_race)
    difficulty = Difficulty[args.difficulty]
    map_name = args.map or play_match._resolve_maps(None)[0]

    bot_instance = StandaloneV2Bot(
        game_step_override=args.game_step,
        ignore_disk_history=not args.use_disk_history,
        forced_opening=args.opening,
    )
    print(f"StandaloneV2 ({my_race.name}) vs Computer ({opp_race.name}, {difficulty.name}) on {map_name}")
    result = run_game(
        maps.get(map_name),
        [
            Bot(my_race, bot_instance, "StandaloneV2"),
            Computer(opp_race, difficulty),
        ],
        realtime=args.realtime,
        save_replay_as=str(Path(args.replay).resolve()) if args.replay else None,
    )
    tel = _extract_v2_telemetry(bot_instance, result if isinstance(result, Result) else None)
    print(json.dumps(tel, indent=2))


def _add_exec_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent matches to run in parallel (default: 1; try 2 for Arena/v1 on 16GB RAM).",
    )
    p.add_argument(
        "--small-window",
        action="store_true",
        help="Launch SC2 in compact 640x480 tiled windows.",
    )
    p.add_argument(
        "--game-step",
        type=int,
        default=None,
        help="Override config.yml GameStep for StandaloneV2Bot (e.g. 4 for ~2x faster screening; default: 2).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional base random seed for reproducible games.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone v2 Reactive iWSP StarCraft II Bot runner."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Verify IWSPPolicyV2 parameter budget & constraints.")
    p_audit.set_defaults(func=_cmd_audit)

    p_arena = sub.add_parser("vs-arena", help="Pit StandaloneV2Bot against downloaded AI Arena bots.")
    p_arena.add_argument("--arena-dir", default=str(REPO_ROOT.parent / "Arena"))
    p_arena.add_argument("--bots", default=None, help="Comma-separated filter (e.g. SmoothBrain,Thssprtssbt).")
    p_arena.add_argument("--races", default="Random", help="Your races: P,T,Z,R.")
    p_arena.add_argument("--name", default="StandaloneV2")
    p_arena.add_argument("--opening", default=None, help="Optional opening override (e.g. ProxyZealot).")
    p_arena.add_argument("--maps", default=None)
    p_arena.add_argument("--games", type=int, default=1)
    p_arena.add_argument("--realtime", action="store_true")
    p_arena.add_argument("--time-limit", type=int, default=1800)
    p_arena.add_argument("--replay-dir", default=None)
    p_arena.add_argument("--log-dir", default=None)
    p_arena.add_argument("--save-report", default=None)
    p_arena.add_argument("--use-disk-history", action="store_true")
    _add_exec_flags(p_arena)
    p_arena.set_defaults(func=_cmd_vs_arena)

    p_v1 = sub.add_parser("vs-v1", help="Pit StandaloneV2Bot head-to-head against prior v1 bot or another v2 snapshot.")
    p_v1.add_argument("--v2-root", default=None, help="Optional alternate StandaloneV2 root directory for Player A.")
    p_v1.add_argument("--v2-b-root", default=None, help="Optional StandaloneV2 root directory for Player B (e.g. baseline_stand_orig for v2-vs-v2 H2H).")
    p_v1.add_argument("--v1-policy", default="bot/iwsp_policy.py")
    p_v1.add_argument("--races-v2", default="Random")
    p_v1.add_argument("--races-v1", default="Random")
    p_v1.add_argument("--name-v2", default="StandaloneV2")
    p_v1.add_argument("--name-v1", default=None)
    p_v1.add_argument("--opening", default=None, help="Optional opening override for v2.")
    p_v1.add_argument("--maps", default=None)
    p_v1.add_argument("--games", type=int, default=1)
    p_v1.add_argument("--realtime", action="store_true")
    p_v1.add_argument("--time-limit", type=int, default=1800)
    p_v1.add_argument("--replay-dir", default=None)
    p_v1.add_argument("--log-dir", default=None)
    p_v1.add_argument("--save-report", default=None)
    p_v1.add_argument("--use-disk-history", action="store_true")
    _add_exec_flags(p_v1)
    p_v1.set_defaults(func=_cmd_vs_v1)

    p_ai = sub.add_parser("vs-ai", help="Run a single game of StandaloneV2Bot vs built-in SC2 AI.")
    p_ai.add_argument("--race", default="Random")
    p_ai.add_argument("--opp-race", default="Random")
    p_ai.add_argument("--difficulty", default="CheatInsane")
    p_ai.add_argument("--map", default=None)
    p_ai.add_argument("--opening", default=None)
    p_ai.add_argument("--game-step", type=int, default=None)
    p_ai.add_argument("--realtime", action="store_true")
    p_ai.add_argument("--replay", default=None)
    p_ai.add_argument("--use-disk-history", action="store_true")
    p_ai.set_defaults(func=_cmd_vs_ai)

    return parser


def main() -> None:
    if "--LadderServer" in sys.argv:
        _run_ladder_worker(sys.argv[1:])
        return

    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
