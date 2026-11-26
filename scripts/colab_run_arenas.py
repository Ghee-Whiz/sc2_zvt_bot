#!/usr/bin/env python3
"""
scripts/colab_run_arenas.py
Clean, self-contained, from-scratch Google Colab runner for BOTH instant SC2 arenas:
  1. Tier 2 Combat Micro-Arena (`scripts/combat_arena.py` — 28 P+T+Z scenarios)
  2. Suite B Tactical & Micro Arena (`scripts/micro_arena.py` — 23 P+T+Z drills)

Handles everything automatically (and skips steps already done):
  - Mounts Google Drive (`/content/drive`) if inside Colab
  - Installs Blizzard Linux Headless SC2 4.10.0 to `/content/StarCraftII` (using
    Drive cache if present, else downloading) and links Maps + lowercase `maps/`
  - Provisions `/content/.venv312` (Python 3.12) + extracts fresh `.linux_vendor/`
    from `Stand.zip` so `sc2`, `ares`, `cython_extensions`, `map_analyzer`, and
    `sc2_helper` match the exact Linux ABI
  - Raises file-descriptor limit (`ulimit -n 65536`), runs import & map preflight
  - Runs BOTH arenas fresh (no stale `--resume` traps), writes `ARENAS_SUMMARY.md`
    + full tee'd log to Google Drive, flushes Drive, and disconnects the Colab runtime

Usage inside a fresh Google Colab cell (use `%run` so auto-disconnect works!):
    %cd /content/who-main
    %run scripts/colab_run_arenas.py

Optional flags:
    %run scripts/colab_run_arenas.py --dry-run --no-disconnect
    %run scripts/colab_run_arenas.py --only combat --combat-scenarios runby_fortress,tank_push_zvt
    %run scripts/colab_run_arenas.py --only micro --micro-races all --micro-repeats 3
    %run scripts/colab_run_arenas.py --out-dir /content/drive/MyDrive/sc2_colab/reports/arenas
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


SC2_DOWNLOAD_URL = "http://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip"
VENDOR_KEEP_PREFIXES = (
    "sc2/",
    "ares/",
    "cython_extensions/",
    "map_analyzer/",
    "sc2_helper/",
    "yaml/",
    "_yaml/",
    "loguru/",
)


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78, flush=True)


def _run_checked(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _sync_from_git(repo_root: Path, git_url: str, clone_dir: Path) -> None:
    _banner(f"0/6 Syncing Latest Bots & Scripts from Git ({git_url})")
    if (clone_dir / ".git").is_dir():
        _run_checked(["git", "-C", str(clone_dir), "fetch", "origin"])
        _run_checked(["git", "-C", str(clone_dir), "reset", "--hard", "origin/main"])
    else:
        if clone_dir.exists():
            shutil.rmtree(clone_dir)
        _run_checked(["git", "clone", "--depth", "1", git_url, str(clone_dir)])

    def _overlay_dir(src: Path, dst: Path) -> None:
        if not src.is_dir():
            return
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
        )
        print(f"[OK] Synced {src.relative_to(clone_dir)} -> {dst.relative_to(repo_root)}", flush=True)

    # Overlay each race sub-bot from its Stand*/current/ tree
    _overlay_dir(clone_dir / "StandTerran" / "current" / "bot" / "why", repo_root / "bot" / "why")
    _overlay_dir(clone_dir / "StandProtoss" / "current" / "bot" / "really", repo_root / "bot" / "really")
    _overlay_dir(clone_dir / "StandZerg" / "current" / "bot" / "what", repo_root / "bot" / "what")

    # Overlay standalone_v2 from the newest available Stand*/current/standalone_v2
    v2_candidates = [
        p / "current" / "standalone_v2"
        for p in (clone_dir / "StandTerran", clone_dir / "StandProtoss", clone_dir / "StandZerg")
        if (p / "current" / "standalone_v2").is_dir()
    ]
    if v2_candidates:
        newest_v2 = max(
            v2_candidates,
            key=lambda d: max((f.stat().st_mtime for f in d.rglob("*.py")), default=0.0),
        )
        _overlay_dir(newest_v2, repo_root / "standalone_v2")

    # Overlay race build YAMLs
    for yml in ("terran_builds.yml", "protoss_builds.yml", "zerg_builds.yml"):
        src_yml = clone_dir / yml
        if src_yml.is_file():
            shutil.copy2(src_yml, repo_root / yml)
            print(f"[OK] Synced {yml}", flush=True)

    # Overlay updated arena/suite scripts if present in git repo
    src_scripts = clone_dir / "scripts"
    if src_scripts.is_dir():
        dst_scripts = repo_root / "scripts"
        dst_scripts.mkdir(parents=True, exist_ok=True)
        n_sc = 0
        for f in src_scripts.iterdir():
            if f.is_file() and f.suffix in {".py", ".sh"}:
                shutil.copy2(f, dst_scripts / f.name)
                n_sc += 1
        print(f"[OK] Synced {n_sc} script(s) from {src_scripts.name}/", flush=True)


def _mount_drive_if_colab() -> bool:
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError:
        return False
    drive_root = Path("/content/drive/MyDrive")
    if not drive_root.is_dir():
        _banner("1/6 Mounting Google Drive")
        drive.mount("/content/drive")
    else:
        print("[OK] Google Drive already mounted at /content/drive/MyDrive", flush=True)
    return True


def _raise_fd_limit() -> None:
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(65536, hard) if hard > 0 else 65536
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            print(f"[OK] Raised RLIMIT_NOFILE: {soft} -> {target}", flush=True)
    except Exception as exc:
        print(f"[WARN] Could not raise RLIMIT_NOFILE: {exc}", flush=True)


def _ensure_sc2(sc2_dir: Path, drive_cache_dir: Path) -> None:
    _banner("2/6 Checking Linux Headless StarCraft II & Maps")
    has_sc2_bin = (sc2_dir / "Versions").is_dir() and any(
        (p / "SC2_x64").is_file()
        for p in (sc2_dir / "Versions").iterdir()
        if p.is_dir()
    )
    if not has_sc2_bin:
        sc2_zip = drive_cache_dir / "SC2.4.10.zip"
        local_zip = Path("/content/SC2.4.10.zip")
        if sc2_zip.is_file():
            print(f"[OK] Using cached SC2 archive from Drive: {sc2_zip}", flush=True)
            zip_to_use = sc2_zip
            cleanup_zip = False
        else:
            print(f"[INFO] Downloading Blizzard Linux Headless SC2 4.10.0 (~4 GB)...", flush=True)
            _run_checked(["curl", "-L", "--retry", "3", "-o", str(local_zip), SC2_DOWNLOAD_URL])
            zip_to_use = local_zip
            cleanup_zip = True

        extract_parent = sc2_dir.parent
        extract_parent.mkdir(parents=True, exist_ok=True)
        _run_checked(["unzip", "-q", "-P", "iagreetotheeula", "-o", str(zip_to_use), "-d", str(extract_parent)])
        if cleanup_zip and local_zip.is_file():
            local_zip.unlink()
    else:
        print(f"[OK] Linux Headless SC2 found at {sc2_dir}", flush=True)

    # Link any Drive maps into SC2/Maps and ensure lowercase SC2/maps symlink exists
    maps_upper = sc2_dir / "Maps"
    maps_upper.mkdir(parents=True, exist_ok=True)
    for src_maps in (
        drive_cache_dir / "Maps",
        drive_cache_dir / "maps",
        Path("/content/Maps"),
    ):
        if src_maps.is_dir():
            linked = 0
            for mf in src_maps.rglob("*.SC2Map"):
                if mf.name.startswith("._"):
                    continue
                dst = maps_upper / mf.name
                if not dst.exists():
                    try:
                        dst.symlink_to(mf)
                    except OSError:
                        shutil.copy2(mf, dst)
                    linked += 1
            if linked:
                print(f"[OK] Linked {linked} map(s) from {src_maps} -> {maps_upper}", flush=True)

    maps_lower = sc2_dir / "maps"
    if not maps_lower.exists():
        maps_lower.symlink_to(maps_upper)
        print(f"[OK] Created lowercase symlink {maps_lower} -> {maps_upper}", flush=True)
    elif maps_lower.is_dir() and not maps_lower.is_symlink():
        for mf in maps_upper.glob("*.SC2Map"):
            dst = maps_lower / mf.name
            if not dst.exists():
                try:
                    dst.symlink_to(mf)
                except OSError:
                    shutil.copy2(mf, dst)

    found_maps = sorted(
        p.stem for p in maps_upper.rglob("*.SC2Map") if not p.stem.startswith("._")
    )
    if not found_maps:
        raise RuntimeError(
            f"No .SC2Map files found under {maps_upper}. "
            f"Place at least one ladder map (e.g. AbyssalReefAIE.SC2Map) in {drive_cache_dir / 'Maps'}."
        )
    print(f"[OK] {len(found_maps)} map(s) ready (sample: {', '.join(found_maps[:5])})", flush=True)


def _ensure_venv_and_vendor(repo_root: Path, venv_dir: Path) -> Path:
    _banner("3/6 Ensuring Python 3.12 Venv & Fresh .linux_vendor")
    py_bin = venv_dir / "bin" / "python"

    # Rebuild venv if missing, broken (no pip), or wrong Python minor version (need 3.12 for AI Arena .so ABI)
    need_venv = not py_bin.is_file()
    if not need_venv:
        ver_chk = subprocess.run(
            [str(py_bin), "-c", "import sys, pip; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
        )
        ver = ver_chk.stdout.strip()
        if ver_chk.returncode != 0 or ver != "3.12":
            print(f"[INFO] Venv at {venv_dir} is invalid or Python '{ver}' (need 3.12 + pip); rebuilding...", flush=True)
            shutil.rmtree(venv_dir, ignore_errors=True)
            need_venv = True

    if need_venv:
        shutil.rmtree(venv_dir, ignore_errors=True)
        # Prefer `uv venv --python 3.12 --seed`: avoids Debian/Colab missing `python3.12-venv` ensurepip error!
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if not Path(uv_bin).is_file():
            print("[INFO] Installing uv for standalone Python 3.12 venv...", flush=True)
            _run_checked(["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
            uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if Path(uv_bin).is_file():
            _run_checked([uv_bin, "venv", "--python", "3.12", "--seed", str(venv_dir)])
        else:
            # Fallback to apt python3.12-venv + stdlib venv
            if shutil.which("apt-get"):
                subprocess.run(["apt-get", "update", "-qq"], check=False)
                subprocess.run(["apt-get", "install", "-y", "-qq", "python3.12-venv"], check=False)
            _run_checked(["python3.12", "-m", "venv", str(venv_dir)])

    # Check/install required runtime pip packages
    req_pkgs = ["burnysc2", "aiohttp", "numpy", "scipy", "pyyaml", "loguru", "portpicker", "mpyq"]
    chk = subprocess.run(
        [str(py_bin), "-c", "import aiohttp, numpy, scipy, yaml, loguru, portpicker, mpyq"],
        capture_output=True,
    )
    if chk.returncode != 0:
        print("[INFO] Installing Python dependencies into venv...", flush=True)
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if Path(uv_bin).is_file():
            _run_checked([uv_bin, "pip", "install", "--python", str(py_bin), "-q", *req_pkgs])
        else:
            _run_checked([str(py_bin), "-m", "pip", "install", "-q", "--upgrade", "pip"])
            _run_checked([str(py_bin), "-m", "pip", "install", "-q", *req_pkgs])
    else:
        print(f"[OK] Python 3.12 venv deps ready: {py_bin}", flush=True)

    # Extract fresh .linux_vendor from Stand.zip whenever missing or older than Stand.zip
    vendor_dir = repo_root / ".linux_vendor"
    donor_zip = repo_root / "Stand.zip"
    if not donor_zip.is_file():
        donor_zip = repo_root / "Deploy" / "Stand.zip"
    stamp_file = vendor_dir / ".stand_zip_mtime"

    if donor_zip.is_file():
        zip_mtime = str(int(donor_zip.stat().st_mtime))
        cur_mtime = stamp_file.read_text(encoding="utf-8").strip() if stamp_file.is_file() else ""
        has_sc2_vendor = (vendor_dir / "sc2" / "client.py").is_file() and (vendor_dir / "ares").is_dir()
        if not has_sc2_vendor or cur_mtime != zip_mtime:
            print(f"[INFO] Extracting Linux vendor packages from {donor_zip.name} -> {vendor_dir}...", flush=True)
            if vendor_dir.exists():
                shutil.rmtree(vendor_dir)
            vendor_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(donor_zip, "r") as zf:
                for item in zf.infolist():
                    if item.is_dir():
                        continue
                    if item.filename.startswith(VENDOR_KEEP_PREFIXES) and "__pycache__" not in item.filename:
                        out = vendor_dir / item.filename
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(zf.read(item.filename))
            stamp_file.write_text(zip_mtime, encoding="utf-8")
            print("[OK] Extracted fresh .linux_vendor/", flush=True)
        else:
            print("[OK] .linux_vendor/ is up to date with Stand.zip", flush=True)
    else:
        if not (vendor_dir / "sc2").is_dir():
            raise RuntimeError(f"Neither Stand.zip nor {vendor_dir}/sc2 exists in {repo_root}")
        print("[WARN] Stand.zip not found; using existing .linux_vendor/", flush=True)

    return py_bin


def _preflight_check(py_bin: Path, repo_root: Path, env: dict[str, str]) -> None:
    _banner("4/6 Preflight Import & Enum Verification")
    code = (
        "import sc2, ares, cython_extensions, map_analyzer, sc2_helper, portpicker\n"
        "from sc2.ids.ability_id import AbilityId\n"
        "assert hasattr(AbilityId, 'YAMATO_YAMATOGUN'), 'Missing YAMATO_YAMATOGUN'\n"
        "assert hasattr(AbilityId, 'STOP'), 'Missing STOP'\n"
        "print('[OK] Imports + sc2 path:', sc2.__file__)\n"
        "print('[OK] Ares path:', ares.__file__)\n"
    )
    _run_checked([str(py_bin), "-c", code], cwd=repo_root, env=env)


def _stream_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_fp,
) -> int:
    header = f"\n$ {' '.join(cmd)}\n"
    sys.stdout.write(header)
    sys.stdout.flush()
    log_fp.write(header)

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fp.write(line)
    return proc.wait()


def _write_combined_summary(out_dir: Path, combat_json: Path, micro_json: Path) -> Path:
    parts: list[str] = [
        f"# Instant SC2 Arenas Summary ({dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
    ]

    if combat_json.is_file():
        combat_md = combat_json.with_suffix(".md")
        try:
            cdata = json.loads(combat_json.read_text(encoding="utf-8"))
            rows = cdata.get("summary", [])
            n_pass = sum(1 for r in rows if r.get("passed", True))
            parts.append(f"## Arena 1: Tier 2 Combat Micro-Arena (`{n_pass}/{len(rows)}` PASS)\n")
            if combat_md.is_file():
                parts.append(combat_md.read_text(encoding="utf-8").strip() + "\n")
        except Exception as exc:
            parts.append(f"## Arena 1: Failed to parse {combat_json.name}: {exc}\n")

    if micro_json.is_file():
        micro_md = micro_json.with_suffix(".md")
        try:
            mdata = json.loads(micro_json.read_text(encoding="utf-8"))
            msum = mdata.get("summary", {})
            n_pass = sum(1 for s in msum.values() if float(s.get("pass_rate", 0.0)) >= 0.67)
            parts.append(f"## Arena 2: Suite B Tactical & Micro Arena (`{n_pass}/{len(msum)}` PASS)\n")
            if micro_md.is_file():
                parts.append(micro_md.read_text(encoding="utf-8").strip() + "\n")
        except Exception as exc:
            parts.append(f"## Arena 2: Failed to parse {micro_json.name}: {exc}\n")

    summary_path = out_dir / "ARENAS_SUMMARY.md"
    summary_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return summary_path


def _unassign_colab(sync_wait_sec: int = 10) -> None:
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print(f"\n[Colab] Syncing filesystem & waiting {sync_wait_sec}s for Google Drive flush...", flush=True)
        if hasattr(os, "sync"):
            os.sync()
        time.sleep(sync_wait_sec)
        print("[Colab] Disconnecting runtime via runtime.unassign()...", flush=True)
        runtime.unassign()
    except ImportError:
        print("\n[Colab] Not running inside Google Colab; skipping runtime.unassign().", flush=True)
    except Exception as exc:
        print(f"\n[Colab] Warning: runtime.unassign() failed: {exc}", file=sys.stderr, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean from-scratch Colab runner for combat_arena.py + micro_arena.py"
    )
    parser.add_argument(
        "--only",
        choices=["both", "combat", "micro"],
        default="both",
        help="Which arena(s) to run (default: both).",
    )
    parser.add_argument("--combat-races", default="all", help="combat_arena --race (default: all).")
    parser.add_argument("--combat-scenarios", default="all", help="combat_arena --scenarios (default: all).")
    parser.add_argument("--combat-rounds", type=int, default=5, help="combat_arena --rounds (default: 5).")
    parser.add_argument("--micro-races", default="all", help="micro_arena --races (default: all).")
    parser.add_argument("--micro-drills", default="all", help="micro_arena --drills (default: all).")
    parser.add_argument("--micro-repeats", type=int, default=3, help="micro_arena --repeats (default: 3).")
    parser.add_argument("--game-step", type=int, default=4, help="Game step for both arenas (default: 4).")
    parser.add_argument("--workers", type=int, default=0, help="Parallel SC2 workers (0 = auto vCPU).")
    parser.add_argument("--map", default=None, help="Optional explicit SC2 map name.")
    parser.add_argument(
        "--sc2-path",
        default=os.environ.get("SC2PATH", "/content/StarCraftII"),
        help="Linux Headless SC2 directory (default: /content/StarCraftII).",
    )
    parser.add_argument(
        "--venv",
        default="/content/.venv312",
        help="Python 3.12 virtualenv directory (default: /content/.venv312).",
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("OUT_DIR", "/content/drive/MyDrive/sc2_colab/reports/arenas_clean"),
        help="Output directory for JSON/MD reports & log.",
    )
    parser.add_argument(
        "--drive-cache",
        default="/content/drive/MyDrive/sc2_colab",
        help="Google Drive folder holding optional cached SC2.4.10.zip and Maps/.",
    )
    parser.add_argument(
        "--sync-git",
        default="",
        help="Optional GitHub repo URL (e.g. https://github.com/Ghee-Whiz/sc2_zvt_bot.git) to pull & overlay latest bots/scripts before running.",
    )
    parser.add_argument(
        "--git-dir",
        default="/content/sc2_zvt_bot",
        help="Local clone directory for --sync-git (default: /content/sc2_zvt_bot).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview scheduled fights without launching SC2.")
    parser.add_argument("--no-disconnect", action="store_true", help="Do not call runtime.unassign() at the end.")
    parser.add_argument("--skip-setup", action="store_true", help="Skip Drive mount, SC2 install, and venv checks.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)

    out_dir = Path(args.out_dir)
    sc2_dir = Path(args.sc2_path)
    venv_dir = Path(args.venv)
    drive_cache = Path(args.drive_cache)

    interrupted = False
    t_start = time.time()
    rc_combat = 0
    rc_micro = 0

    try:
        if args.sync_git:
            _sync_from_git(repo_root, args.sync_git, Path(args.git_dir))

        if not args.skip_setup:
            _mount_drive_if_colab()
            _raise_fd_limit()
            if not args.dry_run:
                _ensure_sc2(sc2_dir, drive_cache)
            py_bin = _ensure_venv_and_vendor(repo_root, venv_dir)
        else:
            _raise_fd_limit()
            py_bin = venv_dir / "bin" / "python"
            if not py_bin.is_file():
                py_bin = Path(sys.executable)

        env = os.environ.copy()
        env["SC2PATH"] = str(sc2_dir)
        env["SC2_NATIVE_LINUX"] = "1"
        vendor_str = str(repo_root / ".linux_vendor")
        sep = os.pathsep
        env["PYTHONPATH"] = f"{vendor_str}{sep}{repo_root}" + (
            f"{sep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
        )

        _preflight_check(py_bin, repo_root, env)

        out_dir.mkdir(parents=True, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = out_dir / f"arenas_run_{ts}.log"
        combat_json = out_dir / "14_combat_arena_all.json"
        micro_json = out_dir / "15_micro_arena_all.json"

        _banner(f"5/6 Running Instant Arenas (mode={args.only}, step={args.game_step}, workers={args.workers})")
        print(f" Repo    : {repo_root}")
        print(f" Python  : {py_bin}")
        print(f" SC2PATH : {sc2_dir}")
        print(f" Out Dir : {out_dir}")
        print(f" Log     : {log_path}", flush=True)

        with log_path.open("w", encoding="utf-8", buffering=1) as log_fp:
            if args.only in ("both", "combat"):
                cmd_combat = [
                    str(py_bin),
                    "scripts/combat_arena.py",
                    "--race", args.combat_races,
                    "--scenarios", args.combat_scenarios,
                    "--rounds", str(args.combat_rounds),
                    "--workers", str(args.workers),
                    "--game-step", str(args.game_step),
                    "--out", str(combat_json),
                ]
                if args.map:
                    cmd_combat.extend(["--map", args.map])
                if args.dry_run:
                    cmd_combat.append("--dry-run")
                t0 = time.time()
                rc_combat = _stream_cmd(cmd_combat, cwd=repo_root, env=env, log_fp=log_fp)
                print(f"\n>>> [ARENA 1: combat_arena] exit={rc_combat} ({time.time() - t0:.1f}s)", flush=True)

            if args.only in ("both", "micro"):
                cmd_micro = [
                    str(py_bin),
                    "scripts/micro_arena.py",
                    "--races", args.micro_races,
                    "--drills", args.micro_drills,
                    "--repeats", str(args.micro_repeats),
                    "--workers", str(args.workers),
                    "--game-step", str(args.game_step),
                    "--out", str(micro_json),
                ]
                if args.map:
                    cmd_micro.extend(["--map", args.map])
                if args.dry_run:
                    cmd_micro.append("--dry-run")
                t0 = time.time()
                rc_micro = _stream_cmd(cmd_micro, cwd=repo_root, env=env, log_fp=log_fp)
                print(f"\n>>> [ARENA 2: micro_arena] exit={rc_micro} ({time.time() - t0:.1f}s)", flush=True)

        if not args.dry_run:
            _banner("6/6 Writing Combined ARENAS_SUMMARY.md")
            summary_path = _write_combined_summary(out_dir, combat_json, micro_json)
            print(f"[OK] Summary : {summary_path}")
            print(f"[OK] Full log: {log_path}")
            print(f"[OK] Elapsed : {(time.time() - t_start) / 60.0:.1f} min", flush=True)

    except KeyboardInterrupt:
        interrupted = True
        print("\n[Interrupted] Ctrl+C received; NOT disconnecting Colab runtime.", flush=True)
        return 130
    finally:
        if not args.no_disconnect and not args.dry_run and not interrupted:
            _unassign_colab(sync_wait_sec=10)

    return 0 if (rc_combat == 0 and rc_micro == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
