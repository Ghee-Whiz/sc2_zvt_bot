"""
scripts/summarize_macro_suite.py
Aggregates all `macro_verify.py` JSON outputs in a directory into a single
Markdown report (`SUITE_SUMMARY.md`) ranking the top knob values and live
`standalone-v2` / cheese-suite performance per race.

Usage:
  python3 scripts/summarize_macro_suite.py --dir /content/drive/MyDrive/sc2_colab/reports
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _score_record(rec: dict[str, Any]) -> float:
    f = rec.get("final") or {}
    if not rec.get("survived_5m"):
        return 0.0
    return (
        float(f.get("minerals_mined", 0.0))
        + float(f.get("gas_mined", 0.0))
        + 0.7 * float(f.get("army_value", 0.0))
        - 8.0 * float(f.get("supply_blocked_sec", 0.0))
        - 40.0 * float(f.get("workers_lost", 0.0))
    )


def summarize_dir(report_dir: Path, out_md: Path) -> str:
    json_files = sorted(
        p for p in report_dir.glob("*.json")
        if p.name != "macro_calibration.json"
    )
    lines: list[str] = [
        f"# SC2 Early-Game Macro Suite Summary (`{report_dir.name}`)",
        "",
        f"- **JSON Reports Aggregated**: `{len(json_files)}`",
        "",
    ]

    cal_path = report_dir / "macro_calibration.json"
    if cal_path.is_file():
        try:
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            lines.append(
                f"- **Empirical Calibration Fit**: `scale={cal.get('fitted_scale')}`, "
                f"`min_1_16={cal.get('mineral_rate_1_to_16')}`, "
                f"`gas_1_2={cal.get('gas_rate_1_to_2')}`"
            )
            lines.append("")
        except Exception:
            pass

    winner_rows: list[str] = []
    detail_sections: list[str] = []

    for jp in json_files:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            detail_sections.append(f"## {jp.name}\n\n_Parse error: {exc}_\n")
            continue

        records = data.get("records")
        if not isinstance(records, list) or not records:
            continue

        elapsed = data.get("elapsed_sec", 0)
        gpm = data.get("games_per_min", 0)
        map_name = data.get("map", "?")

        # Group by (race, knobs_tag) excluding step-confirmed duplicates for ranking,
        # while keeping step-confirmed rows visible in detail table
        by_race_tag: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            race = (rec.get("job") or {}).get("race", "?")
            tag = str(rec.get("knobs_tag", "default"))
            by_race_tag[(race, tag)].append(rec)

        races_present = sorted({r for r, _ in by_race_tag})
        sec: list[str] = [
            f"## {jp.stem}",
            f"- **Games**: `{len(records)}` | **Map**: `{map_name}` | "
            f"**Wall**: `{elapsed}s` (`{gpm}` games/min) | "
            f"**Fast restarts**: `{data.get('fast_restarts', 0)}`",
            "",
            "| Race | Variant / Opening | Games | Surv% | Avg Wrk | Avg WLst | Avg Min | Avg Gas | Avg Army | Avg BlkS | Score |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for race in races_present:
            tag_stats: list[tuple[float, str, str]] = []
            for (r, tag), recs in sorted(by_race_tag.items()):
                if r != race:
                    continue
                n = len(recs)
                surv = 100.0 * sum(1 for x in recs if x.get("survived_5m")) / n
                avg_w = sum((x.get("final") or {}).get("workers", 0) for x in recs) / n
                avg_wl = sum((x.get("final") or {}).get("workers_lost", 0) for x in recs) / n
                avg_m = sum((x.get("final") or {}).get("minerals_mined", 0) for x in recs) / n
                avg_g = sum((x.get("final") or {}).get("gas_mined", 0) for x in recs) / n
                avg_a = sum((x.get("final") or {}).get("army_value", 0) for x in recs) / n
                avg_b = sum((x.get("final") or {}).get("supply_blocked_sec", 0) for x in recs) / n
                avg_sc = sum(_score_record(x) for x in recs) / n
                row = (
                    f"| {race} | `{tag}` | {n} | {surv:.0f}% | {avg_w:.1f} | {avg_wl:.1f} | "
                    f"{avg_m:.0f} | {avg_g:.0f} | {avg_a:.0f} | {avg_b:.1f}s | **{avg_sc:.0f}** |"
                )
                tag_stats.append((avg_sc, tag, row))

            tag_stats.sort(key=lambda t: t[0], reverse=True)
            for _, _, row in tag_stats:
                sec.append(row)

            # Record best non-@step winner for executive summary table
            base_cands = [t for t in tag_stats if "@step" not in t[1]]
            top = base_cands[0] if base_cands else (tag_stats[0] if tag_stats else None)
            if top is not None:
                best_sc, best_tag, _ = top
                recs = by_race_tag[(race, best_tag)]
                n = len(recs)
                surv = 100.0 * sum(1 for x in recs if x.get("survived_5m")) / n
                avg_w = sum((x.get("final") or {}).get("workers", 0) for x in recs) / n
                avg_m = sum((x.get("final") or {}).get("minerals_mined", 0) for x in recs) / n
                avg_a = sum((x.get("final") or {}).get("army_value", 0) for x in recs) / n
                winner_rows.append(
                    f"| `{jp.stem}` | {race} | **`{best_tag}`** | {surv:.0f}% ({n}g) | "
                    f"{avg_w:.1f} | {avg_m:.0f} | {avg_a:.0f} | {best_sc:.0f} |"
                )

        sec.append("")
        detail_sections.append("\n".join(sec))

    if winner_rows:
        lines.extend([
            "## Executive Winners Table",
            "",
            "| Experiment | Race | Top Variant | Surv% | Avg Wrk | Avg Min | Avg Army | Score |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            *winner_rows,
            "",
        ])

    lines.extend(detail_sections)
    md_text = "\n".join(lines).rstrip() + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    return md_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a macro_verify.py test suite directory.")
    parser.add_argument("--dir", required=True, help="Directory containing macro_verify JSON reports.")
    parser.add_argument("--out", default=None, help="Output Markdown path (default: <dir>/SUITE_SUMMARY.md).")
    args = parser.parse_args()
    d = Path(args.dir)
    out = Path(args.out) if args.out else (d / "SUITE_SUMMARY.md")
    summarize_dir(d, out)
    print(f"[OK] Wrote suite summary -> {out}")


if __name__ == "__main__":
    main()
