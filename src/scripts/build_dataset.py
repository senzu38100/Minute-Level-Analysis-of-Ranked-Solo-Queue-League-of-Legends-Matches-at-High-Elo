# scripts/build_dataset.py

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

import pandas as pd


COLUMNS = [
    "matchId",
    "minute",
    "winner_blue",
    "gold_diff",
    "xp_diff",
    "kill_diff",
    "dragon_diff",
    "tower_diff",
    "herald_diff",
    "baron_diff",
]


def _extract_winner(frames: List[Dict[str, Any]]) -> Optional[int]:
    """Return winningTeam (100/200) from the last frame GAME_END event, else None."""
    if not frames:
        return None
    events = frames[-1].get("events") or []
    for ev in events:
        if ev.get("type") == "GAME_END":
            w = ev.get("winningTeam")
            return int(w) if w in (100, 200) else None
    return None


def parse_match_minute_by_minute(json_path: str) -> List[Dict[str, Any]]:
    """Parse one Riot timeline JSON into minute-level rows (one row per frame/minute)."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        frames = data["info"]["frames"]
        match_id = data["metadata"]["matchId"]

        winner = _extract_winner(frames)
        if winner is None:
            return []

        blue_kills = red_kills = 0
        blue_dragons = red_dragons = 0
        blue_towers = red_towers = 0
        blue_heralds = red_heralds = 0
        blue_barons = red_barons = 0

        rows: List[Dict[str, Any]] = []

        for minute, frame in enumerate(frames):
            for ev in frame.get("events") or []:
                ev_type = ev.get("type")

                if ev_type == "CHAMPION_KILL":
                    killer = int(ev.get("killerId", 0) or 0)
                    if 1 <= killer <= 5:
                        blue_kills += 1
                    elif 6 <= killer <= 10:
                        red_kills += 1

                elif ev_type == "ELITE_MONSTER_KILL":
                    killer = int(ev.get("killerId", 0) or 0)
                    m_type = ev.get("monsterType")
                    if m_type == "DRAGON":
                        if 1 <= killer <= 5:
                            blue_dragons += 1
                        elif 6 <= killer <= 10:
                            red_dragons += 1
                    elif m_type == "RIFTHERALD":
                        if 1 <= killer <= 5:
                            blue_heralds += 1
                        elif 6 <= killer <= 10:
                            red_heralds += 1
                    elif m_type == "BARON_NASHOR":
                        if 1 <= killer <= 5:
                            blue_barons += 1
                        elif 6 <= killer <= 10:
                            red_barons += 1

                elif ev_type == "BUILDING_KILL" and ev.get("buildingType") == "TOWER_BUILDING":
                    team_id = ev.get("teamId")
                    if team_id == 200:
                        blue_towers += 1
                    elif team_id == 100:
                        red_towers += 1

            p_frames = frame.get("participantFrames") or {}
            blue_gold = sum(int(p_frames.get(str(i), {}).get("totalGold", 0) or 0) for i in range(1, 6))
            red_gold = sum(int(p_frames.get(str(i), {}).get("totalGold", 0) or 0) for i in range(6, 11))
            blue_xp = sum(int(p_frames.get(str(i), {}).get("xp", 0) or 0) for i in range(1, 6))
            red_xp = sum(int(p_frames.get(str(i), {}).get("xp", 0) or 0) for i in range(6, 11))

            rows.append(
                {
                    "matchId": match_id,
                    "minute": minute,
                    "winner_blue": 1 if winner == 100 else 0,
                    "gold_diff": blue_gold - red_gold,
                    "xp_diff": blue_xp - red_xp,
                    "kill_diff": blue_kills - red_kills,
                    "dragon_diff": blue_dragons - red_dragons,
                    "tower_diff": blue_towers - red_towers,
                    "herald_diff": blue_heralds - red_heralds,
                    "baron_diff": blue_barons - red_barons,
                }
            )

        return rows
    except Exception:
        return []


def build_csv(input_dir: str, output_csv: str, jobs: int) -> None:
    """Read all .json files from input_dir, parse, and write a single CSV to output_csv."""
    files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.lower().endswith(".json") and os.path.isfile(os.path.join(input_dir, f))
    ]
    files.sort()

    all_rows: List[Dict[str, Any]] = []
    if jobs and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for rows in ex.map(parse_match_minute_by_minute, files):
                if rows:
                    all_rows.extend(rows)
    else:
        for fp in files:
            rows = parse_match_minute_by_minute(fp)
            if rows:
                all_rows.extend(rows)

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    df.to_csv(output_csv, index=False)


def main() -> None:
    """CLI entrypoint for building the minute-granulated matches CSV."""
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="matches_timeline")
    p.add_argument("--output-csv", default="matches_minute_granulated.csv")
    p.add_argument("--jobs", type=int, default=0)
    args = p.parse_args()

    build_csv(args.input_dir, args.output_csv, args.jobs)


if __name__ == "__main__":
    main()

