# scripts/build_features.py

from __future__ import annotations

import argparse
from typing import Iterable, List

import pandas as pd


BASE_COLS = ["gold_diff", "xp_diff", "kill_diff", "dragon_diff", "tower_diff", "herald_diff", "baron_diff"]


def _pick_at_minutes(df: pd.DataFrame, minutes: List[int], cols: List[str]) -> pd.DataFrame:
    """Return wide features: for each col, value at each requested minute (ffill per match)."""
    d = df.sort_values(["matchId", "minute"]).copy()
    d[cols] = d.groupby("matchId", sort=False)[cols].ffill()
    keep = d[d["minute"].isin(minutes)][["matchId", "minute"] + cols]
    wide = keep.pivot(index="matchId", columns="minute", values=cols)
    wide.columns = [f"{c}_t{int(m)}" for c, m in wide.columns]
    return wide.reset_index()


def _window_stats(df: pd.DataFrame, window_end: int, cols: List[str]) -> pd.DataFrame:
    """Return features over minutes [0..window_end]: mean and last-first slope for each col."""
    d = df[df["minute"] <= window_end].sort_values(["matchId", "minute"]).copy()
    d[cols] = d.groupby("matchId", sort=False)[cols].ffill()

    g = d.groupby("matchId", sort=False)

    means = g[cols].mean().add_suffix(f"_mean_0_{window_end}")
    first = g.nth(0)[cols].add_suffix(f"_first_0_{window_end}")
    last = g.nth(-1)[cols].add_suffix(f"_last_0_{window_end}")

    slopes = (last.values - first.values) / max(window_end, 1)
    slopes = pd.DataFrame(slopes, index=means.index, columns=[c.replace(f"_last_0_{window_end}", f"_slope_0_{window_end}") for c in last.columns])

    out = pd.concat([means, slopes], axis=1).reset_index()
    return out


def build_features(
    minute_csv: str,
    output_csv: str,
    snapshot_minutes: Iterable[int],
    window_ends: Iterable[int],
) -> None:
    """Read minute-level CSV and write match-level feature CSV."""
    df = pd.read_csv(minute_csv)

    needed = {"matchId", "minute", "winner_blue", *BASE_COLS}
    missing = sorted(list(needed - set(df.columns)))
    if missing:
        raise ValueError(f"Missing columns in input CSV: {missing}")

    df = df.sort_values(["matchId", "minute"])
    labels = df.groupby("matchId", sort=False)["winner_blue"].last().rename("winner_blue").reset_index()

    snap_minutes = sorted({int(m) for m in snapshot_minutes})
    win_ends = sorted({int(w) for w in window_ends})

    feats = []

    if snap_minutes:
        feats.append(_pick_at_minutes(df, snap_minutes, BASE_COLS))

    for w in win_ends:
        feats.append(_window_stats(df, w, BASE_COLS))

    if feats:
        X = feats[0]
        for f in feats[1:]:
            X = X.merge(f, on="matchId", how="inner")
    else:
        X = df[["matchId"]].drop_duplicates()

    out = labels.merge(X, on="matchId", how="inner")
    out.to_csv(output_csv, index=False)


def main() -> None:
    """CLI entrypoint to build match-level features from minute-level diffs."""
    p = argparse.ArgumentParser()
    p.add_argument("--input-csv", default="matches_minute_granulated.csv")
    p.add_argument("--output-csv", default="matches_features.csv")
    p.add_argument("--snapshots", default="5,10,15", help="Comma-separated minutes, e.g. 5,10,15")
    p.add_argument("--windows", default="10,15", help="Comma-separated window ends, e.g. 10,15")
    args = p.parse_args()

    snapshots = [int(x) for x in args.snapshots.split(",") if x.strip() != ""]
    windows = [int(x) for x in args.windows.split(",") if x.strip() != ""]

    build_features(
        minute_csv=args.input_csv,
        output_csv=args.output_csv,
        snapshot_minutes=snapshots,
        window_ends=windows,
    )


if __name__ == "__main__":
    main()

