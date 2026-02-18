# scripts/run_temporal_baselines.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    feature_prefixes: Tuple[str, ...]


def _metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute AUC, accuracy, F1 using threshold 0.5."""
    y_pred = (y_prob >= 0.5).astype(int)
    out: Dict[str, float] = {}
    out["auc"] = float(roc_auc_score(y_true, y_prob))
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred))
    return out


def _select_columns(all_cols: List[str], prefixes: Tuple[str, ...]) -> List[str]:
    """Select columns whose name starts with any prefix in prefixes."""
    sel: List[str] = []
    for c in all_cols:
        for p in prefixes:
            if c.startswith(p):
                sel.append(c)
                break
    return sel


def run_cv(
    df: pd.DataFrame,
    label_col: str,
    feature_cols: List[str],
    n_splits: int,
    seed: int,
) -> Dict[str, float]:
    """Run stratified CV for a logistic regression baseline and return mean metrics."""
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[label_col].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    aucs, accs, f1s = [], [], []
    for tr, te in skf.split(X, y):
        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]

        model = Pipeline(
            steps=[
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                ("clf", LogisticRegression(max_iter=2000, solver="lbfgs")),
            ]
        )

        model.fit(X_tr, y_tr)
        y_prob = model.predict_proba(X_te)[:, 1]

        m = _metrics(y_te, y_prob)
        aucs.append(m["auc"])
        accs.append(m["accuracy"])
        f1s.append(m["f1"])

    return {
        "auc": float(np.mean(aucs)),
        "accuracy": float(np.mean(accs)),
        "f1": float(np.mean(f1s)),
    }


def build_baseline_specs() -> List[BaselineSpec]:
    """Define temporal baselines by selecting feature name prefixes."""
    return [
        BaselineSpec(name="snapshots_t5_10_15", feature_prefixes=("gold_diff_t", "xp_diff_t", "kill_diff_t", "dragon_diff_t", "tower_diff_t", "herald_diff_t", "baron_diff_t")),
        BaselineSpec(name="window_stats_0_10", feature_prefixes=("_mean_0_10", "_slope_0_10")),
        BaselineSpec(name="window_stats_0_15", feature_prefixes=("_mean_0_15", "_slope_0_15")),
        BaselineSpec(name="all_features", feature_prefixes=("",)),
    ]


def main() -> None:
    """CLI entrypoint to reproduce temporal baselines from matches_features.csv."""
    p = argparse.ArgumentParser()
    p.add_argument("--input-csv", default="matches_features.csv")
    p.add_argument("--label-col", default="winner_blue")
    p.add_argument("--out-csv", default="baseline_results.csv")
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)

    if args.label_col not in df.columns:
        raise ValueError(f"Label column not found: {args.label_col}")

    all_cols = [c for c in df.columns if c not in ("matchId", args.label_col)]

    specs = build_baseline_specs()
    rows = []

    for spec in specs:
        if spec.name == "all_features":
            feat_cols = all_cols
        else:
            feat_cols = _select_columns(all_cols, spec.feature_prefixes)

        feat_cols = [c for c in feat_cols if c not in ("matchId", args.label_col)]
        feat_cols = sorted(set(feat_cols))

        if not feat_cols:
            continue

        m = run_cv(df=df, label_col=args.label_col, feature_cols=feat_cols, n_splits=args.splits, seed=args.seed)
        rows.append(
            {
                "baseline": spec.name,
                "n_features": int(len(feat_cols)),
                "auc": m["auc"],
                "accuracy": m["accuracy"],
                "f1": m["f1"],
            }
        )

    out = pd.DataFrame(rows).sort_values("auc", ascending=False)
    out.to_csv(args.out_csv, index=False)


if __name__ == "__main__":
    main()
