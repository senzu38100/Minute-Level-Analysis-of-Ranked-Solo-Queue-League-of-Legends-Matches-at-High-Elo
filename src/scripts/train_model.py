# scripts/train_model.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class TrainOutputs:
    auc: float
    accuracy: float
    f1: float
    n_train: int
    n_test: int
    n_features: int


def load_features(csv_path: str, label_col: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Load match-level features and return X, y, and feature column names."""
    df = pd.read_csv(csv_path)
    if label_col not in df.columns:
        raise ValueError(f"Label column not found: {label_col}")
    drop = {"matchId", label_col}
    feature_cols = [c for c in df.columns if c not in drop]
    if not feature_cols:
        raise ValueError("No feature columns found.")
    X = df[feature_cols].astype(float)
    y = df[label_col].astype(int)
    return X, y, feature_cols


def train_and_eval(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    seed: int,
) -> Tuple[Pipeline, pd.DataFrame, TrainOutputs]:
    """Train a scaled logistic regression model and return model, test predictions, and metrics."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(max_iter=5000, solver="lbfgs")),
        ]
    )

    model.fit(X_tr, y_tr)
    y_prob = model.predict_proba(X_te)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    out = TrainOutputs(
        auc=float(roc_auc_score(y_te, y_prob)),
        accuracy=float(accuracy_score(y_te, y_pred)),
        f1=float(f1_score(y_te, y_pred)),
        n_train=int(len(y_tr)),
        n_test=int(len(y_te)),
        n_features=int(X.shape[1]),
    )

    preds = pd.DataFrame({"y_true": y_te.to_numpy(), "y_prob": y_prob})
    return model, preds, out


def main() -> None:
    """CLI entrypoint for training the final model and saving artifacts."""
    p = argparse.ArgumentParser()
    p.add_argument("--input-csv", default="matches_features.csv")
    p.add_argument("--label-col", default="winner_blue")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-out", default="model.joblib")
    p.add_argument("--preds-out", default="test_predictions.csv")
    p.add_argument("--metrics-out", default="train_metrics.json")
    args = p.parse_args()

    X, y, feature_cols = load_features(args.input_csv, args.label_col)
    model, preds, metrics = train_and_eval(X, y, test_size=args.test_size, seed=args.seed)

    joblib.dump(
        {"model": model, "feature_cols": feature_cols, "label_col": args.label_col, "seed": args.seed},
        args.model_out,
    )
    preds.to_csv(args.preds_out, index=False)
    pd.Series(metrics.__dict__).to_json(args.metrics_out, indent=2)


if __name__ == "__main__":
    main()
