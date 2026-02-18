# scripts/shap.py

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd


def load_model_bundle(model_path: str) -> Tuple[object, List[str], str]:
    """Load joblib bundle and return (model, feature_cols, label_col)."""
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["feature_cols"], bundle["label_col"]


def load_X(csv_path: str, feature_cols: List[str]) -> pd.DataFrame:
    """Load feature CSV and return X with the expected feature columns."""
    df = pd.read_csv(csv_path)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    return df[feature_cols].astype(float)


def compute_shap(
    model: object,
    X: pd.DataFrame,
    background_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SHAP values and base values for a binary classifier probability output."""
    import shap

    rng = np.random.default_rng(seed)
    n = len(X)
    bg_n = min(max(background_size, 1), n)
    bg_idx = rng.choice(n, size=bg_n, replace=False)
    background = X.iloc[bg_idx]

    explainer = shap.Explainer(model, background)
    exp = explainer(X)

    vals = exp.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    base = exp.base_values
    if isinstance(base, np.ndarray) and base.ndim > 1:
        base = base[:, 1]
    return np.asarray(vals, dtype=float), np.asarray(base, dtype=float)


def summarize_importance(shap_values: np.ndarray, feature_cols: List[str]) -> pd.DataFrame:
    """Compute mean(|SHAP|) per feature and return sorted dataframe."""
    imp = np.mean(np.abs(shap_values), axis=0)
    out = pd.DataFrame({"feature": feature_cols, "mean_abs_shap": imp})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def save_summary_plot(shap_values: np.ndarray, X: pd.DataFrame, out_path: str, max_display: int) -> None:
    """Save SHAP summary plot as an image file."""
    import matplotlib.pyplot as plt
    import shap

    shap.summary_plot(shap_values, X, show=False, max_display=max_display)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    """CLI entrypoint for generating SHAP artifacts from a trained model and feature CSV."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--features-csv", default="matches_features.csv")
    p.add_argument("--background-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shap-npy", default="shap_values.npy")
    p.add_argument("--importance-csv", default="shap_importance.csv")
    p.add_argument("--summary-plot", default="shap_summary.png")
    p.add_argument("--max-display", type=int, default=30)
    args = p.parse_args()

    model, feature_cols, _ = load_model_bundle(args.model)
    X = load_X(args.features_csv, feature_cols)

    shap_values, _ = compute_shap(model, X, background_size=args.background_size, seed=args.seed)
    np.save(args.shap_npy, shap_values)

    imp = summarize_importance(shap_values, feature_cols)
    imp.to_csv(args.importance_csv, index=False)

    save_summary_plot(shap_values, X, args.summary_plot, max_display=args.max_display)


if __name__ == "__main__":
    main()

