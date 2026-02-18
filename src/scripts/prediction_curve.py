# scripts/prediction_curve.py

from __future__ import annotations

import argparse
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve


def load_predictions(preds_csv: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load y_true/y_prob arrays from a predictions CSV."""
    df = pd.read_csv(preds_csv)
    if "y_true" not in df.columns or "y_prob" not in df.columns:
        raise ValueError("preds CSV must contain columns: y_true, y_prob")
    y_true = df["y_true"].to_numpy(dtype=int)
    y_prob = df["y_prob"].to_numpy(dtype=float)
    return y_true, y_prob


def save_roc(y_true: np.ndarray, y_prob: np.ndarray, out_path: str) -> None:
    """Save ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_calibration(y_true: np.ndarray, y_prob: np.ndarray, out_path: str, n_bins: int) -> None:
    """Save calibration curve plot."""
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    plt.figure()
    plt.plot(mean_pred, frac_pos, marker="o", label="model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="perfect")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    """CLI entrypoint for generating prediction plots from test_predictions.csv."""
    p = argparse.ArgumentParser()
    p.add_argument("--preds-csv", default="test_predictions.csv")
    p.add_argument("--roc-out", default="roc_curve.png")
    p.add_argument("--calib-out", default="calibration_curve.png")
    p.add_argument("--bins", type=int, default=10)
    args = p.parse_args()

    y_true, y_prob = load_predictions(args.preds_csv)
    save_roc(y_true, y_prob, args.roc_out)
    save_calibration(y_true, y_prob, args.calib_out, n_bins=args.bins)


if __name__ == "__main__":
    main()
