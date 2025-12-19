"""Generate synthetic polynomial curve dataset for ACPR vs B-spline comparisons.

Each curve is sampled from a random cubic polynomial plus Gaussian noise.
Targets are defined as the clean curve's peak value (max over grid).
Outputs are saved as CSV files compatible with the existing pipeline:
    data/X_train.csv, X_test.csv, y_train.csv, y_test.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


RANDOM_SEED = 42
NUM_CURVES = 120
TRAIN_RATIO = 0.8
NUM_POINTS = 50
NOISE_STD = 0.05  # noise relative to curve amplitude


def generate_polynomial_curve(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate one noisy curve and its clean counterpart plus peak target."""

    # Random cubic coefficients (temperature-like range)
    a0 = np.random.uniform(10, 30)
    a1 = np.random.uniform(-15, 15)
    a2 = np.random.uniform(-20, 20)
    a3 = np.random.uniform(-10, 10)

    clean = a0 + a1 * x + a2 * x**2 + a3 * x**3

    # Scale-aware noise
    amplitude = np.max(np.abs(clean)) + 1e-6
    noise = np.random.normal(scale=NOISE_STD * amplitude, size=x.shape)
    noisy = clean + noise

    target = float(np.max(clean))
    return noisy, clean, target


def main() -> None:
    np.random.seed(RANDOM_SEED)

    x = np.linspace(0, 1, NUM_POINTS)
    curves_noisy = []
    curves_clean = []
    targets = []

    for _ in range(NUM_CURVES):
        noisy, clean, target = generate_polynomial_curve(x)
        curves_noisy.append(noisy)
        curves_clean.append(clean)
        targets.append(target)

    curves_noisy = np.array(curves_noisy)
    curves_clean = np.array(curves_clean)
    targets = np.array(targets)

    # Train/test split
    indices = np.arange(NUM_CURVES)
    np.random.shuffle(indices)
    train_size = int(NUM_CURVES * TRAIN_RATIO)
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]

    X_train = curves_noisy[train_idx]
    X_test = curves_noisy[test_idx]
    y_train = targets[train_idx]
    y_test = targets[test_idx]

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    pd.DataFrame(X_train).to_csv(os.path.join(data_dir, "X_train.csv"), index=False)
    pd.DataFrame(X_test).to_csv(os.path.join(data_dir, "X_test.csv"), index=False)
    pd.DataFrame({"target": y_train}).to_csv(os.path.join(data_dir, "y_train.csv"), index=False)
    pd.DataFrame({"target": y_test}).to_csv(os.path.join(data_dir, "y_test.csv"), index=False)

    # Optional: save clean curves for visualizations
    pd.DataFrame(curves_clean[train_idx]).to_csv(os.path.join(data_dir, "X_train_clean.csv"), index=False)
    pd.DataFrame(curves_clean[test_idx]).to_csv(os.path.join(data_dir, "X_test_clean.csv"), index=False)

    print("Synthetic polynomial curve dataset generated and saved to:")
    print(f"  {data_dir}")


if __name__ == "__main__":
    main()
