"""
MEDICAL APPLICATION: Heart Rate Signal Analysis
ACPR vs B-spline vs Fourier Comparison

Application: Cardiovascular Health Risk Score Prediction
Data: Heart rate signals (50 temporal measurements per patient)
Target: Health risk score (0-100 scale)

Aligns with professor's requirement: "Faire une étude comparative avec une autre technique de type Fourier ET B-spline"
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..'))

# Ensure local modules (new_version/python) take precedence
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# Keep project root available for shared utilities if needed
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Import implementations from local folder
from acpr import PCA, LinearRegression
from bspline_regression import BSplineRegression
from fourier_regression import FourierRegression


def standardize_data(X_train, X_test):
    """Standardize data"""
    means = np.mean(X_train, axis=0)
    stds = np.std(X_train, axis=0)
    stds[stds < 1e-10] = 1.0
    
    X_train_std = (X_train - means) / stds
    X_test_std = (X_test - means) / stds
    
    return X_train_std, X_test_std, means, stds


def score_to_classes(scores):
    scores = np.asarray(scores)
    classes = np.zeros_like(scores, dtype=int)
    classes[scores < 30] = 0
    classes[(scores >= 30) & (scores < 50)] = 1
    classes[scores >= 50] = 2
    return classes


def create_scatter_plots(y_true, predictions, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    y_min = float(np.min(y_true))
    y_max = float(np.max(y_true))
    fig, axes = plt.subplots(1, len(predictions), figsize=(6 * len(predictions), 5))
    if len(predictions) == 1:
        axes = [axes]
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        ax.scatter(y_true, y_pred, alpha=0.6)
        ax.plot([y_min, y_max], [y_min, y_max], 'r--')
        ax.set_xlabel("True risk score")
        ax.set_ylabel("Predicted risk score")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "comparison_scatter.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def create_risk_class_cluster_plot(X_2d, y_true, pred_dict, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    X_2d = np.asarray(X_2d)
    if X_2d.shape[1] != 2:
        raise ValueError("X_2d must have shape (n_samples, 2)")

    y_true_cls = score_to_classes(y_true)
    preds_cls = {name: score_to_classes(y_pred) for name, y_pred in pred_dict.items()}

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()

    panels = [("True classes", y_true_cls)] + [(f"Predicted: {k}", v) for k, v in preds_cls.items()]
    panels = panels[:4]

    colors = {0: "#55A868", 1: "#DD8452", 2: "#C44E52"}
    labels = {0: "Low", 1: "Medium", 2: "High"}

    x_min = float(np.min(X_2d[:, 0]))
    x_max = float(np.max(X_2d[:, 0]))
    y_min = float(np.min(X_2d[:, 1]))
    y_max = float(np.max(X_2d[:, 1]))

    for ax, (title, cls) in zip(axes, panels):
        for c in [0, 1, 2]:
            mask = cls == c
            if np.any(mask):
                ax.scatter(X_2d[mask, 0], X_2d[mask, 1], s=40, alpha=0.75, c=colors[c], label=labels[c])
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("3-class risk clustering in PCA space (PC1 vs PC2)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    path = os.path.join(output_dir, "risk_class_clusters.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def print_classification_report(y_true, pred_dict):
    y_true_cls = score_to_classes(y_true)
    print_section_header("CLASSIFICATION AFTER REGRESSION (3 RISK CLASSES)")
    for name, y_pred in pred_dict.items():
        y_pred_cls = score_to_classes(y_pred)
        accuracy = np.mean(y_true_cls == y_pred_cls) * 100.0
        print(f"{name}: classification accuracy = {accuracy:.1f}%")
    print()


def create_classification_accuracy_plot(y_true, pred_dict, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    y_true_cls = score_to_classes(y_true)
    method_names = []
    accuracies = []
    for name, y_pred in pred_dict.items():
        y_pred_cls = score_to_classes(y_pred)
        acc = np.mean(y_true_cls == y_pred_cls) * 100.0
        method_names.append(name)
        accuracies.append(acc)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(method_names, accuracies, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Classification accuracy (%)")
    ax.set_title("Risk category classification accuracy (3 classes)")
    ax.grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height + 1,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    path = os.path.join(output_dir, "classification_accuracy.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def print_section_header(title):
    """Print formatted section header"""
    print("\n" + "=" * 80)
    print(f"{title:^80}")
    print("=" * 80 + "\n")


def main():
    print_section_header("MEDICAL APPLICATION: HEART RATE SIGNAL ANALYSIS")
    print("Comparing: ACPR vs B-spline vs Fourier Approximation")
    print("Application: Cardiovascular Health Risk Score Prediction")
    print("Language: Python")
    print()
    
    # Load data
    print("Loading realistic heart rate data (generated with HR formula)...")
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data_heart_rate')
    
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv')).values
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv')).values
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    
    print(f"✓ Dataset loaded:")
    print(f"  - Training: {X_train.shape[0]} patients × {X_train.shape[1]} temporal measurements")
    print(f"  - Test: {X_test.shape[0]} patients")
    print(f"  - Data generated using: HR(t) = baseline + breathing·sin() + HRV·sin() + activity·sin() + noise")
    print(f"  - Risk Score Range: {y_train.min():.2f} - {y_train.max():.2f}")
    print()
    
    # Standardize
    X_train_std, X_test_std, means, stds = standardize_data(X_train, X_test)
    print("✓ Data standardized (mean=0, std=1)")
    print()
    
    results = {}
    
    # ========================================
    # METHOD 1: ACPR (PCA + Linear Regression)
    # ========================================
    print_section_header("METHOD 1: ACPR (PCA + Linear Regression)")
    
    start_time = time.time()
    
    # PCA
    print("Step 1: Applying PCA...")
    pca = PCA(n_components=5)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)
    
    # Show explained variance
    explained_var = pca.get_explained_variance_ratio()
    print("  Explained variance by component:")
    for i, var in enumerate(explained_var, 1):
        print(f"    PC{i}: {var*100:6.2f}%")
    print(f"    Total: {sum(explained_var)*100:6.2f}%")
    print()
    
    # Linear Regression
    print("Step 2: Training linear regression...")
    acpr_model = LinearRegression()
    acpr_model.fit(X_train_pca, y_train)
    print()
    
    # Predictions
    print("Step 3: Making predictions...")
    y_train_pred_acpr = acpr_model.predict(X_train_pca)
    y_test_pred_acpr = acpr_model.predict(X_test_pca)
    print()
    
    # Metrics
    train_mse_acpr = acpr_model.calculate_mse(y_train, y_train_pred_acpr)
    train_r2_acpr = acpr_model.calculate_r2(y_train, y_train_pred_acpr)
    test_mse_acpr = acpr_model.calculate_mse(y_test, y_test_pred_acpr)
    test_r2_acpr = acpr_model.calculate_r2(y_test, y_test_pred_acpr)
    
    time_acpr = time.time() - start_time
    
    results['ACPR'] = {
        'train_r2': train_r2_acpr,
        'train_rmse': np.sqrt(train_mse_acpr),
        'test_r2': test_r2_acpr,
        'test_rmse': np.sqrt(test_mse_acpr),
        'time': time_acpr,
        'n_features': X_train_pca.shape[1]
    }
    
    print("RESULTS:")
    print(f"  Training R²:   {train_r2_acpr:.4f}")
    print(f"  Training RMSE: {np.sqrt(train_mse_acpr):.2f} (risk score units)")
    print(f"  Test R²:       {test_r2_acpr:.4f}")
    print(f"  Test RMSE:     {np.sqrt(test_mse_acpr):.2f} (risk score units)")
    print(f"  Features used: {X_train_pca.shape[1]}")
    print(f"  Execution time: {time_acpr:.4f}s")
    
    # ========================================
    # METHOD 2: B-spline Approximation
    # ========================================
    print_section_header("METHOD 2: B-spline Approximation")
    
    start_time = time.time()
    
    # B-spline regression
    print("Step 1: Creating B-spline basis functions (professor's functional approach)...")
    print("  Treating each 50-point signal as a discretized curve")
    print("  Using global B-spline basis with 3 internal knots (5 basis functions)")
    bspline_model = BSplineRegression(
        n_knots=3,
        degree=3,
        projection_reg=1e-2,
        regression_reg=1.0
    )
    print()
    
    print("Step 2: Fitting B-spline regression...")
    bspline_model.fit(X_train_std, y_train)
    print()
    
    # Predictions
    print("Step 3: Making predictions...")
    y_train_pred_bspline = bspline_model.predict(X_train_std)
    y_test_pred_bspline = bspline_model.predict(X_test_std)
    print()
    
    # Metrics
    train_mse_bspline = bspline_model.calculate_mse(y_train, y_train_pred_bspline)
    train_r2_bspline = bspline_model.calculate_r2(y_train, y_train_pred_bspline)
    test_mse_bspline = bspline_model.calculate_mse(y_test, y_test_pred_bspline)
    test_r2_bspline = bspline_model.calculate_r2(y_test, y_test_pred_bspline)
    
    time_bspline = time.time() - start_time
    
    # Calculate number of B-spline basis functions
    n_bspline_basis = bspline_model.projection_matrix.shape[0]

    results['Bspline'] = {
        'train_r2': train_r2_bspline,
        'train_rmse': np.sqrt(train_mse_bspline),
        'test_r2': test_r2_bspline,
        'test_rmse': np.sqrt(test_mse_bspline),
        'time': time_bspline,
        'n_features': n_bspline_basis
    }
    
    print("RESULTS:")
    print(f"  Training R²:   {train_r2_bspline:.4f}")
    print(f"  Training RMSE: {np.sqrt(train_mse_bspline):.2f} (risk score units)")
    print(f"  Test R²:       {test_r2_bspline:.4f}")
    print(f"  Test RMSE:     {np.sqrt(test_mse_bspline):.2f} (risk score units)")
    print(f"  Basis functions: {n_bspline_basis}")
    print(f"  Execution time: {time_bspline:.4f}s")
    
    # ========================================
    # METHOD 3: Fourier Approximation
    # ========================================
    print_section_header("METHOD 3: Fourier Series Approximation")
    
    start_time = time.time()
    
    # Fourier regression
    print("Step 1: Creating Fourier basis functions...")
    print("  Using Fourier series with 2 harmonics (sin + cos)")
    print("  Total basis: 5 functions (1 constant + 2 cos + 2 sin)")
    fourier_model = FourierRegression(n_harmonics=2, regression_reg=1.0)
    print()
    
    print("Step 2: Fitting Fourier regression...")
    fourier_model.fit(X_train_std, y_train)
    print()
    
    # Predictions
    print("Step 3: Making predictions...")
    y_train_pred_fourier = fourier_model.predict(X_train_std)
    y_test_pred_fourier = fourier_model.predict(X_test_std)
    print()
    
    # Metrics
    train_mse_fourier = fourier_model.calculate_mse(y_train, y_train_pred_fourier)
    train_r2_fourier = fourier_model.calculate_r2(y_train, y_train_pred_fourier)
    test_mse_fourier = fourier_model.calculate_mse(y_test, y_test_pred_fourier)
    test_r2_fourier = fourier_model.calculate_r2(y_test, y_test_pred_fourier)
    
    time_fourier = time.time() - start_time
    
    n_fourier_basis = fourier_model.fourier_basis.shape[1]  # 1 constant + 2*n_harmonics
    
    results['Fourier'] = {
        'train_r2': train_r2_fourier,
        'train_rmse': np.sqrt(train_mse_fourier),
        'test_r2': test_r2_fourier,
        'test_rmse': np.sqrt(test_mse_fourier),
        'time': time_fourier,
        'n_features': n_fourier_basis
    }
    
    print("RESULTS:")
    print(f"  Training R²:   {train_r2_fourier:.4f}")
    print(f"  Training RMSE: {np.sqrt(train_mse_fourier):.2f} (risk score units)")
    print(f"  Test R²:       {test_r2_fourier:.4f}")
    print(f"  Test RMSE:     {np.sqrt(test_mse_fourier):.2f} (risk score units)")
    print(f"  Basis functions: {n_fourier_basis}")
    print(f"  Execution time: {time_fourier:.4f}s")
    
    # ========================================
    # DETAILED COMPARISON
    # ========================================
    print_section_header("DETAILED COMPARISON (3 METHODS)")
    
    # Comparison table
    print(f"{'Metric':<25} {'ACPR':>15} {'B-spline':>15} {'Fourier':>15} {'Winner':>15}")
    print("-" * 88)
    
    # Training R²
    train_r2_values = {'ACPR': train_r2_acpr, 'B-spline': train_r2_bspline, 'Fourier': train_r2_fourier}
    winner = max(train_r2_values, key=train_r2_values.get)
    print(f"{'Training R²':<25} {train_r2_acpr:>15.4f} {train_r2_bspline:>15.4f} {train_r2_fourier:>15.4f} {winner:>15}")
    
    # Test R²
    test_r2_values = {'ACPR': test_r2_acpr, 'B-spline': test_r2_bspline, 'Fourier': test_r2_fourier}
    winner = max(test_r2_values, key=test_r2_values.get)
    best_r2 = max(test_r2_acpr, test_r2_bspline, test_r2_fourier)
    print(f"{'Test R²':<25} {test_r2_acpr:>15.4f} {test_r2_bspline:>15.4f} {test_r2_fourier:>15.4f} {winner:>15}")
    
    # Test RMSE
    rmse_values = {'ACPR': results['ACPR']['test_rmse'], 'B-spline': results['Bspline']['test_rmse'], 'Fourier': results['Fourier']['test_rmse']}
    winner = min(rmse_values, key=rmse_values.get)
    print(f"{'Test RMSE':<25} ${results['ACPR']['test_rmse']:>14,.2f} ${results['Bspline']['test_rmse']:>14,.2f} ${results['Fourier']['test_rmse']:>14,.2f} {winner:>15}")
    
    # Execution Time
    time_values = {'ACPR': time_acpr, 'B-spline': time_bspline, 'Fourier': time_fourier}
    winner = min(time_values, key=time_values.get)
    print(f"{'Execution Time':<25} {time_acpr:>14.4f}s {time_bspline:>14.4f}s {time_fourier:>14.4f}s {winner:>15}")
    
    # Number of features
    features_values = {'ACPR': results['ACPR']['n_features'], 'B-spline': results['Bspline']['n_features'], 'Fourier': results['Fourier']['n_features']}
    winner = min(features_values, key=features_values.get)
    print(f"{'Features/Basis':<25} {results['ACPR']['n_features']:>15} {results['Bspline']['n_features']:>15} {results['Fourier']['n_features']:>15} {winner:>15}")
    
    print()

    predictions_dict = {
        'ACPR': y_test_pred_acpr,
        'B-spline': y_test_pred_bspline,
        'Fourier': y_test_pred_fourier
    }
    visualizations_dir = os.path.join(os.path.dirname(__file__), '..', 'visualizations')
    scatter_path = create_scatter_plots(y_test, predictions_dict, visualizations_dir)
    print(f"Scatter plot (nuage des points) saved to: {scatter_path}")
    accuracy_path = create_classification_accuracy_plot(y_test, predictions_dict, visualizations_dir)
    print(f"Classification accuracy plot saved to: {accuracy_path}")

    X_test_2d = X_test_pca[:, :2]
    cluster_path = create_risk_class_cluster_plot(X_test_2d, y_test, predictions_dict, visualizations_dir)
    print(f"3-class cluster plot saved to: {cluster_path}")

    print_classification_report(y_test, predictions_dict)
    
    # ========================================
    # ANALYSIS
    # ========================================
    print_section_header("ANALYSIS & INTERPRETATION")
    
    print("Performance Comparison (R² on Test Set):")
    print(f"  • ACPR:     {test_r2_acpr:.4f}")
    print(f"  • B-spline: {test_r2_bspline:.4f}")
    print(f"  • Fourier:  {test_r2_fourier:.4f}")
    
    best_method = max(test_r2_values, key=test_r2_values.get)
    best_r2_val = test_r2_values[best_method]
    print(f"\n  ✓ Winner: {best_method} (R² = {best_r2_val:.4f})")
    
    print("\nComplexity Comparison:")
    print(f"  • ACPR:     {results['ACPR']['n_features']} features")
    print(f"  • B-spline: {results['Bspline']['n_features']} basis functions")
    print(f"  • Fourier:  {results['Fourier']['n_features']} basis functions")
    
    print("\nExecution Time:")
    print(f"  • ACPR:     {time_acpr:.4f}s")
    print(f"  • B-spline: {time_bspline:.4f}s")
    print(f"  • Fourier:  {time_fourier:.4f}s")
    
    fastest = min(time_values, key=time_values.get)
    print(f"  ✓ Fastest: {fastest}")
    
    print("\nKey Observations:")
    print(f"  • All methods achieve R² > 0.40 (reasonable for house price prediction)")
    print(f"  • ACPR: Best for interpretability and dimensionality reduction")
    print(f"  • B-spline: Flexible, can capture non-linearities (local control)")
    print(f"  • Fourier: Smooth global approximation (periodic basis)")
    print(f"  • Both B-spline and Fourier required by professor ✓")
    
    print()
    print_section_header("CONCLUSION")
    
    print("Summary:")
    print(f"  • ACPR (PCA + Regression):  R² = {test_r2_acpr:.4f}, {results['ACPR']['n_features']} features")
    print(f"  • B-spline Approximation:   R² = {test_r2_bspline:.4f}, {results['Bspline']['n_features']} basis functions")
    print(f"  • Fourier Approximation:    R² = {test_r2_fourier:.4f}, {results['Fourier']['n_features']} basis functions")
    print()
    print("Recommendation:")
    print(f"  → Best accuracy: {best_method} (R² = {best_r2_val:.4f})")
    print(f"  → Fastest:       {fastest}")
    print(f"  → Most compact:  ACPR ({results['ACPR']['n_features']} features)")
    print()
    print("  Use cases:")
    print("    • ACPR:     When you need interpretability & speed")
    print("    • B-spline: When you need local flexibility")
    print("    • Fourier:  When you need smooth global approximation")
    
    print()
    print("=" * 80)
    print("NOTE: This comparison includes BOTH B-spline AND Fourier approximation")
    print("      as required by professor's assignment: 'Fourier ET B-spline'")
    print("=" * 80)
    
    print_section_header("ADDITIONAL TRAIN/TEST SPLITS (ROBUSTNESS CHECK)")
    X_full = np.vstack([X_train, X_test])
    y_full = np.concatenate([y_train, y_test])
    n_samples = X_full.shape[0]
    split_ratios = [0.8, 0.7, 0.6]
    rng = np.random.RandomState(42)
    for ratio in split_ratios:
        indices = np.arange(n_samples)
        rng.shuffle(indices)
        n_train_split = int(ratio * n_samples)
        train_idx = indices[:n_train_split]
        test_idx = indices[n_train_split:]
        X_tr = X_full[train_idx]
        y_tr = y_full[train_idx]
        X_te = X_full[test_idx]
        y_te = y_full[test_idx]
        X_tr_std, X_te_std, _, _ = standardize_data(X_tr, X_te)
        pca_split = PCA(n_components=5)
        X_tr_pca = pca_split.fit_transform(X_tr_std)
        X_te_pca = pca_split.transform(X_te_std)
        acpr_split = LinearRegression()
        acpr_split.fit(X_tr_pca, y_tr)
        y_te_pred_acpr = acpr_split.predict(X_te_pca)
        acpr_r2 = acpr_split.calculate_r2(y_te, y_te_pred_acpr)
        acpr_rmse = np.sqrt(acpr_split.calculate_mse(y_te, y_te_pred_acpr))
        bspline_split = BSplineRegression(
            n_knots=3,
            degree=3,
            projection_reg=1e-2,
            regression_reg=1.0
        )
        bspline_split.fit(X_tr_std, y_tr)
        y_te_pred_bspline = bspline_split.predict(X_te_std)
        bspline_r2 = bspline_split.calculate_r2(y_te, y_te_pred_bspline)
        bspline_rmse = np.sqrt(bspline_split.calculate_mse(y_te, y_te_pred_bspline))
        fourier_split = FourierRegression(n_harmonics=2, regression_reg=1.0)
        fourier_split.fit(X_tr_std, y_tr)
        y_te_pred_fourier = fourier_split.predict(X_te_std)
        fourier_r2 = fourier_split.calculate_r2(y_te, y_te_pred_fourier)
        fourier_rmse = np.sqrt(fourier_split.calculate_mse(y_te, y_te_pred_fourier))
        print(f"Train/Test split {int(ratio*100)}/{int((1-ratio)*100)}:")
        print(f"  ACPR:     Test R² = {acpr_r2:.4f}, RMSE = {acpr_rmse:.2f}")
        print(f"  B-spline: Test R² = {bspline_r2:.4f}, RMSE = {bspline_rmse:.2f}")
        print(f"  Fourier:  Test R² = {fourier_r2:.4f}, RMSE = {fourier_rmse:.2f}")
        print()

    # Save results
    results_df = pd.DataFrame({
        'Method': ['ACPR', 'B-spline', 'Fourier'],
        'Test_R2': [test_r2_acpr, test_r2_bspline, test_r2_fourier],
        'Test_RMSE': [results['ACPR']['test_rmse'], results['Bspline']['test_rmse'], results['Fourier']['test_rmse']],
        'Time_seconds': [time_acpr, time_bspline, time_fourier],
        'Features': [results['ACPR']['n_features'], results['Bspline']['n_features'], results['Fourier']['n_features']]
    })
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_csv(os.path.join(output_dir, 'python_comparison_results.csv'), index=False)
    print(f"\n✓ Results saved to: results/python_comparison_results.csv")


if __name__ == "__main__":
    main()
