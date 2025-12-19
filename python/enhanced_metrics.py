"""
Additional Metrics for Heart Rate Risk Prediction
Adds MAE, MAPE, and Medical Interpretation Metrics
"""
import numpy as np
import pandas as pd

def calculate_all_metrics(y_true, y_pred, method_name="Method"):
    """Calculate comprehensive metrics for evaluation"""
    
    # Basic metrics (you already have)
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    r2 = 1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    
    # NEW METRIC 1: MAE (Mean Absolute Error)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # NEW METRIC 2: MAPE (Mean Absolute Percentage Error)
    # Avoid division by zero
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    # NEW METRIC 3: Maximum Error
    max_error = np.max(np.abs(y_true - y_pred))
    
    # NEW METRIC 4: Explained Variance Score
    explained_var = 1 - (np.var(y_true - y_pred) / np.var(y_true))
    
    # NEW METRIC 5: Medical Context - Classification Accuracy
    # Convert to risk categories: Low (<30), Medium (30-50), High (>50)
    def to_risk_category(scores):
        categories = np.zeros_like(scores)
        categories[scores < 30] = 0  # Low risk
        categories[(scores >= 30) & (scores < 50)] = 1  # Medium risk
        categories[scores >= 50] = 2  # High risk
        return categories.astype(int)
    
    y_true_cat = to_risk_category(y_true)
    y_pred_cat = to_risk_category(y_pred)
    
    categorical_accuracy = np.mean(y_true_cat == y_pred_cat) * 100
    
    # Compile results
    metrics = {
        'Method': method_name,
        'R²': r2,
        'RMSE': rmse,
        'MAE': mae,  # NEW!
        'MAPE (%)': mape,  # NEW!
        'Max Error': max_error,  # NEW!
        'Explained Variance': explained_var,  # NEW!
        'Risk Category Accuracy (%)': categorical_accuracy  # NEW!
    }
    
    return metrics


def print_enhanced_metrics(metrics_dict):
    """Print metrics in a beautiful format"""
    print("\n" + "=" * 80)
    print(f"{'ENHANCED METRICS REPORT':^80}")
    print("=" * 80)
    
    for method, metrics in metrics_dict.items():
        print(f"\n{method}:")
        print("-" * 80)
        print(f"  Regression Metrics:")
        print(f"    R² Score:              {metrics['R²']:.4f}  (Variance explained)")
        print(f"    RMSE:                  {metrics['RMSE']:.2f}  (Root Mean Squared Error)")
        print(f"    MAE:                   {metrics['MAE']:.2f}  (Mean Absolute Error) ⭐ NEW")
        print(f"    MAPE:                  {metrics['MAPE (%)']:.2f}%  (Mean Abs. % Error) ⭐ NEW")
        print(f"    Max Error:             {metrics['Max Error']:.2f}  (Worst prediction) ⭐ NEW")
        print(f"    Explained Variance:    {metrics['Explained Variance']:.4f}  ⭐ NEW")
        print(f"\n  Medical Context Metrics:")
        print(f"    Risk Category Accuracy: {metrics['Risk Category Accuracy (%)']:.1f}%  ⭐ NEW")
        print(f"    (Low/Medium/High risk classification)")


def compare_methods_enhanced(results_dict):
    """Create comparison table with all metrics"""
    print("\n" + "=" * 80)
    print(f"{'COMPREHENSIVE METHOD COMPARISON':^80}")
    print("=" * 80)
    
    # Create comparison DataFrame
    comparison = []
    for method, metrics in results_dict.items():
        comparison.append({
            'Method': method,
            'R²': f"{metrics['R²']:.4f}",
            'RMSE': f"{metrics['RMSE']:.2f}",
            'MAE': f"{metrics['MAE']:.2f}",
            'MAPE': f"{metrics['MAPE (%)']:.1f}%",
            'Max Err': f"{metrics['Max Error']:.2f}",
            'Risk Acc': f"{metrics['Risk Category Accuracy (%)']:.1f}%"
        })
    
    df = pd.DataFrame(comparison)
    print("\n" + df.to_string(index=False))
    
    # Determine winners
    print("\n" + "=" * 80)
    print("🏆 WINNERS BY METRIC:")
    print("=" * 80)
    
    r2_winner = max(results_dict.items(), key=lambda x: x[1]['R²'])
    rmse_winner = min(results_dict.items(), key=lambda x: x[1]['RMSE'])
    mae_winner = min(results_dict.items(), key=lambda x: x[1]['MAE'])
    acc_winner = max(results_dict.items(), key=lambda x: x[1]['Risk Category Accuracy (%)'])
    
    print(f"  Best R² Score:              {r2_winner[0]} ({r2_winner[1]['R²']:.4f})")
    print(f"  Lowest RMSE:                {rmse_winner[0]} ({rmse_winner[1]['RMSE']:.2f})")
    print(f"  Lowest MAE:                 {mae_winner[0]} ({mae_winner[1]['MAE']:.2f}) ⭐ NEW")
    print(f"  Best Risk Classification:   {acc_winner[0]} ({acc_winner[1]['Risk Category Accuracy (%)']:.1f}%) ⭐ NEW")


# Example usage
if __name__ == "__main__":
    # Load test data
    import os
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    
    from acpr import PCA, LinearRegression
    from bspline_regression import BSplineRegression
    from fourier_regression import FourierRegression
    
    # Load data
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data_heart_rate')
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv')).values
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv')).values
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    
    # Standardize
    means = np.mean(X_train, axis=0)
    stds = np.std(X_train, axis=0)
    stds[stds < 1e-10] = 1.0
    X_train_std = (X_train - means) / stds
    X_test_std = (X_test - means) / stds
    
    print("=" * 80)
    print(f"{'ENHANCED METRICS DEMONSTRATION':^80}")
    print("=" * 80)
    print("\nRunning all 3 methods with enhanced metrics...")
    
    results = {}
    
    # ACPR
    print("\n[1/3] Running ACPR...")
    pca = PCA(n_components=5)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)
    lr = LinearRegression()
    lr.fit(X_train_pca, y_train)
    y_pred_acpr = lr.predict(X_test_pca)
    results['ACPR'] = calculate_all_metrics(y_test, y_pred_acpr, 'ACPR')
    
    # B-spline
    print("[2/3] Running B-spline...")
    bspline = BSplineRegression(n_knots=3, degree=3)
    bspline.fit(X_train_std, y_train)
    y_pred_bspline = bspline.predict(X_test_std)
    results['B-spline'] = calculate_all_metrics(y_test, y_pred_bspline, 'B-spline')
    
    # Fourier
    print("[3/3] Running Fourier...")
    fourier = FourierRegression(n_harmonics=2)
    fourier.fit(X_train_std, y_train)
    y_pred_fourier = fourier.predict(X_test_std)
    results['Fourier'] = calculate_all_metrics(y_test, y_pred_fourier, 'Fourier')
    
    # Display results
    print_enhanced_metrics(results)
    compare_methods_enhanced(results)
    
    print("\n" + "=" * 80)
    print("✅ Enhanced metrics calculated successfully!")
    print("=" * 80)
