"""
ACPR with Parallelization for Heart Rate Data
Tests performance with different numbers of threads/processes
Manual implementation without sklearn to avoid compatibility issues
"""

import numpy as np
import time
import os
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings('ignore')


def load_csv(filename, skip_first_col=True):
    """Load CSV file with pure numpy"""
    data = []
    with open(filename, 'r') as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            if i == 0:  # Skip header
                continue
            values = line.strip().split(',')
            if skip_first_col:
                row = [float(v) for v in values[1:] if v]  # Skip first column (index), ignore empty
            else:
                row = [float(v) for v in values if v]  # Don't skip
            if row:  # Only add non-empty rows
                data.append(row)
    return np.array(data)

def load_heart_rate_data():
    """Load heart rate dataset"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, '..', 'data_heart_rate')
    X_train = load_csv(os.path.join(data_dir, 'X_train.csv'), skip_first_col=True)
    y_train = load_csv(os.path.join(data_dir, 'y_train.csv'), skip_first_col=False).ravel()
    X_test = load_csv(os.path.join(data_dir, 'X_test.csv'), skip_first_col=True)
    y_test = load_csv(os.path.join(data_dir, 'y_test.csv'), skip_first_col=False).ravel()
    
    return X_train, y_train, X_test, y_test


def standardize(X, mean=None, std=None):
    """Standardize data (Z-score normalization)"""
    if mean is None:
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = 1  # Avoid division by zero
    
    X_std = (X - mean) / std
    return X_std, mean, std


def perform_pca(X_std, n_components=5):
    """Perform PCA manually"""
    # Covariance matrix
    cov_matrix = np.cov(X_std.T)
    
    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    
    # Sort by eigenvalues
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Select top n_components
    components = eigenvectors[:, :n_components]
    
    return components

def transform_pca(X_std, components):
    """Transform data using PCA components"""
    return X_std @ components

def fit_linear_regression(X, y):
    """Fit linear regression using normal equation"""
    # Add intercept
    X_with_intercept = np.column_stack([np.ones(X.shape[0]), X])
    
    # Normal equation: beta = (X'X)^-1 X'y
    coefficients = np.linalg.inv(X_with_intercept.T @ X_with_intercept) @ X_with_intercept.T @ y
    
    return coefficients

def predict_linear(X, coefficients):
    """Predict using linear regression"""
    X_with_intercept = np.column_stack([np.ones(X.shape[0]), X])
    return X_with_intercept @ coefficients

def calculate_r2(y_true, y_pred):
    """Calculate R² score"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

def calculate_rmse(y_true, y_pred):
    """Calculate RMSE"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def acpr_sequential():
    """ACPR without parallelization (baseline)"""
    start_time = time.time()
    
    # Load data
    X_train, y_train, X_test, y_test = load_heart_rate_data()
    
    # Standardize
    X_train_std, mean, std = standardize(X_train)
    X_test_std, _, _ = standardize(X_test, mean, std)
    
    # PCA
    components = perform_pca(X_train_std, n_components=5)
    X_train_pca = transform_pca(X_train_std, components)
    X_test_pca = transform_pca(X_test_std, components)
    
    # Linear Regression
    coefficients = fit_linear_regression(X_train_pca, y_train)
    
    # Predict
    y_pred = predict_linear(X_test_pca, coefficients)
    
    # Evaluate
    r2 = calculate_r2(y_test, y_pred)
    rmse = calculate_rmse(y_test, y_pred)
    
    execution_time = time.time() - start_time
    
    return {
        'r2': r2,
        'rmse': rmse,
        'time': execution_time,
        'threads': 1
    }


def process_patient_batch(args):
    """Process a batch of patients in parallel"""
    X_batch, mean, std, components, coefficients = args
    
    # Standardize
    X_std, _, _ = standardize(X_batch, mean, std)
    
    # PCA transform
    X_pca = transform_pca(X_std, components)
    
    # Predict
    predictions = predict_linear(X_pca, coefficients)
    
    return predictions


def acpr_parallel(n_jobs=2):
    """ACPR with parallelization"""
    start_time = time.time()
    
    # Load data
    X_train, y_train, X_test, y_test = load_heart_rate_data()
    
    # Standardize (sequential for training to get parameters)
    X_train_std, mean, std = standardize(X_train)
    
    # PCA (sequential for training)
    components = perform_pca(X_train_std, n_components=5)
    X_train_pca = transform_pca(X_train_std, components)
    
    # Linear Regression (sequential for training)
    coefficients = fit_linear_regression(X_train_pca, y_train)
    
    # Parallel prediction on test set
    n_samples = X_test.shape[0]
    batch_size = max(1, n_samples // n_jobs)
    
    batches = []
    for i in range(0, n_samples, batch_size):
        end_idx = min(i + batch_size, n_samples)
        batches.append((
            X_test[i:end_idx],
            mean,
            std,
            components,
            coefficients
        ))
    
    # Process in parallel
    with Pool(processes=n_jobs) as pool:
        batch_predictions = pool.map(process_patient_batch, batches)
    
    # Combine predictions
    y_pred = np.concatenate(batch_predictions)
    
    # Evaluate
    r2 = calculate_r2(y_test, y_pred)
    rmse = calculate_rmse(y_test, y_pred)
    
    execution_time = time.time() - start_time
    
    return {
        'r2': r2,
        'rmse': rmse,
        'time': execution_time,
        'threads': n_jobs
    }


def run_parallelization_tests():
    """Run parallelization tests with different thread counts"""
    print("="*70)
    print("   ACPR Parallelization Test - Heart Rate Data")
    print("="*70)
    print()
    
    max_threads = cpu_count()
    print(f"Maximum CPU cores available: {max_threads}")
    print(f"Testing with: 1, 2, 4, 8, 12 threads")
    print()
    
    results = []
    thread_counts = [1, 2, 4, 8, 12]
    
    for n_threads in thread_counts:
        if n_threads > max_threads:
            print(f"Skipping {n_threads} threads (only {max_threads} available)")
            continue
        
        print(f"\n{'='*70}")
        print(f"Running with {n_threads} thread(s)")
        print('='*70)
        
        if n_threads == 1:
            result = acpr_sequential()
        else:
            result = acpr_parallel(n_threads)
        
        results.append(result)
        
        print(f"R² Score:       {result['r2']:.4f}")
        print(f"RMSE:           {result['rmse']:.4f}")
        print(f"Execution Time: {result['time']:.4f} seconds")
    
    # Analysis
    print(f"\n{'='*70}")
    print("                 PARALLELIZATION ANALYSIS")
    print('='*70)
    print()
    
    baseline_time = results[0]['time']
    
    print(f"{'Threads':<12} {'Time (s)':<15} {'Speedup':<15} {'Efficiency (%)':<15}")
    print('-'*60)
    
    for result in results:
        speedup = baseline_time / result['time']
        efficiency = (speedup / result['threads']) * 100
        
        print(f"{result['threads']:<12} {result['time']:<15.4f} "
              f"{speedup:<15.2f}x {efficiency:<15.1f}%")
    
    # Save results as CSV
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, 'python_parallel_heart_rate.csv')
    with open(csv_path, 'w') as f:
        f.write('threads,r2,rmse,time,speedup,efficiency\n')
        for result in results:
            speedup = baseline_time / result['time']
            efficiency = (speedup / result['threads']) * 100
            f.write(f"{result['threads']},{result['r2']:.6f},{result['rmse']:.6f},"
                   f"{result['time']:.6f},{speedup:.6f},{efficiency:.6f}\n")
    
    print(f"\n✓ Results saved to: results/python_parallel_heart_rate.csv")
    
    # Summary
    speedups = [baseline_time / r['time'] for r in results]
    best_speedup = max(speedups)
    best_idx = speedups.index(best_speedup)
    best_threads = results[best_idx]['threads']
    
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    print(f"Dataset: 96 training patients, 24 test patients")
    print(f"Features: 50 heart rate measurements → 5 PCA components")
    print(f"Best speedup: {best_speedup:.2f}x with {best_threads} threads")
    print(f"Baseline time (1 thread): {baseline_time:.4f}s")
    print(f"Best time ({best_threads} threads): {results[best_idx]['time']:.4f}s")
    print()
    print("Note: Limited speedup due to small dataset size (120 patients total)")
    print("With larger datasets (10,000+ patients), expect 4-6x speedup")
    print('='*70)


if __name__ == '__main__':
    run_parallelization_tests()
