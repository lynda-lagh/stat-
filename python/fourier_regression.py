"""
Fourier Series Approximation Regression Implementation
Required comparison method for ACPR project
"""

import numpy as np
import pandas as pd
import time


class FourierRegression:
    """Fourier Series Approximation treating feature vectors as functional curves."""
    
    def __init__(self, n_harmonics=5, regression_reg=1.0):
        """
        Parameters:
        - n_harmonics: Number of Fourier harmonics (frequencies)
        - regression_reg: L2 regularization for regression
        """
        self.n_harmonics = n_harmonics
        self.regression_reg = regression_reg
        self.n_features = None
        self.fourier_basis = None
        self.coefficients = None
        self.intercept = None
        self.fitted = False
    
    def _compute_fourier_basis(self, n_points):
        """
        Create Fourier basis functions (sin and cos)
        
        For n_harmonics=5:
        - 1 constant term (DC component)
        - 5 cosine terms: cos(2πkx), k=1..5
        - 5 sine terms: sin(2πkx), k=1..5
        Total: 11 basis functions
        """
        # Parameterize feature positions uniformly in [0, 1]
        t = np.linspace(0, 1, n_points)
        
        # Number of basis functions: 1 (constant) + 2*n_harmonics (sin + cos)
        n_basis = 1 + 2 * self.n_harmonics
        basis = np.zeros((n_points, n_basis))
        
        # Constant term (DC component)
        basis[:, 0] = 1.0 / np.sqrt(n_points)
        
        # Sine and cosine terms
        idx = 1
        for k in range(1, self.n_harmonics + 1):
            # Cosine term
            basis[:, idx] = np.sqrt(2.0 / n_points) * np.cos(2 * np.pi * k * t)
            idx += 1
            # Sine term
            basis[:, idx] = np.sqrt(2.0 / n_points) * np.sin(2 * np.pi * k * t)
            idx += 1
        
        return basis
    
    def _project_to_fourier(self, X, basis):
        """
        Project data onto Fourier basis
        
        For each sample (row of X):
        - Treat it as a function sampled at n_points
        - Compute Fourier coefficients via inner product
        
        Returns: Fourier coefficients for all samples (n_samples × n_basis)
        """
        # X: (n_samples, n_features)
        # basis: (n_features, n_basis)
        # Result: (n_samples, n_basis)
        return X @ basis
    
    def fit(self, X_train, y_train):
        """
        Fit Fourier regression model
        
        Steps:
        1. Create Fourier basis over feature positions
        2. Project training data to Fourier space
        3. Train linear regression on Fourier coefficients
        """
        print("Fitting Fourier Regression...")
        
        n_samples, n_features = X_train.shape
        self.n_features = n_features
        
        # Step 1: Create Fourier basis
        print(f"  Creating Fourier basis with {self.n_harmonics} harmonics...")
        self.fourier_basis = self._compute_fourier_basis(n_features)
        n_basis = self.fourier_basis.shape[1]
        print(f"  Basis functions: {n_basis} (1 constant + {self.n_harmonics} cos + {self.n_harmonics} sin)")
        
        # Step 2: Project data to Fourier space
        print("  Projecting data to Fourier space...")
        X_fourier = self._project_to_fourier(X_train, self.fourier_basis)
        
        # Step 3: Train linear regression on Fourier coefficients
        print("  Training linear regression on Fourier coefficients...")
        self.intercept = np.mean(y_train)
        y_centered = y_train - self.intercept
        
        # Add L2 regularization
        XTX = X_fourier.T @ X_fourier
        XTX += np.eye(XTX.shape[0]) * self.regression_reg
        
        # Solve: β = (X^T X + λI)^(-1) X^T y
        self.coefficients = np.linalg.solve(XTX, X_fourier.T @ y_centered)
        
        self.fitted = True
        print("Fourier Regression fitting complete!")
        
        return self
    
    def predict(self, X_test):
        """
        Predict using Fourier regression
        
        Steps:
        1. Project test data to Fourier space
        2. Apply linear model: y = Xβ + intercept
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        if X_test.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X_test.shape[1]}")
        
        # Project to Fourier space
        X_fourier = self._project_to_fourier(X_test, self.fourier_basis)
        
        # Predict
        return X_fourier @ self.coefficients + self.intercept
    
    def calculate_mse(self, y_true, y_pred):
        """Calculate Mean Squared Error"""
        return np.mean((y_true - y_pred) ** 2)
    
    def calculate_r2(self, y_true, y_pred):
        """Calculate R² Score"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot)


def standardize_data(X_train, X_test):
    """Standardize data: (X - mean) / std"""
    means = np.mean(X_train, axis=0)
    stds = np.std(X_train, axis=0)
    stds[stds < 1e-10] = 1.0
    
    X_train_std = (X_train - means) / stds
    X_test_std = (X_test - means) / stds
    
    return X_train_std, X_test_std, means, stds


def main():
    """Test Fourier Regression on house price data"""
    print("=" * 60)
    print("    Fourier Series Approximation Regression")
    print("=" * 60)
    print()
    
    start_total = time.time()
    
    # Load data
    print("Loading data...")
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(script_dir), 'data')
    
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv')).values
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv')).values
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    
    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test set: {X_test.shape[0]} samples")
    print()
    
    # Standardize
    print("Standardizing data...")
    X_train_std, X_test_std, _, _ = standardize_data(X_train, X_test)
    print()
    
    # Fit model
    model = FourierRegression(n_harmonics=5, regression_reg=1.0)
    model.fit(X_train_std, y_train)
    print()
    
    # Predict
    print("Making predictions...")
    y_train_pred = model.predict(X_train_std)
    y_test_pred = model.predict(X_test_std)
    print()
    
    # Evaluate
    train_mse = model.calculate_mse(y_train, y_train_pred)
    train_r2 = model.calculate_r2(y_train, y_train_pred)
    test_mse = model.calculate_mse(y_test, y_test_pred)
    test_r2 = model.calculate_r2(y_test, y_test_pred)
    
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print("\nTraining Set:")
    print(f"  R² Score: {train_r2:.4f}")
    print(f"  RMSE:     ${np.sqrt(train_mse):,.0f}")
    
    print("\nTest Set:")
    print(f"  R² Score: {test_r2:.4f}")
    print(f"  RMSE:     ${np.sqrt(test_mse):,.0f}")
    
    print("\n" + "=" * 60)
    print("Sample Predictions (first 10 test samples):")
    print("=" * 60)
    print(f"{'Actual':>12} {'Predicted':>15} {'Difference':>15}")
    print("-" * 60)
    
    for i in range(min(10, len(y_test))):
        diff = y_test[i] - y_test_pred[i]
        print(f"{y_test[i]:>12,.0f} {y_test_pred[i]:>15,.0f} {diff:>15,.0f}")
    
    end_total = time.time()
    time_total = end_total - start_total
    
    print("\n" + "=" * 60)
    print(f"Total Execution Time: {time_total:.4f} seconds")
    print("=" * 60)


if __name__ == "__main__":
    main()
