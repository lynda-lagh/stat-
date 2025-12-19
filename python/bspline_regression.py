"""
B-Spline Regression Implementation
Comparison method for ACPR project
"""

import numpy as np
import pandas as pd
import time


def create_curve_basis(n_points, n_knots=4, degree=3):
    """
    Create a global B-spline basis over feature positions (treated as curve domain).

    Parameters:
    - n_points: number of feature positions (e.g., 12 for the dataset)
    - n_knots: internal knots for the spline
    - degree: spline degree

    Returns:
    - Basis matrix of shape (n_points, n_basis)
    - Extended knot sequence
    """
    # Parameterize feature positions uniformly in [0, 1]
    positions = np.linspace(0.0, 1.0, n_points)

    knots = np.linspace(0.0, 1.0, n_knots + 2)[1:-1]
    extended_knots = np.concatenate([
        np.repeat(0.0, degree),
        knots,
        np.repeat(1.0, degree)
    ])

    n_basis = len(extended_knots) - degree - 1
    basis = np.zeros((n_points, n_basis))

    for i in range(n_basis):
        basis[:, i] = cox_de_boor(positions, extended_knots, i, degree)

    return basis, extended_knots


def cox_de_boor(x, knots, i, k):
    """
    Cox-de Boor recursion formula for B-spline basis functions
    
    Parameters:
    - x: evaluation points
    - knots: knot sequence
    - i: basis function index
    - k: degree
    """
    if k == 0:
        # Base case: indicator function
        return ((x >= knots[i]) & (x < knots[i + 1])).astype(float)
    
    # Recursive case
    left_num = x - knots[i]
    left_den = knots[i + k] - knots[i]
    left_term = np.zeros_like(x)
    if left_den != 0:
        left_term = left_num / left_den * cox_de_boor(x, knots, i, k - 1)
    
    right_num = knots[i + k + 1] - x
    right_den = knots[i + k + 1] - knots[i + 1]
    right_term = np.zeros_like(x)
    if right_den != 0:
        right_term = right_num / right_den * cox_de_boor(x, knots, i + 1, k - 1)
    
    return left_term + right_term


class BSplineRegression:
    """B-Spline Regression treating feature vectors as functional curves."""

    def __init__(self, n_knots=4, degree=3, projection_reg=1e-2, regression_reg=1.0):
        self.n_knots = n_knots
        self.degree = degree
        self.projection_reg = projection_reg
        self.regression_reg = regression_reg

        self.intercept = None
        self.linear_coefficients = None
        self.basis_matrix = None
        self.extended_knots = None
        self.projection_matrix = None
        self.fitted = False

    def _compute_projection_matrix(self, n_features):
        self.basis_matrix, self.extended_knots = create_curve_basis(
            n_points=n_features,
            n_knots=self.n_knots,
            degree=self.degree
        )

        BTB = self.basis_matrix.T @ self.basis_matrix
        BTB += np.eye(BTB.shape[0]) * self.projection_reg
        BTB_inv = np.linalg.inv(BTB)
        self.projection_matrix = BTB_inv @ self.basis_matrix.T  # (n_basis x n_features)

    def _project_features(self, X):
        if self.projection_matrix is None:
            raise RuntimeError("Projection matrix not initialized")
        return (self.projection_matrix @ X.T).T  # (n_samples x n_basis)

    def fit(self, X, y):
        print(f"Creating functional B-spline basis (knots={self.n_knots}, degree={self.degree})...")
        n_samples, n_features = X.shape
        self._compute_projection_matrix(n_features)

        X_coeffs = self._project_features(X)
        print(f"Projected feature matrix shape: {X_coeffs.shape}")

        # Center y
        self.intercept = np.mean(y)
        y_centered = y - self.intercept

        # Ridge regression on coefficients
        CTC = X_coeffs.T @ X_coeffs
        CTC += np.eye(CTC.shape[0]) * self.regression_reg
        CTC_inv = np.linalg.inv(CTC)
        self.linear_coefficients = CTC_inv @ X_coeffs.T @ y_centered

        self.fitted = True
        print("Functional B-spline regression fitting complete!")
        return self

    def predict(self, X):
        if not self.fitted:
            raise RuntimeError("Model must be fitted before prediction")
        X_coeffs = self._project_features(X)
        return X_coeffs @ self.linear_coefficients + self.intercept
    
    def calculate_mse(self, y_true, y_pred):
        """Calculate Mean Squared Error"""
        return np.mean((y_true - y_pred) ** 2)
    
    def calculate_r2(self, y_true, y_pred):
        """Calculate R² Score"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot)


def standardize_data(X_train, X_test):
    """Standardize data"""
    means = np.mean(X_train, axis=0)
    stds = np.std(X_train, axis=0)
    stds[stds < 1e-10] = 1.0
    
    X_train_std = (X_train - means) / stds
    X_test_std = (X_test - means) / stds
    
    return X_train_std, X_test_std


def main():
    print("=" * 50)
    print("    B-Spline Regression (Python)")
    print("=" * 50)
    print()
    
    start_total = time.time()
    
    # Load data
    print("STEP 1: Loading data...")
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
    print("STEP 2: Standardizing data...")
    X_train_std, X_test_std = standardize_data(X_train, X_test)
    print("Data standardized (mean=0, std=1)")
    print()
    
    # Fit B-Spline model
    print("STEP 3: Fitting B-Spline regression...")
    model = BSplineRegression(n_knots=5, degree=3)
    model.fit(X_train_std, y_train)
    print()
    
    # Make predictions
    print("STEP 4: Making predictions...")
    y_train_pred = model.predict(X_train_std)
    y_test_pred = model.predict(X_test_std)
    print("Predictions complete!")
    print()
    
    # Evaluate
    print("STEP 5: Evaluating model...")
    print("=" * 50)
    
    train_mse = model.calculate_mse(y_train, y_train_pred)
    train_r2 = model.calculate_r2(y_train, y_train_pred)
    test_mse = model.calculate_mse(y_test, y_test_pred)
    test_r2 = model.calculate_r2(y_test, y_test_pred)
    
    print("\nTraining Set Performance:")
    print(f"  MSE:      {train_mse:,.2f}")
    print(f"  RMSE:     {np.sqrt(train_mse):,.2f}")
    print(f"  R² Score: {train_r2:.4f}")
    
    print("\nTest Set Performance:")
    print(f"  MSE:      {test_mse:,.2f}")
    print(f"  RMSE:     {np.sqrt(test_mse):,.2f}")
    print(f"  R² Score: {test_r2:.4f}")
    
    # Sample predictions
    print("\n" + "=" * 50)
    print("Sample Predictions (first 10 test samples):")
    print("=" * 50)
    print(f"{'Actual':>12} {'Predicted':>15} {'Difference':>15}")
    print("-" * 50)
    
    for i in range(min(10, len(y_test))):
        diff = y_test[i] - y_test_pred[i]
        print(f"{y_test[i]:>12,.0f} {y_test_pred[i]:>15,.0f} {diff:>15,.0f}")
    
    # Execution time
    end_total = time.time()
    time_total = end_total - start_total
    
    print("\n" + "=" * 50)
    print(f"Total Execution Time: {time_total:.4f} seconds")
    print("=" * 50)


if __name__ == "__main__":
    main()
