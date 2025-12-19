"""
ACPR (PCA + Linear Regression) Implementation in Python
Implements PCA and Linear Regression from scratch (no sklearn for algorithms)
"""

import numpy as np
import pandas as pd
import time

class PCA:
    """Principal Component Analysis implemented from scratch"""
    
    def __init__(self, n_components=5):
        self.n_components = n_components
        self.eigenvectors = None
        self.eigenvalues = None
        self.fitted = False
    
    def fit(self, X_std):
        """Fit PCA on standardized data"""
        print(f"Calculating covariance matrix...")
        
        # Covariance matrix: Cov = (X^T * X) / n
        n = X_std.shape[0]
        cov_matrix = (X_std.T @ X_std) / n
        
        print(f"Finding {self.n_components} principal components...")
        
        # Calculate eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        
        # Sort by eigenvalues (descending)
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Keep only n_components
        self.eigenvalues = eigenvalues[:self.n_components]
        self.eigenvectors = eigenvectors[:, :self.n_components]
        
        self.fitted = True
        print("PCA fitting complete!")
        
        return self
    
    def transform(self, X_std):
        """Transform data to principal components"""
        if not self.fitted:
            raise RuntimeError("PCA must be fitted before transform")
        
        # X_pca = X_std * eigenvectors
        return X_std @ self.eigenvectors
    
    def fit_transform(self, X_std):
        """Fit and transform in one step"""
        self.fit(X_std)
        return self.transform(X_std)
    
    def get_explained_variance_ratio(self):
        """Get explained variance ratio for each component"""
        if not self.fitted:
            raise RuntimeError("PCA must be fitted first")
        
        total = np.sum(self.eigenvalues)
        return self.eigenvalues / total


class LinearRegression:
    """Linear Regression implemented from scratch"""
    
    def __init__(self):
        self.coefficients = None
        self.intercept = None
        self.fitted = False
    
    def fit(self, X, y):
        """Fit linear regression: β = (X^T * X)^(-1) * X^T * y"""
        print("Fitting linear regression...")
        
        n = X.shape[0]
        
        # Calculate intercept (mean of y)
        self.intercept = np.mean(y)
        
        # Center y
        y_centered = y - self.intercept
        
        # Calculate β = (X^T * X)^(-1) * X^T * y
        XTX = X.T @ X
        
        # Add small regularization to avoid singularity
        XTX += np.eye(XTX.shape[0]) * 1e-6
        
        print("Calculating matrix inverse...")
        XTX_inv = np.linalg.inv(XTX)
        
        self.coefficients = XTX_inv @ X.T @ y_centered
        
        self.fitted = True
        print("Linear regression fitting complete!")
        
        return self
    
    def predict(self, X):
        """Predict: y_pred = X * β + intercept"""
        if not self.fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        return X @ self.coefficients + self.intercept
    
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
    
    # Avoid division by zero
    stds[stds < 1e-10] = 1.0
    
    X_train_std = (X_train - means) / stds
    X_test_std = (X_test - means) / stds
    
    return X_train_std, X_test_std, means, stds


def main():
    print("=" * 50)
    print("    ACPR: PCA + Linear Regression (Python)")
    print("=" * 50)
    print()
    
    start_total = time.time()
    
    # ========================================
    # STEP 1: Load Data
    # ========================================
    print("STEP 1: Loading data...")
    
    import os
    
    # Get the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(script_dir), 'data')
    
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv')).values
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv')).values
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    
    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test set: {X_test.shape[0]} samples")
    print()
    
    # ========================================
    # STEP 2: Standardize Data
    # ========================================
    print("STEP 2: Standardizing data...")
    
    X_train_std, X_test_std, means, stds = standardize_data(X_train, X_test)
    
    print("Data standardized (mean=0, std=1)")
    print()
    
    # ========================================
    # STEP 3: Apply PCA
    # ========================================
    print("STEP 3: Applying PCA...")
    
    n_components = 5
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)
    
    print(f"Reduced from {X_train.shape[1]} features to {n_components} principal components")
    
    # Print explained variance
    explained_var = pca.get_explained_variance_ratio()
    print("\nExplained variance ratio:")
    cumulative = 0.0
    for i, var in enumerate(explained_var):
        cumulative += var
        print(f"  PC{i+1}: {var*100:.2f}% (cumulative: {cumulative*100:.2f}%)")
    print()
    
    # ========================================
    # STEP 4: Train Linear Regression
    # ========================================
    print("STEP 4: Training linear regression on principal components...")
    
    model = LinearRegression()
    model.fit(X_train_pca, y_train)
    print()
    
    # ========================================
    # STEP 5: Make Predictions
    # ========================================
    print("STEP 5: Making predictions...")
    
    y_train_pred = model.predict(X_train_pca)
    y_test_pred = model.predict(X_test_pca)
    
    print("Predictions complete!")
    print()
    
    # ========================================
    # STEP 6: Evaluate Model
    # ========================================
    print("STEP 6: Evaluating model...")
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
    
    # ========================================
    # STEP 7: Show Sample Predictions
    # ========================================
    print("\n" + "=" * 50)
    print("Sample Predictions (first 10 test samples):")
    print("=" * 50)
    print(f"{'Actual':>12} {'Predicted':>15} {'Difference':>15}")
    print("-" * 50)
    
    for i in range(min(10, len(y_test))):
        diff = y_test[i] - y_test_pred[i]
        print(f"{y_test[i]:>12,.0f} {y_test_pred[i]:>15,.0f} {diff:>15,.0f}")
    
    # ========================================
    # Total Execution Time
    # ========================================
    end_total = time.time()
    time_total = end_total - start_total
    
    print("\n" + "=" * 50)
    print(f"Total Execution Time: {time_total:.4f} seconds")
    print("=" * 50)


if __name__ == "__main__":
    main()
