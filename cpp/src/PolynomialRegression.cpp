#include "../include/PolynomialRegression.h"
#include <cmath>
#include <stdexcept>
#include <iostream>

PolynomialRegression::PolynomialRegression(int degree) : degree(degree), intercept(0.0), fitted(false) {}

// Calculate mean of vector
double PolynomialRegression::calculateMean(const std::vector<double>& vec) const {
    double sum = 0.0;
    for (double val : vec) {
        sum += val;
    }
    return sum / vec.size();
}

// Create polynomial features
Matrix PolynomialRegression::createPolynomialFeatures(const Matrix& X) const {
    int n = X.getRows();
    int p = X.getCols();
    
    // Calculate total number of features
    int n_features = p;  // Original features
    
    if (degree >= 2) {
        n_features += p;  // Squared terms
        n_features += (p * (p - 1)) / 2;  // Interaction terms
    }
    
    if (degree >= 3) {
        n_features += p;  // Cubic terms
    }
    
    Matrix X_poly(n, n_features);
    int col_idx = 0;
    
    // Original features
    for (int j = 0; j < p; j++) {
        for (int i = 0; i < n; i++) {
            X_poly.set(i, col_idx, X.get(i, j));
        }
        col_idx++;
    }
    
    // Squared terms
    if (degree >= 2) {
        for (int j = 0; j < p; j++) {
            for (int i = 0; i < n; i++) {
                double val = X.get(i, j);
                X_poly.set(i, col_idx, val * val);
            }
            col_idx++;
        }
    }
    
    // Cubic terms
    if (degree >= 3) {
        for (int j = 0; j < p; j++) {
            for (int i = 0; i < n; i++) {
                double val = X.get(i, j);
                X_poly.set(i, col_idx, val * val * val);
            }
            col_idx++;
        }
    }
    
    // Interaction terms (for degree >= 2)
    if (degree >= 2) {
        for (int j1 = 0; j1 < p; j1++) {
            for (int j2 = j1 + 1; j2 < p; j2++) {
                for (int i = 0; i < n; i++) {
                    X_poly.set(i, col_idx, X.get(i, j1) * X.get(i, j2));
                }
                col_idx++;
            }
        }
    }
    
    return X_poly;
}

// Fit polynomial regression model
void PolynomialRegression::fit(const Matrix& X, const std::vector<double>& y) {
    int n = X.getRows();
    
    if (y.size() != n) {
        throw std::invalid_argument("Number of samples in X and y must match");
    }
    
    std::cout << "Creating polynomial features (degree " << degree << ")..." << std::endl;
    
    // Create polynomial features
    Matrix X_poly = createPolynomialFeatures(X);
    int p = X_poly.getCols();
    
    std::cout << "Feature matrix shape: " << n << " x " << p << std::endl;
    std::cout << "Fitting regression..." << std::endl;
    
    // Calculate intercept (mean of y)
    intercept = calculateMean(y);
    
    // Center y
    std::vector<double> y_centered(n);
    for (int i = 0; i < n; i++) {
        y_centered[i] = y[i] - intercept;
    }
    
    // Calculate β = (X^T * X)^(-1) * X^T * y
    Matrix X_T = X_poly.transpose();
    Matrix XTX = X_T.multiply(X_poly);
    
    // Add regularization to diagonal
    for (int i = 0; i < p; i++) {
        XTX.set(i, i, XTX.get(i, i) + 1e-3);
    }
    
    std::cout << "Calculating matrix inverse..." << std::endl;
    Matrix XTX_inv;
    try {
        XTX_inv = XTX.inverse();
    } catch (const std::exception& e) {
        std::cerr << "Warning: Matrix inversion failed. Using stronger regularization." << std::endl;
        // Add stronger regularization
        for (int i = 0; i < p; i++) {
            XTX.set(i, i, XTX.get(i, i) + 1e-2);
        }
        XTX_inv = XTX.inverse();
    }
    
    // XTX_inv * X^T
    Matrix temp = XTX_inv.multiply(X_T);
    
    // temp * y
    coefficients.resize(p);
    for (int i = 0; i < p; i++) {
        coefficients[i] = 0.0;
        for (int j = 0; j < n; j++) {
            coefficients[i] += temp.get(i, j) * y_centered[j];
        }
    }
    
    fitted = true;
    std::cout << "Polynomial regression fitting complete!" << std::endl;
}

// Predict
std::vector<double> PolynomialRegression::predict(const Matrix& X) const {
    if (!fitted) {
        throw std::runtime_error("Model must be fitted before prediction");
    }
    
    Matrix X_poly = createPolynomialFeatures(X);
    
    int n = X_poly.getRows();
    int p = X_poly.getCols();
    
    if (coefficients.size() != p) {
        throw std::invalid_argument("Number of features in X must match fitted model");
    }
    
    std::vector<double> predictions(n);
    
    for (int i = 0; i < n; i++) {
        double pred = intercept;
        for (int j = 0; j < p; j++) {
            pred += X_poly.get(i, j) * coefficients[j];
        }
        predictions[i] = pred;
    }
    
    return predictions;
}

// Calculate MSE
double PolynomialRegression::calculateMSE(const std::vector<double>& y_true, const std::vector<double>& y_pred) const {
    if (y_true.size() != y_pred.size()) {
        throw std::invalid_argument("y_true and y_pred must have same size");
    }
    
    double mse = 0.0;
    int n = y_true.size();
    
    for (int i = 0; i < n; i++) {
        double diff = y_true[i] - y_pred[i];
        mse += diff * diff;
    }
    
    return mse / n;
}

// Calculate R² Score
double PolynomialRegression::calculateR2(const std::vector<double>& y_true, const std::vector<double>& y_pred) const {
    if (y_true.size() != y_pred.size()) {
        throw std::invalid_argument("y_true and y_pred must have same size");
    }
    
    double mean_y = calculateMean(y_true);
    
    double ss_res = 0.0;  // Residual sum of squares
    double ss_tot = 0.0;  // Total sum of squares
    
    int n = y_true.size();
    for (int i = 0; i < n; i++) {
        double diff_pred = y_true[i] - y_pred[i];
        double diff_mean = y_true[i] - mean_y;
        ss_res += diff_pred * diff_pred;
        ss_tot += diff_mean * diff_mean;
    }
    
    if (ss_tot < 1e-10) {
        return 0.0;
    }
    
    return 1.0 - (ss_res / ss_tot);
}
