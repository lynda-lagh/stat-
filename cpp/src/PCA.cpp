#include "../include/PCA.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <iostream>

PCA::PCA() : n_components(0), fitted(false), eigenvectors(0, 0) {}

// Calculate covariance matrix: Cov = (X^T * X) / n
Matrix PCA::calculateCovarianceMatrix(const Matrix& X_std) const {
    int n = X_std.getRows();
    int p = X_std.getCols();
    
    // X^T * X
    Matrix X_T = X_std.transpose();
    Matrix cov = X_T.multiply(X_std);
    
    // Divide by n
    cov = cov.scalarMultiply(1.0 / n);
    
    return cov;
}

// Power iteration to find dominant eigenvector
std::pair<double, std::vector<double>> PCA::powerIteration(const Matrix& A, int maxIter) const {
    int n = A.getRows();
    
    // Initialize random vector
    std::vector<double> v(n, 1.0);
    double norm = 0.0;
    for (int i = 0; i < n; i++) {
        norm += v[i] * v[i];
    }
    norm = std::sqrt(norm);
    for (int i = 0; i < n; i++) {
        v[i] /= norm;
    }
    
    double eigenvalue = 0.0;
    
    for (int iter = 0; iter < maxIter; iter++) {
        // v_new = A * v
        std::vector<double> v_new(n, 0.0);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                v_new[i] += A.get(i, j) * v[j];
            }
        }
        
        // Calculate eigenvalue (Rayleigh quotient)
        double numerator = 0.0;
        double denominator = 0.0;
        for (int i = 0; i < n; i++) {
            numerator += v[i] * v_new[i];
            denominator += v[i] * v[i];
        }
        eigenvalue = numerator / denominator;
        
        // Normalize v_new
        norm = 0.0;
        for (int i = 0; i < n; i++) {
            norm += v_new[i] * v_new[i];
        }
        norm = std::sqrt(norm);
        
        if (norm < 1e-10) {
            break;
        }
        
        for (int i = 0; i < n; i++) {
            v_new[i] /= norm;
        }
        
        // Check convergence
        double diff = 0.0;
        for (int i = 0; i < n; i++) {
            diff += (v_new[i] - v[i]) * (v_new[i] - v[i]);
        }
        
        v = v_new;
        
        if (std::sqrt(diff) < 1e-6) {
            break;
        }
    }
    
    return std::make_pair(eigenvalue, v);
}

// Deflate matrix: A' = A - λ * v * v^T
Matrix PCA::deflateMatrix(const Matrix& A, double eigenvalue, const std::vector<double>& eigenvector) const {
    int n = A.getRows();
    Matrix A_deflated(n, n);
    
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A_deflated.set(i, j, A.get(i, j) - eigenvalue * eigenvector[i] * eigenvector[j]);
        }
    }
    
    return A_deflated;
}

// Calculate eigenvectors using power iteration with deflation
void PCA::calculateEigenVectors(const Matrix& covMatrix, int n_components) {
    int n = covMatrix.getRows();
    
    if (n_components > n) {
        n_components = n;
    }
    
    eigenvalues.clear();
    std::vector<std::vector<double>> eigenvectors_data;
    
    Matrix A = covMatrix;
    
    for (int i = 0; i < n_components; i++) {
        // Find dominant eigenvector
        auto result = powerIteration(A);
        double eigenvalue = result.first;
        std::vector<double> eigenvector = result.second;
        
        eigenvalues.push_back(eigenvalue);
        eigenvectors_data.push_back(eigenvector);
        
        // Deflate matrix for next iteration
        if (i < n_components - 1) {
            A = deflateMatrix(A, eigenvalue, eigenvector);
        }
    }
    
    // Create eigenvectors matrix (each column is an eigenvector)
    eigenvectors = Matrix(n, n_components);
    for (int j = 0; j < n_components; j++) {
        for (int i = 0; i < n; i++) {
            eigenvectors.set(i, j, eigenvectors_data[j][i]);
        }
    }
}

// Fit PCA
void PCA::fit(const Matrix& X_std, int n_components) {
    this->n_components = n_components;
    
    std::cout << "Calculating covariance matrix..." << std::endl;
    Matrix covMatrix = calculateCovarianceMatrix(X_std);
    
    std::cout << "Finding " << n_components << " principal components..." << std::endl;
    calculateEigenVectors(covMatrix, n_components);
    
    fitted = true;
    std::cout << "PCA fitting complete!" << std::endl;
}

// Transform data
Matrix PCA::transform(const Matrix& X_std) const {
    if (!fitted) {
        throw std::runtime_error("PCA must be fitted before transform");
    }
    
    // X_pca = X_std * eigenvectors
    return X_std.multiply(eigenvectors);
}

// Fit and transform
Matrix PCA::fitTransform(const Matrix& X_std, int n_components) {
    fit(X_std, n_components);
    return transform(X_std);
}

// Get explained variance ratio
std::vector<double> PCA::getExplainedVarianceRatio() const {
    if (!fitted) {
        throw std::runtime_error("PCA must be fitted first");
    }
    
    double total = 0.0;
    for (double ev : eigenvalues) {
        total += ev;
    }
    
    std::vector<double> ratios;
    for (double ev : eigenvalues) {
        ratios.push_back(ev / total);
    }
    
    return ratios;
}
