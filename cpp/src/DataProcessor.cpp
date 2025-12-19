#include "../include/DataProcessor.h"
#include <cmath>
#include <stdexcept>

// Calculate mean of each column
std::vector<double> DataProcessor::calculateMeans(const Matrix& X) {
    int rows = X.getRows();
    int cols = X.getCols();
    std::vector<double> means(cols, 0.0);
    
    for (int j = 0; j < cols; j++) {
        double sum = 0.0;
        for (int i = 0; i < rows; i++) {
            sum += X.get(i, j);
        }
        means[j] = sum / rows;
    }
    
    return means;
}

// Calculate standard deviation of each column
std::vector<double> DataProcessor::calculateStds(const Matrix& X) {
    std::vector<double> means = calculateMeans(X);
    return calculateStds(X, means);
}

// Calculate standard deviation with given means
std::vector<double> DataProcessor::calculateStds(const Matrix& X, const std::vector<double>& means) {
    int rows = X.getRows();
    int cols = X.getCols();
    
    if (means.size() != cols) {
        throw std::invalid_argument("Means vector size must match number of columns");
    }
    
    std::vector<double> stds(cols, 0.0);
    
    for (int j = 0; j < cols; j++) {
        double variance = 0.0;
        for (int i = 0; i < rows; i++) {
            double diff = X.get(i, j) - means[j];
            variance += diff * diff;
        }
        variance /= rows;
        stds[j] = std::sqrt(variance);
        
        // Avoid division by zero
        if (stds[j] < 1e-10) {
            stds[j] = 1.0;
        }
    }
    
    return stds;
}

// Standardize matrix and return means and stds
Matrix DataProcessor::standardize(const Matrix& X, std::vector<double>& means, std::vector<double>& stds) {
    int rows = X.getRows();
    int cols = X.getCols();
    
    // Calculate means and stds
    means = calculateMeans(X);
    stds = calculateStds(X, means);
    
    // Standardize (with OpenMP parallelization)
    Matrix X_std(rows, cols);
    
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            X_std.set(i, j, (X.get(i, j) - means[j]) / stds[j]);
        }
    }
    
    return X_std;
}

// Apply standardization using pre-computed means and stds
Matrix DataProcessor::applyStandardization(const Matrix& X, const std::vector<double>& means, const std::vector<double>& stds) {
    int rows = X.getRows();
    int cols = X.getCols();
    
    if (means.size() != cols || stds.size() != cols) {
        throw std::invalid_argument("Means and stds vectors size must match number of columns");
    }
    
    Matrix X_std(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            X_std.set(i, j, (X.get(i, j) - means[j]) / stds[j]);
        }
    }
    
    return X_std;
}
