#ifndef DATAPROCESSOR_H
#define DATAPROCESSOR_H

#include "Matrix.h"
#include <vector>

class DataProcessor {
public:
    // Standardize matrix: (X - mean) / std
    static Matrix standardize(const Matrix& X, std::vector<double>& means, std::vector<double>& stds);
    
    // Apply standardization using pre-computed means and stds
    static Matrix applyStandardization(const Matrix& X, const std::vector<double>& means, const std::vector<double>& stds);
    
    // Calculate mean of each column
    static std::vector<double> calculateMeans(const Matrix& X);
    
    // Calculate standard deviation of each column
    static std::vector<double> calculateStds(const Matrix& X);
    
    // Calculate standard deviation with given means
    static std::vector<double> calculateStds(const Matrix& X, const std::vector<double>& means);
};

#endif // DATAPROCESSOR_H
