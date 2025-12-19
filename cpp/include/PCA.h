#ifndef PCA_H
#define PCA_H

#include "Matrix.h"
#include <vector>

class PCA {
private:
    Matrix eigenvectors;
    std::vector<double> eigenvalues;
    int n_components;
    bool fitted;

public:
    PCA();
    
    // Fit PCA on standardized data
    void fit(const Matrix& X_std, int n_components);
    
    // Transform data to principal components
    Matrix transform(const Matrix& X_std) const;
    
    // Fit and transform in one step
    Matrix fitTransform(const Matrix& X_std, int n_components);
    
    // Get explained variance ratio
    std::vector<double> getExplainedVarianceRatio() const;
    
    // Get eigenvalues
    std::vector<double> getEigenvalues() const { return eigenvalues; }
    
    // Get eigenvectors
    Matrix getEigenvectors() const { return eigenvectors; }

private:
    // Calculate covariance matrix
    Matrix calculateCovarianceMatrix(const Matrix& X_std) const;
    
    // Find eigenvalues and eigenvectors using Power Iteration
    void calculateEigenVectors(const Matrix& covMatrix, int n_components);
    
    // Power iteration to find one eigenvector
    std::pair<double, std::vector<double>> powerIteration(const Matrix& A, int maxIter = 1000) const;
    
    // Deflate matrix after finding an eigenvector
    Matrix deflateMatrix(const Matrix& A, double eigenvalue, const std::vector<double>& eigenvector) const;
};

#endif // PCA_H
