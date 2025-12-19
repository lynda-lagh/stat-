#ifndef LINEARREGRESSION_H
#define LINEARREGRESSION_H

#include "Matrix.h"
#include <vector>

class LinearRegression {
private:
    std::vector<double> coefficients;
    double intercept;
    bool fitted;

public:
    LinearRegression();
    
    // Fit model: β = (X^T * X)^(-1) * X^T * y
    void fit(const Matrix& X, const std::vector<double>& y);
    
    // Predict: y_pred = X * β + intercept
    std::vector<double> predict(const Matrix& X) const;
    
    // Calculate Mean Squared Error
    double calculateMSE(const std::vector<double>& y_true, const std::vector<double>& y_pred) const;
    
    // Calculate R² Score
    double calculateR2(const std::vector<double>& y_true, const std::vector<double>& y_pred) const;
    
    // Get coefficients
    std::vector<double> getCoefficients() const { return coefficients; }
    
    // Get intercept
    double getIntercept() const { return intercept; }

private:
    // Calculate mean of vector
    double calculateMean(const std::vector<double>& vec) const;
};

#endif // LINEARREGRESSION_H
