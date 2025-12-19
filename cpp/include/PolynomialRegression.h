#ifndef POLYNOMIALREGRESSION_H
#define POLYNOMIALREGRESSION_H

#include "Matrix.h"
#include <vector>

class PolynomialRegression {
private:
    int degree;
    std::vector<double> coefficients;
    double intercept;
    bool fitted;

public:
    PolynomialRegression(int degree = 2);
    
    // Create polynomial features
    Matrix createPolynomialFeatures(const Matrix& X) const;
    
    // Fit model
    void fit(const Matrix& X, const std::vector<double>& y);
    
    // Predict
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

#endif // POLYNOMIALREGRESSION_H
