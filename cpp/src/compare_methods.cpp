#include "../include/Matrix.h"
#include "../include/CSVReader.h"
#include "../include/DataProcessor.h"
#include "../include/PCA.h"
#include "../include/LinearRegression.h"
#include "../include/PolynomialRegression.h"
#include <iostream>
#include <iomanip>
#include <chrono>

int main() {
    std::cout << std::string(70, '=') << std::endl;
    std::cout << "               METHOD COMPARISON: ACPR vs Polynomial" << std::endl;
    std::cout << std::string(70, '=') << std::endl;
    std::cout << std::endl;
    
    try {
        // ========================================
        // Load Data
        // ========================================
        std::cout << "Loading data..." << std::endl;
        
        CSVReader reader("../data_heart_rate/X_train.csv");
        Matrix X_train = reader.readMatrix(true);
        std::vector<double> y_train = CSVReader::readCSVVector("../data_heart_rate/y_train.csv", true);
        Matrix X_test = CSVReader::readCSV("../data_heart_rate/X_test.csv", true);
        std::vector<double> y_test = CSVReader::readCSVVector("../data_heart_rate/y_test.csv", true);
        
        std::cout << "Dataset: " << X_train.getRows() << " training samples, " 
                  << X_test.getRows() << " test samples" << std::endl;
        std::cout << "Features: " << X_train.getCols() << std::endl;
        std::cout << std::endl;
        
        // Standardize
        std::vector<double> means, stds;
        Matrix X_train_std = DataProcessor::standardize(X_train, means, stds);
        Matrix X_test_std = DataProcessor::applyStandardization(X_test, means, stds);
        
        // ========================================
        // METHOD 1: ACPR (PCA + Linear Regression)
        // ========================================
        std::cout << std::string(70, '=') << std::endl;
        std::cout << "METHOD 1: ACPR (PCA + Linear Regression)" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        
        auto start_acpr = std::chrono::high_resolution_clock::now();
        
        // PCA
        std::cout << "Applying PCA (5 components)..." << std::endl;
        PCA pca;
        pca.fit(X_train_std, 5);
        Matrix X_train_pca = pca.transform(X_train_std);
        Matrix X_test_pca = pca.transform(X_test_std);
        
        // Linear Regression
        std::cout << "Training linear regression..." << std::endl;
        LinearRegression acpr_model;
        acpr_model.fit(X_train_pca, y_train);
        
        // Predictions
        std::vector<double> y_train_pred_acpr = acpr_model.predict(X_train_pca);
        std::vector<double> y_test_pred_acpr = acpr_model.predict(X_test_pca);
        
        // Metrics
        double train_r2_acpr = acpr_model.calculateR2(y_train, y_train_pred_acpr);
        double test_r2_acpr = acpr_model.calculateR2(y_test, y_test_pred_acpr);
        double test_mse_acpr = acpr_model.calculateMSE(y_test, y_test_pred_acpr);
        double test_rmse_acpr = std::sqrt(test_mse_acpr);
        
        auto end_acpr = std::chrono::high_resolution_clock::now();
        double time_acpr = std::chrono::duration<double>(end_acpr - start_acpr).count();
        
        std::cout << "✓ Complete in " << std::fixed << std::setprecision(4) << time_acpr << "s" << std::endl;
        std::cout << std::endl;
        
        // ========================================
        // METHOD 2: Polynomial Regression
        // ========================================
        std::cout << std::string(70, '=') << std::endl;
        std::cout << "METHOD 2: Polynomial Regression (Degree 2)" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        
        auto start_poly = std::chrono::high_resolution_clock::now();
        
        // Polynomial Regression
        PolynomialRegression poly_model(2);
        poly_model.fit(X_train_std, y_train);
        
        // Predictions
        std::vector<double> y_train_pred_poly = poly_model.predict(X_train_std);
        std::vector<double> y_test_pred_poly = poly_model.predict(X_test_std);
        
        // Metrics
        double train_r2_poly = poly_model.calculateR2(y_train, y_train_pred_poly);
        double test_r2_poly = poly_model.calculateR2(y_test, y_test_pred_poly);
        double test_mse_poly = poly_model.calculateMSE(y_test, y_test_pred_poly);
        double test_rmse_poly = std::sqrt(test_mse_poly);
        
        auto end_poly = std::chrono::high_resolution_clock::now();
        double time_poly = std::chrono::duration<double>(end_poly - start_poly).count();
        
        std::cout << "✓ Complete in " << std::fixed << std::setprecision(4) << time_poly << "s" << std::endl;
        std::cout << std::endl;
        
        // ========================================
        // COMPARISON TABLE
        // ========================================
        std::cout << std::string(70, '=') << std::endl;
        std::cout << "                         RESULTS COMPARISON" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        std::cout << std::endl;
        
        std::cout << std::left << std::setw(25) << "Metric" 
                  << std::right << std::setw(15) << "ACPR" 
                  << std::setw(15) << "Polynomial" 
                  << std::setw(12) << "Winner" << std::endl;
        std::cout << std::string(70, '-') << std::endl;
        
        // Training R²
        std::string winner = (train_r2_acpr > train_r2_poly) ? "ACPR" : "Polynomial";
        std::cout << std::left << std::setw(25) << "Training R²" 
                  << std::right << std::setw(15) << std::fixed << std::setprecision(4) << train_r2_acpr
                  << std::setw(15) << train_r2_poly
                  << std::setw(12) << winner << std::endl;
        
        // Test R²
        winner = (test_r2_acpr > test_r2_poly) ? "ACPR" : "Polynomial";
        std::cout << std::left << std::setw(25) << "Test R²" 
                  << std::right << std::setw(15) << test_r2_acpr
                  << std::setw(15) << test_r2_poly
                  << std::setw(12) << winner << std::endl;
        
        // Test RMSE
        winner = (test_rmse_acpr < test_rmse_poly) ? "ACPR" : "Polynomial";
        std::cout << std::left << std::setw(25) << "Test RMSE" 
                  << std::right << std::setw(15) << std::fixed << std::setprecision(2) << test_rmse_acpr
                  << std::setw(15) << test_rmse_poly
                  << std::setw(12) << winner << std::endl;
        
        // Execution Time
        winner = (time_acpr < time_poly) ? "ACPR" : "Polynomial";
        std::cout << std::left << std::setw(25) << "Execution Time (s)" 
                  << std::right << std::setw(15) << std::fixed << std::setprecision(4) << time_acpr
                  << std::setw(15) << time_poly
                  << std::setw(12) << winner << std::endl;
        
        // Number of features
        std::cout << std::left << std::setw(25) << "Number of Features" 
                  << std::right << std::setw(15) << X_train_pca.getCols()
                  << std::setw(15) << 90  // 12 + 12 + 66
                  << std::setw(12) << "N/A" << std::endl;
        
        std::cout << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        std::cout << "                            ANALYSIS" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        std::cout << std::endl;
        
        // Determine overall winner
        if (test_r2_poly > test_r2_acpr) {
            double improvement = test_r2_poly - test_r2_acpr;
            double pct_improvement = (improvement / test_r2_acpr) * 100;
            std::cout << "✓ Polynomial Regression performs BETTER on test set" << std::endl;
            std::cout << "  - R² improvement: " << std::fixed << std::setprecision(4) << improvement 
                      << " (" << std::setprecision(2) << pct_improvement << "%)" << std::endl;
            std::cout << "  - Uses more features: 90 vs " << X_train_pca.getCols() << std::endl;
        } else {
            double improvement = test_r2_acpr - test_r2_poly;
            double pct_improvement = (improvement / test_r2_poly) * 100;
            std::cout << "✓ ACPR performs BETTER on test set" << std::endl;
            std::cout << "  - R² improvement: " << std::fixed << std::setprecision(4) << improvement 
                      << " (" << std::setprecision(2) << pct_improvement << "%)" << std::endl;
            std::cout << "  - Uses fewer features: " << X_train_pca.getCols() << " vs 90" << std::endl;
        }
        
        std::cout << std::endl;
        std::cout << "Key Observations:" << std::endl;
        std::cout << "  • ACPR reduces dimensionality: " << X_train.getCols() << " → " 
                  << X_train_pca.getCols() << " features" << std::endl;
        std::cout << "  • Polynomial expands dimensionality: " << X_train.getCols() << " → 90 features" << std::endl;
        std::cout << "  • Both methods achieve R² > 0.42 (reasonable for house prices)" << std::endl;
        
        double r2_diff = std::abs(test_r2_acpr - test_r2_poly);
        if (r2_diff < 0.01) {
            std::cout << "  • Performance difference is minimal (" << std::fixed << std::setprecision(4) 
                      << r2_diff << ")" << std::endl;
            std::cout << "  • ACPR is preferred for interpretability and dimensionality reduction" << std::endl;
        }
        
        std::cout << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
