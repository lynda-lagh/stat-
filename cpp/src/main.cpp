#include "../include/Matrix.h"
#include "../include/CSVReader.h"
#include "../include/DataProcessor.h"
#include "../include/PCA.h"
#include "../include/LinearRegression.h"
#include <iostream>
#include <iomanip>
#include <chrono>

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "    ACPR: PCA + Linear Regression      " << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;
    
    try {
        // ========================================
        // STEP 1: Load Data
        // ========================================
        std::cout << "STEP 1: Loading data..." << std::endl;
        
        auto start_total = std::chrono::high_resolution_clock::now();
        
        Matrix X_train = CSVReader::readCSV("../data_heart_rate/X_train.csv", true);
        std::vector<double> y_train = CSVReader::readCSVVector("../data_heart_rate/y_train.csv", true);
        Matrix X_test = CSVReader::readCSV("../data_heart_rate/X_test.csv", true);
        std::vector<double> y_test = CSVReader::readCSVVector("../data_heart_rate/y_test.csv", true);
        
        std::cout << "Training set: " << X_train.getRows() << " samples, " 
                  << X_train.getCols() << " features" << std::endl;
        std::cout << "Test set: " << X_test.getRows() << " samples" << std::endl;
        std::cout << std::endl;
        
        // ========================================
        // STEP 2: Standardize Data
        // ========================================
        std::cout << "STEP 2: Standardizing data..." << std::endl;
        
        std::vector<double> means, stds;
        Matrix X_train_std = DataProcessor::standardize(X_train, means, stds);
        Matrix X_test_std = DataProcessor::applyStandardization(X_test, means, stds);
        
        std::cout << "Data standardized (mean=0, std=1)" << std::endl;
        std::cout << std::endl;
        
        // ========================================
        // STEP 3: Apply PCA
        // ========================================
        std::cout << "STEP 3: Applying PCA..." << std::endl;
        
        int n_components = 5;
        PCA pca;
        pca.fit(X_train_std, n_components);
        
        Matrix X_train_pca = pca.transform(X_train_std);
        Matrix X_test_pca = pca.transform(X_test_std);
        
        std::cout << "Reduced from " << X_train.getCols() << " features to " 
                  << n_components << " principal components" << std::endl;
        
        // Print explained variance
        std::vector<double> explained_var = pca.getExplainedVarianceRatio();
        std::cout << "\nExplained variance ratio:" << std::endl;
        double cumulative = 0.0;
        for (int i = 0; i < explained_var.size(); i++) {
            cumulative += explained_var[i];
            std::cout << "  PC" << (i+1) << ": " << std::fixed << std::setprecision(4) 
                      << (explained_var[i] * 100) << "% (cumulative: " 
                      << (cumulative * 100) << "%)" << std::endl;
        }
        std::cout << std::endl;
        
        // ========================================
        // STEP 4: Train Linear Regression
        // ========================================
        std::cout << "STEP 4: Training linear regression on principal components..." << std::endl;
        
        LinearRegression model;
        model.fit(X_train_pca, y_train);
        std::cout << std::endl;
        
        // ========================================
        // STEP 5: Make Predictions
        // ========================================
        std::cout << "STEP 5: Making predictions..." << std::endl;
        
        std::vector<double> y_train_pred = model.predict(X_train_pca);
        std::vector<double> y_test_pred = model.predict(X_test_pca);
        
        std::cout << "Predictions complete!" << std::endl;
        std::cout << std::endl;
        
        // ========================================
        // STEP 6: Evaluate Model
        // ========================================
        std::cout << "STEP 6: Evaluating model..." << std::endl;
        std::cout << "========================================" << std::endl;
        
        double train_mse = model.calculateMSE(y_train, y_train_pred);
        double train_r2 = model.calculateR2(y_train, y_train_pred);
        double test_mse = model.calculateMSE(y_test, y_test_pred);
        double test_r2 = model.calculateR2(y_test, y_test_pred);
        
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "\nTraining Set Performance:" << std::endl;
        std::cout << "  MSE:      " << train_mse << std::endl;
        std::cout << "  RMSE:     " << std::sqrt(train_mse) << std::endl;
        std::cout << "  R² Score: " << std::setprecision(4) << train_r2 << std::endl;
        
        std::cout << "\nTest Set Performance:" << std::endl;
        std::cout << "  MSE:      " << std::setprecision(2) << test_mse << std::endl;
        std::cout << "  RMSE:     " << std::sqrt(test_mse) << std::endl;
        std::cout << "  R² Score: " << std::setprecision(4) << test_r2 << std::endl;
        
        // ========================================
        // STEP 7: Show Sample Predictions
        // ========================================
        std::cout << "\n========================================" << std::endl;
        std::cout << "Sample Predictions (first 10 test samples):" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << std::setw(12) << "Actual" << std::setw(15) << "Predicted" 
                  << std::setw(15) << "Difference" << std::endl;
        std::cout << "----------------------------------------" << std::endl;
        
        for (int i = 0; i < std::min(10, (int)y_test.size()); i++) {
            double diff = y_test[i] - y_test_pred[i];
            std::cout << std::setw(12) << std::setprecision(0) << y_test[i]
                      << std::setw(15) << y_test_pred[i]
                      << std::setw(15) << diff << std::endl;
        }
        
        // ========================================
        // Total Execution Time
        // ========================================
        auto end_total = std::chrono::high_resolution_clock::now();
        double time_total = std::chrono::duration<double>(end_total - start_total).count();
        
        std::cout << "\n========================================" << std::endl;
        std::cout << "Total Execution Time: " << std::setprecision(4) << time_total << " seconds" << std::endl;
        std::cout << "========================================" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
