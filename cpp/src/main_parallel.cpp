#include "../include/Matrix.h"
#include "../include/CSVReader.h"
#include "../include/DataProcessor.h"
#include "../include/PCA.h"
#include "../include/LinearRegression.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <omp.h>

void runACPR(int num_threads) {
    omp_set_num_threads(num_threads);
    
    std::cout << "\n" << std::string(70, '=') << std::endl;
    std::cout << "Running ACPR with " << num_threads << " thread(s)" << std::endl;
    std::cout << std::string(70, '=') << std::endl;
    
    auto start_total = std::chrono::high_resolution_clock::now();
    
    try {
        // Load Heart Rate Data
        Matrix X_train = CSVReader::readCSV("../data_heart_rate/X_train.csv", true);
        std::vector<double> y_train = CSVReader::readCSVVector("../data_heart_rate/y_train.csv", true);
        Matrix X_test = CSVReader::readCSV("../data_heart_rate/X_test.csv", true);
        std::vector<double> y_test = CSVReader::readCSVVector("../data_heart_rate/y_test.csv", true);
        
        // Standardize Data
        std::vector<double> means, stds;
        Matrix X_train_std = DataProcessor::standardize(X_train, means, stds);
        Matrix X_test_std = DataProcessor::applyStandardization(X_test, means, stds);
        
        // Apply PCA
        PCA pca;
        pca.fit(X_train_std, 5);
        Matrix X_train_pca = pca.transform(X_train_std);
        Matrix X_test_pca = pca.transform(X_test_std);
        
        // Train Linear Regression
        LinearRegression model;
        model.fit(X_train_pca, y_train);
        
        // Make Predictions
        std::vector<double> y_test_pred = model.predict(X_test_pca);
        
        // Evaluate
        double test_r2 = model.calculateR2(y_test, y_test_pred);
        double test_mse = model.calculateMSE(y_test, y_test_pred);
        
        auto end_total = std::chrono::high_resolution_clock::now();
        double time_total = std::chrono::duration<double>(end_total - start_total).count();
        
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Test R² Score: " << test_r2 << std::endl;
        std::cout << "Test RMSE:     " << std::setprecision(2) << std::sqrt(test_mse) << std::endl;
        std::cout << "Execution Time: " << std::setprecision(4) << time_total << " seconds" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
    }
}

int main() {
    std::cout << std::string(70, '=') << std::endl;
    std::cout << "    ACPR with OpenMP Parallelization - Performance Test" << std::endl;
    std::cout << std::string(70, '=') << std::endl;
    std::cout << std::endl;
    
    // Get maximum number of threads available
    int max_threads = omp_get_max_threads();
    std::cout << "Maximum threads available: " << max_threads << std::endl;
    std::cout << std::endl;
    
    // Test with different thread counts
    std::vector<int> thread_counts = {1, 2, 4, 8, 12};
    std::vector<double> execution_times;
    
    for (int threads : thread_counts) {
        if (threads <= max_threads) {
            auto start = std::chrono::high_resolution_clock::now();
            runACPR(threads);
            auto end = std::chrono::high_resolution_clock::now();
            double time = std::chrono::duration<double>(end - start).count();
            execution_times.push_back(time);
        }
    }
    
    // Calculate and display speedup
    if (!execution_times.empty()) {
        std::cout << "\n" << std::string(70, '=') << std::endl;
        std::cout << "                    PARALLELIZATION ANALYSIS" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        std::cout << std::endl;
        
        double baseline = execution_times[0];  // 1 thread time
        
        std::cout << std::left << std::setw(15) << "Threads" 
                  << std::right << std::setw(15) << "Time (s)" 
                  << std::setw(15) << "Speedup" 
                  << std::setw(15) << "Efficiency" << std::endl;
        std::cout << std::string(60, '-') << std::endl;
        
        for (size_t i = 0; i < execution_times.size(); i++) {
            int threads = thread_counts[i];
            double time = execution_times[i];
            double speedup = baseline / time;
            double efficiency = speedup / threads;
            
            std::cout << std::left << std::setw(15) << threads
                      << std::right << std::setw(15) << std::fixed << std::setprecision(4) << time
                      << std::setw(15) << std::setprecision(2) << speedup << "x"
                      << std::setw(15) << std::setprecision(1) << (efficiency * 100) << "%" << std::endl;
        }
        
        std::cout << std::endl;
        std::cout << "Speedup = Time(1 thread) / Time(N threads)" << std::endl;
        std::cout << "Efficiency = Speedup / Number of threads" << std::endl;
        std::cout << std::endl;
        std::cout << std::string(70, '=') << std::endl;
    }
    
    return 0;
}
