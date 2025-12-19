#include "../include/CSVReader.h"
#include <iostream>

// Split string by delimiter
std::vector<std::string> CSVReader::split(const std::string& str, char delimiter) {
    std::vector<std::string> tokens;
    std::stringstream ss(str);
    std::string token;
    
    while (std::getline(ss, token, delimiter)) {
        tokens.push_back(token);
    }
    
    return tokens;
}

// Read CSV into Matrix
Matrix CSVReader::readCSV(const std::string& filename, bool hasHeader) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }
    
    std::vector<std::vector<double>> data;
    std::string line;
    bool firstLine = true;
    
    while (std::getline(file, line)) {
        // Skip header if present
        if (firstLine && hasHeader) {
            firstLine = false;
            continue;
        }
        
        // Skip empty lines
        if (line.empty()) {
            continue;
        }
        
        std::vector<std::string> tokens = split(line, ',');
        std::vector<double> row;
        
        for (const auto& token : tokens) {
            try {
                row.push_back(std::stod(token));
            } catch (const std::exception& e) {
                std::cerr << "Warning: Could not convert '" << token << "' to double, using 0.0" << std::endl;
                row.push_back(0.0);
            }
        }
        
        if (!row.empty()) {
            data.push_back(row);
        }
    }
    
    file.close();
    
    if (data.empty()) {
        throw std::runtime_error("No data read from file: " + filename);
    }
    
    return Matrix(data);
}

// Read CSV into vector (for single column)
std::vector<double> CSVReader::readCSVVector(const std::string& filename, bool hasHeader) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }
    
    std::vector<double> data;
    std::string line;
    bool firstLine = true;
    
    while (std::getline(file, line)) {
        // Skip header if present
        if (firstLine && hasHeader) {
            firstLine = false;
            continue;
        }
        
        // Skip empty lines
        if (line.empty()) {
            continue;
        }
        
        // Remove any trailing whitespace or commas
        line.erase(line.find_last_not_of(" \n\r\t,") + 1);
        
        try {
            data.push_back(std::stod(line));
        } catch (const std::exception& e) {
            std::cerr << "Warning: Could not convert '" << line << "' to double, using 0.0" << std::endl;
            data.push_back(0.0);
        }
    }
    
    file.close();
    
    if (data.empty()) {
        throw std::runtime_error("No data read from file: " + filename);
    }
    
    return data;
}

// Get CSV dimensions
std::pair<int, int> CSVReader::getCSVDimensions(const std::string& filename, bool hasHeader) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }
    
    int rows = 0;
    int cols = 0;
    std::string line;
    bool firstLine = true;
    
    while (std::getline(file, line)) {
        if (firstLine && hasHeader) {
            firstLine = false;
            continue;
        }
        
        if (!line.empty()) {
            if (cols == 0) {
                cols = split(line, ',').size();
            }
            rows++;
        }
    }
    
    file.close();
    return std::make_pair(rows, cols);
}
