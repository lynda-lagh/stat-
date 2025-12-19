#ifndef CSVREADER_H
#define CSVREADER_H

#include "Matrix.h"
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

class CSVReader {
public:
    // Read CSV file into Matrix (skip header)
    static Matrix readCSV(const std::string& filename, bool hasHeader = true);
    
    // Read CSV file into vector (for target variable)
    static std::vector<double> readCSVVector(const std::string& filename, bool hasHeader = true);
    
    // Get number of rows and columns in CSV
    static std::pair<int, int> getCSVDimensions(const std::string& filename, bool hasHeader = true);

private:
    // Helper function to split string by delimiter
    static std::vector<std::string> split(const std::string& str, char delimiter);
};

#endif // CSVREADER_H
