#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <iomanip>

class Matrix {
private:
    std::vector<std::vector<double>> data;
    int rows;
    int cols;

public:
    // Constructors
    Matrix();  // Default constructor
    Matrix(int rows, int cols);
    Matrix(const std::vector<std::vector<double>>& data);
    Matrix(const Matrix& other);
    
    // Getters
    int getRows() const { return rows; }
    int getCols() const { return cols; }
    double get(int i, int j) const;
    std::vector<double> getRow(int i) const;
    std::vector<double> getCol(int j) const;
    
    // Setters
    void set(int i, int j, double value);
    void setRow(int i, const std::vector<double>& row);
    void setCol(int j, const std::vector<double>& col);
    
    // Basic operations
    Matrix transpose() const;
    Matrix multiply(const Matrix& other) const;
    Matrix add(const Matrix& other) const;
    Matrix subtract(const Matrix& other) const;
    Matrix scalarMultiply(double scalar) const;
    
    // Advanced operations
    Matrix inverse() const;
    double determinant() const;
    
    // Utility functions
    void print() const;
    void fill(double value);
    static Matrix identity(int size);
    static Matrix zeros(int rows, int cols);
    static Matrix ones(int rows, int cols);
    
    // Operator overloading
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(double scalar) const;
    
    // Access operator
    std::vector<double>& operator[](int i);
    const std::vector<double>& operator[](int i) const;
};

#endif // MATRIX_H
