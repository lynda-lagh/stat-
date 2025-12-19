#include "../include/Matrix.h"

// Constructors
Matrix::Matrix() : rows(0), cols(0) {
    // Default constructor - creates empty matrix
}

Matrix::Matrix(int rows, int cols) : rows(rows), cols(cols) {
    data.resize(rows, std::vector<double>(cols, 0.0));
}

Matrix::Matrix(const std::vector<std::vector<double>>& data) {
    this->data = data;
    this->rows = data.size();
    this->cols = data.empty() ? 0 : data[0].size();
}

Matrix::Matrix(const Matrix& other) {
    this->data = other.data;
    this->rows = other.rows;
    this->cols = other.cols;
}

// Getters
double Matrix::get(int i, int j) const {
    if (i < 0 || i >= rows || j < 0 || j >= cols) {
        throw std::out_of_range("Matrix index out of range");
    }
    return data[i][j];
}

std::vector<double> Matrix::getRow(int i) const {
    if (i < 0 || i >= rows) {
        throw std::out_of_range("Row index out of range");
    }
    return data[i];
}

std::vector<double> Matrix::getCol(int j) const {
    if (j < 0 || j >= cols) {
        throw std::out_of_range("Column index out of range");
    }
    std::vector<double> col(rows);
    for (int i = 0; i < rows; i++) {
        col[i] = data[i][j];
    }
    return col;
}

// Setters
void Matrix::set(int i, int j, double value) {
    if (i < 0 || i >= rows || j < 0 || j >= cols) {
        throw std::out_of_range("Matrix index out of range");
    }
    data[i][j] = value;
}

void Matrix::setRow(int i, const std::vector<double>& row) {
    if (i < 0 || i >= rows) {
        throw std::out_of_range("Row index out of range");
    }
    if (row.size() != cols) {
        throw std::invalid_argument("Row size mismatch");
    }
    data[i] = row;
}

void Matrix::setCol(int j, const std::vector<double>& col) {
    if (j < 0 || j >= cols) {
        throw std::out_of_range("Column index out of range");
    }
    if (col.size() != rows) {
        throw std::invalid_argument("Column size mismatch");
    }
    for (int i = 0; i < rows; i++) {
        data[i][j] = col[i];
    }
}

// Transpose (with OpenMP parallelization)
Matrix Matrix::transpose() const {
    Matrix result(cols, rows);
    
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            result.data[j][i] = data[i][j];
        }
    }
    return result;
}

// Matrix multiplication (with OpenMP parallelization)
Matrix Matrix::multiply(const Matrix& other) const {
    if (cols != other.rows) {
        throw std::invalid_argument("Matrix dimensions incompatible for multiplication");
    }
    
    Matrix result(rows, other.cols);
    
    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < other.cols; j++) {
            double sum = 0.0;
            for (int k = 0; k < cols; k++) {
                sum += data[i][k] * other.data[k][j];
            }
            result.data[i][j] = sum;
        }
    }
    return result;
}

// Matrix addition
Matrix Matrix::add(const Matrix& other) const {
    if (rows != other.rows || cols != other.cols) {
        throw std::invalid_argument("Matrix dimensions must match for addition");
    }
    
    Matrix result(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            result.data[i][j] = data[i][j] + other.data[i][j];
        }
    }
    return result;
}

// Matrix subtraction
Matrix Matrix::subtract(const Matrix& other) const {
    if (rows != other.rows || cols != other.cols) {
        throw std::invalid_argument("Matrix dimensions must match for subtraction");
    }
    
    Matrix result(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            result.data[i][j] = data[i][j] - other.data[i][j];
        }
    }
    return result;
}

// Scalar multiplication
Matrix Matrix::scalarMultiply(double scalar) const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            result.data[i][j] = data[i][j] * scalar;
        }
    }
    return result;
}

// Matrix inverse using Gauss-Jordan elimination
Matrix Matrix::inverse() const {
    if (rows != cols) {
        throw std::invalid_argument("Matrix must be square for inversion");
    }
    
    int n = rows;
    // Create augmented matrix [A | I]
    std::vector<std::vector<double>> aug(n, std::vector<double>(2 * n));
    
    // Fill augmented matrix
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            aug[i][j] = data[i][j];
            aug[i][j + n] = (i == j) ? 1.0 : 0.0;
        }
    }
    
    // Gauss-Jordan elimination
    for (int i = 0; i < n; i++) {
        // Find pivot
        int maxRow = i;
        for (int k = i + 1; k < n; k++) {
            if (std::abs(aug[k][i]) > std::abs(aug[maxRow][i])) {
                maxRow = k;
            }
        }
        
        // Swap rows
        std::swap(aug[i], aug[maxRow]);
        
        // Check for singular matrix
        if (std::abs(aug[i][i]) < 1e-10) {
            throw std::runtime_error("Matrix is singular and cannot be inverted");
        }
        
        // Scale pivot row
        double pivot = aug[i][i];
        for (int j = 0; j < 2 * n; j++) {
            aug[i][j] /= pivot;
        }
        
        // Eliminate column
        for (int k = 0; k < n; k++) {
            if (k != i) {
                double factor = aug[k][i];
                for (int j = 0; j < 2 * n; j++) {
                    aug[k][j] -= factor * aug[i][j];
                }
            }
        }
    }
    
    // Extract inverse matrix
    Matrix result(n, n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            result.data[i][j] = aug[i][j + n];
        }
    }
    
    return result;
}

// Determinant (using LU decomposition)
double Matrix::determinant() const {
    if (rows != cols) {
        throw std::invalid_argument("Matrix must be square for determinant");
    }
    
    int n = rows;
    std::vector<std::vector<double>> temp = data;
    double det = 1.0;
    
    for (int i = 0; i < n; i++) {
        // Find pivot
        int maxRow = i;
        for (int k = i + 1; k < n; k++) {
            if (std::abs(temp[k][i]) > std::abs(temp[maxRow][i])) {
                maxRow = k;
            }
        }
        
        if (maxRow != i) {
            std::swap(temp[i], temp[maxRow]);
            det *= -1;
        }
        
        if (std::abs(temp[i][i]) < 1e-10) {
            return 0.0;
        }
        
        det *= temp[i][i];
        
        // Eliminate below
        for (int k = i + 1; k < n; k++) {
            double factor = temp[k][i] / temp[i][i];
            for (int j = i; j < n; j++) {
                temp[k][j] -= factor * temp[i][j];
            }
        }
    }
    
    return det;
}

// Utility functions
void Matrix::print() const {
    std::cout << std::fixed << std::setprecision(4);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            std::cout << std::setw(10) << data[i][j] << " ";
        }
        std::cout << std::endl;
    }
}

void Matrix::fill(double value) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            data[i][j] = value;
        }
    }
}

Matrix Matrix::identity(int size) {
    Matrix result(size, size);
    for (int i = 0; i < size; i++) {
        result.data[i][i] = 1.0;
    }
    return result;
}

Matrix Matrix::zeros(int rows, int cols) {
    return Matrix(rows, cols);
}

Matrix Matrix::ones(int rows, int cols) {
    Matrix result(rows, cols);
    result.fill(1.0);
    return result;
}

// Operator overloading
Matrix Matrix::operator+(const Matrix& other) const {
    return add(other);
}

Matrix Matrix::operator-(const Matrix& other) const {
    return subtract(other);
}

Matrix Matrix::operator*(const Matrix& other) const {
    return multiply(other);
}

Matrix Matrix::operator*(double scalar) const {
    return scalarMultiply(scalar);
}

std::vector<double>& Matrix::operator[](int i) {
    if (i < 0 || i >= rows) {
        throw std::out_of_range("Row index out of range");
    }
    return data[i];
}

const std::vector<double>& Matrix::operator[](int i) const {
    if (i < 0 || i >= rows) {
        throw std::out_of_range("Row index out of range");
    }
    return data[i];
}
