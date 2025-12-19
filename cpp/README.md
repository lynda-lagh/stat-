# ACPR C++ Implementation

## Requirements

- C++ compiler (g++ or MSVC)
- C++11 or later

## Installation

### Windows

**Option 1: MinGW (Recommended)**
1. Download MinGW from: https://sourceforge.net/projects/mingw/
2. Install and add to PATH
3. Verify: `g++ --version`

**Option 2: Visual Studio**
1. Install Visual Studio with C++ support
2. Use Developer Command Prompt

### Linux/Mac
```bash
# Usually pre-installed
g++ --version
```

## Compilation

### Using Makefile (Linux/Mac):
```bash
make
./acpr
```

### Using batch file (Windows with MinGW):
```bash
compile.bat
```

### Manual compilation (Windows):
```bash
g++ -std=c++11 -O3 -I./include -o acpr.exe src/main.cpp src/Matrix.cpp src/CSVReader.cpp src/DataProcessor.cpp src/PCA.cpp src/LinearRegression.cpp
```

### Manual compilation (Linux/Mac):
```bash
g++ -std=c++11 -O3 -I./include -o acpr src/main.cpp src/Matrix.cpp src/CSVReader.cpp src/DataProcessor.cpp src/PCA.cpp src/LinearRegression.cpp
```

## Running

### Windows:
```bash
acpr.exe
```

### Linux/Mac:
```bash
./acpr
```

## Project Structure

```
cpp/
├── include/
│   ├── Matrix.h              # Matrix operations
│   ├── CSVReader.h           # CSV file reading
│   ├── DataProcessor.h       # Data standardization
│   ├── PCA.h                 # Principal Component Analysis
│   └── LinearRegression.h    # Linear Regression
├── src/
│   ├── main.cpp              # Main program
│   ├── Matrix.cpp
│   ├── CSVReader.cpp
│   ├── DataProcessor.cpp
│   ├── PCA.cpp
│   └── LinearRegression.cpp
├── Makefile                  # Build file (Linux/Mac)
├── compile.bat               # Build script (Windows)
└── README.md                 # This file
```

## What the Program Does

1. **Loads data** from CSV files (X_train.csv, y_train.csv, etc.)
2. **Standardizes** features (mean=0, std=1)
3. **Applies PCA** to reduce dimensions (12 features → 5 components)
4. **Trains linear regression** on principal components
5. **Makes predictions** on test set
6. **Evaluates** performance (MSE, R²)

## Expected Output

```
========================================
    ACPR: PCA + Linear Regression      
========================================

STEP 1: Loading data...
Training set: 3604 samples, 12 features
Test set: 901 samples

STEP 2: Standardizing data...
Data standardized (mean=0, std=1)

STEP 3: Applying PCA...
Calculating covariance matrix...
Finding 5 principal components...
PCA fitting complete!
Reduced from 12 features to 5 principal components

Explained variance ratio:
  PC1: 45.23% (cumulative: 45.23%)
  PC2: 18.45% (cumulative: 63.68%)
  PC3: 12.34% (cumulative: 76.02%)
  PC4: 8.91% (cumulative: 84.93%)
  PC5: 6.12% (cumulative: 91.05%)

STEP 4: Training linear regression...
Fitting linear regression...
Calculating matrix inverse...
Linear regression fitting complete!

STEP 5: Making predictions...
Predictions complete!

STEP 6: Evaluating model...
========================================

Training Set Performance:
  MSE:      12500000000.00
  RMSE:     111803.40
  R² Score: 0.7845

Test Set Performance:
  MSE:      13200000000.00
  RMSE:     114891.25
  R² Score: 0.7723

========================================
Total Execution Time: 0.1523 seconds
========================================
```

## Troubleshooting

### "g++ not found"
- Install MinGW or Visual Studio
- Add to system PATH

### "Cannot open file"
- Make sure you're running from the `cpp/` directory
- Check that `../data/X_train.csv` exists

### Compilation errors
- Ensure C++11 support: `-std=c++11`
- Check all source files are present

## Next Steps

After getting this working:
1. Implement parallelization (OpenMP)
2. Port to Python and R
3. Add comparison methods (B-Spline)
4. Create performance benchmarks
