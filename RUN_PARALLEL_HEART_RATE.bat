@echo off
echo ======================================================================
echo    ACPR Parallelization Tests - Heart Rate Data
echo ======================================================================
echo.
echo This script runs parallelization tests across all languages
echo with heart rate data (120 patients x 50 measurements)
echo.
echo Tests: 1, 2, 4, 8 threads
echo.

pause

REM Create results directory if it doesn't exist
if not exist "results" mkdir results

echo.
echo ======================================================================
echo STEP 1: Python Parallelization Test
echo ======================================================================
echo.
cd python
python acpr_parallel.py
cd ..

echo.
echo ======================================================================
echo STEP 2: R Parallelization Test  
echo ======================================================================
echo.
cd R
Rscript acpr_parallel.R
cd ..

echo.
echo ======================================================================
echo STEP 3: C++ Parallelization Test
echo ======================================================================
echo.
cd cpp
echo Compiling parallel version...
g++ -fopenmp -O3 -std=c++11 ^
    src/main_parallel.cpp ^
    src/Matrix.cpp ^
    src/CSVReader.cpp ^
    src/DataProcessor.cpp ^
    src/PCA.cpp ^
    src/LinearRegression.cpp ^
    -o acpr_parallel.exe

if errorlevel 1 (
    echo ERROR: Compilation failed!
    pause
    exit /b 1
)

echo Running parallel tests...
acpr_parallel.exe
cd ..

echo.
echo ======================================================================
echo                    ALL TESTS COMPLETED!
echo ======================================================================
echo.
echo Results saved to:
echo   - results/python_parallel_heart_rate.csv
echo   - results/r_parallel_heart_rate.csv
echo.
echo Check the console output above for detailed performance analysis.
echo.
pause
