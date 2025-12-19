@echo off
echo ========================================
echo Compiling Method Comparison (C++)
echo ========================================
echo.

REM Add MSYS2 to PATH for this session
set PATH=C:\msys64\mingw64\bin;%PATH%
echo.

g++ -std=c++11 -O3 -I./include -o compare.exe src/compare_methods.cpp src/Matrix.cpp src/CSVReader.cpp src/DataProcessor.cpp src/PCA.cpp src/LinearRegression.cpp src/PolynomialRegression.cpp

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ========================================
    echo Build successful!
    echo ========================================
    echo.
    echo Running comparison...
    echo.
    compare.exe
) else (
    echo.
    echo ========================================
    echo Build failed!
    echo ========================================
    echo.
)

pause
