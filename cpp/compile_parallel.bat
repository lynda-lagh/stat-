@echo off
echo ========================================
echo Compiling ACPR with OpenMP Parallelization
echo ========================================
echo.

REM Add MSYS2 to PATH for this session
set PATH=C:\msys64\mingw64\bin;%PATH%
echo.

echo Compiling with OpenMP support (-fopenmp flag)...
echo.

g++ -std=c++11 -O3 -fopenmp -static -static-libgcc -static-libstdc++ -I./include -o acpr_parallel.exe src/main_parallel.cpp src/Matrix.cpp src/CSVReader.cpp src/DataProcessor.cpp src/PCA.cpp src/LinearRegression.cpp

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ========================================
    echo Build successful!
    echo ========================================
    echo.
    echo Running parallelization test...
    echo.
    acpr_parallel.exe
) else (
    echo.
    echo ========================================
    echo Build failed!
    echo ========================================
    echo.
    echo Make sure g++ supports OpenMP
)

pause
