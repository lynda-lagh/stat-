@echo off
echo ========================================
echo Compiling ACPR Project
echo ========================================
echo.

REM Add MSYS2 to PATH for this session
set PATH=C:\msys64\mingw64\bin;%PATH%
echo.

g++ -std=c++11 -O3 -static -static-libgcc -static-libstdc++ -I./include -o acpr.exe src/main.cpp src/Matrix.cpp src/CSVReader.cpp src/DataProcessor.cpp src/PCA.cpp src/LinearRegression.cpp

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ========================================
    echo Build successful!
    echo ========================================
    echo.
    echo Run with: acpr.exe
    echo.
) else (
    echo.
    echo ========================================
    echo Build failed!
    echo ========================================
    echo.
)

pause
