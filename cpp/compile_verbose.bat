@echo off
echo Compiling with verbose output...
echo.

C:\msys64\mingw64\bin\g++.exe -std=c++11 -O3 -I./include -o acpr.exe src/main.cpp src/Matrix.cpp src/CSVReader.cpp src/DataProcessor.cpp src/PCA.cpp src/LinearRegression.cpp > compile_output.txt 2>&1

type compile_output.txt

if exist acpr.exe (
    echo.
    echo SUCCESS! acpr.exe created
) else (
    echo.
    echo FAILED! Check compile_output.txt
)

pause
