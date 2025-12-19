@echo off
REM Run R ACPR vs B-spline Comparison (Using Professor's Functions)

echo.
echo ================================================================================
echo         R: ACPR vs B-spline (Professor's Functions)
echo ================================================================================
echo.

cd /d "%~dp0"
Rscript R\compare_all_methods.R

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] R comparison failed or R not installed!
    echo.
    echo To install R:
    echo   1. Download from: https://cran.r-project.org/
    echo   2. Install splines package: install.packages("splines")
    echo   3. Run this script again
    echo.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] R comparison complete!
echo Results saved to: results\r_comparison_results.csv
echo.
pause
