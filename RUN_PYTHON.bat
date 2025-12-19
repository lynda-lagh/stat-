@echo off
REM Run Python ACPR vs B-spline Comparison

echo.
echo ================================================================================
echo              Python: ACPR vs B-spline Comparison
echo ================================================================================
echo.

cd /d "%~dp0"
python python\compare_all_methods.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Python comparison failed!
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Python comparison complete!
echo Results saved to: results\python_comparison_results.csv
echo.
pause
