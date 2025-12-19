@echo off
REM Run C++ ACPR Implementation

echo.
echo ================================================================================
echo                   C++ ACPR Implementation
echo ================================================================================
echo.

cd /d "%~dp0\cpp"

REM Check if already compiled
if exist "acpr.exe" (
    echo [INFO] Found existing acpr.exe, testing...
    echo.
    acpr.exe
    if %ERRORLEVEL% NEQ 0 (
        echo [WARNING] acpr.exe failed to run (DLL issue?)
        echo [INFO] Recompiling with static linking...
        del "acpr.exe" 2>nul
        call compile.bat
        if %ERRORLEVEL% NEQ 0 (
            echo.
            echo [ERROR] Compilation failed!
            cd ..
            pause
            exit /b 1
        )
        echo.
        echo [INFO] Running C++ ACPR...
        echo.
        acpr.exe
    )
) else (
    echo [INFO] Compiling C++ ACPR...
    echo.
    call compile.bat
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo [ERROR] Compilation failed!
        cd ..
        pause
        exit /b 1
    )
    echo.
    echo [INFO] Running C++ ACPR...
    echo.
    acpr.exe
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Execution failed!
    cd ..
    pause
    exit /b 1
)

echo.
echo [SUCCESS] C++ ACPR complete!
echo.
cd ..
pause
