@echo off
REM =========================================================================
REM reproduce.bat -- PS2 Drift-Sense Automated Reproduction Script (Windows)
REM =========================================================================

echo ========================================================================
echo                  PS2 DRIFT-SENSE REPRODUCIBILITY SUITE
echo ========================================================================
echo.

echo [1/3] Running 30-Second Live Demonstration (3 Scenarios)...
python demo\run_demo.py
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Demo execution failed!
    exit /b %ERRORLEVEL%
)

echo.
echo [2/3] Running Oracle Error Budget Decomposition (E0 to E3)...
python code\error_budget.py --data v2\val --limit 20
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Error budget evaluation failed!
    exit /b %ERRORLEVEL%
)

echo.
echo [3/3] Running Standalone Single-Pair Inference Test...
python infer.py --ref demo\reference.png --search demo\search.png --json
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Inference failed!
    exit /b %ERRORLEVEL%
)

echo.
echo ========================================================================
echo [SUCCESS] All Drift-Sense reproduction checks passed successfully!
echo ========================================================================
