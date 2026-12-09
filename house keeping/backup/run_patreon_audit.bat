@echo off
setlocal
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
if exist "%PY%" (
    "%PY%" -u patreon_reporting\patreon_data_audit.py %*
) else (
    python -u patreon_reporting\patreon_data_audit.py %*
)
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" echo Audit completed. Structural checks passed; official completeness still requires verification.
if "%RC%"=="2" echo Audit completed with structural warnings. Review output before using data.
if not "%RC%"=="0" if not "%RC%"=="2" echo Audit failed. See error above.
pause
exit /b %RC%
