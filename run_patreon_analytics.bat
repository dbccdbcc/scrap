@echo off
setlocal
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
if exist "%PY%" (
    "%PY%" -u patreon_reporting\patreon_analytics.py %*
) else (
    python -u patreon_reporting\patreon_analytics.py %*
)
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" echo Internal analytics generated. Official completeness and publication permissions still need checking.
if "%RC%"=="2" echo Structural gate failed. No charts generated.
if not "%RC%"=="0" if not "%RC%"=="2" echo Analytics failed. See error above.
pause
exit /b %RC%
