@echo off
setlocal
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
if exist "%PY%" (
    "%PY%" -u patreon_reporting\patreon_chatgpt_report.py %*
) else (
    python -u patreon_reporting\patreon_chatgpt_report.py %*
)
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" echo Upload the RaceLensHK_ChatGPT_Report JSON file to ChatGPT.
if not "%RC%"=="0" echo Export failed. See message above.
pause
exit /b %RC%
