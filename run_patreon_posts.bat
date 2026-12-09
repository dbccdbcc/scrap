@echo off
setlocal
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
if exist "%PY%" (
    "%PY%" -u patreon_reporting\patreon_posts.py %*
) else (
    python -u patreon_reporting\patreon_posts.py %*
)
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" echo Local article packs generated. Review before publication.
if not "%RC%"=="0" echo Article generation failed. See error above.
pause
exit /b %RC%
