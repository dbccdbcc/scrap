@echo off
setlocal
cd /d "%~dp0"
python install_database_backup.py
if errorlevel 1 (
  echo Installation failed. Do not replace your existing GUI manually.
  pause
  exit /b 1
)
pause
