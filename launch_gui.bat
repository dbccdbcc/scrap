@echo off
cd /d "%~dp0"
python race_results_gui.py
if errorlevel 1 pause
