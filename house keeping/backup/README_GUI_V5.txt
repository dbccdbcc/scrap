Extract into your existing horse racing project beside .env. Back up existing scripts first.
Install: python -m pip install -r requirements_v5.txt
If scraping dependencies are missing: python -m pip install selenium beautifulsoup4
Double-click launch_gui.bat (or python race_results_gui.py).
Historical Results and Race Card retain V3 behaviour. Model Training provides audit, quick test and full training. Both training options overwrite V5 model files, not V4. Backtest reads saved metrics. Prediction uses the selected date/course, writes CSV and optionally future_predictions_v5 with the existing column structure. Use race card selection copies the date and course from that tab.
Only one job runs at a time; the GUI remains responsive. Training cannot be cancelled through the GUI. No live database testing was performed.
