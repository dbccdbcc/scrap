Patreon Analytics V1.1 — Premium Chart Refresh
=============================================
Replace only patreon_reporting/patreon_charts.py in your existing V1.1 installation.
No model, database, statistical engine or dependencies changed.
Run run_patreon_analytics.bat as usual, or to redraw an existing report:
run_patreon_analytics.bat --render-existing "outputs\patreon\analytics\YOUR_RUN_FOLDER"
Replace YOUR_RUN_FOLDER with the actual folder containing analytics_summary.json,
aggregate_statistics.csv and market_surprise.csv. A new chart_preview_* folder is created.
No database access or recalculation in render-existing mode.

Reader charts have a new editorial design, explicit scale, counts, and market difference
heatmap. Rate colour scales start at zero; each chart's legend gives its scale.
The market difference chart uses a symmetric scale centered at zero. Stars refer to
conditional descriptive intervals excluding zero, without multiple-comparison adjustment.
Single-cell comparative reader charts are suppressed; internal research plots remain.
All charts are drafts; official completeness and usage rights are not verified.

Tested using uploaded V1.1 aggregates (97 groups), producing 36 PNGs (11 Reader,
25 Research), and 22 existing automated tests in Linux. Windows not tested.
