V6 PLACE RESEARCH (experimental, requires existing V5.5.1)
Back up race_results_gui.py; extract into existing project. Install additional
packages with the SAME Python interpreter that launches the GUI, e.g.:
"%LOCALAPPDATA%\Programs\Python\Python39\python.exe" -m pip install -r requirements_v6.txt
Open Backtest > V6 place research. Default 5 years, 350 trees, 12 threads,
quarterly validation 2024–2025. GUI reads tree count and validation/test dates.
CLI: python research_v6.py --years 5 --trees 350 --threads 12
Optional --csv accepts raw race_results export. Run python -m unittest test_v6
if test_v5.py is installed (included here for convenience).
Results: outputs/v6_research/<timestamp>/; never writes production model or DB.
Seven experiments, all top3 targets: V5 baseline; enhanced XGB, LGBM, CatBoost;
equal probability ensemble; adjusted ensemble and adjusted baseline.
Enhanced features are date-frozen pairwise Elo (1500 initial, K=24), previous
opposition rating, rating residuals, margin/finish consistency, running-position
changes, historical distance/class/weight comparisons and draw/style interaction.
No odds used as features. Market benchmark uses final historical WIN odds ranking,
not historical available place prices or a profitability estimate.
Race adjustment assumes exactly three placers; dead heats may violate this.
The 2024–25 period is exploratory and already used for earlier experiments.
2026 historical test was previously inspected; use new prospective data for confirmation.
No future scoring or production integration in this release. No persistent V6
feature cache yet. Synthetic tests passed in Linux; Windows and live DB untested.
