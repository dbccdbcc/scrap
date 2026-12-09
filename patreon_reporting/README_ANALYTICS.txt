PATREON ANALYTICS 1.1 — INTERNAL DRAFT

Extract into your existing scrap project directory, overwrite Patreon files only.
Run run_patreon_analytics.bat. No production files, models, scraper, GUI or MySQL
schema changes. Read-only MySQL transaction and existing .env. No retraining.

Python 3.9: keep your current NumPy 2.0.2 / pandas environment. Matplotlib 3.9.4
is the recommended compatible version for this project. The program checks
Matplotlib before loading history. If import fails, in Windows CMD:
  "%LOCALAPPDATA%\Programs\Python\Python39\python.exe" -m pip install --upgrade --only-binary=:all: matplotlib==3.9.4
No automatic dependency installations or downgrades. requirements_patreon.txt
is a reference for the chart dependency, not a replacement environment.

Optional commands from project root:
  run_patreon_analytics.bat --before 2026-12-09
  run_patreon_analytics.bat --no-charts
  run_patreon_analytics.bat --render-existing "outputs\patreon\analytics\YOUR_RUN_FOLDER"
The first reproduces the cutoff of your 6 December dataset if history is unchanged.
The second saves statistics without importing Matplotlib. The third re-renders
an existing summary/aggregate CSV only, not recalculating market reference,
and does not require MySQL. Old V1.0 CSV cannot generate new JPI or surprise values.
An offline full-history CSV can be used with --csv FILE, kept locally.

Output: outputs/patreon/analytics/<UTC timestamp>/
  analytics_summary.json, analytics_report.txt, aggregate_statistics.csv,
  field_coverage.csv, analysis_samples.csv, market_surprise.csv, insights.json,
  research_*.png, reader_*.png.
Structural failure: summary and race_quality.csv only; no charts.
If rendering fails after calculation, statistics and summary remain available;
chart_status=FAILED; return code 3. Re-render with --render-existing (saved aggregates and surprise table if present).

V1.1 features:
- V1.0 eight analysis families plus favourite x draw and burden x distance.
- Separate race-level surprise index (mean percentile of final market ranks
  among top-three finishers, then equal-weighted race mean; ties retained).
- Rank x field-size reference with rank-only fallback, each >=100 historical
  starts and >=30 races. No fallback across market ranks. If unsupported,
  leave the group benchmark unavailable instead of mixing denominators.
- Per group coverage and exact/fallback/unsupported counts. Historical-only
  temporal holdout: earlier 80% of distinct dates fit, later dates evaluate.
  Brier and calibration-in-the-large by reference level; holdout is diagnostic,
  not independent validation of the production model or proof of market edge.
- Conditional market residual and actual/expected index bootstrap CIs; 100
  is expected count. No ranking by JPI or interpretation as causal jockey skill.
- Research plots and reader heatmaps/bar charts; missing cells displayed as
  insufficient/unavailable in shown panels. Entirely unsupported panels omitted.
- Fixed-topic insights.json; no publication or recommendation automation.

Limitations: All output is INTERNAL DRAFT ONLY. Audit structural PASS does not
verify all official races and starters. Data-source commercial rights and
platform policy remain unverified. Final odds and observed early positions are
retrospective, not pre-race features. Group intervals are descriptive and not
simultaneous; repeated horses, meetings and historical reference estimation
uncertainty are not fully included. Rank-only fallback ignores field size and
is marked. Prior recorded starts may miss excluded historical races. No
causal claims or claim of profitability. No raw horse-level export.

Tests: 22 unit tests passed in Linux Python 3.13, synthetic end-to-end 4,400
rows; re-rendered user-supplied real V1.0 aggregate data. No live MySQL or
Windows Python 3.9 tests in development. To test locally from project root:
  cd patreon_reporting
  "%LOCALAPPDATA%\Programs\Python\Python39\python.exe" -m unittest -v test_patreon_data_audit test_patreon_analytics
