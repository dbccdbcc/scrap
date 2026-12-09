Patreon Premium Chart Engine — English + Traditional Chinese
===========================================================
Requires the existing Patreon Analytics V1.1 installation (premium chart refresh or earlier V1.1).
Extract this ZIP into your existing scrap project directory. It replaces only
patreon_reporting/patreon_charts.py and adds patreon_reporting/chart_locale.py.
No database, model, statistical engine, or requirements are changed.

Run run_patreon_analytics.bat as usual. English charts remain in the usual
output folder; matching Traditional Chinese charts are saved in zh-Hant/.
To redraw an existing report WITHOUT database access or recalculation:
run_patreon_analytics.bat --render-existing "outputs\patreon\analytics\YOUR_RUN_FOLDER"
Replace YOUR_RUN_FOLDER with the folder containing analytics_summary.json,
aggregate_statistics.csv and market_surprise.csv. A chart_preview_* folder is created.

Chinese font: uses installed Microsoft JhengHei or another supported CJK font.
If no suitable font is installed, a clear error is raised. Install a Traditional
Chinese font (e.g. Microsoft JhengHei or Noto Sans CJK TC) and retry.
Jockey names stay in their original English spelling to avoid incorrect mappings.
Reader footer reflects the structural audit flag, not external verification.
Research charts retain the official reconciliation limitation; drafts are not
publication approval. All stats and intervals are identical across languages.

Linux: 22 existing regression tests passed; real uploaded 97 aggregate groups
rendered 72 PNG charts (36 per language). Windows not tested.
