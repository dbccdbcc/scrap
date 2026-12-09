PATREON DATA AUDIT V1.1 — internal research only

INSTALL
Extract the ZIP into the existing scrap project root (the folder containing
.env and the production Python files). Replace the V1.0 audit files only:
  run_patreon_audit.bat
  patreon_reporting/patreon_data_audit.py
  patreon_reporting/test_patreon_data_audit.py
  patreon_reporting/README.txt
No existing model, GUI, DB table, scraper or output file is replaced. V1.1 allows blank/reused horse numbers on known withdrawn rows only; actual starters still require valid identity and unique horse numbers. The verified 2026-11-14 ST R6 cancellation is recorded with the HKJC source URL; all other visible gaps still fail. Style labels now explicitly denote quarters. The full 200 observed race window is retained. Official completeness remains unverified.

RUN
Double-click run_patreon_audit.bat. It prefers your Python39 installation
and otherwise uses python on PATH. It reads DB_HOST, DB_USER, DB_PASSWORD,
DB_NAME and optional DB_PORT from the existing project .env. No credentials
are exported. Existing pandas/numpy/pymysql/python-dotenv are sufficient.
If dependencies are missing, run from Command Prompt:
  "%LOCALAPPDATA%\Programs\Python\Python39\python.exe" -m pip install pandas numpy pymysql python-dotenv

The default cutoff excludes today's Hong Kong calendar date. To audit the
200 most recent observed races before a specific race day, use:
  run_patreon_audit.bat --before 2026-12-09
Use YYYY-MM-DD; choose a date after the last completed meeting and no later
than the intended publication race date. Run only after results import is complete.
Offline mode accepts a CSV with the complete historical race_results columns:
  python patreon_reporting/patreon_data_audit.py --csv path_to_history.csv --before 2026-12-09
Do NOT send the raw historical export to Patreon or upload it unnecessarily.

OUTPUT
Each run creates a unique folder under outputs/patreon/audit/:
  audit_summary.json  — actual MySQL column types, cutoff, quality gate and counts
  race_quality.csv    — internal race-level structural checks (no horse-level data)
  field_coverage.csv  — valid observations by analytic field
  analysis_samples.csv — grouped sample counts, distinct races, identified horses, gate
  audit_report.txt    — concise audit overview
Send audit_report.txt, audit_summary.json, analysis_samples.csv and
field_coverage.csv back for research planning. These are internal audit files,
not finished public content. race_quality.csv is useful if structural checks fail.

METHODS AND LIMITATIONS
MySQL connection starts a READ ONLY transaction, inspects columns, runs SELECT,
then rolls back and closes. It loads earlier history in memory for prior-run
matching; raw rows are not exported. For additional protection, use a SELECT-only
DB account. No prediction or training script is imported or executed.
The latest 200 OBSERVED race keys are checked; invalid races are not silently
replaced with older races. If fewer than 200 eligible, the structural gate fails
but diagnostic counts are still exported. Same-day race order is by course/race
number; for two courses on one date no official chronological ordering is assumed.
Known scratch codes are excluded; known nonfinishers count as unsuccessful
starters. Unknown codes, duplicate horse numbers and inconsistent finishing ranks
flag the whole race. Dead heats may yield more than three top-three finishers.
A race with a missing trailing result row can still pass structural checks. A
missing whole meeting or trailing race is not detectable from results alone.
Official race schedule and starter counts must be reconciled before publication.

Draw groups use actual observed starters; market ranks use final historical WIN
odds (ties share the minimum rank), not live prices or place odds. Both require
complete relevant values across a race; draw also requires unique stalls.
Running style uses first valid recorded checkpoint; 'gain' is relative position
change, not sectional speed. Prior-run matching uses explicit horse codes and
eligible historical races, excluding ambiguous same-day records. If historical
races are missing or ineligible, previous-run links may skip a race. Weight
ranges and LBW small-margin conversions are provisional screening assumptions.

READY: >=60 observations AND >=20 distinct races; EXPLORATORY: >=30 AND >=10.
For speed (winner times) and surprise (top-three observations), race counts
alone determine the sample gate. Jockey / trainer and other groups still need
separate inferential methods, repeat-horse dependence checks and validated
baselines. READY is NOT statistical significance or permission to publish.
No final analytical rates, market-adjusted jockey index, inference, charts,
Patreon API integration, or paid picks are generated in this audit phase.

TESTS
  python -m unittest discover -s patreon_reporting -p "test_*.py" -v
Synthetic fixture tests check rolling selection, cutoff, unknown status,
duplicate records, withdrawals, nonfinishers, dead heats and empty history.
Live MySQL and Windows execution need to be tested on the user's computer.
