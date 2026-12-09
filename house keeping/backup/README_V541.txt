Horse Racing Manager V5.4.1 — maintenance update

Prerequisite: working V5.4 installation. Close GUI; back up project and database.
Extract this ZIP into the existing project directory, overwrite matching files.
No additional dependencies or model retraining required. Keep .env, outputs and database.

RECOVER 2 DECEMBER 2026
1. Ensure historical results for 2026-12-02 HV have already been scraped.
2. Open Prediction History > Evaluate completed races. Do NOT regenerate old predictions.
3. Evaluation automatically seeds race_schedule with the official HKJC scheduled times
   for this meeting, then selects latest eligible archived run per race.
4. Inspect report and upload race_evaluation.csv and prediction_archive.csv from
   outputs/live_history (if locked, use newest timestamped report).

Schedule: stored as UTC in new race_schedule table. For future race cards, scraper
also visits official HKJC information race card to extract date, venue, race and time.
If extraction fails, card is still saved; evaluator falls back to HK midnight for races
without schedules. Earliest recorded schedule is retained when revisions occur.
Cutoff is scheduled start, not independently verified actual start. Race-day snapshots
must be strictly earlier; early/changed starts may require manual verification.
Official times for 2 Dec (HKT): 18:40, 19:10, 19:40, 20:10, 20:40, 21:10,
21:45, 22:15, 22:50. Source URLs are recorded in race_schedule.
Original archive timestamps are assumed UTC as written by V5.4.

CSV: DB transaction commits before exports; locked files receive unique timestamped
alternatives. Reports use same mechanism; GUI reads newest evaluation file.
Other export I/O errors after successful prediction DB save are warnings.
Feature engine: skips concatenation with empty frame. Existing feature version and
model unchanged. Cache fingerprint includes source bytes, so first next prediction
will rebuild once (potentially six minutes); subsequent runs can reuse it.

Tests: python -m unittest test_v541.UpgradeTests -v
Original tests from V5.1/V5.4 also passed in development with pandas 2.2.3.
Tests cover schedule parsing, timezone/cutoff boundary, missing schedule fallback,
simulated file lock, original history matching and cache parity. Live MySQL, live
HKJC Selenium parsing and Windows GUI have not been tested in this environment.
Database user requires CREATE privilege for race_schedule and usual DML privileges.
