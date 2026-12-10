# RaceLens HK — Change Log
Updated: 2026-12-10 | Revision 1.5.1 | Shared change register

This combines the original conversation-based register, historical README release notes and a static audit of the 2026-12-09 uploaded source ZIP. It is not a verified inventory of the live Windows installation. Historical test claims below are attributed to source release notes and were not rerun for this documentation update.

| Component / change | Reported state | Verification / next step |
|---|---|---|
| V5.5.1 production prediction | Raw top-three probabilities, ranker agreement, first/second gap; archive diagnostics | Keep unchanged unless approved; verify current code |
| V6 research | Separate experiments, not production | No established improvement or profitability claim |
| Data Audit 1.1 / Analytics 1.1 | Rolling 200 races; hierarchical historical market reference; race-cluster intervals | 12/09 user run confirms PASS after data correction; official completeness unresolved |
| Branded chart engine | Chinese/English PNGs with logo, watermark, embedded descriptions; removed internal draft labels from graphics | User supplied current market charts consistent with JSON; font warning for ≤ remains |
| Clean diagnostics GUI | Optional clean CSV export, original diagnostics retained; package RaceLensHK_Clean_Diagnostics_GUI_Update.zip | Prior assistant reported tests; Windows GUI installation/test not confirmed here |
| Local Article Generator | 12 template article packs, optional `run_patreon_posts.bat` | User console confirms generation on 12/09; preferred publishing workflow uses ChatGPT instead |
| ChatGPT Report Exporter | `RaceLensHK_ChatGPT_Report_Update.zip`; full current/prior summary and chart index; gate blocks invalid data | User console and uploaded 12/09 JSON confirm successful export |
| 12/09 withdrawal issue | HV R1 YEE CHEONG RAIDER (J176), DB id 235786; HV R3 BOLTZ (L385), id 235811. Blank pla/horse_no caused false structural failure. SQL to mark confirmed withdrawals WV provided | Subsequent console and JSON show PASS / 2466 starts; long-term scraper normalization not implemented as last reported; verify official withdrawal status and DB edits |
| Compact Patreon image | Research #003 converted to 1600 × 2000, 4:5, from overly tall image | Actual compact Patreon display not confirmed |

## 2026-12-09 — shared Project handover (revision 1.1)
- Updated only `PROJECT_MASTER.md`, `PUBLICATION_HISTORY.md` and `CHANGELOG.md`; no Python, BAT, database or model changes.
- Reopened existing three source documents and inspected available report, archive, evaluation, diagnostic and clean CSV files, package member lists and image dimensions.
- Verified local evaluation totals: 6/9, 7/11, 4/9 top-three; 17/29 overall; 10/29 winners. Matched 9 Dec first-choice archive rows to evaluation run IDs; all nine have recorded positions. 2 Dec R3 original first choice has missing outcomes, so original and evaluation reporting policies must remain separate.
- Verified clean sample CSV has nine rows and nine fields, and every exported field matches source summary exactly. This does not establish GUI installation or live operation.
- Verified actual compact PNG is 1600 × 2000; original is 1440 × 3856. Did not test actual Patreon rendering of compact version.
- Report exporter, clean GUI and article-generator ZIP member lists inspected; no application regression suite rerun and no live Windows/MySQL access.
- Project Sources replacement is a user-side action; no live publication, schedule or permissions status changed.

## Outstanding work
- Verify official race schedules, starter counts and commercial-use permissions before publication; clarify Patreon policy for paid pre-race diagnostics.
- Fix missing ≤ glyph in Microsoft JhengHei chart rendering; inspect affected charts.
- Implement verified official Chinese horse-name mapping for publishing, without changing model inputs.
- Improve scraper handling of explicitly confirmed withdrawals; preserve unknown anomalies and audit logging.
- Independently validate gap/agreement research on held-out data; do not infer long-term profitability from isolated results.
- Confirm installation and behavior of latest GUI on user Windows system.

## New change entry template
Date / chat:
Component and version or commit:
Files changed:
Purpose:
Tests actually performed / results:
User-side validation:
Unresolved issues and rollback:

## Historical release register — consolidated from original README files

Exact historical release dates not supplied in the README text; listed in version/dependency order, not inferred from filesystem timestamps. Source tests are historical claims, not fresh validation.

| Release / original source | Consolidated change | Historical validation as stated in source |
|---|---|---|
| Legacy `README.md` | HKJC scraper, MySQL, old XGBoost win/place and Monte Carlo pipeline; superseded usage instructions, absent `future_race_prediction.py` in current ZIP | No new validation |
| V5 `README_V5.txt` | Standalone top3 classifier, win/ranker research, chronological evaluation, OOF calibration, no odds inputs, separate outputs/v5 | Synthetic parser/leakage/feature parity/duplicate/training/CSV scoring; XGBoost 3.1.3; not live DB |
| GUI V5 `README_GUI_V5.txt` | Historical Results/Race Card/Model Training/Backtest/Prediction; one job at a time; Quick test and full training save to same model directory | No live DB testing |
| V5.1 `README_V51.txt` | Trusted historical state cache, incremental append/rebuild, TreeSHAP raw log-odds, jockey ablation, 12 threads, archive prior models | Synthetic feature parity and SHAP additivity; no live Windows/MySQL |
| V5.2 `README_V52.txt` | Nine research models plus race adjustment, quality-adjusted jockey residuals, timestamped results, no production writes | Exploratory reused validation; runtime not measured on user's PC |
| V5.3 `README_V53.txt` | Nine configurations incl. recency weighting, course models/ranker blends, dashboard, paired intervals | Syntax and synthetic test; no live Windows/MySQL |
| V5.4 `README_V54.txt` | Archive run ID/UTC/model fingerprint, transactional replacement, live evaluation initially HK midnight cutoff | Nine synthetic history cases; syntax checked; live matching/DB/Windows untested |
| V5.4.1 `README_V541.txt` | Scheduled start cutoff, 2 Dec seed, earliest schedule, safe CSV lock fallback, empty concat fix | Schedule, cutoff, lock, matching/cache tests; previous tests reported passed pandas 2.2.3; no live Windows/DB/HKJC Selenium |
| V5.5 `README_V55.txt` | Confidence bands, original versus starter-adjusted metrics, optional paper ledger | Two synthetic unit tests described; Windows and live DB untested |
| V5.5.1 `README_V551.txt` | Per-run diagnostics, raw/adjusted, gap/agreement, exact archive join | Synthetic calculations, missing ranker and run matching; no live inference/DB/Windows |
| V6 `README_V6.txt` | Seven top3 experiments with enhanced Elo/features, XGB/LGBM/CatBoost/ensemble | Linux synthetic tests; no live Windows/DB; no production integration |
| Audit 1.1 `patreon_reporting/README.txt` | 200 observed race gate, explicit scratches, known cancellation, sample readiness, read-only DB | Synthetic fixtures described; live execution needs user test |
| Analytics 1.1 `patreon_reporting/README_ANALYTICS.txt` | Ten families, market reference fallback, surprise index, conditional intervals and holdout | 22 Linux Python 3.13 unit tests, 4,400-row synthetic end-to-end and V1.0 re-render reported |
| Chart Refresh `README_CHART_REFRESH.txt` | Editorial reader visuals, scale and heatmap; render-existing | 97 aggregate groups, 36 PNG, 22 tests reported; Windows untested |
| Bilingual `README_BILINGUAL.txt` | EN/zh-Hant, local font, same statistics | 97 groups, 72 PNG, 22 tests reported; Windows untested |
| Descriptions `README_DESCRIPTIONS.txt` | HTML/MD/JSON captions generated from aggregates | No separate test counts stated |
| Branded `README_RACELENS.txt` | Brand/logo/watermark/embedded descriptions | 36 EN + 36 Chinese PNG verified against captions per README; Windows/MySQL untested |
| Local posts `README_POSTS.txt` | Six templates per language when supported, image+text packs, optional offline regeneration | 200 races/2,478 starts/97 groups/72 charts per README; no live Windows/Patreon render |
| ChatGPT exporter `README_CHATGPT_REPORT.txt` | Current and prior compatible report, gate, standalone BAT, no API | 22 existing + 4 exporter tests; 200 races/2,478 starts/97 groups, 7 surprise groups, 11 reader pairs reported |
| Clean CSV `README.txt` | Optional nine-column member export without changing internal diagnostics | 9-race summary/11-race snapshot and Linux/Xvfb manual/auto GUI tests reported; no live Windows/MySQL |

## 2026-12-09 — AI Model & System: Documentation Consolidation (Rev 1.2)

- Scope: documents only. Created `README.md`, `SYSTEM_ARCHITECTURE.md`, `RESEARCH_GUIDE.md`; revised `PROJECT_MASTER.md`, `CHANGELOG.md`; copied `PUBLICATION_HISTORY.md` byte-for-byte unchanged. Model remains V5.5.1 and Analytics 1.1.
- Read all 20 original README files from `scrap.zip`, the three existing shared documents, current BAT, GUI and relevant model/evaluation/reporting source. Generated local dependency table by Python AST. Old V5 README upsert wording and V5.4 midnight-only cutoff are superseded by inspected V5.4+/V5.4.1+ source; analytics exclusive cutoff and Quick test overwrite risk made explicit.
- This round verifies document package contents, Markdown relative navigation, exact preservation of publication history and source ZIP integrity. No Python/BAT file changes, no live MySQL/GUI or runtime/model regression tests. See accompanying package verification performed during generation.
- No new prediction, retraining, SQL execution, article or publication. Original README files not deleted. No installation claims.
- User-side action: back up 20 legacy README files, extract six documents into existing scrap root (replace documents only), replace the old shared copies of `PROJECT_MASTER.md` and `CHANGELOG.md` in Project Sources; publication register unchanged. Rollback: restore old README from original ZIP and previous three registers from backup.
- Outstanding technical issues above remain open.

## 2026-12-09 — AI Model & System: Patreon GUI integration (Rev 1.3)

- Files changed: `race_results_gui.py`, `README.md`, `SYSTEM_ARCHITECTURE.md`, `PROJECT_MASTER.md`, `CHANGELOG.md`. Base: uploaded 2026-12-09 `scrap.zip`; four newly uploaded BATs byte-identical to source ZIP counterparts. No BAT, reporting module, model, schema, feature or statistical changes.
- Added Patreon Reporting tab with four independent buttons, original entry points, optional exclusive HK cutoff (audit/analytics), confirmation when cutoff includes HK today or later, existing worker/log/lock, explicit nonzero exit handling. Python39 preferred on Windows like BAT; fallback GUI interpreter, not a fresh PATH lookup. Export and posts keep existing different default run selection. Nothing published automatically.
- Actual tests: Python 3.9 grammar via AST parse; all original module functions and App methods unchanged by AST comparison, __init__ differs only by added tab call. Two automated unittest methods passed under Linux/Xvfb: GUI startup with mocked DB dates, 760×600 button visibility, all four actual subprocess dispatches to temporary dummy scripts, cutoff argument/default/invalid input/cancel confirmation, disabled buttons while busy, exit codes 1/2/3/4 and missing-script error. An initial test assertion compared a Tcl state object directly to a string; corrected the test to compare string representation and reran successfully. No actual analytics/DB or model inference regression tests; no Windows test.
- User validation: close GUI, back up current `race_results_gui.py` and four docs, extract update ZIP into existing root, launch normally, run Data Audit first and inspect log/output. Keep BATs, `.env`, outputs, all reporting Python and existing models. Rollback: restore GUI and docs from backup. Publication history and research guide unchanged; Project Sources replacement remains user-side.

## 2026-12-09 — AI Model & System: Patreon output folder shortcuts (Rev 1.4)

- Base: Rev 1.3 GUI update. Files changed: `race_results_gui.py`, `README.md`, `SYSTEM_ARCHITECTURE.md`, `PROJECT_MASTER.md`, `CHANGELOG.md`. Added two folder buttons and one method; existing reporting dispatch, cutoff, production model, feature/statistical logic, BATs and DB unchanged.
- Open newest valid UTC timestamped audit/analytics directory by name (not mtime or success status), including failed/incomplete runs. No run: create/open corresponding output root; log actual path. No fallback to older successful run. If failure predates directory creation, latest existing directory can be from a prior job; verify log. Buttons share existing busy lock.
- Tests actually performed: Python 3.9 AST parse; AST comparison confirmed all existing App methods unchanged except `build_patreon_tab`, and all other module nodes unchanged. Linux/Xvfb Tk GUI at 760x600 with mocked date retrieval: all six buttons visible; actual button invocation with mocked opener tested no-run fallback, newest timestamps over unrelated directory, newest incomplete directory over older populated one, busy guard, mocked Windows os.startfile path and OSError dialog. All assertions passed. No actual file manager launch, Windows GUI, live DB, analytics or model inference tested.
- Install: close GUI, back up GUI and four docs, extract Rev 1.4 ZIP into existing scrap root and replace matching files. Rollback: restore those five files from backup or Rev 1.3 package. No retraining/new dependency. Project Sources replacement remains user-side; publication history/research guide unchanged.

## 2026-12-10 — AI Model & System: Race Card meeting assistant (Rev 1.5 pilot)

- Base: Rev 1.4 GUI ZIP. Changed `race_results_gui.py` and four docs; added `race_calendar.py` and `test_race_calendar.py`. No existing scraper, model, Analytics, BAT or existing DB table changes.
- Added Download season fixtures, Load next meeting, Detect selected race count. Independent race_meetings table with date/course primary key; explicit sync confirmation, only ST/HV, September–July, all months must parse before DB writes. Missing old rows marked review; count reset on sync. Recheck official monthly fixture and same-meeting first/last card navigation before filling original range. Manual input preserved; no auto scraping.
- Tests performed: 10 unittest cases passed (synthetic HTML grid, overseas exclusion, cancel cell, missing/wrong month, season loop, ST 10/11 and HV 8/9, wrong identity, gaps, inconsistent navigation, mock DB table isolation). Initial test failed due to Mock lacking context manager; switched to MagicMock and reran successfully. Python 3.9 AST grammar and comparison: existing App methods unchanged except __init__ and poll. Linux/Xvfb startup and mocked autofill/failure field preservation passed at 1000x700. No live HTML download, real MySQL, Windows or production regression run. Official public website text was inspected, not raw HTML.
- Limitations: grid/layout assumptions unverified; cancellation outside cells not reliably detected; no automatic cancellation classifier; next lookup can fail if next saved row is stale/review. First/last navigation consistency cannot prove complete field/race list. First user-side run requires official comparison.
- Install: back up GUI + four docs, extract ZIP to existing root; new files only. Rollback: restore Rev 1.4 GUI and docs, leave unused new table/module in place; no destructive SQL. Publication history and research guide unchanged.

## Rev 1.5.1 — Official PDF Edition (2026-12-10)

- Supersedes Rev 1.5 HTML pilot only; Race Card assistant now imports a local official Raceform PDF or downloads the selected/next known local meeting PDF. Existing Scrape method and both scraper files, production V5.5.1, Analytics and original DB tables are unchanged. No automatic scraping or scheduled background execution.
- Independent `race_calendar.py` validates final-version cover date/time, Quick Reference consecutive race numbers and matching distinct current-date runner race serials / venue (AWT maps to ST), and locates Racing Fixtures by heading, not page number. Only ST/HV rows accepted; any unknown fixture row fails closed. PDF archive in `outputs/race_calendar/`; `race_meetings` date/course primary key plus `race_calendar_pdf_imports` audit table with SHA-256, meeting date, version and changes JSON. No destructive deletion; earlier dates preserved, missing current/future rows marked review; old/conflicting versions rejected. Counts remain unknown until a relevant PDF is verified. Missing PDF / date or course mismatch preserves GUI fields.
- GUI: Import official PDF (bootstrap, no autofill), Update & load next meeting, Check selected meeting PDF. Explicit confirmation before updating new tables. User reviews log and invokes original Scrape. New optional dependency `requirements_calendar.txt` (PyMuPDF, pip selects Python-compatible version); use same GUI interpreter. No production package updates.
- Actual supplied 49-page 20261209_starter_all.pdf: final data as at 2026-12-08 11:30, HV, nine races, page 48 lists 61 later fixtures (34 ST / 27 HV) 2026-12-13 to 2027-07-14; matched visual page and extraction. CSV preview includes current meeting plus remaining dates. Not full historical season.
- Tests performed: seven unittest methods passed (real PDF identity/count/fixtures, wrong date/course, bad PDF, diff preservation of past, stale version rollback, review next guard, mocked DB save, URL); Python 3.9 grammar check passed; AST comparison vs Rev 1.5 shows only build_calendar_controls, download_calendar, detect_calendar_card and poll changed (poll label only). Linux Python 3.13 with PyMuPDF 1.26.7; no Windows/Python 3.9 runtime, GUI runtime, real MySQL, live download, other date PDFs, production regression or automated scheduler tested. Season-final empty fixture list fails closed. Future changed next date may require manual official notice check/import; no guarantee of detecting a cancellation from absent PDF.
- Install: back up GUI/module/docs, extract ZIP to scrap; install optional PDF requirement in GUI Python. Import latest known PDF first; verify source and log before scraping. Rollback restore backed-up GUI/module/docs (Rev 1.4 avoids pilot entirely); leave independent tables/archives unused rather than drop data. No publication history change. User-side Project Sources sync required.
