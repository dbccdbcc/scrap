# RaceLens HK — Project Master
Updated: 2026-12-10 | Revision 1.5.1 | Shared handover baseline

## Purpose and shared working rules
RaceLens HK｜賽馬數據透視 — 用數據，重新看賽馬。 / See racing through a different lens.
Patreon: patreon.com/RaceLensHK. Traditional Chinese by default; English when requested. Keep public-facing content separate from internal research and model metadata. Do not present historical patterns as future guarantees or evidence of profitability. Official results completeness and commercial-use permissions remain unverified; paid pre-race material also needs platform-policy confirmation.

## Three chat responsibilities
1. Patreon Publishing: receive current research JSON and relevant PNGs; write fresh titles, Compose, tags and consolidated image; maintain publication history.
2. AI Model & System: scraper, MySQL, production prediction, model validation, diagnostics and GUI. Preserve production behavior unless explicitly approved.
3. Analytics Development: audit, rolling statistical research, charts and report exporter. Do not modify production model merely to change reporting.

## Shared source management
- These three Markdown files are the shared handover baseline. Read their latest revisions when entering any of the three chats; do not assume that every conversation or attachment is available across chats.
- Keep one current copy of each file in Project Sources. After a substantive change, deliver revised files under the same filenames for the user to replace; do not claim Project Sources were updated unless actually confirmed.
- 2026-12-09 uploaded `scrap.zip` is the latest inspected source snapshot. Its production entry points are `race_results_gui.py`, `scrape_race_results_auto_date.py`, `scrape_race_card.py`, `train_model_v5.py` and `future_race_prediction_v5.py`. `future_race_prediction.py` is an old README reference and is absent from this ZIP. Source presence does not establish the currently installed version. Inspect latest code before patching.

## System and operating workflow
- Local Windows project: `C:\Users\User\Documents\GitHub\scrap`.
- Python 3.9; MySQL. Existing production model V5.5.1; V6 research is not a production replacement. These are conversation-reported versions, not a live installation inventory.
- Update results database, run `run_patreon_analytics.bat` with the correct exclusive Hong Kong date cutoff (`--before` defaults to excluding today; use the following date only after confirming the last meeting is complete), upload the new `RaceLensHK_ChatGPT_Report_*.json` to publishing chat. No additional API needed; no retraining required for analytics.
- GUI Patreon Reporting tab (Rev 1.3 package, installation unconfirmed): Run Data Audit, Run Analytics, Export ChatGPT Report and Generate Article Packs invoke the same existing Python entries as the four BATs. Logs and global single-job lock are shared; optional exclusive HK cutoff for audit/analytics only. Export uses latest run, posts uses latest complete bilingual run (may be older); check paths. BATs retained for explicit folders and advanced options. No model/statistical change.
- Upload the full Research Report, not `analytics_summary.json`. For a structural FAIL, provide the latest `race_quality.csv` and relevant database rows; do not publish or bypass the gate. A PASS only establishes the internal structural check, not official completeness.
- `run_patreon_chatgpt_report.bat`: re-export existing eligible analytics. `run_patreon_posts.bat`: optional fixed-template article generator, not needed for preferred editorial workflow.
- Audit structural gate must PASS before export. Investigate anomalous rows; never bypass gate or automatically classify all blank results as withdrawals.
- Analytics: rolling 200 races; race-cluster bootstrap intervals; historical market baseline uses final win-odds rank and field-size band from preceding 1095 days, with rank-only fallback. Not pre-race odds or ROI. Overlapping windows are not independent.
- Prediction diagnostics: preserve internal CSV. Optional clean member CSV contains race date, course, race number, horse number/name, jockey, raw probability %, gap (percentage points), agreement; remove internal IDs and experimental values. Chinese horse-name automatic mapping not yet implemented as last reported. Use official names, not invented translations.

## Publishing conventions
- Public historical articles and basic per-race AI outputs planned; voluntary supporter tier £1 starting amount proposed, with clean diagnostics download planned, subject to permissions. No claim of approval.
- Prefer one 1600 × 2000 px (4:5) PNG per post, with logo, navy/teal/off-white palette, watermark, source, sample period, limitations, Patreon URL and concise analysis. If crowded, reduce chart count or use separate images rather than shrink text. Latest 4:5 layout created; Patreon preview not yet confirmed in chat.
- Editorial workflow: select 1–3 supported findings from the latest JSON, check publication history, then check supplied chart images or render deterministically from the exact statistics. Deliver one compact PNG plus Title, short Compose, Collection and Tags. Do not use generative redrawing of numerical charts. Use a separate English version when requested.
- Draft Title, short Compose, Collection, Tags. Use `賽馬數據研究｜Racing Analytics` for statistical posts; `AI 賽馬預測｜AI Racing Predictions` for prediction/review posts.
- Use uploaded report as authoritative for current numbers, and current actual charts for visual checks. No invented chart filenames, numbers, tests, or publication statuses. Preserve existing chart data when assembling images.
- Read PUBLICATION_HISTORY.md before choosing a topic. Only mark posts published/scheduled after user confirms. Record data cutoff separate from release date.

## Latest confirmed analytics run (user console + uploaded report)
2026-12-09: `20261209T212937589561Z`, 200 eligible races, 2,466 starts, 601 top-three finishes (dead heats included), 98 supported groups, structural PASS, chart generation complete, 12 local article packs. Window 2026-10-01 to 2026-12-09. JSON: `RaceLensHK_ChatGPT_Report_2026-12-09.json`. Official completeness UNVERIFIED; publication status INTERNAL_DRAFT_ONLY.

## Latest confirmed internal evaluation
- Sources: `race_evaluation(3).csv` (29 race rows) and `prediction_archive(3).csv` (506 archived rows). Match race date/course/race number and prediction run ID. Select latest archived snapshot strictly before scheduled start, or HK midnight fallback when schedule unavailable; scheduled start is not verified actual start. Do not regenerate historical predictions.
- 2026-12-02: 6/9 evaluated first-choice top-three hits; 2026-12-06: 7/11; 2026-12-09: 4/9. Evaluation-file aggregate 17/29 (58.62%); 10/29 winners (34.48%). The 2 Dec R3 original first choice has no recorded actual position or top-three outcome. Keep evaluation and original-selection denominators separate; do not silently count an unresolved outcome as an observed miss in an original-selection report. These are local records, not independent official verification or evidence of long-term performance.
- Clean sample CSV `RaceLensHK_Diagnostics_2026-12-09_HV.csv`: 9 rows, 9 allowlisted columns, all fields match the uploaded source diagnostic summary. Windows GUI behavior still unconfirmed.

## Latest package references (not installation inventory)
- `horse_racing_v551_diagnostics.zip`: production diagnostics reference.
- `RaceLensHK_Clean_Diagnostics_GUI_Update.zip`: GUI clean CSV option.
- `RaceLensHK_Chart_Update.zip`: branded charts.
- `RaceLensHK_Article_Generator_Update.zip`: local article pack generator.
- `RaceLensHK_ChatGPT_Report_Update.zip`: current report exporter integration; contains replacement `patreon_reporting/patreon_analytics.py`, exporter, BAT, tests and README. Verify compatibility with installed files before copying.

## Maintenance
Read all three shared files before substantive work. At each completed change, propose a revised master if workflow/version changes, append changelog, update publication history if applicable. User replaces outdated project-source copies. Verify actual installed source code/files before patching; these notes are not a substitute for code or raw data. No secrets, credentials or raw database dumps in shared notes.

## Documentation consolidation — 2026-12-09 (Rev 1.2)
- Six canonical Markdown documents proposed for local scrap root: `README.md` (operations), `SYSTEM_ARCHITECTURE.md` (technical dependencies/methods), `RESEARCH_GUIDE.md` (research), and the three existing shared registers. Project Sources: user replaces `PROJECT_MASTER.md`, `CHANGELOG.md` and keeps `PUBLICATION_HISTORY.md` unchanged; the three new guides may also be added as reference.
- All 20 original README files were read from the actual ZIP (18 root, two under patreon_reporting). Keep a backup of originals before replacing/archiving. New guides consolidate relevant content; old install instructions are historical, not commands for the current system.
- Current snapshot confirms clean-member CSV opt-in GUI code and report exporter integration are present; Windows behavior and installed model files not verified. Static source shows GUI launches V5.2/V5.3/V6 and Quick test writes Production model files. Do not click Quick test without approval and backup.
- No source code, BAT, database, model, statistical method, folder structure or publication status changed. No re-training required for this document-only change.
- Legacy `train_model.py`, `scrape_race_results.py`, `race_results.csv`, `raceDate.csv` are archive candidates only; no file movement/deletion approved or performed. Retain all current modules and tests.

- GUI update package: `RaceLensHK_Patreon_GUI_Update.zip`. Linux/Xvfb GUI with mock reporting entry points and Python 3.9 syntax/AST comparison passed; live Windows, actual reporting data and MySQL not tested. Back up and replace GUI only, plus four updated documents; verify installation before treating as current.

## GUI output folder shortcuts — Rev 1.4 (2026-12-09)
- Patreon Reporting adds `Open latest Audit folder` and `Open latest Analytics folder`; opens newest UTC timestamped run (including failed/incomplete), or corresponding output root if no run exists. No cutoff or recalculation. Check log path; a failure before run creation can leave an older run as newest. Article packs may belong to an older complete bilingual run.
- Package `RaceLensHK_Patreon_GUI_Rev1.4.zip`; replaces GUI and four documents only. Python 3.9 grammar, AST comparison and Linux/Xvfb six-button layout/dispatch tests passed with mocked folder launcher and DB dates. Actual Windows Explorer and live DB not tested. Model and statistics unchanged. User-side installation and Project Sources sync pending.

## Race Card input assistant — Rev 1.5 pilot (2026-12-10)
- User approved independent local meeting calendar and official race count autofill only; preserve existing results/card scraper and manual workflow. Added `race_calendar.py`, `test_race_calendar.py`, GUI controls and four updated documents.
- New `race_meetings` table created only after explicit Download season fixtures confirmation and successful parsing of all months; only ST/HV; no overseas. Missing old meetings marked review, counts reset on refresh. Load next meeting uses HK date, rechecks official calendar and racecard navigation; no automatic scraping.
- Package `RaceLensHK_Race_Calendar_Rev1.5.zip`. Pilot: mocked parser/DB tests and Linux GUI tests passed, live HTML, actual season completeness, Windows/MySQL not verified. Verify before relying on autofill. No production model or statistical changes, no publication changes.

## Rev 1.5.1 — Official PDF Edition (2026-12-10)

- Supersedes Rev 1.5 HTML pilot only; Race Card assistant now imports a local official Raceform PDF or downloads the selected/next known local meeting PDF. Existing Scrape method and both scraper files, production V5.5.1, Analytics and original DB tables are unchanged. No automatic scraping or scheduled background execution.
- Independent `race_calendar.py` validates final-version cover date/time, Quick Reference consecutive race numbers and matching distinct current-date runner race serials / venue (AWT maps to ST), and locates Racing Fixtures by heading, not page number. Only ST/HV rows accepted; any unknown fixture row fails closed. PDF archive in `outputs/race_calendar/`; `race_meetings` date/course primary key plus `race_calendar_pdf_imports` audit table with SHA-256, meeting date, version and changes JSON. No destructive deletion; earlier dates preserved, missing current/future rows marked review; old/conflicting versions rejected. Counts remain unknown until a relevant PDF is verified. Missing PDF / date or course mismatch preserves GUI fields.
- GUI: Import official PDF (bootstrap, no autofill), Update & load next meeting, Check selected meeting PDF. Explicit confirmation before updating new tables. User reviews log and invokes original Scrape. New optional dependency `requirements_calendar.txt` (PyMuPDF, pip selects Python-compatible version); use same GUI interpreter. No production package updates.
- Actual supplied 49-page 20261209_starter_all.pdf: final data as at 2026-12-08 11:30, HV, nine races, page 48 lists 61 later fixtures (34 ST / 27 HV) 2026-12-13 to 2027-07-14; matched visual page and extraction. CSV preview includes current meeting plus remaining dates. Not full historical season.
- Tests performed: seven unittest methods passed (real PDF identity/count/fixtures, wrong date/course, bad PDF, diff preservation of past, stale version rollback, review next guard, mocked DB save, URL); Python 3.9 grammar check passed; AST comparison vs Rev 1.5 shows only build_calendar_controls, download_calendar, detect_calendar_card and poll changed (poll label only). Linux Python 3.13 with PyMuPDF 1.26.7; no Windows/Python 3.9 runtime, GUI runtime, real MySQL, live download, other date PDFs, production regression or automated scheduler tested. Season-final empty fixture list fails closed. Future changed next date may require manual official notice check/import; no guarantee of detecting a cancellation from absent PDF.
- Install: back up GUI/module/docs, extract ZIP to scrap; install optional PDF requirement in GUI Python. Import latest known PDF first; verify source and log before scraping. Rollback restore backed-up GUI/module/docs (Rev 1.4 avoids pilot entirely); leave independent tables/archives unused rather than drop data. No publication history change. User-side Project Sources sync required.
