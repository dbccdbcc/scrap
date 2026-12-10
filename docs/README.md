# RaceLens HK｜賽馬數據透視 — 現行系統操作指南

更新：2026-12-09｜文件 Revision 1.4｜Production V5.5.1；Analytics 1.1；Research V6（非正式模型）

本指南以 2026-12-09 上傳的 `scrap.zip` 原始碼及 20 份舊 README 為準，配合三份 Project 交接文件。這不是本機安裝驗證；不需要為文件更新而重新訓練、安裝套件或執行 SQL。

## 1. 文件導覽

| 文件 | 用途 |
|---|---|
| [README.md](README.md) | 日常操作、故障排查及更新方法 |
| [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | 程式依賴、資料流、資料庫及 Analytics 方法 |
| [RESEARCH_GUIDE.md](RESEARCH_GUIDE.md) | 模型驗證、V5.2/V5.3/V6、Confidence 研究 |
| [PROJECT_MASTER.md](PROJECT_MASTER.md) | 專案分工、共用流程及狀態 |
| [CHANGELOG.md](CHANGELOG.md) | 版本及驗證紀錄 |
| [PUBLICATION_HISTORY.md](PUBLICATION_HISTORY.md) | Patreon 文章紀錄 |

## 2. 環境與安全

- Windows 專案：`C:\Users\User\Documents\GitHub\scrap`；現行 Python 3.9、MySQL、Chrome/Selenium。
- GUI 的 `launch_gui.bat` 使用 PATH 中的 `python`；四個 Patreon BAT 優先使用 `%LOCALAPPDATA%\Programs\Python\Python39\python.exe`，否則使用 PATH。確認兩者是預期環境，勿混用套件版本。
- `.env` 留在根目錄，包含 `DB_HOST`、`DB_USER`、`DB_PASSWORD`、`DB_NAME`，可選 `DB_PORT`（模型預設 3306）。不要上傳或覆蓋真實密碼。Analytics 可使用 SELECT-only 帳戶；Scraper、DB prediction 及 history/schedule 建表須具相應權限。
- 保留 `.git/`、`.gitignore`、`.gitattributes`、`outputs/`、MySQL、現有模型及備份。`tables.sql` 是舊結構（含 V4），不是完整現行 migration；不要在現行 DB 重新執行。
- 現有環境正常時不需安裝任何套件。只有缺少套件時才使用同一 Python interpreter 安裝；先備份/記錄環境，避免不必要升降級。

Windows CMD（檢查環境，不修改模型）：

```bat
cd /d C:\Users\User\Documents\GitHub\scrap
where python
python --version
python -m pip --version
```

依賴檔案：`requirements_v5.txt`（pandas、NumPy、XGBoost、scikit-learn、SQLAlchemy、PyMySQL、python-dotenv）；Scraper 另需 selenium、beautifulsoup4 及相容 Chrome/Driver；`requirements_v6.txt` 僅研究需要；`requirements_patreon.txt` 為 matplotlib 3.9.4 參考。舊說明建議保留現有 NumPy 2.0.2/pandas 環境，不代表本次核實已安裝版本。

缺少套件時才按情況執行：

```bat
python -m pip install -r requirements_v5.txt
python -m pip install selenium beautifulsoup4
```

## 3. 賽前：排位與正式預測

1. 雙擊 `launch_gui.bat`（或 `python race_results_gui.py`）。
2. `Race Card` 選未來賽事日期及馬場，按 `Scrape race card`，確認完整排位、馬號及賽事數。
3. `Prediction` 按 `Use race card selection` 或直接填日期、ST/HV，核對賽事。
4. 正常正式記錄保留 `Write to future_predictions_v5` 勾選，再按 `Run prediction`。CSV-only 不會寫入 DB prediction history，不能當成正式可評估歷史紀錄。
5. 檢查 Log、預測結果與 Diagnostics。正式排名依原模型 `proba_top3`，不是 Adjusted 機率。不要重跑過去賽事以補造賽前紀錄。

CLI（日期只是範例，務必換成已擷取且晚於模型 training_end 的未來賽事）：

```bat
python future_race_prediction_v5.py --date YYYY-MM-DD --course HV --write-db
```

省略 `--write-db` 為 CSV-only；省略 `--course` 不限制馬場。預設 DB 目標 `future_predictions_v5`，現行程式以 InnoDB DELETE+INSERT 交易替換整張最新預測表並保存 archive，不是早期逐列 upsert。不要使用舊版 `--table future_predictions_v4` 指令去覆寫 V4。ALL 的 Diagnostics refresh 可能顯示當日最新單一馬場 snapshot，須核對馬場。

輸出位於 `outputs/v5/`：`future_predictions_DATE_COURSE.csv`、`explanations_DATE_COURSE.csv`；CSV 被 Excel 鎖住時可能有時間戳替代檔。原模型特徵版本與 manifest 必須相容。TreeSHAP 是校準前 raw log-odds 貢獻，不代表因果。

### Clean Diagnostics（可選）

在 Prediction 勾選 `Also export clean member CSV`（每次啟動預設關閉），按 `Export diagnostics CSV` 匯出已保存選定賽事，或在新預測完成時自動匯出。`Open clean CSV folder` 開啟 `outputs/prediction_diagnostic_clean/`。原本內部格式仍保留。

九欄白名單：`race_date, course_raw, race_no, horse_no, horse, jockey, probability_pct, gap_pp, agreement`。原始機率百分比、差距為 percentage points；英文馬名及騎師名保留原資料；UTF-8 BOM。檔名含原預測 UTC 時間戳，不含內部 run ID。公開前核實官方馬名、商業使用權及平台規則；不自動上傳。

## 4. 賽後：賽果、評估與診斷

1. `Historical Results`：選賽事日期，使用 `Add & scrape` 或 `Scrape selected`；等待工作完成，檢查 log、退賽及名次。
2. `Prediction History` → `Evaluate completed races`。讀取既有 archive，不重跑昔日預測；GUI 歷史擷取及成功 DB prediction 後亦有評估流程。
3. `Open history reports`：`outputs/live_history/race_evaluation.csv`、`prediction_archive.csv`；如 Excel 鎖定檔案，使用同一輪最新時間戳替代檔。
4. `Compare diagnostics`：輸出 `outputs/prediction_diagnostics_v551_reports/` 中 `matched_diagnostics.csv`、`live_agreement.csv`；只以相同 eligible run ID 和 runner key 配對。

正式評估使用每場官方排定開跑前的最新 archive（嚴格早於 cutoff），沒有 schedule 時使用香港當日午夜。排定開跑不等於實際開跑；提早/改期需額外核實。已確認退賽排除，未知結果不可當作已知落敗；原始首選與調整後出賽首選分開報告。資料完整性及官方賽果需另外核實。

2026-12-02 HV 歷史修復：V5.4.1 內含該晚官方排定時間 seed；確認賽果已擷取後只執行 Evaluate completed races，不重生舊預測。細節見架構文件。

## 5. Patreon Analytics：每次賽後

GUI 更新（Rev 1.3）：關閉 GUI，備份並替換 `race_results_gui.py`；以 `launch_gui.bat` 正常開啟，選擇 **Patreon Reporting**。四個按鈕直接啟動下表對應的 Python 入口，輸出即時顯示於 Activity log，不需另開 CMD 或按鍵結束。

| GUI 按鈕 | 功能 |
|---|---|
| Run Data Audit | 獨立 Audit |
| Run Analytics | 完整分析、圖表及既有自動匯出流程 |
| Export ChatGPT Report | 最新 saved run 的 JSON；失敗不退回舊 run |
| Generate Article Packs | 最新完整雙語圖表 run 的模板文章（可能比最新 run 舊，須核對 log 路徑） |

`Before (HK date, exclusive)` 可留空以保留原有預設；只適用於 Audit/Analytics，輸入香港今日之後的日期會先確認。其他兩個按鈕沿用原程式預設 run 選擇。指定 run、重繪、no-charts 等進階參數仍可用 BAT。GUI 同時只允許一項工作，非零 exit code 顯示失敗，不繞過任何 gate。Patreon GUI 優先使用 BAT 指定的本機 Python 3.9 路徑，否則用 GUI interpreter；log 列出實際 interpreter。

GUI Rev 1.4 新增兩個資料夾捷徑：

- `Open latest Audit folder`：開啟 `outputs/patreon/audit/` 最新 UTC 時間戳 run，查看 `race_quality.csv`、`audit_summary.json` 等。
- `Open latest Analytics folder`：開啟 `outputs/patreon/analytics/` 最新 UTC 時間戳 run，查看 CSV、Research Report JSON、雙語 PNG 及其他輸出。
- 以資料夾名稱的 UTC 時間戳排序，不以修改時間或 PASS 狀態篩選；最新失敗或未完成 run 亦會開啟，不會跳到較早成功 run。尚無 run 時開啟（必要時建立）對應輸出根目錄。Activity log 顯示實際路徑。若最新工作在建立 run 前已失敗，現有最新資料夾可能屬於較早工作，須核對 log。
- 兩掣不受 cutoff 影響，執行工作時鎖定；只開啟資料夾，不重新計算。文章生成器仍可能選較早完整雙語 run，如需找該次文章請依 log 顯示路徑。

根目錄 BAT（保留作備用及進階操作）：

| 指令 | 用途 |
|---|---|
| `run_patreon_audit.bat` | 獨立資料完整性審查 |
| `run_patreon_analytics.bat` | 200 場 rolling analytics、雙語圖表、Research Report |
| `run_patreon_chatgpt_report.bat` | 從已保存 run 重新匯出 JSON |
| `run_patreon_posts.bat` | 備用固定模板文章生成 |

**重要：`--before` 是香港賽事日期的 exclusive cutoff。預設排除香港今日；即使當日賽事已完成，也不會自動納入今日。** 如確定 2026-12-09 賽果全數完成並已入庫，欲包含該日，使用 `--before 2026-12-10`（日期為例，按實際賽日調整）。在賽果未齊時不要強行使用較後 cutoff。

```bat
run_patreon_analytics.bat --before 2026-12-10
```

1. 先確保最新完整賽果已入庫。檢查 console 及 `outputs/patreon/analytics/<UTC timestamp>/analytics_summary.json`。
2. `structural_gate=FAIL`：停止發布，提供 `race_quality.csv` 及相關 DB rows（去除不必要私密資料），核實官方退賽、馬號及缺失賽事。不要把所有空白結果批量改為 WV。
3. PASS：仍要核實官方賽事日程、實際出賽數及商業使用權。成功後使用 `RaceLensHK_ChatGPT_Report_YYYY-MM-DD.json`（日期為最後歷史賽日），不是 `analytics_summary.json`，上傳至 01 Publishing Chat；需要視覺編輯時另上傳實際 PNG。
4. 英文圖表位於 run 根目錄，繁中在 `zh-Hant/`；`chart_guide.html`、`chart_descriptions.md/.json` 及個別圖表 `.md` 可查閱說明。品牌 logo、水印、caption 由現有程式產生。中文名不可自行翻譯。`posts/index.html` 為備用模板文章（若產生）。

常用指令：

```bat
run_patreon_audit.bat --before 2026-12-10
run_patreon_analytics.bat --before 2026-12-10 --no-charts
run_patreon_analytics.bat --render-existing "outputs\patreon\analytics\YOUR_RUN_FOLDER"
run_patreon_chatgpt_report.bat
run_patreon_chatgpt_report.bat "outputs\patreon\analytics\YOUR_RUN_FOLDER"
run_patreon_posts.bat "outputs\patreon\analytics\YOUR_RUN_FOLDER"
```

替換示例日期/資料夾。`--no-charts` 不產生新圖表或文章，但可以匯出 JSON；`--render-existing` 不接 DB 或重新統計，建立 `chart_preview_*`，不自動重匯原 run 的 JSON。獨立 exporter 預設取最新 run，即使該 run 失敗也不悄悄退回上一成功 run。重新匯出只覆寫該 run 的 JSON。文章產生器可指定已有雙語完整 run，重複產生保存新 `posts_<timestamp>`；只作內部草稿。未有適用 panel 的題材不生成。

Analytics exit codes：0 完成；1 一般錯誤；2 結構 FAIL；3 統計保存但圖表失敗；4 Analytics 已保存但 JSON 匯出失敗。圖表失敗後可重繪或在結構 PASS、aggregate 完整時手動匯出（原 run 可能缺圖表）。BAT 最後 pause 顯示 log。

## 6. 維護與常見問題

| 問題 | 處理 |
|---|---|
| MySQL connection error | 本機核對 `.env`、服務及權限；不要貼密碼 |
| Chrome/Selenium failure | 核對 Chrome、Driver 及官方頁面是否變更 |
| No race card / model date error | 檢查日期、馬場、已入庫排位及 manifest；不可為補歷史紀錄重訓/重跑 |
| 首次預測較慢 | V5.1 cache 初建或歷史更正後重建；勿中途刪模型 |
| CSV 鎖住 | 關閉 Excel，核對時間戳替代檔；DB commit 後匯出警告不必然是 DB 失敗 |
| Matplotlib import error | 同一 Python 安裝相容 `matplotlib==3.9.4`，或用 `--no-charts` |
| 中文圖表缺字 | 核對 Microsoft JhengHei / Noto Sans CJK TC；≤ glyph 仍待修正，不附字型 |
| Pillow missing | 同一 Python 按需安裝 Pillow（圖表依賴） |
| Diagnostics ranker missing | Agreement unknown；不要當作 disagreement 或改變正式排名 |

**不要按 Model Training 的 Quick test 當成無害測試。** Quick test（5 年、50 trees）及 Train full model 都會寫入 `outputs/v5/`，可能覆蓋現行模型。訓練必須另行獲批准並先備份完整模型。研究指引另見 RESEARCH_GUIDE。

## 7. 文件更新與回復

Rev 1.2 曾只更新六份文件；Rev 1.3 新增 Patreon GUI 分頁，並更新相關文件；不搬移程式、不改 model、DB、BAT 或統計。建議先備份現有 20 份 README，將六份新文件置於 scrap 根目錄；舊 README 可在確認後移入獨立文件備份（不要搬 Python）。`scrap.zip` 原件亦可作原文回復。Project Sources 只需同步三份共用文件，另可加入架構及研究指南作技術參考。以後更新先核對實際 code、列明修改及測試、保存 rollback；詳見 CHANGELOG。

Rev 1.4：只替換 GUI 及四份相關文件，新增輸出資料夾捷徑；保留原有四個執行按鈕、BAT、模型及統計。


## 8. Database Backup — Rev 1.5 candidate (installation pending)

Close GUI. Extract the three new program/installer files from `RaceLensHK_Database_Backup_Rev1.5_candidate.zip` into the existing scrap root; run `install_database_backup.bat`. It validates the local Rev 1.4 structure and backs up the original GUI to `C:\RaceLensHK_Backup\gui_source`. If validation fails, stop; provide the current GUI source, do not replace it with the old GitHub version. Launch normally.

In `Database Backup`, use `Create Full Backup` monthly and before upgrades. Stop external database jobs and schema changes first. It uses the local `.env` (local loopback host, hkjc, port 3306) and existing mysqldump.exe; no new package required if python-dotenv is already installed. It saves each full SQL dump and checksum CSV in `C:\RaceLensHK_Backup`, checks nonempty dump/completion marker and stored hash, and logs results. `Verify Latest Backup` requires original checksum sidecar; no fallback to older files. `Open Backup Folder` opens output root. No automatic deletion or restoration. If .env uses a non-loopback hostname or conflicting environment values, the job refuses; do not change Production .env merely to bypass validation. Temporary MySQL credential file uses current user's private temp folder, removed on normal exit; ensure user-only ACL, check for leftover `racelens_mysql_*` folders if abruptly interrupted. Do not upload dump or credentials to GitHub. Copy backup and CSV to independent storage.

`PASS` is file integrity only, not full restore equivalence. The 10 Dec manual restore has a pending future_predictions_v5 checksum discrepancy. Keep existing SQL backup, race_results_bk and test DB. No automatic scheduler. Rollback: close GUI, restore original timestamped GUI from gui_source. Candidate docs are under docs/; sync after confirming installation.
