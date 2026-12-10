# RaceLens HK — 系統架構及程式依賴

2026-12-10｜文件 Revision 1.5.1｜來源：scrap.zip 靜態原始碼、BAT、原有 README 及 Project 交接。

## 1. 系統分層（現行路徑不變）

```text
launch_gui.bat → race_results_gui.py
  Historical Results → scrape_race_results_auto_date.py → MySQL race_results
  Race Card          → scrape_race_card.py → MySQL future_races + race_schedule
  Model Training     → train_model_v5.py / data_audit_v5.py
  Prediction         → future_race_prediction_v5.py → outputs/v5 + MySQL archive
  Prediction History → prediction_history_v54.py / diagnostics_v551.py
  Confidence         → confidence_v55.py
  Backtest           → backtest_v5.py / jockey_ablation_v51.py / research_v52/v53/v6.py
  Patreon Reporting  → patreon_reporting/patreon_data_audit.py
                     → patreon_reporting/patreon_analytics.py
                     → patreon_reporting/patreon_chatgpt_report.py
                     → patreon_reporting/patreon_posts.py

run_patreon_*.bat → patreon_reporting/ (與模型訓練、推論獨立)
  audit → analytics → charts + descriptions + optional posts → report exporter
```

GUI 既有模型工作以同一 interpreter 啟動子程序，一次一項工作；訓練不可透過 GUI 取消。Rev 1.3 Patreon 分頁直接以 subprocess 啟動四個原 Python 入口，不執行 BAT pause；優先 Windows BAT 指定 Python39 路徑，否則 GUI interpreter。共用 launch/worker/Activity log、全域工作鎖及 exit code 錯誤處理，不觸發額外 refresh_dates。Audit/Analytics 可選 exclusive HK cutoff；其餘使用原有 saved-run defaults。BAT 保留。

Rev 1.4：`App.open_patreon_folder(kind)` 以 `outputs/patreon/{audit,analytics}/` 下有效 `YYYYMMDDTHHMMSSffffffZ` UTC 時間戳目錄名稱選最新 run，包括失敗/未完成目錄；無 run 則開啟對應根目錄。Windows 使用 `os.startfile`，macOS/Linux 使用 `open`/`xdg-open`。共用工作鎖；只作檔案瀏覽，不讀 DB 或執行分析；log 顯示實際路徑。若工作在建立 run 之前失敗，最新現有目錄可能屬較早工作。

## 2. Production 核心

| 檔案 | 職責 |
|---|---|
| `race_results_gui.py` | 主介面、工作啟動、診斷及報表讀寫 |
| `scrape_race_results_auto_date.py` | 現行 GUI 歷史賽果擷取 |
| `scrape_race_card.py` | 排位、賽事日程擷取；schedule 失敗不阻止 card 儲存 |
| `feature_engine_v5.py` | point-in-time 特徵 |
| `model_common_v5.py` | DB、history、metrics、outputs/v5 |
| `train_model_v5.py` | 訓練及 calibration（預測直接 import calibrate） |
| `future_race_prediction_v5.py` | 正式 top3 機率、排名、archive、TreeSHAP 及診斷 |
| `performance_v51.py` | trusted historical state pickle cache |
| `prediction_history_v54.py` | archive、eligible snapshot 評估 |
| `race_schedule_v541.py` | schedule table、解析及 2 Dec seed |
| `safe_csv_v541.py` | 安全 CSV 寫入及鎖定時替代路徑 |
| `confidence_v55.py` | 歷史信心分析及可選 paper ledger |
| `diagnostics_v551.py` | raw/adjusted、gap、agreement、歷史 bands、精確 archive 配對 |

版本號是累積式模組，不是互相取代的獨立程式。V5.5.1 仍 import V5/V5.1/V5.4/V5.4.1 功能。GUI 仍啟動研究及測試相關工具，不能因舊版本號而搬走。

### 靜態 Import map（同一 ZIP 內本地模組）

以下由 AST 抽取，包括 function scope import；不表示執行時所有分支都一定觸發。GUI subprocess 和 BAT 另列於上方，不屬於 Python import。

| 程式 | 本地 import |
|---|---|
| `backtest_v5.py` | `model_common_v5` |
| `data_audit_v5.py` | `feature_engine_v5`, `model_common_v5` |
| `diagnostics_v551.py` | `safe_csv_v541` |
| `future_race_prediction_v5.py` | `diagnostics_v551`, `feature_engine_v5`, `model_common_v5`, `performance_v51`, `prediction_history_v54`, `safe_csv_v541`, `train_model_v5` |
| `jockey_ablation_v51.py` | `feature_engine_v5`, `model_common_v5`, `train_model_v5` |
| `model_common_v5.py` | `feature_engine_v5` |
| `patreon_reporting/chart_composite.py` | `chart_locale` |
| `patreon_reporting/chart_descriptions.py` | `chart_composite` |
| `patreon_reporting/patreon_analytics.py` | `patreon_charts`, `patreon_chatgpt_report`, `patreon_data_audit`, `patreon_insights` |
| `patreon_reporting/patreon_charts.py` | `chart_descriptions`, `chart_locale`, `patreon_posts` |
| `patreon_reporting/patreon_posts.py` | `chart_composite`, `chart_descriptions` |
| `patreon_reporting/test_patreon_analytics.py` | `patreon_analytics`, `patreon_charts`, `patreon_data_audit`, `patreon_insights`, `test_patreon_data_audit` |
| `patreon_reporting/test_patreon_chatgpt_report.py` | `patreon_chatgpt_report` |
| `patreon_reporting/test_patreon_data_audit.py` | `patreon_data_audit` |
| `performance_v51.py` | `feature_engine_v5`, `model_common_v5` |
| `prediction_history_v54.py` | `feature_engine_v5`, `model_common_v5`, `race_schedule_v541`, `safe_csv_v541` |
| `race_results_gui.py` | `model_common_v5`, `prediction_history_v54` |
| `research_v52.py` | `feature_engine_v5`, `model_common_v5`, `train_model_v5` |
| `research_v53.py` | `feature_engine_v5`, `model_common_v5`, `research_v52`, `train_model_v5` |
| `research_v6.py` | `feature_engine_v5`, `model_common_v5`, `research_v52`, `research_v53`, `train_model_v5` |
| `scrape_race_card.py` | `model_common_v5`, `race_schedule_v541` |
| `test_cache_v51.py` | `feature_engine_v5`, `performance_v51`, `test_v5` |
| `test_confidence_v55.py` | `confidence_v55` |
| `test_diagnostics_v551.py` | `diagnostics_v551` |
| `test_history_v54.py` | `prediction_history_v54` |
| `test_v5.py` | `feature_engine_v5` |
| `test_v53.py` | `feature_engine_v5`, `research_v53`, `test_v5` |
| `test_v541.py` | `prediction_history_v54`, `race_schedule_v541`, `safe_csv_v541`, `test_history_v54` |
| `test_v6.py` | `research_v6`, `test_v5` |
| `train_model_v5.py` | `feature_engine_v5`, `model_common_v5` |

## 3. 正式模型設計與限制

現行部署為 top-three XGBoost classifier，使用 validation OOF logistic scaling 校準；部署模型 refit 後校準轉移是近似。機率是各馬匹的 marginal estimate，不強制合計 3。win classifier 及 graded ranker 為研究/診斷用途，不影響正式排名。正式排序依 `proba_top3` 降序、相同時依馬號；top 3 標 `pred_top3`。不使用賠率作訓練 feature；輸出保留 win/place odds 供相容性。研究 adjusted probability 是 sidecar，不可代替正式機率。

特徵：同一香港賽日不使用當日其他賽事結果；歷史優先 horse code，無 code 時只用先前唯一 name match；name/code 轉換可能遺失歷史。排除異常馬號、未知 finish status、scratch、malformed rows；重複資料保留最大 id。部分明確未完成賽事狀態作負 target。少於三個 top3 或無 winner 的歷史賽事不作 supervised label group，但不代表所有進入歷史 state 的 race 完整。Form 最多 100 starts；context 最多 200 observations，固定 smoothing priors；H2H 最多 20 次有序配對。Speed 為過往頭馬時間 seconds/km，非 sectional speed；細微 LBW 數值為近似。現行 declared body weight 和當場 finish time 不作預測輸入。未來場地、負磅及退賽可能不同於賽果。

Cache：`outputs/v5/history_state_v51.pkl`；fingerprint 涵蓋資料內容、欄型及 feature source bytes。相同內容 reuse；只追加較後日期可增量更新；歷史修正重建。確認已關閉工作後可刪除此單一可信本機 cache 重建（非刪模型），不可載入外來 pickle；也可 CLI `--no-cache`。V5.4.1 修正空 frame concatenation 曾觸發一次重建，不代表當前仍要重建。

## 4. Database、archive 與 cutoff

| Table | 用途 |
|---|---|
| `racedates` | 賽日 |
| `race_results` | 歷史賽果 |
| `future_races` | 未來排位與條件 |
| `future_predictions_v5` | 最新正式預測；交易替換 |
| `prediction_history_v5` | 多次預測 archive；run ID、UTC 時戳、模型 fingerprint |
| `race_schedule` | 排定開跑 UTC 及來源，保留最早已記錄時間 |
| `future_predictions_v4` | 舊相容表；日常不寫入 |

V5.4 引入 archive，V5.4.1 使用 schedule cutoff 取代純香港午夜。DB-enabled 預測在同一 InnoDB transaction archive + DELETE/INSERT 當前表；空輸出拒絕替換。CSV-only 不寫 history。模型 fingerprint 涵蓋 manifest 與 top3 model；不可回填或偽造舊預測 timestamp。診斷/CSV 是 DB commit 後 best-effort sidecar；不保證與 DB 同一交易，需檢查 log。

每場以最新 eligible run 評估，不因賽果選擇 snapshot，多 run 不重複累計場數。匹配日期、馬場、場次、馬號及標準化馬名，明確 scratches 排除後維持原先相對排名；取消、缺漏、歧義、starter mismatch、名次序列不完整不納入。Dead heat 可以超過三個 top3；非完成者按程式規則處理。只有 selected evaluable snapshot 的實際結果欄會填入；原始 archive 全保留，null 不等於退賽。Dashboard Brier 為 equal-race mean。Model ID 可另作分組。舊 2 Dec HV seed（HKT 18:40、19:10、19:40、20:10、20:40、21:10、21:45、22:15、22:50）來自舊版說明及 schedule 程式，未於本次重新向官方核對；排定時間非實際起步。

## 5. Analytics 1.1 / Data Audit 1.1

`patreon_data_audit.py` 讀取 MySQL 歷史完整欄位（READ ONLY transaction、SELECT、rollback/close），亦支援 `--csv` 離線模式。不讀模型或寫 DB。預設 `--before` 排除香港今日。最新 200 個 observed race keys 逐一審核，invalid race 不以更舊賽事補足。少於 200 或結構異常則 FAIL；audit 仍產出診斷。已知退賽允許 blank/reused 馬號，實際出賽馬必須具有效身份及唯一馬號；未知 code、重複或不合理名次 flag。舊 2026-11-14 ST R6 取消例外由 code/README 記錄，其他 visible gaps 仍 fail。當日不同馬場不假設官方時間順序。整個漏賽日、尾場/末位馬缺失可能無法靠結構 gate 發現。

Audit outputs：`outputs/patreon/audit/<timestamp>/` 下 `audit_summary.json`、`race_quality.csv`、`field_coverage.csv`、`analysis_samples.csv`、`audit_report.txt`。READY：≥60 observations 且 ≥20 races；EXPLORATORY：≥30 且 ≥10；speed/surprise 審查依 race counts。READY 非顯著性或發布批准。

分析十個 families：市場排名、市場×馬場、檔位×馬場×途程、檔位×早段走位、早段走位×途程、騎師市場背景、上仗距離頭馬差距、距上次記錄賽事日數、熱門×檔位、負磅/馬體重×途程；另有 race-level surprise。Market group 來自 final historical WIN odds 排名，ties 用 minimum rank；draw 用 actual starters 且要求完整唯一檔位；running position 用第一個有效 checkpoint，gain 是位置變動而非速度。Prior run 用 explicit horse codes 與合資格歷史賽事，不明同日配對排除；可能跳過不合資格或遺漏賽事。LBW 及重量分組有近似假設。

Market reference：分析 window 首日之前 1095 天；先 market group × field-size band（4–8、9–10、11–12、13–14、15+），不足回退同 market group，不跨 rank 混合；每 reference 至少 100 starts、30 races；unsupported 保留 unavailable。歷史 temporal holdout 以前 80% distinct dates fit、後段 evaluate；Brier/calibration-in-the-large 只作 reference 診斷，不是 Production 驗證。Market surprise：top3 馬的 final rank percentile 取場內平均，再 equal-weighted race mean。JPI/actual-expected index 100 為期望水平，不是因果技能或盈利指標。群組以 race-cluster bootstrap（預設 2000 replicates）計算描述性 intervals，market interval conditional on fitted reference，不全面涵蓋重複馬匹、meeting dependence 或 reference estimation uncertainty，未作多重比較調整。重疊 windows 不獨立。Final odds、實際早段走位皆為事後資料，不是賽前已知 features。

### Reporting 模組

| 檔案 | 功能 |
|---|---|
| `patreon_analytics.py` | gate、計算、run folder、insights、chart、JSON exporter |
| `patreon_charts.py` | EN/zh-Hant chart、呼叫 captions 及 posts |
| `chart_locale.py` | 翻譯及本機字型 |
| `chart_descriptions.py` | 由 aggregates 生成 captions、HTML/MD/JSON |
| `chart_composite.py` | 品牌合成 |
| `racelens_emblem.png` | 本地品牌素材 |
| `patreon_insights.py` | 固定題材 insights |
| `patreon_posts.py` | 本地固定模板文章；chart engine 仍呼叫，不可移除 |
| `patreon_chatgpt_report.py` | 標準庫 JSON exporter；選最新合格指定 run，預設不跳過最新失敗 run |

Analytics 產出 `analytics_summary.json`、`aggregate_statistics.csv`、`market_surprise.csv`、`field_coverage.csv`、`analysis_samples.csv`、`analytics_report.txt`、`insights.json` 及雙語 reader/research PNG（按支援群組）。結構 FAIL 只產出 summary/race_quality，不產圖。Chart failure 保留已算統計。圖表使用明確色階（rate 從零；market delta 零為中心），單 cell 比較 reader panel 抑制；區間標記不代表多重比較後顯著。Caption 跟現行 aggregate，不虛構缺失 groups。

Exporter 含當前及最接近且版本相容、last_date 嚴格較早的 prior window（如有）、coverage、reference、intervals、surprise、chart filenames；不含原始 horse-level rows 或內部預測 diagnostics。不自動上傳或發布、無 OpenAI API key。舊資料不足不能重畫新版 JPI/surprise；不可拿舊 aggregate 假冒新計算。

## 6. 檔案整理與安全邊界

- 所有現行 Python/BAT 相對路徑保持不變；V6 仍依賴 V5.2/V5.3。測試檔案全部保留。
- `train_model.py`、`scrape_race_results.py`、`race_results.csv`、`raceDate.csv` 為靜態審查歸檔候選，未證實無外部排程或人工使用；不在本次移除。
- `tables.sql` 舊 schema 保留參考；不可作現行重建指令。
- `__pycache__` 關閉工作後可重新生成；不是模型或原始碼。
- `.env`、outputs、模型、Git、MySQL 未包含在完整執行環境驗證內，須本機保留。
- 退賽長期正規化、官方中英文馬名 mapping、字型及外部資料核對仍待處理。

## 7. 驗證範圍

本文件根據上傳 ZIP 的靜態 source、20 份 README 及交接資料；Rev 1.3 只執行 Linux/Xvfb GUI 與模擬子程序測試，未執行真實 DB、模型推論或訓練，亦不代表本機程式已安裝。原先各版本測試紀錄列於 CHANGELOG，未於本次重跑。

## 8. Race Card calendar assistant（Rev 1.5 pilot）

`race_results_gui.py` 新增三個 controls 和 event handlers；既有 `run_card`、`scrape_dates`、prediction/analytics 工作均不變。獨立 `race_calendar.py` 使用 urllib + BeautifulSoup（現有依賴）查 HKJC local fixture（月參數 calmonth/calyear）及 local racecard（racedate/Racecourse/RaceNo）。只識別完整 Sunday-first 日曆 grid、明確 ST/HV alt；解析失敗不寫入。9–7 月是實作採用的馬季月份範圍。

`race_meetings` 新表：PRIMARY KEY(race_date,course)，season、status、race_count nullable、source_url、count_source_url、last_updated、count_checked_at。使用 GUI 原有 connect()；明確確認同步後才建立，月份全成功後寫入，重複 key 更新，缺失舊 key 標 review，場數重置；原有表不改。DDL 在 MySQL 可能隱式 commit。次日選擇按 HK date >= today，review/同日歧義拒絕；重新核對月份與首尾卡片日期/馬場、連續同日同場 racecard links，成功才填 GUI。手動 count lookup 可以不依賴新表。首尾 link 一致不是完整性證明，格外取消公告及未知 HTML layout 尚待驗證。

原始 Scraper、模型、Analytics 不在更新包內。未測試 live HTML、Windows 或 MySQL。

## Rev 1.5.1 — Official PDF Edition (2026-12-10)

- Supersedes Rev 1.5 HTML pilot only; Race Card assistant now imports a local official Raceform PDF or downloads the selected/next known local meeting PDF. Existing Scrape method and both scraper files, production V5.5.1, Analytics and original DB tables are unchanged. No automatic scraping or scheduled background execution.
- Independent `race_calendar.py` validates final-version cover date/time, Quick Reference consecutive race numbers and matching distinct current-date runner race serials / venue (AWT maps to ST), and locates Racing Fixtures by heading, not page number. Only ST/HV rows accepted; any unknown fixture row fails closed. PDF archive in `outputs/race_calendar/`; `race_meetings` date/course primary key plus `race_calendar_pdf_imports` audit table with SHA-256, meeting date, version and changes JSON. No destructive deletion; earlier dates preserved, missing current/future rows marked review; old/conflicting versions rejected. Counts remain unknown until a relevant PDF is verified. Missing PDF / date or course mismatch preserves GUI fields.
- GUI: Import official PDF (bootstrap, no autofill), Update & load next meeting, Check selected meeting PDF. Explicit confirmation before updating new tables. User reviews log and invokes original Scrape. New optional dependency `requirements_calendar.txt` (PyMuPDF, pip selects Python-compatible version); use same GUI interpreter. No production package updates.
- Actual supplied 49-page 20261209_starter_all.pdf: final data as at 2026-12-08 11:30, HV, nine races, page 48 lists 61 later fixtures (34 ST / 27 HV) 2026-12-13 to 2027-07-14; matched visual page and extraction. CSV preview includes current meeting plus remaining dates. Not full historical season.
- Tests performed: seven unittest methods passed (real PDF identity/count/fixtures, wrong date/course, bad PDF, diff preservation of past, stale version rollback, review next guard, mocked DB save, URL); Python 3.9 grammar check passed; AST comparison vs Rev 1.5 shows only build_calendar_controls, download_calendar, detect_calendar_card and poll changed (poll label only). Linux Python 3.13 with PyMuPDF 1.26.7; no Windows/Python 3.9 runtime, GUI runtime, real MySQL, live download, other date PDFs, production regression or automated scheduler tested. Season-final empty fixture list fails closed. Future changed next date may require manual official notice check/import; no guarantee of detecting a cancellation from absent PDF.
- Install: back up GUI/module/docs, extract ZIP to scrap; install optional PDF requirement in GUI Python. Import latest known PDF first; verify source and log before scraping. Rollback restore backed-up GUI/module/docs (Rev 1.4 avoids pilot entirely); leave independent tables/archives unused rather than drop data. No publication history change. User-side Project Sources sync required.
