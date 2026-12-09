# RaceLens HK — Model Research & Validation Guide

2026-12-09｜文件 Revision 1.2｜研究版本不等於 Production 升級

## 1. 研究守則與基準

Production V5.5.1 保持原樣；所有 V5.2、V5.3、V6 研究只能獨立驗證。2024–2025 已反覆用於實驗；2026 historical test 亦已檢視，不能當作全新獨立 holdout。需新 chronological/prospective sample，預先定義評估指標、時間窗及 selection rule，避免事後選擇。未有證據證明 V6、gap、agreement 能穩定提升準確度或盈利。

V5 training 設計：預設 quarterly expanding walk-forward validation 2024–25，candidate windows 2、3、5、10 年及 all history；2026 起單一 fixed-model chronological test，之後依已選 window refit 部署模型。較早 test-period outcomes 可作較後 meeting 的 point-in-time features，但不參與 test model fitting。Selection precision@3 優先、其次 Brier。350 trees、12 threads（`V5_THREADS` 可覆寫）。`--end-date`、`--validation-start`、`--test-start`、`--csv` 為訓練選項。只在獲批准、備份後訓練；**Quick test 也覆寫正式 model 目錄**，不可當無害 smoke test。V5.1 會 archive 之前模型，但不可取代使用者完整備份。原始訓練不含 odds；市場 benchmark 只作比較。

## 2. 研究功能入口及指令

從 scrap 根目錄執行，使用與 GUI 相同 Python。Backtest 按鈕讀 Model Training tab 的 validation/test dates、tree count；Research GUI 不使用 Production 的候選 window 清單作完整替代。以下日期/樹數為舊版預設範例，並非新驗證安排。

| GUI / 模組 | 用途 |
|---|---|
| Model Training → Data audit | `data_audit_v5.py`，模型資料品質 |
| Backtest → View backtest | `backtest_v5.py` 讀已保存 metrics |
| Jockey ablation | `jockey_ablation_v51.py`，五種 feature subsets，validation only |
| V5.2 research | `research_v52.py` |
| V5.3 research | `research_v53.py` |
| Research dashboard | 已保存 V5.3 分組（course/surface/distance/class） |
| V6 place research | `research_v6.py` |
| Confidence → Run confidence analysis | `confidence_v55.py` |

```bat
python research_v52.py --years 5 --trees 350 --threads 12
python research_v53.py --years 5 --trees 350 --threads 12 --validation-start 2024-01-01 --test-start 2026-01-01
python research_v6.py --years 5 --trees 350 --threads 12
```

V5.2 快速研究（非 Production Quick test）：`python research_v52.py --trees 50 --skip-adjusted`。研究支援 `--csv` 歷史 export，資料留本機。完整 V5.2 quality-adjusted 特徵需額外 chronological fits，耗時未在本機量度；不要中斷其他正在進行的工作。V6 如缺依賴，使用同一 Python 安裝 `requirements_v6.txt`（LightGBM 4.6.0、CatBoost 1.2.8）；其他研究無額外 V6 套件需求。

## 3. V5.1 Jockey Ablation 與 V5.2

V5.1 比較五組 feature subsets，保存 `jockey_ablation_v51.csv`，不改模型。V5.2 九個 models 加 race-level probability adjustment；quality-adjusted jockey residual = actual top3 − horse/race-only model probability，使用先前日期、rolling 200 rides、20 pseudo-rides shrinkage to zero。Quarterly baseline 僅用較早結果，首年 warmup。Adjusted_jockey 排除 raw jockey features；不是因果技能估計。Race calibration shift logits 使合計 3，不改排名；dead heat 可違反假設，並非保證改善 calibration。

輸出 `outputs/v52_research/<timestamp>/`：summary.csv、folds.csv、race_breakdown.csv、horse_breakdown.csv、feature_importance.csv、validation_predictions.csv、settings.json。部分 summary/folds/race_breakdown 於各實驗完成後保存；未完整 run 不當完整研究。

## 4. V5.3：時間衰減、分場與 Ranking

九個 configurations：pooled baseline、race logit-shift、365/730-day exponential half-life sample weights（mean 1）、separate course classifiers（少於 500 runners 或單類別 fallback pooled）、equal pooled/course blend、ranker、25%/50% ranker percentile-rank blends。Ranker/rank blend 是 scores 非機率，Brier/log loss 留空。所有 train dates 早於 validation quarter，沿用 point-in-time feature engine。Paired intervals 為 2000 meeting-date bootstrap resamples，exploratory，不涵蓋多重比較及 meeting 間 temporal dependence。

輸出 `outputs/v53_research/<timestamp>/`：summary.csv、folds.csv、race_breakdown.csv、paired_intervals.csv、validation_predictions.csv、settings.json。Dashboard 讀保存結果。不得自動推廣至 Production。

## 5. V6 Place Research

七個 top3 experiments：V5 baseline、enhanced XGB、LGBM、CatBoost、equal probability ensemble、adjusted ensemble、adjusted baseline。Enhanced features 包含 date-frozen pairwise Elo（initial 1500，K=24）、previous opposition rating、rating residuals、margin/finish consistency、running position changes、historical distance/class/weight comparison、draw/style interaction。無 odds feature。市場參考用 final historical WIN odds rank，非賽前可取得的 place odds 或 ROI。Race adjustment 假設三個 placers，dead heat 可違反。

輸出 `outputs/v6_research/<timestamp>/`；不寫 Production model 或 DB，沒有 future scoring、production integration 或 persistent V6 feature cache。V6 仍依賴 V5.2/V5.3 程式，勿移除。

## 6. Confidence V5.5 / Diagnostics V5.5.1

Confidence 讀最新 V5.3 `validation_predictions.csv`（mtime），可用 `--validation` 指定；另讀 `outputs/live_history/prediction_archive.csv`、`race_evaluation.csv`，若 Excel 鎖定則指定同一輪替代檔。輸出 `outputs/confidence_v55/<UTC timestamp>/`。Dashboard 可按 probability、gap、agreement、course、surface、distance、class、overall 看 first-ranked 歷史分組。歷史年度比較為 exploratory，並無自動 selection threshold；validation export 無 horse-experience 欄或已核實派彩。

```bat
python confidence_v55.py --validation "PATH_TO_VALIDATION.csv" --archive "PATH_TO_ARCHIVE.csv" --evaluation "PATH_TO_EVALUATION.csv"
```

替換真實路徑。Diagnostics：raw top3 probability 為正式機率；adjusted probability 是研究值；gap 是首選減第二選 percentage points；agreement 比較 ranker 首選（ranker 不可用為 unknown）；historical n/rate 來自最新 Confidence pooled 年份 bands，校準不一定與 Production 一致。每次保存 snapshot 與 model fingerprints，DB run ID 如可用。只對原始首選有已知結果的 records 進行 exact eligible run + runner key 比對，unknown 不可推測為 withdrawal。Starter-adjusted metric 另報。舊 prediction 不補造 diagnostics。

## 7. 可選 Paper Ledger（只記錄模擬研究）

複製 `paper_ledger_template.csv` 至 `outputs/paper_ledger.csv`。事前獨立時間戳、唯一 selection ID；事後記錄 settlement amounts、source、UTC settled_at，status pending/settled/void。金額 decimal currency units；gross return 含退回 stake；void gross=stake，ROI 排除 void stakes；drawdown 按 settlement order，不預設本金。來源及事前記錄未獨立核實，無自動派彩、投注或盈利證明。可用 `confidence_v55.py --paper-ledger` 指定檔案（需配合正常 confidence 輸入）。

## 8. 驗證與測試

核心指標：首選勝出、首選 top3、precision@3、NDCG@3、Brier（機率模型）、calibration、sample size、有效/未配對場數。先查 data coverage、cutoff、run ID、model ID，再計算；研究 comparison 用相同 eligible races。避免用 rank scores 計機率損失，避免以 overlapping periods 當獨立。報告原始首選與 starter-adjusted denominator。

本機在備份後可執行以下原有 synthetic tests（不是本次測試結果）：

```bat
python test_v5.py
python -m unittest test_cache_v51 test_history_v54 test_v541 test_confidence_v55 test_diagnostics_v551 -v
python test_v53.py
python -m unittest test_v6 -v
python -m unittest discover -s patreon_reporting -p "test_*.py" -v
```

`test_connection.py` 涉及真實 DB，不屬離線 unit test；先核對本機設定。舊 README 所稱 Linux synthetic tests、渲染測試不是 Windows/live MySQL 保證。不要把歷史測試聲稱當本次重新測試。現有 29 場 evaluation 紀錄及限制見 PROJECT_MASTER。研究結果應在報告中保留 exact settings、資料 cutoff、樣本數、baseline、uncertainty、未完成項目及新資料驗證；未經批准不修改正式模型。
