V5.3 research-only update (requires installed V5.1 and V5.2)
Close GUI, back up race_results_gui.py, extract these files into project root.
Launch as usual. Backtest > V5.3 research uses Model Training tab dates and trees.
Defaults: 5 years, 350 trees, 12 threads; quarterly walk-forward folds.
CLI: python research_v53.py --years 5 --trees 350 --threads 12 --validation-start 2024-01-01 --test-start 2026-01-01
Nine configurations: pooled baseline; race logit-shift calibration; 365/730-day exponential half-life sample weights (normalized mean 1); separate course classifiers (pooled fallback below 500 runners or one class); equal pooled/course probability blend; ranker; 25% and 50% ranker percentile-rank blends.
Ranker and rank blends are scores only, not probabilities; Brier/log loss intentionally blank. Calibration assumes three finishers, which may not hold in dead heats. All train dates precede each validation quarter. Existing point-in-time feature engine is reused. No production changes or database writes.
Output: outputs/v53_research/<timestamp>/summary.csv, folds.csv, race_breakdown.csv, paired_intervals.csv, validation_predictions.csv, settings.json. Dashboard filters saved runs by course, surface, distance and class. Paired intervals use 2000 meeting-date bootstrap resamples, exploratory and not adjusted for multiple comparisons or temporal dependence between meetings.
Default validation dates reuse V5.2 data, so results are exploratory; fresh prospective data needed before deployment. Earlier 2026 test has already been inspected, so is not pristine. No automatic promotion.
Test: python test_v53.py (synthetic, requires existing test_v5.py). Syntax and synthetic test passed in development; live MySQL and Windows GUI not tested. Runtime not benchmarked. No new dependencies.
