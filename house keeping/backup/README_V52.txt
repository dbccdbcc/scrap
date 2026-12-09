V5.2 research update (requires installed V5.1)

Close GUI after any running task completes. Back up race_results_gui.py,
then extract these files into the existing project folder. Launch normally.
Backtest > V5.2 research uses the Model Training tab's validation start,
test start (exclusive), and tree count. Five-year rolling windows and 12
CPU threads are defaults. No production model, cache or database writes.

CLI quick smoke run (same Python environment as GUI):
python research_v52.py --trees 50 --skip-adjusted
Full CLI: python research_v52.py --years 5 --trees 350 --threads 12
Full research includes 9 models, plus race-level probability adjustment;
quality-adjusted jockey features require additional chronological fits.
It may take considerably longer than routine full training. No estimate
has been measured on your computer. Do not interrupt a production job.

Each run gets its own outputs/v52_research/<timestamp>/ directory:
summary.csv, folds.csv, race_breakdown.csv, horse_breakdown.csv,
feature_importance.csv, validation_predictions.csv, settings.json.
Summary/folds/race breakdown are saved after each completed experiment;
remaining files are saved at completion. Partial runs are not complete.

Adjusted jockey scores use prior-date residuals (actual top3 minus horse-
and-race-only model probability), rolling 200 rides, shrinkage of 20
pseudo-rides with zero residual. Quarterly baseline models use only earlier
outcomes; first year is warmup. These scores are associations, not causal
estimates of skill. Raw jockey features are excluded in adjusted_jockey.
Race calibration shifts logits to sum to three without changing rank;
this is a constraint, not a guarantee of better calibration; dead heats
can violate exactly-three assumptions. No odds are model inputs.
The historical validation period has already been used for exploration.
Use a new chronological holdout for confirmation before deployment.
