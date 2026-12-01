HKJC MODEL V5 — standalone model upgrade
======================================
Extract these files into your existing project folder alongside .env.
No changes to existing scripts or input tables. Windows Command Prompt:

  python -m pip install -r requirements_v5.txt
  python test_v5.py
  python data_audit_v5.py
  python train_model_v5.py
  python backtest_v5.py
  python future_race_prediction_v5.py --date 2026-12-02 --write-db

Add --course HV or --course ST if required. Replace the example date with
an actual date already in future_races, later than the model training end.
Without --write-db, prediction writes CSV only. With it, the default target
is future_predictions_v5, with the V4 columns and MySQL updated_at field.
Only after validation, use --table future_predictions_v4 --write-db to
upsert into V4. No automatic deletion: older output IDs may remain if cards
were reinserted or runners withdrawn. Review current card membership before
using downstream reports. Back up before replacing existing output.

Training defaults: quarterly expanding walk-forward validation in 2024–25
with candidate windows 2,3,5,10 years and all history (0). 2026 onward held
out for a single fixed-model chronological test, then deployment models
refitted on all eligible data in the chosen window. Earlier outcomes in the
test period may inform subsequent meeting-date features, but not test model
fitting. Selection metric precision@3, then Brier score. The top-three
classifier is the deployment model; win classifier and graded ranker are
saved for research. Test ranker, recent-form and market benchmarks are
reported; the ranker is not used to choose or blend the deployed predictions.
Calibration uses logistic scaling on validation out-of-fold predictions;
its transfer to the refitted final classifier is approximate. Probabilities
are independent marginal estimates, not constrained to sum to three per race.
No odds are used in training; odds remain in output for compatibility.

All models and metrics are saved to outputs/v5, separate from V4. A quicker
smoke run is python train_model_v5.py --windows 5 --trees 50 (not a final
model). Full training rebuilds features from scratch and may take substantial
CPU time. No historical cache is used. --end-date, --validation-start and
--test-start override the split dates; --csv supports offline data exports.

Feature assumptions: no same-day historical results are used, even from
prior races on the same card. Historical horse code is preferred; prior-only
unambiguous name match for code-free cards. Name/code transitions can lose
history. Invalid horse numbers, unknown finishing statuses, scratches and
malformed records are excluded; duplicate entries retain largest id. Some
explicit non-finish statuses receive a negative target. Review audit codes
and code collisions on real data. Incomplete races may still contribute to
historical state; label groups with fewer than three top-three records or no
winner are excluded from supervised learning. This is not a completeness
verification. Speed is a past winning-time benchmark (seconds per km), not
sectional speed. Small beaten margins use approximate numeric values. Form
history holds up to 100 starts; context rates up to 200 observations, with
fixed smoothing priors. H2H holds up to 20 encounters per ordered pair.
Future race conditions/weights and withdrawals can differ from final results;
unknown condition values are supported but distribution shift remains possible.
No current declared body weight or current finish time enters the model.

Testing: synthetic parser, leakage, same-day trainer, feature parity, latest
race and duplicate checks passed; synthetic training and CSV scoring passed
with XGBoost 3.1.3. Real MySQL connection, SQL writes, accuracy and runtime
on the full dataset have not been tested. No GUI integration in this release.
