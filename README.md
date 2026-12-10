# Boston ETA paper code

This is the focused code set for reviewing the paper's data construction, model evaluation, checks, and figures. It excludes exploratory scripts and earlier approaches that were not used for the paper's reported primary results.

## Core Python code

- `scripts/08_rebuild_official_arrivals.py` screens AIS records against the NOAA precautionary-area boundary to create candidate arrival labels.
- `scripts/05_make_snapshots.py` builds the pre-arrival AIS snapshots used for training and evaluation.
- `scripts/06_add_features.py` creates the snapshot-level predictor fields. Route-distance fields are retained for diagnostics but excluded from the frozen model.
- `scripts/19_score_q4_frozen_model.py` fits the pre-specified model on historical data through September 2025 and calculates the untouched October-December 2025 holdout results. Q4 was not used for model tuning.
- `scripts/16_walk_forward_all_snapshots.py` evaluates the expanded development dataset chronologically, grouping errors by actual lead time only after predictions.
- `scripts/17_replay_feature_causality.py` replays model inputs using only AIS observations available at each prediction time.
- `scripts/21_combine_expanded_training_data.py`, `scripts/22_compare_added_history.py`, and `scripts/23_train_expanded_candidate.py` support the later development-data expansion and its paired validation comparison. This June 2026 candidate has not received a fresh final holdout test.
- `scripts/25_build_land_mask.py` prepares the land layer for the study-area figure.
- `config.py` contains shared route and feature configuration used by feature-generation and audit code.

## Figures

- `scripts/24_make_study_area_map.R` creates the two-panel study-area map.
- `scripts/26_make_lead_time_accuracy.R` creates the lead-time accuracy figure from `data/q4_2025_lead_band_accuracy.csv`.

## Supporting direction-label review

The `supplementary/` folder contains `10_build_manual_review_tracks.py` and `18_summarize_direction_flags.py`. These support the audit trail for uncertain or flagged arrival labels; they are not model-fitting scripts.

## Data and environment

The archive contains the selected code and the small Q4 lead-band metrics table, not the full AIS archives. Rebuilding the data tables requires the AIS CSV/ZIP extracts and the processed tables referenced by the scripts. The project uses Python with NumPy, scikit-learn, and joblib for model scripts; the figure scripts also require R. The NOAA boundary and Natural Earth land geometry are project reference data rather than Python code.

The frozen Q4 evaluation script is included so the methodology can be reviewed and the reported result can be reproduced from its specified inputs. Do not use the Q4 results to tune features or model settings. Development results from the expanded data are separate from that final holdout.
