#!/usr/bin/env bash
# Full experimental pipeline. Run from the repository root, after
# src/preprocess.py and src/create_splits.py have produced data/processed/splits.
set -euo pipefail
export PYTHONPATH=src

python3 src/train_full_baseline.py      # E005: reserve control pool, train + save baseline
python3 src/allocation.py               # print weights, spread check, allocation counts
python3 src/adapt.py --single targeted 300 0   # quick check that one adaptation run works
python3 src/adapt.py                    # E006: full grid (3 strategies x 3 budgets x 3 seeds)
python3 src/evaluate_mrewardbench.py    # E007: final test (M-RewardBench + RewardBench)
python3 src/make_report_assets.py       # tables, macros and figures for the report
