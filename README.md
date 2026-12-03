# Preference Learning Beyond English with Limited Data (CS329H)

This project trains a Bradley–Terry reward head on frozen `multilingual-e5-small` embeddings.
It compares three ways of spending a small adaptation budget on French, Spanish and German:
uniform allocation, targeted allocation (proportional to error) and an English-only control.

## Pipeline

```bash
pip install -r requirements.txt
python src/preprocess.py         # MixReward -> data/processed/mixreward_clean
python src/create_splits.py      # prompt-grouped 80/20 splits per language
./run_all.sh                     # baseline -> adaptation grid -> M-RewardBench -> tables/figures
```

| Script | What it does | Main outputs |
|---|---|---|
| `src/config.py` | Every setting (paths, encoder, budgets, seeds, optimiser) | — |
| `src/train_full_baseline.py` | Reserves 500 unseen English pairs (prompt-grouped), trains the baseline on the rest, and evaluates on all 4 validation sets | `outputs/checkpoints/baseline_en.pt`, `outputs/results/baseline.json` |
| `src/allocation.py` | Computes uniform/targeted weights, largest-remainder counts and the spread-vs-uncertainty check | printed |
| `src/adapt.py` | Runs uniform/targeted/English control × B∈{100,300,500} × 3 seeds, every run starting from the baseline checkpoint (hash-checked) | `outputs/results/adaptation_results.json`, `outputs/checkpoints/adapt/*` |
| `src/evaluate_mrewardbench.py` | Final test on M-RewardBench (FR/ES/DE) and RewardBench (EN), with an overlap check | `outputs/results/mrewardbench_results.json` |
| `src/make_report_assets.py` | Builds the LaTeX tables, number macros, figures and paired bootstrap CIs | `outputs/tables/*.tex`, `outputs/figures/*.pdf` |

Embeddings are cached in `data/processed/embeddings/`. Each cache file is keyed by a hash of the encoder settings and the exact row text.

## Tests

```bash
python tests/test_allocation.py
python tests/test_pipeline_synthetic.py   # full pipeline on synthetic data + hashing encoder
```

The synthetic test numbers are meaningless; they only check that the code and its bookkeeping work.

## Report

`report/sections/experimental_setup.tex` and `report/sections/results.tex` take every number from `outputs/tables/macros.tex` and the generated tables.
`report/preview.tex` compiles the two sections on their own (`cd report && pdflatex preview`).
