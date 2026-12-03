# CS329H: Evaluating and Improving Preference Learning Beyond English with Limited Data

**Course:** Stanford CS329H  
**Researchers:** Thet Htar Thin Zar and Saanvi Chawla  
**Deadline:** December 3, 2026

---

## Research Question

Can a small budget of multilingual preference comparisons meaningfully improve a
reward model trained primarily on English data? Specifically, does allocating
feedback toward lower-performing languages (targeted allocation) outperform
uniform multilingual allocation and additional English-only training under the
same data budget?

---

## Dataset

**MixReward** — SUSTech-NLP/MixReward on Hugging Face  
<https://huggingface.co/datasets/SUSTech-NLP/MixReward>

- 64,528 total preference comparisons across multiple languages and domains
- This project uses English, French, Spanish, and German (32,489 cleaned examples)
- Domains: Safety, Code, Reasoning, Chat, Math, Instruction Following

The raw dataset is downloaded from Hugging Face at preprocessing time and cached
locally by the `datasets` library. It is **not** stored in this repository.

---

## Repository Structure

```
CS329H/
├── src/
│   ├── explore_mixreward.py     # Initial dataset exploration
│   ├── check_data.py            # Diagnostic quality checks (run before preprocess)
│   ├── preprocess.py            # Cleans MixReward and saves to data/processed/mixreward_clean
│   ├── create_splits.py         # Prompt-grouped 80/20 train/val splits per language
│   ├── reward_model.py          # RewardHead and Bradley–Terry loss
│   ├── train_baseline.py        # English-only 100-example pilot (E003/E004)
│   ├── test_encoder.py          # Verifies frozen E5 encoder
│   ├── test_reward_model.py     # Verifies RewardHead on synthetic data (E001)
│   ├── test_real_pair.py        # Verifies full pipeline on one real pair (E002)
│   ├── audit_preprocessing.py  # Reproduces and verifies preprocessing (Task 1)
│   └── audit_leakage.py        # Checks splits for data leakage (Task 2)
├── data/
│   └── processed/               # Gitignored — regenerate with scripts below
│       ├── mixreward_clean/     # Cleaned dataset (Arrow format)
│       ├── splits/              # Per-language train/val splits
│       └── embeddings/          # Cached E5 embeddings for pilot experiments
├── EXPERIMENT_LOG.md            # Full record of experiments and findings
├── requirements.txt             # Pinned Python dependencies
├── quickstart.sh                # End-to-end quickstart script
└── README.md
```

> **Note:** The entire `data/processed/` directory is gitignored. A fresh clone
> must regenerate it by running the preprocessing and split-creation scripts.

---

## Environment Setup

This project was developed and tested with:

| Component | Version |
|---|---|
| Python | 3.14.6 |
| PyTorch | 2.11.0 |
| Transformers | 5.24.0 |
| datasets | 5.2.0 |
| sentencepiece | 0.2.3 |
| scikit-learn | 1.9.1 |

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Install pinned dependencies:

```bash
pip install -r requirements.txt
```

> The multilingual E5 encoder (`intfloat/multilingual-e5-small`, ~117 MB) is
> downloaded from Hugging Face the first time `train_baseline.py` or any
> test script is run.

---

## Reproducing the Data Pipeline

All scripts must be run from the **repository root** directory. Data paths in
the scripts are relative to the repository root.

### Step 1 — Clean the raw dataset

Downloads MixReward from Hugging Face (cached after first run) and applies the
four-step cleaning pipeline.

```bash
python src/preprocess.py
```

Expected output:

```
Original examples: 64528
Cleaned examples: 32489
de: 2853
en: 20936
es: 4163
fr: 4537

Saved cleaned dataset to data/processed/mixreward_clean
```

### Step 2 — Create train/validation splits

Groups comparisons by `(language, prompt)` and splits 80/20. Prompts are
guaranteed to appear in only one split within each language.

```bash
python src/create_splits.py
```

Expected output:

```
en: train/adaptation=16749, validation=4187
fr: train/adaptation=3627, validation=910
es: train/adaptation=3329, validation=834
de: train/adaptation=2285, validation=568

All splits saved successfully!
```

---

## Running the English Pilot

Runs 20 epochs of Bradley–Terry training on 100 shuffled English examples,
evaluating on 50 validation examples. Embedding caches are created on first run.

```bash
python src/train_baseline.py
```

Expected output (from Experiment E004):

```
Loading cached training embeddings...
Loading cached validation embeddings...
Epoch 5: loss=0.6926, val_accuracy=0.320
Epoch 10: loss=0.6915, val_accuracy=0.320
Epoch 15: loss=0.6904, val_accuracy=0.380
Epoch 20: loss=0.6893, val_accuracy=0.380
```

> This is a preliminary pilot on 100 training examples and 50 validation
> examples. The validation set is too small for reliable accuracy estimates.
> See EXPERIMENT_LOG.md §7–8 for full context.

---

## Running the Audit Scripts

### Preprocessing audit

Reproduces the cleaning pipeline from scratch and compares against the saved
`data/processed/mixreward_clean` dataset. Requires network access.

```bash
python src/audit_preprocessing.py
```

Expected final line: `RESULT: PASS`

### Data leakage audit

Checks all saved splits for prompt overlap, duplicate comparisons, reversed
pairs, and cross-language overlap. Runs entirely on local data.

```bash
python src/audit_leakage.py
```

Expected final line:
`RESULT: PASS with WARNINGS — No confirmed leakage; review potential issues above.`

Known warnings (see Limitations):
- 4 cross-language prompt overlaps (en/fr: 1, en/de: 3) — likely legitimate
- 1 near-duplicate pair in `es_train` (internal whitespace variation in rejected field)

---

## Model Architecture

| Component | Detail |
|---|---|
| Encoder | `intfloat/multilingual-e5-small` (frozen) |
| Embedding dimension | 384 |
| Pooling | Attention-mask mean pooling |
| Normalization | L2 |
| Input template | `query: Prompt: {prompt} Response: {response}` |
| Max sequence length | 512 tokens |
| Reward head | Linear(384 → 1) |
| Loss | Bradley–Terry negative log-likelihood |
| Optimizer | Adam, lr=0.001 |

---

## Implemented Functionality (Verified)

- [x] MixReward dataset exploration and quality diagnostics
- [x] Data cleaning pipeline (four exclusion steps, see EXPERIMENT_LOG.md §2)
- [x] Prompt-grouped 80/20 train/validation splits with within-language disjointness
- [x] Frozen multilingual E5 encoder with mean pooling and L2 normalization
- [x] Bradley–Terry reward head and loss
- [x] Embedding caching for the pilot experiment
- [x] Seeded sampling for reproducible subset selection
- [x] 100-example English pilot (Experiments E003, E004)
- [x] Preprocessing reproducibility audit
- [x] Data leakage audit

---

## Pending (Teammate's Responsibilities)

The following are under separate development by Saanvi Chawla and are **not**
reflected in this repository:

- Full English-only baseline training (larger training set, minibatch training)
- English-budget control experiment
- Uniform multilingual allocation (B = 100 / 300 / 500)
- Targeted (error-proportional) allocation
- Final evaluation against M-RewardBench
- Figures and final results

---

## Known Limitations and Open Issues

1. **`data/processed/` is gitignored.** Anyone cloning this repository must
   re-run `preprocess.py` and `create_splits.py` to regenerate the data.
   The splits are deterministic given the same raw dataset and seed (42).

2. **Embedding cache does not encode metadata.** The cache filenames
   (`en_train_100.pt`, `en_val_50.pt`) identify the split and size but not
   the encoder version, random seed, or input template. If any of these change,
   delete the cache files and re-run.

3. **Small pilot validation set.** Validation accuracy in E003/E004 is computed
   on 50 examples. These estimates have high variance and should not be compared
   across pilots.

4. **Pilot does not use minibatching.** `train_baseline.py` trains on the full
   100-example set as a single batch. The full baseline must use minibatches.

5. **1 near-duplicate in `es_train`.** Records 1202 and 1203 share the same
   prompt, chosen response, and rejected response after whitespace normalization,
   but differ by a single double-space in the rejected field. They were not
   removed by `preprocess.py` because it uses `strip()` rather than full
   whitespace normalization.

6. **4 cross-language prompt overlaps.** One prompt appears in both `en` and `fr`
   splits; three prompts appear in both `en` and `de` splits. These are likely
   code/SQL prompts from a shared source dataset. No removal has been applied.

7. **M-RewardBench overlap not checked.** The `audit_leakage.py` script includes
   a placeholder for cross-dataset overlap against M-RewardBench, but the
   benchmark is not available locally. This check must be completed before
   final evaluation.

8. **Python 3.14 is pre-release software.** The virtual environment uses
   Python 3.14.6, which may not be available on all systems. Python 3.11 or
   3.12 should also work with these package versions.

---

## Quickstart

See `quickstart.sh` for a single script that runs the full pipeline end-to-end.

```bash
bash quickstart.sh
```

---

## Final Experimental Pipeline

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
