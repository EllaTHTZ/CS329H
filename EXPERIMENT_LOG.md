
# CS329H — Experiment Log

**Project:** Evaluating and Improving Preference Learning Beyond English with Limited Data  
**Researchers:** Thet Htar Thin Zar and Saanvi Chawla  
**Experiment date:** November 21, 2026

---

## 1. Dataset Exploration

**Dataset:** SUSTech-NLP/MixReward

- Original dataset: 64,528 comparisons
- Languages studied: English, French, Spanish, German
- Four-language subset: 32,545 comparisons
- Domains: Safety, Code, Reasoning, Chat, Math, Instruction Following

### Initial Data Quality Checks

| Check | Result |
|---|---:|
| Missing prompts | 0 |
| Missing chosen responses | 0 |
| Missing rejected responses | 0 |
| Identical response pairs | 29 |
| Exact duplicate comparisons | 15 |

**Note:** The initial diagnostic and preprocessing scripts used slightly different equality checks. Removal reasons should be reconciled before reporting final exclusion statistics.

---

## 2. Preprocessing

**Script:** `src/preprocess.py`

Processing steps:

1. Retain English, French, Spanish, and German.
2. Remove records with missing or empty required text fields.
3. Remove comparisons with identical chosen and rejected responses after stripping surrounding whitespace.
4. Remove duplicate comparisons using language, prompt, chosen response, and rejected response.

**Result:** 32,489 cleaned comparisons.

| Language | Cleaned examples |
|---|---:|
| English | 20,936 |
| French | 4,537 |
| Spanish | 4,163 |
| German | 2,853 |
| **Total** | **32,489** |

56 records were removed from the four-language subset. Exact removal categories remain to be verified.

---

## 3. Training and Validation Splits

**Script:** `src/create_splits.py`  
**Random seed:** 42  
**Method:** Approximately 80/20, grouped by `(language, prompt)`.

| Language | Training / adaptation | Validation |
|---|---:|---:|
| English | 16,749 | 4,187 |
| French | 3,627 | 910 |
| Spanish | 3,329 | 834 |
| German | 2,285 | 568 |
| **Total** | **25,990** | **6,499** |

Prompt-disjointness checks passed within each language.

**Pending:** Cross-language overlap checks and overlap checks against M-RewardBench.

---

## 4. Model Architecture

**Encoder:** `intfloat/multilingual-e5-small`

- Embedding dimension: 384
- Encoder parameters: Frozen
- Pooling: Attention-mask mean pooling
- Embedding normalization: L2
- Maximum sequence length: 512 tokens
- Input template: `query: Prompt: {prompt} Response: {response}`
- Reward head: Linear layer, 384 → 1
- Training objective: Bradley–Terry negative log-likelihood

The Bradley–Terry loss is:

\[
\mathcal{L} = -\log \sigma(r_{\text{chosen}} - r_{\text{rejected}})
\]

### Environment

- Python: 3.14.6
- PyTorch: 2.11.0
- Transformers: 5.24.0
- Device: CPU (MPS unavailable)

---

## 5. Experiment E001 — Synthetic Training Sanity Check

**Script:** `src/test_reward_model.py`

**Objective:** Verify that the reward head and Bradley–Terry loss can be optimized.

### Configuration

- 8 synthetic preference pairs
- Random 384-dimensional embeddings
- Adam optimizer
- Learning rate: 0.01
- 101 optimization steps
- Random seed: 42

### Results

| Step | Training loss |
|---|---:|
| 0 | 0.8138 |
| 20 | 0.0000 |
| 40 | 0.0000 |
| 60 | 0.0000 |
| 80 | 0.0000 |
| 100 | 0.0000 |

### Interpretation

The reward head successfully fitted the synthetic preference comparisons.

However, this experiment does not demonstrate generalization to real human preferences because the model repeatedly trained on the same eight artificial pairs.

Values displayed as 0.0000 are rounded, not necessarily exactly zero.

**Status:** Passed.

---

## 6. Experiment E002 — Real Preference Pair Forward Pass

**Script:** `src/test_real_pair.py`

**Objective:** Verify integration of MixReward, the frozen E5 encoder, reward head, and Bradley–Terry loss.

### Results

| Metric | Value |
|---|---:|
| Embedding shape | (2, 384) |
| Chosen reward | 0.024931 |
| Rejected reward | 0.026560 |
| Bradley–Terry loss | 0.693962 |

### Interpretation

The pipeline successfully processed one real English preference comparison.

The randomly initialized reward head assigned a slightly higher score to the rejected response than the chosen response.

The predicted preference probability was approximately 0.4996, producing a Bradley–Terry loss close to ln(2).

This is expected for an untrained reward head.

**Status:** Passed.

---

## 7. Experiment E003 — English-Only Pilot Baseline

**Script:** `src/train_baseline.py`

**Objective:** Verify that the reward head can train on real English human preference comparisons.

### Configuration

| Parameter | Value |
|---|---|
| Training examples | 100 |
| Validation examples | 50 |
| Sampling | First N records from existing splits |
| Encoder | Frozen multilingual-e5-small |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 20 |
| Random seed | 42 |
| Device | CPU |

### Results

| Epoch | Training loss | Validation accuracy |
|---|---:|---:|
| 5 | 0.6927 | 52% |
| 10 | 0.6916 | 54% |
| 15 | 0.6904 | 56% |
| 20 | 0.6893 | 56% |

### Interpretation

Training loss steadily decreased across the experiment.

Validation accuracy improved from 52% at epoch 5 to 56% at epoch 20.

However, validation was performed on only 50 examples, so these results do not establish reliable generalization.

The experiment demonstrates that the end-to-end training pipeline runs successfully on real preference data.

**Status:** Completed — preliminary pilot, not the final baseline.

---

## 8. Experiment E004 — Seeded Sampling Pilot

**Script:** `src/train_baseline.py`  
**Date:** November 21, 2026

**Objective:** Evaluate the English-only pilot using reproducible random sampling instead of selecting the first N records.

### Configuration

| Parameter | Value |
|---|---|
| Training examples | 100 |
| Validation examples | 50 |
| Sampling | Shuffle with seed 42, then select first N |
| Encoder | Frozen multilingual-e5-small |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 20 |
| Random seed | 42 |
| Device | CPU |

### Changes from E003

- Replaced first-N sampling with deterministic shuffling.
- Used the same model architecture and training hyperparameters.
- Invalidated and regenerated embedding caches because the selected examples changed.

### Results

| Epoch | Training loss | Validation accuracy |
|---|---:|---:|
| 5 | 0.6926 | 32% |
| 10 | 0.6915 | 32% |
| 15 | 0.6904 | 38% |
| 20 | 0.6893 | 38% |

### Comparison with E003

| Metric | E003 | E004 |
|---|---:|---:|
| Sampling | First N | Seeded shuffle |
| Training loss at epoch 20 | 0.6893 | 0.6893 |
| Validation accuracy at epoch 20 | 56% | 38% |

### Interpretation

Training loss decreased across the 20 epochs, confirming that the reward head continued to optimize successfully on the new sample.

However, validation accuracy reached only 38% (19 correct out of 50 comparisons), compared with 56% (28 correct out of 50) in E003.

Because both the training and validation samples changed, the difference cannot be attributed to the sampling method alone.

Furthermore, the small validation set makes these estimates sensitive to sampling variability.

The results do not establish whether seeded sampling improves or worsens model generalization.

**Conclusion:** The pipeline remains functional. Larger training and validation sets are required before drawing meaningful conclusions about reward-model performance.

**Status:** Completed — preliminary pilot, not the final baseline.

---

## 9. Embedding Cache Verification

**Script:** `src/train_baseline.py`

**Objective:** Avoid recomputing frozen E5 embeddings every time the training script runs.

### Implementation

- Embeddings generated using the frozen multilingual E5 encoder.
- Chosen and rejected embeddings saved as PyTorch tensors.
- Existing embeddings loaded from disk on subsequent runs.

### Cache Files

| File | Approximate size |
|---|---:|
| `data/processed/embeddings/en_train_100.pt` | 302 KB |
| `data/processed/embeddings/en_val_50.pt` | 152 KB |

### Verification

Terminal output confirmed:

```text
Loading cached training embeddings...
Loading cached validation embeddings...
```

The cached run reproduced the E003 training loss and validation accuracy.

The cache was subsequently invalidated and regenerated for E004 after changing the sampled examples.

### Limitations

Current cache filenames identify the data split and sample count, but not the dataset version, encoder version, random seed, or input formatting.

Future experiments should incorporate these configuration details into cache metadata or filenames to prevent accidental reuse of incompatible embeddings.

**Status:** Basic caching successfully implemented and verified.

---

## 10. Next Experiments

### Training Pipeline

- [x] Explore MixReward dataset.
- [x] Identify missing and duplicate examples.
- [x] Implement initial dataset preprocessing.
- [x] Create reproducible train/validation splits.
- [x] Verify E5 encoder.
- [x] Implement Bradley–Terry reward head and loss.
- [x] Verify training on synthetic comparisons.
- [x] Verify forward pass on a real preference pair.
- [x] Complete 100-example English pilot.
- [x] Implement basic embedding caching.
- [x] Implement seeded sampling.
- [x] Implement minibatch training. (code; see Sec. 13)
- [x] Implement configuration-aware embedding caching. (code; see Sec. 13)
- [ ] Train the full English-only baseline.
- [x] Save model checkpoints and experiment metadata. (code; see Sec. 13)

### Evaluation

- [ ] Evaluate the English-only baseline on all four language validation sets.
- [ ] Calculate language-specific baseline validation errors.
- [ ] Report mean and worst-language validation accuracy.
- [ ] Check cross-language overlap.
- [ ] Check for overlap with M-RewardBench.
- [ ] Audit malformed comparisons and input truncation rates.

### Multilingual Adaptation

- [x] Implement uniform multilingual allocation. (code; see Sec. 13)
- [x] Implement error-proportional targeted allocation. (code; see Sec. 13)
- [x] Implement English-budget control. (code; see Sec. 13)
- [ ] Run experiments with budgets of 100, 300, and 500 examples.
- [ ] Compare average and worst-language performance.
- [ ] Evaluate final models using M-RewardBench.
- [ ] Run additional seeds if computational resources permit.

---

## 11. Reproducibility Notes

All future experiments should record:

- Dataset name and version
- Number of training and validation examples
- Sampling strategy
- Random seed
- Model architecture and pretrained encoder version
- Learning rate and optimizer
- Batch size and epochs
- Embedding normalization and truncation settings
- Training loss and validation accuracy
- Model checkpoint path
- Code commit hash, when available

### Experimental Fairness

For multilingual adaptation comparisons:

1. All methods should initialize from the same English-only baseline checkpoint.
2. All methods should use the same total number of additional preference comparisons at each budget.
3. Validation sets should remain fixed across experiments.
4. Targeted allocation weights must be calculated using validation data, not M-RewardBench.
5. M-RewardBench should be reserved for final testing.
6. Model architecture, optimization settings, and preprocessing should remain consistent wherever possible.

### Important Limitations

The frozen E5 encoder cannot adapt its representations to language-specific preferences during reward-head training.

Our experiments therefore investigate how multilingual feedback affects a lightweight reward model trained over fixed multilingual embeddings.

Additionally, low-budget pilot results should not be interpreted as final evidence of cross-lingual generalization.

---

## 12. Final Project Goal

Compare an English-trained Bradley–Terry reward model against models adapted using uniform and targeted multilingual preference allocation.

Evaluate whether distributing limited multilingual feedback toward lower-performing languages improves:

1. Pairwise preference prediction accuracy.
2. Average accuracy across target languages.
3. Worst-language accuracy.

The primary research question is whether strategic multilingual preference allocation provides measurable benefits over uniform allocation and additional English-only training under the same data budget.

---

## 13. Experimental Pipeline (implemented December 3, 2026; not yet run on real data)

All settings live in `src/config.py`. The order of execution is in `run_all.sh`.
Code was verified end to end with `tests/test_pipeline_synthetic.py`, which uses synthetic data and a hashing encoder because Hugging Face was unreachable in the development sandbox.
**No real-data results exist yet.**

### E005 — Full English baseline (`src/train_full_baseline.py`)
- Before training, reserve 500 English comparisons from `en_train` by prompt group (seed 42) for the English control.
  Surplus rows from the last group are discarded, so no control prompt is seen in training.
  The indices are saved to `data/processed/splits/en_control_indices.json`.
- Train on the remaining `en_train` rows with minibatch Adam (lr 1e-3, batch 64, 20 epochs, no weight decay, seed 42).
  The final checkpoint is kept; there is no validation-based selection.
- Outputs: `outputs/checkpoints/baseline_en.pt` (+ `.json` metadata with parameter hash) and `outputs/results/baseline.json`.
  The results file holds per-language accuracy, BT loss, Wilson 95% CIs and truncation rates.
- Status: **pending run**.

### E006 — Adaptation grid (`src/adapt.py`)
- Strategies: uniform, targeted (Eq. 4), English control. Budgets: 100/300/500. Seeds: 0, 1, 2. That is 27 runs.
- Every run reloads `baseline_en.pt` and asserts its hash. It then fine-tunes on the B examples only (lr 1e-3, batch 16, 10 epochs, fresh Adam).
- Counts use largest-remainder rounding. Uniform is 34/33/33 at B=100, 100/100/100 at B=300 and 167/167/166 at B=500.
- Sampling is nested: one permutation per (seed, language), and each run takes a prefix of it.
- The sharpened variant (tau = 2, 4) is added automatically if the baseline spread is within the 95% half-width (`--sharpen auto`).
- Status: **pending run**.

### E007 — Final test (`src/evaluate_mrewardbench.py`)
- M-RewardBench FR/ES/DE and RewardBench (EN, `filtered` split). Dataset IDs need to be verified in `config.py`.
- Counts exact prompt overlap with all MixReward splits and reports accuracy with and without the overlapping prompts.
- Status: **pending run**.

### Report assets (`src/make_report_assets.py`)
- Writes `outputs/tables/{baseline,allocation,main_results,paired,mrb_results,macros}.tex` and `outputs/figures/*.pdf`.
- Paired bootstrap (2,000 resamples over validation pairs) for targeted vs uniform and each strategy vs the English control.

### Bug found in first real run (December 3, 2026): truncation produced tied pairs
- The first full run used right-truncation of the formatted text.
  When a prompt alone exceeded 512 tokens, the response was cut off entirely, so chosen and rejected embeddings were identical.
- Identical-pair rate under v1: en_train 9.4%, en_val 10.5%, fr_val 1.9%, es_val 2.2%, de_val 1.6%, benchmarks 0.4–0.8%.
- Ties count as errors, so English validation accuracy (59.4%) was depressed by up to 10.5 pp.
  All v1 results (baseline 59.4/65.3/62.4/57.7; B=300 targeted 91/98/111) are **superseded** and must not be reported.
- Fix (truncation policy v2, `config.TRUNCATION_POLICY`): the response gets priority, the prompt keeps at least 128 tokens and is cut from the left.
  The cache key includes the policy, so everything is re-encoded.
  Tie rate is now reported per language; `tests/test_pipeline_synthetic.py` and `tests/test_truncation.py` guard against regression.
- Status: **re-run pending**.
