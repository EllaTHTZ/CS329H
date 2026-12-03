"""Single source of truth for every experiment setting.

All scripts import from here so that the baseline, the three adaptation
strategies and the final evaluation use identical architecture, encoder,
preprocessing and optimisation settings.

Paths can be redirected with environment variables (used by the test suite):
    RM_DATA_DIR      default: data/processed
    RM_OUTPUT_DIR    default: outputs
    RM_FAKE_ENCODER  "1" swaps E5 for a deterministic hashing encoder (tests only)
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
DATA_DIR = Path(os.environ.get("RM_DATA_DIR", "data/processed"))
SPLITS_DIR = DATA_DIR / "splits"
EMBED_DIR = DATA_DIR / "embeddings"

OUTPUT_DIR = Path(os.environ.get("RM_OUTPUT_DIR", "outputs"))
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

BASELINE_CHECKPOINT = CHECKPOINT_DIR / "baseline_en.pt"
BASELINE_RESULTS = RESULTS_DIR / "baseline.json"
CONTROL_INDICES = SPLITS_DIR / "en_control_indices.json"
ADAPT_RESULTS = RESULTS_DIR / "adaptation_results.json"
MRB_RESULTS = RESULTS_DIR / "mrewardbench_results.json"

# ---------------------------------------------------------------- languages
LANGUAGES = ["en", "fr", "es", "de"]
TARGET_LANGUAGES = ["fr", "es", "de"]
LANGUAGE_NAMES = {"en": "English", "fr": "French", "es": "Spanish", "de": "German"}

# ---------------------------------------------------------------- encoder
FAKE_ENCODER = os.environ.get("RM_FAKE_ENCODER", "0") == "1"
MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
MAX_LENGTH = 512
INPUT_TEMPLATE = "query: Prompt: {prompt} Response: {response}"
POOLING = "attention_mask_mean"
NORMALIZE = True
ENCODE_BATCH_SIZE = 32
# Truncation policy (v2). v1 cut the end of the formatted text, so long prompts
# pushed the response out entirely and chosen/rejected embeddings became identical
# (10.5% of en_val pairs). v2 keeps the response: when prompt + response exceed
# the limit, the response keeps as much as possible while the prompt keeps at
# least PROMPT_MIN_TOKENS; the prompt is cut from the LEFT (its final tokens,
# usually the actual question, are kept) and the response from the right.
TRUNCATION_POLICY = "prompt_left_response_priority_v2"
PROMPT_MIN_TOKENS = 128
TOKEN_MARGIN = 8            # slack for re-tokenisation drift after decoding

# ---------------------------------------------------------------- data protocol
SEED = 42                   # splits, control reservation, baseline init
CONTROL_SIZE = 500          # unseen English examples held out for the control
BUDGETS = [100, 300, 500]
ADAPT_SEEDS = [0, 1, 2]     # sampling/order seeds for adaptation runs
SHARPEN_TAUS = [2.0, 4.0]   # exploratory targeted variant (proposal Sec. 3.3)

# ---------------------------------------------------------------- optimisation
# Baseline: minibatch Adam on the full English pool (minus the control pool).
# Fixed epoch count, final checkpoint kept: no model selection on validation data.
BASELINE_TRAIN = dict(lr=1e-3, batch_size=64, epochs=20, weight_decay=0.0)

# Adaptation: identical for uniform / targeted / English control at every budget.
ADAPT_TRAIN = dict(lr=1e-3, batch_size=16, epochs=10, weight_decay=0.0)

# ---------------------------------------------------------------- M-RewardBench
# Verify these IDs on the Hugging Face hub before the final run.
MRB_DATASET = "CohereLabsCommunity/multilingual-reward-bench"
MRB_CONFIGS = {"fr": "fra_Latn", "es": "spa_Latn", "de": "deu_Latn"}
MRB_SPLIT = "test"
# M-RewardBench has no English subset; English uses the original RewardBench.
EN_BENCH_DATASET = "allenai/reward-bench"
EN_BENCH_SPLIT = "filtered"
