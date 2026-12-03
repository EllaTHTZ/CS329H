#!/usr/bin/env bash
# Quickstart for CS329H — Preference Learning Beyond English
#
# Runs the full implemented pipeline end-to-end:
#   1. Create and activate a virtual environment
#   2. Install dependencies
#   3. Clean the raw MixReward dataset  (requires network access on first run)
#   4. Create train/validation splits
#   5. Run the English pilot experiment
#
# Run from the repository root:
#   bash quickstart.sh
#
# Prerequisites:
#   - Python 3.11, 3.12, or 3.14 on PATH
#   - Internet access to download MixReward and the multilingual E5 encoder
#     (~117 MB) on first run. Both are cached locally after the first download.
#
# Expected total runtime (CPU, first run): ~5–10 minutes for downloads,
# ~2–3 minutes for preprocessing, ~1–2 minutes for the pilot.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

echo "=== CS329H Quickstart ==="
echo "Working directory: $REPO_ROOT"
echo

# ── Step 1: Virtual environment ──────────────────────────────────────────────
if [ ! -d ".venv" ]; then
    echo "[1/5] Creating virtual environment..."
    python -m venv .venv
else
    echo "[1/5] Virtual environment already exists, skipping creation."
fi

# shellcheck source=/dev/null
source .venv/bin/activate
echo "      Python: $(python --version)"
echo

# ── Step 2: Dependencies ─────────────────────────────────────────────────────
echo "[2/5] Installing dependencies from requirements.txt..."
pip install --quiet -r requirements.txt
echo "      Done."
echo

# ── Step 3: Preprocessing ────────────────────────────────────────────────────
if [ -d "data/processed/mixreward_clean" ]; then
    echo "[3/5] Cleaned dataset already exists at data/processed/mixreward_clean — skipping."
    echo "      Delete it and re-run to regenerate from scratch."
else
    echo "[3/5] Running preprocessing (downloads MixReward on first run)..."
    python src/preprocess.py
fi
echo

# ── Step 4: Splits ───────────────────────────────────────────────────────────
if [ -d "data/processed/splits/en_train" ] && \
   [ -d "data/processed/splits/en_val" ] && \
   [ -d "data/processed/splits/fr_train" ] && \
   [ -d "data/processed/splits/de_train" ] && \
   [ -d "data/processed/splits/es_train" ]; then
    echo "[4/5] Splits already exist at data/processed/splits/ — skipping."
    echo "      Delete the splits directory and re-run to regenerate."
else
    echo "[4/5] Creating train/validation splits (seed=42, 80/20 prompt-grouped)..."
    python src/create_splits.py
fi
echo

# ── Step 5: English pilot ────────────────────────────────────────────────────
echo "[5/5] Running English pilot (100 training examples, 20 epochs)..."
echo "      Embedding caches will be created in data/processed/embeddings/ on first run."
echo "      (multilingual-e5-small will be downloaded if not already cached, ~117 MB)"
echo
python src/train_baseline.py
echo

echo "=== Quickstart complete ==="
echo
echo "To run the data audits:"
echo "  python src/audit_preprocessing.py   # requires network access"
echo "  python src/audit_leakage.py         # local only"
echo
echo "See EXPERIMENT_LOG.md for full experiment details."
echo "See README.md for limitations and pending work."
