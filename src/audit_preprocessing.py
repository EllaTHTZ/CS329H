"""
Preprocessing audit for CS329H.

Reproduces the exact cleaning logic from src/preprocess.py and compares the
result against the saved data/processed/mixreward_clean dataset.

Run from the repository root:
    python src/audit_preprocessing.py

Network access is required to download the raw MixReward dataset from
Hugging Face on the first run. If the dataset is already cached by the
`datasets` library, no additional download is needed.
"""

import sys
from collections import Counter
from pathlib import Path

try:
    from datasets import load_dataset, load_from_disk
except ImportError:
    sys.exit("ERROR: `datasets` package is not installed.")


LANGUAGES = {"en", "fr", "es", "de"}
CLEANED_PATH = Path("data/processed/mixreward_clean")

REQUIRED_FIELDS = ["prompt", "chosen", "rejected"]


def _is_missing(row, field):
    return not isinstance(row[field], str) or not row[field].strip()


def audit_cleaning(dataset):
    """
    Reproduce the exact pipeline from src/preprocess.py and collect
    per-step exclusion counts.

    Each excluded record is assigned one exclusive reason following the
    order in the pipeline:
      1. wrong_language
      2. missing_text
      3. identical_responses
      4. duplicate_comparison

    Returns (cleaned_rows, stats_dict).
    """
    stats = {
        "original_total": len(dataset),
        "four_language_subset": 0,
        "excluded_wrong_language": 0,
        "excluded_missing_text": 0,
        "excluded_identical_responses": 0,
        "excluded_duplicate_comparison": 0,
        "retained_per_language": Counter(),
    }

    seen = set()
    cleaned = []

    for row in dataset:
        if row["language"] not in LANGUAGES:
            stats["excluded_wrong_language"] += 1
            continue

        stats["four_language_subset"] += 1

        if any(_is_missing(row, f) for f in REQUIRED_FIELDS):
            stats["excluded_missing_text"] += 1
            continue

        if row["chosen"].strip() == row["rejected"].strip():
            stats["excluded_identical_responses"] += 1
            continue

        key = (
            row["language"],
            row["prompt"].strip(),
            row["chosen"].strip(),
            row["rejected"].strip(),
        )

        if key in seen:
            stats["excluded_duplicate_comparison"] += 1
            continue

        seen.add(key)
        cleaned.append(row)
        stats["retained_per_language"][row["language"]] += 1

    stats["total_excluded_from_subset"] = (
        stats["excluded_missing_text"]
        + stats["excluded_identical_responses"]
        + stats["excluded_duplicate_comparison"]
    )
    stats["final_cleaned_count"] = len(cleaned)

    return cleaned, stats


def compare_with_saved(cleaned_rows, saved_dataset):
    """
    Compare the reproduced cleaned list with the saved dataset.

    Returns (length_match, content_match, mismatches).
    """
    length_match = len(cleaned_rows) == len(saved_dataset)
    mismatches = []

    n = min(len(cleaned_rows), len(saved_dataset))
    for i in range(n):
        reproduced = cleaned_rows[i]
        saved = saved_dataset[i]
        for field in REQUIRED_FIELDS + ["language"]:
            if reproduced[field] != saved[field]:
                mismatches.append({
                    "index": i,
                    "field": field,
                    "reproduced": str(reproduced[field])[:80],
                    "saved": str(saved[field])[:80],
                })
                if len(mismatches) >= 5:
                    break
        if len(mismatches) >= 5:
            break

    content_match = length_match and len(mismatches) == 0
    return length_match, content_match, mismatches


def print_stats(stats):
    print("\n=== PREPROCESSING AUDIT STATISTICS ===\n")
    print(f"  Original MixReward total:        {stats['original_total']:>7,}")
    print(f"  Four-language subset:            {stats['four_language_subset']:>7,}")
    print()
    print("  Exclusion breakdown (from four-language subset):")
    print(f"    Missing or empty text fields:  {stats['excluded_missing_text']:>7,}")
    print(f"    Identical chosen/rejected:     {stats['excluded_identical_responses']:>7,}")
    print(f"    Duplicate comparisons:         {stats['excluded_duplicate_comparison']:>7,}")
    print(f"    Total excluded:                {stats['total_excluded_from_subset']:>7,}")
    print()
    print(f"  Final cleaned count:             {stats['final_cleaned_count']:>7,}")
    print()
    print("  Per-language retained counts:")
    for lang in sorted(LANGUAGES):
        print(f"    {lang}: {stats['retained_per_language'].get(lang, 0):>7,}")


def main():
    failures = []

    # --- Step 1: Load raw dataset ---
    print("Loading raw MixReward dataset from Hugging Face...")
    print("(This may take a moment if the dataset is not yet cached locally.)")
    try:
        raw = load_dataset("SUSTech-NLP/MixReward", split="train")
    except Exception as exc:
        sys.exit(f"ERROR: Could not load raw dataset: {exc}")

    # --- Step 2: Run audit cleaning ---
    print(f"Raw dataset loaded: {len(raw):,} examples.")
    print("Reproducing cleaning pipeline from src/preprocess.py...")
    cleaned_rows, stats = audit_cleaning(raw)
    print_stats(stats)

    # --- Step 3: Cross-check counts against EXPERIMENT_LOG values ---
    print("\n=== CROSS-CHECK AGAINST EXPERIMENT LOG ===\n")

    LOG_FOUR_LANG = 32_545
    LOG_CLEANED = 32_489
    LOG_EXCLUDED = 56
    LOG_PER_LANG = {"en": 20_936, "fr": 4_537, "es": 4_163, "de": 2_853}

    def check(label, actual, expected):
        status = "OK" if actual == expected else "MISMATCH"
        print(f"  [{status}] {label}: got {actual:,}, expected {expected:,}")
        if status == "MISMATCH":
            failures.append(f"{label}: got {actual}, expected {expected}")

    check("Four-language subset", stats["four_language_subset"], LOG_FOUR_LANG)
    check("Final cleaned count", stats["final_cleaned_count"], LOG_CLEANED)
    check("Total excluded from subset", stats["total_excluded_from_subset"], LOG_EXCLUDED)
    for lang in sorted(LANGUAGES):
        check(
            f"Retained ({lang})",
            stats["retained_per_language"].get(lang, 0),
            LOG_PER_LANG[lang],
        )

    # Note: check_data.py used unstripped equality for the identity check,
    # so its reported "29 identical" may differ from the .strip()-based count
    # in preprocess.py. We report both below.
    unstripped_identical = sum(
        1 for row in raw
        if row["language"] in LANGUAGES
        and isinstance(row["chosen"], str)
        and isinstance(row["rejected"], str)
        and row["chosen"] == row["rejected"]
    )
    print(
        f"\n  NOTE: Identical responses (unstripped, as in check_data.py): "
        f"{unstripped_identical}"
    )
    print(
        f"        Identical responses (stripped,   as in preprocess.py):  "
        f"{stats['excluded_identical_responses']}"
    )
    if unstripped_identical != stats["excluded_identical_responses"]:
        print(
            "        These differ — the EXPERIMENT_LOG note about unreconciled "
            "counts is confirmed."
        )

    # --- Step 4: Load saved cleaned dataset and compare ---
    print(f"\n=== COMPARISON WITH SAVED DATASET ({CLEANED_PATH}) ===\n")

    if not CLEANED_PATH.exists():
        print(f"  SKIP: {CLEANED_PATH} not found on disk.")
        failures.append(f"Saved dataset not found at {CLEANED_PATH}")
    else:
        saved = load_from_disk(str(CLEANED_PATH))
        print(f"  Reproduced: {len(cleaned_rows):,} rows")
        print(f"  Saved:      {len(saved):,} rows")

        length_match, content_match, mismatches = compare_with_saved(
            cleaned_rows, saved
        )

        if length_match:
            print("  [OK] Dataset lengths match.")
        else:
            print(
                f"  [MISMATCH] Dataset lengths differ: "
                f"reproduced={len(cleaned_rows)}, saved={len(saved)}"
            )
            failures.append("Dataset length mismatch between reproduced and saved")

        if content_match:
            print("  [OK] Record content matches (all checked fields agree).")
        elif length_match:
            print(
                f"  [MISMATCH] {len(mismatches)} content mismatch(es) found "
                f"(first {len(mismatches)} shown):"
            )
            for m in mismatches:
                print(
                    f"    index={m['index']} field={m['field']} "
                    f"reproduced='{m['reproduced']}' saved='{m['saved']}'"
                )
            failures.append("Record content mismatch between reproduced and saved")
        else:
            print("  Content comparison skipped (lengths differ).")

    # --- Final summary ---
    print("\n" + "=" * 50)
    if not failures:
        print("RESULT: PASS")
        print(
            "  Reproduced cleaning pipeline matches saved dataset "
            "and experiment log counts."
        )
    else:
        print("RESULT: FAIL")
        for f in failures:
            print(f"  - {f}")
    print("=" * 50)

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
