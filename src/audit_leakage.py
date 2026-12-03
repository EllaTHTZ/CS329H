"""
Data leakage audit for CS329H.

Inspects all language splits in data/processed/splits/ for:
  1. Exact prompt overlap between train and val within each language.
  2. Exact duplicate preference comparisons across splits.
  3. Reversed preference comparisons (chosen/rejected swapped).
  4. Exact prompt overlap across languages (cross-language).
  5. Duplicate examples after whitespace normalization.

Runs entirely on locally saved splits — no network access required.

Run from the repository root:
    python src/audit_leakage.py
"""

import sys
from collections import defaultdict
from pathlib import Path

try:
    from datasets import load_from_disk
except ImportError:
    sys.exit("ERROR: `datasets` package is not installed.")


LANGUAGES = ["en", "fr", "es", "de"]
SPLITS_DIR = Path("data/processed/splits")


def _comparison_key(row, normalized=False):
    """Canonical key for one preference comparison."""
    if normalized:
        return (
            row["language"],
            " ".join(row["prompt"].split()),
            " ".join(row["chosen"].split()),
            " ".join(row["rejected"].split()),
        )
    return (
        row["language"],
        row["prompt"].strip(),
        row["chosen"].strip(),
        row["rejected"].strip(),
    )


def _reversed_key(row):
    """Key with chosen/rejected swapped (to detect reversed pairs)."""
    return (
        row["language"],
        row["prompt"].strip(),
        row["rejected"].strip(),
        row["chosen"].strip(),
    )


def load_splits():
    """Load all language splits from disk."""
    splits = {}
    missing = []
    for lang in LANGUAGES:
        for split in ("train", "val"):
            name = f"{lang}_{split}"
            path = SPLITS_DIR / name
            if not path.exists():
                missing.append(name)
            else:
                splits[name] = load_from_disk(str(path))
    return splits, missing


def check_within_language_prompt_overlap(splits):
    """
    Check 1: Exact prompt overlap between train and val within each language.

    create_splits.py asserts this passes; we re-verify independently.
    """
    print("\n--- CHECK 1: Within-language prompt overlap (train vs val) ---\n")
    confirmed_leakage = []
    all_pass = True

    for lang in LANGUAGES:
        train_name = f"{lang}_train"
        val_name = f"{lang}_val"
        if train_name not in splits or val_name not in splits:
            print(f"  [{lang}] SKIP — split not found on disk")
            continue

        train_prompts = {row["prompt"].strip() for row in splits[train_name]}
        val_prompts = {row["prompt"].strip() for row in splits[val_name]}
        overlap = train_prompts & val_prompts

        if overlap:
            all_pass = False
            representative = sorted(overlap)[:3]
            print(
                f"  [{lang}] CONFIRMED LEAKAGE: {len(overlap)} overlapping "
                f"prompt(s). First examples: {representative}"
            )
            confirmed_leakage.append(
                {"language": lang, "overlapping_prompts": len(overlap)}
            )
        else:
            print(
                f"  [{lang}] OK — no prompt overlap "
                f"(train={len(train_prompts)}, val={len(val_prompts)} unique prompts)"
            )

    if all_pass:
        print("\n  Result: No within-language prompt overlap detected.")
    return confirmed_leakage


def check_exact_duplicate_comparisons(splits):
    """
    Check 2: Exact duplicate preference comparisons across all splits.

    A comparison appearing in both en_train and en_val, or in en_train and
    fr_train, would be a data quality issue.
    """
    print("\n--- CHECK 2: Exact duplicate comparisons across all splits ---\n")

    key_to_splits = defaultdict(list)
    for split_name, ds in splits.items():
        for idx, row in enumerate(ds):
            key = _comparison_key(row)
            key_to_splits[key].append((split_name, idx))

    cross_split_dupes = {
        k: v for k, v in key_to_splits.items() if len(v) > 1
    }

    same_language_cross_set = []
    cross_language_dupe = []

    for key, locations in cross_split_dupes.items():
        split_names = [loc[0] for loc in locations]
        langs = {s.split("_")[0] for s in split_names}
        if len(langs) == 1:
            same_language_cross_set.append((key, locations))
        else:
            cross_language_dupe.append((key, locations))

    print(
        f"  Same-language cross-split exact duplicates: "
        f"{len(same_language_cross_set)}"
    )
    for key, locations in same_language_cross_set[:3]:
        ids = [f"{s}[{i}]" for s, i in locations]
        print(f"    prompt='{key[1][:60]}...'  found in: {ids}")

    print(
        f"  Cross-language exact duplicates: {len(cross_language_dupe)}"
    )
    for key, locations in cross_language_dupe[:3]:
        ids = [f"{s}[{i}]" for s, i in locations]
        print(f"    lang={key[0]} prompt='{key[1][:60]}...'  found in: {ids}")

    confirmed = same_language_cross_set
    return confirmed


def check_reversed_comparisons(splits):
    """
    Check 3: Reversed preference comparisons.

    A reversed pair is one where the same (prompt, chosen, rejected) triple
    appears elsewhere with chosen and rejected swapped. This indicates either
    an annotation inconsistency or a data quality issue.
    """
    print("\n--- CHECK 3: Reversed preference comparisons ---\n")

    forward_keys = {}
    for split_name, ds in splits.items():
        for idx, row in enumerate(ds):
            key = _comparison_key(row)
            forward_keys[key] = (split_name, idx)

    reversed_pairs = []
    for split_name, ds in splits.items():
        for idx, row in enumerate(ds):
            rev_key = _reversed_key(row)
            if rev_key in forward_keys:
                fwd_loc = forward_keys[rev_key]
                if fwd_loc != (split_name, idx):
                    reversed_pairs.append({
                        "forward": fwd_loc,
                        "reversed": (split_name, idx),
                        "prompt_prefix": row["prompt"].strip()[:60],
                    })

    # Deduplicate: each pair is reported twice (once per direction)
    unique_reversed = len(reversed_pairs) // 2

    print(f"  Reversed preference pairs found: {unique_reversed}")
    if reversed_pairs:
        print("  POTENTIAL LEAKAGE: reversed comparisons may confuse the model.")
        for item in reversed_pairs[:3]:
            print(
                f"    forward={item['forward']}  reversed={item['reversed']}  "
                f"prompt='{item['prompt_prefix']}...'"
            )
    else:
        print("  OK — no reversed preference comparisons detected.")

    return reversed_pairs[:unique_reversed]


def check_cross_language_prompt_overlap(splits):
    """
    Check 4: Exact prompt overlap across languages.

    Some cross-language overlap is expected if the same prompt was translated
    or used in multiple MixReward source datasets. This is not necessarily
    leakage but should be documented.
    """
    print("\n--- CHECK 4: Cross-language prompt overlap ---\n")

    lang_prompts = {}
    for lang in LANGUAGES:
        all_prompts = set()
        for split in ("train", "val"):
            name = f"{lang}_{split}"
            if name in splits:
                all_prompts.update(
                    row["prompt"].strip() for row in splits[name]
                )
        lang_prompts[lang] = all_prompts

    pairs = [
        (LANGUAGES[i], LANGUAGES[j])
        for i in range(len(LANGUAGES))
        for j in range(i + 1, len(LANGUAGES))
    ]

    any_overlap = False
    for lang_a, lang_b in pairs:
        overlap = lang_prompts[lang_a] & lang_prompts[lang_b]
        if overlap:
            any_overlap = True
            representative = sorted(overlap)[:2]
            print(
                f"  {lang_a} ∩ {lang_b}: {len(overlap)} shared prompt(s). "
                f"First example: '{representative[0][:70]}'"
            )
            print(
                f"    NOTE: Cross-language prompt sharing may be legitimate "
                f"(translated or multi-source prompts). Review before removal."
            )
        else:
            print(f"  {lang_a} ∩ {lang_b}: 0 shared prompts")

    if not any_overlap:
        print("  OK — no cross-language prompt overlap detected.")

    return any_overlap


def check_normalized_duplicates(splits):
    """
    Check 5: Duplicate examples after whitespace normalization.

    Collapses internal whitespace and rechecks for duplicates that may have
    survived the strip()-based deduplication in preprocess.py.
    """
    print("\n--- CHECK 5: Duplicates after whitespace normalization ---\n")

    norm_key_to_splits = defaultdict(list)
    for split_name, ds in splits.items():
        for idx, row in enumerate(ds):
            key = _comparison_key(row, normalized=True)
            norm_key_to_splits[key].append((split_name, idx))

    exact_key_set = set()
    for split_name, ds in splits.items():
        for idx, row in enumerate(ds):
            exact_key_set.add(_comparison_key(row))

    extra_dupes = {
        k: v
        for k, v in norm_key_to_splits.items()
        if len(v) > 1 and k not in exact_key_set
    }

    # Recalculate: normalized duplicates that are NOT already exact duplicates
    extra_count = sum(len(v) - 1 for v in extra_dupes.values())

    print(
        f"  Additional duplicates found only after whitespace normalization: "
        f"{extra_count}"
    )
    if extra_count:
        print("  POTENTIAL LEAKAGE: internal whitespace variation surviving dedup.")
        for key, locations in list(extra_dupes.items())[:3]:
            ids = [f"{s}[{i}]" for s, i in locations]
            print(f"    prompt='{key[1][:60]}'  locations: {ids}")
    else:
        print(
            "  OK — no additional duplicates found after whitespace normalization."
        )

    return extra_count


def check_mrewardbench():
    """Report whether M-RewardBench is available locally."""
    print("\n--- CHECK 6: M-RewardBench cross-dataset overlap ---\n")
    mrbench_path = Path("data/processed/m_reward_bench")
    if mrbench_path.exists():
        print(f"  Found M-RewardBench at {mrbench_path}. (Overlap check not yet implemented.)")
        return "found_unchecked"
    else:
        print(
            "  M-RewardBench is NOT available locally at data/processed/m_reward_bench/."
        )
        print(
            "  Cross-dataset overlap checking remains PENDING. "
            "Download M-RewardBench and re-run this script before final evaluation."
        )
        return "not_found"


def main():
    confirmed_leakage_items = []
    potential_leakage_items = []

    print("Loading splits from disk...")
    splits, missing = load_splits()

    if missing:
        print(f"\nWARNING: Missing splits: {missing}")
        print("Run src/create_splits.py to regenerate them.")

    if not splits:
        sys.exit("ERROR: No splits found. Cannot proceed.")

    print(f"Loaded {len(splits)} splits: {sorted(splits.keys())}")

    # Check 1
    within_overlap = check_within_language_prompt_overlap(splits)
    if within_overlap:
        confirmed_leakage_items.extend(
            [f"Within-language prompt overlap in {x['language']}" for x in within_overlap]
        )

    # Check 2
    exact_dupes = check_exact_duplicate_comparisons(splits)
    if exact_dupes:
        confirmed_leakage_items.append(
            f"{len(exact_dupes)} exact duplicate comparison(s) across splits"
        )

    # Check 3
    reversed_pairs = check_reversed_comparisons(splits)
    if reversed_pairs:
        potential_leakage_items.append(
            f"{len(reversed_pairs)} reversed preference pair(s)"
        )

    # Check 4
    cross_lang = check_cross_language_prompt_overlap(splits)
    if cross_lang:
        potential_leakage_items.append(
            "Cross-language prompt overlap (may be legitimate — review required)"
        )

    # Check 5
    norm_dupes = check_normalized_duplicates(splits)
    if norm_dupes:
        potential_leakage_items.append(
            f"{norm_dupes} additional duplicate(s) found after whitespace normalization"
        )

    # Check 6
    mrbench_status = check_mrewardbench()

    # Summary
    print("\n" + "=" * 60)
    print("LEAKAGE AUDIT SUMMARY")
    print("=" * 60)

    if confirmed_leakage_items:
        print("\nCONFIRMED LEAKAGE:")
        for item in confirmed_leakage_items:
            print(f"  - {item}")
    else:
        print("\nCONFIRMED LEAKAGE: None detected.")

    if potential_leakage_items:
        print("\nPOTENTIAL LEAKAGE (requires review):")
        for item in potential_leakage_items:
            print(f"  - {item}")
    else:
        print("\nPOTENTIAL LEAKAGE: None detected.")

    print(f"\nCROSS-DATASET OVERLAP (M-RewardBench): {mrbench_status}")

    all_clear = not confirmed_leakage_items and not potential_leakage_items
    print()
    if all_clear:
        print("RESULT: PASS — No leakage or data quality issues detected in local splits.")
    elif not confirmed_leakage_items:
        print("RESULT: PASS with WARNINGS — No confirmed leakage; review potential issues above.")
    else:
        print("RESULT: FAIL — Confirmed leakage found. Do not proceed without remediation.")
    print("=" * 60)

    return 0 if not confirmed_leakage_items else 1


if __name__ == "__main__":
    sys.exit(main())
