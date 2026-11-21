
from datasets import load_from_disk
from collections import Counter, defaultdict
from pathlib import Path
import random

SEED = 42
VALIDATION_FRACTION = 0.2
LANGUAGES = ["en", "fr", "es", "de"]

def main():
    dataset = load_from_disk("data/processed/mixreward_clean")
    rng = random.Random(SEED)

    # Group rows by language and prompt so the same
    # prompt stays in one split.
    groups = defaultdict(list)

    for index, row in enumerate(dataset):
        key = (row["language"], row["prompt"].strip())
        groups[key].append(index)

    output_dir = Path("data/processed/splits")
    output_dir.mkdir(parents=True, exist_ok=True)

    for language in LANGUAGES:
        language_groups = [
            indices
            for (lang, _), indices in groups.items()
            if lang == language
        ]

        rng.shuffle(language_groups)

        # Split by prompt groups rather than individual rows.
        n_val = max(
            1, int(len(language_groups) * VALIDATION_FRACTION)
        )

        val_groups = language_groups[:n_val]
        train_groups = language_groups[n_val:]

        train_indices = [
            index for group in train_groups for index in group
        ]
        val_indices = [
            index for group in val_groups for index in group
        ]

        train = dataset.select(train_indices)
        val = dataset.select(val_indices)

        # For target languages, "train" is our adaptation pool.
        train.save_to_disk(str(output_dir / f"{language}_train"))
        val.save_to_disk(str(output_dir / f"{language}_val"))

        print(
            f"{language}: train/adaptation={len(train)}, "
            f"validation={len(val)}"
        )

        # Verify prompt-level separation.
        train_prompts = {row["prompt"].strip() for row in train}
        val_prompts = {row["prompt"].strip() for row in val}

        assert train_prompts.isdisjoint(val_prompts)

    print("\nAll splits saved successfully!")


if __name__ == "__main__":
    main()
