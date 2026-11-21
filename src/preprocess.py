
from datasets import load_dataset, Dataset
from collections import Counter
from pathlib import Path

LANGUAGES = {"en", "fr", "es", "de"}

def clean_dataset(dataset):
    cleaned = []
    seen = set()

    for row in dataset:
        # Keep only the four languages we're studying
        if row["language"] not in LANGUAGES:
            continue

        # Remove examples with missing or empty text
        if any(
            not isinstance(row[field], str)
            or not row[field].strip()
            for field in ["prompt", "chosen", "rejected"]
        ):
            continue

        # Remove comparisons with identical responses
        if row["chosen"].strip() == row["rejected"].strip():
            continue

        # Remove exact duplicate comparisons
        key = (
            row["language"],
            row["prompt"].strip(),
            row["chosen"].strip(),
            row["rejected"].strip(),
        )

        if key in seen:
            continue

        seen.add(key)
        cleaned.append(row)

    return Dataset.from_list(cleaned)


def main():
    dataset = load_dataset(
        "SUSTech-NLP/MixReward",
        split="train"
    )

    cleaned = clean_dataset(dataset)

    print("Original examples:", len(dataset))
    print("Cleaned examples:", len(cleaned))

    counts = Counter(cleaned["language"])

    for language in sorted(LANGUAGES):
        print(f"{language}: {counts[language]}")

    # Save dataset locally
    output_dir = Path("data/processed/mixreward_clean")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    cleaned.save_to_disk(str(output_dir))
    print(f"\nSaved cleaned dataset to {output_dir}")


if __name__ == "__main__":
    main()
