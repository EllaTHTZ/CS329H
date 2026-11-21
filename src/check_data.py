
from datasets import load_dataset
from collections import Counter

dataset = load_dataset("SUSTech-NLP/MixReward", split="train")

languages = {"en", "fr", "es", "de"}
required = ["prompt", "chosen", "rejected"]

# Keep only our four languages.
filtered = dataset.filter(
    lambda row: row["language"] in languages
)

print("Selected examples:", len(filtered))

# Count missing or empty required fields.
for field in required:
    missing = sum(
        not isinstance(row[field], str)
        or not row[field].strip()
        for row in filtered
    )
    print(f"Missing {field}: {missing}")

# Detect identical chosen and rejected responses.
identical = sum(
    row["chosen"] == row["rejected"]
    for row in filtered
)
print("Identical response pairs:", identical)

# Detect duplicate preference comparisons.
seen = set()
duplicates = 0

for row in filtered:
    key = (
        row["language"],
        row["prompt"],
        row["chosen"],
        row["rejected"],
    )

    if key in seen:
        duplicates += 1
    else:
        seen.add(key)

print("Duplicate comparisons:", duplicates)

# Check language representation.
counts = Counter(filtered["language"])

print("\nLanguage counts:")
for language, count in sorted(counts.items()):
    print(language, count)

