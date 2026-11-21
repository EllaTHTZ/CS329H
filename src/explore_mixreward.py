
from datasets import load_dataset
from collections import Counter

# 1. Load the dataset from Hugging Face
dataset = load_dataset("SUSTech-NLP/MixReward", split="train")

# 2. Inspect its structure
print("Total examples:", len(dataset))
print("Columns:", dataset.column_names)

# 3. Inspect one preference comparison
example = dataset[0]

print("\n--- FIRST EXAMPLE ---")
for key, value in example.items():
    print(f"{key}: {str(value)[:200]}")

# 4. Count examples by language
language_counts = Counter(dataset["language"])

print("\n--- TARGET LANGUAGES ---")
for lang in ["en", "fr", "es", "de"]:
    print(f"{lang}: {language_counts[lang]} examples")

# 5. Count examples by domain
domain_counts = Counter(dataset["domain"])

print("\n--- DOMAINS ---")
for domain, count in domain_counts.items():
    print(f"{domain}: {count} examples")

