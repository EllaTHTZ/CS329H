
import torch
import torch.nn.functional as F
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModel
from reward_model import RewardHead, bradley_terry_loss

MODEL_NAME = "intfloat/multilingual-e5-small"
DEVICE = "cpu"

torch.manual_seed(42)

# Start with a small experiment
TRAIN_SIZE = 100
VAL_SIZE = 50
BATCH_SIZE = 8
EPOCHS = 20

# Load training and validation datasets
train_data = load_from_disk(
    "data/processed/splits/en_train"
).shuffle(seed=42).select(range(TRAIN_SIZE))

val_data = load_from_disk(
    "data/processed/splits/en_val"
).shuffle(seed=42).select(range(VAL_SIZE))


# Load frozen encoder
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoder = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
encoder.eval()

for parameter in encoder.parameters():
    parameter.requires_grad = False


def encode_pairs(dataset):
    """Encode preferred and rejected responses once."""

    chosen_embeddings = []
    rejected_embeddings = []

    for start in range(0, len(dataset), BATCH_SIZE):
        batch = dataset.select(
            range(start, min(start + BATCH_SIZE, len(dataset)))
        )

        chosen_texts = [
            f"query: Prompt: {row['prompt']} Response: {row['chosen']}"
            for row in batch
        ]

        rejected_texts = [
            f"query: Prompt: {row['prompt']} Response: {row['rejected']}"
            for row in batch
        ]

        texts = chosen_texts + rejected_texts

        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = encoder(**tokens)

            mask = tokens["attention_mask"].unsqueeze(-1)

            pooled = (
                (outputs.last_hidden_state * mask).sum(dim=1)
                / mask.sum(dim=1)
            )

            pooled = F.normalize(pooled, p=2, dim=1)

        n = len(chosen_texts)

        chosen_embeddings.append(pooled[:n])
        rejected_embeddings.append(pooled[n:])

    return (
        torch.cat(chosen_embeddings),
        torch.cat(rejected_embeddings)
    )

CACHE_DIR = Path("data/processed/embeddings")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

train_cache = CACHE_DIR / "en_train_100.pt"
val_cache = CACHE_DIR / "en_val_50.pt"

if train_cache.exists():
    print("Loading cached training embeddings...")
    cached = torch.load(train_cache, weights_only=True)
    train_chosen = cached["chosen"]
    train_rejected = cached["rejected"]
else:
    print("Encoding training examples...")
    train_chosen, train_rejected = encode_pairs(train_data)

    torch.save(
        {"chosen": train_chosen, "rejected": train_rejected},
        train_cache
    )

if val_cache.exists():
    print("Loading cached validation embeddings...")
    cached = torch.load(val_cache, weights_only=True)
    val_chosen = cached["chosen"]
    val_rejected = cached["rejected"]
else:
    print("Encoding validation examples...")
    val_chosen, val_rejected = encode_pairs(val_data)

    torch.save(
        {"chosen": val_chosen, "rejected": val_rejected},
        val_cache
    )

# Trainable reward head
head = RewardHead(embedding_dim=384)
optimizer = torch.optim.Adam(head.parameters(), lr=0.001)


def evaluate():
    head.eval()

    with torch.no_grad():
        chosen_rewards = head(val_chosen)
        rejected_rewards = head(val_rejected)

        accuracy = (
            chosen_rewards > rejected_rewards
        ).float().mean().item()

    return accuracy


# Train using real preference comparisons
for epoch in range(EPOCHS):
    head.train()

    chosen_rewards = head(train_chosen)
    rejected_rewards = head(train_rejected)

    loss = bradley_terry_loss(
        chosen_rewards,
        rejected_rewards
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        val_accuracy = evaluate()

        print(
            f"Epoch {epoch + 1}: "
            f"loss={loss.item():.4f}, "
            f"val_accuracy={val_accuracy:.3f}"
        )
