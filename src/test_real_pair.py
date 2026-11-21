
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModel

from reward_model import RewardHead, bradley_terry_loss

MODEL_NAME = "intfloat/multilingual-e5-small"

# 1. Load one real English preference comparison
dataset = load_from_disk("data/processed/splits/en_train")
example = dataset[0]

print("Prompt:", example["prompt"][:150])
print("Chosen:", example["chosen"][:150])
print("Rejected:", example["rejected"][:150])

# 2. Load our pretrained encoder
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoder = AutoModel.from_pretrained(MODEL_NAME)

encoder.eval()

# Freeze its parameters
for parameter in encoder.parameters():
    parameter.requires_grad = False

# 3. Format the two prompt-response combinations
texts = [
    f"query: Prompt: {example['prompt']} Response: {example['chosen']}",
    f"query: Prompt: {example['prompt']} Response: {example['rejected']}",
]

# 4. Tokenize
tokens = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

# 5. Generate embeddings
with torch.no_grad():
    outputs = encoder(**tokens)

    mask = tokens["attention_mask"].unsqueeze(-1)
    embeddings = outputs.last_hidden_state

    pooled = (
        (embeddings * mask).sum(dim=1)
        / mask.sum(dim=1)
    )

    pooled = F.normalize(pooled, p=2, dim=1)

# 6. Initialize our reward head
torch.manual_seed(42)
head = RewardHead(embedding_dim=384)

# 7. Calculate rewards
rewards = head(pooled)

chosen_reward = rewards[0]
rejected_reward = rewards[1]

# 8. Calculate Bradley-Terry loss
loss = bradley_terry_loss(
    chosen_reward.unsqueeze(0),
    rejected_reward.unsqueeze(0)
)

print("\n--- MODEL OUTPUT ---")
print("Embedding shape:", pooled.shape)
print("Chosen reward:", chosen_reward.item())
print("Rejected reward:", rejected_reward.item())
print("Bradley-Terry loss:", loss.item())
