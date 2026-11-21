
import torch
from reward_model import RewardHead, bradley_terry_loss

torch.manual_seed(42)

model = RewardHead(embedding_dim=384)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Synthetic embeddings to verify the learning mechanism
chosen = torch.randn(8, 384)
rejected = torch.randn(8, 384)

print("Initial loss:")

for step in range(101):
    chosen_rewards = model(chosen)
    rejected_rewards = model(rejected)

    loss = bradley_terry_loss(
        chosen_rewards,
        rejected_rewards
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 20 == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")
