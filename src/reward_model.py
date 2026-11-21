
import torch
import torch.nn as nn
import torch.nn.functional as F


class RewardHead(nn.Module):
    def __init__(self, embedding_dim=384):
        super().__init__()

        # Map a 384-dimensional embedding to one reward
        self.linear = nn.Linear(embedding_dim, 1)

    def forward(self, embeddings):
        rewards = self.linear(embeddings)

        # Convert shape [batch_size, 1] to [batch_size]
        return rewards.squeeze(-1)


def bradley_terry_loss(chosen_rewards, rejected_rewards):
    # Difference between preferred and rejected rewards
    differences = chosen_rewards - rejected_rewards

    # Negative log-likelihood under Bradley-Terry
    return -F.logsigmoid(differences).mean()
