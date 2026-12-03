"""Minibatch Bradley-Terry training, evaluation and checkpoint I/O."""

import hashlib
import json
import math

import torch
import torch.nn.functional as F

import config
from reward_model import RewardHead, bradley_terry_loss


def train_head(head, chosen, rejected, lr, batch_size, epochs, weight_decay=0.0,
               seed=0, eval_fn=None):
    """Minibatch Adam on -log sigma(r+ - r-). A fresh optimiser is created on every call."""
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    n = len(chosen)
    history = []
    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(n, generator=generator)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss = bradley_terry_loss(head(chosen[idx]), head(rejected[idx]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        record = {"epoch": epoch + 1, "train_loss": total / n}
        if eval_fn is not None:
            record.update(eval_fn())
        history.append(record)
    return history


@torch.no_grad()
def predict(head, chosen, rejected):
    head.eval()
    return head(chosen) - head(rejected)


@torch.no_grad()
def evaluate(head, chosen, rejected):
    """Pairwise accuracy (ties count as wrong), tie rate, mean BT loss, Wilson 95% CI, per-example correctness."""
    diff = predict(head, chosen, rejected)
    correct = diff > 0
    n = len(correct)
    acc = correct.float().mean().item()
    return {
        "accuracy": acc,
        "loss": (-F.logsigmoid(diff)).mean().item(),
        "n": n,
        "ci95": wilson_interval(int(correct.sum()), n),
        "tie_rate": (diff == 0).float().mean().item(),
        "correct": correct.numpy(),
    }


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [centre - half, centre + half]


def strip_correct(metrics):
    return {k: v for k, v in metrics.items() if k != "correct"}


def state_hash(head):
    h = hashlib.sha256()
    for k, v in sorted(head.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def save_checkpoint(head, path, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), path)
    metadata = dict(metadata, state_hash=state_hash(head))
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return metadata


def load_checkpoint(path):
    head = RewardHead(embedding_dim=config.EMBEDDING_DIM)
    head.load_state_dict(torch.load(path, weights_only=True))
    return head
