"""Experiment E005: full English-only baseline.

1. Reserve CONTROL_SIZE unseen English examples (prompt-grouped) for the
   English-budget control. This happens BEFORE training and is saved to disk.
2. Train the linear reward head with minibatch Adam on the remaining English
   training pool (frozen E5 embeddings, fixed epochs, no validation-based selection).
3. Evaluate on all four MixReward validation sets and save checkpoint + metrics.

Run from the repository root:  python src/train_full_baseline.py
"""

import json
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch

import config
from data import load_split, load_val_embeddings, reserve_english_control
from embeddings import encode_split
from reward_model import RewardHead
from training import evaluate, save_checkpoint, strip_correct, train_head


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main():
    en_train = load_split("en", "train")
    reservation = reserve_english_control(en_train)
    train_idx = torch.tensor(reservation["train_indices"])
    print(f"en_train rows: {len(en_train)} | baseline training: {len(train_idx)} | "
          f"control pool: {len(reservation['control_indices'])} | "
          f"discarded (shared prompt with control): {len(reservation['discarded_indices'])}")

    en_emb = encode_split(en_train, "en_train")
    val = load_val_embeddings()

    chosen, rejected = en_emb["chosen"][train_idx], en_emb["rejected"][train_idx]

    torch.manual_seed(config.SEED)
    head = RewardHead(embedding_dim=config.EMBEDDING_DIM)

    def en_val_metrics():
        m = evaluate(head, val["en"]["chosen"], val["en"]["rejected"])
        return {"en_val_accuracy": m["accuracy"], "en_val_loss": m["loss"]}

    history = train_head(head, chosen, rejected, seed=config.SEED,
                         eval_fn=en_val_metrics, **config.BASELINE_TRAIN)
    for h in history:
        if h["epoch"] % 5 == 0 or h["epoch"] == 1:
            print(f"Epoch {h['epoch']:>2}: train_loss={h['train_loss']:.4f} "
                  f"en_val_loss={h['en_val_loss']:.4f} en_val_acc={h['en_val_accuracy']:.3f}")

    per_language = {}
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    correct = {}
    for lang in config.LANGUAGES:
        m = evaluate(head, val[lang]["chosen"], val[lang]["rejected"])
        correct[lang] = m["correct"]
        per_language[lang] = strip_correct(m)
    np.savez(config.PREDICTIONS_DIR / "baseline.npz", **correct)

    targets = [per_language[l]["accuracy"] for l in config.TARGET_LANGUAGES]
    summary = {
        "target_mean_accuracy": float(np.mean(targets)),
        "target_worst_accuracy": float(np.min(targets)),
        "target_worst_language": config.TARGET_LANGUAGES[int(np.argmin(targets))],
    }

    metadata = {
        "experiment": "E005_full_english_baseline",
        "created": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "encoder": en_emb["meta"].get("settings"),
        "train_settings": config.BASELINE_TRAIN,
        "seed": config.SEED,
        "n_train": len(train_idx),
        "n_control_reserved": len(reservation["control_indices"]),
        "n_discarded": len(reservation["discarded_indices"]),
        "encoding_stats": {
            "en_train": en_emb["meta"],
            **{f"{l}_val": val[l]["meta"] for l in config.LANGUAGES},
        },
    }
    metadata = save_checkpoint(head, config.BASELINE_CHECKPOINT, metadata)

    results = {**metadata, "validation": per_language, "summary": summary, "history": history}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.BASELINE_RESULTS.write_text(json.dumps(results, indent=2))

    print("\nBaseline validation accuracy (MixReward):")
    for lang in config.LANGUAGES:
        m = per_language[lang]
        print(f"  {lang}: {m['accuracy']:.4f}  (n={m['n']}, 95% CI "
              f"[{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}], ties {m['tie_rate']:.1%})")
    print(f"  target mean={summary['target_mean_accuracy']:.4f} "
          f"worst={summary['target_worst_accuracy']:.4f} ({summary['target_worst_language']})")
    print(f"\nCheckpoint: {config.BASELINE_CHECKPOINT}  (hash {metadata['state_hash']})")


if __name__ == "__main__":
    main()
