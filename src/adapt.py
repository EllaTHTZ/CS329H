"""Experiment E006: multilingual adaptation from the shared English baseline.

For every seed s, budget B and strategy:
  * load the SAME baseline checkpoint (hash verified),
  * draw the allocated examples from the MixReward adaptation pools
    (fr/es/de *_train; the English control draws from the reserved control pool),
  * fine-tune the reward head with config.ADAPT_TRAIN (identical for all runs),
  * evaluate on the fixed MixReward validation sets for en/fr/es/de.

Sampling is nested: for each (seed, language) one fixed permutation of the
pool is drawn and a strategy that needs a_l examples takes its first a_l. So
B=100 examples are a subset of the B=300 examples, and uniform/targeted share
examples wherever their counts overlap. This reduces variance in comparisons.

Usage (from repo root):
  python src/adapt.py                                # full grid
  python src/adapt.py --single targeted 300 0        # one run, verbose
  python src/adapt.py --sharpen always               # also run tau>1 variants
"""

import argparse
import json

import numpy as np
import torch

import config
from allocation import allocate, spread_report
from data import load_split, load_val_embeddings, reserve_english_control
from embeddings import encode_split
from training import (evaluate, load_checkpoint, save_checkpoint, state_hash,
                      strip_correct, train_head)

LANG_ID = {l: i for i, l in enumerate(config.LANGUAGES)}


def load_pools():
    """Encoded adaptation pools plus prompts (for leakage checks)."""
    pools = {}
    for lang in config.TARGET_LANGUAGES:
        ds = load_split(lang, "train")
        emb = encode_split(ds, f"{lang}_train")
        pools[lang] = {"chosen": emb["chosen"], "rejected": emb["rejected"],
                       "prompts": [p.strip() for p in ds["prompt"]],
                       "indices": np.arange(len(ds))}

    en_train = load_split("en", "train")
    reservation = reserve_english_control(en_train)
    emb = encode_split(en_train, "en_train")
    ctrl = np.array(reservation["control_indices"])
    assert set(ctrl).isdisjoint(reservation["train_indices"]), "control leaked into baseline"
    pools["en"] = {"chosen": emb["chosen"], "rejected": emb["rejected"],
                   "prompts": [p.strip() for p in en_train["prompt"]], "indices": ctrl}
    return pools


def permutation(pool_size, seed, lang):
    rng = np.random.default_rng([config.SEED, seed, LANG_ID[lang]])
    return rng.permutation(pool_size)


def sample(pools, allocation, seed, val):
    chosen, rejected, picked = [], [], {}
    for lang, count in allocation.items():
        pool = pools[lang]
        if count > len(pool["indices"]):
            raise ValueError(f"{lang} pool has {len(pool['indices'])} rows, need {count}")
        rows = pool["indices"][permutation(len(pool["indices"]), seed, lang)[:count]]
        prompts = {pool["prompts"][i] for i in rows}
        assert prompts.isdisjoint(val[lang]["prompts"]), f"{lang} sample overlaps validation"
        t = torch.as_tensor(rows)
        chosen.append(pool["chosen"][t])
        rejected.append(pool["rejected"][t])
        picked[lang] = rows.tolist()
    return torch.cat(chosen), torch.cat(rejected), picked


def summarise(per_language, baseline_val):
    targets = {l: per_language[l]["accuracy"] for l in config.TARGET_LANGUAGES}
    worst = min(targets, key=targets.get)
    return {
        "target_mean_accuracy": float(np.mean(list(targets.values()))),
        "target_worst_accuracy": targets[worst],
        "target_worst_language": worst,
        "en_accuracy_change": per_language["en"]["accuracy"] - baseline_val["en"]["accuracy"],
    }


def run_one(strategy, budget, seed, pools, val, baseline, verbose=False):
    baseline_val = baseline["validation"]
    acc = {l: baseline_val[l]["accuracy"] for l in config.TARGET_LANGUAGES}
    allocation = allocate(strategy, budget, acc)

    head = load_checkpoint(config.BASELINE_CHECKPOINT)
    assert state_hash(head) == baseline["state_hash"], "baseline checkpoint changed"

    chosen, rejected, picked = sample(pools, allocation, seed, val)
    history = train_head(head, chosen, rejected, seed=seed, **config.ADAPT_TRAIN)

    per_language, correct = {}, {}
    for lang in config.LANGUAGES:
        m = evaluate(head, val[lang]["chosen"], val[lang]["rejected"])
        correct[lang] = m["correct"]
        per_language[lang] = strip_correct(m)

    run_id = f"{strategy}_B{budget}_s{seed}"
    np.savez(config.PREDICTIONS_DIR / f"{run_id}.npz", **correct)
    ckpt = config.CHECKPOINT_DIR / "adapt" / f"{run_id}.pt"
    meta = save_checkpoint(head, ckpt, {
        "run_id": run_id, "strategy": strategy, "budget": budget, "seed": seed,
        "allocation": allocation, "train_settings": config.ADAPT_TRAIN,
        "init_checkpoint": str(config.BASELINE_CHECKPOINT),
        "init_state_hash": baseline["state_hash"], "sampled_rows": picked,
    })

    row = {
        "run_id": run_id, "strategy": strategy, "budget": budget, "seed": seed,
        "allocation": allocation, "n_train": len(chosen),
        "final_train_loss": history[-1]["train_loss"],
        "validation": per_language, **summarise(per_language, baseline_val),
        "checkpoint": str(ckpt), "state_hash": meta["state_hash"],
    }
    if verbose:
        print(f"\n{run_id}: allocation={allocation}")
        print(f"  train loss: epoch1={history[0]['train_loss']:.4f} -> "
              f"epoch{len(history)}={history[-1]['train_loss']:.4f}")
        for lang in config.LANGUAGES:
            b, a = baseline_val[lang]["accuracy"], per_language[lang]["accuracy"]
            print(f"  {lang}: baseline {b:.4f} -> adapted {a:.4f} ({a - b:+.4f})")
        print(f"  target mean {row['target_mean_accuracy']:.4f}, worst "
              f"{row['target_worst_accuracy']:.4f} ({row['target_worst_language']})")
        print(f"  head changed from baseline: {meta['state_hash'] != baseline['state_hash']}")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", nargs="+",
                        default=["uniform", "targeted", "english_control"])
    parser.add_argument("--budgets", nargs="+", type=int, default=config.BUDGETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=config.ADAPT_SEEDS)
    parser.add_argument("--sharpen", choices=["auto", "always", "never"], default="auto",
                        help="add targeted_tau{2,4}; 'auto' = only if the baseline spread "
                             "is within sampling uncertainty (proposal Sec. 3.3)")
    parser.add_argument("--single", nargs=3, metavar=("STRATEGY", "BUDGET", "SEED"))
    args = parser.parse_args()

    baseline = json.loads(config.BASELINE_RESULTS.read_text())
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    pools = load_pools()
    val = load_val_embeddings()

    if args.single:
        s, b, seed = args.single
        run_one(s, int(b), int(seed), pools, val, baseline, verbose=True)
        return

    spread = spread_report(baseline["validation"])
    strategies = list(args.strategies)
    if args.sharpen == "always" or (args.sharpen == "auto" and spread["within_uncertainty"]):
        strategies += [f"targeted_tau{t:g}" for t in config.SHARPEN_TAUS]
    print(f"Baseline spread {spread['spread']:.4f} vs 95% half-width "
          f"{spread['diff_halfwidth95']:.4f} -> strategies: {strategies}")

    rows = []
    for seed in args.seeds:
        for budget in args.budgets:
            for strategy in strategies:
                row = run_one(strategy, budget, seed, pools, val, baseline)
                rows.append(row)
                print(f"{row['run_id']:<28} alloc={row['allocation']} "
                      f"en={row['validation']['en']['accuracy']:.4f} "
                      f"mean={row['target_mean_accuracy']:.4f} "
                      f"worst={row['target_worst_accuracy']:.4f}")

    out = {"baseline_state_hash": baseline["state_hash"], "spread": spread,
           "strategies": strategies, "budgets": args.budgets, "seeds": args.seeds,
           "train_settings": config.ADAPT_TRAIN, "runs": rows}
    config.ADAPT_RESULTS.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {len(rows)} runs to {config.ADAPT_RESULTS}")


if __name__ == "__main__":
    main()
