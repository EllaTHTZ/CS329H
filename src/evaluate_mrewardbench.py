"""Experiment E007: final test on M-RewardBench (fr/es/de) and RewardBench (en).

Used ONLY for final testing: nothing here feeds back into allocation weights,
training settings or model choice. Every checkpoint produced by adapt.py (plus
the baseline) is evaluated with the same frozen encoder and template.

Before evaluating, exact prompt overlap with every MixReward split is counted;
accuracy is reported on the full benchmark and on the non-overlapping subset.

Usage (from repo root):  python src/evaluate_mrewardbench.py
"""

import json
from collections import defaultdict

import numpy as np
from datasets import Dataset, load_dataset

import config
from data import load_split
from embeddings import encode_split
from training import evaluate, load_checkpoint


def _as_text(value):
    """Benchmarks store responses either as strings or as chat message lists."""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[-1], dict):
        return value[-1].get("content", "")
    return str(value)


def load_benchmark(lang):
    if lang == "en":
        raw = load_dataset(config.EN_BENCH_DATASET, split=config.EN_BENCH_SPLIT)
    else:
        raw = load_dataset(config.MRB_DATASET, config.MRB_CONFIGS[lang], split=config.MRB_SPLIT)
    category_col = next((c for c in ("category", "subset") if c in raw.column_names), None)
    rows = []
    for r in raw:
        rows.append({
            "prompt": _as_text(r["prompt"]),
            "chosen": _as_text(r["chosen"]),
            "rejected": _as_text(r["rejected"]),
            "category": str(r[category_col]) if category_col else "all",
        })
    return Dataset.from_list(rows)


def mixreward_prompts():
    prompts = set()
    for lang in config.LANGUAGES:
        for part in ("train", "val"):
            prompts.update(p.strip() for p in load_split(lang, part)["prompt"])
    return prompts


def main():
    adapt = json.loads(config.ADAPT_RESULTS.read_text())
    checkpoints = {"baseline": str(config.BASELINE_CHECKPOINT)}
    checkpoints.update({r["run_id"]: r["checkpoint"] for r in adapt["runs"]})

    seen_prompts = mixreward_prompts()
    benches, overlap = {}, {}
    for lang in config.LANGUAGES:
        try:
            ds = load_benchmark(lang)
        except Exception as e:  # keep going so one bad dataset ID doesn't block the rest
            print(f"[WARN] could not load benchmark for {lang}: {e}")
            continue
        emb = encode_split(ds, f"bench_{lang}")
        mask = np.array([p.strip() not in seen_prompts for p in ds["prompt"]])
        overlap[lang] = {"n": len(ds), "n_overlap": int((~mask).sum())}
        benches[lang] = {"emb": emb, "clean": mask, "category": np.array(ds["category"])}
        print(f"{lang}: {len(ds)} pairs, {overlap[lang]['n_overlap']} prompts also in MixReward")

    results = {}
    out_dir = config.PREDICTIONS_DIR / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    for run_id, path in checkpoints.items():
        head = load_checkpoint(path)
        per_lang, correct = {}, {}
        for lang, b in benches.items():
            m = evaluate(head, b["emb"]["chosen"], b["emb"]["rejected"])
            c = m["correct"]
            correct[lang] = c
            by_cat = defaultdict(list)
            for cat, ok in zip(b["category"], c):
                by_cat[cat].append(ok)
            per_lang[lang] = {
                "accuracy": m["accuracy"], "n": m["n"], "ci95": m["ci95"],
                "accuracy_no_overlap": float(c[b["clean"]].mean()) if b["clean"].any() else None,
                "by_category": {k: float(np.mean(v)) for k, v in sorted(by_cat.items())},
            }
        np.savez(out_dir / f"{run_id}.npz", **correct)
        results[run_id] = per_lang

    meta = {r["run_id"]: {k: r[k] for k in ("strategy", "budget", "seed")} for r in adapt["runs"]}
    meta["baseline"] = {"strategy": "baseline", "budget": 0, "seed": None}
    out = {"datasets": {"mrb": config.MRB_DATASET, "en": config.EN_BENCH_DATASET},
           "overlap": overlap, "runs": meta, "results": results}
    config.MRB_RESULTS.write_text(json.dumps(out, indent=2))
    print(f"Saved {config.MRB_RESULTS}")


if __name__ == "__main__":
    main()
