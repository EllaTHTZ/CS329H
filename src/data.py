"""Split loading and the prompt-grouped English control reservation."""

import json
import random
from collections import defaultdict

from datasets import load_from_disk

import config


def load_split(language, part):
    """part is 'train' (adaptation pool for target languages) or 'val'."""
    return load_from_disk(str(config.SPLITS_DIR / f"{language}_{part}"))


def reserve_english_control(en_train, size=config.CONTROL_SIZE, seed=config.SEED):
    """Hold out `size` English examples that the baseline never sees.

    Reservation is done by prompt group (like create_splits.py), so no control
    prompt also appears in baseline training. Whole groups are moved to the
    control side until at least `size` rows are collected; the control pool is
    exactly the first `size` of those rows and any leftover rows from the last
    group are discarded (used by neither side).

    Result is cached to CONTROL_INDICES so every later script uses the same pool.
    """
    if config.CONTROL_INDICES.exists():
        saved = json.loads(config.CONTROL_INDICES.read_text())
        if saved["n_rows"] == len(en_train) and saved["size"] == size and saved["seed"] == seed:
            return saved
        raise RuntimeError(
            f"{config.CONTROL_INDICES} was created for a different en_train/size/seed. "
            "Delete it deliberately if the split really changed."
        )

    groups = defaultdict(list)
    for i, prompt in enumerate(en_train["prompt"]):
        groups[prompt.strip()].append(i)
    group_list = sorted(groups.values())          # deterministic before shuffling
    random.Random(seed).shuffle(group_list)

    reserved = []
    n_groups = 0
    for g in group_list:
        if len(reserved) >= size:
            break
        reserved.extend(g)
        n_groups += 1

    control = reserved[:size]
    discarded = reserved[size:]
    reserved_set = set(reserved)
    train = [i for i in range(len(en_train)) if i not in reserved_set]

    train_prompts = {en_train[i]["prompt"].strip() for i in train}
    control_prompts = {en_train[i]["prompt"].strip() for i in control}
    assert train_prompts.isdisjoint(control_prompts)
    assert len(control) == size

    saved = {
        "seed": seed, "size": size, "n_rows": len(en_train),
        "control_indices": control, "train_indices": train,
        "discarded_indices": discarded, "control_prompt_groups": n_groups,
    }
    config.CONTROL_INDICES.parent.mkdir(parents=True, exist_ok=True)
    config.CONTROL_INDICES.write_text(json.dumps(saved))
    return saved


def load_val_embeddings(languages=config.LANGUAGES):
    """Encoded MixReward validation sets, fixed across every experiment."""
    from embeddings import encode_split

    out = {}
    for lang in languages:
        ds = load_split(lang, "val")
        out[lang] = encode_split(ds, f"{lang}_val")
        out[lang]["prompts"] = {p.strip() for p in ds["prompt"]}
    return out
