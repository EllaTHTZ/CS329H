"""End-to-end smoke test on SYNTHETIC data with a hashing encoder.

Checks that the whole pipeline runs and that its bookkeeping is correct:
create_splits -> train_full_baseline -> allocation -> adapt -> make_report_assets.
Numbers produced here are meaningless and must never be reported.

    python tests/test_pipeline_synthetic.py
"""

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
SIZES = {"en": 3000, "fr": 900, "es": 800, "de": 700}
# Fraction of quality signal carried by language-agnostic words: English-trained
# head transfers best to fr, worst to de, so targeted allocation is non-trivial.
SHARED = {"en": 1.0, "fr": 0.7, "es": 0.5, "de": 0.3}


def make_dataset(root):
    from datasets import Dataset
    rng = random.Random(0)
    rows = []
    for lang, n in SIZES.items():
        n_prompts = n // 2
        for i in range(n):
            p = rng.randrange(n_prompts)          # repeated prompts -> grouped splits matter
            def resp(good):
                words = [f"{lang}_filler{rng.randrange(200)}" for _ in range(12)]
                for _ in range(4):
                    if rng.random() < SHARED[lang]:
                        words.append(f"shared_{'good' if good else 'bad'}{rng.randrange(20)}")
                    else:
                        words.append(f"{lang}_{'good' if good else 'bad'}{rng.randrange(20)}")
                return " ".join(words)
            flip = rng.random() < 0.15            # label noise
            # Every 5th prompt is longer than the 512-token limit on its own: with the
            # old truncation this made chosen/rejected identical (regression test).
            prompt = f"{lang} prompt {p}"
            if p % 5 == 0:
                prompt += " " + " ".join(f"ctx{p}_{k}" for k in range(600))
            rows.append({"language": lang, "domain": "Chat",
                         "prompt": prompt,
                         "chosen": resp(not flip), "rejected": resp(flip)})
    out = root / "data/processed/mixreward_clean"
    out.parent.mkdir(parents=True)
    Dataset.from_list(rows).save_to_disk(str(out))


def run(script, *args, cwd):
    env = dict(os.environ, RM_FAKE_ENCODER="1", PYTHONPATH=str(SRC))
    cmd = [sys.executable, str(SRC / script), *args]
    print("$", " ".join(cmd[1:]))
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    print(res.stdout[-3000:])
    if res.returncode:
        print(res.stderr[-4000:])
        raise SystemExit(f"{script} failed")
    return res.stdout


def main():
    root = Path(tempfile.mkdtemp(prefix="rm_test_"))
    make_dataset(root)
    run("create_splits.py", cwd=root)
    run("train_full_baseline.py", cwd=root)
    run("allocation.py", cwd=root)
    run("adapt.py", "--single", "targeted", "300", "0", cwd=root)
    run("adapt.py", "--sharpen", "always", cwd=root)
    run("make_report_assets.py", cwd=root)

    # ------------------------------------------------------------ assertions
    out = root / "outputs"
    baseline = json.loads((out / "results/baseline.json").read_text())
    adapt = json.loads((out / "results/adaptation_results.json").read_text())
    ctrl = json.loads((root / "data/processed/splits/en_control_indices.json").read_text())

    assert len(ctrl["control_indices"]) == 500
    assert set(ctrl["control_indices"]).isdisjoint(ctrl["train_indices"])
    assert baseline["n_train"] == len(ctrl["train_indices"])

    expected = len(adapt["strategies"]) * len(adapt["budgets"]) * len(adapt["seeds"])
    assert len(adapt["runs"]) == expected, (len(adapt["runs"]), expected)
    for r in adapt["runs"]:
        assert sum(r["allocation"].values()) == r["budget"] == r["n_train"]
        meta = json.loads(Path(root / r["checkpoint"]).with_suffix(".json").read_text())
        assert meta["init_state_hash"] == baseline["state_hash"]
        if r["strategy"] == "english_control":
            assert set(meta["sampled_rows"]["en"]) <= set(ctrl["control_indices"])
        if r["strategy"] == "uniform" and r["budget"] == 300:
            assert r["allocation"] == {"fr": 100, "es": 100, "de": 100}

    # nested sampling: B=100 rows are a prefix of B=300 rows (same seed, same language)
    def rows(strategy, B, seed=0):
        p = out / f"checkpoints/adapt/{strategy}_B{B}_s{seed}.json"
        return json.loads(p.read_text())["sampled_rows"]
    small, big = rows("uniform", 100), rows("uniform", 300)
    for l in small:
        assert big[l][:len(small[l])] == small[l]

    for lang, m in baseline["validation"].items():
        assert m["tie_rate"] < 0.01, f"{lang}: {m['tie_rate']:.1%} tied pairs"
        assert baseline["encoding_stats"][f"{lang}_val"]["prompt_truncated_rate"] > 0.1

    for f in ("baseline.tex", "allocation.tex", "main_results.tex", "paired.tex", "macros.tex"):
        assert (out / "tables" / f).stat().st_size > 0, f
    for f in ("budget_curves.pdf", "per_language.pdf"):
        assert (out / "figures" / f).stat().st_size > 0, f

    print(f"\nALL CHECKS PASSED  (artifacts in {root})")
    print(str(root))


if __name__ == "__main__":
    main()
