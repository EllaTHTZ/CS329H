"""Frozen multilingual-E5 embeddings with configuration-aware caching.

Every split is encoded once, in full, and cached. Experiments then select rows
by index, so subsampling never forces re-encoding.

The cache filename contains a hash of everything that determines the
embedding: encoder name, input template, max length, truncation policy,
pooling, normalisation and the exact (prompt, chosen, rejected) text of every
row. Changing any of these yields a new file.
"""

import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F

import config


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def format_text(prompt, response):
    return config.INPUT_TEMPLATE.format(prompt=prompt, response=response)


def allocate_tokens(n_prompt, n_response, available, prompt_min=None):
    """How many prompt / response tokens to keep (see config.TRUNCATION_POLICY)."""
    prompt_min = config.PROMPT_MIN_TOKENS if prompt_min is None else prompt_min
    if n_prompt + n_response <= available:
        return n_prompt, n_response
    keep_r = min(n_response, max(available - min(n_prompt, prompt_min), 0))
    keep_p = min(n_prompt, available - keep_r)
    return keep_p, keep_r


def fit_pair(tokenizer, prompt, response):
    """Format one input so it fits MAX_LENGTH without losing the response.

    Works with any tokenizer exposing __call__(text, add_special_tokens=False),
    decode(ids, skip_special_tokens=True) and num_special_tokens_to_add().
    Returns (text, info) where info flags what was truncated.
    """
    ids = lambda t: tokenizer(t, add_special_tokens=False)["input_ids"]
    fixed = len(ids(format_text("", "")))
    available = (config.MAX_LENGTH - tokenizer.num_special_tokens_to_add()
                 - config.TOKEN_MARGIN - fixed)
    p, r = ids(prompt), ids(response)
    keep_p, keep_r = allocate_tokens(len(p), len(r), available)
    info = {"over_limit": len(p) + len(r) > available,
            "prompt_truncated": keep_p < len(p),
            "response_truncated": keep_r < len(r)}
    if info["prompt_truncated"]:
        prompt = tokenizer.decode(p[len(p) - keep_p:] if keep_p else [], skip_special_tokens=True)
    if info["response_truncated"]:
        response = tokenizer.decode(r[:keep_r], skip_special_tokens=True)
    return format_text(prompt, response), info


def dataset_hash(dataset):
    h = hashlib.sha256()
    for row in dataset:
        for field in ("prompt", "chosen", "rejected"):
            h.update(row[field].encode("utf-8"))
            h.update(b"\x00")
    return h.hexdigest()


def config_hash():
    settings = {
        "model": "fake-hashing" if config.FAKE_ENCODER else config.MODEL_NAME,
        "template": config.INPUT_TEMPLATE,
        "max_length": config.MAX_LENGTH,
        "truncation": config.TRUNCATION_POLICY,
        "prompt_min_tokens": config.PROMPT_MIN_TOKENS,
        "token_margin": config.TOKEN_MARGIN,
        "pooling": config.POOLING,
        "normalize": config.NORMALIZE,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(), settings


# --------------------------------------------------------------------- encoders
class E5Encoder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        self.device = _device()
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
        self.model = AutoModel.from_pretrained(config.MODEL_NAME).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def __call__(self, texts):
        tokens = self.tokenizer(
            texts, padding=True, truncation=True,      # backstop only; fit_pair already fits
            max_length=config.MAX_LENGTH, return_tensors="pt",
        ).to(self.device)
        hidden = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        if config.NORMALIZE:
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled.float().cpu()


class WordTokenizer:
    """Whitespace tokenizer with the HF interface fit_pair needs (tests only)."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)

    def num_special_tokens_to_add(self):
        return 2


class FakeEncoder:
    """Deterministic hashed bag-of-words encoder. TESTS ONLY; never for results.

    Like E5 it only sees the first MAX_LENGTH tokens, so the truncation bug
    (identical embeddings) is reproducible in tests."""

    def __init__(self):
        self.tokenizer = WordTokenizer()

    def __call__(self, texts):
        out = torch.zeros(len(texts), config.EMBEDDING_DIM)
        for i, text in enumerate(texts):
            for word in text.lower().split()[:config.MAX_LENGTH - 2]:
                d = int(hashlib.md5(word.encode()).hexdigest(), 16)
                out[i, d % config.EMBEDDING_DIM] += 1.0 if (d >> 20) % 2 else -1.0
        return F.normalize(out, p=2, dim=1) if config.NORMALIZE else out


_ENCODER = None


def get_encoder():
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = FakeEncoder() if config.FAKE_ENCODER else E5Encoder()
    return _ENCODER


# --------------------------------------------------------------------- encoding
def _encode_texts(texts, encoder, desc):
    # Length-sorted batching: much less padding, same results.
    order = np.argsort([len(t) for t in texts])[::-1]
    out = torch.empty(len(texts), config.EMBEDDING_DIM)
    bs = config.ENCODE_BATCH_SIZE
    for b, start in enumerate(range(0, len(texts), bs)):
        idx = order[start:start + bs]
        out[torch.as_tensor(idx.copy())] = encoder([texts[i] for i in idx])
        if b % 50 == 0:
            print(f"  [{desc}] {min(start + bs, len(texts))}/{len(texts)}", flush=True)
    return out


def encode_split(dataset, name):
    """Return {'chosen': [N, D], 'rejected': [N, D], 'meta': {...}} aligned with dataset rows."""
    cfg_hash, settings = config_hash()
    key = hashlib.sha256((cfg_hash + dataset_hash(dataset)).encode()).hexdigest()[:12]
    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EMBED_DIR / f"{name}-{key}.pt"
    meta_path = path.with_suffix(".json")

    if path.exists():
        print(f"Loading cached embeddings for {name} ({path.name})")
        cached = torch.load(path, weights_only=True)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return {"chosen": cached["chosen"], "rejected": cached["rejected"], "meta": meta}

    print(f"Encoding {name} ({len(dataset)} pairs)...")
    encoder = get_encoder()
    infos = []

    def texts_for(field):
        out = []
        for r in dataset:
            text, info = fit_pair(encoder.tokenizer, r["prompt"], r[field])
            out.append(text)
            infos.append(info)
        return out

    chosen = _encode_texts(texts_for("chosen"), encoder, f"{name}/chosen")
    rejected = _encode_texts(texts_for("rejected"), encoder, f"{name}/rejected")

    identical = ((chosen - rejected).norm(dim=1) < 1e-6).float().mean().item()
    rate = lambda k: float(np.mean([i[k] for i in infos]))
    meta = {
        "split": name,
        "n_pairs": len(dataset),
        "settings": settings,
        "cache_key": key,
        "truncation_rate": rate("over_limit"),       # inputs longer than the limit
        "prompt_truncated_rate": rate("prompt_truncated"),
        "response_truncated_rate": rate("response_truncated"),
        "identical_pair_rate": identical,             # chosen/rejected embeddings equal
    }
    torch.save({"chosen": chosen, "rejected": rejected}, path)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  saved {path} (over limit {meta['truncation_rate']:.1%}, prompt cut "
          f"{meta['prompt_truncated_rate']:.1%}, response cut {meta['response_truncated_rate']:.1%}, "
          f"identical pairs {identical:.1%})")
    return {"chosen": chosen, "rejected": rejected, "meta": meta}
