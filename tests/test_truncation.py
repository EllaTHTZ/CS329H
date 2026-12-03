"""Unit tests for response-preserving truncation.  python tests/test_truncation.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from embeddings import WordTokenizer, allocate_tokens, fit_pair

tok = WordTokenizer()
fixed = len(tok(config.INPUT_TEMPLATE.format(prompt="", response=""))["input_ids"])
avail = config.MAX_LENGTH - 2 - config.TOKEN_MARGIN - fixed

# short input: untouched
text, info = fit_pair(tok, "hello there", "short answer")
assert not any(info.values()) and text.endswith("short answer")

# prompt alone over the limit: response kept whole, prompt keeps its END
prompt = " ".join(f"p{i}" for i in range(1000))
text, info = fit_pair(tok, prompt, "the real answer")
assert info["prompt_truncated"] and not info["response_truncated"]
assert text.endswith("Response: the real answer") and "p999" in text and "p0 " not in text
assert len(text.split()) + 2 <= config.MAX_LENGTH

# chosen vs rejected now differ even with a huge prompt
a, _ = fit_pair(tok, prompt, "good answer")
b, _ = fit_pair(tok, prompt, "bad answer")
assert a != b

# both huge: prompt keeps PROMPT_MIN_TOKENS, response fills the rest
resp = " ".join(f"r{i}" for i in range(1000))
text, info = fit_pair(tok, prompt, resp)
assert info["prompt_truncated"] and info["response_truncated"]
assert allocate_tokens(1000, 1000, avail) == (config.PROMPT_MIN_TOKENS, avail - config.PROMPT_MIN_TOKENS)
assert len(text.split()) + 2 <= config.MAX_LENGTH

# short prompt, huge response: prompt kept whole
assert allocate_tokens(20, 1000, avail) == (20, avail - 20)
print("truncation tests passed")
