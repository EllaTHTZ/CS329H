"""Unit tests for allocation rounding.  python tests/test_allocation.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from allocation import allocate, largest_remainder, targeted_weights

assert allocate("uniform", 300) == {"fr": 100, "es": 100, "de": 100}
assert allocate("uniform", 100) == {"fr": 34, "es": 33, "de": 33}
assert allocate("uniform", 500) == {"fr": 167, "es": 167, "de": 166}
acc = {"fr": 0.70, "es": 0.65, "de": 0.55}           # errors .30/.35/.45 -> w = .273/.318/.409
w = targeted_weights(acc)
assert abs(sum(w.values()) - 1) < 1e-12 and w["de"] > w["es"] > w["fr"]
for B in (100, 300, 500, 7, 1):
    for s in ("uniform", "targeted", "targeted_tau2", "targeted_tau4"):
        assert sum(allocate(s, B, acc).values()) == B
assert allocate("targeted", 300, acc) == {"fr": 82, "es": 95, "de": 123}
assert allocate("targeted", 300, {"fr": .6, "es": .6, "de": .6}) == allocate("uniform", 300)
assert allocate("english_control", 300) == {"en": 300}
print("allocation tests passed")
