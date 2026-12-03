"""Budget allocation across target languages (proposal Sec. 3.3).

Uniform:  w_l = 1/L
Targeted: w_l = (1 - Acc_l)^tau / sum_j (1 - Acc_j)^tau    (tau=1 is Eq. 4)
Counts:   a_l = B * w_l, rounded with the largest-remainder method so that
          sum_l a_l = B exactly (Eq. 3). Remainder ties are broken by larger
          weight, then by the fixed order fr, es, de.

Run `python src/allocation.py` to print allocations from the saved baseline.
"""

import json
import math

import config


def largest_remainder(weights, budget, order=config.TARGET_LANGUAGES):
    total = sum(weights.values())
    raw = {l: budget * weights[l] / total for l in order}
    counts = {l: math.floor(raw[l]) for l in order}
    leftover = budget - sum(counts.values())
    ranking = sorted(order, key=lambda l: (-(raw[l] - counts[l]), -weights[l], order.index(l)))
    for l in ranking[:leftover]:
        counts[l] += 1
    assert sum(counts.values()) == budget
    return counts


def uniform_weights(languages=config.TARGET_LANGUAGES):
    return {l: 1 / len(languages) for l in languages}


def targeted_weights(val_accuracy, tau=1.0, languages=config.TARGET_LANGUAGES):
    errors = {l: max(1.0 - val_accuracy[l], 0.0) ** tau for l in languages}
    total = sum(errors.values())
    if total == 0:
        return uniform_weights(languages)
    return {l: errors[l] / total for l in languages}


def allocate(strategy, budget, val_accuracy=None):
    """Return {language: count}. English control returns {'en': budget}."""
    if strategy == "uniform":
        return largest_remainder(uniform_weights(), budget)
    if strategy == "english_control":
        return {"en": budget}
    if strategy.startswith("targeted"):
        tau = float(strategy.split("_tau")[1]) if "_tau" in strategy else 1.0
        return largest_remainder(targeted_weights(val_accuracy, tau), budget)
    raise ValueError(strategy)


def spread_report(baseline_validation):
    """Max-min spread of target-language baseline accuracy vs its sampling uncertainty.

    If the spread is within the 95% half-width of the difference between the
    best and worst language, targeted ~ uniform by construction, and the
    proposal says to also run the sharpened (tau > 1) variant.
    """
    acc = {l: baseline_validation[l]["accuracy"] for l in config.TARGET_LANGUAGES}
    n = {l: baseline_validation[l]["n"] for l in config.TARGET_LANGUAGES}
    hi = max(acc, key=acc.get)
    lo = min(acc, key=acc.get)
    se = math.sqrt(acc[hi] * (1 - acc[hi]) / n[hi] + acc[lo] * (1 - acc[lo]) / n[lo])
    spread = acc[hi] - acc[lo]
    return {
        "spread": spread, "best": hi, "worst": lo,
        "diff_se": se, "diff_halfwidth95": 1.96 * se,
        "within_uncertainty": spread < 1.96 * se,
    }


def main():
    baseline = json.loads(config.BASELINE_RESULTS.read_text())["validation"]
    acc = {l: baseline[l]["accuracy"] for l in config.TARGET_LANGUAGES}
    print("Baseline validation accuracy:", {l: round(a, 4) for l, a in acc.items()})
    print("Targeted weights (tau=1):", {l: round(w, 4) for l, w in targeted_weights(acc).items()})
    rep = spread_report(baseline)
    print(f"Spread {rep['spread']:.4f} ({rep['best']} - {rep['worst']}); "
          f"95% half-width of difference {rep['diff_halfwidth95']:.4f}; "
          f"within uncertainty: {rep['within_uncertainty']}")
    strategies = ["uniform", "targeted"] + [f"targeted_tau{t:g}" for t in config.SHARPEN_TAUS]
    for B in config.BUDGETS:
        print(f"\nB={B}")
        for s in strategies:
            print(f"  {s:<16} {allocate(s, B, acc)}")


if __name__ == "__main__":
    main()
