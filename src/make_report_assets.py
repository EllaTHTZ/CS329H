"""Turn saved results into LaTeX tables, LaTeX number macros and figures.

Every number in the report's Results section comes from here (via
outputs/tables/*.tex and outputs/tables/macros.tex), so the write-up cannot drift
from the actual runs.

Usage (from repo root):  python src/make_report_assets.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config

N_BOOT = 2000
NAMES = {
    "baseline": "English-only baseline",
    "uniform": "Uniform",
    "targeted": "Targeted",
    "english_control": "English control",
}
NUMWORDS = {100: "OneHundred", 300: "ThreeHundred", 500: "FiveHundred"}
MACRO_STRATEGY = {"uniform": "Uniform", "targeted": "Targeted", "english_control": "Control"}


def budget_word(B):
    return NUMWORDS.get(B, "B" + "".join("ABCDEFGHIJ"[int(d)] for d in str(B)))


def display(strategy):
    if strategy in NAMES:
        return NAMES[strategy]
    if strategy.startswith("targeted_tau"):
        return f"Targeted ($\\tau{{=}}{strategy.split('_tau')[1]}$)"
    return strategy


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def macro_name(*parts):
    """lowerCamelCase, letters only: macro_name('alloc', 'Targeted', 'de', 'ThreeHundred')
    -> allocTargetedDeThreeHundred."""
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


# ----------------------------------------------------------------------- loading
def load():
    baseline = json.loads(config.BASELINE_RESULTS.read_text())
    adapt = json.loads(config.ADAPT_RESULTS.read_text())
    mrb = json.loads(config.MRB_RESULTS.read_text()) if config.MRB_RESULTS.exists() else None
    return baseline, adapt, mrb


def aggregate(runs, get_acc):
    """{(strategy, budget): {metric: (mean, std, n_seeds)}} with metrics en/fr/es/de/avg/worst."""
    groups = {}
    for r in runs:
        groups.setdefault((r["strategy"], r["budget"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        per_seed = {l: np.array([get_acc(r, l) for r in rs]) for l in config.LANGUAGES}
        targets = np.stack([per_seed[l] for l in config.TARGET_LANGUAGES])
        per_seed["avg"] = targets.mean(0)
        per_seed["worst"] = targets.min(0)
        out[key] = {m: (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v))
                    for m, v in per_seed.items()}
    return out


def paired_bootstrap(pred_dir, runs, strategy_a, strategy_b, budget, rng):
    """95% CI for (a - b) in seed-averaged target mean and worst accuracy,
    resampling validation pairs within each language (same resample for a and b)."""
    def seed_mean(strategy):
        ids = [r["run_id"] for r in runs if r["strategy"] == strategy and r["budget"] == budget]
        preds = [np.load(pred_dir / f"{i}.npz") for i in ids]
        return {l: np.mean([p[l] for p in preds], axis=0) for l in config.TARGET_LANGUAGES}

    a, b = seed_mean(strategy_a), seed_mean(strategy_b)
    boot_a, boot_b, point_a, point_b = [], [], [], []
    for l in config.TARGET_LANGUAGES:
        n = len(a[l])
        idx = rng.integers(0, n, size=(N_BOOT, n))
        boot_a.append(a[l][idx].mean(1))
        boot_b.append(b[l][idx].mean(1))
        point_a.append(a[l].mean())
        point_b.append(b[l].mean())
    boot_a, boot_b = np.stack(boot_a), np.stack(boot_b)   # [L, N_BOOT]
    res = {}
    for metric, f in (("avg", lambda x: x.mean(0)), ("worst", lambda x: x.min(0))):
        diff = f(boot_a) - f(boot_b)
        point = f(np.array(point_a)) - f(np.array(point_b))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        res[metric] = (float(point), float(lo), float(hi))
    return res


# ----------------------------------------------------------------------- tables
def table_baseline(baseline):
    v = baseline["validation"]
    stats = baseline.get("encoding_stats", {})
    lines = [r"\begin{tabular}{lrcccc}", r"\toprule",
             r"Language & $n_{\text{val}}$ & Accuracy (\%) & 95\% CI (\%) & Over limit (\%) & Ties (\%) \\",
             r"\midrule"]
    for l in config.LANGUAGES:
        m = v[l]
        over = stats.get(f"{l}_val", {}).get("truncation_rate")
        lines.append(f"{config.LANGUAGE_NAMES[l]} & {m['n']:,} & {pct(m['accuracy'])} & "
                     f"[{pct(m['ci95'][0])}, {pct(m['ci95'][1])}] & "
                     f"{pct(over) if over is not None else '--'} & {pct(m.get('tie_rate', 0))} \\\\")
    s = baseline["summary"]
    lines += [r"\midrule",
              f"Target mean (FR/ES/DE) & & {pct(s['target_mean_accuracy'])} & \\\\",
              f"Target worst ({config.LANGUAGE_NAMES[s['target_worst_language']]}) & & "
              f"{pct(s['target_worst_accuracy'])} & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_allocation(adapt, baseline):
    from allocation import allocate, targeted_weights
    acc = {l: baseline["validation"][l]["accuracy"] for l in config.TARGET_LANGUAGES}
    strategies = [s for s in adapt["strategies"] if s != "english_control"]
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"$B$ & Strategy & FR & ES & DE & EN \\", r"\midrule"]
    w = targeted_weights(acc)
    lines.append("-- & Targeted weight $w_\\ell$ & " +
                 " & ".join(f"{w[l]:.3f}" for l in config.TARGET_LANGUAGES) + r" & -- \\")
    for B in adapt["budgets"]:
        lines.append(r"\midrule")
        for s in strategies:
            a = allocate(s, B, acc)
            lines.append(f"{B} & {display(s)} & " +
                         " & ".join(str(a[l]) for l in config.TARGET_LANGUAGES) + r" & 0 \\")
        lines.append(f"{B} & {display('english_control')} & 0 & 0 & 0 & {B} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_results(agg, baseline_point, budgets, strategies, std=True):
    cols = config.LANGUAGES + ["avg", "worst"]
    header = " & ".join(["EN", "FR", "ES", "DE", "Avg$_{\\text{tgt}}$", "Worst$_{\\text{tgt}}$"])
    lines = [r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
             f"$B$ & Model & {header} \\\\", r"\midrule",
             "0 & " + NAMES["baseline"] + " & " +
             " & ".join(pct(baseline_point[c]) for c in cols) + r" \\"]
    for B in budgets:
        lines.append(r"\midrule")
        best = {c: max(agg[(s, B)][c][0] for s in strategies) for c in ("avg", "worst")}
        for s in strategies:
            cells = []
            for c in cols:
                mean, sd, _ = agg[(s, B)][c]
                cell = pct(mean) + (f"{{\\scriptsize$\\pm${pct(sd)}}}" if std else "")
                if c in best and np.isclose(mean, best[c]):
                    cell = r"\textbf{" + cell + "}"
                cells.append(cell)
            lines.append(f"{B} & {display(s)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_paired(paired, budgets):
    lines = [r"\begin{tabular}{llcc}", r"\toprule",
             r"$B$ & Comparison & $\Delta$ Avg$_{\text{tgt}}$ (pp) & $\Delta$ Worst$_{\text{tgt}}$ (pp) \\",
             r"\midrule"]
    for i, B in enumerate(budgets):
        if i:
            lines.append(r"\midrule")
        for (a, b), res in paired[B].items():
            cells = [f"{100 * res[m][0]:+.1f} [{100 * res[m][1]:+.1f}, {100 * res[m][2]:+.1f}]"
                     for m in ("avg", "worst")]
            lines.append(f"{B} & {display(a)} $-$ {display(b)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# ----------------------------------------------------------------------- figures
def figure_curves(agg, baseline_point, budgets, strategies, path, title_prefix=""):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for ax, metric, label in ((axes[0], "avg", "Mean target accuracy"),
                              (axes[1], "worst", "Worst target accuracy")):
        ax.axhline(100 * baseline_point[metric], color="gray", ls="--", lw=1, label="Baseline")
        for s in strategies:
            m = np.array([agg[(s, B)][metric][0] for B in budgets]) * 100
            e = np.array([agg[(s, B)][metric][1] for B in budgets]) * 100
            ax.errorbar(budgets, m, yerr=e, marker="o", capsize=3,
                        label=display(s).replace("$\\tau{=}", "τ=").replace("$", ""))
        ax.set_xticks(budgets)
        ax.set_xlabel("Adaptation budget $B$")
        ax.set_ylabel(f"{label} (%)")
        ax.set_title(title_prefix + label, fontsize=10)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_per_language(agg, baseline_point, budgets, strategies, path):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharex=True)
    for ax, l in zip(axes, config.LANGUAGES):
        ax.axhline(100 * baseline_point[l], color="gray", ls="--", lw=1, label="Baseline")
        for s in strategies:
            m = np.array([agg[(s, B)][l][0] for B in budgets]) * 100
            e = np.array([agg[(s, B)][l][1] for B in budgets]) * 100
            ax.errorbar(budgets, m, yerr=e, marker="o", capsize=3,
                        label=display(s).replace("$\\tau{=}", "τ=").replace("$", ""))
        ax.set_title(config.LANGUAGE_NAMES[l], fontsize=10)
        ax.set_xticks(budgets)
        ax.set_xlabel("$B$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[-1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------- macros
def write_macros(baseline, adapt, agg, paired, mrb_agg):
    from allocation import allocate, spread_report
    v = baseline["validation"]
    acc = {l: v[l]["accuracy"] for l in config.TARGET_LANGUAGES}
    m = {}
    for l in config.LANGUAGES:
        m[macro_name("baseAcc", l)] = pct(v[l]["accuracy"])
        m[macro_name("nVal", l)] = f"{v[l]['n']:,}"
    s = baseline["summary"]
    m["baseAvg"] = pct(s["target_mean_accuracy"])
    m["baseWorst"] = pct(s["target_worst_accuracy"])
    m["baseWorstLang"] = config.LANGUAGE_NAMES[s["target_worst_language"]]
    sp = spread_report(v)
    m["baseSpread"] = pct(sp["spread"])
    m["baseSpreadHW"] = pct(sp["diff_halfwidth95"])
    m["spreadWithinUncertainty"] = "yes" if sp["within_uncertainty"] else "no"
    m["nTrainBaseline"] = f"{baseline['n_train']:,}"
    m["nControl"] = f"{baseline['n_control_reserved']:,}"
    m["nDiscarded"] = f"{baseline['n_discarded']:,}"
    m["nSeeds"] = str(len(adapt["seeds"]))
    stats = baseline.get("encoding_stats", {})
    for key, name in (("truncation_rate", "over"), ("prompt_truncated_rate", "promptCut"),
                      ("response_truncated_rate", "responseCut")):
        tr = stats.get("en_train", {}).get(key)
        m[macro_name(name, "enTrain")] = pct(tr) if tr is not None else "--"
    for l in config.LANGUAGES:
        m[macro_name("tieRate", l)] = pct(v[l].get("tie_rate", 0))
    for B in adapt["budgets"]:
        w = budget_word(B)
        for strat in ("uniform", "targeted"):
            for l, c in allocate(strat, B, acc).items():
                m[macro_name("alloc", MACRO_STRATEGY[strat], l, w)] = str(c)
        for strat in ("uniform", "targeted", "english_control"):
            for metric in ("en", "avg", "worst"):
                mean, sd, _ = agg[(strat, B)][metric]
                m[macro_name(metric, MACRO_STRATEGY[strat], w)] = pct(mean)
                m[macro_name(metric, MACRO_STRATEGY[strat], w, "Sd")] = pct(sd)
        for (a, b), res in paired[B].items():
            if a not in MACRO_STRATEGY or b not in MACRO_STRATEGY:
                continue
            tag = MACRO_STRATEGY[a] + "Vs" + MACRO_STRATEGY[b]
            for metric in ("avg", "worst"):
                d, lo, hi = res[metric]
                m[macro_name("diff", metric, tag, w)] = f"{100 * d:+.1f}"
                m[macro_name("diff", metric, tag, w, "CI")] = f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"
    if mrb_agg is not None:
        for (strat, B), vals in mrb_agg.items():
            if strat in MACRO_STRATEGY:
                w = budget_word(B)
                for metric in ("en", "avg", "worst"):
                    m[macro_name("mrb", metric, MACRO_STRATEGY[strat], w)] = pct(vals[metric][0])

    lines = ["% Auto-generated by src/make_report_assets.py. Do not edit by hand."]
    for k, val in m.items():
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------- main
def main():
    baseline, adapt, mrb = load()
    runs = adapt["runs"]
    budgets = adapt["budgets"]
    strategies = adapt["strategies"]
    for d in (config.TABLES_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    agg = aggregate(runs, lambda r, l: r["validation"][l]["accuracy"])
    bv = baseline["validation"]
    base_point = {l: bv[l]["accuracy"] for l in config.LANGUAGES}
    base_point["avg"] = baseline["summary"]["target_mean_accuracy"]
    base_point["worst"] = baseline["summary"]["target_worst_accuracy"]

    rng = np.random.default_rng(config.SEED)
    comparisons = [("targeted", "uniform"), ("targeted", "english_control"),
                   ("uniform", "english_control")]
    comparisons += [(s, "uniform") for s in strategies if s.startswith("targeted_tau")]
    paired = {B: {c: paired_bootstrap(config.PREDICTIONS_DIR, runs, *c, B, rng)
                  for c in comparisons} for B in budgets}

    (config.TABLES_DIR / "baseline.tex").write_text(table_baseline(baseline))
    (config.TABLES_DIR / "allocation.tex").write_text(table_allocation(adapt, baseline))
    (config.TABLES_DIR / "main_results.tex").write_text(
        table_results(agg, base_point, budgets, strategies))
    (config.TABLES_DIR / "paired.tex").write_text(table_paired(paired, budgets))
    figure_curves(agg, base_point, budgets, strategies, config.FIGURES_DIR / "budget_curves.pdf")
    figure_per_language(agg, base_point, budgets, strategies,
                        config.FIGURES_DIR / "per_language.pdf")

    mrb_agg = None
    if mrb is not None and mrb["results"]:
        res = mrb["results"]
        langs = set(res["baseline"])
        if set(config.LANGUAGES) <= langs:
            bench_runs = [dict(r, run_id=rid) for rid, r in mrb["runs"].items() if rid != "baseline"]
            mrb_agg = aggregate(bench_runs, lambda r, l: res[r["run_id"]][l]["accuracy"])
            mb = {l: res["baseline"][l]["accuracy"] for l in config.LANGUAGES}
            tg = [mb[l] for l in config.TARGET_LANGUAGES]
            mb["avg"], mb["worst"] = float(np.mean(tg)), float(np.min(tg))
            (config.TABLES_DIR / "mrb_results.tex").write_text(
                table_results(mrb_agg, mb, budgets, strategies))
            figure_curves(mrb_agg, mb, budgets, strategies,
                          config.FIGURES_DIR / "mrb_budget_curves.pdf", "M-RewardBench: ")
        else:
            print(f"[WARN] benchmark results missing languages {set(config.LANGUAGES) - langs}; "
                  "skipping benchmark table")

    (config.TABLES_DIR / "macros.tex").write_text(write_macros(baseline, adapt, agg, paired, mrb_agg))
    print(f"Wrote tables to {config.TABLES_DIR} and figures to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
