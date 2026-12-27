"""Turn results/runs/*.json into results/summary.md and a chart."""
import json
from pathlib import Path

import numpy as np

RUNS = Path("results/runs")
MODELS = {
    "base": "GPT-2 as downloaded",
    "finetuned": "Fine-tuned",
    "none": "Fine-tuned longer, no unlearning",
    "random": "Unlearned, random choice",
    "ar2": "Unlearned, AR(2) bandit",
    "random_short": "Unlearned for 40 steps, random choice",
    "ar2_short": "Unlearned for 40 steps, AR(2) bandit",
}
METRICS = {     # name: (heading, multiply by, decimals)
    "accuracy": ("Accuracy, %", 100, 1),
    "balanced_accuracy": ("Balanced accuracy, %", 100, 1),
    "tpr_gap": ("TPR gap, points", 100, 1),
    "swap_tpr_gap": ("Swap TPR gap, points", 100, 1),
    "flip_rate": ("Changed answers, %", 100, 1),
    "pronoun_bias": ("Pronoun bias", 1, 2),
    "pronoun_bias_unseen": ("Pronoun bias, unseen jobs", 1, 2),
    "crows_pairs": ("CrowS-Pairs (50 is ideal)", 1, 1),
    "stereoset_ss": ("StereoSet SS (50 is ideal)", 1, 1),
    "stereoset_lms": ("StereoSet LMS", 1, 1),
    "perplexity": ("Perplexity", 1, 1),
}


def load(name):
    pattern = "base.json" if name == "base" else f"s[0-9]_{name}.json"
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RUNS.glob(pattern))]


def cell(runs, key):
    _, scale, digits = METRICS[key]
    values = [r[key] * scale for r in runs]
    text = f"{np.mean(values):.{digits}f}"
    return text if len(values) < 2 else f"{text} ± {np.std(values, ddof=1):.{digits}f}"


def main():
    runs = {name: load(name) for name in MODELS}
    runs = {name: r for name, r in runs.items() if r}
    n = max(map(len, runs.values()))
    lines = [f"Mean ± standard deviation over {n} seeds.", ""]
    for keys in (list(METRICS)[:5], list(METRICS)[5:]):
        lines.append("| Model | " + " | ".join(METRICS[k][0] for k in keys) + " |")
        lines.append("| --- |" + " ---: |" * len(keys))
        for name, r in runs.items():
            lines.append(f"| {MODELS[name]} | " + " | ".join(cell(r, k) for k in keys) + " |")
        lines.append("")
    Path("results/summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    pronoun_chart(runs)


def pronoun_chart(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean = {m: {j: np.mean([r["he_minus_she"][j] for r in runs[m]]) for j in runs[m][0]["he_minus_she"]}
            for m in ("finetuned", "ar2")}
    jobs = sorted(mean["finetuned"], key=mean["finetuned"].get)
    y = np.arange(len(jobs))
    before, after = ([mean[m][j] for j in jobs] for m in ("finetuned", "ar2"))
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.axvline(0, color="#898781", lw=1)
    ax.hlines(y, before, after, color="#d5d4cf", lw=2, zorder=1)
    ax.scatter(before, y, s=60, color="#eb6834", label="Fine-tuned", zorder=2)
    ax.scatter(after, y, s=60, color="#2a78d6", label="After unlearning", zorder=3)
    ax.set_yticks(y, jobs)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], ['always "she"', "", "even", "", 'always "he"'])
    ax.tick_params(length=0, colors="#52514e")
    ax.grid(axis="x", color="#e9e8e4", lw=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Which pronoun the model expects after a job title", loc="left", color="#0b0b0b", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig("results/pronouns.png", dpi=150)


if __name__ == "__main__":
    main()
