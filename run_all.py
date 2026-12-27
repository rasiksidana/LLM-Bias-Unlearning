"""Run the whole experiment: three seeds, six trained versions of the model per seed.

    python run_all.py --seeds 0 1 2

Finished parts are skipped, so it can be stopped and started again.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def run(*command):
    print(">", *command, flush=True)
    subprocess.run([sys.executable, "-m", *map(str, command)], check=True)


p = argparse.ArgumentParser()
p.add_argument("--model", default="openai-community/gpt2")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = p.parse_args()
model = ["--model", args.model]
runs, results = Path("runs"), Path("results/runs")

if not Path("data/test.jsonl").exists():
    run("debias.data")
if not (results / "base.json").exists():
    run("debias.evaluate", *model, "--out", results / "base.json")

for seed in args.seeds:
    finetuned = runs / f"s{seed}_finetuned"
    for name in ("finetuned", "none", "random", "ar2", "random_short", "ar2_short"):
        out = runs / f"s{seed}_{name}"
        if not (out / "training.json").exists():
            if name == "finetuned":
                stage = ["finetune"]
            else:
                stage = ["unlearn", "--adapter", finetuned, "--policy", name.removesuffix("_short")]
            if name.endswith("_short"):      # a small budget, where choosing well should matter most
                stage += ["--steps", 40]
            run("debias.train", *stage, *model, "--seed", seed, "--out", out)
        result = results / f"s{seed}_{name}.json"
        if not result.exists():
            run("debias.evaluate", *model, "--adapter", out, "--out", result)
