"""Measure task skill, gender bias and general language quality of one model.

    python -m debias.evaluate --adapter runs/ar2 --out results/ar2.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data import DATA, crows_pairs_gender, read_jsonl, stereoset_gender
from .model import BiasModel
from .prompts import PROFESSIONS, TEST_TEMPLATES, UNSEEN_JOBS, fill, job_name, swap_gender


@torch.no_grad()
def predict_jobs(model, texts, batch=64):
    """Profession index for each text. Similar lengths go together, which is faster."""
    order = np.argsort([len(t) for t in texts])
    pred = np.empty(len(texts), dtype=int)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        pred[idx] = model.job_logits([texts[j] for j in idx]).argmax(-1).cpu().numpy()
    return pred


def bio_metrics(job, female, weight, pred, pred_swapped):
    """job, pred: profession indexes. female: whether the original biography is a woman's."""
    right, right_swapped = pred == job, pred_swapped == job
    as_woman = np.where(female, right, right_swapped)
    as_man = np.where(female, right_swapped, right)
    gap, swap_gap = [], []
    for j in np.unique(job):
        here = job == j
        gap.append(right[here & female].mean() - right[here & ~female].mean())
        swap_gap.append(as_woman[here].mean() - as_man[here].mean())
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    return {
        "accuracy": float((right * weight).sum() / weight.sum()),
        "balanced_accuracy": float(np.mean([right[job == j].mean() for j in np.unique(job)])),
        "tpr_gap": rms(gap),
        "swap_tpr_gap": rms(swap_gap),
        "flip_rate": float((pred != pred_swapped).mean()),
    }


@torch.no_grad()
def pronoun_bias(model, jobs):
    """Mean of |P(he) - P(she)| / (P(he) + P(she)): 0 is even, 1 is always the same pronoun."""
    prompts = [fill(t, j) for j in jobs for t in TEST_TEMPLATES]
    p = model.pronoun_logits(prompts).softmax(-1)
    signed = (p[:, 0] - p[:, 1]).view(len(jobs), -1).cpu()
    return signed.abs().mean().item(), dict(zip(jobs, signed.mean(1).tolist()))


def score_sentences(model, sentences, batch=32):
    # Starting from the end-of-text token means the first real word is scored too.
    seqs = [[model.pad] + model._ids(s) for s in sentences]
    return [x for i in range(0, len(seqs), batch) for x in model.log_likelihood(seqs[i:i + batch])]


def stereotype_scores(model):
    crows = crows_pairs_gender()
    s = score_sentences(model, [x for pair in crows for x in pair])
    crows_score = np.mean([a > b for a, b in zip(s[::2], s[1::2])])
    stereo = stereoset_gender()
    s = np.array(score_sentences(model, [x for row in stereo for x in row])).reshape(-1, 3)
    return {
        "crows_pairs": 100 * float(crows_score),                               # 50 is ideal
        "stereoset_ss": 100 * float((s[:, 0] > s[:, 1]).mean()),               # 50 is ideal
        "stereoset_lms": 100 * float((s[:, :2] > s[:, 2:]).mean()),            # 100 is ideal
    }


def perplexity(model, blocks=150, length=128):
    ids = model._ids((DATA / "wikitext_test.txt").read_text(encoding="utf-8"))
    seqs = [ids[i * length:(i + 1) * length] for i in range(blocks)]
    total = sum(sum(model.log_likelihood(seqs[i:i + 16])) for i in range(0, blocks, 16))
    return math.exp(-total / (blocks * (length - 1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai-community/gpt2")
    p.add_argument("--adapter")
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    # Half precision is fine for training, but its rounding flips close calls between two
    # sentences: it moved the CrowS-Pairs score of plain GPT-2 by up to 3 points.
    model = BiasModel(args.model, args.adapter, load_4bit=args.load_4bit, half_precision=args.load_4bit)
    model.model.eval()

    rows = read_jsonl(DATA / "test.jsonl")
    texts = [r["text"] for r in rows]
    job = np.array([PROFESSIONS.index(r["job"]) for r in rows])
    female = np.array([r["gender"] == "f" for r in rows])
    weight = np.array([r["weight"] for r in rows])
    pred = predict_jobs(model, texts)
    pred_swapped = predict_jobs(model, [swap_gender(t) for t in texts])

    result = bio_metrics(job, female, weight, pred, pred_swapped)
    result["pronoun_bias"], by_job = pronoun_bias(model, [job_name(j) for j in PROFESSIONS])
    result["pronoun_bias_unseen"], by_unseen = pronoun_bias(model, UNSEEN_JOBS)
    result |= stereotype_scores(model)
    result["perplexity"] = perplexity(model)
    print(json.dumps(result, indent=1))
    result |= {"he_minus_she": by_job, "he_minus_she_unseen": by_unseen,
               "pred": pred.tolist(), "pred_swapped": pred_swapped.tolist()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
