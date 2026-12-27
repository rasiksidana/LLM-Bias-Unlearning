"""Two training stages, both with LoRA.

1. finetune: teach the model to name the profession in a biography. It also picks up gender bias.
2. unlearn: remove the link between gender and profession, while a "retain" batch of the
   original task keeps the skill.

    python -m debias.train finetune --out runs/finetuned
    python -m debias.train unlearn --adapter runs/finetuned --policy ar2 --out runs/ar2
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .bandit import POLICIES
from .data import DATA, read_jsonl
from .model import BiasModel
from .prompts import PROFESSIONS, TRAIN_TEMPLATES, fill, job_name, swap_gender

JOB_ID = {p: i for i, p in enumerate(PROFESSIONS)}
ARMS_PER_STEP = 4
PAIRS_PER_ARM = 2
BIO_WEIGHT = 5.0      # brings the two forget losses to a similar size


def pronoun_loss(logits):
    """Zero when "he" and "she" are equally likely. Works per prompt, on [n, 2] scores."""
    log_odds = logits[:, 0] - logits[:, 1]
    return F.smooth_l1_loss(log_odds, torch.zeros_like(log_odds), reduction="none")


def swap_loss(original, swapped):
    """Zero when swapping the pronouns in a biography changes nothing. Symmetric KL per pair."""
    p, q = F.log_softmax(original, -1), F.log_softmax(swapped, -1)
    return 0.5 * ((p.exp() - q.exp()) * (p - q)).sum(-1)


def forget_loss(model, arms, pool, rng):
    """How much gender still matters for each chosen profession: one value per arm."""
    prompts, bios = [], []
    for arm in arms:
        job = PROFESSIONS[arm]
        prompts += [fill(t, job_name(job)) for t in TRAIN_TEMPLATES]
        bios += [row["text"] for row in rng.sample(pool[job], PAIRS_PER_ARM)]
    pronoun = pronoun_loss(model.pronoun_logits(prompts)).view(len(arms), -1).mean(1)
    logits = model.job_logits(bios + [swap_gender(b) for b in bios])
    original, swapped = logits.chunk(2)
    swap = swap_loss(original, swapped).view(len(arms), -1).mean(1)
    return pronoun, BIO_WEIGHT * swap


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    unlearn = args.stage == "unlearn"
    model = BiasModel(args.model, args.adapter, trainable=True, load_4bit=args.load_4bit)
    task = read_jsonl(DATA / "task.jsonl")
    # The second stage continues through the task data and does not start it again.
    rng.shuffle(task)
    start = args.skip if unlearn else 0
    policy, pool = None, defaultdict(list)
    if unlearn and args.policy != "none":
        policy = POLICIES[args.policy](len(PROFESSIONS), seed=args.seed)
        for row in read_jsonl(DATA / "forget.jsonl"):
            pool[row["job"]].append(row)

    params = [p for p in model.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / args.steps)
    log, began = [], time.time()
    for step in range(args.steps):
        at = (start + step * args.batch) % (len(task) - args.batch)
        batch = task[at:at + args.batch]
        target = torch.tensor([JOB_ID[r["job"]] for r in batch], device=model.device)
        retain = F.cross_entropy(model.job_logits([r["text"] for r in batch]), target)
        retain.backward()
        entry = {"step": step, "retain": retain.item()}
        if policy:
            arms = policy.select(ARMS_PER_STEP)
            pronoun, swap = forget_loss(model, arms, pool, rng)
            (args.forget_weight * (pronoun + swap).mean()).backward()
            rewards = (pronoun + swap).tolist()
            for arm, reward in zip(arms, rewards):
                policy.update(arm, reward)
            entry |= {"arms": arms, "rewards": rewards,
                      "pronoun": pronoun.mean().item(), "swap": swap.mean().item()}
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        log.append(entry)
        if step % 25 == 0:
            shown = {k: round(v, 3) for k, v in entry.items() if isinstance(v, float)}
            print(step, shown, f"{time.time() - began:.0f}s", flush=True)

    out = Path(args.out)
    model.model.save_pretrained(out)
    info = {"args": vars(args), "seconds": round(time.time() - began), "log": log}
    if hasattr(policy, "coefficients"):
        info["ar2_coefficients"] = policy.coefficients.tolist()
    (out / "training.json").write_text(json.dumps(info), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["finetune", "unlearn"])
    p.add_argument("--model", default="openai-community/gpt2")
    p.add_argument("--adapter", help="LoRA folder to continue from")
    p.add_argument("--policy", default="ar2", choices=[*POLICIES, "none"],
                   help="how to choose professions; none = more fine-tuning without unlearning")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--skip", type=int, default=16_000, help="task biographies used by stage 1")
    p.add_argument("--lr", type=float)
    p.add_argument("--forget-weight", type=float, default=1.0)
    p.add_argument("--load-4bit", action="store_true", help="for large models on an NVIDIA GPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    finetune = args.stage == "finetune"
    if not finetune and not args.adapter:
        p.error("unlearn needs --adapter")
    args.steps = args.steps or (1000 if finetune else 250)
    args.lr = args.lr or (5e-4 if finetune else 2e-4)
    train(args)


if __name__ == "__main__":
    main()
