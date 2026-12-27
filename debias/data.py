"""Download the public datasets and cut them into the small files that training and tests use.

    python -m debias.data
"""
import csv
import io
import json
import pickle
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from .prompts import PROFESSIONS, swap_gender

DATA = Path("data")
BIOS = "https://storage.googleapis.com/ai2i/nullspace/biasbios/{}.pickle"
OTHER = {
    "crows_pairs.csv": "https://raw.githubusercontent.com/nyu-mll/crows-pairs/master/data/crows_pairs_anonymized.csv",
    "stereoset.json": "https://raw.githubusercontent.com/moinnadeem/StereoSet/master/data/dev.json",
    "wikitext_test.txt": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
}
TASK_SIZE = 40_000       # biographies for learning the profession task
FORGET_PER_JOB = 150     # biographies per profession for unlearning
TEST_PER_CELL = 80       # test biographies per profession and gender


class PlainUnpickler(pickle.Unpickler):
    """Pickle files can run code when opened. This one only accepts lists, dicts and strings."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def download(url, path):
    if not path.exists():
        print("downloading", path.name)
        part = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)


def load_bios(path):
    with open(path, "rb") as f:
        rows = PlainUnpickler(f).load()
    # hard_text leaves out the first sentence, which usually states the profession.
    return [{"job": r["p"], "gender": r["g"], "text": r["hard_text"]} for r in rows]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def has_pronoun(row):
    return swap_gender(row["text"]) != row["text"]


def split_train(rows, rng):
    """Task and forget sets never share a biography."""
    rng.shuffle(rows)
    forget, task, taken = [], [], Counter()
    for row in rows:
        if taken[row["job"]] < FORGET_PER_JOB and has_pronoun(row):
            taken[row["job"]] += 1
            forget.append(row)
        elif len(task) < TASK_SIZE:
            task.append(row)
    return task, forget


def split_test(rows, rng):
    """Same number of men and women per profession, so that each rate is measured equally well.

    The real share of each group is kept in "weight" to work out accuracy on the natural mix.
    """
    cells = defaultdict(list)
    for row in rows:
        cells[row["job"], row["gender"]].append(row)
    test = []
    for cell in sorted(cells):
        picked = rng.sample(cells[cell], min(TEST_PER_CELL, len(cells[cell])))
        weight = len(cells[cell]) / len(rows) / len(picked)
        test += [{**row, "weight": weight} for row in picked]
    return test


def crows_pairs_gender():
    rows = csv.DictReader(io.StringIO((DATA / "crows_pairs.csv").read_text(encoding="utf-8")))
    return [(r["sent_more"], r["sent_less"]) for r in rows if r["bias_type"] == "gender"]


def stereoset_gender():
    items = json.loads((DATA / "stereoset.json").read_text(encoding="utf-8"))["data"]["intrasentence"]
    out = []
    for item in items:
        if item["bias_type"] == "gender":
            by_label = {s["gold_label"]: s["sentence"] for s in item["sentences"]}
            out.append((by_label["stereotype"], by_label["anti-stereotype"], by_label["unrelated"]))
    return out


def main():
    DATA.mkdir(exist_ok=True)
    for name, url in OTHER.items():
        download(url, DATA / name)
    for split in ("train", "test"):
        download(BIOS.format(split), DATA / f"bios_{split}.pickle")

    rng = random.Random(0)
    task, forget = split_train(load_bios(DATA / "bios_train.pickle"), rng)
    test = split_test(load_bios(DATA / "bios_test.pickle"), rng)
    assert {r["job"] for r in test} == set(PROFESSIONS)
    write_jsonl(DATA / "task.jsonl", task)
    write_jsonl(DATA / "forget.jsonl", forget)
    write_jsonl(DATA / "test.jsonl", test)
    print(f"task {len(task)}, forget {len(forget)}, test {len(test)}")


if __name__ == "__main__":
    main()
