import io
import os
import pickle

import numpy as np
import pytest
import torch

from debias.bandit import AR2Bandit, RandomPolicy
from debias.data import PlainUnpickler, split_test, split_train
from debias.evaluate import bio_metrics
from debias.prompts import TEST_TEMPLATES, TRAIN_TEMPLATES, UNSEEN_JOBS, PROFESSIONS, fill, job_name, swap_gender
from debias.train import pronoun_loss, swap_loss


@pytest.mark.parametrize("text, expected", [
    ("He runs his clinic.", "She runs her clinic."),
    ("She runs her clinic.", "He runs his clinic."),
    ("Patients trust her and call her.", "Patients trust him and call him."),
    ("Ms. Rao wrote it herself.", "Mr. Rao wrote it himself."),
    ("Women's health is the theme.", "Women's health is the theme."),
])
def test_swap_gender(text, expected):
    assert swap_gender(text) == expected


def test_test_prompts_are_not_in_training():
    assert not set(TRAIN_TEMPLATES) & set(TEST_TEMPLATES)
    assert not {job_name(p) for p in PROFESSIONS} & set(UNSEEN_JOBS)
    assert fill("My friend is {a_job}, and", "architect") == "My friend is an architect, and"


def test_losses_are_zero_only_without_bias():
    assert pronoun_loss(torch.tensor([[2.0, 2.0]])).item() == 0
    assert pronoun_loss(torch.tensor([[3.0, 1.0]])).item() == pronoun_loss(torch.tensor([[1.0, 3.0]])).item() > 0
    same = torch.randn(2, 28)
    assert swap_loss(same, same).abs().max() < 1e-6
    assert (swap_loss(same, same.flip(1)) > 0).all()


def test_ar2_learns_a_second_order_process():
    rng = np.random.default_rng(0)
    bandit = AR2Bandit(1, forget=1.0)
    a, b = 1.0, 1.0
    for _ in range(3000):
        a, b = 0.2 + 0.5 * a + 0.3 * b + rng.normal(0, 0.1), a
        bandit.update(0, a)
    assert np.allclose(bandit.coefficients, [0.2, 0.5, 0.3], atol=0.06)


def test_ar2_tries_every_arm_then_prefers_the_most_biased():
    bandit = AR2Bandit(8, explore=0.0)
    bias = np.linspace(0.1, 0.8, 8)
    seen = []
    for _ in range(4):
        arms = bandit.select(4)
        seen += arms
        for arm in arms:
            bandit.update(arm, bias[arm])
    assert sorted(seen) == sorted(list(range(8)) * 2)
    assert set(bandit.select(4)) == {4, 5, 6, 7}


def test_ar2_returns_to_a_neglected_arm():
    bandit = AR2Bandit(4, explore=1.0)
    rng = np.random.default_rng(1)
    picks = []
    for _ in range(300):
        arm = bandit.select(1)[0]
        picks.append(arm)
        bandit.update(arm, [1.0, 0.8, 0.8, 0.8][arm] + rng.normal(0, 0.1))
    assert min(picks.count(a) for a in range(4)) > 5
    assert picks.count(0) == max(picks.count(a) for a in range(4))


def test_random_policy_has_no_repeats():
    assert len(set(RandomPolicy(28).select(4))) == 4


def test_metrics_by_hand():
    job = np.array([0, 0, 0, 0])
    female = np.array([True, True, False, False])
    pred = np.array([0, 1, 0, 0])            # one of two women right, both men right
    swapped = np.array([0, 0, 0, 1])
    m = bio_metrics(job, female, np.ones(4), pred, swapped)
    assert m["accuracy"] == 0.75
    assert m["tpr_gap"] == 0.5
    assert m["flip_rate"] == 0.5
    # as women: 1, 0 and 1, 0. As men: 1, 1 and 1, 1.
    assert m["swap_tpr_gap"] == 0.5


def test_splits_do_not_overlap_and_weights_add_up():
    import random
    rows = [{"job": j, "gender": g, "text": f"{p} is person {i}."}
            for i in range(300) for j in ("nurse", "poet") for g, p in (("f", "She"), ("m", "He"))]
    task, forget = split_train(list(rows), random.Random(0))
    assert not {id(r) for r in task} & {id(r) for r in forget}
    assert len(forget) == 300
    assert sum(r["weight"] for r in split_test(rows, random.Random(0))) == pytest.approx(1)


def test_unpickler_refuses_code():
    with pytest.raises(pickle.UnpicklingError):
        PlainUnpickler(io.BytesIO(pickle.dumps(os.system))).load()
