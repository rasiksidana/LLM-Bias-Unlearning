"""Policies that choose which professions to unlearn at each step.

Each profession is an arm. Pulling it trains on prompts about that profession, and the reward is
how much bias the model still showed on them. Training lowers the bias, so rewards drift and a
normal bandit's average of old rewards would be out of date. AR2Bandit predicts the next reward
of an arm from its last two rewards instead:

    next = c + a * last + b * second_last
"""
import numpy as np


class RandomPolicy:
    def __init__(self, n_arms, seed=0):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)

    def select(self, k):
        return self.rng.choice(self.n_arms, size=k, replace=False).tolist()

    def update(self, arm, reward):
        pass


class AR2Bandit:
    def __init__(self, n_arms, seed=0, explore=1.0, forget=0.99, ridge=1.0):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.explore = explore
        self.forget = forget
        self.history = [[] for _ in range(n_arms)]
        self.last_pull = np.zeros(n_arms)
        self.pulls = 0
        # Ridge regression shared by all arms. It starts from "next = last" until data says otherwise.
        self.A = ridge * np.eye(3)
        self.b = ridge * np.array([0.0, 1.0, 0.0])
        self.error = 0.0     # running mean of squared prediction errors
        self.n_errors = 0

    @property
    def coefficients(self):
        return np.linalg.solve(self.A, self.b)

    def predict(self, arm):
        last, before = self.history[arm][-1], self.history[arm][-2]
        return float(self.coefficients @ [1.0, last, before])

    def scores(self):
        """Predicted bias plus a bonus that grows the longer an arm has not been checked."""
        sigma = np.sqrt(self.error)
        out = np.full(self.n_arms, np.inf)      # arms with under two rewards go first
        for arm in range(self.n_arms):
            if len(self.history[arm]) >= 2:
                waited = (self.pulls - self.last_pull[arm]) / self.n_arms
                out[arm] = self.predict(arm) + self.explore * sigma * np.sqrt(waited)
        return out

    def select(self, k):
        ties = self.rng.random(self.n_arms)
        order = np.lexsort((ties, -self.scores()))
        return order[:k].tolist()

    def update(self, arm, reward):
        past = self.history[arm]
        if len(past) >= 2:
            x = np.array([1.0, past[-1], past[-2]])
            miss = reward - self.predict(arm)
            self.n_errors += 1
            self.error += (miss ** 2 - self.error) / min(self.n_errors, 100)
            self.A = self.forget * self.A + np.outer(x, x)
            self.b = self.forget * self.b + reward * x
        past.append(float(reward))
        self.pulls += 1
        self.last_pull[arm] = self.pulls


POLICIES = {"ar2": AR2Bandit, "random": RandomPolicy}
