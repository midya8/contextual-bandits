"""Bandit agents. Every agent exposes choose(x, rng) and update(a, x, r)."""
import numpy as np


class EpsilonGreedy:
    """Ridge regression per arm, greedy on the prediction with probability
    1 - eps and uniform over arms otherwise."""

    def __init__(self, k, d, eps=0.1, lam=1e-3):
        self.k, self.d = k, d
        self.eps, self.lam = eps, lam
        self.reset()

    def reset(self):
        self.A = np.array([self.lam * np.eye(self.d) for _ in range(self.k)])
        self.b = np.zeros((self.k, self.d))
        self.n = np.zeros(self.k)

    def choose(self, x, rng):
        if rng.random() < self.eps:
            return int(rng.integers(self.k))
        preds = np.array([self.b[a] @ np.linalg.solve(self.A[a], x)
                          for a in range(self.k)])
        return int(np.argmax(preds))

    def update(self, a, x, r):
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
        self.n[a] += 1


class UCB1:
    """Classic UCB1 on context-free arms."""

    def __init__(self, k):
        self.k = k
        self.reset()

    def reset(self):
        self.counts = np.zeros(self.k)
        self.means = np.zeros(self.k)

    def choose(self, x, rng):
        t = self.counts.sum()
        if t < self.k:
            return int(t)
        bonus = np.sqrt(2.0 * np.log(t) / self.counts)
        return int(np.argmax(self.means + bonus))

    def update(self, a, x, r):
        self.counts[a] += 1
        self.means[a] += (r - self.means[a]) / self.counts[a]


class LinUCB:
    """Disjoint LinUCB (Li et al. 2010): one ridge posterior per arm, choose
    by upper confidence bound theta . x + alpha * sqrt(x' A^-1 x)."""

    def __init__(self, k, d, alpha=0.5, lam=1e-3):
        self.k, self.d = k, d
        self.alpha, self.lam = alpha, lam
        self.reset()

    def reset(self):
        self.A = np.array([self.lam * np.eye(self.d) for _ in range(self.k)])
        self.b = np.zeros((self.k, self.d))

    def choose(self, x, rng):
        best, best_score = 0, -np.inf
        for a in range(self.k):
            Ainv_x = np.linalg.solve(self.A[a], x)
            score = self.b[a] @ Ainv_x + self.alpha * np.sqrt(x @ Ainv_x)
            if score > best_score:
                best, best_score = a, score
        return best

    def update(self, a, x, r):
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x


class LinearThompson:
    """Thompson sampling for linear bandits, the Agrawal and Goyal variant:
    sample theta tilde ~ N(mu, v^2 A^-1) per arm and act greedily on it."""

    def __init__(self, k, d, v=0.5, lam=1e-3):
        self.k, self.d = k, d
        self.v, self.lam = v, lam
        self.reset()

    def reset(self):
        self.A = np.array([self.lam * np.eye(self.d) for _ in range(self.k)])
        self.b = np.zeros((self.k, self.d))

    def choose(self, x, rng):
        best, best_score = 0, -np.inf
        for a in range(self.k):
            Ainv = np.linalg.inv(self.A[a])
            mu = Ainv @ self.b[a]
            theta_tilde = rng.multivariate_normal(mu, self.v ** 2 * Ainv)
            score = x @ theta_tilde
            if score > best_score:
                best, best_score = a, score
        return best

    def update(self, a, x, r):
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
