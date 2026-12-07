"""Bandit environments. All rewards are Gaussian; the best arm each round is
computed against the same context the agent sees, so regret is the gap between
the reward the agent got and the reward the best arm would have given."""
import numpy as np


class LinearBandit:
    """k arms with fixed weight vectors theta_a; each round draws a context
    x ~ N(0, I_d) and reward[a] = x . theta_a + noise."""

    def __init__(self, theta, noise=0.3, rng=None):
        theta = np.asarray(theta, dtype=float)
        self.theta = theta                  # shape (k, d)
        self.k, self.d = theta.shape
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()

    def context(self):
        return self.rng.standard_normal(self.d)

    def means(self, x):
        return self.theta @ x

    def pull(self, a, x):
        return self.theta[a] @ x + self.rng.normal(0.0, self.noise)


class GaussianBandit:
    """Context-free arms with fixed means, for the UCB1 baseline."""

    def __init__(self, means, noise=1.0, rng=None):
        self.means_vec = np.asarray(means, dtype=float)
        self.k = len(self.means_vec)
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()

    def context(self):
        return None

    def means(self, x):
        return self.means_vec

    def pull(self, a, x):
        return self.means_vec[a] + self.rng.normal(0.0, self.noise)


class DriftingLinearBandit:
    """A LinearBandit whose arm weights rotate to a second set halfway
    through, so an agent that stops exploring keeps pulling stale arms."""

    def __init__(self, theta_a, theta_b, switch=2500, noise=0.3, rng=None):
        self.theta_a = np.asarray(theta_a, dtype=float)
        self.theta_b = np.asarray(theta_b, dtype=float)
        self.k, self.d = self.theta_a.shape
        self.switch = switch
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()
        self.t = 0

    def context(self):
        return self.rng.standard_normal(self.d)

    def _theta(self):
        return self.theta_b if self.t >= self.switch else self.theta_a

    def means(self, x):
        return self._theta() @ x

    def pull(self, a, x):
        r = self._theta()[a] @ x + self.rng.normal(0.0, self.noise)
        self.t += 1
        return r
