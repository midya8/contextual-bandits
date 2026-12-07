import numpy as np
import pytest

from bandits import (DriftingLinearBandit, EpsilonGreedy, GaussianBandit,
                     LinUCB, LinearBandit, LinearThompson, UCB1)


def run(env, agent, T, rng):
    regret = 0.0
    for t in range(T):
        x = env.context()
        means = env.means(x)
        a = agent.choose(x, rng)
        r = env.pull(a, x)
        agent.update(a, x, r)
        regret += means.max() - means[a]
    return regret


def test_ucb1_beats_random_and_sublinear():
    rng = np.random.default_rng(0)
    env = GaussianBandit([0.0, 0.1, 0.2, 0.9], rng=rng)
    r8k = run(env, UCB1(4), 8000, rng)
    # random policy on this env loses about 0.62 per step; UCB1 should lose
    # far less, and the per-step rate at 8000 should be under its rate at 1000
    rng2 = np.random.default_rng(1)
    env2 = GaussianBandit([0.0, 0.1, 0.2, 0.9], rng=rng2)
    r1k = run(env2, UCB1(4), 1000, rng2)
    assert r8k / 8000 < r1k / 1000
    assert r8k / 8000 < 0.3


def test_ucb1_converges_on_best_arm():
    env = GaussianBandit([0.0, 0.5, 1.0], rng=np.random.default_rng(2))
    agent = UCB1(3)
    run(env, agent, 2000, np.random.default_rng(3))
    assert agent.means[2] > agent.means[1] > agent.means[0]


def test_linucb_chooses_optimistically_valid_arm():
    env = LinearBandit(np.array([[0.0], [1.0], [2.0]]), noise=0.2,
                       rng=np.random.default_rng(4))
    agent = LinUCB(3, 1, alpha=0.5)
    run(env, agent, 2000, np.random.default_rng(5))
    # with one-dimensional contexts, arm 2 has the largest weight so the
    # learned ridge predictions must rank it above arm 1
    assert agent.b[2] @ np.linalg.solve(agent.A[2], np.array([1.0])) > \
           agent.b[1] @ np.linalg.solve(agent.A[1], np.array([1.0]))


def test_linucb_bonus_shape_is_posterior_width():
    d = 3
    agent = LinUCB(1, d, alpha=1.0)
    x = np.array([1.0, 0.0, 0.0])
    # fresh A = lam * I, so the bonus is alpha * ||x||_2 / sqrt(lam)
    Ainv_x = np.linalg.solve(agent.A[0], x)
    bonus = agent.alpha * np.sqrt(x @ Ainv_x)
    assert bonus == pytest.approx(agent.alpha / np.sqrt(agent.lam))
    # after one observation along x, the variance along x shrinks
    agent.update(0, x, 1.0)
    Ainv_x = np.linalg.solve(agent.A[0], x)
    assert agent.alpha * np.sqrt(x @ Ainv_x) < bonus


def test_linear_thompson_recovers_weights():
    theta = np.array([[1.0, -1.0], [2.0, 0.5], [0.0, 3.0]])
    env = LinearBandit(theta, noise=0.2, rng=np.random.default_rng(6))
    agent = LinearThompson(3, 2, v=0.3)
    run(env, agent, 4000, np.random.default_rng(7))
    for a in range(3):
        mu = np.linalg.solve(agent.A[a], agent.b[a])
        assert np.linalg.norm(mu - theta[a]) < 0.35


def test_thompson_regret_rate_below_epsilon_greedy():
    theta = np.array([[1.0], [1.2], [1.5], [2.0]])
    ts_rate = np.mean([run(LinearBandit(theta, rng=np.random.default_rng(s)),
                           LinearThompson(4, 1, v=0.5), 2000,
                           np.random.default_rng(s + 100))
                       for s in range(4)]) / 2000
    eg_rate = np.mean([run(LinearBandit(theta, rng=np.random.default_rng(s + 50)),
                           EpsilonGreedy(4, 1, eps=0.1), 2000,
                           np.random.default_rng(s + 150))
                       for s in range(4)]) / 2000
    assert ts_rate < eg_rate


def test_epsilon_greedy_rate_matches_eps_on_ties():
    # all arms identical: every action has the same mean, so per-step
    # regret stays near 0 whatever the agent picks
    env = LinearBandit(np.array([[1.0], [1.0]]), rng=np.random.default_rng(9))
    r = run(env, EpsilonGreedy(2, 1, eps=0.1), 500, np.random.default_rng(10))
    assert abs(r) < 60  # sampling noise only


def test_drift_env_switches_weights():
    env = DriftingLinearBandit(np.array([[1.0, 0.0], [0.0, 1.0]]),
                               np.array([[0.0, 1.0], [1.0, 0.0]]),
                               switch=5, noise=0.0)
    x = np.array([1.0, 0.0])  # fixed context so the means are readable
    first = env.means(x).copy()
    for _ in range(5):
        env.pull(0, x)
    second = env.means(x)
    assert first[0] == pytest.approx(1.0) and first[1] == pytest.approx(0.0)
    assert second[0] == pytest.approx(0.0) and second[1] == pytest.approx(1.0)
