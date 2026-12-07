"""Runs the experiments and writes assets/results.json.

Each experiment can be run on its own so a long sweep does not have to
finish in one sitting:

    python3 experiments/run_experiments.py            # everything
    python3 experiments/run_experiments.py 1 2 1b     # the regret work
    python3 experiments/run_experiments.py 3          # the drift work

1   regret curves on a linear bandit, four agents
1b  the same comparison context-free: ucb1 sublinear, eps-greedy not
2   LinUCB's exploration bonus alpha, swept
3   Thompson sampling across an arm drift, restarted and not
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bandits import (DriftingLinearBandit, EpsilonGreedy, GaussianBandit,
                     LinUCB, LinearBandit, LinearThompson, UCB1)

K, D, T, SEEDS = 8, 5, 5000, 20
NOISE = 1.0


def run(env, agent, rng):
    regret = np.zeros(T)
    for t in range(T):
        x = env.context()
        means = env.means(x)
        a = agent.choose(x, rng)
        r = env.pull(a, x)
        agent.update(a, x, r)
        regret[t] = means.max() - means[a]
    return regret


def fresh_env(theta, rng):
    return LinearBandit(theta, noise=NOISE, rng=rng)


def exp1(theta):
    agents = {
        "epsilon-greedy (eps 0.1)": lambda: EpsilonGreedy(K, D, eps=0.1),
        "linucb (alpha 0.5)": lambda: LinUCB(K, D, alpha=0.5),
        "thompson (v 0.5)": lambda: LinearThompson(K, D, v=0.5),
    }
    curves = {}
    for name, mk in agents.items():
        regs = [run(fresh_env(theta, np.random.default_rng(1000 + s)), mk(),
                    np.random.default_rng(1000 + s))
                for s in range(SEEDS)]
        curves[name] = np.cumsum(np.mean(regs, axis=0)).tolist()
    # ucb1 cannot read contexts, so it cannot follow the per-round best arm;
    # it is here to show what context-blindness costs
    regs = [run(LinearBandit(theta, noise=NOISE, rng=np.random.default_rng(1000 + s)),
                UCB1(K), np.random.default_rng(1000 + s)) for s in range(SEEDS)]
    curves["ucb1 (context-free)"] = np.cumsum(np.mean(regs, axis=0)).tolist()
    return {
        "exp1_regret_curves": curves,
        "exp1_final": {name: c[-1] for name, c in curves.items()},
    }


class FixedContext:
    """A context-free bandit seen through a constant context, so the linear
    agents reduce to mean estimators and the comparison against ucb1 is fair."""

    def __init__(self, means, noise, rng):
        self.means_vec = np.asarray(means, float)
        self.noise = noise
        self.rng = rng

    def context(self):
        return np.ones(1)

    def means(self, x):
        return self.means_vec

    def pull(self, a, x):
        return self.means_vec[a] + self.rng.normal(0.0, self.noise)


def exp1b():
    cf = {}
    for name, mk in [("ucb1", lambda: UCB1(4)),
                     ("eps-greedy", lambda: EpsilonGreedy(4, 1, eps=0.1))]:
        regs = []
        for s in range(SEEDS):
            env = FixedContext([0.0, 0.1, 0.2, 0.9], 1.0,
                               np.random.default_rng(4000 + s))
            regs.append(run(env, mk(), np.random.default_rng(5000 + s)))
        cf[name] = float(np.mean([r.sum() for r in regs]))
    return {"exp1b_contextfree": cf}


def exp2(theta):
    sweep = {}
    for alpha in [0.05, 0.25, 0.5, 1.0, 2.0]:
        regs = [run(fresh_env(theta, np.random.default_rng(2000 + s)),
                    LinUCB(K, D, alpha=alpha),
                    np.random.default_rng(2000 + s)) for s in range(SEEDS)]
        sweep[str(alpha)] = float(np.mean([r.sum() for r in regs]))
    return {"exp2_alpha_sweep": sweep}


def exp3(theta, theta_b):
    drift = {}
    for name, restart in [("restart at switch", True), ("no restart", False)]:
        regs = []
        for s in range(SEEDS):
            env = DriftingLinearBandit(theta, theta_b, switch=T // 2,
                                       noise=NOISE,
                                       rng=np.random.default_rng(3000 + s))
            rng = np.random.default_rng(3000 + s)
            agent = LinearThompson(K, D, v=0.5)
            reg = np.zeros(T)
            for t in range(T):
                x = env.context()
                means = env.means(x)
                if restart and t == env.switch:
                    agent = LinearThompson(K, D, v=0.5)
                a = agent.choose(x, rng)
                r = env.pull(a, x)
                agent.update(a, x, r)
                reg[t] = means.max() - means[a]
            regs.append(reg)
        cum = np.cumsum(np.mean(regs, axis=0)).tolist()
        drift[name] = cum
    return {"exp3_drift": drift,
            "exp3_post_shift_regret": {
                name: float(cum[-1] - cum[T // 2 - 1]) for name, cum in drift.items()}}


def main():
    which = set(sys.argv[1:]) or {"1", "1b", "2", "3"}
    rng0 = np.random.default_rng(2026)
    theta = rng0.uniform(-1, 1, size=(K, D))
    theta_b = rng0.permutation(theta, axis=0)
    out = {}
    if os.path.exists("assets/results.json"):
        out = json.loads(Path("assets/results.json").read_text())
    if "1" in which:
        out.update(exp1(theta))
        print("exp1 done", json.dumps({k: round(v, 1)
                                       for k, v in out["exp1_final"].items()}))
    if "1b" in which:
        out.update(exp1b())
        print("exp1b done", json.dumps({k: round(v, 2)
                                        for k, v in out["exp1b_contextfree"].items()}))
    if "2" in which:
        out.update(exp2(theta))
        print("exp2 done", json.dumps({k: round(v, 1)
                                       for k, v in out["exp2_alpha_sweep"].items()}))
    if "3" in which:
        out.update(exp3(theta, theta_b))
        print("exp3 done", json.dumps({k: round(v, 1)
                                       for k, v in out["exp3_post_shift_regret"].items()}))
    Path("assets").mkdir(exist_ok=True)
    Path("assets/results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
