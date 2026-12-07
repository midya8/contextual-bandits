# contextual-bandits

Contextual bandits in NumPy: LinUCB, Thompson sampling for linear bandits, and
the baselines they get measured against. The question the experiments answer is
what exploration is worth, in cumulative regret, and what happens when the
bandit stops paying attention.

## What is here

- `bandits/agents.py`: epsilon-greedy (ridge per arm), UCB1,
  disjoint LinUCB (Li et al. 2010) and linear Thompson sampling in the
  Agrawal-Goyal form, which samples one theta tilde per arm from
  N(mu, v^2 A^-1) and acts greedily on it.
- `bandits/envs.py`: a linear bandit, a context-free Gaussian bandit, and a
  drifting variant whose arm weights rotate halfway through.

## Install and quickstart

    pip install .

Requires NumPy and Python 3.10+.

    from bandits import LinearBandit, LinUCB

    env = LinearBandit(theta, noise=0.3)
    agent = LinUCB(k=8, d=5, alpha=0.5)
    for t in range(5000):
        x = env.context()
        a = agent.choose(x, rng)
        agent.update(a, x, env.pull(a, x))

## Results

All numbers average 20 seeds at T = 5000; scripts are in `experiments/`,
numbers in `assets/results.json`.

Regret on an 8-arm, 5-feature linear bandit with unit noise:

| agent | cumulative regret |
|-------|-------------------|
| LinUCB, alpha 0.5 | 224 |
| Thompson, v 0.5 | 265 |
| epsilon-greedy, eps 0.1 | 899 |
| UCB1, context-free | 7178 |

The last row is the interesting one: UCB1 is a fine algorithm that never sees
the context, so it cannot follow the per-round best arm and loses almost
linearly. Context-blindness costs 30 times what imperfect exploration costs.

The alpha sweep on LinUCB shows the expected shape but a shallow one: alpha
0.05 lands at 241, the best value (0.5) at 220, alpha 2.0 at 228. When arm
gaps are large relative to noise, most of the regret is the first few hundred
rounds and the bonus size matters less than textbooks suggest.

Drift, arm weights rotating at t = 2500, Thompson with v 0.5: regret after
the switch is 2453 if the agent keeps its posterior and 238 if it restarts.
The stale posterior is the whole problem; a fresh one re-learns in a few
hundred rounds.

## Tests

    python -m pytest tests/

Eight tests: UCB1's regret rate falling with horizon and beating random,
LinUCB's bonus shrinking along an observed direction, Thompson's posterior
converging to the true weights, Thompson beating epsilon-greedy on per-step
regret, and the drift environment actually switching.

## References

- Li, Chu, Langford, Schapire (2010), "A contextual-bandit approach to
  personalized news article recommendation", WWW 2010.
- Agrawal, Goyal (2013), "Thompson sampling for contextual bandits with
  linear payoffs", ICML 2013.
- Russo et al. (2018), "A tutorial on Thompson sampling".
- Lattimore, Szepesvari (2020), Bandit Algorithms.
