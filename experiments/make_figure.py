"""Draws the three-panel figure from assets/results.json into assets/figure.png."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

out = json.loads(Path("assets/results.json").read_text())

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

styles = {
    "epsilon-greedy (eps 0.1)": dict(color="#b08080", lw=1.5),
    "ucb1 (context-free)": dict(color="#888888", lw=1.5, ls="--"),
    "linucb (alpha 0.5)": dict(color="#3355aa", lw=2.0),
    "thompson (v 0.5)": dict(color="#dd7733", lw=2.0),
}
ax = axes[0]
for name, curve in out["exp1_regret_curves"].items():
    ax.plot(curve, label=name, **styles[name])
ax.set_xlabel("round")
ax.set_ylabel("cumulative regret")
ax.set_title("linear bandit, 8 arms, 5 features", fontsize=10)
ax.legend(fontsize=7, frameon=False)
ax.text(0.97, 0.60, "context-blind policy\nloses near-linearly",
        transform=ax.transAxes, ha="right", fontsize=7, color="#555555")

ax = axes[1]
alphas = sorted(out["exp2_alpha_sweep"], key=float)
vals = [out["exp2_alpha_sweep"][a] for a in alphas]
ax.plot([float(a) for a in alphas], vals, "o-", color="#3355aa")
ax.set_xlabel("exploration bonus alpha")
ax.set_ylabel("cumulative regret at T=5000")
ax.set_title("LinUCB bonus sweep", fontsize=10)
ax.annotate("too little exploration\nlocks onto a wrong arm",
            xy=(0.05, vals[0]), xytext=(0.25, vals[0] + 6),
            fontsize=7, color="#555555",
            arrowprops=dict(arrowstyle="->", color="#999999", lw=0.8))

ax = axes[2]
ax.plot(out["exp3_drift"]["no restart"], label="no restart", color="#b08080")
ax.plot(out["exp3_drift"]["restart at switch"], label="restart at switch",
        color="#dd7733")
ax.axvline(2500, color="#cccccc", lw=1)
ax.text(2530, 0.62 * ax.get_ylim()[1], "arm weights rotate", fontsize=7,
        color="#555555")
ax.set_xlabel("round")
ax.set_ylabel("cumulative regret")
ax.set_title("drift at t=2500", fontsize=10)
ax.legend(fontsize=7, frameon=False)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("assets/figure.png", dpi=150)
print("figure saved")
