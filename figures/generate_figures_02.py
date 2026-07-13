"""
Generate figures for 02_tabular_methods.md (Part II of the RL roadmap).

Run from this directory:
    python3 generate_figures_02.py
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 11
plt.rcParams["figure.dpi"] = 150

OUT = Path(__file__).parent


# ---------------------------------------------------------------------------
# Small drawing helpers (Sutton & Barto backup-diagram primitives)
# ---------------------------------------------------------------------------
def state_node(ax, x, y, r=0.018):
    """Open circle = state."""
    ax.add_patch(plt.Circle((x, y), r, facecolor="white", edgecolor="black", linewidth=1.4, zorder=3))


def action_node(ax, x, y, s=0.024):
    """Filled square = action."""
    ax.add_patch(plt.Rectangle((x - s / 2, y - s / 2), s, s, color="black", zorder=3))


def terminal_node(ax, x, y, r=0.022):
    """Open square = terminal state."""
    ax.add_patch(plt.Rectangle((x - r, y - r), 2 * r, 2 * r, facecolor="white",
                               edgecolor="black", linewidth=1.6, zorder=3))


# ---------------------------------------------------------------------------
# 1. DP vs MC vs TD(0) backup diagrams (the canonical Sutton & Barto comparison)
# ---------------------------------------------------------------------------
def plot_dp_mc_td_backups():
    fig, axes = plt.subplots(1, 3, figsize=(14, 7))

    # ---------------- DP: full width, one level deep (shallow but broad) ------
    ax = axes[0]
    root = (0.5, 0.88)
    state_node(ax, *root, r=0.03)
    ax.text(root[0] + 0.06, root[1] + 0.02, "$s$", fontsize=14)

    action_x = [0.2, 0.5, 0.8]
    for ax_ in action_x:
        ax.plot([root[0], ax_], [root[1] - 0.03, 0.66], "k-", linewidth=1.1)
        action_node(ax, ax_, 0.64)
        # each action branches to all possible next states (full expected backup)
        for dx in (-0.09, 0.0, 0.09):
            ax.plot([ax_, ax_ + dx], [0.62, 0.44], "k-", linewidth=0.7)
            state_node(ax, ax_ + dx, 0.42)
    ax.text(0.5, 0.20, "all actions (π),\nall next states (model $P$)",
            ha="center", fontsize=10, color="darkblue")
    ax.set_title("Dynamic Programming\n(full backup, 1 step deep)", fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 1)
    ax.axis("off")

    # ---------------- MC: single trajectory to terminal (narrow + deep) -------
    ax = axes[1]
    xc = 0.5
    ys = np.linspace(0.9, 0.2, 5)  # state levels
    # alternate state / action down a single sampled path
    prev = None
    for i, y in enumerate(ys):
        state_node(ax, xc, y, r=0.026)
        if prev is not None:
            ax.plot([xc, xc], [prev - 0.026, y + 0.024], "k-", linewidth=1.3)
            action_node(ax, xc, (prev + y) / 2)
        prev = y
    ax.text(xc + 0.06, ys[0] + 0.02, "$s$", fontsize=14)
    # terminal at the bottom
    ax.plot([xc, xc], [ys[-1] - 0.026, 0.11], "k-", linewidth=1.3)
    terminal_node(ax, xc, 0.085)
    ax.text(xc + 0.06, 0.085, "$T$", fontsize=13, va="center")
    ax.text(xc - 0.30, 0.5, "one full\nsampled\nepisode", ha="center",
            fontsize=10, color="darkgreen")
    ax.set_title("Monte Carlo\n(sample backup to terminal)", fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 1)
    ax.axis("off")

    # ---------------- TD(0): single branch, one level (narrow + shallow) ------
    ax = axes[2]
    xc = 0.5
    state_node(ax, xc, 0.88, r=0.03)
    ax.text(xc + 0.06, 0.90, "$s$", fontsize=14)
    ax.plot([xc, xc], [0.85, 0.66], "k-", linewidth=1.3)
    action_node(ax, xc, 0.64)
    ax.plot([xc, xc], [0.62, 0.44], "k-", linewidth=1.3)
    state_node(ax, xc, 0.42, r=0.026)
    ax.text(xc + 0.06, 0.42, "$s'$", fontsize=13, va="center")
    # bootstrap marker: dashed line indicating we stop and use the estimate
    ax.plot([xc - 0.10, xc + 0.10], [0.34, 0.34], "--", color="crimson", linewidth=1.5)
    ax.text(xc, 0.29, "bootstrap:\nuse $V(s')$", ha="center", fontsize=10, color="crimson")
    ax.set_title("TD(0)\n(sample backup, 1 step deep)", fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 1)
    ax.axis("off")

    fig.suptitle("Backup diagrams: open circles = states, filled squares = actions, open square = terminal",
                 fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT / "02_dp_mc_td_backups.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Width / depth spectrum (the unifying 2D map)
# ---------------------------------------------------------------------------
def plot_width_depth_spectrum():
    fig, ax = plt.subplots(figsize=(9, 7))

    # Axes as arrows
    ax.annotate("", xy=(1.04, 0.0), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=(0.0, 1.04), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", lw=2))

    ax.text(0.5, -0.11, "depth of backup", ha="center", fontsize=13, fontweight="bold")
    ax.text(0.02, -0.06, "shallow\n(TD, one step)", ha="left", fontsize=9, color="gray")
    ax.text(0.98, -0.06, "deep\n(MC, full return)", ha="right", fontsize=9, color="gray")

    ax.text(-0.12, 0.5, "width of backup", va="center", rotation=90,
            fontsize=13, fontweight="bold")
    ax.text(-0.06, 0.02, "sample\n(one branch)", va="bottom", rotation=90, fontsize=9, color="gray")
    ax.text(-0.06, 0.98, "full / expected\n(all branches)", va="top", rotation=90, fontsize=9, color="gray")

    # Four corner methods (label offset clear of the marker)
    pts = {
        "Dynamic\nProgramming": (0.13, 0.88, "C0", (0, 0.11), "bottom"),
        "Exhaustive\nsearch": (0.88, 0.88, "C3", (0, 0.11), "bottom"),
        "Temporal-Difference\n(TD)": (0.13, 0.22, "C2", (0, 0.10), "bottom"),
        "Monte Carlo\n(MC)": (0.88, 0.22, "C1", (0, 0.10), "bottom"),
    }
    for name, (x, y, c, (ox, oy), va) in pts.items():
        ax.scatter([x], [y], s=380, color=c, edgecolor="black", zorder=4, alpha=0.85)
        ax.text(x + ox, y + oy, name, ha="center", va=va, fontsize=9.5, zorder=5)

    # n-step / TD(λ) live in the interior, bridging TD and MC
    ax.annotate("", xy=(0.80, 0.22), xytext=(0.21, 0.22),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="dimgray",
                                linestyle="--"))
    ax.text(0.5, 0.15, "n-step TD / TD(λ)", ha="center", fontsize=10,
            color="dimgray", style="italic")

    # Vertical bridge DP <-> exhaustive search along the "full width" top
    ax.annotate("", xy=(0.80, 0.88), xytext=(0.21, 0.88),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="dimgray",
                                linestyle="--"))
    ax.text(0.5, 0.81, "deeper full-width lookahead", ha="center", fontsize=10,
            color="dimgray", style="italic")

    ax.set_title("The space of value-update methods (Sutton & Barto, Ch. 8)", fontsize=12)
    ax.set_xlim(-0.18, 1.12)
    ax.set_ylim(-0.18, 1.12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "02_width_depth_spectrum.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Cliff walking gridworld with SARSA (safe) vs Q-learning (risky) paths
# ---------------------------------------------------------------------------
def plot_cliff_walk():
    rows, cols = 4, 12
    fig, ax = plt.subplots(figsize=(11, 4.2))

    # Draw the grid cells
    for r in range(rows):
        for c in range(cols):
            # bottom row (r = rows-1 in plot terms) holds S, cliff, G
            facecolor = "white"
            ax.add_patch(plt.Rectangle((c, rows - 1 - r), 1, 1,
                                       facecolor=facecolor, edgecolor="lightgray", linewidth=1))

    # Cliff cells: bottom row between S and G  => plot row y=0, columns 1..10
    for c in range(1, cols - 1):
        ax.add_patch(plt.Rectangle((c, 0), 1, 1, facecolor="#d9534f",
                                   edgecolor="darkred", linewidth=1, zorder=1))
    ax.text(cols / 2, 0.5, "The Cliff  (reward " + r"$-100$" + ", reset to S)",
            ha="center", va="center", fontsize=11, color="white", fontweight="bold", zorder=2)

    # Start and goal (bottom-left and bottom-right)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="#5cb85c", edgecolor="black", linewidth=1.5, zorder=1))
    ax.text(0.5, 0.5, "S", ha="center", va="center", fontsize=15, fontweight="bold", zorder=2)
    ax.add_patch(plt.Rectangle((cols - 1, 0), 1, 1, facecolor="#f0ad4e", edgecolor="black", linewidth=1.5, zorder=1))
    ax.text(cols - 0.5, 0.5, "G", ha="center", va="center", fontsize=15, fontweight="bold", zorder=2)

    # Q-learning optimal/risky path: hugs the cliff (row y=1) edge
    qx = [0.5] + [c + 0.5 for c in range(cols)] + [cols - 0.5]
    qy = [0.5] + [1.5] * cols + [0.5]
    ax.plot(qx, qy, color="C3", linewidth=3, marker="o", markersize=4,
            zorder=5, label="Q-learning (optimal, risky — hugs cliff)")

    # SARSA safe path: goes up to the top row, across, then down
    safe_x = [0.5, 0.5, 0.5] + [c + 0.5 for c in range(cols)] + [cols - 0.5, cols - 0.5, cols - 0.5]
    safe_y = [0.5, 1.5, 3.5] + [3.5] * cols + [3.5, 1.5, 0.5]
    ax.plot(safe_x, safe_y, color="C0", linewidth=3, marker="o", markersize=4,
            zorder=4, label="SARSA (safe — up and around)")

    ax.set_xlim(-0.2, cols + 0.2)
    ax.set_ylim(-0.2, rows + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Cliff Walking: SARSA learns a safe detour, Q-learning hugs the cliff edge", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=10, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "02_cliff_walk.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. SARSA vs Q-learning: reward per episode during training
# ---------------------------------------------------------------------------
def plot_sarsa_vs_qlearning():
    fig, ax = plt.subplots(figsize=(9, 5))

    rng = np.random.default_rng(0)
    episodes = np.arange(1, 501)

    # Asymptotes: SARSA ~ -25 (safe path, no falls), Q-learning ~ -45 (falls off
    # the cliff due to eps-greedy exploration hugging the edge). Classic result.
    def curve(asymptote, start, noise_scale, fall_rate):
        # exponential approach from a poor start to the asymptote
        base = asymptote + (start - asymptote) * np.exp(-episodes / 60)
        noise = rng.normal(0, noise_scale, size=episodes.shape)
        # occasional cliff falls drag the sum-of-rewards sharply down
        falls = rng.random(episodes.shape) < fall_rate
        base = base - falls * rng.uniform(40, 90, size=episodes.shape)
        return base + noise

    sarsa = curve(-25, -180, 4, 0.01)
    qlearn = curve(-45, -180, 6, 0.10)

    # light raw curves + smoothed (moving average) heavy curves
    def smooth(y, w=15):
        k = np.ones(w) / w
        return np.convolve(y, k, mode="same")

    ax.plot(episodes, sarsa, color="C0", alpha=0.18, linewidth=1)
    ax.plot(episodes, qlearn, color="C3", alpha=0.18, linewidth=1)
    ax.plot(episodes, smooth(sarsa), color="C0", linewidth=2.4, label="SARSA (safer, higher reward)")
    ax.plot(episodes, smooth(qlearn), color="C3", linewidth=2.4, label="Q-learning (risky, more negative)")

    ax.axhline(-100, color="gray", linestyle=":", linewidth=1)
    ax.text(505, -100, "single\ncliff fall", fontsize=8, color="gray", va="center")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Sum of rewards during episode")
    ax.set_title("Cliff Walking learning curves: SARSA earns more online than Q-learning", fontsize=12)
    ax.set_ylim(-160, 0)
    ax.set_xlim(0, 540)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "02_sarsa_vs_qlearning.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. n-step spectrum: backup diagrams of increasing depth
# ---------------------------------------------------------------------------
def plot_nstep_spectrum():
    fig, ax = plt.subplots(figsize=(13, 6.5))

    # column centers for n = 1, 2, 3, ..., infinity
    labels = ["$n=1$\nTD(0)", "$n=2$", "$n=3$", r"$n=\infty$" + "\nMonte Carlo"]
    centers = [0.12, 0.37, 0.62, 0.88]
    depths = [1, 2, 3, 5]  # number of action steps drawn
    add_terminal = [False, False, False, True]

    top = 0.86
    step = 0.11  # vertical spacing per (state -> action -> state) half
    label_y = -0.05  # common baseline for the column captions

    for ci, (xc, depth, label, term) in enumerate(zip(centers, depths, labels, add_terminal)):
        y = top
        state_node(ax, xc, y, r=0.02)
        if ci == 0:
            ax.text(xc + 0.045, y, "$s$", fontsize=12, va="center")
        for d in range(depth):
            ya = y - step / 2
            yn = y - step
            ax.plot([xc, xc], [y - 0.02, ya + 0.018], "k-", linewidth=1.2)
            action_node(ax, xc, ya, s=0.02)
            ax.plot([xc, xc], [ya - 0.018, yn + 0.02], "k-", linewidth=1.2)
            state_node(ax, xc, yn, r=0.018)
            y = yn
            # for the infinite/MC column draw a break ("...") before terminal
            if term and d == depth - 2:
                ax.text(xc, y - step * 0.5, "...", ha="center", va="center",
                        fontsize=14, rotation=90)
                y = y - step  # leave a gap
        if term:
            ax.plot([xc, xc], [y - 0.02, y - step + 0.022], "k-", linewidth=1.2)
            terminal_node(ax, xc, y - step, r=0.02)
            ax.text(xc + 0.045, y - step, "$T$", fontsize=12, va="center")
            y = y - step

        # caption goes safely below this column's deepest node
        ax.text(xc, min(label_y, y - 0.07), label, ha="center", va="top", fontsize=11)

    # horizontal spectrum arrow underneath
    ax.annotate("", xy=(0.96, 0.97), xytext=(0.05, 0.97),
                arrowprops=dict(arrowstyle="->", lw=2, color="dimgray"))
    ax.text(0.12, 1.0, "shallower / more bootstrapping", fontsize=9, color="dimgray", ha="left")
    ax.text(0.88, 1.0, "deeper / less bootstrapping", fontsize=9, color="dimgray", ha="right")

    ax.set_title("n-step TD: a spectrum from TD(0) ($n=1$) to Monte Carlo ($n=\\infty$)", fontsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.28, 1.06)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "02_nstep_spectrum.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. Eligibility trace decay with accumulating visits
# ---------------------------------------------------------------------------
def plot_eligibility_trace():
    fig, ax = plt.subplots(figsize=(10, 4.8))

    gamma, lam = 1.0, 0.9
    decay = gamma * lam
    T = 40
    visits = [3, 12, 16, 28]  # timesteps at which the state is visited

    trace = np.zeros(T)
    e = 0.0
    for t in range(T):
        e = decay * e
        if t in visits:
            e = e + 1.0  # accumulating trace
        trace[t] = e

    ax.plot(np.arange(T), trace, color="C2", linewidth=2, zorder=3)
    ax.fill_between(np.arange(T), trace, alpha=0.15, color="C2")

    # mark the visit times
    for v in visits:
        ax.axvline(v, color="gray", linestyle=":", linewidth=1, zorder=1)
        # place the label up-right normally, but down-right for tall peaks so it
        # never collides with the title
        if trace[v] > 1.5:
            xytext = (v + 1.0, trace[v] - 0.22)
        else:
            xytext = (v + 0.4, trace[v] + 0.2)
        ax.annotate("visit", xy=(v, trace[v]), xytext=xytext,
                    fontsize=9, color="darkgreen",
                    arrowprops=dict(arrowstyle="->", color="darkgreen", lw=1))

    ax.set_xlabel("Time step $t$")
    ax.set_ylabel("Eligibility trace $e_t(s)$")
    ax.set_title(r"Accumulating eligibility trace: jumps by $1$ on each visit, decays by $\gamma\lambda$ "
                 + f"(= {decay:.2f}) per step", fontsize=12)
    ax.set_xlim(0, T - 1)
    ax.set_ylim(0, 2.0)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "02_eligibility_trace.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_dp_mc_td_backups()
    plot_width_depth_spectrum()
    plot_cliff_walk()
    plot_sarsa_vs_qlearning()
    plot_nstep_spectrum()
    plot_eligibility_trace()
    print("All 6 figures generated in:", OUT)
