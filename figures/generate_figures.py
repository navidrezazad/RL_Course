"""
Generate figures for 01_foundations.md (Part I of the RL roadmap).

Run from this directory:
    python3 generate_figures.py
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
# 1. Discount factor decay curves
# ---------------------------------------------------------------------------
def plot_discount_curves():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    k = np.arange(0, 200)
    for gamma, color in [(0.5, "C0"), (0.9, "C1"), (0.99, "C2"), (1.0, "C3")]:
        ax.plot(k, gamma ** k, label=f"γ = {gamma}", linewidth=2, color=color)
        # Mark the "effective horizon" (1/(1-γ)) for gamma < 1
        if gamma < 1:
            h = 1 / (1 - gamma)
            ax.axvline(h, linestyle="--", color=color, alpha=0.3)
    ax.set_xlabel("Time steps into future (k)")
    ax.set_ylabel(r"Weight on reward k steps away: $\gamma^k$")
    ax.set_title("Discount Factor — How Much Future Rewards Count")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 200)
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(OUT / "discount_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Multi-armed bandit (exploration vs exploitation)
# ---------------------------------------------------------------------------
def plot_bandit():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = [0.3, 0.6, 0.55, 0.4, 0.7]
    stds = [0.25, 0.25, 0.25, 0.25, 0.25]
    x = np.linspace(-0.8, 1.8, 500)
    colors = plt.cm.tab10(np.arange(len(means)))
    for i, (mu, sigma, c) in enumerate(zip(means, stds, colors)):
        y = np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
        ax.fill_between(x, y, alpha=0.25, color=c)
        ax.plot(x, y, label=f"Arm {i+1}  (μ={mu})", color=c, linewidth=2)
    ax.set_xlabel("Reward")
    ax.set_ylabel("Probability density")
    ax.set_title("Multi-Armed Bandit: Which arm is best? Try them all to find out.")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.annotate(
        "True best arm\n(μ = 0.7)",
        xy=(0.7, 1.4),
        xytext=(1.1, 1.5),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(OUT / "bandit.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Episodic vs continuing tasks timeline
# ---------------------------------------------------------------------------
def plot_episodic_continuing():
    fig, axes = plt.subplots(2, 1, figsize=(10, 3.5))

    # Episodic
    ax = axes[0]
    for ep in range(3):
        ep_start = ep * 3.8
        states = np.arange(ep_start, ep_start + 3, 0.5)
        ax.scatter(states, [0] * len(states), s=80, c="steelblue", edgecolor="black", zorder=3)
        ax.scatter(
            [ep_start + 3], [0], s=200, c="crimson", marker="s", edgecolor="black", zorder=3
        )
        ax.text(ep_start + 3, -0.5, "T", ha="center", fontsize=11, color="darkred", fontweight="bold")
        ax.text(ep_start + 1.25, 0.55, f"Episode {ep+1}", ha="center", fontsize=10, color="gray")

    ax.set_xlim(-0.5, 12)
    ax.set_ylim(-1, 1.2)
    ax.set_title("Episodic tasks: each run ends at a terminal state T", fontsize=12)
    ax.axis("off")

    # Continuing
    ax = axes[1]
    states = np.arange(0, 11, 0.5)
    ax.scatter(states, [0] * len(states), s=80, c="steelblue", edgecolor="black", zorder=3)
    ax.text(11.3, 0, "...", ha="left", va="center", fontsize=20)
    ax.set_xlim(-0.5, 12)
    ax.set_ylim(-1, 1.2)
    ax.set_title("Continuing tasks: interaction goes on forever", fontsize=12)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "episodic_continuing.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Gridworld with value function heatmap + optimal policy arrows
# ---------------------------------------------------------------------------
def plot_gridworld():
    # Classic 4x3 gridworld (Russell & Norvig style)
    # Layout: 3 rows, 4 cols
    # (0,3) = terminal +1, (1,3) = terminal -1, (1,1) = wall
    rows, cols = 3, 4
    values = np.array(
        [
            [0.705, 0.792, 0.878, 1.000],
            [0.655, np.nan, 0.660, -1.000],
            [0.611, 0.568, 0.526, 0.383],
        ]
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    # Colormap with nan handled
    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="gray")
    im = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1)

    # Optimal policy arrows (computed for this classic example)
    # Using standard policy: try to reach +1, avoid -1
    arrows = {
        (0, 0): (1, 0),
        (0, 1): (1, 0),
        (0, 2): (1, 0),
        (0, 3): None,
        (1, 0): (0, -1),
        (1, 1): None,  # wall
        (1, 2): (0, -1),
        (1, 3): None,
        (2, 0): (0, -1),
        (2, 1): (-1, 0),
        (2, 2): (-1, 0),
        (2, 3): (-1, 0),
    }

    for (r, c), arrow in arrows.items():
        if arrow is None:
            if (r, c) == (0, 3):
                ax.text(c, r, "+1", ha="center", va="center", fontsize=20, fontweight="bold")
            elif (r, c) == (1, 3):
                ax.text(
                    c, r, "−1", ha="center", va="center", fontsize=20, fontweight="bold", color="white"
                )
            elif (r, c) == (1, 1):
                ax.text(c, r, "WALL", ha="center", va="center", fontsize=12, color="white", fontweight="bold")
        else:
            dx, dy = arrow
            ax.arrow(
                c,
                r + 0.05,
                dx * 0.25,
                dy * 0.25,
                head_width=0.12,
                head_length=0.1,
                fc="black",
                ec="black",
                linewidth=2,
            )
            ax.text(c, r - 0.3, f"{values[r, c]:.2f}", ha="center", va="center", fontsize=10)

    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Gridworld — Optimal Value Function $v_*(s)$ and Optimal Policy $\\pi_*(s)$")
    plt.colorbar(im, ax=ax, label="$v_*(s)$", fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(OUT / "gridworld.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. Trajectory with discounted return computation
# ---------------------------------------------------------------------------
def plot_trajectory():
    fig, ax = plt.subplots(figsize=(11, 4))

    states = ["$s_0$", "$s_1$", "$s_2$", "$s_3$", "$s_4$", "$s_5$"]
    rewards = [None, 1, 2, 0, 3, 1]
    positions = np.arange(len(states)) * 1.6

    # Draw state circles
    for pos, s in zip(positions, states):
        circle = plt.Circle((pos, 0), 0.35, color="lightblue", ec="black", linewidth=2, zorder=3)
        ax.add_patch(circle)
        ax.text(pos, 0, s, ha="center", va="center", fontsize=14, fontweight="bold", zorder=4)

    # Transitions + rewards
    for i in range(len(states) - 1):
        ax.annotate(
            "",
            xy=(positions[i + 1] - 0.35, 0),
            xytext=(positions[i] + 0.35, 0),
            arrowprops=dict(arrowstyle="->", lw=1.8),
        )
        ax.text(
            (positions[i] + positions[i + 1]) / 2,
            0.55,
            f"$R_{{{i+1}}}={rewards[i+1]}$",
            ha="center",
            fontsize=11,
            color="darkred",
        )

    # Return formula
    gamma = 0.9
    G_value = sum(rewards[i] * gamma ** (i - 1) for i in range(1, 6))

    ax.text(
        positions[len(states) // 2],
        -1.2,
        r"$G_0 = R_1 + \gamma R_2 + \gamma^2 R_3 + \gamma^3 R_4 + \gamma^4 R_5$",
        ha="center",
        fontsize=13,
    )
    ax.text(
        positions[len(states) // 2],
        -1.9,
        f"$= 1 + (0.9)(2) + (0.9)^2(0) + (0.9)^3(3) + (0.9)^4(1) = {G_value:.3f}$",
        ha="center",
        fontsize=11,
        color="darkgreen",
    )

    ax.set_xlim(-0.8, positions[-1] + 0.8)
    ax.set_ylim(-2.5, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Trajectory and Discounted Return ($\\gamma = 0.9$)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / "trajectory.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. Backup diagrams for v_π and q_π
# ---------------------------------------------------------------------------
def plot_backup_diagrams():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

    # ---- v_π backup ----
    ax = axes[0]
    # Root state (open circle)
    ax.add_patch(plt.Circle((0.5, 0.88), 0.035, facecolor="white", edgecolor="black", linewidth=2))
    ax.text(0.57, 0.90, "$s$", fontsize=14)

    # Action nodes (filled squares)
    action_x = [0.25, 0.5, 0.75]
    for x in action_x:
        ax.plot([0.5, x], [0.85, 0.66], "k-", linewidth=1.2)
        ax.add_patch(plt.Rectangle((x - 0.022, 0.62), 0.044, 0.044, color="black"))
    ax.text(0.32, 0.77, r"$\pi(a|s)$", fontsize=11, style="italic", color="darkblue")

    # Next state nodes (open circles)
    for x in action_x:
        for dx in [-0.07, 0, 0.07]:
            ax.plot([x, x + dx], [0.62, 0.38], "k-", linewidth=0.8)
            ax.add_patch(
                plt.Circle(
                    (x + dx, 0.355), 0.022, facecolor="white", edgecolor="black", linewidth=1.2
                )
            )
    ax.text(0.5, 0.50, r"$p(s',r|s,a)$", fontsize=11, style="italic", ha="center", color="darkblue")

    # Continuing dots
    for x in action_x:
        for dx in [-0.07, 0, 0.07]:
            ax.text(x + dx, 0.26, "...", ha="center", fontsize=12, rotation=90)

    ax.text(
        0.5,
        0.10,
        r"$v_\pi(s) = \sum_a \pi(a|s) \sum_{s',r} p(s',r|s,a)\,[\,r + \gamma\, v_\pi(s')\,]$",
        ha="center",
        fontsize=11,
    )
    ax.set_title(r"Backup diagram for $v_\pi(s)$", fontsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- q_π backup ----
    ax = axes[1]
    # Root state-action (filled square)
    ax.add_patch(plt.Rectangle((0.478, 0.865), 0.044, 0.044, color="black"))
    ax.text(0.545, 0.89, "$s, a$", fontsize=14)

    # Next states
    ns_x = [0.25, 0.5, 0.75]
    for x in ns_x:
        ax.plot([0.5, x], [0.86, 0.67], "k-", linewidth=1.2)
        ax.add_patch(plt.Circle((x, 0.645), 0.028, facecolor="white", edgecolor="black", linewidth=1.5))
    ax.text(0.3, 0.78, r"$p(s',r|s,a)$", fontsize=11, style="italic", color="darkblue")

    # Next actions
    for x in ns_x:
        for dx in [-0.06, 0, 0.06]:
            ax.plot([x, x + dx], [0.62, 0.38], "k-", linewidth=0.8)
            ax.add_patch(plt.Rectangle((x + dx - 0.015, 0.36), 0.03, 0.03, color="black"))
    ax.text(0.5, 0.50, r"$\pi(a'|s')$", fontsize=11, style="italic", ha="center", color="darkblue")

    # Continuing dots
    for x in ns_x:
        for dx in [-0.06, 0, 0.06]:
            ax.text(x + dx, 0.27, "...", ha="center", fontsize=12, rotation=90)

    ax.text(
        0.5,
        0.10,
        r"$q_\pi(s,a) = \sum_{s',r} p(s',r|s,a)\,[\,r + \gamma \sum_{a'} \pi(a'|s')\, q_\pi(s',a')\,]$",
        ha="center",
        fontsize=10,
    )
    ax.set_title(r"Backup diagram for $q_\pi(s, a)$", fontsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "backup_diagrams.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 7. Bellman expectation vs optimality backup diagrams (side-by-side)
# ---------------------------------------------------------------------------
def plot_bellman_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, title, eq, is_max in [
        (
            axes[0],
            r"Bellman Expectation: $v_\pi(s)$" + "\n(weighted average over actions under π)",
            r"$v_\pi(s) = \sum_a \pi(a|s)\, q_\pi(s,a)$",
            False,
        ),
        (
            axes[1],
            r"Bellman Optimality: $v_*(s)$" + "\n(max over actions)",
            r"$v_*(s) = \max_a\, q_*(s,a)$",
            True,
        ),
    ]:
        # State node
        ax.add_patch(plt.Circle((0.5, 0.80), 0.05, facecolor="white", edgecolor="black", linewidth=2))
        ax.text(0.58, 0.83, "$s$", fontsize=14)

        # Action branches
        action_x = [0.22, 0.5, 0.78]
        for i, x in enumerate(action_x):
            ax.plot([0.5, x], [0.76, 0.42], "k-", linewidth=1.8)
            ax.add_patch(plt.Rectangle((x - 0.03, 0.37), 0.06, 0.06, color="black"))
            ax.text(x, 0.28, f"$a_{i+1}$", ha="center", fontsize=12)

        if is_max:
            # Arc indicating max
            arc_y = 0.62
            theta = np.linspace(np.pi + 0.3, 2 * np.pi - 0.3, 50)
            arc_x = 0.5 + 0.28 * np.cos(theta)
            arc_yv = arc_y + 0.08 * np.sin(theta)
            ax.plot(arc_x, arc_yv, color="crimson", linewidth=2.5)
            ax.text(0.5, 0.55, "MAX", fontsize=14, ha="center", color="crimson", fontweight="bold")
        else:
            # Label indicating averaging
            ax.text(0.5, 0.60, r"$\pi(a|s)$", fontsize=13, ha="center", style="italic", color="darkblue")

        ax.text(0.5, 0.10, eq, ha="center", fontsize=13)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "bellman_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 8. MDP vs POMDP
# ---------------------------------------------------------------------------
def plot_mdp_vs_pomdp():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    def draw_loop(ax, title, partial=False):
        # Agent box
        ax.add_patch(plt.Rectangle((0.05, 0.35), 0.25, 0.3, facecolor="lightsteelblue", edgecolor="black", linewidth=2))
        ax.text(0.175, 0.50, "Agent", ha="center", va="center", fontsize=14, fontweight="bold")

        # Environment box
        ax.add_patch(plt.Rectangle((0.70, 0.35), 0.25, 0.3, facecolor="lightyellow", edgecolor="black", linewidth=2))
        ax.text(0.825, 0.50, "Environment", ha="center", va="center", fontsize=12, fontweight="bold")

        # Action arrow
        ax.annotate("", xy=(0.695, 0.58), xytext=(0.305, 0.58), arrowprops=dict(arrowstyle="->", lw=2))
        ax.text(0.5, 0.63, "action $a_t$", ha="center", fontsize=11)

        # State/observation arrow
        ax.annotate("", xy=(0.305, 0.42), xytext=(0.695, 0.42), arrowprops=dict(arrowstyle="->", lw=2))
        if partial:
            ax.text(0.5, 0.33, "observation $o_t$,\nreward $r_t$", ha="center", fontsize=10, color="darkred")
            # Hidden state annotation
            ax.text(0.825, 0.22, "(hidden true state $s_t$)", ha="center", fontsize=10, color="gray", style="italic")
        else:
            ax.text(0.5, 0.34, "state $s_{t+1}$,\nreward $r_{t+1}$", ha="center", fontsize=10)

        ax.set_title(title, fontsize=13)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    draw_loop(axes[0], "MDP: agent sees the true state")
    draw_loop(axes[1], "POMDP: agent sees only a partial observation", partial=True)

    plt.tight_layout()
    plt.savefig(OUT / "mdp_vs_pomdp.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 9. Agent-environment loop
# ---------------------------------------------------------------------------
def plot_agent_env_loop():
    fig, ax = plt.subplots(figsize=(9, 4))

    # Agent
    ax.add_patch(plt.Rectangle((0.05, 0.35), 0.28, 0.30, facecolor="lightsteelblue", edgecolor="black", linewidth=2))
    ax.text(0.19, 0.50, "Agent", ha="center", va="center", fontsize=16, fontweight="bold")

    # Environment
    ax.add_patch(plt.Rectangle((0.67, 0.35), 0.28, 0.30, facecolor="lightyellow", edgecolor="black", linewidth=2))
    ax.text(0.81, 0.50, "Environment", ha="center", va="center", fontsize=14, fontweight="bold")

    # Action arrow (top)
    ax.annotate(
        "", xy=(0.665, 0.58), xytext=(0.335, 0.58), arrowprops=dict(arrowstyle="->", lw=2.5, color="darkblue")
    )
    ax.text(0.5, 0.65, "action $a_t$", ha="center", fontsize=13, color="darkblue", fontweight="bold")

    # State/reward arrow (bottom)
    ax.annotate(
        "", xy=(0.335, 0.42), xytext=(0.665, 0.42), arrowprops=dict(arrowstyle="->", lw=2.5, color="darkgreen")
    )
    ax.text(0.5, 0.28, "state $s_{t+1}$, reward $r_{t+1}$", ha="center", fontsize=13, color="darkgreen", fontweight="bold")

    ax.text(0.5, 0.90, "The RL Loop", ha="center", fontsize=16, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "agent_env_loop.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 10. 2-state MDP (the worked example)
# ---------------------------------------------------------------------------
def plot_mdp_worked_example():
    fig, ax = plt.subplots(figsize=(9, 5))

    # State positions
    s1_pos = (0.25, 0.5)
    s2_pos = (0.75, 0.5)

    # States
    for pos, label in [(s1_pos, "$s_1$"), (s2_pos, "$s_2$")]:
        ax.add_patch(plt.Circle(pos, 0.09, facecolor="lightblue", edgecolor="black", linewidth=2.5))
        ax.text(pos[0], pos[1], label, ha="center", va="center", fontsize=18, fontweight="bold")

    # s1 -> s2 (right, r=+5) — top curve
    ax.annotate("", xy=(s2_pos[0] - 0.09, s2_pos[1] + 0.04), xytext=(s1_pos[0] + 0.09, s1_pos[1] + 0.04),
                arrowprops=dict(arrowstyle="->", lw=2, color="darkgreen", connectionstyle="arc3,rad=-0.3"))
    ax.text(0.5, 0.75, "right, r=+5", ha="center", fontsize=11, color="darkgreen", fontweight="bold")

    # s2 -> s1 (right, r=+2) — bottom curve
    ax.annotate("", xy=(s1_pos[0] + 0.09, s1_pos[1] - 0.04), xytext=(s2_pos[0] - 0.09, s2_pos[1] - 0.04),
                arrowprops=dict(arrowstyle="->", lw=2, color="purple", connectionstyle="arc3,rad=-0.3"))
    ax.text(0.5, 0.25, "right, r=+2", ha="center", fontsize=11, color="purple", fontweight="bold")

    # s1 -> s1 self-loop (left, r=+1)
    ax.annotate("", xy=(s1_pos[0] - 0.09, s1_pos[1] + 0.04), xytext=(s1_pos[0] - 0.09, s1_pos[1] - 0.04),
                arrowprops=dict(arrowstyle="->", lw=2, color="orange", connectionstyle="arc3,rad=-2.5"))
    ax.text(0.05, 0.5, "left,\nr=+1", ha="center", fontsize=10, color="darkorange", fontweight="bold")

    # s2 -> s2 self-loop (left, r=+3)
    ax.annotate("", xy=(s2_pos[0] + 0.09, s2_pos[1] - 0.04), xytext=(s2_pos[0] + 0.09, s2_pos[1] + 0.04),
                arrowprops=dict(arrowstyle="->", lw=2, color="crimson", connectionstyle="arc3,rad=-2.5"))
    ax.text(0.95, 0.5, "left,\nr=+3", ha="center", fontsize=10, color="crimson", fontweight="bold")

    ax.set_title("Two-state MDP (worked example, γ = 0.9)", fontsize=13)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0.05, 0.95)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "mdp_2state.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_agent_env_loop()
    plot_discount_curves()
    plot_bandit()
    plot_episodic_continuing()
    plot_gridworld()
    plot_trajectory()
    plot_backup_diagrams()
    plot_bellman_comparison()
    plot_mdp_vs_pomdp()
    plot_mdp_worked_example()
    print("All 10 figures generated in:", OUT)
