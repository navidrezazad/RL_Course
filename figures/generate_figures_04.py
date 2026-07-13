"""
Generate figures for 04_policy_based_methods.md (Part IV of the RL roadmap).

Run from this directory:
    python3 generate_figures_04.py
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
# 1. Value-based vs Policy-based
# ---------------------------------------------------------------------------
def plot_value_vs_policy():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ---- Value-based: learn Q, derive policy via argmax ----
    ax = axes[0]
    actions = ["$a_1$", "$a_2$", "$a_3$", "$a_4$", "$a_5$"]
    q_vals = [0.4, 0.7, 0.55, 1.0, 0.3]
    x = np.arange(len(actions))
    best = int(np.argmax(q_vals))
    colors = ["lightsteelblue"] * len(actions)
    colors[best] = "crimson"
    ax.bar(x, q_vals, color=colors, edgecolor="black", linewidth=1.5, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(actions)
    ax.set_ylabel(r"estimated $Q(s,a)$")
    ax.set_ylim(0, 1.25)
    # argmax arrow
    ax.annotate(
        r"$\arg\max_a Q(s,a)$",
        xy=(best, q_vals[best] + 0.02),
        xytext=(best - 1.6, 1.18),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=2),
        fontsize=12,
        color="crimson",
        fontweight="bold",
    )
    ax.text(
        2.0, -0.32,
        "Discrete argmax — must enumerate every action.\nIntractable for continuous action spaces.",
        ha="center", va="top", fontsize=10, color="dimgray",
    )
    ax.set_title("Value-based: learn $Q$, then act greedily", fontsize=13)
    ax.grid(axis="y", alpha=0.3)

    # ---- Policy-based: directly output a continuous distribution ----
    ax = axes[1]
    a = np.linspace(-3, 3, 500)
    mu, sigma = 0.6, 0.7
    pdf = np.exp(-((a - mu) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
    ax.plot(a, pdf, color="darkgreen", linewidth=2.5)
    ax.fill_between(a, pdf, alpha=0.2, color="darkgreen")
    ax.axvline(mu, linestyle="--", color="darkgreen", alpha=0.7)
    ax.text(mu + 0.08, pdf.max() * 1.02, r"$\mu(s)$", fontsize=12, color="darkgreen")
    # sample marker
    ax.scatter([1.4], [np.exp(-((1.4 - mu) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))],
               s=80, color="crimson", zorder=5, edgecolor="black")
    ax.annotate("sample\n$a \\sim \\pi(\\cdot|s)$", xy=(1.4, 0.18), xytext=(2.0, 0.42),
                arrowprops=dict(arrowstyle="->", color="crimson"), fontsize=10, color="crimson")
    ax.set_xlabel("continuous action $a$")
    ax.set_ylabel(r"$\pi(a|s)$")
    ax.set_ylim(0, pdf.max() * 1.35)
    ax.text(
        0.0, -0.115,
        "Network outputs a distribution directly.\nContinuous actions handled naturally — just sample.",
        ha="center", va="top", fontsize=10, color="dimgray",
    )
    ax.set_title("Policy-based: output $\\pi(a|s)$ directly", fontsize=13)
    ax.grid(alpha=0.3)

    fig.suptitle("Value-based vs Policy-based control", fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    plt.savefig(OUT / "04_value_vs_policy.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Gaussian policy for continuous actions
# ---------------------------------------------------------------------------
def plot_gaussian_policy():
    fig, ax = plt.subplots(figsize=(9, 5))

    a = np.linspace(-6, 8, 800)

    def gauss(x, mu, sigma):
        return np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))

    # Two states with different mean and std
    params = [
        (-1.5, 0.8, "C0", "state $s_1$:  $\\mu=-1.5,\\ \\sigma=0.8$  (confident)"),
        (3.0, 1.8, "C1", "state $s_2$:  $\\mu=+3.0,\\ \\sigma=1.8$  (uncertain)"),
    ]
    for mu, sigma, c, label in params:
        y = gauss(a, mu, sigma)
        ax.plot(a, y, color=c, linewidth=2.5, label=label)
        ax.fill_between(a, y, alpha=0.18, color=c)
        ax.axvline(mu, linestyle="--", color=c, alpha=0.7)
        # +/- sigma span
        ax.annotate(
            "", xy=(mu - sigma, gauss(mu, mu, sigma) * 0.6),
            xytext=(mu + sigma, gauss(mu, mu, sigma) * 0.6),
            arrowprops=dict(arrowstyle="<->", color=c, lw=1.5),
        )
        ax.text(mu, gauss(mu, mu, sigma) * 0.6 + 0.012, r"$2\sigma$", ha="center",
                fontsize=10, color=c)

    ax.set_xlabel("continuous action $a$")
    ax.set_ylabel(r"$\pi(a|s) = \mathcal{N}(a;\,\mu(s),\,\sigma(s)^2)$")
    ax.set_title("Gaussian Policy: network outputs mean $\\mu(s)$ and std $\\sigma(s)$", fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(0, None)

    # small schematic: net -> (mu, sigma)
    ax.text(-5.6, ax.get_ylim()[1] * 0.93,
            r"$s \rightarrow$ net $\rightarrow (\mu(s),\ \sigma(s))$",
            fontsize=11, color="black",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="black"))

    plt.tight_layout()
    plt.savefig(OUT / "04_gaussian_policy.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Actor-Critic architecture
# ---------------------------------------------------------------------------
def plot_actor_critic():
    fig, ax = plt.subplots(figsize=(11, 6.5))

    def box(xy, w, h, text, fc, fs=12, fw="bold"):
        ax.add_patch(plt.Rectangle(xy, w, h, facecolor=fc, edgecolor="black", linewidth=2, zorder=2))
        ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=fw, zorder=3)

    # Environment (right)
    box((0.74, 0.62), 0.22, 0.20, "Environment", "lightyellow", fs=13)
    # State node feeding the networks (left)
    box((0.04, 0.40), 0.16, 0.18, "state $S_t$", "lightgray", fs=12)
    # Actor
    box((0.34, 0.62), 0.26, 0.20, "Actor\n$\\pi(a|s;\\theta)$", "lightsteelblue", fs=12)
    # Critic
    box((0.34, 0.18), 0.26, 0.20, "Critic\n$\\hat{v}(s;w)$", "#cdeccd", fs=12)

    # state -> actor
    ax.annotate("", xy=(0.34, 0.70), xytext=(0.20, 0.55),
                arrowprops=dict(arrowstyle="->", lw=2))
    # state -> critic
    ax.annotate("", xy=(0.34, 0.30), xytext=(0.20, 0.45),
                arrowprops=dict(arrowstyle="->", lw=2))

    # actor -> env (action)
    ax.annotate("", xy=(0.74, 0.74), xytext=(0.60, 0.72),
                arrowprops=dict(arrowstyle="->", lw=2.5, color="darkblue"))
    ax.text(0.67, 0.78, "action $A_t$", ha="center", fontsize=11, color="darkblue", fontweight="bold")

    # env -> state/reward (loop back, bottom)
    ax.annotate("", xy=(0.12, 0.585), xytext=(0.85, 0.60),
                arrowprops=dict(arrowstyle="->", lw=2.5, color="darkgreen",
                                connectionstyle="arc3,rad=0.25"))
    ax.text(0.5, 0.50, "next state $S_{t+1}$, reward $R_{t+1}$",
            ha="center", fontsize=11, color="darkgreen", fontweight="bold")

    # TD error node
    box((0.70, 0.20), 0.26, 0.16,
        r"TD error" + "\n" + r"$\delta_t = R_{t+1} + \gamma\hat{v}(S_{t+1}) - \hat{v}(S_t)$",
        "#ffd9d9", fs=10, fw="normal")

    # critic -> delta (provides v estimates)
    ax.annotate("", xy=(0.70, 0.28), xytext=(0.60, 0.28),
                arrowprops=dict(arrowstyle="->", lw=2, color="crimson"))

    # delta -> critic update
    ax.annotate("", xy=(0.47, 0.18), xytext=(0.80, 0.20),
                arrowprops=dict(arrowstyle="->", lw=2, color="crimson",
                                connectionstyle="arc3,rad=-0.3"))
    ax.text(0.62, 0.10, r"update $w$:  $w \leftarrow w + \alpha_w\,\delta_t\,\nabla_w\hat{v}$",
            ha="center", fontsize=10, color="crimson")

    # delta -> actor update
    ax.annotate("", xy=(0.50, 0.62), xytext=(0.83, 0.36),
                arrowprops=dict(arrowstyle="->", lw=2, color="crimson",
                                connectionstyle="arc3,rad=0.3"))
    ax.text(0.90, 0.50, r"update $\theta$:" + "\n" + r"$\theta \leftarrow \theta + \alpha_\theta\,\delta_t\,\nabla_\theta\ln\pi$",
            ha="center", fontsize=10, color="crimson")

    ax.set_title("Actor-Critic: the TD error $\\delta_t$ drives both updates", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.06)
    ax.set_ylim(0.02, 0.92)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "04_actor_critic.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. PPO clipped surrogate objective
# ---------------------------------------------------------------------------
def plot_ppo_clip():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    eps = 0.2
    r = np.linspace(0, 2, 500)

    def clip(x, lo, hi):
        return np.clip(x, lo, hi)

    # ---- A > 0 ----
    ax = axes[0]
    A = 1.0
    unclipped = r * A
    clipped = clip(r, 1 - eps, 1 + eps) * A
    lclip = np.minimum(unclipped, clipped)
    ax.plot(r, unclipped, "--", color="gray", linewidth=1.5, label=r"$r\,\hat{A}$ (unclipped)")
    ax.plot(r, lclip, color="C0", linewidth=3, label=r"$L^{CLIP}$")
    ax.axvspan(1 - eps, 1 + eps, color="C2", alpha=0.12)
    ax.axvline(1 - eps, linestyle=":", color="C2")
    ax.axvline(1 + eps, linestyle=":", color="C2")
    ax.axvline(1.0, linestyle="-", color="black", alpha=0.4, linewidth=0.8)
    # flat region marker
    ax.scatter([1 + eps], [(1 + eps) * A], color="crimson", zorder=5, s=50, edgecolor="black")
    ax.text(1.55, (1 + eps) * A, "clipped:\nno gain above\n$1+\\epsilon$", fontsize=9, color="crimson", va="center")
    ax.set_xlabel(r"probability ratio $r_t(\theta)$")
    ax.set_ylabel(r"objective")
    ax.set_title(r"Estimated advantage $\hat{A} > 0$", fontsize=12)
    ax.text(1 - eps, (1 + eps) * A + 0.05, r"$1{-}\epsilon$", ha="center", fontsize=9, color="C2")
    ax.text(1 + eps, (1 + eps) * A + 0.05, r"$1{+}\epsilon$", ha="center", fontsize=9, color="C2")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.3)

    # ---- A < 0 ----
    ax = axes[1]
    A = -1.0
    unclipped = r * A
    clipped = clip(r, 1 - eps, 1 + eps) * A
    lclip = np.minimum(unclipped, clipped)
    ax.plot(r, unclipped, "--", color="gray", linewidth=1.5, label=r"$r\,\hat{A}$ (unclipped)")
    ax.plot(r, lclip, color="C3", linewidth=3, label=r"$L^{CLIP}$")
    ax.axvspan(1 - eps, 1 + eps, color="C2", alpha=0.12)
    ax.axvline(1 - eps, linestyle=":", color="C2")
    ax.axvline(1 + eps, linestyle=":", color="C2")
    ax.axvline(1.0, linestyle="-", color="black", alpha=0.4, linewidth=0.8)
    ax.scatter([1 - eps], [(1 - eps) * A], color="crimson", zorder=5, s=50, edgecolor="black")
    ax.text(0.05, (1 - eps) * A, "clipped:\nno gain below\n$1-\\epsilon$", fontsize=9, color="crimson", va="center")
    ax.set_xlabel(r"probability ratio $r_t(\theta)$")
    ax.set_ylabel(r"objective")
    ax.set_title(r"Estimated advantage $\hat{A} < 0$", fontsize=12)
    ax.text(1.0, ax.get_ylim()[1] + 0.05, "", ha="center")
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(alpha=0.3)

    fig.suptitle(r"PPO Clipped Surrogate $L^{CLIP}$  ($\epsilon = 0.2$): flat incentive, not a hard policy constraint",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT / "04_ppo_clip.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. GAE bias-variance tradeoff
# ---------------------------------------------------------------------------
def plot_gae_lambda():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ---- Left: (gamma*lambda)^l decay weights ----
    ax = axes[0]
    gamma = 0.99
    l = np.arange(0, 30)
    for lam, c in [(0.0, "C0"), (0.5, "C1"), (0.95, "C2"), (1.0, "C3")]:
        w = (gamma * lam) ** l
        # lambda = 0: only l=0 term is 1, rest 0 (0^0 = 1 convention)
        ax.plot(l, w, "o-", color=c, markersize=4, linewidth=1.8, label=f"λ = {lam}")
    ax.set_xlabel(r"steps ahead $l$")
    ax.set_ylabel(r"weight on $\delta_{t+l}$:  $(\gamma\lambda)^l$")
    ax.set_title(r"GAE weighting: $\hat{A}_t = \sum_l (\gamma\lambda)^l\,\delta_{t+l}$", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)

    # ---- Right: conceptual bias-variance axis ----
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # the lambda axis
    ax.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5),
                arrowprops=dict(arrowstyle="->", lw=2.5))
    ax.text(0.5, 0.40, r"$\lambda$", ha="center", fontsize=15)

    # endpoints
    for xpos, lam, name, sub in [
        (0.05, "0", "TD(0)", "$\\hat{A}_t=\\delta_t$"),
        (0.95, "1", "Monte Carlo", "$\\hat{A}_t=G_t-V(S_t)$"),
    ]:
        ax.scatter([xpos], [0.5], s=120, color="black", zorder=5)
        ax.text(xpos, 0.55, f"$\\lambda={lam}$", ha="center", fontsize=12, fontweight="bold")
        ax.text(xpos, 0.62, name, ha="center", fontsize=11)
        ax.text(xpos, 0.32, sub, ha="center", fontsize=10, color="dimgray")

    # practical sweet spot
    ax.scatter([0.78], [0.5], s=90, color="crimson", zorder=6, edgecolor="black")
    ax.text(0.78, 0.40, r"$\lambda\approx0.95$", ha="center", fontsize=11, color="crimson", fontweight="bold")
    ax.text(0.78, 0.32, "practical\nsweet spot", ha="center", va="top", fontsize=10, color="crimson")

    # bias / variance gradient labels
    ax.annotate("", xy=(0.05, 0.18), xytext=(0.55, 0.18),
                arrowprops=dict(arrowstyle="->", lw=2, color="C0"))
    ax.text(0.30, 0.11, "higher bias", ha="center", fontsize=11, color="C0")
    ax.annotate("", xy=(0.95, 0.82), xytext=(0.45, 0.82),
                arrowprops=dict(arrowstyle="->", lw=2, color="C3"))
    ax.text(0.70, 0.86, "higher variance", ha="center", fontsize=11, color="C3")
    ax.text(0.30, 0.86, "lower variance", ha="center", fontsize=11, color="C0")
    ax.text(0.70, 0.11, "lower bias", ha="center", fontsize=11, color="C3")

    ax.set_title("GAE interpolates between TD and Monte Carlo", fontsize=12)

    fig.suptitle(r"Generalized Advantage Estimation — bias-variance tradeoff via $\lambda$",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT / "04_gae_lambda.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. Algorithm family tree
# ---------------------------------------------------------------------------
def plot_algorithm_family_tree():
    fig, ax = plt.subplots(figsize=(12, 8))

    def node(x, y, text, fc, w=0.16, h=0.075, fs=11):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.012", facecolor=fc, edgecolor="black", linewidth=1.8, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=4)

    def link(p1, p2, color="black", rad=0.0):
        ax.annotate("", xy=p2, xytext=p1,
                    arrowprops=dict(arrowstyle="->", lw=1.8, color=color,
                                    shrinkA=6, shrinkB=6,
                                    connectionstyle=f"arc3,rad={rad}"))

    # Colors per family
    c_root = "lightgray"
    c_stoch = "lightsteelblue"
    c_trust = "#cdd9f0"
    c_det = "#f3d9a0"
    c_ent = "#cdeccd"

    # Positions (x, y)
    p_reinforce = (0.5, 0.92)
    p_ac = (0.5, 0.76)

    # stochastic on-policy branch (left)
    p_a2c = (0.18, 0.58)
    p_trpo = (0.46, 0.58)
    p_ppo = (0.46, 0.40)

    # deterministic branch (right)
    p_dpg = (0.80, 0.58)
    p_ddpg = (0.80, 0.40)
    p_td3 = (0.68, 0.22)
    p_sac = (0.90, 0.22)

    # draw nodes
    node(*p_reinforce, "REINFORCE", c_root, fs=12)
    node(*p_ac, "Actor-Critic", c_root, fs=12)
    node(*p_a2c, "A2C / A3C", c_stoch)
    node(*p_trpo, "TRPO", c_trust)
    node(*p_ppo, "PPO", c_trust, fs=12)
    node(*p_dpg, "DPG", c_det)
    node(*p_ddpg, "DDPG", c_det)
    node(*p_td3, "TD3", c_det)
    node(*p_sac, "SAC", c_ent)

    # edges
    link(p_reinforce, p_ac)
    link(p_ac, p_a2c)
    link(p_ac, p_trpo)
    link(p_trpo, p_ppo)
    link(p_ac, p_dpg)
    link(p_dpg, p_ddpg)
    link(p_ddpg, p_td3)
    link(p_ddpg, p_sac)
    # SAC also draws on max-entropy / stochastic actor-critic ideas
    link(p_ac, p_sac, color="gray", rad=-0.32)

    # branch annotations
    ax.text(0.18, 0.50, "add baseline +\nparallel actors", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text(0.40, 0.50, "trust region\nKL constraint", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text(0.355, 0.40, "clip ratio\n(simpler)", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text(0.945, 0.50, "deterministic\npolicy gradient", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text(0.965, 0.40, "replay +\ntarget nets", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text(0.60, 0.30, "twin critics,\ndelayed updates", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text(0.99, 0.30, "max-entropy", ha="center", fontsize=9, color="dimgray", style="italic")

    # legend
    handles = [
        mpatches.Patch(facecolor=c_root, edgecolor="black", label="Foundational PG"),
        mpatches.Patch(facecolor=c_stoch, edgecolor="black", label="Stochastic on-policy"),
        mpatches.Patch(facecolor=c_trust, edgecolor="black", label="Trust-region / clipped"),
        mpatches.Patch(facecolor=c_det, edgecolor="black", label="Deterministic / off-policy"),
        mpatches.Patch(facecolor=c_ent, edgecolor="black", label="Max-entropy"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
              bbox_to_anchor=(0.5, -0.04), frameon=True)

    ax.set_title("Policy Optimization — Family Tree", fontsize=15, fontweight="bold")
    ax.set_xlim(0.04, 1.02)
    ax.set_ylim(0.06, 0.99)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "04_algorithm_family_tree.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_value_vs_policy()
    plot_gaussian_policy()
    plot_actor_critic()
    plot_ppo_clip()
    plot_gae_lambda()
    plot_algorithm_family_tree()
