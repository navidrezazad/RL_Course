"""
Generate figures for 08_RL_in_LLMs.md (Part VIII of the RL roadmap).

Run from this directory:
    python3 generate_figures_08.py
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
# 1. The 3-stage RLHF pipeline (SFT -> Reward Model -> PPO with KL penalty)
# ---------------------------------------------------------------------------
def plot_rlhf_pipeline():
    fig, ax = plt.subplots(figsize=(14, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w = 0.27
    box_h = 0.46
    ys = 0.30
    xs = [0.02, 0.365, 0.71]
    titles = ["1. Supervised\nFine-Tuning (SFT)",
              "2. Reward Model\n(Bradley-Terry)",
              "3. RL Optimization\n(PPO)"]
    bodies = [
        "Pretrained LLM\nfine-tuned on\nhigh-quality\nhuman demonstrations\n"
        r"$\rightarrow\ \pi_{ref}$",
        "Humans compare\nresponse pairs $y_w \\succ y_l$\n"
        r"$P=\sigma(r_\phi(y_w)-r_\phi(y_l))$" + "\n"
        "train scalar head\n$r_\\phi(x,y)$",
        "Optimize $\\pi_\\theta$ to\nmaximize $r_\\phi(x,y)$\n"
        r"$-\ \beta\,D_{KL}(\pi_\theta\Vert\pi_{ref})$" + "\n"
        "(KL stops\nreward hacking)",
    ]
    colors = ["lightsteelblue", "lightyellow", "palegreen"]

    for x, title, body, c in zip(xs, titles, bodies, colors):
        ax.add_patch(plt.Rectangle((x, ys), box_w, box_h, facecolor=c,
                                   edgecolor="black", linewidth=2))
        ax.text(x + box_w / 2, ys + box_h - 0.075, title, ha="center", va="center",
                fontsize=11.5, fontweight="bold")
        ax.text(x + box_w / 2, ys + box_h / 2 - 0.075, body, ha="center", va="center",
                fontsize=9.3)

    # Flow arrows between stages
    for i in range(2):
        x0 = xs[i] + box_w
        x1 = xs[i + 1]
        ax.annotate("", xy=(x1, ys + box_h / 2), xytext=(x0, ys + box_h / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=2.5, color="black"))

    # Annotate what flows along each arrow
    ax.text((xs[0] + box_w + xs[1]) / 2, ys + box_h / 2 + 0.06,
            "demos", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text((xs[1] + box_w + xs[2]) / 2, ys + box_h / 2 + 0.06,
            r"reward $r_\phi$", ha="center", fontsize=9, color="dimgray", style="italic")

    # Inputs feeding stage 1 and stage 2
    ax.text(xs[0] + box_w / 2, ys + box_h + 0.06, "pretrained LM + demonstrations",
            ha="center", fontsize=8.5, color="navy", style="italic")
    ax.text(xs[1] + box_w / 2, ys + box_h + 0.06, "pairwise human preferences",
            ha="center", fontsize=8.5, color="navy", style="italic")

    # pi_ref feeds the KL penalty in stage 3 (curved arrow from stage 1 to stage 3)
    ax.annotate("", xy=(xs[2] + box_w / 2, ys), xytext=(xs[0] + box_w / 2, ys),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="crimson",
                                linestyle="--",
                                connectionstyle="arc3,rad=-0.30"))
    ax.text(0.5, 0.035, r"frozen $\pi_{ref}$ anchors the KL penalty in stage 3",
            ha="center", fontsize=9.5, color="crimson", style="italic")

    ax.set_title("The Three-Stage RLHF Pipeline: from demonstrations to a preference-aligned policy",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "08_rlhf_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Token-level MDP for LLMs (autoregressive generation, sparse terminal reward)
# ---------------------------------------------------------------------------
def plot_token_mdp():
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    tokens = ["The", "cat", "sat", "down", "."]
    n = len(tokens)
    x0 = 0.165
    dx = 0.165
    y_tok = 0.55
    bw, bh = 0.105, 0.13

    # Prompt box on the far left
    ax.add_patch(plt.Rectangle((0.02, y_tok - bh / 2), 0.085, bh,
                               facecolor="lightyellow", edgecolor="black", linewidth=2))
    ax.text(0.0625, y_tok, "prompt\n$x$", ha="center", va="center", fontsize=9.5,
            fontweight="bold")

    xs = [x0 + i * dx for i in range(n)]
    for i, (x, tok) in enumerate(zip(xs, tokens)):
        terminal = (i == n - 1)
        fc = "mistyrose" if terminal else "lightsteelblue"
        ec = "crimson" if terminal else "black"
        ax.add_patch(plt.Rectangle((x - bw / 2, y_tok - bh / 2), bw, bh,
                                   facecolor=fc, edgecolor=ec, linewidth=2))
        ax.text(x, y_tok + 0.012, f'"{tok}"', ha="center", va="center", fontsize=11,
                fontweight="bold")
        ax.text(x, y_tok - 0.040, f"$a_{i}=y_{i+1}$", ha="center", va="center", fontsize=8)

        # State label below each token
        if i == 0:
            state = "$s_0=x$"
        else:
            state = f"$s_{i}$"
        ax.text(x, y_tok - bh / 2 - 0.055, state, ha="center", va="center", fontsize=9,
                color="navy")

        # Transition arrow (deterministic append) to the next token
        if i < n - 1:
            ax.annotate("", xy=(xs[i + 1] - bw / 2, y_tok),
                        xytext=(x + bw / 2, y_tok),
                        arrowprops=dict(arrowstyle="-|>", lw=2, color="black"))
            ax.text((x + xs[i + 1]) / 2, y_tok + 0.052,
                    "append", ha="center", fontsize=7.5, color="dimgray", style="italic")

    # Arrow from prompt into first token
    ax.annotate("", xy=(xs[0] - bw / 2, y_tok), xytext=(0.105, y_tok),
                arrowprops=dict(arrowstyle="-|>", lw=2, color="black"))

    # Per-step KL penalty arrows (small, below) for t < T
    for i, x in enumerate(xs[:-1]):
        ax.annotate("", xy=(x, y_tok - bh / 2 - 0.115), xytext=(x, y_tok - bh / 2 - 0.075),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color="gray"))
    ax.text((xs[0] + xs[-2]) / 2, y_tok - bh / 2 - 0.165,
            r"intermediate steps: only the per-token KL shaping  $-\beta\log\frac{\pi_\theta}{\pi_{ref}}$",
            ha="center", va="center", fontsize=9, color="gray")

    # Terminal sparse reward (big arrow up from last token)
    xT = xs[-1]
    ax.add_patch(plt.Rectangle((xT - 0.13, y_tok + bh / 2 + 0.10), 0.26, 0.16,
                               facecolor="palegreen", edgecolor="darkgreen", linewidth=2.2))
    ax.text(xT, y_tok + bh / 2 + 0.18,
            "terminal reward\n$r_\\phi(x,y)$",
            ha="center", va="center", fontsize=10, fontweight="bold", color="darkgreen")
    ax.annotate("", xy=(xT, y_tok + bh / 2 + 0.10), xytext=(xT, y_tok + bh / 2 + 0.005),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="darkgreen"))
    ax.text(xT, y_tok + bh / 2 + 0.065, "$t=T$", ha="center", fontsize=8.5,
            color="darkgreen")

    # Legend-style note box (top left)
    ax.text(0.015, 0.96,
            "State $s_t=(x,y_1,\\ldots,y_{t-1})$    Action $a_t=y_t\\in\\mathcal{V}$    "
            "Transition: deterministic (append)    Reward: sparse at $t=T$",
            ha="left", va="center", fontsize=9.5, color="black")

    ax.set_title("Token-Level MDP: autoregressive generation with a sparse terminal reward",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "08_token_mdp.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. DPO vs PPO-RLHF (full RL pipeline vs collapsed direct optimization)
# ---------------------------------------------------------------------------
def plot_dpo_vs_ppo():
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.2))

    # ---- Top row: PPO-RLHF (reward model + RL loop) ----
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    bw, bh, by = 0.155, 0.40, 0.30
    xs = [0.02, 0.255, 0.49, 0.725]
    labels = ["Preference\npairs\n$(y_w\\succ y_l)$",
              "Train reward\nmodel $r_\\phi$\n(Bradley-Terry)",
              "Generate $y\\sim\\pi_\\theta$\nscore with $r_\\phi$",
              "PPO update\nmax $r_\\phi-\\beta D_{KL}$"]
    colors = ["lightyellow", "khaki", "lightsteelblue", "lightsteelblue"]
    for x, lbl, c in zip(xs, labels, colors):
        ax.add_patch(plt.Rectangle((x, by), bw, bh, facecolor=c,
                                   edgecolor="black", linewidth=2))
        ax.text(x + bw / 2, by + bh / 2, lbl, ha="center", va="center", fontsize=9.5,
                fontweight="bold")
    for i in range(3):
        ax.annotate("", xy=(xs[i + 1], by + bh / 2), xytext=(xs[i] + bw, by + bh / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black"))
    # RL loop: feedback arrow from PPO update back to generation
    ax.annotate("", xy=(xs[2] + bw / 2, by), xytext=(xs[3] + bw / 2, by),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="crimson",
                                linestyle="--", connectionstyle="arc3,rad=0.45"))
    ax.text((xs[2] + xs[3]) / 2 + bw / 2, by - 0.135, "RL loop (on-policy generation)",
            ha="center", fontsize=9, color="crimson", style="italic")
    ax.text(0.5, 0.97, "PPO-RLHF:  separate reward model  +  online RL loop  (4 models in memory)",
            ha="center", va="center", fontsize=12, fontweight="bold", color="darkred")

    # ---- Bottom row: DPO (collapsed, one supervised-style step) ----
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xs2 = [0.06, 0.40]
    bw2 = 0.30
    labels2 = ["Preference\npairs\n$(y_w\\succ y_l)$",
               "Direct Preference\nOptimization step\n"
               r"$-\log\sigma(\beta\log\frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)}"
               r"-\beta\log\frac{\pi_\theta(y_l)}{\pi_{ref}(y_l)})$"]
    colors2 = ["lightyellow", "palegreen"]
    for x, lbl, c in zip(xs2, labels2, colors2):
        ax.add_patch(plt.Rectangle((x, by), bw2, bh, facecolor=c,
                                   edgecolor="black", linewidth=2))
    ax.text(xs2[0] + bw2 / 2, by + bh / 2, labels2[0], ha="center", va="center",
            fontsize=10, fontweight="bold")
    ax.text(xs2[1] + bw2 / 2, by + bh / 2 + 0.045, "Direct Preference\nOptimization step",
            ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(xs2[1] + bw2 / 2, by + bh / 2 - 0.115,
            r"$-\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)}"
            r"-\beta\log\frac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}\right)$",
            ha="center", va="center", fontsize=10)
    ax.annotate("", xy=(xs2[1], by + bh / 2), xytext=(xs2[0] + bw2, by + bh / 2),
                arrowprops=dict(arrowstyle="-|>", lw=2.5, color="black"))

    # Show what DPO removes
    ax.text(0.78, by + bh / 2 + 0.10, "no separate reward model", ha="left", va="center",
            fontsize=10, color="gray", style="italic")
    ax.text(0.78, by + bh / 2 - 0.02, "no RL loop", ha="left", va="center",
            fontsize=10, color="gray", style="italic")
    ax.text(0.78, by + bh / 2 - 0.14, "no generation in training", ha="left", va="center",
            fontsize=10, color="gray", style="italic")
    # strike-through dashes for the removed bits
    for yy in [by + bh / 2 + 0.10, by + bh / 2 - 0.02, by + bh / 2 - 0.14]:
        ax.plot([0.775, 0.985], [yy, yy], color="gray", linewidth=0.8, linestyle=":")

    ax.text(0.5, 0.97,
            "DPO:  collapses the pipeline into a single supervised-style classification loss",
            ha="center", va="center", fontsize=12, fontweight="bold", color="darkgreen")

    plt.tight_layout()
    plt.savefig(OUT / "08_dpo_vs_ppo.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Reward model overoptimization (Goodhart's law): proxy up, gold up then down
# ---------------------------------------------------------------------------
def plot_overoptimization():
    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    # KL distance from reference (optimization pressure)
    d = np.linspace(0, 16, 600)
    sqd = np.sqrt(d)

    # Proxy / RM reward keeps rising (sub-linear, no down-turn)
    alpha_proxy = 1.35
    proxy = alpha_proxy * sqd

    # Gold / true reward: rises then falls -> alpha*sqrt(d) - beta*d
    alpha, beta = 1.35, 0.30
    gold = alpha * sqd - beta * d

    # Optimal KL point d* = (alpha / 2beta)^2
    d_star = (alpha / (2 * beta)) ** 2
    gold_max = alpha ** 2 / (4 * beta)

    ax.plot(d, proxy, color="crimson", linewidth=2.6,
            label=r"proxy reward (RM score) $\approx \alpha_{proxy}\sqrt{d}$")
    ax.plot(d, gold, color="darkgreen", linewidth=2.6,
            label=r"gold reward (true quality) $\approx \alpha\sqrt{d}-\beta d$")

    # Mark the optimal KL point d*
    ax.axvline(d_star, color="gray", linestyle="--", alpha=0.7)
    ax.scatter([d_star], [gold_max], s=80, color="darkgreen", zorder=5,
               edgecolor="black")
    ax.annotate(r"$d^*=(\alpha/2\beta)^2$" + "\n(optimal KL budget)",
                xy=(d_star, gold_max),
                xytext=(d_star - 4.0, gold_max + 0.65), fontsize=10, color="darkgreen",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="darkgreen"))

    # Shade the overoptimization region (past d*)
    ax.fill_between(d, gold, gold_max, where=(d > d_star), color="crimson", alpha=0.12)
    ax.annotate("overoptimization region:\nproxy still rising,\ngold quality falling\n(Goodhart's law)",
                xy=(12.5, alpha * np.sqrt(12.5) - beta * 12.5),
                xytext=(9.4, 2.55), fontsize=9.5, color="crimson", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="crimson"))

    ax.set_xlabel(r"KL distance from reference  $d=D_{KL}(\pi\Vert\pi_{ref})$  "
                  r"(optimization pressure)")
    ax.set_ylabel("Reward")
    ax.set_title("Reward Model Overoptimization (Gao et al.):\n"
                 "the proxy keeps climbing while true quality turns over",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.5)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, max(proxy) * 1.08)
    ax.text(0.015, 0.965, "illustrative / schematic curves", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color="gray", style="italic")

    plt.tight_layout()
    plt.savefig(OUT / "08_overoptimization.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. GRPO vs PPO (critic baseline vs group-relative advantage)
# ---------------------------------------------------------------------------
def plot_grpo_vs_ppo():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    # ---- Panel 1: PPO needs a separate value/critic network ----
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Policy box
    ax.add_patch(plt.Rectangle((0.08, 0.62), 0.34, 0.18,
                               facecolor="lightsteelblue", edgecolor="black", linewidth=2))
    ax.text(0.25, 0.71, "Policy $\\pi_\\theta$\n(generates $y$)", ha="center", va="center",
            fontsize=10.5, fontweight="bold")
    # Critic box (highlighted as the extra cost)
    ax.add_patch(plt.Rectangle((0.58, 0.62), 0.34, 0.18,
                               facecolor="mistyrose", edgecolor="crimson", linewidth=2.5))
    ax.text(0.75, 0.71, "Value network $V_\\psi$\n(separate critic,\nsame size as policy)",
            ha="center", va="center", fontsize=10, fontweight="bold", color="crimson")

    # Reward box
    ax.add_patch(plt.Rectangle((0.08, 0.30), 0.34, 0.16,
                               facecolor="lightyellow", edgecolor="black", linewidth=2))
    ax.text(0.25, 0.38, "reward $r$", ha="center", va="center", fontsize=10.5,
            fontweight="bold")
    # Advantage box
    ax.add_patch(plt.Rectangle((0.58, 0.30), 0.34, 0.16,
                               facecolor="palegreen", edgecolor="black", linewidth=2))
    ax.text(0.75, 0.38, r"$\hat{A}_t = $ GAE$(r, V_\psi)$", ha="center", va="center",
            fontsize=10.5, fontweight="bold")

    ax.annotate("", xy=(0.25, 0.46), xytext=(0.25, 0.62),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="black"))
    ax.annotate("", xy=(0.66, 0.46), xytext=(0.66, 0.62),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="crimson"))
    ax.annotate("", xy=(0.58, 0.38), xytext=(0.42, 0.38),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="black"))
    ax.text(0.5, 0.075, "PPO: baseline comes from a learned value network\n"
                        "(~2x policy parameters in memory)",
            ha="center", va="center", fontsize=10, color="crimson")
    ax.set_title("PPO", fontsize=13, fontweight="bold")

    # ---- Panel 2: GRPO drops the critic; group-relative advantage ----
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Policy box
    ax.add_patch(plt.Rectangle((0.33, 0.83), 0.34, 0.13,
                               facecolor="lightsteelblue", edgecolor="black", linewidth=2))
    ax.text(0.5, 0.895, "Policy $\\pi_\\theta$", ha="center", va="center", fontsize=10.5,
            fontweight="bold")

    # Group of G sampled completions with rewards
    G = 5
    rewards = [1.0, 0.0, 1.0, 0.0, 1.0]
    gx = np.linspace(0.10, 0.90, G)
    gy = 0.56
    for j, (x, r) in enumerate(zip(gx, rewards)):
        c = "palegreen" if r > 0.5 else "mistyrose"
        ax.add_patch(plt.Rectangle((x - 0.075, gy), 0.15, 0.13,
                                   facecolor=c, edgecolor="black", linewidth=1.6))
        ax.text(x, gy + 0.092, f"$o_{j+1}$", ha="center", va="center", fontsize=9.5,
                fontweight="bold")
        ax.text(x, gy + 0.035, f"$r={r:.0f}$", ha="center", va="center", fontsize=9)
        ax.annotate("", xy=(x, gy + 0.13), xytext=(0.5, 0.83),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color="gray"))
    ax.text(0.5, 0.75, "sample $G$ completions per prompt", ha="center", va="center",
            fontsize=9, color="dimgray", style="italic")

    # Group normalization box (no critic!)
    ax.add_patch(plt.Rectangle((0.17, 0.20), 0.66, 0.18,
                               facecolor="palegreen", edgecolor="darkgreen", linewidth=2.5))
    ax.text(0.5, 0.29,
            r"group-relative advantage:  $\hat{A}_i=\dfrac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)}$",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="darkgreen")
    for x in gx:
        ax.annotate("", xy=(x, 0.38), xytext=(x, 0.56),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color="darkgreen"))

    # "No critic" callout
    ax.text(0.5, 0.075, "GRPO: no value network — baseline is the group mean\n"
                        "(~1x policy parameters in memory)",
            ha="center", va="center", fontsize=10, color="darkgreen")
    ax.set_title("GRPO", fontsize=13, fontweight="bold")

    fig.suptitle("GRPO vs PPO: replacing the learned critic with a group-relative baseline",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT / "08_grpo_vs_ppo.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. Process Reward Model vs Outcome Reward Model on a reasoning chain
# ---------------------------------------------------------------------------
def plot_prm_vs_orm():
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4))

    steps = ["Step 1\n(setup)", "Step 2\n(substitute)", "Step 3\n(simplify)",
             "Step 4\n(solve)", "Answer\n$a$"]
    n = len(steps)
    xs = np.linspace(0.055, 0.70, n)
    bw, bh = 0.125, 0.20
    by = 0.40

    def draw_chain(ax):
        for i, (x, s) in enumerate(zip(xs, steps)):
            terminal = (i == n - 1)
            fc = "lightyellow" if terminal else "lightsteelblue"
            ax.add_patch(plt.Rectangle((x - bw / 2, by), bw, bh, facecolor=fc,
                                       edgecolor="black", linewidth=2))
            ax.text(x, by + bh / 2, s, ha="center", va="center", fontsize=9.5,
                    fontweight="bold")
            if i < n - 1:
                ax.annotate("", xy=(xs[i + 1] - bw / 2, by + bh / 2),
                            xytext=(x + bw / 2, by + bh / 2),
                            arrowprops=dict(arrowstyle="-|>", lw=2, color="black"))

    # ---- Panel 1: ORM (single reward at the final answer) ----
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    draw_chain(ax)

    xT = xs[-1]
    ax.add_patch(plt.Rectangle((xT + 0.10, by), 0.14, bh,
                               facecolor="palegreen", edgecolor="darkgreen", linewidth=2.2))
    ax.text(xT + 0.17, by + bh / 2, "ORM\nscore\n$\\mathbb{1}[a=a^*]$", ha="center",
            va="center", fontsize=9.5, fontweight="bold", color="darkgreen")
    ax.annotate("", xy=(xT + 0.10, by + bh / 2), xytext=(xT + bw / 2, by + bh / 2),
                arrowprops=dict(arrowstyle="-|>", lw=2, color="darkgreen"))
    ax.text(0.5, 0.93, "Outcome Reward Model (ORM): one reward, only at the final answer",
            ha="center", va="center", fontsize=12, fontweight="bold", color="darkgreen")
    ax.text(0.43, 0.12, "no signal about where the reasoning went right or wrong",
            ha="center", va="center", fontsize=9.5, color="gray", style="italic")

    # ---- Panel 2: PRM (per-step scores) ----
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    draw_chain(ax)

    # per-step PRM scores above each step
    prm_scores = [0.95, 0.88, 0.40, 0.72, 0.65]
    for i, (x, sc) in enumerate(zip(xs, prm_scores)):
        weak = sc < 0.5
        col = "crimson" if weak else "darkgreen"
        ax.add_patch(plt.Rectangle((x - 0.055, by + bh + 0.07), 0.11, 0.10,
                                   facecolor="mistyrose" if weak else "honeydew",
                                   edgecolor=col, linewidth=1.8))
        ax.text(x, by + bh + 0.12, f"{sc:.2f}", ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=col)
        ax.annotate("", xy=(x, by + bh + 0.07), xytext=(x, by + bh + 0.005),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=col))
    ax.annotate("weakest step -> min-aggregation flags the error",
                xy=(xs[2], by), xytext=(0.27, by - 0.16), fontsize=9.5, color="crimson",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="crimson",
                                connectionstyle="arc3,rad=0.15"))
    ax.text(0.5, 0.95, "Process Reward Model (PRM): a score on every intermediate step",
            ha="center", va="center", fontsize=12, fontweight="bold", color="navy")

    plt.tight_layout()
    plt.savefig(OUT / "08_prm_vs_orm.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 7. Test-time compute scaling (accuracy vs reasoning tokens, log x-axis)
# ---------------------------------------------------------------------------
def plot_test_time_scaling():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # ---- Panel 1: accuracy vs test-time compute (reasoning tokens) ----
    ax = axes[0]
    # log-spaced reasoning-token budget
    tokens = np.logspace(2, 5, 200)  # 100 .. 100k reasoning tokens
    # saturating curve in log-space (illustrative)
    acc = 30 + 55 / (1 + np.exp(-1.15 * (np.log10(tokens) - 3.1)))
    ax.semilogx(tokens, acc, color="C0", linewidth=2.8)
    ax.fill_between(tokens, 30, acc, alpha=0.12, color="C0")

    # mark a few representative points
    for tk in [3e2, 3e3, 3e4]:
        a = 30 + 55 / (1 + np.exp(-1.15 * (np.log10(tk) - 3.1)))
        ax.scatter([tk], [a], s=55, color="C0", edgecolor="black", zorder=5)
    ax.annotate("more thinking ->\nhigher accuracy", xy=(3e4, 30 + 55 / (1 + np.exp(-1.15 * (np.log10(3e4) - 3.1)))),
                xytext=(3.5e2, 78), fontsize=9.5, color="darkgreen", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="darkgreen"))
    ax.set_xlabel("Test-time compute  (reasoning tokens, log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Test-time scaling (o1 / R1 style):\nlonger chains-of-thought improve accuracy",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    ax.set_ylim(25, 95)
    ax.text(0.03, 0.96, "illustrative values", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color="gray", style="italic")

    # ---- Panel 2: training-compute scaling (for comparison) ----
    ax = axes[1]
    train = np.logspace(0, 4, 200)  # relative RL training compute
    acc_tr = 35 + 45 / (1 + np.exp(-0.95 * (np.log10(train) - 2.0)))
    ax.semilogx(train, acc_tr, color="C3", linewidth=2.8)
    ax.fill_between(train, 35, acc_tr, alpha=0.12, color="C3")
    ax.set_xlabel("RL training compute  (relative, log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Training-compute scaling:\nmore RL training also lifts accuracy",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    ax.set_ylim(30, 90)
    ax.text(0.03, 0.96, "illustrative values", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color="gray", style="italic")

    fig.suptitle("Two Axes of Scaling for Reasoning Models (schematic)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT / "08_test_time_scaling.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_rlhf_pipeline()
    plot_token_mdp()
    plot_dpo_vs_ppo()
    plot_overoptimization()
    plot_grpo_vs_ppo()
    plot_prm_vs_orm()
    plot_test_time_scaling()
    print("All 7 figures generated in:", OUT)
