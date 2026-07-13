"""
Generate figures for 06_advanced_topics.md (Part VI of the RL roadmap).

Run from this directory:
    python3 generate_figures_06.py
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
# 1. Exploration strategies: epsilon-greedy, Boltzmann/softmax, UCB
# ---------------------------------------------------------------------------
def plot_exploration_strategies():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    # Toy action values for 5 actions
    Q = np.array([0.2, 0.9, 0.6, 0.4, 0.75])
    actions = np.arange(1, len(Q) + 1)
    best = int(np.argmax(Q))

    # --- Panel 1: epsilon-greedy selection probabilities ---
    ax = axes[0]
    eps = 0.3
    n = len(Q)
    probs = np.full(n, eps / n)
    probs[best] += 1 - eps
    bars = ax.bar(actions, probs, color="lightsteelblue", edgecolor="black", linewidth=1.5)
    bars[best].set_color("crimson")
    ax.set_title(r"$\epsilon$-greedy  ($\epsilon = 0.3$)", fontsize=12)
    ax.set_xlabel("Action")
    ax.set_ylabel("Selection probability")
    ax.set_ylim(0, 1.0)
    ax.annotate("greedy\naction", xy=(actions[best], probs[best]),
                xytext=(actions[best] - 1.05, probs[best] + 0.05), ha="center",
                fontsize=9, color="crimson", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="crimson"))
    ax.text(0.97, 0.97, "non-greedy actions:\nequal random share",
            transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color="gray")
    ax.set_xticks(actions)
    ax.grid(axis="y", alpha=0.3)

    # --- Panel 2: Boltzmann / softmax at two temperatures ---
    ax = axes[1]
    width = 0.38
    for tau, off, color, lbl in [(0.2, -width / 2, "C0", r"low $\tau=0.2$ (greedy)"),
                                 (1.0, width / 2, "C1", r"high $\tau=1.0$ (uniform-ish)")]:
        p = np.exp(Q / tau)
        p = p / p.sum()
        ax.bar(actions + off, p, width=width, color=color, edgecolor="black",
               linewidth=1.2, label=lbl, alpha=0.85)
    ax.set_title("Boltzmann / softmax", fontsize=12)
    ax.set_xlabel("Action")
    ax.set_ylabel("Selection probability")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0.5, 0.62, r"$\pi(a)\propto e^{Q(a)/\tau}$", transform=ax.transAxes,
            ha="center", fontsize=12)
    ax.set_xticks(actions)
    ax.grid(axis="y", alpha=0.3)

    # --- Panel 3: UCB bonus shrinking with visit count ---
    ax = axes[2]
    t = 1000
    c = 1.0
    N = np.arange(1, 200)
    bonus = c * np.sqrt(np.log(t) / N)
    ax.plot(N, bonus, color="C2", linewidth=2.5)
    ax.fill_between(N, bonus, alpha=0.2, color="C2")
    ax.set_title("UCB exploration bonus", fontsize=12)
    ax.set_xlabel("Visit count $N(s,a)$")
    ax.set_ylabel(r"Bonus  $c\,\sqrt{\ln t / N(s,a)}$")
    ax.annotate("rarely tried ->\nlarge optimism bonus", xy=(5, bonus[4]),
                xytext=(60, bonus[4] * 0.95), fontsize=9, color="darkgreen",
                arrowprops=dict(arrowstyle="->", color="darkgreen"))
    ax.annotate("often tried ->\nbonus shrinks", xy=(180, bonus[179]),
                xytext=(95, bonus[20]), fontsize=9, color="darkred",
                arrowprops=dict(arrowstyle="->", color="darkred"))
    ax.grid(alpha=0.3)

    fig.suptitle("Exploration Strategies: directing where the agent tries new actions",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT / "06_exploration_strategies.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Intrinsic motivation / curiosity (RND-style prediction error = bonus)
# ---------------------------------------------------------------------------
def plot_intrinsic_motivation():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    # --- Panel 1: RND architecture (fixed target net vs trained predictor) ---
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Input state
    ax.add_patch(plt.Rectangle((0.02, 0.42, ), 0.14, 0.16,
                               facecolor="lightyellow", edgecolor="black", linewidth=2))
    ax.text(0.09, 0.50, "state\n$s_t$", ha="center", va="center", fontsize=11, fontweight="bold")

    # Fixed random target network (top)
    ax.add_patch(plt.Rectangle((0.30, 0.66), 0.30, 0.18,
                               facecolor="lightgray", edgecolor="black", linewidth=2))
    ax.text(0.45, 0.75, "Fixed random net  $f(s)$\n(weights frozen)", ha="center",
            va="center", fontsize=10, fontweight="bold")

    # Predictor network (bottom)
    ax.add_patch(plt.Rectangle((0.30, 0.16), 0.30, 0.18,
                               facecolor="lightsteelblue", edgecolor="black", linewidth=2))
    ax.text(0.45, 0.25, r"Predictor net  $\hat{f}(s;\theta)$" + "\n(trained to match)",
            ha="center", va="center", fontsize=10, fontweight="bold")

    # Arrows from state to both nets
    ax.annotate("", xy=(0.30, 0.74), xytext=(0.16, 0.52),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))
    ax.annotate("", xy=(0.30, 0.26), xytext=(0.16, 0.50),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))

    # Error node
    ax.add_patch(plt.Rectangle((0.72, 0.41), 0.24, 0.18,
                               facecolor="mistyrose", edgecolor="crimson", linewidth=2))
    ax.text(0.84, 0.50, "error =\nintrinsic\nreward $r^{int}$", ha="center", va="center",
            fontsize=10, fontweight="bold", color="crimson")

    ax.annotate("", xy=(0.72, 0.53), xytext=(0.60, 0.72),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))
    ax.annotate("", xy=(0.72, 0.47), xytext=(0.60, 0.26),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))
    ax.text(0.665, 0.50, r"$\|\hat{f}-f\|^2$", ha="center", va="center", fontsize=11)

    ax.set_title("Random Network Distillation (RND)", fontsize=12, fontweight="bold")

    # --- Panel 2: prediction error decays with state familiarity ---
    ax = axes[1]
    visits = np.linspace(0, 100, 300)
    error = 1.0 * np.exp(-visits / 18) + 0.02
    ax.plot(visits, error, color="crimson", linewidth=2.5)
    ax.fill_between(visits, error, alpha=0.2, color="crimson")
    ax.set_xlabel("Times the state has been visited")
    ax.set_ylabel(r"Prediction error  =  intrinsic reward $r^{int}$")
    ax.set_title("Novel states give big bonuses;\nfamiliar states give none", fontsize=12)
    ax.annotate("novel state\n(high surprise -> explore!)", xy=(2, error[6]),
                xytext=(28, 0.78), fontsize=9, color="darkgreen",
                arrowprops=dict(arrowstyle="->", color="darkgreen"))
    ax.annotate("seen often\n(predictor learned it)", xy=(85, error[255]),
                xytext=(40, 0.30), fontsize=9, color="darkred",
                arrowprops=dict(arrowstyle="->", color="darkred"))
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "06_intrinsic_motivation.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Centralized Training, Decentralized Execution (CTDE)
# ---------------------------------------------------------------------------
def plot_ctde():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    agent_colors = ["lightsteelblue", "lightyellow", "palegreen"]
    agent_pos = [0.18, 0.5, 0.82]

    def draw_agents(ax, y=0.30):
        for i, (x, c) in enumerate(zip(agent_pos, agent_colors)):
            ax.add_patch(plt.Rectangle((x - 0.10, y), 0.20, 0.16,
                                       facecolor=c, edgecolor="black", linewidth=2))
            ax.text(x, y + 0.08, f"Agent {i+1}\n" + r"$\pi_i(a_i|o_i)$", ha="center",
                    va="center", fontsize=10, fontweight="bold")
            # local observation feeding agent
            ax.add_patch(plt.Rectangle((x - 0.075, y - 0.20), 0.15, 0.11,
                                       facecolor="white", edgecolor="gray", linewidth=1.3))
            ax.text(x, y - 0.145, f"obs $o_{i+1}$", ha="center", va="center", fontsize=9)
            ax.annotate("", xy=(x, y), xytext=(x, y - 0.09),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))

    # --- Panel 1: Training (centralized critic sees everything) ---
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    draw_agents(ax)

    # Centralized critic box on top
    ax.add_patch(plt.Rectangle((0.10, 0.74), 0.80, 0.16,
                               facecolor="mistyrose", edgecolor="crimson", linewidth=2.5))
    ax.text(0.5, 0.82, "Centralized critic  $V(s)$ / $Q_{tot}$\n"
                       "sees ALL observations + actions + global state",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="crimson")

    # Arrows from each agent up to the critic
    for x in agent_pos:
        ax.annotate("", xy=(x, 0.74), xytext=(x, 0.46),
                    arrowprops=dict(arrowstyle="->", lw=1.8, color="crimson",
                                    linestyle="--"))
    ax.set_title("Training: centralized", fontsize=13, fontweight="bold")

    # --- Panel 2: Execution (each agent local only) ---
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    draw_agents(ax)

    # Dashed "critic removed" box
    ax.add_patch(plt.Rectangle((0.10, 0.74), 0.80, 0.16,
                               facecolor="none", edgecolor="gray", linewidth=1.5,
                               linestyle="--"))
    ax.text(0.5, 0.82, "Critic discarded at deployment", ha="center", va="center",
            fontsize=10.5, color="gray", style="italic")

    # Action outputs
    for i, x in enumerate(agent_pos):
        ax.annotate("", xy=(x, 0.62), xytext=(x, 0.50),
                    arrowprops=dict(arrowstyle="->", lw=1.8, color="darkblue"))
        ax.text(x, 0.66, f"act $a_{i+1}$", ha="center", va="center", fontsize=9,
                color="darkblue", fontweight="bold")
    ax.set_title("Execution: decentralized\n(local observations only)", fontsize=13,
                 fontweight="bold")

    fig.suptitle("Centralized Training, Decentralized Execution (CTDE)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT / "06_ctde.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Hierarchical RL / options framework (manager over options over primitives)
# ---------------------------------------------------------------------------
def plot_hierarchical_options():
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(-0.14, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # High-level policy (manager)
    ax.add_patch(plt.Rectangle((0.32, 0.80), 0.36, 0.13,
                               facecolor="mistyrose", edgecolor="crimson", linewidth=2.5))
    ax.text(0.5, 0.865, "High-level policy  $\\pi(\\omega\\,|\\,s)$\n(selects an option)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="crimson")

    # Options layer
    option_x = [0.18, 0.5, 0.82]
    option_labels = [r"Option $\omega_1$", r"Option $\omega_2$", r"Option $\omega_3$"]
    for x, lbl in zip(option_x, option_labels):
        ax.add_patch(plt.Rectangle((x - 0.135, 0.46), 0.27, 0.20,
                                   facecolor="lightsteelblue", edgecolor="black", linewidth=2))
        ax.text(x, 0.605, lbl, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x, 0.52, r"$(\mathcal{I}_\omega,\ \pi_\omega,\ \beta_\omega)$" + "\n"
                         "init / policy / terminate",
                ha="center", va="center", fontsize=8.5)
        # arrow from manager
        ax.annotate("", xy=(x, 0.66), xytext=(0.5, 0.795),
                    arrowprops=dict(arrowstyle="->", lw=1.8, color="crimson"))

    # Primitive actions layer (temporally extended -> several primitives per option)
    prim_y = 0.16
    for ox in option_x:
        prim_xs = [ox - 0.075, ox, ox + 0.075]
        for px in prim_xs:
            ax.add_patch(plt.Rectangle((px - 0.028, prim_y), 0.056, 0.09,
                                       facecolor="palegreen", edgecolor="black", linewidth=1.3))
        ax.text(ox, prim_y + 0.045, "a  a  a", ha="center", va="center", fontsize=9,
                fontweight="bold")
        # arrow option -> primitives
        ax.annotate("", xy=(ox, prim_y + 0.09), xytext=(ox, 0.46),
                    arrowprops=dict(arrowstyle="->", lw=1.6, color="darkgreen"))

    # Labels for layers
    ax.text(-0.11, 0.865, "MANAGER", ha="center", va="center", fontsize=10,
            color="crimson", fontweight="bold", rotation=90)
    ax.text(-0.11, 0.56, "OPTIONS\n(temporally\nextended)", ha="center", va="center",
            fontsize=9, color="navy", fontweight="bold")
    ax.text(-0.11, 0.205, "PRIMITIVE\nACTIONS", ha="center", va="center", fontsize=9,
            color="darkgreen", fontweight="bold")

    # Note about termination
    ax.text(0.5, 0.025,
            r"Each option runs its intra-option policy $\pi_\omega$ until $\beta_\omega(s)$ "
            r"triggers termination, then the manager picks again (semi-MDP).",
            ha="center", va="center", fontsize=9.5, style="italic", color="dimgray")

    ax.set_title("Hierarchical RL: the Options Framework", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "06_hierarchical_options.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. Offline RL distribution shift (data support vs OOD overestimation)
# ---------------------------------------------------------------------------
def plot_offline_rl_shift():
    fig, ax = plt.subplots(figsize=(10, 5.5))

    a = np.linspace(-4, 4, 500)

    # True Q over actions (bounded, the real objective)
    true_Q = 1.0 * np.exp(-((a - 0.4) ** 2) / 2.2) + 0.15

    # Data support: dataset only covers actions near 0
    support = np.exp(-(a ** 2) / 1.3)

    # Learned Q: matches true Q inside support but blows up (overestimates) OOD
    learned_Q = true_Q.copy()
    ood_mask = a > 1.6
    learned_Q[ood_mask] = true_Q[ood_mask] + 0.55 * (a[ood_mask] - 1.6) ** 2

    # Shade the data-support region
    in_support = support > 0.18
    ax.fill_between(a, 0, 1.0, where=in_support, color="lightsteelblue", alpha=0.35,
                    label="data support (covered by dataset)")

    # Curves
    ax.plot(a, true_Q, color="darkgreen", linewidth=2.5, label="true $Q^\\pi(s,a)$")
    ax.plot(a, learned_Q, color="crimson", linewidth=2.5, linestyle="--",
            label=r"learned $\hat{Q}(s,a)$")

    # Mark OOD overestimation
    ax.fill_between(a, true_Q, learned_Q, where=ood_mask, color="crimson", alpha=0.18)
    ax.annotate("OOD actions:\n$\\hat{Q}$ overestimated\n(extrapolation error)",
                xy=(3.1, learned_Q[np.argmin(np.abs(a - 3.1))]),
                xytext=(0.9, 2.4), fontsize=10, color="crimson", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="crimson"))

    # Where the greedy-on-learned policy goes wrong
    a_best_learned = a[np.argmax(learned_Q)]
    ax.axvline(a_best_learned, color="crimson", linestyle=":", alpha=0.7)
    ax.text(a_best_learned, -0.25, "policy picks\nthis OOD action", ha="center",
            fontsize=9, color="crimson")

    a_best_true = a[np.argmax(true_Q)]
    ax.axvline(a_best_true, color="darkgreen", linestyle=":", alpha=0.7)
    ax.text(a_best_true, -0.25, "actually\nbest", ha="center", fontsize=9, color="darkgreen")

    ax.set_xlabel("Action $a$ (at a fixed state $s$)")
    ax.set_ylabel("Q-value")
    ax.set_ylim(-0.4, 3.0)
    ax.set_title("Offline RL Distribution Shift:\nQ is overestimated where the dataset "
                 "has no support", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "06_offline_rl_shift.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. RLHF 3-stage pipeline (SFT -> Reward Model -> PPO with KL penalty)
# ---------------------------------------------------------------------------
def plot_rlhf_pipeline():
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w = 0.26
    box_h = 0.42
    ys = 0.32
    xs = [0.03, 0.37, 0.71]
    titles = ["1. Supervised\nFine-Tuning (SFT)",
              "2. Reward Model",
              "3. RL Optimization (PPO)"]
    bodies = [
        "Pretrained LLM\nfine-tuned on\nhigh-quality\nhuman demos\n"
        r"$\rightarrow\ \pi_{ref}$",
        "Humans compare\nresponse pairs\n$y_w \\succ y_l$\n"
        "Train $r_\\phi$ via\nBradley-Terry",
        "Optimize $\\pi_\\theta$ to\nmaximize $r_\\phi$\n"
        r"$-\ \beta\,D_{KL}(\pi_\theta\Vert\pi_{ref})$" + "\n(KL stops\nreward hacking)",
    ]
    colors = ["lightsteelblue", "lightyellow", "palegreen"]

    for x, title, body, c in zip(xs, titles, bodies, colors):
        ax.add_patch(plt.Rectangle((x, ys), box_w, box_h, facecolor=c,
                                   edgecolor="black", linewidth=2))
        ax.text(x + box_w / 2, ys + box_h - 0.07, title, ha="center", va="center",
                fontsize=11.5, fontweight="bold")
        ax.text(x + box_w / 2, ys + box_h / 2 - 0.06, body, ha="center", va="center",
                fontsize=9.5)

    # Flow arrows between stages
    for i in range(2):
        x0 = xs[i] + box_w
        x1 = xs[i + 1]
        ax.annotate("", xy=(x1, ys + box_h / 2), xytext=(x0, ys + box_h / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=2.5, color="black"))

    # Annotate what flows along each arrow
    ax.text((xs[0] + box_w + xs[1]) / 2, ys + box_h / 2 + 0.07,
            "demos", ha="center", fontsize=9, color="dimgray", style="italic")
    ax.text((xs[1] + box_w + xs[2]) / 2, ys + box_h / 2 + 0.07,
            "reward $r_\\phi$", ha="center", fontsize=9, color="dimgray", style="italic")

    # pi_ref feeds the KL penalty in stage 3 (curved arrow from stage 1 to stage 3)
    ax.annotate("", xy=(xs[2] + box_w / 2, ys), xytext=(xs[0] + box_w / 2, ys),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="crimson",
                                linestyle="--",
                                connectionstyle="arc3,rad=-0.32"))
    ax.text(0.5, 0.04, r"$\pi_{ref}$ anchors the KL penalty", ha="center",
            fontsize=9.5, color="crimson", style="italic")

    ax.set_title("The RLHF Pipeline: from demonstrations to a preference-aligned policy",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "06_rlhf_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 7. Imitation learning: behavioral cloning drift vs DAgger fix
# ---------------------------------------------------------------------------
def plot_imitation_learning():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Expert trajectory (a smooth curve through state space)
    t = np.linspace(0, 1, 200)
    exp_x = t
    exp_y = 0.5 + 0.28 * np.sin(2 * np.pi * t)

    # --- Panel 1: Behavioral cloning compounding error ---
    ax = axes[0]
    ax.plot(exp_x, exp_y, color="darkgreen", linewidth=3, label="expert trajectory",
            zorder=3)

    # Learner drifts away: small errors compound -> diverges
    drift = 0.0
    learner_y = []
    rng = np.random.default_rng(0)
    for i, ty in enumerate(exp_y):
        drift += 0.006 + 0.002 * rng.standard_normal()
        # error grows with cumulative drift (quadratic-ish departure)
        learner_y.append(ty - drift * (i / 40.0))
    learner_y = np.array(learner_y)
    ax.plot(exp_x, learner_y, color="crimson", linewidth=2.5, linestyle="--",
            label="BC learner (drifts off)", zorder=3)

    # Shade the "expert never visited here" region the learner falls into
    ax.fill_between(exp_x, learner_y, exp_y, where=(learner_y < exp_y),
                    color="crimson", alpha=0.12)
    ax.annotate("small mistake ->\nnovel state ->\nbigger mistake",
                xy=(exp_x[150], learner_y[150]), xytext=(0.46, 0.12),
                fontsize=9.5, color="crimson", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="crimson"))
    ax.text(0.62, 0.62, r"error compounds:" + "\n" + r"$O(T^2\epsilon)$",
            ha="center", fontsize=11, color="crimson", fontweight="bold")
    ax.set_title("Behavioral Cloning: compounding errors", fontsize=12, fontweight="bold")
    ax.set_xlabel("(state-space sketch)")
    ax.set_ylabel("(state-space sketch)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # --- Panel 2: DAgger aggregates expert labels on learner states ---
    ax = axes[1]
    ax.plot(exp_x, exp_y, color="darkgreen", linewidth=3, label="expert trajectory",
            zorder=3)
    # Learner stays close because it is corrected
    learner_y2 = exp_y - 0.05 * np.sin(6 * np.pi * t) * (1 - t)
    ax.plot(exp_x, learner_y2, color="C0", linewidth=2.5, linestyle="--",
            label="DAgger learner (stays close)", zorder=3)

    # Query points: on the learner's states, ask expert for the correct action
    qx = exp_x[::22]
    qy = learner_y2[::22]
    qy_exp = exp_y[::22]
    ax.scatter(qx, qy, s=55, color="C0", edgecolor="black", zorder=4)
    for x, y, ye in zip(qx, qy, qy_exp):
        ax.annotate("", xy=(x, ye), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="purple"))
    ax.scatter([], [], color="purple", marker=r"$\uparrow$",
               label="expert label on learner's state")
    ax.text(0.30, 0.18, r"aggregate data ->" + "\n" + "no quadratic blowup",
            ha="center", fontsize=10.5, color="purple", fontweight="bold")
    ax.set_title("DAgger: label the learner's own states", fontsize=12, fontweight="bold")
    ax.set_xlabel("(state-space sketch)")
    ax.set_ylabel("(state-space sketch)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    fig.suptitle("Imitation Learning: why behavioral cloning drifts, and how DAgger fixes it",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT / "06_imitation_learning.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_exploration_strategies()
    plot_intrinsic_motivation()
    plot_ctde()
    plot_hierarchical_options()
    plot_offline_rl_shift()
    plot_rlhf_pipeline()
    plot_imitation_learning()
    print("All 7 figures generated in:", OUT)
