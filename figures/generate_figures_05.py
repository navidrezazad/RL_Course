"""
Generate figures for 05_model_based_rl.md (Part V of the RL roadmap).

Run from this directory:
    python3 generate_figures_05.py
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
# Small helpers (kept local so the script stays self-contained)
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, text, facecolor="lightsteelblue", fontsize=11,
        fontweight="bold", textcolor="black", linewidth=2, edgecolor="black",
        boxstyle="round,pad=0.02"):
    """Draw a rounded box centered text and return its center."""
    patch = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle=boxstyle,
        facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=3)
    return (x + w / 2, y + h / 2)


def arrow(ax, p_from, p_to, color="black", lw=2.0, style="->",
          rad=0.0, ls="-"):
    """Draw an annotation arrow between two (x, y) points."""
    ax.annotate(
        "", xy=p_to, xytext=p_from,
        arrowprops=dict(arrowstyle=style, lw=lw, color=color, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=1,
    )


# ---------------------------------------------------------------------------
# 1. Model-based vs model-free (conceptual contrast)
# ---------------------------------------------------------------------------
def plot_modelbased_vs_modelfree():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ---- Model-free ----
    ax = axes[0]
    box(ax, 0.30, 0.74, 0.40, 0.14, "Experience\n(real transitions)",
        facecolor="lightyellow")
    box(ax, 0.30, 0.30, 0.40, 0.14, "Policy / Value\nfunction",
        facecolor="lightsteelblue")
    arrow(ax, (0.50, 0.74), (0.50, 0.44), color="darkgreen", lw=2.5)
    ax.text(0.53, 0.59, "direct RL", ha="left", fontsize=11,
            color="darkgreen", style="italic")
    # act-in-world feedback loop
    arrow(ax, (0.30, 0.37), (0.10, 0.37), color="gray", lw=1.8, rad=0.0)
    arrow(ax, (0.10, 0.37), (0.10, 0.81), color="gray", lw=1.8)
    arrow(ax, (0.10, 0.81), (0.30, 0.81), color="gray", lw=1.8)
    ax.text(0.085, 0.59, "act in world", ha="center", fontsize=9,
            color="gray", rotation=90)
    ax.set_title("Model-Free RL\n(learn behavior directly from experience)",
                 fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 1.0)
    ax.axis("off")

    # ---- Model-based ----
    ax = axes[1]
    box(ax, 0.32, 0.82, 0.36, 0.12, "Experience\n(real transitions)",
        facecolor="lightyellow")
    box(ax, 0.32, 0.58, 0.36, 0.12,
        "Learn model  (extra step)\n$f_\\phi(s,a)\\!\\to\\!(s',r)$",
        facecolor="mistyrose", textcolor="firebrick")
    box(ax, 0.32, 0.34, 0.36, 0.12, "Plan / simulate\n(imagined rollouts)",
        facecolor="lavender")
    box(ax, 0.32, 0.10, 0.36, 0.12, "Policy / Value\nfunction",
        facecolor="lightsteelblue")

    arrow(ax, (0.50, 0.82), (0.50, 0.70), color="black", lw=2.2)
    arrow(ax, (0.50, 0.58), (0.50, 0.46), color="firebrick", lw=2.2)
    arrow(ax, (0.50, 0.34), (0.50, 0.22), color="black", lw=2.2)

    # planning loop (model <-> plan)
    arrow(ax, (0.68, 0.40), (0.86, 0.40), color="purple", lw=1.8)
    arrow(ax, (0.86, 0.40), (0.86, 0.64), color="purple", lw=1.8)
    arrow(ax, (0.86, 0.64), (0.68, 0.64), color="purple", lw=1.8)
    ax.text(0.885, 0.52, "planning loop", ha="center", fontsize=9,
            color="purple", rotation=90)

    # act-in-world feedback loop
    arrow(ax, (0.32, 0.16), (0.12, 0.16), color="gray", lw=1.8)
    arrow(ax, (0.12, 0.16), (0.12, 0.88), color="gray", lw=1.8)
    arrow(ax, (0.12, 0.88), (0.32, 0.88), color="gray", lw=1.8)
    ax.text(0.10, 0.52, "act in world", ha="center", fontsize=9,
            color="gray", rotation=90)

    ax.set_title("Model-Based RL\n(learn a model, then plan with it)",
                 fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.03, 1.0)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "05_modelbased_vs_modelfree.png", dpi=150,
                bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Dyna architecture
# ---------------------------------------------------------------------------
def plot_dyna_architecture():
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # Boxes
    env = box(ax, 0.40, 0.84, 0.20, 0.11, "Environment",
              facecolor="lightyellow")
    policy = box(ax, 0.06, 0.46, 0.24, 0.13, "Value / Policy\n$Q(s,a)$",
                 facecolor="lightsteelblue")
    model = box(ax, 0.70, 0.46, 0.24, 0.13, "Model\n$f_\\phi(s,a)$",
                facecolor="mistyrose", textcolor="firebrick")
    sim = box(ax, 0.70, 0.12, 0.24, 0.11, "Simulated\nexperience",
              facecolor="lavender")

    # Real experience from environment splits to direct RL and model learning
    arrow(ax, (0.46, 0.84), (0.30, 0.59), color="darkgreen", lw=2.4)
    arrow(ax, (0.54, 0.84), (0.78, 0.59), color="darkgreen", lw=2.4)
    ax.text(0.32, 0.74, "real\nexperience", ha="center", fontsize=10,
            color="darkgreen", fontweight="bold")

    ax.text(0.36, 0.685, "direct RL\nupdate", ha="center", fontsize=9,
            color="black", style="italic")
    ax.text(0.66, 0.685, "model\nlearning", ha="center", fontsize=9,
            color="firebrick", style="italic")

    # Policy acts on environment (top loop)
    arrow(ax, (0.18, 0.59), (0.18, 0.895), color="gray", lw=1.8)
    arrow(ax, (0.18, 0.895), (0.40, 0.895), color="gray", lw=1.8)
    ax.text(0.165, 0.74, "act", ha="center", fontsize=9, color="gray",
            rotation=90)

    # Model generates simulated experience
    arrow(ax, (0.82, 0.46), (0.82, 0.23), color="purple", lw=2.2)
    ax.text(0.845, 0.345, "search\ncontrol", ha="left", fontsize=9,
            color="purple", style="italic")

    # Simulated experience -> planning update on value/policy
    arrow(ax, (0.70, 0.175), (0.30, 0.49), color="purple", lw=2.4, rad=0.15)
    ax.text(0.50, 0.26, "simulated experience\n(planning update, $\\times k$)",
            ha="center", fontsize=10, color="purple", fontweight="bold")

    ax.set_title("Dyna Architecture (Sutton): one real step drives both\n"
                 "direct RL and a learned model that fuels $k$ planning updates",
                 fontsize=12.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 1.0)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "05_dyna_architecture.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Model Predictive Control (receding horizon)
# ---------------------------------------------------------------------------
def plot_mpc_planning():
    fig, ax = plt.subplots(figsize=(11, 5.5))

    rng = np.random.default_rng(3)
    H = 6  # planning horizon (steps)

    s0 = (0.0, 0.0)
    # Current state marker
    ax.scatter([s0[0]], [s0[1]], s=180, c="black", zorder=5)
    ax.text(s0[0], s0[1] - 0.5, "current\nstate $s_t$", ha="center",
            va="top", fontsize=11, fontweight="bold")

    # Sample several candidate action-sequence rollouts
    n_candidates = 7
    candidates = []
    for i in range(n_candidates):
        ys = [0.0]
        drift = rng.uniform(-0.55, 0.55)
        for h in range(H):
            step = drift + rng.normal(0, 0.25)
            ys.append(ys[-1] + step)
        xs = np.arange(H + 1).astype(float)
        candidates.append((xs, np.array(ys)))

    # Score each rollout by a simple "reward" = staying near a target band (y=2)
    target = 2.0
    scores = []
    for xs, ys in candidates:
        scores.append(-np.sum((ys - target) ** 2))
    best = int(np.argmax(scores))

    for i, (xs, ys) in enumerate(candidates):
        if i == best:
            continue
        ax.plot(xs, ys, color="0.7", lw=1.6, alpha=0.9, zorder=2)
        ax.scatter(xs[1:], ys[1:], s=18, color="0.7", zorder=2)

    # Best rollout highlighted
    bx, by = candidates[best]
    ax.plot(bx, by, color="crimson", lw=2.8, zorder=4, label="best sampled sequence")
    ax.scatter(bx[1:], by[1:], s=30, color="crimson", zorder=4)

    # Executed first action (only the first step is actually taken)
    arrow(ax, (bx[0], by[0]), (bx[1], by[1]), color="darkgreen", lw=3.5)
    ax.text(bx[1] + 0.05, by[1] + 0.35,
            "execute ONLY\nfirst action,\nthen replan",
            ha="left", fontsize=10, color="darkgreen", fontweight="bold")

    # Horizon bracket
    ax.annotate("", xy=(H, -1.9), xytext=(0, -1.9),
                arrowprops=dict(arrowstyle="<->", lw=1.5, color="navy"))
    ax.text(H / 2, -2.25, f"planning horizon  $H = {H}$", ha="center",
            fontsize=11, color="navy")

    # Receding horizon hint: faded "next plan" window
    ax.axvspan(0, H, color="navy", alpha=0.04)
    ax.text(H + 0.15, target, "evaluate each\nsequence by\n$\\sum_t \\hat r_t$",
            ha="left", va="center", fontsize=9, color="0.35")

    ax.set_xlabel("steps into the future")
    ax.set_ylabel("predicted state (model rollout)")
    ax.set_title("Model Predictive Control: sample many action sequences over a\n"
                 "horizon, pick the best, execute one step, then re-plan "
                 "(receding horizon)", fontsize=12.5)
    ax.set_xlim(-0.4, H + 1.8)
    ax.set_ylim(-2.6, 4.2)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT / "05_mpc_planning.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Policy-induced model uncertainty over rollout horizon (schematic)
# ---------------------------------------------------------------------------
def plot_compounding_error():
    fig, ax = plt.subplots(figsize=(9, 5.2))

    steps = np.linspace(0, 40, 200)
    center = 0.08 * np.sin(steps / 5)
    disagreement = 0.03 * steps + 0.0025 * steps ** 2
    ax.plot(steps, center, color="C0", lw=2.5, label="ensemble mean (illustrative)")
    ax.fill_between(steps, center - disagreement, center + disagreement,
                    color="C0", alpha=0.20, label="model disagreement / uncertainty")

    for scale, color in [(0.55, "C2"), (0.9, "C1"), (1.2, "C3")]:
        rollout = center + scale * disagreement * np.sin(steps / (4.5 + scale))
        ax.plot(steps, rollout, color=color, lw=1.3, alpha=0.8)

    ax.axvspan(0, 9, color="C2", alpha=0.08)
    ax.text(4.5, -4.5, "near logged data", ha="center",
            fontsize=10, color="C2")
    ax.annotate("planned states can leave data support",
                xy=(25, center[125] + disagreement[125]), xytext=(14, 4.7),
                arrowprops=dict(arrowstyle="->", color="C3"),
                fontsize=10, color="C3")

    ax.text(0.99, 0.03,
            "SCHEMATIC: shape and scale are not a universal error law",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            color="0.35",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.75"))

    ax.set_xlabel("imagined rollout horizon")
    ax.set_ylabel("latent deviation / disagreement (arbitrary units)")
    ax.set_title("Policy-Induced Model Error and Uncertainty", fontsize=13)
    ax.set_xlim(0, 40)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT / "05_compounding_error.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. World Models (Ha & Schmidhuber): V + M + C
# ---------------------------------------------------------------------------
def plot_world_model():
    fig, ax = plt.subplots(figsize=(12, 5))

    # Observation (left)
    box(ax, 0.02, 0.40, 0.13, 0.20, "Observation\n$o_t$",
        facecolor="lightyellow", fontsize=11)

    # Vision (VAE)
    box(ax, 0.21, 0.36, 0.18, 0.28,
        "Vision (V)\nVAE\nencoder/decoder",
        facecolor="#d7ecff", fontsize=11)
    # latent z
    box(ax, 0.45, 0.45, 0.09, 0.10, "$z_t$",
        facecolor="white", fontsize=13)

    # Memory (MDN-RNN)
    box(ax, 0.60, 0.36, 0.18, 0.28,
        "Memory (M)\nMDN-RNN\n$p(z_{t+1})$",
        facecolor="#ffe3d4", fontsize=11, textcolor="firebrick")

    # Controller
    box(ax, 0.84, 0.40, 0.14, 0.20,
        "Controller (C)\n$a_t$",
        facecolor="#dcd6f7", fontsize=11)

    # Arrows: o -> V
    arrow(ax, (0.15, 0.50), (0.21, 0.50), lw=2.2)
    # V -> z
    arrow(ax, (0.39, 0.50), (0.45, 0.50), lw=2.2, color="navy")
    ax.text(0.42, 0.575, "encode", ha="center", fontsize=9, color="navy",
            style="italic")
    # z -> M
    arrow(ax, (0.54, 0.50), (0.60, 0.50), lw=2.2, color="firebrick")
    # z -> C (lower path)
    arrow(ax, (0.495, 0.45), (0.495, 0.24), lw=1.8, color="navy", rad=0.0)
    arrow(ax, (0.495, 0.24), (0.90, 0.24), lw=1.8, color="navy")
    arrow(ax, (0.90, 0.24), (0.90, 0.40), lw=1.8, color="navy")
    ax.text(0.66, 0.205, "latent state $z_t$ (and memory $h_t$) feed the controller",
            ha="center", fontsize=9, color="navy", style="italic")

    # M -> C (memory h_t)
    arrow(ax, (0.78, 0.55), (0.84, 0.55), lw=2.0, color="firebrick")
    ax.text(0.81, 0.62, "$h_t$", ha="center", fontsize=11, color="firebrick")

    # M predicts next z (feedback for dreaming)
    arrow(ax, (0.69, 0.64), (0.69, 0.80), lw=1.8, color="purple")
    arrow(ax, (0.69, 0.80), (0.495, 0.80), lw=1.8, color="purple")
    arrow(ax, (0.495, 0.80), (0.495, 0.55), lw=1.8, color="purple")
    ax.text(0.59, 0.835, "predict next latent $\\hat z_{t+1}$ (used to dream)",
            ha="center", fontsize=9, color="purple", style="italic")

    # Controller action back to environment / model
    arrow(ax, (0.91, 0.40), (0.91, 0.13), lw=1.8, color="darkgreen")
    arrow(ax, (0.91, 0.13), (0.30, 0.13), lw=1.8, color="darkgreen")
    arrow(ax, (0.30, 0.13), (0.30, 0.36), lw=1.8, color="darkgreen")
    ax.text(0.55, 0.10, "action $a_t$ (also conditions the Memory model)",
            ha="center", fontsize=9, color="darkgreen", style="italic")

    ax.set_title("World Models (Ha & Schmidhuber): "
                 "Vision compresses, Memory predicts, Controller acts",
                 fontsize=12.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 0.92)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "05_world_model.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. Dreamer: actor-critic trained on imagined latent rollouts
# ---------------------------------------------------------------------------
def plot_dreamer_imagination():
    fig, ax = plt.subplots(figsize=(11.5, 6))

    # --- Real environment interaction (top, used only to learn the model) ---
    real_y = 0.80
    n_real = 5
    real_x = np.linspace(0.10, 0.55, n_real)
    ax.plot(real_x, [real_y] * n_real, color="darkgreen", lw=2, zorder=2)
    ax.scatter(real_x, [real_y] * n_real, s=120, color="darkgreen",
               zorder=3, edgecolor="black")
    for i, x in enumerate(real_x):
        ax.text(x, real_y + 0.07, f"$o_{i}$", ha="center", fontsize=10,
                color="darkgreen")
    ax.text(0.05, real_y, "REAL", ha="right", va="center", fontsize=12,
            fontweight="bold", color="darkgreen")
    ax.text(0.325, real_y - 0.08,
            "real env interaction  -> fills replay buffer, trains world model",
            ha="center", fontsize=10, color="darkgreen")

    # Replay buffer box
    box(ax, 0.62, real_y - 0.055, 0.16, 0.11, "Replay\nbuffer",
        facecolor="lightyellow", fontsize=10)
    arrow(ax, (0.555, real_y), (0.62, real_y), color="darkgreen", lw=2)

    # World model box (center)
    box(ax, 0.40, 0.52, 0.22, 0.11,
        "Latent dynamics\nmodel (RSSM)",
        facecolor="mistyrose", fontsize=10, textcolor="firebrick")
    arrow(ax, (0.70, real_y - 0.055), (0.55, 0.63), color="firebrick",
          lw=1.8, rad=-0.2)
    ax.text(0.69, 0.69, "learn", ha="center", fontsize=9, color="firebrick",
            style="italic")

    # --- Imagined latent rollout (bottom, used to train actor-critic) ---
    imag_y = 0.26
    n_imag = 6
    imag_x = np.linspace(0.18, 0.72, n_imag)
    # start state seeded from replay buffer / real state
    arrow(ax, (0.50, 0.52), (imag_x[0], imag_y + 0.06), color="purple",
          lw=1.8, rad=0.2)
    ax.text(0.34, 0.40, "seed from a real state,\nthen roll forward in latent\n"
                        "space using the prior (NO observations)",
            ha="center", fontsize=9, color="purple", style="italic")

    ax.plot(imag_x, [imag_y] * n_imag, color="purple", lw=2,
            ls="--", zorder=2)
    ax.scatter(imag_x, [imag_y] * n_imag, s=120, color="mediumpurple",
               zorder=3, edgecolor="black")
    for i, x in enumerate(imag_x):
        ax.text(x, imag_y - 0.075, f"$z_{i}$", ha="center", fontsize=10,
                color="purple")
        if i < n_imag - 1:
            ax.text((imag_x[i] + imag_x[i + 1]) / 2, imag_y + 0.045,
                    f"$\\hat a_{i}$", ha="center", fontsize=9, color="purple")
    ax.text(0.13, imag_y, "IMAGINED", ha="right", va="center", fontsize=12,
            fontweight="bold", color="purple")

    # Actor-critic box trained on imagination
    box(ax, 0.80, imag_y - 0.06, 0.17, 0.12, "Actor-Critic\ntrained here",
        facecolor="#dcd6f7", fontsize=10)
    arrow(ax, (0.72, imag_y), (0.80, imag_y), color="purple", lw=2)
    ax.text(0.50, 0.055,
            "policy optimization happens ENTIRELY on imagined latent "
            "trajectories\n(no real environment steps during planning)",
            ha="center", fontsize=10, color="purple", fontweight="bold")

    # Divider note between real and imagined
    ax.axhline(0.52 + 0.16, color="0.85", lw=1, ls=":")

    ax.set_title("Dreamer: learn a latent world model from real data, then "
                 "train the\nactor-critic on imagined rollouts in latent space",
                 fontsize=12.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.0, 0.95)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "05_dreamer_imagination.png", dpi=150,
                bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_modelbased_vs_modelfree()
    plot_dyna_architecture()
    plot_mpc_planning()
    plot_compounding_error()
    plot_world_model()
    plot_dreamer_imagination()
    print("All 6 figures generated in:", OUT)
