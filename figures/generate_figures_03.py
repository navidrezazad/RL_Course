"""
Generate figures for 03_function_approximation.md (Part III of the RL roadmap).

Run from this directory:
    python3 generate_figures_03.py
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
# 1. Tabular lookup vs. function approximation
# ---------------------------------------------------------------------------
def plot_tabular_vs_approx():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # ---- Left: lookup table ----
    ax = axes[0]
    rng = np.random.default_rng(7)
    n = 5
    vals = rng.uniform(-1, 1, size=(n, n))
    im = ax.imshow(vals, cmap="RdYlGn", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center",
                    fontsize=9, color="black")
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.set_title("Tabular: one stored value per state\n"
                 r"$v(s)$ as a lookup table — no generalization", fontsize=12)
    ax.set_xlabel(r"$|\mathcal{S}|$ entries to store and learn separately")

    # ---- Right: function approximation fitting scattered points ----
    ax = axes[1]
    rng = np.random.default_rng(3)
    xs = np.linspace(0, 1, 500)
    true = np.sin(2 * np.pi * xs) * 0.7 + 0.4 * xs

    # Sampled (observed) states
    xobs = np.sort(rng.uniform(0, 1, 12))
    yobs = np.sin(2 * np.pi * xobs) * 0.7 + 0.4 * xobs + rng.normal(0, 0.08, xobs.size)

    # Smooth fit (polynomial) standing in for v_hat(s; w)
    coef = np.polyfit(xobs, yobs, 5)
    yfit = np.polyval(coef, xs)

    ax.plot(xs, yfit, color="darkblue", linewidth=2.5,
            label=r"$\hat{v}(s; \mathbf{w})$  (parameterized fit)")
    ax.scatter(xobs, yobs, s=55, color="crimson", edgecolor="black",
               zorder=5, label="observed states")
    ax.set_title("Function approximation: a parameterized curve\n"
                 r"generalizes to unseen, nearby states", fontsize=12)
    ax.set_xlabel(r"state $s$ (continuous feature)")
    ax.set_ylabel(r"value $\hat{v}(s; \mathbf{w})$")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # Annotation: a never-seen state still gets a value
    snew = 0.62
    ax.axvline(snew, linestyle="--", color="gray", alpha=0.7)
    ax.annotate("unseen state\nstill gets a value",
                xy=(snew, np.polyval(coef, snew)),
                xytext=(snew - 0.36, np.polyval(coef, snew) + 0.7),
                arrowprops=dict(arrowstyle="->", color="black"),
                fontsize=9, ha="center")

    fig.suptitle("Why move from tables to parameterized functions?",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT / "03_tabular_vs_approx.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Tile coding: overlapping offset tilings
# ---------------------------------------------------------------------------
def plot_tile_coding():
    fig, ax = plt.subplots(figsize=(7.5, 7.5))

    span = 1.0          # state space extent per axis
    ntiles = 4          # tiles per axis per tiling
    width = span / ntiles
    tilings = [
        (0.00, 0.00, "C0", "Tiling 1"),
        (0.28, 0.16, "C1", "Tiling 2"),
        (0.16, 0.30, "C3", "Tiling 3"),
    ]

    # The single query state
    sx, sy = 0.57, 0.46

    handles = []
    for ox, oy, color, label in tilings:
        ofx = (ox - 0.5) * width
        ofy = (oy - 0.5) * width
        # draw the grid lines for this tiling
        for k in range(-1, ntiles + 2):
            ax.plot([ofx + k * width, ofx + k * width], [-0.25, span + 0.25],
                    color=color, alpha=0.55, linewidth=1.3)
            ax.plot([-0.25, span + 0.25], [ofy + k * width, ofy + k * width],
                    color=color, alpha=0.55, linewidth=1.3)
        # find the active tile containing (sx, sy) for this tiling
        ix = int(np.floor((sx - ofx) / width))
        iy = int(np.floor((sy - ofy) / width))
        tile_x = ofx + ix * width
        tile_y = ofy + iy * width
        ax.add_patch(plt.Rectangle((tile_x, tile_y), width, width,
                                   facecolor=color, alpha=0.30,
                                   edgecolor=color, linewidth=2.0))
        handles.append(mpatches.Patch(facecolor=color, alpha=0.5,
                                      edgecolor=color, label=label))

    # the query state point
    ax.scatter([sx], [sy], s=160, color="black", zorder=6,
               edgecolor="white", linewidth=1.5)
    ax.annotate("state $s$", xy=(sx, sy), xytext=(sx + 0.13, sy + 0.16),
                arrowprops=dict(arrowstyle="->", color="black"),
                fontsize=12, fontweight="bold")

    ax.set_xlim(-0.18, span + 0.18)
    ax.set_ylim(-0.18, span + 0.18)
    ax.set_aspect("equal")
    ax.set_xlabel("state dimension 1")
    ax.set_ylabel("state dimension 2")
    ax.set_title("Tile Coding: each offset tiling activates exactly one tile\n"
                 "(shaded). The feature vector is sparse and binary.", fontsize=12)
    ax.legend(handles=handles, loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / "03_tile_coding.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. The deadly triad (three-circle Venn diagram)
# ---------------------------------------------------------------------------
def plot_deadly_triad():
    fig, ax = plt.subplots(figsize=(8, 8))

    r = 0.33
    # Three circle centers in a triangle
    centers = {
        "Function\nApproximation": (0.38, 0.62),
        "Bootstrapping": (0.62, 0.62),
        "Off-policy": (0.50, 0.40),
    }
    colors = ["C0", "C1", "C2"]
    label_pos = {
        "Function\nApproximation": (0.21, 0.80),
        "Bootstrapping": (0.79, 0.80),
        "Off-policy": (0.50, 0.18),
    }

    for (name, c), col in zip(centers.items(), colors):
        ax.add_patch(plt.Circle(c, r, facecolor=col, alpha=0.30,
                                edgecolor=col, linewidth=2.0))
        ax.text(*label_pos[name], name, ha="center", va="center",
                fontsize=13, fontweight="bold", color=col)

    # Centroid = where all three overlap
    cx = np.mean([c[0] for c in centers.values()])
    cy = np.mean([c[1] for c in centers.values()])

    # Highlight the triple intersection with a small red marker + halo
    ax.add_patch(plt.Circle((cx, cy), 0.085, facecolor="red", alpha=0.55,
                            edgecolor="darkred", linewidth=2.0, zorder=5))
    ax.annotate("DIVERGENCE\nRISK",
                xy=(cx, cy), xytext=(0.50, -0.02),
                arrowprops=dict(arrowstyle="->", color="darkred", linewidth=2),
                ha="center", va="center", fontsize=13, fontweight="bold",
                color="darkred")

    ax.text(0.5, 1.04, "The Deadly Triad", ha="center", fontsize=16,
            fontweight="bold")
    ax.text(0.5, 0.97, "All three together can cause divergence; any two are safe.",
            ha="center", fontsize=10, style="italic", color="gray")

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.10, 1.10)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "03_deadly_triad.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. DQN architecture block diagram
# ---------------------------------------------------------------------------
def plot_dqn_architecture():
    fig, ax = plt.subplots(figsize=(13, 6.5))

    def box(x, y, w, h, text, fc, fontsize=11, weight="bold"):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc,
                                   edgecolor="black", linewidth=1.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight=weight)

    def arrow(x0, y0, x1, y1, color="black", lw=2.0, style="->"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle=style, lw=lw, color=color))

    # --- Main forward path (online network) ---
    box(0.02, 0.55, 0.13, 0.22, "State /\npixels\n$s$", "lightyellow")
    box(0.20, 0.55, 0.15, 0.22, "Conv\nlayers", "lightsteelblue")
    box(0.40, 0.55, 0.15, 0.22, "Hidden\n(fully conn.)", "lightsteelblue")
    box(0.60, 0.50, 0.15, 0.32,
        "$Q(s,a_1)$\n$Q(s,a_2)$\n...\n$Q(s,a_n)$",
        "lightgreen", fontsize=10)

    arrow(0.15, 0.66, 0.20, 0.66)
    arrow(0.35, 0.66, 0.40, 0.66)
    arrow(0.55, 0.66, 0.60, 0.66)
    ax.text(0.475, 0.86, "Online network  $Q(s,a;\\,\\theta)$",
            ha="center", fontsize=12, fontweight="bold", color="darkblue")

    # --- Experience replay buffer ---
    box(0.02, 0.08, 0.26, 0.20, "Experience Replay Buffer\n"
        r"$\mathcal{D} = \{(s,a,r,s')\}$", "lightcoral", fontsize=10)
    # transitions stored into buffer
    arrow(0.085, 0.55, 0.085, 0.28, color="gray", lw=1.6)
    ax.text(0.105, 0.41, "store\n$(s,a,r,s')$", ha="left", va="center",
            fontsize=9, color="gray")
    # minibatch sampled from buffer
    arrow(0.28, 0.18, 0.46, 0.18, color="darkred", lw=2.0)
    ax.text(0.37, 0.225, "sample\nminibatch", ha="center", va="center",
            fontsize=9, color="darkred")

    # --- Target network ---
    box(0.46, 0.08, 0.26, 0.20,
        "Target Network\n" r"$Q(s',a';\,\theta^{-})$", "wheat", fontsize=10)
    # target network feeds the TD target
    arrow(0.72, 0.18, 0.82, 0.18, color="black", lw=2.0)
    box(0.82, 0.06, 0.16, 0.24,
        "TD target\n" r"$r + \gamma \max_{a'} Q(s',a';\theta^{-})$",
        "honeydew", fontsize=9)

    # periodic copy from online -> target
    arrow(0.675, 0.50, 0.59, 0.28, color="purple", lw=1.8, style="-|>")
    ax.text(0.70, 0.39, "copy θ → θ⁻\nevery C steps", ha="left", va="center",
            fontsize=9, color="purple")

    # loss / gradient back to online net
    arrow(0.90, 0.30, 0.90, 0.50, color="darkgreen", lw=1.8)
    arrow(0.90, 0.50, 0.75, 0.58, color="darkgreen", lw=1.8)
    ax.text(0.955, 0.42, "minimize\nTD loss", ha="center", va="center",
            fontsize=9, color="darkgreen", rotation=90)

    ax.set_title("Deep Q-Network (DQN): online net, replay buffer, and target network",
                 fontsize=13)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 0.95)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "03_dqn_architecture.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. Dueling network architecture
# ---------------------------------------------------------------------------
def plot_dueling_network():
    fig, ax = plt.subplots(figsize=(12, 6))

    def box(x, y, w, h, text, fc, fontsize=11, weight="bold"):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc,
                                   edgecolor="black", linewidth=1.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight=weight)

    def arrow(x0, y0, x1, y1, color="black", lw=2.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", lw=lw, color=color))

    # Input + shared features
    box(0.02, 0.40, 0.12, 0.20, "State\n$s$", "lightyellow")
    box(0.18, 0.38, 0.16, 0.24, "Shared\nfeature\nlayers", "lightsteelblue", fontsize=10)
    arrow(0.14, 0.50, 0.18, 0.50)

    # Split into two streams
    arrow(0.34, 0.55, 0.42, 0.72)   # to value stream
    arrow(0.34, 0.45, 0.42, 0.28)   # to advantage stream

    # Value stream
    box(0.42, 0.66, 0.16, 0.14, "Value stream", "honeydew", fontsize=10)
    box(0.62, 0.66, 0.12, 0.14, "$V(s)$\n(scalar)", "palegreen", fontsize=10)
    arrow(0.58, 0.73, 0.62, 0.73)

    # Advantage stream
    box(0.42, 0.20, 0.16, 0.14, "Advantage\nstream", "lavender", fontsize=10)
    box(0.62, 0.18, 0.12, 0.18, "$A(s,a)$\n(vector,\none per action)",
        "thistle", fontsize=9)
    arrow(0.58, 0.27, 0.62, 0.27)

    # Combine node
    box(0.80, 0.40, 0.17, 0.20,
        r"$Q = V +$" "\n" r"$(A - \overline{A})$", "lightgreen", fontsize=11)
    arrow(0.74, 0.73, 0.80, 0.57, color="darkgreen")
    arrow(0.74, 0.27, 0.80, 0.43, color="purple")

    ax.text(0.50, 0.92,
            r"Dueling DQN: $Q(s,a) = V(s) + \left(A(s,a) - "
            r"\frac{1}{|\mathcal{A}|}\sum_{a'} A(s,a')\right)$",
            ha="center", fontsize=12, fontweight="bold")
    ax.text(0.885, 0.34, "recombine streams", ha="center", fontsize=9,
            style="italic", color="gray")

    ax.set_title("Dueling architecture: separate value and advantage streams",
                 fontsize=13)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.10, 1.0)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "03_dueling_network.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. Rainbow component map (schematic, not a quantitative ablation)
# ---------------------------------------------------------------------------
def plot_rainbow_ablation():
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    components = [
        ("Double DQN", "selection / evaluation bias"),
        ("Dueling", "state-value representation"),
        ("Prioritized replay", "which data to revisit"),
        ("Multi-step returns", "backup depth"),
        ("Distributional RL", "return uncertainty"),
        ("Noisy nets", "directed exploration"),
    ]
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(components)))
    positions = [(1, 4), (4.5, 4), (8, 4), (1, 1.6), (4.5, 1.6), (8, 1.6)]

    for (title, role), (x, y), color in zip(components, positions, colors):
        rect = mpatches.FancyBboxPatch(
            (x, y), 3, 1.35, boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="black", linewidth=1.3, alpha=0.9,
        )
        ax.add_patch(rect)
        ax.text(x + 1.5, y + 0.86, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color="white")
        ax.text(x + 1.5, y + 0.38, role, ha="center", va="center",
                fontsize=9, color="white")

    ax.text(6, 6.35, "Rainbow DQN: six components address different failure modes",
            ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(6, 5.85,
            "Conceptual map — not a quantitative reproduction of the paper's ablation",
            ha="center", va="center", fontsize=10, color="0.35")
    ax.text(6, 0.55,
            "Empirical contributions depend on environment, metric, interactions, and implementation.",
            ha="center", va="center", fontsize=10, color="0.3")
    plt.tight_layout()
    plt.savefig(OUT / "03_rainbow_ablation.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_tabular_vs_approx()
    plot_tile_coding()
    plot_deadly_triad()
    plot_dqn_architecture()
    plot_dueling_network()
    plot_rainbow_ablation()
    print("All 6 figures generated in:", OUT)
