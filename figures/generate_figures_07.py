"""
Generate figures for 07_practical_mathematical.md (Part VII of the RL roadmap).

Run from this directory:
    python3 generate_figures_07.py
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
# 1. SGD vs full-batch gradient descent
# ---------------------------------------------------------------------------
def plot_sgd_convergence():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Anisotropic quadratic bowl: L(x, y) = a x^2 + b y^2
    a, b = 1.0, 6.0

    def loss(x, y):
        return a * x ** 2 + b * y ** 2

    def grad(x, y):
        return np.array([2 * a * x, 2 * b * y])

    # ---- Left panel: contour with GD vs SGD paths ----
    ax = axes[0]
    xs = np.linspace(-5.5, 5.5, 400)
    ys = np.linspace(-3.0, 3.0, 400)
    X, Y = np.meshgrid(xs, ys)
    Z = loss(X, Y)
    ax.contour(X, Y, Z, levels=np.logspace(-0.5, 2.4, 14), cmap="Greys", alpha=0.6,
               linewidths=0.9)

    start = np.array([-5.0, 2.6])
    lr = 0.06

    # Full-batch GD: exact gradient, smooth path
    p = start.copy()
    gd_path = [p.copy()]
    for _ in range(60):
        p = p - lr * grad(*p)
        gd_path.append(p.copy())
    gd_path = np.array(gd_path)

    # SGD: noisy gradient estimate, zig-zagging path
    rng = np.random.default_rng(0)
    p = start.copy()
    sgd_path = [p.copy()]
    for _ in range(60):
        noise = rng.normal(0, 1.6, size=2)
        p = p - lr * (grad(*p) + noise)
        sgd_path.append(p.copy())
    sgd_path = np.array(sgd_path)

    ax.plot(sgd_path[:, 0], sgd_path[:, 1], "-o", color="C1", markersize=3,
            linewidth=1.2, alpha=0.85, label="SGD (noisy gradient)")
    ax.plot(gd_path[:, 0], gd_path[:, 1], "-o", color="C0", markersize=3,
            linewidth=1.8, label="Full-batch GD (exact gradient)")
    ax.plot(0, 0, marker="*", color="crimson", markersize=20, zorder=5,
            label="minimum $\\theta^*$")
    ax.plot(*start, marker="s", color="black", markersize=8, zorder=5)
    ax.annotate("start $\\theta_0$", xy=start, xytext=(start[0] + 0.2, start[1] + 0.25),
                fontsize=10)
    ax.set_xlabel(r"parameter $\theta_1$")
    ax.set_ylabel(r"parameter $\theta_2$")
    ax.set_title("Path on the loss surface")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(-5.8, 3.2)
    ax.set_ylim(-3.0, 3.0)

    # ---- Right panel: loss vs iterations ----
    ax = axes[1]
    gd_loss = np.array([loss(*p) for p in gd_path])
    sgd_loss = np.array([loss(*p) for p in sgd_path])
    it = np.arange(len(gd_loss))
    ax.plot(it, sgd_loss, color="C1", linewidth=1.3, alpha=0.85,
            label="SGD (noisy descent)")
    ax.plot(it, gd_loss, color="C0", linewidth=2.0, label="Full-batch GD (smooth)")
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss $L(\\theta)$ (log scale)")
    ax.set_title("Loss vs iterations")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("SGD vs Full-Batch Gradient Descent: noise lets SGD wander but it still converges",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT / "07_sgd_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Importance sampling: target p, proposal q, and weights w = p/q
# ---------------------------------------------------------------------------
def _gauss(x, mu, sigma):
    return np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))


def plot_importance_sampling():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    x = np.linspace(-6, 8, 800)

    configs = [
        # (q_mu, q_sigma, title, good)
        (0.3, 1.3, "Good overlap: weights stay near 1", True),
        (3.2, 1.0, "Poor overlap: weights blow up in p's tail", False),
    ]
    # Target p: same in both panels
    p_mu, p_sigma = 0.0, 1.0

    for ax, (q_mu, q_sigma, title, good) in zip(axes, configs):
        p = _gauss(x, p_mu, p_sigma)
        q = _gauss(x, q_mu, q_sigma)
        w = p / q  # importance weight p/q

        ax.fill_between(x, p, color="C0", alpha=0.30)
        ax.plot(x, p, color="C0", linewidth=2, label="target $p(x)$")
        ax.fill_between(x, q, color="C1", alpha=0.20)
        ax.plot(x, q, color="C1", linewidth=2, label="proposal $q(x)$")
        ax.set_xlabel("x")
        ax.set_ylabel("density")
        ax.set_ylim(0, 0.62)
        ax.set_xlim(-6, 8)

        # Importance weight on a twin axis (clipped so the spike is visible)
        ax2 = ax.twinx()
        w_clip = np.clip(w, 0, 25)
        ax2.plot(x, w_clip, color="crimson", linewidth=1.8, linestyle="--",
                 label="weight $w=p/q$")
        ax2.set_ylabel("importance weight $w(x)$", color="crimson")
        ax2.tick_params(axis="y", labelcolor="crimson")
        ax2.set_ylim(0, 26)

        if good:
            ax2.text(-5.6, 4.5, "$w \\approx 1$\n(low variance)", color="crimson",
                     fontsize=10)
        else:
            ax2.annotate("weight explodes\nwhere $q \\ll p$\n(high variance)",
                         xy=(-2.4, 24), xytext=(-5.8, 15), color="crimson",
                         fontsize=10,
                         arrowprops=dict(arrowstyle="->", color="crimson"))

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
        ax.set_title(title)

    fig.suptitle(r"Importance Sampling: $\mathbb{E}_p[f]=\mathbb{E}_q[\frac{p}{q}f]$  "
                 r"— variance explodes when $p$ and $q$ disagree",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT / "07_importance_sampling.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Forward vs reverse KL fitting a Gaussian to a bimodal target
# ---------------------------------------------------------------------------
def plot_forward_vs_reverse_kl():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    x = np.linspace(-8, 8, 1000)

    # Bimodal target p: mixture of two Gaussians
    p = 0.5 * _gauss(x, -3.0, 1.0) + 0.5 * _gauss(x, 3.0, 1.0)

    # Forward KL D(p||q): mean/variance matching -> mass-covering, spreads across modes.
    # Best single Gaussian matches the moments of p.
    mean_p = np.trapezoid(x * p, x)
    var_p = np.trapezoid((x - mean_p) ** 2 * p, x)
    q_fwd = _gauss(x, mean_p, np.sqrt(var_p))

    # Reverse KL D(q||p): mode-seeking -> collapses onto a single mode.
    q_rev = _gauss(x, 3.0, 1.0)

    for ax, q, kl_label, descr, color in [
        (axes[0], q_fwd, r"Forward KL: $D_{KL}(p\,\|\,q)$",
         "mass-covering / mean-seeking\n$q$ stretches to cover BOTH modes\n(puts mass where $p$ has none)",
         "C2"),
        (axes[1], q_rev, r"Reverse KL: $D_{KL}(q\,\|\,p)$",
         "mode-seeking / zero-forcing\n$q$ collapses onto ONE mode\n(ignores the other entirely)",
         "C3"),
    ]:
        ax.fill_between(x, p, color="C0", alpha=0.25)
        ax.plot(x, p, color="C0", linewidth=2, label="target $p$ (bimodal)")
        ax.plot(x, q, color=color, linewidth=2.4, label="fitted Gaussian $q$")
        ax.set_xlabel("x")
        ax.set_ylabel("density")
        ax.set_title(kl_label)
        ax.set_xlim(-8, 8)
        ax.set_ylim(0, 0.42)
        ax.legend(loc="upper left", fontsize=9)
        ax.text(0.5, 0.97, descr, transform=ax.transAxes, ha="center", va="top",
                fontsize=10, color=color,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor=color, alpha=0.9))

    fig.suptitle("Forward vs Reverse KL: fitting one Gaussian to a two-mode target",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT / "07_forward_vs_reverse_kl.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Entropy: Bernoulli entropy curve + example distributions
# ---------------------------------------------------------------------------
def plot_entropy():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    # ---- Left: Bernoulli entropy H(p) vs p ----
    ax = axes[0]
    p = np.linspace(1e-6, 1 - 1e-6, 500)
    H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    ax.plot(p, H, color="C0", linewidth=2.4)
    ax.fill_between(p, H, color="C0", alpha=0.12)
    ax.axvline(0.5, linestyle="--", color="gray", alpha=0.6)
    ax.plot(0.5, 1.0, marker="o", color="crimson", markersize=9, zorder=5)
    ax.annotate("max entropy\n(most uncertain)\n$p=0.5,\\ H=1$ bit",
                xy=(0.5, 1.0), xytext=(0.55, 0.55), fontsize=10, color="crimson",
                arrowprops=dict(arrowstyle="->", color="crimson"))
    ax.annotate("near-deterministic\n(low entropy)", xy=(0.02, 0.05),
                xytext=(0.12, 0.30), fontsize=10, color="darkgreen",
                arrowprops=dict(arrowstyle="->", color="darkgreen"))
    ax.set_xlabel("probability $p$ of outcome 1")
    ax.set_ylabel("entropy $H(p)$  (bits)")
    ax.set_title("Entropy of a coin flip (Bernoulli)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.grid(alpha=0.3)

    # ---- Right: three example 5-action distributions with their entropy ----
    ax = axes[1]
    actions = np.arange(1, 6)
    dists = [
        ("Uniform\n(max entropy)", np.ones(5) / 5, "C0"),
        ("Skewed", np.array([0.45, 0.25, 0.15, 0.10, 0.05]), "C1"),
        ("Peaked / near-\ndeterministic", np.array([0.86, 0.05, 0.05, 0.02, 0.02]), "C3"),
    ]
    width = 0.26
    for i, (name, d, c) in enumerate(dists):
        H_nats = -np.sum(d * np.log(d))
        ax.bar(actions + (i - 1) * width, d, width=width, color=c, alpha=0.85,
               label=f"{name}\n$H={H_nats:.2f}$ nats")
    ax.set_xlabel("action")
    ax.set_ylabel("probability")
    ax.set_xticks(actions)
    ax.set_title("Entropy across action distributions")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Entropy: maximal for uniform (most random), minimal for peaked (deterministic)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT / "07_entropy.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 5. Contraction mapping / Banach fixed point
# ---------------------------------------------------------------------------
def plot_contraction_mapping():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # ---- Left: geometric decay of the error ||v_k - v*|| <= gamma^k ||v_0 - v*|| ----
    ax = axes[0]
    k = np.arange(0, 41)
    d0 = 1.0
    for gamma, color in [(0.5, "C0"), (0.9, "C1"), (0.99, "C2")]:
        ax.semilogy(k, d0 * gamma ** k, "-o", markersize=3, color=color,
                    linewidth=1.8, label=f"$\\gamma = {gamma}$")
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"error $\|v_k - v^*\|_\infty$ (log scale)")
    ax.set_title(r"Geometric convergence: $\|v_k - v^*\| \leq \gamma^k \|v_0 - v^*\|$")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3, which="both")
    ax.set_xlim(0, 40)

    # ---- Right: cobweb plot of iterating a contraction T toward its fixed point ----
    ax = axes[1]
    gamma = 0.6
    # Affine contraction T(v) = gamma*v + c (slope |gamma| < 1). Fixed point v* = c/(1-gamma).
    c = 1.2
    v_star = c / (1 - gamma)

    v = np.linspace(0, 5, 200)
    ax.plot(v, gamma * v + c, color="C0", linewidth=2,
            label=r"$T(v)=\gamma v + c$  (slope $\gamma<1$)")
    ax.plot(v, v, color="gray", linewidth=1.4, linestyle="--", label="$y = v$")

    # Cobweb iterations starting far from the fixed point
    x0 = 0.2
    xc = x0
    first = True
    for _ in range(12):
        y = gamma * xc + c          # apply T: go vertically to the curve
        ax.plot([xc, xc], [xc, y], color="crimson", linewidth=1.1,
                label="iterates $T^k v_0$" if first else None)
        ax.plot([xc, y], [y, y], color="crimson", linewidth=1.1)  # go to y=x line
        xc = y
        first = False
    ax.plot(v_star, v_star, marker="*", color="black", markersize=18, zorder=6)
    ax.annotate("fixed point $v^* = T v^*$", xy=(v_star, v_star),
                xytext=(v_star - 2.4, v_star + 0.4), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("$v$")
    ax.set_ylabel("$T(v)$")
    ax.set_title("Cobweb: repeated Bellman backups converge to $v^*$")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")

    fig.suptitle("Contraction Mapping (Banach Fixed Point): iterating a contraction converges geometrically",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT / "07_contraction_mapping.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 6. RL debugging diagnostics: reward, value calibration, policy entropy
# ---------------------------------------------------------------------------
def plot_debugging_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    rng = np.random.default_rng(7)

    # ---- (a) Healthy vs unhealthy reward curves ----
    ax = axes[0]
    t = np.arange(0, 500)
    healthy = 200 * (1 - np.exp(-t / 120)) + rng.normal(0, 8, t.size)
    # Unhealthy: rises then collapses (instability / policy collapse)
    unhealthy = 200 * (1 - np.exp(-t / 90))
    collapse = np.where(t > 230, (t - 230) * 1.4, 0)
    unhealthy = unhealthy - collapse + rng.normal(0, 10, t.size)
    ax.plot(t, healthy, color="C2", linewidth=1.6, label="healthy (rises, plateaus)")
    ax.plot(t, unhealthy, color="C3", linewidth=1.6, label="unhealthy (collapses)")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("training iteration")
    ax.set_ylabel("episode return")
    ax.set_title("(a) Reward curve")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.3)

    # ---- (b) Value calibration: predicted value vs actual return ----
    ax = axes[1]
    actual = rng.uniform(-2, 10, 250)
    good_pred = actual + rng.normal(0, 0.7, actual.size)        # tracks well
    over_pred = actual * 0.55 + 6 + rng.normal(0, 0.7, actual.size)  # overestimates
    lo, hi = -3, 11
    ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1.4,
            label="perfect ($V=G$)")
    ax.scatter(actual, good_pred, s=12, color="C2", alpha=0.55,
               label="healthy critic (EV $\\approx$ 1)")
    ax.scatter(actual, over_pred, s=12, color="C3", alpha=0.55,
               label="overestimating critic")
    ax.set_xlabel("actual return $G$")
    ax.set_ylabel("predicted value $V$")
    ax.set_title("(b) Value calibration")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    # ---- (c) Policy entropy over time ----
    ax = axes[2]
    H0 = 1.6
    healthy_H = H0 * np.exp(-t / 260) + 0.25 + rng.normal(0, 0.015, t.size)
    collapse_H = H0 * np.exp(-t / 30) + 0.02 + rng.normal(0, 0.01, t.size)
    ax.plot(t, healthy_H, color="C2", linewidth=1.6, label="healthy (gradual decay)")
    ax.plot(t, collapse_H, color="C3", linewidth=1.6,
            label="collapse (too fast → no exploration)")
    ax.set_xlabel("training iteration")
    ax.set_ylabel("policy entropy $\\mathcal{H}(\\pi)$")
    ax.set_title("(c) Policy entropy")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_ylim(0, 1.85)
    ax.grid(alpha=0.3)

    fig.suptitle("RL Debugging Diagnostics: what healthy vs unhealthy training looks like",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUT / "07_debugging_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_sgd_convergence()
    plot_importance_sampling()
    plot_forward_vs_reverse_kl()
    plot_entropy()
    plot_contraction_mapping()
    plot_debugging_curves()
    print("All 6 figures generated in:", OUT)
