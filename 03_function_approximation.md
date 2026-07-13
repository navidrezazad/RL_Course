# Part III: Function Approximation

---

## Learning objectives

By the end of this chapter, you should be able to:

- derive semi-gradient TD with linear features;
- explain the projected Bellman fixed point and the deadly-triad risk pattern;
- implement the stabilizing components of DQN; and
- distinguish architectural extensions from changes to the learning target or data distribution.

**Prerequisites:** Parts I–II, gradients, and least-squares projection.

## 7. Value Function Approximation

### Plain English

Tabular methods store a separate value for every state (or state-action pair). This breaks down when:
- The state space is huge (backgammon: ~10²⁰ states)
- The state space is continuous (robot joint angles, velocities)
- We want to generalize — if we've seen a state, we should know something about *similar* states

The solution: represent the value function with a parameterized function $\hat{v}(s; \mathbf{w})$ where $\mathbf{w}$ is a weight vector. Now we update weights instead of table entries, and similar states automatically get similar values.

![A tabular lookup stores one value per state and cannot generalize, while a parameterized function $\hat{v}(s; \mathbf{w})$ fits the observed states with a smooth curve that also assigns sensible values to unseen ones.](figures/03_tabular_vs_approx.png)

### Setup

We want to approximate $v_\pi(s) \approx \hat{v}(s; \mathbf{w})$ where $\mathbf{w} \in \mathbb{R}^d$ and $d \ll |\mathcal{S}|$.

The objective — minimize mean squared value error weighted by state distribution $\mu$:

$$\overline{VE}(\mathbf{w}) = \sum_{s \in \mathcal{S}} \mu(s) \left[ v_\pi(s) - \hat{v}(s; \mathbf{w}) \right]^2$$

We don't know $v_\pi$, but we can use targets from MC or TD as substitutes.

### Stochastic Gradient Descent

General SGD update toward a target $U_t$:

$$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \left[ U_t - \hat{v}(S_t; \mathbf{w}_t) \right] \nabla_\mathbf{w} \hat{v}(S_t; \mathbf{w}_t)$$

Different choices of target $U_t$:
- **MC target:** $U_t = G_t$ — true gradient, unbiased, converges to local minimum
- **TD target:** $U_t = R_{t+1} + \gamma \hat{v}(S_{t+1}; \mathbf{w}_t)$ — semi-gradient (because target depends on w)

### Linear Function Approximation

$$\hat{v}(s; \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s) = \sum_{i=1}^d w_i x_i(s)$$

where $\mathbf{x}(s)$ is a feature vector for state $s$.

Gradient: $\nabla_\mathbf{w} \hat{v}(s; \mathbf{w}) = \mathbf{x}(s)$

TD(0) update becomes:

$$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \, \delta_t \, \mathbf{x}(S_t)$$

where $\delta_t = R_{t+1} + \gamma \mathbf{w}_t^\top \mathbf{x}(S_{t+1}) - \mathbf{w}_t^\top \mathbf{x}(S_t)$

**Projected fixed point and convergence.** Let $X$ be the feature matrix, $D_\pi$ the diagonal stationary-state distribution, and $\Pi_{D_\pi}$ the weighted least-squares projection onto the column space of $X$. Under standard on-policy assumptions—an ergodic Markov chain, full-rank features, bounded rewards, and Robbins–Monro step sizes—linear TD(0) converges to the projected Bellman fixed point

$$Xw_{TD}=\Pi_{D_\pi}T^\pi(Xw_{TD}).$$

This is generally **not** the minimizer of the unprojected squared Bellman residual. A standard approximation bound is

$$\|Xw_{TD}-v_\pi\|_{D_\pi}\leq\frac{1}{\sqrt{1-\gamma^2}}\|\Pi_{D_\pi}v_\pi-v_\pi\|_{D_\pi}.$$

The projection explains both the power and the limitation of linear TD: it finds a Bellman-consistent value representable by the chosen features, not necessarily the ordinary least-squares projection of the true value. Unlike the tabular proof in Part II, this argument must account for projection because a Bellman backup need not remain in the span of the features.

### Feature Engineering

Common basis functions for $\mathbf{x}(s)$:

**Polynomials:** $x_i(s) = s^i$ or multivariate monomials. Simple but scale poorly.

**Fourier basis:** $x_i(s) = \cos(i \pi s)$ for $s \in [0,1]$. Good for smooth functions.

**Tile coding:** Overlay multiple offset grids (tilings) over the state space. Each tiling contributes one active feature (the tile containing $s$). Simple, effective, controllable resolution.

```
Tiling 1:       Tiling 2 (offset):
+--+--+--+      +--+--+--+
|  |  |  |       |  |  |  |
+--+--+--+      +--+--+--+
|  |●●|  |      |  |●|  |
+--+--+--+      +--+--+--+

State ● activates one tile in each tiling → sparse binary feature vector
```

![Tile coding overlays several offset grid tilings over the state space; a single state activates exactly one tile per tiling, producing a sparse binary feature vector with controllable resolution.](figures/03_tile_coding.png)

**Radial basis functions:** $x_i(s) = \exp\left(-\frac{\|s - c_i\|^2}{2\sigma_i^2}\right)$ — smooth, localized bumps.

### Semi-Gradient Methods

When using bootstrapping targets (TD, SARSA), the gradient only accounts for the estimate being updated, not the target:

$$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \left[ R_{t+1} + \gamma \hat{v}(S_{t+1}; \mathbf{w}_t) - \hat{v}(S_t; \mathbf{w}_t) \right] \nabla_\mathbf{w} \hat{v}(S_t; \mathbf{w}_t)$$

This is NOT true gradient descent (the target $R_{t+1} + \gamma \hat{v}(S_{t+1}; \mathbf{w})$ also depends on $\mathbf{w}$, but we treat it as fixed). Hence "semi-gradient."

Semi-gradient methods work well in practice with linear approximation, but with nonlinear approximation (neural nets), convergence is not guaranteed.

### The Deadly Triad

Three ingredients that together can cause divergence:

1. **Function approximation** — generalizing across states
2. **Bootstrapping** — using estimates in targets (TD, not MC)
3. **Off-policy learning** — learning about a different policy than the one generating data

The three-way combination is a particularly important route to divergence, but this diagram is a **risk pattern**, not a necessary-and-sufficient safety theorem. For example, nonlinear approximation and bootstrapping can be unstable even on-policy, while carefully designed gradient-TD algorithms can remain stable with all three ingredients.

![The deadly triad: function approximation, bootstrapping, and off-policy learning are each safe in pairs, but their triple intersection (red) carries the risk of divergence.](figures/03_deadly_triad.png)

**Example (Baird's counterexample):** A 7-state MDP with linear function approximation where off-policy semi-gradient TD(0) diverges despite all standard conditions being met.

**Mitigations:**
- Use on-policy methods (eliminates #3)
- Use MC returns (eliminates #2)
- Gradient-TD methods (GTD, GTD2, TDC) — true gradient methods that converge even with all three
- Emphatic-TD: reweights updates to correct for off-policy distribution

### Neural Networks as Function Approximators

Replace linear $\hat{v}(s; \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s)$ with a neural network $\hat{v}(s; \boldsymbol{\theta})$.

Advantages:
- Automatic feature construction (no manual engineering)
- Can represent complex nonlinear value landscapes
- Scales to high-dimensional inputs (images, etc.)

Challenges:
- Non-stationary targets → catastrophic forgetting
- Correlated sequential data → poor gradient estimates
- Bootstrapping + nonlinear approx → instability

These challenges motivate the techniques in DQN.

---

## 8. Deep Q-Networks (DQN) & Extensions

### Plain English

DQN (Mnih et al., 2015) was a breakthrough demonstration of deep RL on 49 Atari games from raw pixels. The same architecture and training recipe were used broadly, but a separate agent was trained for each game. The key contribution was not a new control principle—it remained Q-learning—but a set of stabilizers for neural function approximation.

### Core DQN

Approximate $q_*(s,a) \approx Q(s,a; \boldsymbol{\theta})$ with a neural network.

Loss function:

$$L(\boldsymbol{\theta}) = \frac12\mathbb{E}_{(s,a,r,s',d) \sim \mathcal{D}} \left[ \left( r + \gamma(1-d) \max_{a'} Q(s', a'; \boldsymbol{\theta}^-) - Q(s, a; \boldsymbol{\theta}) \right)^2 \right]$$

Gradient:

With the target treated as a stop-gradient and $\delta=y-Q(s,a;\theta)$,

$$\nabla_{\boldsymbol{\theta}} L = -\mathbb{E}\left[\delta\,\nabla_{\boldsymbol{\theta}}Q(s,a;\boldsymbol{\theta})\right],$$

so gradient descent gives the familiar semi-gradient update $\theta\leftarrow\theta+\alpha\delta\nabla_\theta Q$. Here $d=1$ only for a true terminal transition; time-limit truncations normally retain the bootstrap.

Two critical stabilization techniques:

### Experience Replay

Store transitions $(s, a, r, s')$ in a replay buffer $\mathcal{D}$ (capacity ~10⁶). Sample random minibatches for training.

Why it helps:
- Breaks temporal correlations in sequential data
- Each transition is reused many times (data efficiency)
- Smooths over the data distribution (stabilizes learning)

### Target Networks

Maintain a separate network $\boldsymbol{\theta}^-$ for computing targets. Update it slowly:
- Hard update: copy $\boldsymbol{\theta} \to \boldsymbol{\theta}^-$ every $C$ steps
- Soft update: $\boldsymbol{\theta}^- \leftarrow \tau \boldsymbol{\theta} + (1-\tau)\boldsymbol{\theta}^-$ each step (τ ≈ 0.005)

Why: if we use the same network for both prediction and target, the target keeps moving as we update — like a dog chasing its tail. The frozen target provides a stable regression target for $C$ steps.

![DQN architecture: the online network maps states (or pixels) through convolutional and hidden layers to one Q-value per action, while an experience replay buffer supplies decorrelated minibatches and a separate, periodically-copied target network computes the TD target.](figures/03_dqn_architecture.png)

### Double DQN

**Problem:** Standard Q-learning overestimates values. The max operator uses the same values to both *select* and *evaluate* actions:

$$\mathbb{E}[\max_a Q(s,a)] \geq \max_a \mathbb{E}[Q(s,a)]$$

(Jensen's inequality — max of noisy estimates is biased upward)

**Fix:** Decouple selection and evaluation using two networks:

$$Y_t^{DDQN} = R_{t+1} + \gamma Q\left(S_{t+1}, \arg\max_{a'} Q(S_{t+1}, a'; \boldsymbol{\theta}); \boldsymbol{\theta}^-\right)$$

- Online network $\boldsymbol{\theta}$ selects the best action
- Target network $\boldsymbol{\theta}^-$ evaluates that action

### Dueling DQN

Decompose Q into two streams:

$$Q(s, a; \boldsymbol{\theta}) = V(s; \boldsymbol{\theta}_V) + A(s, a; \boldsymbol{\theta}_A) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a'; \boldsymbol{\theta}_A)$$

- $V(s)$: how good is this state in general?
- $A(s,a)$: how much better is action $a$ than average?

The subtraction of mean advantages ensures identifiability (otherwise $V$ and $A$ are not unique).

**Why it helps:** In many states, the action doesn't matter much (you're far from any obstacle). The value stream can learn this without needing to figure out each action's Q. Learning "this state is bad regardless of action" is easier than learning "Q(s,left)=-50, Q(s,right)=-50, Q(s,up)=-50..."

![Dueling architecture: shared feature layers split into a scalar value stream $V(s)$ and a per-action advantage stream $A(s,a)$, which recombine as $Q = V + (A - \overline{A})$ so the value of a state can be learned independently of the action.](figures/03_dueling_network.png)

### Prioritized Experience Replay

Not all transitions are equally useful for learning. Prioritize transitions with high TD error:

$$p_i = |\delta_i| + \epsilon$$

Sampling probability:

$$P(i) = \frac{p_i^\alpha}{\sum_k p_k^\alpha}$$

- $\alpha = 0$: uniform sampling (standard replay)
- $\alpha = 1$: full prioritization

**Importance sampling correction** (because we've biased the sampling):

$$w_i = \left( \frac{1}{N} \cdot \frac{1}{P(i)} \right)^\beta$$

β annealed from some initial value to 1 over training.

### Noisy Nets

Replace ε-greedy exploration with parametric noise in the network weights:

$$y = (\mathbf{b} + \mathbf{W}x) + (\mathbf{b}_{noisy} \odot \epsilon^b + (\mathbf{W}_{noisy} \odot \epsilon^W) x)$$

The network learns when and where to explore. State-dependent exploration rather than random dithering.

### Rainbow DQN

Combines all six extensions:
1. Double DQN
2. Dueling architecture
3. Prioritized replay
4. Multi-step returns ($n$-step TD target)
5. Distributional RL (C51 — learn full return distribution)
6. Noisy nets

Together these components produced state-of-the-art Atari results at the time of publication. The original ablation shows that contributions are environment- and metric-dependent; it should not be read as a theorem that every component independently or monotonically helps.

![Conceptual map of Rainbow: six extensions address distinct failure modes—selection bias, representation, replay allocation, backup depth, return uncertainty, and exploration. This is a schematic, not a quantitative reproduction of the paper's ablation.](figures/03_rainbow_ablation.png)

### Distributional RL (C51)

Instead of learning the expected return $Q(s,a) = \mathbb{E}[G_t]$, learn the full distribution of returns.

Represent the distribution as a categorical over $N$ atoms $\{z_1, \ldots, z_N\}$:

$$Z(s,a) \approx \sum_{i=1}^N p_i(s,a) \, \delta_{z_i}$$

For a fixed policy, the distributional Bellman equation is

$$Z^\pi(s,a) \stackrel{D}{=} R + \gamma(1-d)Z^\pi(S', A'), \qquad A'\sim\pi(\cdot\mid S').$$

Control variants specify how $A'$ is selected and project the shifted distribution back onto the fixed C51 atom support. Train by cross-entropy—equivalently, forward KL up to a target-dependent constant—between the projected target and the prediction.

**Why learn distributions?** Even if you only use the mean for decisions, training on the full distribution gives richer gradients and better representations. It also enables risk-sensitive control.

---

## Knowledge check and exercises

1. Explain why a semi-gradient ignores the derivative of its bootstrap target.
2. Give one instability that is not fully described by the deadly triad.
3. Derive the Double-DQN target and identify which network selects and which evaluates.
4. **Implementation:** train DQN with and without replay and target networks; report terminal handling, seeds, and the resulting failure modes.

**Primary readings:** Sutton and Barto, Chapters 9–11; Tsitsiklis and Van Roy (1997), “An Analysis of Temporal-Difference Learning with Function Approximation”; Mnih et al. (2015), “Human-level control through deep reinforcement learning”; van Hasselt et al. (2016), “Deep Reinforcement Learning with Double Q-learning”; Hessel et al. (2018), “Rainbow.”

---

*Next: Part IV — Policy-Based Methods (directly optimizing the policy)*
