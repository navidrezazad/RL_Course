# Part II: Tabular Methods

---

## Learning objectives

By the end of this chapter, you should be able to:

- explain Bellman operators and prove their discounted contraction property;
- implement policy iteration, value iteration, Monte Carlo prediction, SARSA, and Q-learning;
- compare expected, sampled, bootstrapped, and full-return backups; and
- state the assumptions behind the principal convergence claims; and
- outline how contraction mappings and stochastic approximation establish convergence.

**Prerequisites:** Part I and the contraction-mapping review in Part VII.

## 4. Dynamic Programming

### Plain English

Dynamic Programming (DP) methods solve MDPs when you have a **complete model** of the environment — you know all transition probabilities and rewards. This is rarely true in practice, but DP gives us the theoretical foundation that all other methods approximate.

The core idea: use the Bellman equations as **update rules**. Instead of solving a system of equations directly (which is hard for large state spaces), iterate until convergence.

### What a Bellman Operator Does

A **Bellman operator** is a function that takes a current guess of the value function and returns a new guess after doing one Bellman backup everywhere.

Think of a value function as a vector:

$$v =
\begin{pmatrix}
v(s_1) \\
v(s_2) \\
\vdots \\
v(s_n)
\end{pmatrix}
$$

The Bellman operator takes this vector in and outputs another vector of the same shape:

$$T: \mathbb{R}^{|\mathcal{S}|} \to \mathbb{R}^{|\mathcal{S}|}$$

For a fixed policy $\pi$, the Bellman expectation operator is:

$$(T^\pi v)(s) = \sum_a \pi(a|s)\left[r(s,a) + \gamma \sum_{s'} P(s'|s,a)v(s')\right]$$

Read this as: "If the future values were given by my current guess $v$, what should the value of state $s$ be after one more Bellman correction?"

The operator does **not** change the MDP and does **not** change the policy. It only updates the value estimate. The true value function is the point where this correction stops changing anything:

$$v_\pi = T^\pi v_\pi$$

That is why $v_\pi$ is called a **fixed point** of the Bellman operator.

For control, the Bellman optimality operator uses the same one-step lookahead but chooses the best action:

$$(T^* v)(s) = \max_a \left[r(s,a) + \gamma \sum_{s'} P(s'|s,a)v(s')\right]$$

Its fixed point is the optimal value function:

$$v_* = T^* v_*$$

So the high-level recipe is simple:
1. Start with any guess $v_0$
2. Apply the appropriate Bellman operator repeatedly
3. Converge to the operator's fixed point

### Banach Fixed-Point Theorem

The convergence argument relies on the **Banach fixed-point theorem**.

Let $X$ be a complete metric space with distance function $d$. A map $T: X \to X$ is a **contraction** if there exists a constant $c < 1$ such that:

$$d(Tx, Ty) \leq c \, d(x,y) \quad \text{for all } x,y \in X$$

Then:
1. $T$ has a unique fixed point $x^*$ satisfying $Tx^* = x^*$
2. Starting from any $x_0 \in X$, the iteration $x_{k+1} = Tx_k$ converges to $x^*$
3. The error shrinks geometrically:

$$d(x_k, x^*) \leq c^k d(x_0, x^*)$$

**Proof.**

Start with any $x_0$ and define $x_{k+1} = Tx_k$. Consecutive iterates get closer:

$$d(x_{k+1}, x_k) = d(Tx_k, Tx_{k-1}) \leq c \, d(x_k, x_{k-1})$$

Applying this repeatedly:

$$d(x_{k+1}, x_k) \leq c^k d(x_1, x_0)$$

For $m > n$, use the triangle inequality:

$$
\begin{aligned}
d(x_m, x_n)
&\leq d(x_m, x_{m-1}) + d(x_{m-1}, x_{m-2}) + \cdots + d(x_{n+1}, x_n) \\
&\leq (c^{m-1} + c^{m-2} + \cdots + c^n)d(x_1, x_0) \\
&\leq \frac{c^n}{1-c}d(x_1, x_0)
\end{aligned}
$$

As $n \to \infty$, this upper bound goes to zero because $c < 1$. Therefore $\{x_k\}$ is a Cauchy sequence. Since $X$ is complete, it converges to some point $x^* \in X$.

Now show this limit is a fixed point. Since $T$ is a contraction, it is continuous:

$$x^* = \lim_{k \to \infty} x_{k+1} = \lim_{k \to \infty} T x_k = T\left(\lim_{k \to \infty} x_k\right) = Tx^*$$

So $x^*$ is a fixed point.

Finally, show uniqueness. Suppose $y^*$ is another fixed point. Then:

$$d(x^*, y^*) = d(Tx^*, Ty^*) \leq c \, d(x^*, y^*)$$

Because $c < 1$, the only way this can hold is if $d(x^*, y^*) = 0$, so $x^* = y^*$.

For Bellman operators, $X$ is the space of value functions, the distance is usually the sup-norm distance $\|v-w\|_\infty$, and the contraction factor is $\gamma$.

### Policy Evaluation (Prediction)

**Goal:** Given a policy π, compute its value function $v_\pi$.

We turn the Bellman expectation equation into an iterative update:

$$v_{k+1}(s) = \sum_a \pi(a|s) \left[ r(s,a) + \gamma \sum_{s'} P(s'|s,a) \, v_k(s') \right] \quad \forall s \in \mathcal{S}$$

In operator notation:

$$v_{k+1} = T^\pi v_k$$

Starting from any $v_0$ (e.g., all zeros), this converges to $v_\pi$ as $k \to \infty$.

**Why does it converge?** The Bellman operator $T^\pi$ is a **contraction mapping** with factor $\gamma < 1$. That means it pulls value functions closer together:

$$\|T^\pi v_1 - T^\pi v_2\|_\infty \leq \gamma \|v_1 - v_2\|_\infty$$

Here $\|\cdot\|_\infty$ means "largest absolute error over all states."

Why the inequality is true: when comparing $T^\pi v_1$ and $T^\pi v_2$, the immediate reward terms cancel. The only remaining difference is in the future-value term:

$$
\begin{aligned}
|(T^\pi v_1)(s) - (T^\pi v_2)(s)|
&= \gamma \left|\sum_a \pi(a|s)\sum_{s'} P(s'|s,a)\left[v_1(s') - v_2(s')\right]\right| \\
&\leq \gamma \sum_a \pi(a|s)\sum_{s'} P(s'|s,a)\|v_1 - v_2\|_\infty \\
&= \gamma \|v_1 - v_2\|_\infty
\end{aligned}
$$

Taking the maximum over states gives the contraction inequality. Because $\gamma < 1$, each Bellman sweep shrinks the worst-case error by at least a factor of $\gamma$:

$$\|v_k - v_\pi\|_\infty \leq \gamma^k \|v_0 - v_\pi\|_\infty$$

By the Banach fixed-point theorem, repeated application of a contraction converges to the unique fixed point, which is $v_\pi$.

For undiscounted episodic tasks with $\gamma = 1$, the simple contraction proof no longer applies. Convergence can still hold when episodes terminate properly, but the guarantee comes from eventual absorption into terminal states rather than discounting.

### Example: Policy Evaluation on a 4×4 Gridworld

```
+----+----+----+----+
| T  |  1 |  2 |  3 |
+----+----+----+----+
|  4 |  5 |  6 |  7 |
+----+----+----+----+
|  8 |  9 | 10 | 11 |
+----+----+----+----+
| 12 | 13 | 14 |  T |
+----+----+----+----+
```

- T = terminal states (top-left, bottom-right), value = 0
- Actions: up, down, left, right (equiprobable random policy: π = 0.25 each)
- Reward: -1 for every step
- γ = 1 (undiscounted, episodic)

For the standard undiscounted example, the converged values are

$$
\begin{pmatrix}
0 & -14 & -20 & -22\\
-14 & -18 & -20 & -20\\
-20 & -20 & -18 & -14\\
-22 & -20 & -14 & 0
\end{pmatrix}.
$$

A state next to a terminal is worth about $-14$, not $-1$: under the random policy, the agent often wanders away before eventually terminating.

### Policy Improvement

Given $v_\pi$, we can construct a **better** policy by acting greedily:

$$\pi'(s) = \arg\max_a \left[ r(s,a) + \gamma \sum_{s'} P(s'|s,a) \, v_\pi(s') \right]$$

**Policy Improvement Theorem:** For all $s \in \mathcal{S}$:

$$q_\pi(s, \pi'(s)) \geq v_\pi(s) \implies v_{\pi'}(s) \geq v_\pi(s)$$

Proof sketch: If acting greedily for one step gives at least as much value, then acting greedily forever (which is what π' does) gives at least as much value everywhere. Formally, chain the one-step improvement:

$$v_\pi(s) \leq q_\pi(s, \pi'(s)) = \mathbb{E}[R_{t+1} + \gamma v_\pi(S_{t+1}) | S_t=s, A_t=\pi'(s)]$$
$$\leq \mathbb{E}[R_{t+1} + \gamma q_\pi(S_{t+1}, \pi'(S_{t+1})) | S_t=s, A_t=\pi'(s)]$$
$$\leq \cdots \leq v_{\pi'}(s)$$

### Policy Iteration

Alternates between evaluation and improvement until convergence:

```
1. Initialize π arbitrarily
2. Repeat:
   a. Policy Evaluation: compute v_π (iterate until convergence)
   b. Policy Improvement: π' = greedy(v_π)
   c. If π' = π, stop (we found π*)
   Set π ← π'
```

**Convergence guarantee:** In a finite discounted MDP, policy improvement produces a policy that is no worse everywhere. With a consistent rule for resolving ties, exact policy iteration cannot cycle among equivalent policies and terminates at an optimal policy. Without consistent tie-breaking, “strictly better every time” is too strong because distinct policies can have the same value.

**Why exact policy iteration terminates.** Assume exact policy evaluation and use a deterministic tie-breaking rule that keeps the current action whenever it is already greedy. The policy-improvement theorem gives

$$v_{\pi'}(s)\geq v_\pi(s)\qquad\text{for every }s.$$

If the policy changes, the keep-on-ties rule implies that at some state $s$ the selected action is strictly better:

$$q_\pi(s,\pi'(s))>v_\pi(s).$$

Consequently $v_{\pi'}\geq v_\pi$ componentwise and the inequality is strict for at least one state. A finite MDP has only finitely many deterministic policies, so policy iteration cannot make strict improvements forever and must reach a stable policy $\bar\pi$. Stability means that $\bar\pi$ is greedy with respect to its own value function:

$$T^*v_{\bar\pi}=T^{\bar\pi}v_{\bar\pi}=v_{\bar\pi}.$$

Thus $v_{\bar\pi}$ is a fixed point of $T^*$. The fixed point is unique because $T^*$ is a contraction, so $v_{\bar\pi}=v_*$ and $\bar\pi$ is optimal. This proof also explains why tie handling is part of the theorem rather than an implementation detail.

In practice, convergence is fast — often in very few iterations even for large state spaces. The expensive part is step 2a.

### Value Iteration

Key insight: we don't need full policy evaluation between improvements. We can combine evaluation and improvement into a single update:

$$v_{k+1}(s) = \max_a \left[ r(s,a) + \gamma \sum_{s'} P(s'|s,a) \, v_k(s') \right]$$

This is applying the **Bellman optimality operator** $T^*$:

$$(T^* v)(s) = \max_a \left[ r(s,a) + \gamma \sum_{s'} P(s'|s,a) \, v(s') \right]$$

What $T^*$ does at each state:
1. Try every possible action for one step
2. Add immediate reward plus discounted next-state value
3. Keep the largest backup value

So $T^*$ is a "one-step greedy improvement" operator on value functions. It uses the current value guess $v_k$ for the future, but it chooses the best action for the present.

$T^*$ is also a contraction with factor $\gamma$. The reason is almost the same as policy evaluation: transition probabilities still average future-value errors, and the max operation cannot amplify the largest difference:

$$|\max_a x_a - \max_a y_a| \leq \max_a |x_a - y_a|$$

Therefore:

$$\|T^* v_1 - T^* v_2\|_\infty \leq \gamma \|v_1 - v_2\|_\infty$$

So repeated value-iteration updates converge geometrically to the unique fixed point:

$$\|v_k - v_*\|_\infty \leq \gamma^k \|v_0 - v_*\|_\infty$$

At convergence, the greedy policy with respect to $v_*$ is optimal:

$$\pi_*(s) \in \arg\max_a \left[r(s,a) + \gamma \sum_{s'} P(s'|s,a)v_*(s')\right]$$

**Value iteration = policy iteration with evaluation truncated to a single sweep.**

### Comparison

| Method | Evaluation | Improvement | Convergence |
|--------|-----------|-------------|-------------|
| Policy iteration | Full (many sweeps) | Greedy | Fewer outer iterations |
| Value iteration | One sweep | Implicit (max) | More iterations, less work each |

### Limitations of DP

- Requires complete knowledge of $P$ and $R$ (model-based)
- Sweeps over the entire state space; a dense implementation costs $O(|\mathcal{S}|^2|\mathcal{A}|)$ per sweep, while sparse transitions can be much cheaper
- Curse of dimensionality: state space grows exponentially with state variables

These limitations motivate model-free methods.

---

## 5. Monte Carlo Methods

### Plain English

Monte Carlo (MC) methods learn from **complete episodes** of experience. No model needed — just play out episodes and average the returns you observe. It's the simplest model-free approach: try things, see what total reward you get, update your estimates.

Analogy: you're trying to estimate your average commute time. You don't model traffic patterns (that would be DP). Instead, you just time yourself every day and average the results.

### MC Prediction (Estimating $v_\pi$)

Generate episodes following π: $S_0, A_0, R_1, S_1, A_1, R_2, \ldots, S_T$

For each state $s$ visited in the episode, compute the return $G_t$ from that visit onward.

**First-visit MC:** Average returns only from the *first* time $s$ appears in each episode.

**Every-visit MC:** Average returns from *every* time $s$ appears.

**Convergence theorem (prediction).** Fix a Markov policy $\pi$ in a finite episodic MDP and restart episodes independently from the same initial distribution. Suppose $s$ has positive probability of being visited and that both the number of visits to $s$ and the sum of the absolute visit returns have finite expectation per episode. Then both first-visit and every-visit sample averages converge almost surely to $v_\pi(s)$.

**Proof sketch.** For first-visit MC, let $\tau_i$ be the first visit to $s$ in episode $i$. Conditional on $\tau_i<\infty$, the strong Markov property says that the return following $\tau_i$ has mean $v_\pi(s)$. Independent episode restarts make these first-visit returns independent and identically distributed, and positive visitation probability supplies infinitely many of them. Relabeling the episodes that visit $s$ as $i=1,2,\ldots$, the strong law of large numbers therefore gives

$$\frac{1}{n}\sum_{i=1}^n G_{\tau_i}\xrightarrow{\mathrm{a.s.}}v_\pi(s).$$

Every-visit returns within one episode are dependent, so treating them as i.i.d. would be incorrect. Instead, let $N_i(s)$ be the number of visits to $s$ in episode $i$ and let $H_i(s)$ be the sum of the returns following those visits. The episode-level pairs $(H_i,N_i)$ are i.i.d. Under the stated integrability assumptions, the ratio form of the strong law gives

$$
\frac{\sum_{i=1}^n H_i(s)}{\sum_{i=1}^n N_i(s)}
\xrightarrow{\mathrm{a.s.}}
\frac{\mathbb{E}[H_i(s)]}{\mathbb{E}[N_i(s)]}
=v_\pi(s),
$$

where the last equality follows because the expected return after each visit to $s$ is $v_\pi(s)$. Discounted bounded-reward problems automatically provide bounded returns; undiscounted episodic problems need the integrability assumptions explicitly.

Update rule (incremental):

$$V(s) \leftarrow V(s) + \alpha \left[ G_t - V(s) \right]$$

With $\alpha=1/N(s)$, this is exactly the sample average used in the theorem. More general diminishing step sizes require the per-state Robbins–Monro conditions $\sum_n\alpha_n(s)=\infty$ and $\sum_n\alpha_n(s)^2<\infty$. A constant step size is useful for tracking a changing value but generally leaves nonzero asymptotic sampling noise.

### MC Control (Finding π*)

We need to estimate $q_\pi(s,a)$ (not just $v_\pi(s)$) because without a model we can't do the one-step lookahead needed for improvement.

**Exploring Starts:** Guarantee every (s,a) pair is visited by randomly selecting the starting state-action pair. Then:
1. Generate episode from that start
2. Update $Q(s,a)$ with observed return
3. Improve policy: $\pi(s) = \arg\max_a Q(s,a)$

**ε-greedy policies (no exploring starts):**

$$\pi(a|s) = \begin{cases} 1 - \varepsilon + \frac{\varepsilon}{|\mathcal{A}|} & \text{if } a = \arg\max_{a'} Q(s,a') \\ \frac{\varepsilon}{|\mathcal{A}|} & \text{otherwise} \end{cases}$$

This ensures continued exploration while mostly exploiting.

### Importance Sampling (Off-Policy MC)

What if we want to learn about policy π (target) while following a different policy $b$ (behavior)?

The return under $b$ needs to be **reweighted** to reflect what would have happened under π:

$$G_t^{\pi/b} = \rho_{t:T-1} \cdot G_t$$

where the importance sampling ratio is:

$$\rho_{t:T-1} = \prod_{k=t}^{T-1} \frac{\pi(A_k | S_k)}{b(A_k | S_k)}$$

**Ordinary importance sampling:**

$$v_\pi(s) \approx \frac{1}{N(s)} \sum_{t \in \mathcal{T}(s)} \rho_{t:T-1} G_t$$

Unbiased but can have very high variance (products of ratios can explode).

**Weighted importance sampling:**

$$v_\pi(s) \approx \frac{\sum_{t \in \mathcal{T}(s)} \rho_{t:T-1} G_t}{\sum_{t \in \mathcal{T}(s)} \rho_{t:T-1}}$$

Biased (in finite samples) but much lower variance. Generally preferred.

### Properties of MC Methods

| Property | MC |
|----------|-----|
| Model required? | No |
| Bootstraps? | No (uses actual returns) |
| Bias | Sample-average on-policy returns are unbiased for a fixed policy; weighted IS and some incremental estimators are biased in finite samples |
| Variance | High (full episode randomness) |
| Works with non-Markov observations? | It can average returns for an observation/history, but state aliasing can make prediction and control history-dependent |
| Must wait for episode end? | Standard episodic MC does; continuing tasks require truncation, regeneration, or a different formulation |

---

## 6. Temporal Difference Learning

### Plain English

TD learning combines the best of DP and MC:
- Like MC: learns from experience (no model needed)
- Like DP: bootstraps (updates estimates using other estimates, no need to wait for episode end)

The key idea: instead of waiting for the full return $G_t$, approximate it using the **TD target**: $R_{t+1} + \gamma V(S_{t+1})$.

Analogy: predicting your commute time. MC waits until you arrive to update. TD updates every intersection — "I thought it'd take 30 min total; I've taken 10 min to get here, and from here it usually takes 15 more, so my new estimate is 25 min."

### TD(0) Prediction

Update rule:

$$V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right]$$

The quantity in brackets is the **TD error**:

$$\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$$

- $R_{t+1} + \gamma V(S_{t+1})$: the TD target (one-step estimated return)
- $V(S_t)$: current estimate
- $\delta_t$: surprise — how much better/worse things turned out than expected

### Why Tabular TD(0) Converges

**Theorem.** Consider the finite discounted Markov reward process induced by a fixed policy $\pi$. Assume bounded rewards, $0\leq\gamma<1$, every state is updated infinitely often, and the step sizes $0<\alpha_n(s)\leq1$ used on the successive updates to each state satisfy

$$\sum_n\alpha_n(s)=\infty,
\qquad
\sum_n\alpha_n(s)^2<\infty.
$$

Under the usual sampling condition that transitions follow the stationary MDP dynamics (with an ergodic trajectory or independent episodic restarts), tabular TD(0) converges almost surely to $v_\pi$.

**Proof roadmap.** Let $\mathcal{F}_t$ contain the history through $S_t$, and define the one-step sampling noise

$$M_{t+1}=R_{t+1}+\gamma V_t(S_{t+1})-(T^\pi V_t)(S_t).$$

The MDP sampling rule gives

$$\mathbb{E}[M_{t+1}\mid\mathcal{F}_t]=0,$$

so $M_{t+1}$ is a martingale-difference term. The componentwise TD update can therefore be written as

$$
V_{t+1}(s)=V_t(s)+\alpha_t(s)\mathbf{1}\{S_t=s\}
\left[(T^\pi V_t)(s)-V_t(s)+M_{t+1}\right].
$$

After conditioning on the current state, its mean drift is $T^\pi V_t-V_t$. This drift points toward the unique fixed point $v_\pi$ because $T^\pi$ is a $\gamma$-contraction. Bounded rewards and $\gamma<1$ keep the iterates and the conditional noise variance bounded. Infinite visitation makes the update asynchronous rather than incomplete, while the two step-size sums ensure that the contraction is followed indefinitely but the accumulated noise is finite. The asynchronous stochastic-approximation convergence theorem then yields

$$V_t\xrightarrow{\mathrm{a.s.}}v_\pi.$$

The Robbins–Monro step-size conditions are reviewed in Part VII; a full proof of the asynchronous stochastic-approximation theorem is beyond this chapter. The conditions are essential: a constant step size normally fluctuates around $v_\pi$, and a state updated only finitely many times can retain an arbitrary error.

### TD vs. MC vs. DP: The Unifying View

All three update toward a target. The difference is what that target is:

| Method | Update target | Uses model? | Bootstraps? | Full episode? |
|--------|--------------|------------|-------------|---------------|
| DP | $\sum_a \pi(a|s)[r(s,a) + \gamma \sum_{s'} P(s'|s,a) V(s')]$ | Yes | Yes | No |
| MC | $G_t$ (actual complete return) | No | No | Yes |
| TD(0) | $R_{t+1} + \gamma V(S_{t+1})$ (sampled + bootstrap) | No | Yes | No |

TD is a **sampled** version of DP's expected update, and a **bootstrapped** version of MC's complete return.

![Backup diagrams contrasting the three methods (open circles = states, filled squares = actions, open square = terminal): DP backs up over all actions and all next states one step deep, MC samples a single trajectory all the way to the terminal $T$, and TD(0) samples one step then bootstraps from $V(s')$.](figures/02_dp_mc_td_backups.png)

The two design choices behind every backup — how *wide* (sample one branch vs. average over all) and how *deep* (one step vs. full return) — span a 2D space in which DP, MC, TD, and exhaustive search sit at the corners.

![The space of value-update methods: the horizontal axis is depth of backup (shallow TD to deep MC) and the vertical axis is width of backup (a single sampled branch to the full expected update); n-step TD and TD(λ) interpolate along the bottom edge between TD and MC.](figures/02_width_depth_spectrum.png)

### SARSA (On-Policy TD Control)

Learns $Q(s,a)$ while following the policy being improved.

Name comes from the quintuple: $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]$$

The agent selects $A_{t+1}$ from its current ε-greedy policy, then uses that actual next action in the update. This means SARSA's updates reflect the exploration the agent is doing.

For a fixed policy, tabular SARSA is TD(0) on state-action pairs, so the preceding convergence proof applies to $q_\pi$. For control, convergence to $q_*$ additionally requires a **greedy-in-the-limit with infinite exploration (GLIE)** policy sequence, along with infinite state-action visitation and per-pair Robbins–Monro step sizes. The changing policy makes the control proof more involved than the fixed-policy TD argument.

### Q-Learning (Off-Policy TD Control)

The most important algorithm in tabular RL:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t) \right]$$

Key difference from SARSA: the update uses $\max_{a'}$ regardless of what action was actually taken next. It therefore targets a greedy policy while another behavior policy may collect data. This does **not** mean exploration is irrelevant: the behavior policy must provide sufficient state-action coverage.

**Tabular convergence theorem.** In a finite stationary MDP with bounded rewards and $0\leq\gamma<1$, Q-learning converges to $q_*$ with probability 1 when:
1. every state-action pair is visited infinitely often; and
2. the step sizes satisfy $0<\alpha_t(s,a)\leq1$, $\sum_t\alpha_t(s,a)=\infty$, and $\sum_t\alpha_t(s,a)^2<\infty$ for each pair, with the sums taken over its update times.

The behavior policy may change over time and need not become greedy; for off-policy Q-learning, its theoretical job is to provide the required coverage.

**Proof roadmap.** Define the optimality operator on action values by

$$
(T^*Q)(s,a)=\mathbb{E}\!\left[R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')\mid S_t=s,A_t=a\right].
$$

The max inequality used for value iteration shows that this operator is also a sup-norm contraction:

$$\|T^*Q_1-T^*Q_2\|_\infty\leq\gamma\|Q_1-Q_2\|_\infty.$$

Now isolate the sample noise,

$$
M_{t+1}=R_{t+1}+\gamma\max_{a'}Q_t(S_{t+1},a')
-(T^*Q_t)(S_t,A_t),
$$

where $\mathcal{F}_t$ now includes the history through $(S_t,A_t)$. This noise satisfies $\mathbb{E}[M_{t+1}\mid\mathcal{F}_t]=0$. The update of the sampled pair becomes

$$
Q_{t+1}(s,a)=Q_t(s,a)+\alpha_t(s,a)\mathbf{1}\{(S_t,A_t)=(s,a)\}
\left[(T^*Q_t)(s,a)-Q_t(s,a)+M_{t+1}\right].
$$

This is asynchronous stochastic approximation to the unique fixed point of the contraction $T^*$, namely $q_*$. Bounded rewards give bounded conditional noise variance, infinite visitation updates every component indefinitely, and the Robbins–Monro conditions suppress the accumulated noise. The same convergence theorem used for tabular TD therefore gives $Q_t\to q_*$ almost surely. Notice what the proof does **not** say: finite replay, constant learning rates, nonstationary rewards, or insufficient exploration do not satisfy this theorem.

At a terminal transition, the bootstrap term is zero. In code, write the target as

$$Y_t=R_{t+1}+\gamma(1-d_{t+1})\max_{a'}Q(S_{t+1},a'),$$

where $d_{t+1}=1$ for a true terminal state. A time-limit truncation normally requires bootstrapping rather than setting $d_{t+1}=1$.

### SARSA vs. Q-Learning: The Cliff Walk Example

```
+--+--+--+--+--+--+--+--+--+--+--+--+
| S|  |  |  |  |  |  |  |  |  |  | G|
+--+--+--+--+--+--+--+--+--+--+--+--+
|  |CC|CC|CC|CC|CC|CC|CC|CC|CC|CC|  |
+--+--+--+--+--+--+--+--+--+--+--+--+
```

CC = cliff (reward -100, back to start). Step = -1. Goal = G.

- **Q-learning** learns the optimal path: right along the cliff edge (shortest)
- **SARSA** learns a safer path: goes up, across, then down (because it accounts for the ε-greedy exploration that might slip into the cliff)

Q-learning learns π* but the *behavior* during learning is worse. SARSA learns a sub-optimal but safer policy that works well given ongoing exploration.

![Cliff walking gridworld: Q-learning learns the optimal but risky path hugging the cliff edge (reward $-100$ on a fall), while SARSA learns a safer detour up and around because its updates account for the ε-greedy exploration that could slip off the edge.](figures/02_cliff_walk.png)

![Online learning curves on the cliff: because Q-learning's ε-greedy behavior occasionally steps off the cliff edge it has been hugging, its sum of rewards per episode is lower and more variable than SARSA's throughout training — even though Q-learning has actually learned the optimal policy.](figures/02_sarsa_vs_qlearning.png)

### Expected SARSA

A middle ground — uses the expected value over all actions under the policy:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \sum_{a'} \pi(a'|S_{t+1}) Q(S_{t+1}, a') - Q(S_t, A_t) \right]$$

Lower variance than SARSA, same bias. When π is greedy, Expected SARSA = Q-learning.

### n-step TD Methods

TD(0) looks one step ahead. MC looks all steps ahead. n-step TD is in between:

$$G_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{n-1} R_{t+n} + \gamma^n V(S_{t+n})$$

$$V(S_t) \leftarrow V(S_t) + \alpha \left[ G_t^{(n)} - V(S_t) \right]$$

- $n = 1$: TD(0)
- $n$ equal to the remaining episode length: Monte Carlo
- Intermediate $n$: often works best in practice

![The n-step backup spectrum: each column is a backup diagram of increasing depth, from $n=1$ (TD(0), one step then bootstrap) through $n=2, 3$ to $n=\infty$ (Monte Carlo, all the way to the terminal $T$); larger $n$ means deeper lookahead and less bootstrapping.](figures/02_nstep_spectrum.png)

### TD(λ) and Eligibility Traces

Instead of picking one $n$, average over all n-step returns weighted by $\lambda$:

**λ-return:**

For an episode ending at $T$, the forward-view return is

$$G_t^\lambda=(1-\lambda)\sum_{n=1}^{T-t-1}\lambda^{n-1}G_t^{(n)}+\lambda^{T-t-1}G_t^{(T-t)}.$$

- $\lambda = 0$: TD(0)
- $\lambda = 1$: MC

**Eligibility traces** provide an efficient online implementation. Each state maintains a trace $e_t(s)$:

$$e_0(s) = 0$$
$$e_t(s) = \gamma \lambda \, e_{t-1}(s) + \mathbf{1}[S_t = s]$$

Update rule (applied to ALL states each step):

$$V(s) \leftarrow V(s) + \alpha \, \delta_t \, e_t(s)$$

The trace marks states as "eligible" for credit. Recently visited states get more of the TD error. This allows information to propagate backward through the episode without waiting for it to finish.

![Accumulating eligibility trace for a single state: each visit adds $1$ to the trace, which then decays geometrically by $\gamma\lambda$ every step; revisits before the trace has fully decayed stack on top of the residual, so frequently visited states accumulate more credit.](figures/02_eligibility_trace.png)

---

## Knowledge check and exercises

1. Prove that $T^*$ is a $\gamma$-contraction in the sup norm.
2. Show that a policy stable under exact greedy improvement satisfies the Bellman optimality equation, and explain where finiteness and tie-breaking enter the termination proof.
3. For every-visit MC, derive $\mathbb{E}[H_i(s)]=v_\pi(s)\mathbb{E}[N_i(s)]$ and identify the assumptions needed for the ratio strong law.
4. Verify that the noise terms in the TD(0) and Q-learning proof roadmaps have conditional mean zero.
5. Derive Expected SARSA and show that it reduces to Q-learning under a greedy target policy.
6. **Implementation:** reproduce the 4×4 Gridworld values, then compare SARSA and Q-learning on Cliff Walking using independent runs and uncertainty bands.

**Primary readings:** Sutton and Barto, Chapters 4–7 and 12; Watkins and Dayan (1992), “Q-learning”; Jaakkola, Jordan, and Singh (1994), “On the Convergence of Stochastic Iterative Dynamic Programming Algorithms”; Tsitsiklis (1994), “Asynchronous Stochastic Approximation and Q-Learning.”

---

*Next: Part III — Function Approximation (scaling beyond tables)*
