# Part I: Foundations

---

## Learning objectives

By the end of this chapter, you should be able to:

- identify the agent, environment, state, action, reward, and horizon in a decision problem;
- state the Markov property and explain why the chosen state representation matters;
- derive the Bellman expectation and optimality equations;
- solve a small finite MDP by algebra and by a linear system; and
- distinguish mathematical results from modeling choices such as discounting and reward design.

**Prerequisites:** elementary probability, conditional expectation, and matrix-vector multiplication. The relevant material is reviewed in Part VII.

## 1. Core Concepts & Problem Formulation

### Plain English

Reinforcement learning is about an **agent** learning to make decisions by interacting with an **environment**. Think of it like training a dog: the dog (agent) tries different behaviors (actions) in various situations (states), and you give treats or corrections (rewards). Over time, the dog figures out which behaviors lead to treats.

The fundamental loop:
1. The agent observes the current **state** of the world
2. The agent picks an **action**
3. The environment responds with a **reward** and a new **state**
4. Repeat

![The RL loop — agent and environment in continuous interaction](figures/agent_env_loop.png)

This is different from supervised learning — nobody tells the agent the "correct" action. It has to discover good behavior through trial and error.

### Key Ideas

**Episodic vs. Continuing Tasks**
- Episodic: the interaction has a natural end (a chess game ends, a robot reaches the goal). Each run is called an *episode*.
- Continuing: the interaction goes on forever (a thermostat controlling temperature, a trading bot).

![Episodic vs. continuing tasks](figures/episodic_continuing.png)

**The Reward Hypothesis**
> All goals can be described as the maximization of expected cumulative reward.

This is a strong assumption. It says that whatever you want the agent to do, you can express it as a single scalar reward signal. Sometimes this is easy (game score), sometimes it's hard (drive safely *and* efficiently *and* comfortably).

**Exploration vs. Exploitation**
- Exploitation: do what you currently think is best
- Exploration: try something new — it might be better

A restaurant analogy: do you go to your favorite restaurant (exploit), or try the new place down the street (explore)? Too much exploitation and you'll never find better options. Too much exploration and you waste time on bad ones.

![Multi-armed bandit: each arm has a noisy reward distribution. You can't tell which is best without sampling each one.](figures/bandit.png)

### Examples

| Domain | State | Action | Reward |
|--------|-------|--------|--------|
| Chess | Board position | Move a piece | +1 win, -1 loss, 0 otherwise |
| Robot navigation | Position, velocity | Torques on motors | -1 per timestep (encourages speed) |
| Ad placement | User profile, context | Which ad to show | +1 if clicked |
| Thermostat | Current temp, outside temp | Heat/cool/off | -|temp - target|² |

---

## 2. Markov Decision Processes (MDPs)

### Plain English

An MDP is the mathematical framework that makes RL precise. It says: the future depends only on **where you are now**, not on how you got there. This is the **Markov property** — the present state contains all the information you need to make optimal decisions.

Chess is almost a useful analogy, but it also shows why state design matters. A diagram of the pieces is not quite Markov: castling rights, en-passant availability, the half-move clock, and repetition history can affect legal moves or the outcome. Once those variables are included, the augmented chess state contains the information needed to predict what happens next.

### Formal Definition

An MDP is a tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ where:

- $\mathcal{S}$ — set of all possible states
- $\mathcal{A}$ — set of all possible actions (can depend on state: $\mathcal{A}(s)$)
- $P$ — state transition probability function
- $R$ — reward function
- $\gamma \in [0, 1]$ — discount factor

**Transition dynamics:**

$$P(s', r \mid s, a) = \Pr\{S_{t+1} = s', R_{t+1} = r \mid S_t = s, A_t = a\}$$

This fully characterizes the environment. From this joint distribution we can derive:

State transition probabilities:
$$P(s' \mid s, a) = \sum_{r \in \mathcal{R}} P(s', r \mid s, a)$$

Expected reward:
$$r(s, a) = \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a] = \sum_{r \in \mathcal{R}} r \sum_{s' \in \mathcal{S}} P(s', r \mid s, a)$$

Expected reward given next state:
$$r(s, a, s') = \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a, S_{t+1} = s'] = \frac{\sum_{r \in \mathcal{R}} r \cdot P(s', r \mid s, a)}{P(s' \mid s, a)}$$

**Derivation.** Start from the definition of conditional expectation:

$$\mathbb{E}[R_{t+1} \mid S_t=s, A_t=a, S_{t+1}=s'] = \sum_{r \in \mathcal{R}} r \cdot P(R_{t+1}=r \mid S_t=s, A_t=a, S_{t+1}=s')$$

Apply Bayes' rule to the conditional probability inside the sum (joint = conditional × marginal, rearranged):

$$P(R_{t+1}=r \mid S_t=s, A_t=a, S_{t+1}=s') = \frac{P(R_{t+1}=r,\, S_{t+1}=s' \mid S_t=s, A_t=a)}{P(S_{t+1}=s' \mid S_t=s, A_t=a)} = \frac{P(s', r \mid s, a)}{P(s' \mid s, a)}$$

The numerator is our environment dynamics $P(s', r \mid s, a)$. The denominator is its marginal over $r$ (we already wrote it above: $P(s' \mid s, a) = \sum_r P(s', r \mid s, a)$).

Substitute back into the expectation:

$$\mathbb{E}[R_{t+1} \mid S_t=s, A_t=a, S_{t+1}=s'] = \sum_r r \cdot \frac{P(s', r \mid s, a)}{P(s' \mid s, a)} = \frac{1}{P(s' \mid s, a)} \sum_{r \in \mathcal{R}} r \cdot P(s', r \mid s, a)$$

The factor $P(s' \mid s, a)$ pulls out of the sum because it does not depend on $r$.

**Intuition.** The numerator $\sum_r r \cdot P(s', r \mid s, a)$ is reward weighted by how often it *co-occurs* with reaching $s'$ — a joint expectation. Dividing by $P(s' \mid s, a)$ normalizes by how often $s'$ is reached at all. This is Bayes' rule applied to expectations: joint ÷ marginal = conditional.

**Numerical example.** Suppose from $(s, a)$:
- with probability 0.3, reach $s'$ with reward 10
- with probability 0.2, reach $s'$ with reward 0
- with probability 0.5, reach $s''$ with reward 5

Then:
- $P(s' \mid s, a) = 0.3 + 0.2 = 0.5$
- $\sum_r r \cdot P(s', r \mid s, a) = 10(0.3) + 0(0.2) = 3$
- $r(s, a, s') = 3 / 0.5 = 6$

Sanity check: given we did reach $s'$, reward is 10 with probability $0.6$ and 0 with probability $0.4$, so expected reward $= 10(0.6) + 0(0.4) = 6$. ✓

**Edge case.** The formula is undefined when $P(s' \mid s, a) = 0$ — but in that case the transition never happens, so $r(s, a, s')$ never enters any expectation we care about.

### The Markov Property (Rigorous)

A state signal $S_t$ has the Markov property if and only if:

$$\Pr\{S_{t+1}, R_{t+1} \mid S_t, A_t\} = \Pr\{S_{t+1}, R_{t+1} \mid S_0, A_0, S_1, A_1, \ldots, S_t, A_t\}$$

The future is conditionally independent of the past given the present.

### Discount Factor γ

Why discount? Two reasons:
1. **Mathematical**: ensures infinite sums converge for continuing tasks
2. **Modeling**: the designer may intentionally value near-term reward more than distant reward

Discounting is an objective choice, not a universal law that future rewards are intrinsically worth less. For bounded rewards and $gamma<1$, it also makes the continuing return finite and the Bellman operator contractive.

- $\gamma = 0$: completely myopic — only cares about immediate reward
- $\gamma = 1$: treats all rewards equally; it is safe only under additional conditions, such as finite-horizon episodes or proper policies that reach a terminal state with finite expected return
- $\gamma = 0.99$: a reward 100 steps away is worth $0.99^{100} \approx 0.366$ of an immediate reward

![Discount factor decay: weight $\gamma^k$ placed on a reward $k$ steps into the future. Dashed lines mark the effective horizon $1/(1-\gamma)$.](figures/discount_curves.png)

### Policy

A **policy** $\pi$ maps states to action probabilities:

$$\pi(a \mid s) = \Pr\{A_t = a \mid S_t = s\}$$

A deterministic policy is a special case: $\pi(s) = a$ (one action per state with probability 1).

### Example: Gridworld MDP

```text
+---+---+---+---+
| S |   |   | +1|
+---+---+---+---+
|   | X |   | -1|
+---+---+---+---+
|   |   |   |   |
+---+---+---+---+
```

- $\mathcal{S}$: all non-wall cells (11 states)
- $\mathcal{A}$: {up, down, left, right}
- $P$: deterministic (or stochastic — 80% intended direction, 10% each perpendicular)
- $R$: +1 at goal, -1 at trap, -0.04 per step (encourages shorter paths)
- $\gamma = 0.9$

![Gridworld with optimal value function $v_*(s)$ (colors) and optimal policy $\pi_*(s)$ (arrows). The agent learns to reach +1 while avoiding −1.](figures/gridworld.png)

### POMDPs (Brief Note)

When the agent can't observe the full state, we have a **Partially Observable MDP**. Example: poker — you see your cards but not opponents'. The agent must maintain a *belief state* (probability distribution over possible true states). POMDPs are much harder to solve.

![MDP vs. POMDP: in an MDP the agent sees the true state; in a POMDP it only sees a (possibly noisy) observation.](figures/mdp_vs_pomdp.png)

---

## 3. Returns, Value Functions & Bellman Equations

### Plain English

The **return** is the total reward the agent accumulates from a given point onward. The **value function** tells us: "how good is it to be in this state?" — meaning, what return can we expect from here if we follow a particular policy?

The **Bellman equation** is the key insight that makes RL tractable. It says: the value of a state equals the immediate reward plus the discounted value of the next state. This recursive structure means we don't need to simulate all possible futures — we can bootstrap from neighboring values.

### Return

The return $G_t$ from timestep $t$:

$$G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$$

For episodic tasks (ending at step $T$):

$$G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$$

Critical recursive property:

$$G_t = R_{t+1} + \gamma G_{t+1}$$

![A 5-step trajectory with rewards annotated. The return $G_0$ is the discounted sum — later rewards are weighted less.](figures/trajectory.png)

### State-Value Function

The value of state $s$ under policy $\pi$:

$$v_\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s] = \mathbb{E}_\pi\left[\sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \mid S_t = s\right]$$

This is the expected return starting from $s$ and following $\pi$ thereafter.

### Action-Value Function

The value of taking action $a$ in state $s$ under policy $\pi$:

$$q_\pi(s, a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a] = \mathbb{E}_\pi\left[\sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \mid S_t = s, A_t = a\right]$$

Relationship between them:

$$v_\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \, q_\pi(s, a)$$

$$q_\pi(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \, v_\pi(s')$$

### Bellman Expectation Equation

Starting from $v_\pi(s) = \mathbb{E}_\pi[R_{t+1} + \gamma G_{t+1} \mid S_t = s]$, we expand:

$$\boxed{v_\pi(s) = \sum_{a} \pi(a \mid s) \left[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \, v_\pi(s') \right]}$$

For the action-value function:

$$\boxed{q_\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \sum_{a'} \pi(a' \mid s') \, q_\pi(s', a')}$$

**Derivation of the state-value Bellman equation:**

$$v_\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$$
$$= \mathbb{E}_\pi[R_{t+1} + \gamma G_{t+1} \mid S_t = s]$$
$$= \sum_a \pi(a|s) \sum_{s'} \sum_r P(s',r|s,a)\left[r + \gamma \, \mathbb{E}_\pi[G_{t+1} \mid S_{t+1} = s']\right]$$
$$= \sum_a \pi(a|s) \sum_{s'} \sum_r P(s',r|s,a)\left[r + \gamma \, v_\pi(s')\right]$$
$$= \sum_a \pi(a|s) \left[r(s,a) + \gamma \sum_{s'} P(s'|s,a) \, v_\pi(s')\right]$$

**Derivation of the action-value Bellman equation:**

Start from the definition and use the recursive return:

$$q_\pi(s,a) = \mathbb{E}_\pi[G_t \mid S_t=s, A_t=a]$$
$$= \mathbb{E}_\pi[R_{t+1} + \gamma G_{t+1} \mid S_t=s, A_t=a]$$

Once the first action $a$ is fixed, the environment chooses the next state and reward according to $P(s',r \mid s,a)$. After reaching $s'$, the policy resumes and chooses the next action $a'$ according to $\pi(a' \mid s')$:

$$= \sum_{s'} \sum_r P(s',r \mid s,a)\left[r + \gamma \, \mathbb{E}_\pi[G_{t+1} \mid S_{t+1}=s']\right]$$
$$= \sum_{s'} \sum_r P(s',r \mid s,a)\left[r + \gamma \, v_\pi(s')\right]$$
$$= r(s,a) + \gamma \sum_{s'} P(s' \mid s,a) \, v_\pi(s')$$

Now substitute the state-value/action-value relationship at the next state:

$$v_\pi(s') = \sum_{a'} \pi(a' \mid s') \, q_\pi(s',a')$$

So:

$$q_\pi(s,a) = r(s,a) + \gamma \sum_{s'} P(s' \mid s,a) \sum_{a'} \pi(a' \mid s') \, q_\pi(s',a')$$

![Backup diagrams (Sutton & Barto style). Open circles = states, filled squares = actions. The tree expands one level down to show the recursion. Left: $v_\pi(s)$ averages over actions (π) then over next states (P). Right: $q_\pi(s,a)$ averages over next states, then over next actions.](figures/backup_diagrams.png)

### Bellman Optimality Equation

The **optimal value function** is the best achievable value in each state:

$$v_*(s) = \max_\pi \, v_\pi(s) = \max_a \, q_*(s, a)$$

$$q_*(s, a) = \max_\pi \, q_\pi(s, a)$$

The Bellman optimality equations:

$$\boxed{v_*(s) = \max_a \left[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \, v_*(s') \right]}$$

$$\boxed{q_*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} q_*(s', a')}$$

Note the key difference: the expectation equation averages over actions (weighted by π), while the optimality equation takes the **max** over actions.

![The one-word difference that defines optimality: the expectation equation averages over actions under π; the optimality equation takes the max.](figures/bellman_comparison.png)

### Optimal Policy

Once we have $v_*$ or $q_*$, the optimal policy is:

Any policy supported on maximizing actions is optimal:

$$\operatorname{supp}\pi_*(\cdot\mid s) \subseteq \arg\max_a q_*(s,a).$$

A deterministic optimal policy can choose one maximizing action using a fixed tie-breaking rule.

Or equivalently using $v_*$:

$$\pi_*(s) = \arg\max_a \left[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \, v_*(s') \right]$$

### Worked Example: Tiny MDP

Consider 2 states {s₁, s₂}, 2 actions {left, right}, γ = 0.9:

```
Transitions:
  s₁, right → s₂  (reward = +5)
  s₁, left  → s₁  (reward = +1)
  s₂, right → s₁  (reward = +2)
  s₂, left  → s₂  (reward = +3)
```

![Transition diagram for the 2-state MDP worked example.](figures/mdp_2state.png)

**Finding v* via Bellman optimality:**

$$v_*(s_1) = \max\begin{cases} 1 + 0.9 \cdot v_*(s_1) & \text{(left)} \\ 5 + 0.9 \cdot v_*(s_2) & \text{(right)} \end{cases}$$

$$v_*(s_2) = \max\begin{cases} 2 + 0.9 \cdot v_*(s_1) & \text{(right to s₁)} \\ 3 + 0.9 \cdot v_*(s_2) & \text{(left)} \end{cases}$$

Try π* = {s₁→right, s₂→left}:
- $v_*(s_2) = 3 + 0.9 \cdot v_*(s_2) \Rightarrow v_*(s_2) = 30$
- $v_*(s_1) = 5 + 0.9 \cdot 30 = 32$

Verify s₁→left isn't better: $1 + 0.9 \cdot 32 = 29.8 < 32$ ✓
Verify s₂→right isn't better: $2 + 0.9 \cdot 32 = 30.8 > 30$ ✗

So revise: π* = {s₁→right, s₂→right}:
- $v_*(s_1) = 5 + 0.9 \cdot v_*(s_2)$
- $v_*(s_2) = 2 + 0.9 \cdot v_*(s_1)$

Substituting: $v_*(s_1) = 5 + 0.9(2 + 0.9 \cdot v_*(s_1)) = 6.8 + 0.81 \cdot v_*(s_1)$

$$v_*(s_1) = \frac{6.8}{0.19} \approx 35.8$$
$$v_*(s_2) = 2 + 0.9 \cdot 35.8 \approx 34.2$$

Verify all alternatives:
- s₁→left: $1 + 0.9 \cdot 35.8 = 33.2 < 35.8$ ✓
- s₂→left: $3 + 0.9 \cdot 34.2 = 33.8 < 34.2$ ✓

**Optimal policy: always go right.** Both states route through s₁→s₂→s₁ collecting rewards 5, 2, 5, 2, ... which beats staying in either state.

### Intuition Summary

| Concept | One-liner |
|---------|-----------|
| Return $G_t$ | Total (discounted) payoff from now on |
| $v_\pi(s)$ | "How good is this state?" under policy π |
| $q_\pi(s,a)$ | "How good is this action here?" under policy π |
| Bellman expectation | Value = immediate reward + discounted future value (averaging over π) |
| Bellman optimality | Value = best possible (immediate reward + discounted future value) |

---

## 3.5 Matrix Formulation

### Plain English

When the state and action spaces are finite, everything we've written as sums can be written more compactly as linear algebra. This viewpoint is powerful for three reasons:

1. **Direct policy evaluation** — solving for $v_\pi$ becomes a linear-system solve, with no Bellman iteration required
2. **Structural clarity** — the whole MDP becomes a few vectors and matrices you can inspect directly
3. **Bridge to theory** — contraction proofs and convergence results are cleanest in this form

### Core Objects

Assume $|\mathcal{S}| = n$ states and $|\mathcal{A}| = m$ actions. The MDP is encoded in four objects:

| Symbol | Shape | Definition |
|--------|-------|------------|
| $\Pi$ | $n \times m$ | Policy: $\Pi[s, a] = \pi(a \mid s)$ |
| $\mathcal{P}$ | $n \times m \times n$ | Transition tensor: $\mathcal{P}[s, a, s'] = P(s' \mid s, a)$ |
| $\mathsf{R}$ | $n \times m$ | Expected reward: $\mathsf{R}[s, a] = r(s, a)$ |
| $\mathbf{v}^\pi$ | $n$ | State values: $\mathbf{v}^\pi[s] = v_\pi(s)$ |

Each row of $\Pi$ is a probability distribution over actions. Each "slice" $\mathcal{P}[:, a, :]$ is an $n \times n$ stochastic matrix describing transitions when action $a$ is taken everywhere.

### Policy-Induced Transition Matrix

Marginalizing over actions under policy $\pi$ gives the **policy-induced transition matrix** $P^\pi \in \mathbb{R}^{n \times n}$:

$$P^\pi[s, s'] = \sum_a \pi(a \mid s) \, P(s' \mid s, a) = \sum_a \Pi[s, a] \, \mathcal{P}[s, a, s']$$

$P^\pi$ is itself a stochastic matrix: $P^\pi \mathbf{1} = \mathbf{1}$ (rows sum to 1) and entries are non-negative. It describes the Markov chain over states induced by following $\pi$.

### Policy-Induced Reward Vector

Similarly, the expected reward in each state under $\pi$:

$$\mathbf{r}^\pi[s] = \sum_a \pi(a \mid s) \, r(s, a) = \sum_a \Pi[s, a] \, \mathsf{R}[s, a]$$

Or compactly: $\mathbf{r}^\pi = (\Pi \odot \mathsf{R})\mathbf{1}$ where $\odot$ is elementwise product.

### Notation Note: Hadamard vs. Kronecker Products

The reward-vector formula above uses the **Hadamard product**, written $\odot$, not the Kronecker product.

The Hadamard product multiplies two same-shaped matrices entry by entry:

$$
\begin{pmatrix}
a & b \\
c & d
\end{pmatrix}
\odot
\begin{pmatrix}
e & f \\
g & h
\end{pmatrix}
=
\begin{pmatrix}
ae & bf \\
cg & dh
\end{pmatrix}
$$

So in

$$\mathbf{r}^\pi = (\Pi \odot \mathsf{R})\mathbf{1}$$

we first multiply each action probability by that action's reward, state by state:

$$
\Pi \odot \mathsf{R}
=
\begin{pmatrix}
\pi(a_1 \mid s_1)r(s_1,a_1) & \pi(a_2 \mid s_1)r(s_1,a_2) \\
\pi(a_1 \mid s_2)r(s_2,a_1) & \pi(a_2 \mid s_2)r(s_2,a_2)
\end{pmatrix}
$$

Then multiplying by $\mathbf{1}$ sums across each row, giving one expected reward per state:

$$\mathbf{r}^\pi[s] = \sum_a \pi(a \mid s)r(s,a)$$

The **Kronecker product**, written $\otimes$, is different. It expands one matrix into blocks by replacing each entry of the first matrix with that entry times the whole second matrix:

$$
\begin{pmatrix}
a & b \\
c & d
\end{pmatrix}
\otimes B
=
\begin{pmatrix}
aB & bB \\
cB & dB
\end{pmatrix}
$$

For example:

$$
\begin{pmatrix}
1 & 2 \\
3 & 4
\end{pmatrix}
\otimes
\begin{pmatrix}
10 & 20
\end{pmatrix}
=
\begin{pmatrix}
10 & 20 & 20 & 40 \\
30 & 60 & 40 & 80
\end{pmatrix}
$$

Shape rule: if $A$ is $p \times q$ and $B$ is $r \times s$, then $A \otimes B$ is $(pr) \times (qs)$. It is mostly a bookkeeping tool for flattening paired indices, such as turning state-action pairs $(s,a)$ into one long vector index. In the main equations here, we only need the Hadamard product $\odot$.

### Bellman Expectation in Matrix Form

The scalar Bellman expectation equation

$$v_\pi(s) = \sum_a \pi(a \mid s)\left[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) v_\pi(s')\right]$$

becomes, in matrix form:

$$\boxed{\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma P^\pi \mathbf{v}^\pi}$$

This is a **linear system** in $\mathbf{v}^\pi$ — one of the most important equations in RL.

### Closed-Form Solution (Direct Policy Evaluation)

Rearranging:

$$(I - \gamma P^\pi)\mathbf{v}^\pi = \mathbf{r}^\pi$$

$$\boxed{(I - \gamma P^\pi)\mathbf{v}^\pi = \mathbf{r}^\pi}$$

The inverse notation $\mathbf{v}^\pi=(I-\gamma P^\pi)^{-1}\mathbf r^\pi$ is useful for proofs. Numerically, one solves the linear system rather than explicitly forming the inverse.

**Neumann series proof.** Let $A$ be any matrix with $\|A\| < 1$ for a submultiplicative matrix norm. Define the partial sums

$$S_N = \sum_{k=0}^{N} A^k = I + A + A^2 + \cdots + A^N$$

Then the finite geometric cancellation gives:

$$(I - A)S_N = S_N(I - A) = I - A^{N+1}$$

Because $\|A^{N+1}\| \leq \|A\|^{N+1} \to 0$, the partial sums converge to

$$S = \sum_{k=0}^{\infty} A^k$$

Taking the limit on both sides:

$$(I - A)S = S(I - A) = I$$

So $S$ is the inverse of $(I - A)$:

$$(I - A)^{-1} = \sum_{k=0}^{\infty} A^k$$

**Why the inverse always exists** (for $\gamma < 1$): since $P^\pi$ is row-stochastic, $\|P^\pi\|_\infty = 1$. Therefore $\|\gamma P^\pi\|_\infty = \gamma < 1$, so the Neumann series proof applies with $A = \gamma P^\pi$:

$$(I - \gamma P^\pi)^{-1} = \sum_{k=0}^\infty (\gamma P^\pi)^k = I + \gamma P^\pi + \gamma^2 (P^\pi)^2 + \cdots$$

### The Neumann Series Interpretation

Multiplying the series by $\mathbf{r}^\pi$ term-by-term:

$$\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma P^\pi \mathbf{r}^\pi + \gamma^2 (P^\pi)^2 \mathbf{r}^\pi + \gamma^3 (P^\pi)^3 \mathbf{r}^\pi + \cdots$$

Each term has a clean meaning:
- $\mathbf{r}^\pi$ — expected reward **this step**
- $P^\pi \mathbf{r}^\pi$ — expected reward **one step ahead** (distribution over next states times per-state reward)
- $(P^\pi)^k \mathbf{r}^\pi$ — expected reward $k$ steps ahead

So $\mathbf{v}^\pi$ is literally the discounted sum of expected future rewards — exactly matching $v_\pi(s) = \mathbb{E}_\pi[\sum_{k=0}^\infty \gamma^k R_{t+k+1} | S_t = s]$.

### Computational Cost

| Method | Cost | Notes |
|--------|------|-------|
| Dense direct solve | $O(n^3)$ | One solve; avoid forming the inverse explicitly |
| Iterative evaluation | Up to $O(n^2)$ per dense sweep | Often much cheaper with sparse transitions |
| Value iteration | Up to $O(n^2m)$ per dense sweep | Also solves for $v_*$ through a nonlinear max |

For large state spaces, dense direct solves become impractical. Sparse iterative solvers can extend the range, but sufficiently large or continuous spaces ultimately motivate function approximation (Part III).

### Action-Value Function in Matrix Form

Denote by $\mathcal{P}_a \in \mathbb{R}^{n \times n}$ the $a$-th transition slice and by $\mathbf{r}_a \in \mathbb{R}^n$ the $a$-th reward column. Then the $a$-th column of $Q^\pi \in \mathbb{R}^{n \times m}$ is:

$$\mathbf{q}^\pi_a = \mathbf{r}_a + \gamma \mathcal{P}_a \mathbf{v}^\pi$$

The relationship between $Q^\pi$ and $\mathbf{v}^\pi$:

$$\mathbf{v}^\pi = (\Pi \odot Q^\pi)\mathbf{1}$$

### Bellman Optimality — Nonlinear

The optimality equation involves a max over actions:

$$v_*(s) = \max_a \left[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) v_*(s')\right]$$

This **cannot** be reduced to a linear system — there is no $(I - \gamma P^*)^{-1}$ trick. But we can still write the Bellman optimality **operator** $T^* : \mathbb{R}^n \to \mathbb{R}^n$:

$$(T^* \mathbf{v})[s] = \max_a \left[\mathsf{R}[s, a] + \gamma \sum_{s'} \mathcal{P}[s, a, s'] \, \mathbf{v}[s']\right]$$

$T^*$ is a $\gamma$-contraction in the sup-norm, so the iteration $\mathbf{v}_{k+1} = T^* \mathbf{v}_k$ converges geometrically to $\mathbf{v}_*$. This is **value iteration** (Part II).

### Worked Example in Matrix Form

Recomputing the 2-state MDP result using matrices:

**Reward matrix** (rows = states, cols = {left, right}):

$$\mathsf{R} = \begin{pmatrix} 1 & 5 \\ 3 & 2 \end{pmatrix}$$

**Transition slices** (deterministic):

$$\mathcal{P}_{\text{left}} = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}, \qquad \mathcal{P}_{\text{right}} = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$$

**For the optimal policy** $\pi_* = (\text{right}, \text{right})$:

$$\Pi_* = \begin{pmatrix} 0 & 1 \\ 0 & 1 \end{pmatrix}, \quad P^{\pi_*} = \mathcal{P}_{\text{right}} = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \quad \mathbf{r}^{\pi_*} = \begin{pmatrix} 5 \\ 2 \end{pmatrix}$$

Build $(I - \gamma P^{\pi_*})$ with $\gamma = 0.9$:

$$I - 0.9 \, P^{\pi_*} = \begin{pmatrix} 1 & -0.9 \\ -0.9 & 1 \end{pmatrix}$$

Determinant: $1 - 0.81 = 0.19$. Inverse:

$$(I - 0.9 P^{\pi_*})^{-1} = \frac{1}{0.19}\begin{pmatrix} 1 & 0.9 \\ 0.9 & 1 \end{pmatrix}$$

Solve:

$$\mathbf{v}^{\pi_*} = \frac{1}{0.19}\begin{pmatrix} 1 & 0.9 \\ 0.9 & 1 \end{pmatrix}\begin{pmatrix} 5 \\ 2 \end{pmatrix} = \frac{1}{0.19}\begin{pmatrix} 6.8 \\ 6.5 \end{pmatrix} \approx \begin{pmatrix} 35.79 \\ 34.21 \end{pmatrix}$$

Matches the algebraic derivation above. The matrix form replaces multi-step substitution with a single linear solve.

### Sanity Check: Verifying via the Series

Compute $\mathbf{v}^{\pi_*}$ by truncating the Neumann series at $k=30$:

$$\mathbf{v}^{\pi_*} \approx \sum_{k=0}^{30} (0.9)^k (P^{\pi_*})^k \mathbf{r}^{\pi_*}$$

Since $P^{\pi_*}$ is a swap ($(P^{\pi_*})^{2k} = I$, $(P^{\pi_*})^{2k+1} = P^{\pi_*}$), the sum splits into even and odd terms:

$$\mathbf{v}^{\pi_*} = \left(\sum_{k=0}^\infty 0.81^k\right) \mathbf{r}^{\pi_*} + 0.9\left(\sum_{k=0}^\infty 0.81^k\right) P^{\pi_*} \mathbf{r}^{\pi_*} = \frac{1}{0.19}\left(\mathbf{r}^{\pi_*} + 0.9\, P^{\pi_*}\mathbf{r}^{\pi_*}\right)$$

which reproduces the exact answer.

---

## Knowledge check and exercises

1. Give an observation that is not Markov, then specify the additional history needed to make it Markov.
2. Derive the Bellman expectation equation for $q_\pi$ from the recursive return.
3. Recompute the two-state example for $\gamma=0.5$ and check whether the optimal policy changes.
4. **Implementation:** construct $P^\pi$ and $\mathbf r^\pi$ for a three-state MDP, solve the linear system, and verify the result by iterative policy evaluation.

**Primary readings:** Sutton and Barto, *Reinforcement Learning: An Introduction*, Chapters 1–3; Puterman, *Markov Decision Processes*, Chapters 1–2.

---

*Next: Part II — Tabular Methods (Dynamic Programming, Monte Carlo, TD Learning)*
