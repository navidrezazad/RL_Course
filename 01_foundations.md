# Part I — Foundations

## Learning objectives

By the end of this chapter, you should be able to:

- identify the agent, environment, state, observation, action, reward, and horizon in a decision problem;
- explain the Markov property as a requirement on the state representation rather than a magical property of the world;
- define an MDP and the trajectory distribution induced by a policy;
- derive the Bellman expectation and Bellman optimality equations;
- solve a small policy-evaluation problem by algebra and by a linear system;
- distinguish a mathematical theorem from a modeling choice such as reward design or discounting.

### Standing assumptions

Unless a section says otherwise, assume a finite MDP, bounded rewards, and a discount factor $0 \leq \gamma < 1$. These assumptions make the main sums finite and the Bellman operators contractive. Episodic problems with $\gamma=1$ require a separate termination argument.

---

## 1. Core Concepts and Problem Formulation

### Intuition first: RL is learning under consequences

Supervised learning asks a model to predict a target label. Reinforcement learning asks an agent to choose actions whose consequences may be delayed, stochastic, and partly caused by earlier decisions.

A chess move has no immediate label saying “correct.” Its quality depends on how the position develops. A robot may need to tolerate a temporary loss of balance to clear an obstacle. A recommendation system may trade an immediate click for long-term user satisfaction. This coupling across time is the defining difficulty.

```mermaid
flowchart LR
    S[State or observation $S_t$] --> A[Agent chooses $A_t$]
    A --> E[Environment]
    E --> R[Reward $R_{t+1}$]
    E --> N[Next state $S_{t+1}$]
    R --> S
    N --> S
```

At time $t$:

1. the agent receives a state or observation;
2. it samples an action from its policy;
3. the environment produces a reward and next state;
4. the interaction repeats.

### Formal interaction protocol

Let

- $S_t \in \mathcal{S}$ be the state;
- $A_t \in \mathcal{A}(S_t)$ be the action;
- $R_{t+1} \in \mathbb{R}$ be the reward observed after the action;
- $\pi(a\mid s)$ be the policy.

A trajectory is

$$
\tau = (S_0,A_0,R_1,S_1,A_1,R_2,\ldots).
$$

The policy may be stochastic:

$$
A_t \sim \pi(\cdot\mid S_t).
$$

The environment then samples

$$
(S_{t+1},R_{t+1}) \sim P(\cdot,\cdot\mid S_t,A_t).
$$

The agent's objective is not to maximize each reward separately. It is to maximize a cumulative measure of future reward.

### Episodic and continuing tasks

An **episodic** task has a terminal time $T$:

- a game ends;
- a robot reaches a terminal condition;
- a dialogue or generated response finishes.

A **continuing** task has no natural terminal time:

- process control;
- traffic routing;
- a server allocation policy.

The distinction changes the mathematical objective. For a finite episode, the return is a finite sum. For an infinite-horizon task, discounting or an average-reward formulation is usually needed.

### Reward is the objective interface

The reward is a scalar signal supplied by the environment or designer. It is not a moral judgment and it is not automatically the true goal.

A common formulation is the **reward hypothesis**:

> A goal can be represented as maximizing expected cumulative reward.

This is a modeling hypothesis. It may be useful, but it can fail operationally when the scalar reward omits important dimensions or admits loopholes.

For example, a navigation reward such as

$$
r_t = -\operatorname{distance}(S_t,\text{goal})
$$

encourages proximity but does not, by itself, specify collision avoidance, energy use, smoothness, or whether the episode should terminate. Reward design is therefore part of the problem definition, not a cosmetic detail.

> [!IMPORTANT]
> An RL algorithm optimizes the reward it receives. It does not infer the designer's unstated intent.

### Exploration versus exploitation

The agent must choose between:

- **exploitation:** take the action currently believed to be best;
- **exploration:** gather information that may reveal a better action.

In a $K$-armed bandit, action $a$ has unknown mean reward $\mu_a$. If the agent always chooses the empirically best arm too early, it may permanently commit to a suboptimal arm. If it explores forever, it sacrifices reward unnecessarily.

Bandits isolate exploration because actions do not change a state. MDPs add state transitions, delayed effects, and long-horizon credit assignment.

### Bandit, contextual bandit, and MDP

| Problem | State evolves because of actions? | Delayed consequences? | Typical example |
|---|---:|---:|---|
| Multi-armed bandit | No | No | Repeatedly choose one advertisement |
| Contextual bandit | Context changes externally | No | Choose an ad given the current user context |
| MDP | Yes | Yes | Navigation, robotics, games |

### Modeling examples

| Domain | State | Action | Reward signal | Hidden modeling question |
|---|---|---|---|---|
| Chess | Full legal game state | Legal move | Terminal win/loss | How should draws and time be valued? |
| Robot navigation | Pose, velocity, map estimate | Motor command | Progress and task completion | How are collisions and energy penalized? |
| Recommender | User history and context | Item to display | Engagement or long-term utility proxy | Does the reward induce unhealthy behavior? |
| Thermostat | Indoor/outdoor state | Heat, cool, off | Comfort minus energy cost | How are comfort and cost traded off? |

### Conceptual checkpoint

A complete RL problem statement should answer:

1. What information is in the state?
2. What actions are available?
3. What stochastic mechanism produces the next state and reward?
4. What cumulative objective is being optimized?
5. Which parts of the goal are not represented by the reward?

---

## 2. Markov Decision Processes

### Intuition first: the state is a sufficient summary

The Markov property says that the present state contains all information from the past that is needed to predict the next reward and state, once the current action is known.

This does **not** mean that the physical world has no memory. It means that our chosen state representation must summarize the relevant memory.

A diagram of chess pieces is not fully Markov because castling rights, en-passant availability, the half-move clock, and repetition history can matter. An augmented chess state containing those variables can be Markov.

### Formal definition

A discounted Markov decision process can be written as

$$
\mathcal{M}
=
(\mathcal{S},\mathcal{A},P,r,\gamma,\rho_0),
$$

where:

- $\mathcal{S}$ is the state space;
- $\mathcal{A}(s)$ is the action set available in state $s$;
- $P(s'\mid s,a)$ is the transition kernel;
- $r(s,a)$ is the expected one-step reward;
- $\gamma \in [0,1)$ is the discount factor;
- $\rho_0$ is the initial-state distribution.

A more primitive description uses the joint next-state/reward kernel

$$
P(s',r\mid s,a)
=
\Pr(S_{t+1}=s',R_{t+1}=r\mid S_t=s,A_t=a).
$$

From it,

$$
P(s'\mid s,a)
=
\sum_r P(s',r\mid s,a),
$$

and

$$
r(s,a)
=
\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a]
=
\sum_{s',r} r\,P(s',r\mid s,a).
$$

When $P(s'\mid s,a)>0$, the conditional expected reward given the next state is

$$
r(s,a,s')
=
\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a,S_{t+1}=s']
=
\frac{\sum_r r\,P(s',r\mid s,a)}{P(s'\mid s,a)}.
$$

The formula is undefined when the conditioning event has probability zero; that transition never contributes to an expectation.

### The Markov property

Let the complete interaction history before time $t$ be

$$
H_t=(S_0,A_0,R_1,\ldots,S_t).
$$

The state process is Markov if

$$
\Pr(S_{t+1},R_{t+1}\mid H_t,A_t)
=
\Pr(S_{t+1},R_{t+1}\mid S_t,A_t).
$$

Equivalently,

$$
(S_{t+1},R_{t+1})
\perp
H_{t-1}
\mid
(S_t,A_t).
$$

The equality is a statement about the representation $S_t$. A non-Markov observation can often be made Markov by including more history, a recurrent memory state, or a belief distribution.

### Policies

A stochastic policy is a conditional distribution

$$
\pi(a\mid s)=\Pr(A_t=a\mid S_t=s).
$$

A deterministic policy $\mu$ is a function

$$
A_t=\mu(S_t).
$$

A policy is **stationary** when the same mapping is used at every time step. Finite-horizon problems can require time-dependent policies $\pi_t(a\mid s)$; time can be included in the state to recover a stationary representation.

### The trajectory distribution

Under a fixed policy $\pi$, a finite trajectory of length $T$ has probability

$$
p_\pi(\tau)
=
\rho_0(s_0)
\prod_{t=0}^{T-1}
\pi(a_t\mid s_t)
P(s_{t+1},r_{t+1}\mid s_t,a_t).
$$

This factorization is central. It shows exactly where policy parameters enter the data distribution and later enables policy-gradient derivations.

### Discounting

For bounded rewards and $\gamma<1$, the discounted infinite return is finite:

$$
\left|\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}\right|
\leq
\frac{R_{\max}}{1-\gamma}.
$$

Discounting has two roles:

1. **mathematical:** it ensures convergence of the return and contraction of Bellman operators;
2. **modeling:** it defines how the objective values temporally distant rewards.

A useful rough scale is the effective horizon

$$
H_{\mathrm{eff}}\approx\frac{1}{1-\gamma}.
$$

This is not a hard cutoff. It indicates where geometric weights become small.

| $\gamma$ | $1/(1-\gamma)$ | Weight after 100 steps |
|---:|---:|---:|
| $0.90$ | $10$ | $0.90^{100}\approx2.7\times10^{-5}$ |
| $0.99$ | $100$ | $0.99^{100}\approx0.366$ |
| $0.999$ | $1000$ | $0.999^{100}\approx0.905$ |

> [!NOTE]
> $\gamma=1$ is perfectly coherent for finite-horizon tasks and for some proper episodic problems. What fails is the simple discounted contraction proof, not the entire theory of RL.

### Partial observability

In a partially observable MDP, the environment has a latent state $S_t$ but the agent receives an observation $O_t$:

$$
O_t\sim \Omega(\cdot\mid S_t).
$$

A single observation may not be Markov. The ideal sufficient statistic is the belief state

$$
b_t(s)=\Pr(S_t=s\mid O_{0:t},A_{0:t-1}).
$$

The belief state evolves Markovianly under Bayesian filtering, but it is generally continuous and difficult to compute exactly. Recurrent neural policies approximate history-dependent decision rules without explicitly constructing the exact belief.

### Worked modeling example: stochastic gridworld

Consider a grid with one goal, one trap, and one wall.

```text
+---+---+---+---+
| S |   |   | +1|
+---+---+---+---+
|   | X |   | -1|
+---+---+---+---+
|   |   |   |   |
+---+---+---+---+
```

A reasonable MDP specification is:

- state: current non-wall cell;
- actions: up, down, left, right;
- transition: intended direction with probability $0.8$, perpendicular directions with probability $0.1$ each;
- reward: $+1$ at the goal, $-1$ at the trap, and $-0.04$ otherwise;
- terminal states: goal and trap;
- discount: $\gamma=0.9$.

The step cost is not a theorem. It is a design choice that encourages shorter paths. Changing it may change the optimal policy.

---

## 3. Returns, Value Functions, and Bellman Equations

### Intuition first: value compresses the future

A return is the realized cumulative reward along one trajectory. A value function is the expected return before the future randomness is known.

The Bellman idea is to split the future into two pieces:

1. the reward from the next transition;
2. the remaining value after that transition.

This one-step decomposition turns an exponentially branching future into a recursive equation.

### Return

For an infinite-horizon discounted task,

$$
G_t
=
R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots
=
\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}.
$$

For an episode ending at time $T$,

$$
G_t
=
\sum_{k=0}^{T-t-1}\gamma^kR_{t+k+1}.
$$

The key recursion is

$$
G_t=R_{t+1}+\gamma G_{t+1}.
$$

### State and action values

The state-value function under policy $\pi$ is

$$
v_\pi(s)
=
\mathbb{E}_\pi[G_t\mid S_t=s].
$$

The action-value function is

$$
q_\pi(s,a)
=
\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a].
$$

They are related by

$$
v_\pi(s)
=
\sum_a \pi(a\mid s)q_\pi(s,a),
$$

and

$$
q_\pi(s,a)
=
r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_\pi(s').
$$

The first equation averages over the policy's next action. The second averages over the environment's next state.

### Bellman expectation equation

Starting from the return recursion,

$$
\begin{aligned}
v_\pi(s)
&=\mathbb{E}_\pi[G_t\mid S_t=s]\\
&=\mathbb{E}_\pi[R_{t+1}+\gamma G_{t+1}\mid S_t=s].
\end{aligned}
$$

Condition first on the action and then on the next state:

$$
\begin{aligned}
v_\pi(s)
&=\sum_a\pi(a\mid s)
\sum_{s',r}P(s',r\mid s,a)
\left[r+\gamma\mathbb{E}_\pi[G_{t+1}\mid S_{t+1}=s']\right]\\
&=\sum_a\pi(a\mid s)
\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_\pi(s')\right].
\end{aligned}
$$

Thus

$$
\boxed{
v_\pi(s)
=
\sum_a\pi(a\mid s)
\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_\pi(s')\right]
}
$$

The action-value version is

$$
\boxed{
q_\pi(s,a)
=
r(s,a)
+
\gamma\sum_{s'}P(s'\mid s,a)
\sum_{a'}\pi(a'\mid s')q_\pi(s',a')
}
$$

### Why the Bellman equation is useful

Without recursion, evaluating a policy appears to require enumerating every possible future trajectory. The Bellman equation replaces that tree with a system of coupled local consistency conditions.

A value function is correct exactly when every state's estimate agrees with one expected one-step transition plus the next state's estimate.

### Optimal values

Define

$$
v_*(s)=\sup_\pi v_\pi(s),
$$

and

$$
q_*(s,a)=\sup_\pi q_\pi(s,a).
$$

In a finite discounted MDP, the supremum is attained by at least one stationary deterministic policy.

The Bellman optimality equations are

$$
\boxed{
v_*(s)
=
\max_a
\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_*(s')\right]
}
$$

and

$$
\boxed{
q_*(s,a)
=
r(s,a)
+
\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}q_*(s',a')
}
$$

The conceptual difference is one operation:

- policy evaluation **averages** over actions according to $\pi$;
- optimal control takes a **maximum** over actions.

### Recovering an optimal policy

Any policy whose support is contained in the maximizing actions is optimal:

$$
\operatorname{supp}\pi_*(\cdot\mid s)
\subseteq
\arg\max_a q_*(s,a).
$$

A deterministic optimal policy chooses one maximizing action, using any fixed tie-breaking rule.

### Worked example: two-state MDP

Let $\mathcal{S}=\{s_1,s_2\}$, $\mathcal{A}=\{\text{left},\text{right}\}$, and $\gamma=0.9$.

```text
s1 --right,+5--> s2
s1 --left,+1 ---> s1
s2 --right,+2--> s1
s2 --left,+3 ---> s2
```

Suppose the policy chooses right in both states. Then

$$
v(s_1)=5+0.9v(s_2),
$$

$$
v(s_2)=2+0.9v(s_1).
$$

Substitute the second into the first:

$$
\begin{aligned}
v(s_1)
&=5+0.9\left(2+0.9v(s_1)\right)\\
&=6.8+0.81v(s_1).
\end{aligned}
$$

Therefore

$$
v(s_1)=\frac{6.8}{0.19}\approx35.79,
$$

and

$$
v(s_2)=2+0.9v(s_1)\approx34.21.
$$

Check the alternative actions:

$$
1+0.9v(s_1)\approx33.21<35.79,
$$

$$
3+0.9v(s_2)\approx33.79<34.21.
$$

So choosing right in both states is optimal.

> [!TIP]
> Solving a candidate policy and then checking all one-step deviations is often the fastest way to solve a tiny deterministic MDP by hand.

---

## 3.5 Matrix Formulation

### Intuition first: policy evaluation is linear algebra

For a fixed policy, the max operation disappears. The Bellman equations become a linear system with one unknown per state.

This viewpoint separates three objects:

1. how the policy selects actions;
2. how the environment transitions under those actions;
3. how future values feed back through the transition matrix.

### Policy-induced transition matrix and reward vector

Assume $n=|\mathcal{S}|$. Define

$$
P^\pi_{ss'}
=
\sum_a\pi(a\mid s)P(s'\mid s,a),
$$

and

$$
r^\pi_s
=
\sum_a\pi(a\mid s)r(s,a).
$$

Then $P^\pi\in\mathbb{R}^{n\times n}$ is row-stochastic and $\mathbf{r}^\pi\in\mathbb{R}^n$ is the expected one-step reward vector.

The Bellman expectation equation becomes

$$
\boxed{
\mathbf{v}^\pi
=
\mathbf{r}^\pi+\gamma P^\pi\mathbf{v}^\pi
}
$$

or equivalently

$$
\boxed{
(I-\gamma P^\pi)\mathbf{v}^\pi
=
\mathbf{r}^\pi.
}
$$

### Why the inverse exists for $\gamma<1$

Because $P^\pi$ is row-stochastic,

$$
\|P^\pi\|_\infty=1.
$$

Hence

$$
\|\gamma P^\pi\|_\infty=\gamma<1.
$$

The Neumann series converges:

$$
(I-\gamma P^\pi)^{-1}
=
\sum_{k=0}^{\infty}(\gamma P^\pi)^k.
$$

Therefore

$$
\mathbf{v}^\pi
=
(I-\gamma P^\pi)^{-1}\mathbf{r}^\pi.
$$

In numerical code, solve the linear system rather than explicitly constructing the inverse.

### Interpretation of the Neumann series

Expanding gives

$$
\mathbf{v}^\pi
=
\mathbf{r}^\pi
+
\gamma P^\pi\mathbf{r}^\pi
+
\gamma^2(P^\pi)^2\mathbf{r}^\pi
+
\cdots.
$$

The term $(P^\pi)^k\mathbf{r}^\pi$ is the expected reward $k$ transitions into the future. The matrix series is therefore the same discounted sum encoded by the scalar return.

### Matrix solution of the two-state example

For the always-right policy,

$$
P^\pi
=
\begin{pmatrix}
0&1\\
1&0
\end{pmatrix},
\qquad
\mathbf{r}^\pi
=
\begin{pmatrix}
5\\
2
\end{pmatrix}.
$$

Then

$$
I-0.9P^\pi
=
\begin{pmatrix}
1&-0.9\\
-0.9&1
\end{pmatrix}.
$$

Solving

$$
\begin{pmatrix}
1&-0.9\\
-0.9&1
\end{pmatrix}
\begin{pmatrix}
v(s_1)\\
v(s_2)
\end{pmatrix}
=
\begin{pmatrix}
5\\
2
\end{pmatrix}
$$

gives

$$
\mathbf{v}^\pi
\approx
\begin{pmatrix}
35.79\\
34.21
\end{pmatrix}.
$$

### Computational implications

| Method | Dense cost | Comment |
|---|---:|---|
| Direct linear solve | $O(n^3)$ | Accurate for moderate $n$; exploit sparsity when possible |
| Iterative policy evaluation | Up to $O(n^2)$ per sweep | Often cheaper for sparse transitions |
| Value iteration | Up to $O(n^2|\mathcal{A}|)$ per sweep | Nonlinear because of the max |

The matrix formulation is exact but does not defeat the curse of dimensionality. Large or continuous state spaces motivate sampling and function approximation.

---

## Common misconceptions

### “The state is whatever the sensor reports”

A sensor observation may omit information needed to predict the future. The state is a modeling object that should be sufficient for decision making.

### “The reward is feedback about whether the last action was correct”

Reward can be delayed and can reflect the effect of many earlier actions. Credit assignment is precisely the problem of connecting cumulative outcomes back to decisions.

### “A large discount factor is always better”

A larger $\gamma$ lengthens the effective horizon and can make estimation harder. It also changes the objective. It should be chosen to match the task, not treated as a universal default.

### “Bellman optimality is a linear equation”

Policy evaluation is linear for a fixed policy. Bellman optimality includes a max and is nonlinear.

---

## Chapter summary

| Concept | Mathematical object | Plain-language meaning |
|---|---|---|
| Policy | $\pi(a\mid s)$ | How the agent chooses actions |
| Transition model | $P(s'\mid s,a)$ | How the environment responds |
| Return | $G_t$ | Cumulative future reward on one trajectory |
| State value | $v_\pi(s)$ | Expected return from a state |
| Action value | $q_\pi(s,a)$ | Expected return after one chosen action |
| Bellman expectation | $v_\pi=T^\pi v_\pi$ | A policy's values are one-step consistent |
| Bellman optimality | $v_*=T^*v_*$ | Optimal values use the best one-step action |
| Direct evaluation | $(I-\gamma P^\pi)v=r^\pi$ | Fixed-policy evaluation is a linear solve |

---

## Knowledge check and exercises

### Conceptual

1. Give an observation that is not Markov. State exactly what additional history would make it Markov.
2. Explain why a reward function is part of the task specification rather than merely a training aid.
3. Contrast a contextual bandit with an MDP using one concrete application.
4. Explain why a time-dependent finite-horizon policy can be represented as a stationary policy by augmenting the state.

### Derivations

5. Derive the Bellman expectation equation for $q_\pi$ from the recursive return.
6. Prove that $|v_\pi(s)|\leq R_{\max}/(1-\gamma)$ for bounded rewards.
7. Starting from the Neumann series, show that $(I-\gamma P^\pi)^{-1}$ exists for $\gamma<1$.
8. Recompute the two-state example for $\gamma=0.5$ and determine whether the optimal policy changes.

### Implementation

9. Construct a three-state MDP in NumPy. Build $P^\pi$ and $\mathbf r^\pi$, solve the linear system, and verify the result with iterative policy evaluation.
10. Add a unit test that distinguishes true termination from time-limit truncation.
11. Change the gridworld step reward and document exactly when the optimal route changes.

### Primary readings

- Richard Sutton and Andrew Barto, *Reinforcement Learning: An Introduction*, Chapters 1–3.
- Martin Puterman, *Markov Decision Processes*, Chapters 1–2.
