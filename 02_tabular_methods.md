# Part II — Tabular Methods

## Learning objectives

By the end of this chapter, you should be able to:

- explain Bellman operators as mappings on value functions;
- prove that discounted Bellman expectation and optimality operators are contractions in the sup norm;
- implement policy iteration, value iteration, Monte Carlo prediction, TD prediction, SARSA, and Q-learning;
- compare full expected, sampled, bootstrapped, and complete-return targets;
- state the coverage, step-size, stationarity, and termination assumptions behind the main convergence results;
- explain how $n$-step returns and eligibility traces interpolate between TD and Monte Carlo.

### Standing assumptions

Unless stated otherwise, the MDP is finite, rewards are bounded, and $0\leq\gamma<1$. A table stores one independent estimate for every state or state-action pair.

---

## 4. Dynamic Programming

### Intuition first: repeatedly correct a global guess

Dynamic programming assumes that the full environment model is known. For every state and action, we can compute the expected immediate reward and next-state distribution.

The central idea is simple:

1. begin with any guess of the value function;
2. replace each value by a one-step Bellman backup;
3. repeat until the values stop changing.

DP is rarely the final practical solution for large environments, but it exposes the fixed-point structure that sampled RL methods approximate.

### Bellman operators

For a fixed policy $\pi$, define the Bellman expectation operator $T^\pi$ by

$$
(T^\pi v)(s)
=
\sum_a\pi(a\mid s)
\left[
r(s,a)
+
\gamma\sum_{s'}P(s'\mid s,a)v(s')
\right].
$$

The operator takes one candidate value function $v$ and returns a new candidate after one exact one-step backup at every state.

The true policy value is a fixed point:

$$
v_\pi=T^\pi v_\pi.
$$

For control, define the Bellman optimality operator

$$
(T^*v)(s)
=
\max_a
\left[
r(s,a)
+
\gamma\sum_{s'}P(s'\mid s,a)v(s')
\right].
$$

Its fixed point is the optimal value function:

$$
v_*=T^*v_*.
$$

### Why contraction matters

A mapping $T$ is a contraction with modulus $c<1$ under norm $\|\cdot\|$ if

$$
\|Tx-Ty\|\leq c\|x-y\|
$$

for all $x,y$.

The Banach fixed-point theorem says that a contraction on a complete metric space has:

1. a unique fixed point $x^*$;
2. convergence of $x_{k+1}=Tx_k$ from any starting point;
3. geometric error decay:

$$
\|x_k-x^*\|\leq c^k\|x_0-x^*\|.
$$

The space $\mathbb{R}^{|\mathcal S|}$ with the sup norm is complete, so the theorem applies directly to finite value functions.

### Contraction proof for $T^\pi$

For any state $s$,

$$
\begin{aligned}
|(T^\pi v)(s)-(T^\pi w)(s)|
&=
\gamma
\left|
\sum_a\pi(a\mid s)
\sum_{s'}P(s'\mid s,a)
[v(s')-w(s')]
\right|\\
&\leq
\gamma
\sum_a\pi(a\mid s)
\sum_{s'}P(s'\mid s,a)
\|v-w\|_\infty\\
&=
\gamma\|v-w\|_\infty.
\end{aligned}
$$

Taking the maximum over $s$ gives

$$
\boxed{
\|T^\pi v-T^\pi w\|_\infty
\leq
\gamma\|v-w\|_\infty.
}
$$

The same argument works for $T^*$ because

$$
|\max_a x_a-\max_a y_a|
\leq
\max_a|x_a-y_a|.
$$

Therefore

$$
\boxed{
\|T^*v-T^*w\|_\infty
\leq
\gamma\|v-w\|_\infty.
}
$$

> [!IMPORTANT]
> The contraction proof supplies uniqueness and convergence for the exact discounted operators. It does not automatically prove convergence after nonlinear function approximation, replay, finite batches, or approximate optimization.

### Iterative policy evaluation

Given a policy $\pi$, initialize $v_0$ arbitrarily and iterate

$$
v_{k+1}=T^\pi v_k.
$$

Componentwise,

$$
v_{k+1}(s)
=
\sum_a\pi(a\mid s)
\left[
r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_k(s')
\right].
$$

The contraction theorem gives

$$
\|v_k-v_\pi\|_\infty
\leq
\gamma^k\|v_0-v_\pi\|_\infty.
$$

A practical stopping criterion uses the largest update magnitude:

$$
\Delta_k=\|v_{k+1}-v_k\|_\infty.
$$

Because

$$
\|v_{k+1}-v_\pi\|_\infty
\leq
\frac{\gamma}{1-\gamma}\Delta_k,
$$

small successive changes imply a bounded residual error.

### Worked example: random policy on a $4\times4$ grid

Consider the standard episodic gridworld:

```text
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

- terminal values are zero;
- each action is chosen with probability $1/4$;
- each nonterminal transition gives reward $-1$;
- attempting to leave the grid leaves the state unchanged;
- $\gamma=1$, but episodes terminate under the random policy.

The converged values are

$$
\begin{pmatrix}
0&-14&-20&-22\\
-14&-18&-20&-20\\
-20&-20&-18&-14\\
-22&-20&-14&0
\end{pmatrix}.
$$

A state next to a terminal is not worth $-1$ because the random policy often moves away before eventually terminating. Value summarizes the entire future policy, not only the best immediate transition.

### Policy improvement theorem

Suppose a new policy $\pi'$ satisfies

$$
q_\pi(s,\pi'(s))\geq v_\pi(s)
$$

for every state. Then

$$
v_{\pi'}(s)\geq v_\pi(s)
$$

for every state.

A greedy policy satisfies the premise:

$$
\pi'(s)
\in
\arg\max_a q_\pi(s,a).
$$

The proof repeatedly substitutes the one-step improvement:

$$
\begin{aligned}
v_\pi(s)
&\leq q_\pi(s,\pi'(s))\\
&=\mathbb{E}_{\pi'}[R_{t+1}+\gamma v_\pi(S_{t+1})\mid S_t=s]\\
&\leq\mathbb{E}_{\pi'}[R_{t+1}+\gamma q_\pi(S_{t+1},\pi'(S_{t+1}))\mid S_t=s]\\
&\leq\cdots\leq v_{\pi'}(s).
\end{aligned}
$$

### Policy iteration

Policy iteration alternates exact or approximate evaluation with greedy improvement.

```text
initialize policy pi
repeat:
    evaluate pi to obtain v_pi
    for each state s:
        choose pi_new(s) in argmax_a [r(s,a) + gamma sum_s' P(s'|s,a) v_pi(s')]
    if pi_new == pi:
        stop
    pi = pi_new
```

For a finite discounted MDP, exact evaluation and consistent tie handling imply termination at an optimal policy. A convenient rule is to keep the current action whenever it remains greedy. Then every policy change is strictly improving in at least one state, and only finitely many deterministic policies exist.

### Value iteration

Value iteration performs only one optimality backup before improving again:

$$
v_{k+1}=T^*v_k.
$$

Componentwise,

$$
\boxed{
v_{k+1}(s)
=
\max_a
\left[
r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_k(s')
\right].
}
$$

Since $T^*$ is a contraction,

$$
\|v_k-v_*\|_\infty
\leq
\gamma^k\|v_0-v_*\|_\infty.
$$

After convergence, extract a greedy policy:

$$
\pi_*(s)
\in
\arg\max_a
\left[
r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_*(s')
\right].
$$

### Generalized policy iteration

Policy iteration and value iteration are endpoints of a continuum. In **generalized policy iteration**, evaluation and improvement proceed on different timescales and need not finish before the other resumes.

This viewpoint anticipates actor-critic methods:

- the critic approximately evaluates the current policy;
- the actor approximately improves it;
- neither computation is exact before the next update.

### DP comparison

| Method | Evaluation work per outer step | Improvement | Main tradeoff |
|---|---|---|---|
| Policy iteration | Near-complete | Explicit greedy step | Expensive evaluation, few policy changes |
| Modified policy iteration | Several sweeps | Explicit greedy step | Intermediate compromise |
| Value iteration | One sweep | Implicit in max | Cheap sweep, more iterations |

### Limitations of dynamic programming

DP requires:

- a known transition and reward model;
- enough memory to store values for every state;
- enough computation to sweep through the state space.

These limits motivate learning from sampled experience.

---

## 5. Monte Carlo Methods

### Intuition first: estimate value by averaging complete outcomes

Monte Carlo methods do not need a transition model and do not bootstrap. They run episodes, observe complete returns, and average those returns.

The statistical analogy is estimating a commute time by recording many complete trips rather than constructing a traffic model.

### Monte Carlo prediction

Generate an episode under policy $\pi$:

$$
S_0,A_0,R_1,S_1,\ldots,S_T.
$$

For each visit to state $s$, compute

$$
G_t
=
\sum_{k=0}^{T-t-1}\gamma^kR_{t+k+1}.
$$

Then update

$$
V(s)
\leftarrow
V(s)+\alpha[G_t-V(s)].
$$

With $\alpha=1/N(s)$, this is an incremental sample mean.

### First-visit and every-visit estimators

- **First-visit MC:** use only the first visit to $s$ in each episode.
- **Every-visit MC:** use every visit to $s$.

Returns from different visits in the same episode are dependent. The every-visit estimator should therefore be understood through episode-level laws of large numbers rather than by pretending that all visits are i.i.d.

### Prediction convergence

For a fixed policy in a finite episodic MDP, suppose:

- episodes restart independently;
- state $s$ has positive visitation probability;
- relevant returns have finite expectation;
- every retained sample receives sample-average or Robbins-Monro weighting.

Then first-visit and every-visit MC estimates converge almost surely to $v_\pi(s)$.

For general step sizes, require per-state conditions

$$
\sum_{n=1}^{\infty}\alpha_n(s)=\infty,
\qquad
\sum_{n=1}^{\infty}\alpha_n(s)^2<\infty.
$$

A constant step size tracks nonstationarity but generally leaves persistent sampling noise.

### Monte Carlo control

Without a model, policy improvement requires action values. Estimate

$$
q_\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a].
$$

A control algorithm alternates:

1. sample episodes;
2. update $Q(s,a)$ toward observed returns;
3. make the policy more greedy with respect to $Q$.

### Exploration and $\varepsilon$-greedy policies

An $\varepsilon$-greedy policy assigns

$$
\pi(a\mid s)
=
\begin{cases}
1-\varepsilon+\dfrac{\varepsilon}{|\mathcal A(s)|},&a\in\arg\max_{a'}Q(s,a'),\\[6pt]
\dfrac{\varepsilon}{|\mathcal A(s)|},&\text{otherwise}.
\end{cases}
$$

This ensures nonzero probability for every action while favoring current estimates.

For convergence to an optimal policy in tabular control, exploration usually must be **greedy in the limit with infinite exploration**:

- every state-action pair is visited infinitely often;
- $\varepsilon_t\to0$ so the policy becomes greedy asymptotically.

### Off-policy Monte Carlo

Suppose data are generated by behavior policy $b$, but we want to estimate target policy $\pi$. The trajectory likelihood ratio from time $t$ is

$$
\rho_{t:T-1}
=
\prod_{k=t}^{T-1}
\frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)}.
$$

The support condition is essential:

$$
b(a\mid s)>0
\quad\text{whenever}\quad
\pi(a\mid s)>0.
$$

Ordinary importance sampling estimates

$$
\hat v_{\mathrm{OIS}}(s)
=
\frac{1}{N(s)}
\sum_{i=1}^{N(s)}\rho_iG_i.
$$

It is unbiased under the support and integrability assumptions but can have enormous variance.

Weighted importance sampling uses

$$
\hat v_{\mathrm{WIS}}(s)
=
\frac{\sum_i\rho_iG_i}{\sum_i\rho_i}.
$$

It is generally biased in finite samples but often much more stable.

> [!WARNING]
> Importance sampling corrects probabilities; it cannot reconstruct outcomes for actions that the behavior policy never took.

### MC strengths and limitations

| Property | Monte Carlo |
|---|---|
| Model required | No |
| Bootstrapping | No |
| Must wait for termination | Standard episodic MC does |
| Bias for fixed-policy complete returns | None from bootstrapping |
| Variance | Often high |
| Continuing tasks | Require truncation, regeneration, or another objective |

---

## 6. Temporal-Difference Learning

### Intuition first: learn before the episode ends

Temporal-difference learning combines sampling with bootstrapping.

Instead of waiting for the full return, TD uses the one-step target

$$
R_{t+1}+\gamma V(S_{t+1}).
$$

It asks: “After observing one transition, how inconsistent was my old estimate with the reward plus my estimate of what comes next?”

### TD(0) prediction

The update is

$$
\boxed{
V(S_t)
\leftarrow
V(S_t)
+
\alpha
\left[
R_{t+1}
+
\gamma(1-d_{t+1})V(S_{t+1})
-
V(S_t)
\right].
}
$$

The TD error is

$$
\delta_t
=
R_{t+1}
+
\gamma(1-d_{t+1})V(S_{t+1})
-
V(S_t).
$$

Here $d_{t+1}=1$ only for a true terminal transition.

### DP, MC, and TD as target choices

| Method | Target | Expected or sampled? | Bootstraps? |
|---|---|---|---:|
| DP | $\mathbb E[R_{t+1}+\gamma V(S_{t+1})\mid S_t=s]$ | Expected | Yes |
| MC | $G_t$ | Sampled complete return | No |
| TD(0) | $R_{t+1}+\gamma V(S_{t+1})$ | Sampled one-step | Yes |

Two axes organize these methods:

- **width:** average over all possible transitions or sample one branch;
- **depth:** bootstrap after one step or continue to the end.

### Why tabular TD(0) converges

For a fixed policy, define the sampling noise

$$
M_{t+1}
=
R_{t+1}+\gamma V_t(S_{t+1})-(T^\pi V_t)(S_t).
$$

Conditioned on the history through $S_t$,

$$
\mathbb E[M_{t+1}\mid\mathcal F_t]=0.
$$

The asynchronous update can be written

$$
V_{t+1}(s)
=
V_t(s)
+
\alpha_t(s)\mathbf 1\{S_t=s\}
\left[
(T^\pi V_t)(s)-V_t(s)+M_{t+1}
\right].
$$

Its mean drift points toward the unique fixed point of the contraction $T^\pi$. Under bounded rewards, infinite state visitation, and per-state Robbins-Monro step sizes,

$$
V_t\xrightarrow{\mathrm{a.s.}}v_\pi.
$$

The proof uses asynchronous stochastic approximation. The assumptions are not optional:

- constant learning rates generally produce a stationary error distribution rather than exact convergence;
- a state visited only finitely often may retain arbitrary error;
- nonstationary rewards or transitions violate the fixed-target theorem.

### SARSA: on-policy TD control

SARSA updates from the tuple

$$
(S_t,A_t,R_{t+1},S_{t+1},A_{t+1}).
$$

Its update is

$$
\boxed{
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)
+
\alpha
\left[
R_{t+1}
+
\gamma(1-d_{t+1})Q(S_{t+1},A_{t+1})
-
Q(S_t,A_t)
\right].
}
$$

The next action $A_{t+1}$ is sampled from the current behavior policy. Therefore SARSA learns the value of the policy that actually includes exploration.

### Q-learning: off-policy TD control

Q-learning uses a greedy target regardless of the next behavior action:

$$
\boxed{
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)
+
\alpha
\left[
R_{t+1}
+
\gamma(1-d_{t+1})\max_{a'}Q(S_{t+1},a')
-
Q(S_t,A_t)
\right].
}
$$

It is off-policy because:

- the behavior policy may explore;
- the target uses the greedy policy implied by $Q$.

### Q-learning convergence theorem

In a finite stationary MDP with bounded rewards and $\gamma<1$, tabular Q-learning converges almost surely to $q_*$ when:

1. every state-action pair is updated infinitely often;
2. each pair's step sizes satisfy

$$
\sum_n\alpha_n(s,a)=\infty,
\qquad
\sum_n\alpha_n(s,a)^2<\infty.
$$

Define the optimality operator on action values:

$$
(T^*Q)(s,a)
=
\mathbb E
\left[
R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')
\mid S_t=s,A_t=a
\right].
$$

It is a $\gamma$-contraction in the sup norm. The sampled update is asynchronous stochastic approximation to its unique fixed point $q_*$.

The theorem does **not** cover finite replay, constant learning rates, nonstationary tasks, insufficient exploration, or neural networks.

### Expected SARSA

Expected SARSA replaces the sampled next action with an expectation under the target policy:

$$
\boxed{
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)
+
\alpha
\left[
R_{t+1}
+
\gamma(1-d_{t+1})
\sum_{a'}\pi(a'\mid S_{t+1})Q(S_{t+1},a')
-
Q(S_t,A_t)
\right].
}
$$

Relative to SARSA, it removes next-action sampling variance. If $\pi$ is greedy, the target reduces to Q-learning.

### Worked example: cliff walking

```text
+--+--+--+--+--+--+--+--+--+--+--+--+
| S|  |  |  |  |  |  |  |  |  |  | G|
+--+--+--+--+--+--+--+--+--+--+--+--+
|  |CC|CC|CC|CC|CC|CC|CC|CC|CC|CC|  |
+--+--+--+--+--+--+--+--+--+--+--+--+
```

Each step gives $-1$. Entering the cliff gives $-100$ and returns the agent to the start.

- Q-learning targets the greedy policy and learns the shortest path along the cliff edge.
- SARSA evaluates the exploratory policy. With persistent $\varepsilon$-greedy behavior, cliff-edge states are risky because exploratory actions can fall into the cliff.

This example separates two questions:

1. Which greedy policy is optimal?
2. Which learning behavior performs well while exploration remains active?

Q-learning can learn the optimal greedy policy while accumulating worse online return during training.

### $n$-step TD

The $n$-step return is

$$
G_t^{(n)}
=
\sum_{k=0}^{n-1}\gamma^kR_{t+k+1}
+
\gamma^nV(S_{t+n}),
$$

with the bootstrap omitted if the episode terminates first.

The update is

$$
V(S_t)
\leftarrow
V(S_t)+\alpha[G_t^{(n)}-V(S_t)].
$$

- $n=1$ gives TD(0);
- $n$ equal to the remaining episode length gives Monte Carlo;
- intermediate $n$ trades bootstrap bias against sampling variance.

### TD($\lambda$): averaging backup lengths

The forward-view $\lambda$-return for an episode ending at $T$ is

$$
G_t^\lambda
=
(1-\lambda)
\sum_{n=1}^{T-t-1}\lambda^{n-1}G_t^{(n)}
+
\lambda^{T-t-1}G_t^{(T-t)}.
$$

At the endpoints:

$$
\lambda=0\Rightarrow G_t^\lambda=G_t^{(1)},
$$

$$
\lambda=1\Rightarrow G_t^\lambda=G_t.
$$

### Eligibility traces

The backward view implements the same credit assignment online. For accumulating traces,

$$
e_t(s)
=
\gamma\lambda e_{t-1}(s)+\mathbf 1\{S_t=s\}.
$$

Then update every state:

$$
V(s)
\leftarrow
V(s)+\alpha\delta_t e_t(s).
$$

A trace is a decaying memory of recent states. When a TD error occurs, recently visited states receive more credit.

> [!NOTE]
> Forward-view and backward-view equivalence is exact in the offline episodic case with matching definitions. Online variants such as true-online TD($\lambda$) handle changing weights more carefully.

---

## Common misconceptions

### “Off-policy means exploration is unnecessary”

Off-policy learning separates the target policy from the behavior policy. The behavior policy still must visit every state-action pair needed by the target.

### “TD is biased and Monte Carlo is unbiased, so MC is always better”

TD targets can be biased because they bootstrap, but their lower variance and online updates can produce better finite-sample learning. The correct question is the bias-variance tradeoff under the task's horizon and noise.

### “Pseudocode convergence follows from the Bellman contraction”

The contraction proves convergence of the exact operator. Sampled algorithms also need stochastic-approximation conditions. Function approximation introduces further complications.

### “A terminal flag and a timeout are interchangeable”

A true terminal state has no future return. A time-limit cutoff may hide a continuing future and usually retains a bootstrap term.

---

## Chapter summary

| Method | Model | Samples | Bootstrap | Target policy |
|---|---:|---:|---:|---|
| Policy evaluation | Required | No | Yes | Fixed $\pi$ |
| Value iteration | Required | No | Yes | Greedy |
| Monte Carlo | No | Yes | No | Usually on-policy; IS enables off-policy |
| TD(0) | No | Yes | Yes | Fixed $\pi$ |
| SARSA | No | Yes | Yes | Current behavior policy |
| Q-learning | No | Yes | Yes | Greedy target policy |
| Expected SARSA | No | Yes | Yes | User-specified target policy |

The unifying question is: **what target is used to correct the current estimate?**

---

## Knowledge check and exercises

### Conceptual

1. Explain the difference between a Bellman equation and a Bellman update.
2. Why can policy iteration change policies with equal values unless ties are handled consistently?
3. Explain why every-visit returns within one episode are not i.i.d.
4. Compare the behavior learned by SARSA and Q-learning in cliff walking.
5. Explain why a constant learning rate is sensible in a nonstationary task even though it violates exact-convergence conditions.

### Derivations

6. Prove that $T^*$ is a $\gamma$-contraction in the sup norm.
7. Derive the residual error bound from $\Delta_k=\|v_{k+1}-v_k\|_\infty$.
8. Show that Expected SARSA becomes Q-learning under a greedy target policy.
9. Verify that the Q-learning sampling noise has conditional mean zero.
10. Derive the forward-view $\lambda$-return weights and show that they sum to one.

### Implementation

11. Reproduce the $4\times4$ gridworld values with synchronous and in-place policy evaluation.
12. Compare policy iteration, modified policy iteration, and value iteration by counting Bellman backups rather than only outer loops.
13. Implement first-visit and every-visit MC prediction and show uncertainty across independent episodes.
14. Compare SARSA, Expected SARSA, and Q-learning on cliff walking across multiple seeds.
15. Add unit tests for terminal and truncation targets.
16. Implement $n$-step TD for several $n$ and plot error against both environment steps and wall-clock time.

### Primary readings

- Sutton and Barto, *Reinforcement Learning: An Introduction*, Chapters 4–7 and 12.
- Christopher Watkins and Peter Dayan, “Q-learning” (1992).
- Tommi Jaakkola, Michael Jordan, and Satinder Singh, “On the Convergence of Stochastic Iterative Dynamic Programming Algorithms” (1994).
- John Tsitsiklis, “Asynchronous Stochastic Approximation and Q-Learning” (1994).
