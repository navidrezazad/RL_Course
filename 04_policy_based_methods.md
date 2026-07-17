# Part IV — Policy-Based Methods

## Learning objectives

By the end of this chapter, you should be able to:

- derive the score-function policy gradient from a trajectory objective;
- explain why reward-to-go and state-dependent baselines reduce variance without changing the expected gradient;
- distinguish a baseline from a bootstrapped critic;
- derive Generalized Advantage Estimation and interpret its bias-variance tradeoff;
- derive the local natural-gradient step and explain the motivation behind TRPO;
- explain exactly what PPO clipping changes—and what it does not guarantee;
- compare stochastic and deterministic actor-critic methods for continuous control;
- derive the central update equations for DDPG, TD3, and Soft Actor-Critic.

### Standing assumptions and notation

Unless stated otherwise, we consider a discounted episodic MDP with initial-state distribution $\rho_0$, differentiable policy $\pi_\theta$, bounded rewards, and either a finite horizon or $0\leq\gamma<1$.

A trajectory is

$$
\tau=(S_0,A_0,R_1,S_1,A_1,R_2,\ldots,S_T),
$$

and the return from time $t$ is

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^kR_{t+k+1}.
$$

The terminal indicator $d_{t+1}$ equals $1$ only for a true terminal transition. A time-limit truncation is recorded separately and normally retains a bootstrap term.

---

## 9. Policy-Gradient Methods

### Intuition first: learn the decision rule directly

Value-based methods learn how good actions are and then derive a policy by selecting a high-value action. Policy-based methods parameterize the decision rule itself:

$$
\pi_\theta(a\mid s).
$$

The parameters are adjusted so that trajectories with larger return become more likely.

This direct approach is especially useful when:

- actions are continuous and computing $\arg\max_a Q(s,a)$ is difficult;
- the desired policy should remain stochastic;
- smooth changes in action probabilities are preferable to abrupt argmax switches;
- the policy must represent structured distributions, such as correlated or bounded controls.

The central question is therefore:

> How do we differentiate expected return when changing the policy also changes the distribution of every future state and action?

The policy-gradient theorem supplies the answer.

### Policy parameterizations

#### Discrete actions: softmax policy

Let $h_\theta(s,a)$ be an action preference or logit. Define

$$
\pi_\theta(a\mid s)
=
\frac{\exp h_\theta(s,a)}
{\sum_{a'}\exp h_\theta(s,a')}.
$$

For numerical stability, implementations subtract the largest logit before exponentiating.

For a linear preference,

$$
h_\theta(s,a)=\theta^\top x(s,a).
$$

The score function has the useful form

$$
\nabla_\theta\log\pi_\theta(a\mid s)
=
x(s,a)-\sum_{a'}\pi_\theta(a'\mid s)x(s,a').
$$

The gradient therefore increases the selected action's features relative to the policy-weighted average.

#### Continuous actions: Gaussian policy

For a scalar action, a common policy is

$$
A\mid S=s
\sim
\mathcal N\!\left(\mu_\theta(s),\sigma_\theta(s)^2\right).
$$

Its density is

$$
\pi_\theta(a\mid s)
=
\frac{1}{\sigma_\theta(s)\sqrt{2\pi}}
\exp\left(
-\frac{(a-\mu_\theta(s))^2}{2\sigma_\theta(s)^2}
\right).
$$

For vector actions, a diagonal Gaussian is common:

$$
A\mid S=s
\sim
\mathcal N\!\left(\mu_\theta(s),\operatorname{diag}(\sigma_\theta(s)^2)\right).
$$

Networks usually output $\log\sigma_\theta(s)$ rather than $\sigma_\theta(s)$ directly.

For bounded actions, one often samples an unconstrained variable

$$
U=\mu_\theta(s)+\sigma_\theta(s)\odot\varepsilon,
\qquad
\varepsilon\sim\mathcal N(0,I),
$$

and applies

$$
A=\tanh U.
$$

The log density must then include the change-of-variables correction:

$$
\log\pi_\theta(a\mid s)
=
\log p_\theta(u\mid s)
-
\sum_j\log\left(1-\tanh^2u_j\right),
$$

up to the numerical stabilization used in code.

> [!WARNING]
> Clipping a Gaussian sample to the action bounds is not equivalent to using a correctly normalized bounded distribution. The mismatch can bias likelihood-ratio calculations.

### The start-state objective

Define

$$
J(\theta)
=
\mathbb E_{\tau\sim p_\theta}
\left[
\sum_{t=0}^{T-1}\gamma^tR_{t+1}
\right].
$$

The trajectory density factorizes as

$$
p_\theta(\tau)
=
\rho_0(S_0)
\prod_{t=0}^{T-1}
\pi_\theta(A_t\mid S_t)
P(S_{t+1},R_{t+1}\mid S_t,A_t).
$$

Only the policy factors depend on $\theta$. The environment dynamics do not need to be differentiable.

### The log-derivative identity

For any positive differentiable density $p_\theta(x)$,

$$
\nabla_\theta p_\theta(x)
=
p_\theta(x)\nabla_\theta\log p_\theta(x).
$$

This follows from

$$
\nabla_\theta\log p_\theta(x)
=
\frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}.
$$

It converts a derivative of a probability into an expectation involving a score function.

### Trajectory-level policy-gradient derivation

Let

$$
R(\tau)=\sum_{t=0}^{T-1}\gamma^tR_{t+1}.
$$

Then

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=
\nabla_\theta\int p_\theta(\tau)R(\tau)\,d\tau\\
&=
\int p_\theta(\tau)
\nabla_\theta\log p_\theta(\tau)
R(\tau)\,d\tau\\
&=
\mathbb E_{\tau\sim p_\theta}
\left[
R(\tau)\nabla_\theta\log p_\theta(\tau)
\right].
\end{aligned}
$$

Because the environment terms are independent of $\theta$,

$$
\nabla_\theta\log p_\theta(\tau)
=
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(A_t\mid S_t).
$$

Therefore

$$
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(A_t\mid S_t)
R(\tau)
\right].
$$

This estimator is correct but unnecessarily noisy: an action at time $t$ cannot causally influence rewards that occurred before time $t$.

### Causality and reward-to-go

The expected contribution of past rewards vanishes. Replacing total trajectory return with the future return gives

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_{t=0}^{T-1}
\gamma^tG_t
\nabla_\theta\log\pi_\theta(A_t\mid S_t)
\right].
}
$$

The factor $\gamma^t$ appears because $G_t$ discounts relative to time $t$, whereas the start-state objective discounts relative to time $0$.

Some texts omit $\gamma^t$. They are usually using a different time-weighted objective or sampling convention. Both forms can be valid, but the objective and estimator must be matched explicitly.

### Discounted occupancy measure

Define the unnormalized discounted state occupancy

$$
d_{\pi,\rho_0}^\gamma(s)
=
\sum_{t=0}^{\infty}
\gamma^t
\Pr_\pi(S_t=s,\,t<T\mid S_0\sim\rho_0).
$$

The policy-gradient theorem can then be written as

$$
\boxed{
\nabla_\theta J(\theta)
=
\sum_s d_{\pi,\rho_0}^\gamma(s)
\sum_a
\pi_\theta(a\mid s)
q_\pi(s,a)
\nabla_\theta\log\pi_\theta(a\mid s).
}
$$

Equivalently,

$$
\nabla_\theta J(\theta)
=
\mathbb E_{s\sim d_\pi^\gamma,\,a\sim\pi_\theta}
\left[
q_\pi(s,a)\nabla_\theta\log\pi_\theta(a\mid s)
\right],
$$

where the expectation notation absorbs the unnormalized occupancy convention.

### Why the theorem matters

The occupancy distribution depends on $\theta$ through every earlier action. Yet the final expression does not require differentiating the transition dynamics or explicitly differentiating the occupancy measure. Sampling trajectories automatically weights states according to how often the current policy reaches them.

This is powerful, but it also creates an important limitation:

> The gradient improves performance under the states the current policy visits. It does not directly optimize behavior in states the current policy never reaches.

### REINFORCE

REINFORCE replaces $q_\pi(S_t,A_t)$ with the sampled return $G_t$:

$$
\boxed{
\theta
\leftarrow
\theta
+
\alpha\gamma^tG_t
\nabla_\theta\log\pi_\theta(A_t\mid S_t).
}
$$

A complete episodic version is:

```text
for each episode:
    generate a trajectory with pi_theta
    compute returns G_t by a backward pass
    for t = 0, ..., T - 1:
        theta <- theta
                 + alpha * gamma^t * G_t
                 * grad_theta log pi_theta(A_t | S_t)
```

REINFORCE is conceptually clean and unbiased under the stated objective, but often has high variance because each update depends on a full stochastic return.

### A one-state example

Suppose a one-state bandit has two actions:

$$
\mathbb E[R\mid a_1]=3,
\qquad
\mathbb E[R\mid a_2]=1.
$$

Let the policy be logistic:

$$
\pi_\theta(a_1)=\sigma(\theta),
\qquad
\pi_\theta(a_2)=1-\sigma(\theta).
$$

Then

$$
J(\theta)=3\sigma(\theta)+1\bigl(1-\sigma(\theta)\bigr)
=1+2\sigma(\theta),
$$

so

$$
\nabla_\theta J(\theta)
=2\sigma(\theta)(1-\sigma(\theta))>0.
$$

The score-function estimator gives the same expected direction:

$$
\mathbb E\left[R\nabla_\theta\log\pi_\theta(A)\right]
=
\nabla_\theta J(\theta).
$$

Individual samples are noisy, but their average points toward increasing the probability of $a_1$.

### Variance reduction with state-dependent baselines

For any function $b(s)$ that does not depend on the sampled action,

$$
\mathbb E_{A\sim\pi_\theta(\cdot\mid s)}
\left[
 b(s)\nabla_\theta\log\pi_\theta(A\mid s)
\right]
=0.
$$

Proof:

$$
\begin{aligned}
\sum_a\pi_\theta(a\mid s)b(s)
\nabla_\theta\log\pi_\theta(a\mid s)
&=
b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=
b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta 1\\
&=0.
\end{aligned}
$$

Therefore

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_t\gamma^t
\left(G_t-b(S_t)\right)
\nabla_\theta\log\pi_\theta(A_t\mid S_t)
\right].
}
$$

A poor state-only baseline can fail to reduce variance, but it does not bias the expected gradient.

### Why the value function is a natural baseline

Choosing

$$
b(s)=v_\pi(s)
$$

gives the advantage

$$
A_\pi(s,a)=q_\pi(s,a)-v_\pi(s).
$$

The advantage asks:

> Was this action better or worse than what the policy usually achieves from this state?

The value baseline removes the large state-dependent component of return that is common across actions.

#### Numerical intuition

Suppose two actions yield returns near $100$:

- $a_1$: return $101$;
- $a_2$: return $99$.

Raw returns are large and both are positive. With baseline $b=100$, the learning signals become $+1$ and $-1$, exposing the action-relevant difference while removing the common level.

### The minimum-variance scalar baseline

For score vector

$$
z=\nabla_\theta\log\pi_\theta(A\mid s),
$$

one scalar state baseline that minimizes the conditional second moment is

$$
\boxed{
b^*(s)
=
\frac{\mathbb E\left[q_\pi(s,A)\|z\|^2\mid S=s\right]}
{\mathbb E\left[\|z\|^2\mid S=s\right]}.
}
$$

This is not generally identical to $v_\pi(s)$ because actions with larger score norms contribute more to gradient variance. The value function remains a practical and usually effective approximation.

### Baseline versus critic: the crucial distinction

Consider two estimators.

#### Monte Carlo return with a baseline

$$
\hat g_t
=
\gamma^t
\left(G_t-b(S_t)\right)
\nabla_\theta\log\pi_\theta(A_t\mid S_t).
$$

As long as $b$ is state-only, the estimator remains unbiased even if $b$ is inaccurate.

#### Bootstrapped TD advantage

$$
\hat A_t
=
R_{t+1}
+
\gamma(1-d_{t+1})\hat V(S_{t+1})
-
\hat V(S_t).
$$

Here the critic enters the target. If $\hat V$ is wrong, the expected estimate need not equal the true advantage.

> [!IMPORTANT]
> “The critic is only a baseline” is true for subtracting a state-only estimate from an unbiased return. It is not generally true once the critic appears inside a bootstrapped target.

### Actor-critic methods

Actor-critic maintains:

- an **actor** $\pi_\theta(a\mid s)$;
- a **critic** $V_w(s)$ or $Q_w(s,a)$.

For a state-value critic, define

$$
\delta_t
=
R_{t+1}
+
\gamma(1-d_{t+1})V_w(S_{t+1})
-
V_w(S_t).
$$

A one-step update is

$$
w
\leftarrow
w+\alpha_w\delta_t\nabla_wV_w(S_t),
$$

$$
\theta
\leftarrow
\theta+
\alpha_\theta\gamma^t\delta_t
\nabla_\theta\log\pi_\theta(A_t\mid S_t).
$$

When $V_w=v_\pi$ exactly,

$$
\begin{aligned}
\mathbb E[\delta_t\mid S_t=s,A_t=a]
&=
r(s,a)
+
\gamma\sum_{s'}P(s'\mid s,a)v_\pi(s')
-
v_\pi(s)\\
&=q_\pi(s,a)-v_\pi(s)\\
&=A_\pi(s,a).
\end{aligned}
$$

An approximate critic lowers variance and enables online updates, but can introduce bias.

### Why actor-critic can be faster than REINFORCE

- It updates before an episode ends.
- It replaces a full random return with a shorter-horizon estimate.
- It can reuse learned state structure through the critic.
- It naturally supports continuing tasks.

The cost is dependence on critic quality and the stability of joint actor-critic optimization.

### Compatible function approximation

In classical policy-gradient theory, a specially structured advantage approximator can preserve the exact natural-gradient direction. Let

$$
f_\theta(s,a)=\nabla_\theta\log\pi_\theta(a\mid s)
$$

and approximate

$$
A_\pi(s,a)\approx w^\top f_\theta(s,a).
$$

Under the compatibility and least-squares conditions, $w$ estimates a Fisher-preconditioned gradient. This result motivates natural actor-critic methods, but generic neural critics do not automatically satisfy the compatibility conditions.

---

## 10. Advanced Policy Optimization

### Generalized Advantage Estimation

#### Intuition first: choose how far credit should travel

One-step TD has low variance but relies heavily on the critic. Monte Carlo uses actual rewards to the end of the episode but has higher variance. Generalized Advantage Estimation, or GAE, interpolates between them.

Define the masked TD residual

$$
\delta_t
=
R_{t+1}
+
\gamma(1-d_{t+1})V(S_{t+1})
-
V(S_t).
$$

The $k$-step advantage estimate can be written as

$$
\hat A_t^{(k)}
=
\sum_{l=0}^{k-1}\gamma^l\delta_{t+l}.
$$

For example,

$$
\hat A_t^{(1)}=\delta_t,
$$

and

$$
\hat A_t^{(2)}=\delta_t+\gamma\delta_{t+1}.
$$

GAE forms an exponentially weighted average of these horizons:

$$
\boxed{
\hat A_t^{\operatorname{GAE}(\gamma,\lambda)}
=
\sum_{l=0}^{T-t-1}
(\gamma\lambda)^l\delta_{t+l}.
}
$$

The backward recursion is

$$
\hat A_t
=
\delta_t
+
\gamma\lambda(1-d_{t+1})\hat A_{t+1}.
$$

### Deriving GAE from $\lambda$-weighted returns

Let $G_t^{(k)}$ denote the $k$-step bootstrapped return. Define

$$
G_t^\lambda
=
(1-\lambda)
\sum_{k=1}^{T-t-1}
\lambda^{k-1}G_t^{(k)}
+
\lambda^{T-t-1}G_t^{(T-t)}.
$$

Then

$$
G_t^\lambda-V(S_t)
=
\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}.
$$

Thus GAE is the advantage form of the $\lambda$-return.

### Interpreting $\lambda$

| $\lambda$ | Main source of signal | Typical statistical effect |
|---:|---|---|
| $0$ | one-step TD residual | lower variance, greater critic dependence |
| between $0$ and $1$ | mixture of horizons | tunable compromise |
| $1$ | full return minus baseline on complete episodes | less bootstrap bias, higher sampling variance |

A rough effective trace horizon is

$$
H_{\text{GAE}}
\approx
\frac{1}{1-\gamma\lambda}.
$$

For $\gamma=0.99$ and $\lambda=0.95$,

$$
H_{\text{GAE}}
\approx
\frac{1}{1-0.9405}
\approx16.8.
$$

This does not mean all influence stops after 17 steps; it summarizes the geometric decay scale.

### GAE implementation cautions

- Tune $\lambda$ with rollout length and $\gamma$.
- Preserve bootstrapping at time-limit truncations.
- Inspect raw advantages before normalizing them.
- Reusing one rollout for many policy epochs makes its advantages stale relative to the new policy.
- An inaccurate critic can bias low-$\lambda$ estimates substantially.

### Information geometry and natural gradients

#### Why Euclidean parameter distance is misleading

Two small parameter changes can have very different effects on the policy distribution. Neural-network parameters are not a behaviorally uniform coordinate system.

The local KL divergence provides a policy-space metric. For a small step $\Delta\theta$,

$$
\mathbb E_s
\left[
D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot\mid s)
\,\|\,
\pi_{\theta+\Delta\theta}(\cdot\mid s)
\right)
\right]
\approx
\frac12\Delta\theta^\top F\Delta\theta,
$$

where $F$ is the Fisher information matrix:

$$
F
=
\mathbb E_{s,a}
\left[
\nabla_\theta\log\pi_\theta(a\mid s)
\nabla_\theta\log\pi_\theta(a\mid s)^\top
\right].
$$

### Deriving the natural-gradient direction

Locally approximate improvement by

$$
J(\theta+\Delta\theta)
\approx
J(\theta)+g^\top\Delta\theta,
\qquad
g=\nabla_\theta J(\theta).
$$

Choose the best linearized improvement inside a local KL ball:

$$
\max_{\Delta\theta}
\quad
g^\top\Delta\theta
$$

subject to

$$
\frac12\Delta\theta^\top F\Delta\theta\leq\delta.
$$

The Lagrangian is

$$
\mathcal L(\Delta\theta,\eta)
=
g^\top\Delta\theta
-
\eta\left(
\frac12\Delta\theta^\top F\Delta\theta-\delta
\right).
$$

Setting the derivative with respect to $\Delta\theta$ to zero gives

$$
g-\eta F\Delta\theta=0,
$$

so

$$
\Delta\theta
\propto
F^{-1}g.
$$

The direction

$$
\boxed{
\widetilde\nabla_\theta J
=F^{-1}\nabla_\theta J
}
$$

is the **natural gradient**.

### Trust Region Policy Optimization

#### Intuition first: do not outrun the evidence

A policy-gradient estimate is justified by data from the old policy. If the new policy moves too far, the sampled advantages may no longer describe what the new policy will experience.

TRPO maximizes an importance-weighted surrogate while constraining policy change.

Let

$$
r_t(\theta)
=
\frac{\pi_\theta(A_t\mid S_t)}
{\pi_{\theta_{\text{old}}}(A_t\mid S_t)}.
$$

The practical surrogate is

$$
L_{\theta_{\text{old}}}(\theta)
=
\mathbb E_t
\left[
 r_t(\theta)\hat A_t
\right].
$$

TRPO approximately solves

$$
\max_\theta
\quad
L_{\theta_{\text{old}}}(\theta)
$$

subject to

$$
\mathbb E_t
\left[
D_{\mathrm{KL}}
\left(
\pi_{\theta_{\text{old}}}(\cdot\mid S_t)
\,\|\,
\pi_\theta(\cdot\mid S_t)
\right)
\right]
\leq\delta.
$$

### Theory boundary for TRPO

The monotonic-improvement motivation begins with a bound involving:

- exact advantages under the old policy;
- a surrogate evaluated over the old state distribution;
- a worst-case policy divergence over states.

Practical TRPO replaces these with sampled advantages, sampled states, an average-KL approximation, conjugate-gradient solves, and line search. It inherits a strong design rationale, not an unconditional guarantee for arbitrary neural implementations.

### How TRPO is implemented

1. Estimate the policy gradient $g$ from rollout data.
2. Compute Fisher-vector products without forming $F$ explicitly.
3. Use conjugate gradient to approximate $F^{-1}g$.
4. Scale the step to satisfy the quadratic KL constraint.
5. Backtrack with line search until the sampled surrogate improves and the sampled KL is acceptable.

This is more complex than ordinary first-order optimization, motivating PPO.

### Proximal Policy Optimization

PPO uses the same probability ratio but replaces the explicit constrained solve with a clipped surrogate.

The PPO-Clip objective is

$$
\boxed{
L^{\operatorname{CLIP}}(\theta)
=
\mathbb E_t
\left[
\min\left(
 r_t(\theta)\hat A_t,
 \operatorname{clip}\left(r_t(\theta),1-\epsilon,1+\epsilon\right)\hat A_t
\right)
\right].
}
$$

### Reading the clipped objective correctly

#### Positive advantage

When $\hat A_t>0$, increasing the sampled action probability is favorable. The objective stops increasing once

$$
r_t>1+\epsilon.
$$

#### Negative advantage

When $\hat A_t<0$, decreasing the sampled action probability is favorable. The objective stops improving once

$$
r_t<1-\epsilon.
$$

Clipping removes local incentive to push the sampled ratio farther in the favorable direction. It does not project the new policy into a hard ratio interval.

### What PPO clipping does not guarantee

PPO clipping does not ensure:

- a small global KL divergence;
- bounded changes to unsampled actions;
- bounded policy change at unseen states;
- unbiased advantage estimates;
- monotonic improvement;
- immunity to repeated-epoch overfitting;
- protection from reward misspecification.

Shared neural parameters can change many probabilities even when the sampled term is flat. Multiple minibatch epochs can also accumulate a large policy change.

> [!IMPORTANT]
> PPO is best understood as a monitored training protocol, not merely one equation.

### PPO-Penalty

An alternative objective directly penalizes KL drift:

$$
L^{\operatorname{KPEN}}(\theta)
=
\mathbb E_t
\left[
 r_t(\theta)\hat A_t
-
\beta
D_{\mathrm{KL}}
\left(
\pi_{\theta_{\text{old}}}(\cdot\mid S_t)
\,\|\,
\pi_\theta(\cdot\mid S_t)
\right)
\right].
$$

A controller can increase $\beta$ when KL is too large and decrease it when KL is too small.

### The full PPO loss

Implementations often maximize

$$
L^{\operatorname{CLIP}}
-c_vL^V
+c_H\mathcal H(\pi_\theta),
$$

where

$$
L^V
=
\frac12\left(V_\phi(S_t)-\hat V_t^{\text{target}}\right)^2
$$

and

$$
\mathcal H(\pi_\theta(\cdot\mid s))
=
-\mathbb E_{A\sim\pi_\theta}[\log\pi_\theta(A\mid s)].
$$

If the code minimizes a loss, the signs are reversed.

Optional implementation choices include:

- value-function clipping;
- advantage normalization;
- reward or return normalization;
- shared versus separate actor and critic networks;
- target-KL early stopping;
- gradient clipping;
- entropy schedules.

These are part of the empirical method and should be reported.

### PPO as a monitored protocol

```text
for each policy update:
    collect fresh rollouts with pi_old
    compute returns and GAE advantages
    log raw return, value error, and advantage distributions

    optionally normalize advantages for optimization

    for epoch in 1, ..., K:
        shuffle rollout sequences or transitions as appropriate

        for minibatch in rollout batch:
            compute sampled ratios pi_theta / pi_old
            compute clipped policy surrogate
            compute value loss and entropy bonus
            take an optimizer step with gradient clipping

        estimate KL(pi_old || pi_theta)
        log ratio percentiles and clip fraction

        if sampled KL exceeds the target:
            stop reusing this rollout batch

    evaluate on independent episodes
```

Useful diagnostics include:

| Diagnostic | Interpretation |
|---|---|
| approximate KL | aggregate drift on sampled states |
| ratio median, p95, p99 | tail behavior hidden by a mean |
| clip fraction | fraction of samples with saturated surrogate |
| policy entropy | exploration and support collapse |
| action standard deviation | continuous-policy spread |
| value-versus-return calibration | critic reliability |
| advantage percentiles | outlier-driven updates |

### A two-action clipping counterexample

Suppose at one state the old policy is

$$
\pi_{\text{old}}=(0.999,0.001).
$$

A finite batch may contain only the common action. The new policy could become

$$
\pi_{\text{new}}=(0.99,0.01),
$$

increasing the rare action tenfold. If the rare action was not sampled, its change is absent from the sampled ratio terms, even though the full distribution changed materially relative to its old rare-event probability.

This is why sampled clipping must be accompanied by distribution-level diagnostics.

### Deterministic policy gradients

#### Motivation

A stochastic policy integrates over actions in the policy-gradient theorem. For high-dimensional continuous action spaces, a deterministic actor can instead output one action directly:

$$
a=\mu_\theta(s).
$$

For the discounted occupancy induced by $\mu_\theta$, the deterministic policy-gradient theorem has the form

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E_{S\sim d^{\mu}}
\left[
\nabla_\theta\mu_\theta(S)
\nabla_aQ^{\mu}(S,a)
\big|_{a=\mu_\theta(S)}
\right].
}
$$

The chain rule differentiates through the critic with respect to the action.

The theorem still requires a correct action-value gradient in the relevant state-action region. A learned critic can be wrong precisely where the actor tries to exploit it.

### Deep Deterministic Policy Gradient

DDPG combines:

- deterministic actor $\mu_\theta(s)$;
- critic $Q_\phi(s,a)$;
- replay buffer;
- slowly updated target networks;
- external exploration noise.

The critic target is

$$
y_t
=
R_{t+1}
+
\gamma(1-d_{t+1})
Q_{\bar\phi}
\left(
S_{t+1},
\mu_{\bar\theta}(S_{t+1})
\right).
$$

The critic minimizes

$$
L_Q(\phi)
=
\mathbb E_{(s,a,r,s',d)\sim\mathcal D}
\left[
\frac12\left(Q_\phi(s,a)-y\right)^2
\right].
$$

The actor maximizes predicted value:

$$
J_\mu(\theta)
=
\mathbb E_{s\sim\mathcal D}
\left[
Q_\phi(s,\mu_\theta(s))
\right].
$$

Thus

$$
\nabla_\theta J_\mu
=
\mathbb E_s
\left[
\nabla_\theta\mu_\theta(s)
\nabla_aQ_\phi(s,a)
\big|_{a=\mu_\theta(s)}
\right].
$$

### Why DDPG can be brittle

- The actor is trained on critic extrapolations.
- A single critic can overestimate narrow action regions.
- Deterministic policies need an explicit exploration process.
- Replay data can be stale relative to the current actor.
- Small implementation changes can alter stability substantially.

### Twin Delayed DDPG

TD3 addresses three coupled failure modes.

#### 1. Twin critics and clipped double Q

Maintain $Q_{\phi_1}$ and $Q_{\phi_2}$ and use

$$
\min_{i=1,2}Q_{\bar\phi_i}
$$

in the target. This reduces attraction to critic-specific positive errors, while potentially introducing pessimism.

#### 2. Target-policy smoothing

Add clipped noise to the target action:

$$
\tilde a'
=
\mu_{\bar\theta}(s')
+
\operatorname{clip}(\varepsilon,-c,c),
\qquad
\varepsilon\sim\mathcal N(0,\sigma^2I).
$$

The target is

$$
\boxed{
y
=
r
+
\gamma(1-d)
\min_{i=1,2}
Q_{\bar\phi_i}(s',\tilde a').
}
$$

Smoothing discourages the actor from exploiting extremely narrow value spikes.

#### 3. Delayed actor updates

Update critics more frequently than the actor and target networks. The actor then responds to a somewhat better-fitted critic.

### Soft Actor-Critic

#### Intuition first: optimize reward while retaining alternatives

SAC maximizes expected reward plus policy entropy:

$$
J(\pi)
=
\mathbb E_\pi
\left[
\sum_{t=0}^{\infty}
\gamma^t
\left(
R_{t+1}
+
\alpha\mathcal H(\pi(\cdot\mid S_t))
\right)
\right].
$$

The temperature $\alpha>0$ controls the reward-entropy tradeoff.

Equivalent per-action notation is

$$
R_{t+1}-\alpha\log\pi(A_t\mid S_t).
$$

### Soft value functions

For a policy $\pi$,

$$
Q^\pi(s,a)
=
r(s,a)
+
\gamma\mathbb E_{s'\mid s,a}[V^\pi(s')],
$$

where

$$
V^\pi(s)
=
\mathbb E_{a\sim\pi(\cdot\mid s)}
\left[
Q^\pi(s,a)-\alpha\log\pi(a\mid s)
\right].
$$

For an unrestricted policy class and a normalizable action density, the optimal soft policy satisfies

$$
\boxed{
\pi^*(a\mid s)
=
\frac{\exp(Q^*(s,a)/\alpha)}
{\int\exp(Q^*(s,a')/\alpha)\,da'}.
}
$$

Thus $\alpha$ acts like a temperature:

- small $\alpha$: concentrated near high-$Q$ actions;
- large $\alpha$: more diffuse.

### SAC critic target

Modern SAC commonly uses two critics. Sample

$$
a'\sim\pi_\theta(\cdot\mid s')
$$

and define

$$
y
=
r
+
\gamma(1-d)
\left[
\min_{i=1,2}Q_{\bar\phi_i}(s',a')
-
\alpha\log\pi_\theta(a'\mid s')
\right].
$$

Each critic minimizes a squared Bellman error against this target.

### SAC actor objective

The actor minimizes

$$
\boxed{
J_\pi(\theta)
=
\mathbb E_{s\sim\mathcal D,\,a\sim\pi_\theta}
\left[
\alpha\log\pi_\theta(a\mid s)
-
\min_{i=1,2}Q_{\phi_i}(s,a)
\right].
}
$$

With a reparameterized action

$$
a=f_\theta(\varepsilon;s),
\qquad
\varepsilon\sim\mathcal N(0,I),
$$

gradients flow through both the sampled action and its log density.

### Automatic temperature tuning

Choose a target entropy $\mathcal H_{\text{target}}$. One common temperature objective is

$$
J(\alpha)
=
\mathbb E_{a\sim\pi_\theta}
\left[
-\alpha
\left(
\log\pi_\theta(a\mid s)
+
\mathcal H_{\text{target}}
\right)
\right].
$$

Optimizing $\log\alpha$ rather than $\alpha$ keeps the temperature positive.

### Comparing major policy-optimization methods

| Method | Policy | Data use | Main critic target | Main policy constraint or regularizer | Typical concern |
|---|---|---|---|---|---|
| REINFORCE | stochastic | on-policy | full return | none | high variance |
| Actor-Critic | stochastic | usually on-policy | TD or $n$-step | optional entropy | critic bias |
| TRPO | stochastic | on-policy batch | GAE/critic | approximate KL constraint | complex second-order solve |
| PPO | stochastic | repeated on-policy batch | GAE/critic | clipped ratio, often KL monitoring | stale-batch overfitting |
| DDPG | deterministic | replay, off-policy | one critic bootstrap | target networks | Q extrapolation and brittleness |
| TD3 | deterministic | replay, off-policy | minimum of two critics | target smoothing, delayed actor | pessimism and support mismatch |
| SAC | stochastic | replay, off-policy | entropy-regularized double critic | entropy temperature | critic/reward-scale sensitivity |

### Choosing an algorithm

A useful starting point is:

- **small or pedagogical episodic problem:** REINFORCE or simple actor-critic;
- **general on-policy baseline:** PPO with complete diagnostics;
- **continuous control with expensive interactions:** SAC or TD3;
- **when a hard update-size rationale matters:** TRPO or an explicitly KL-constrained method;
- **when the policy must remain meaningfully stochastic:** stochastic actor-critic or SAC.

No row is a universal winner. The environment, reward scale, data budget, action geometry, and implementation quality matter.

---

## Common misconceptions

### “Policy gradients do not need value functions”

The theorem does not require a value function, but practical variance reduction often does.

### “A baseline must be accurate to preserve unbiasedness”

A state-only baseline can be inaccurate and still leave the expected Monte Carlo policy gradient unchanged.

### “Every actor-critic update is an unbiased policy gradient”

No. Approximate bootstrapped advantages can be biased.

### “PPO constrains every probability ratio to $[1-\epsilon,1+\epsilon]$”

No. It clips a sampled surrogate term. The optimized network can still move outside that interval.

### “Natural gradient means multiplying by Adam's adaptive preconditioner”

No. The natural gradient uses the Fisher geometry of the policy distribution.

### “Entropy is only an exploration trick”

Entropy also changes the optimization objective and preserves policy support.

### “Two critics measure true uncertainty”

Their disagreement can be useful, but shared data and architecture can create shared errors.

---

## Chapter summary

1. The score-function identity converts derivatives of trajectory probabilities into sampleable policy gradients.
2. Reward-to-go removes causally irrelevant past rewards.
3. State-only baselines reduce variance without changing the expected Monte Carlo gradient.
4. Bootstrapped critics trade variance reduction for possible bias.
5. GAE controls how strongly the actor relies on short-horizon critic estimates versus longer sampled returns.
6. Natural gradients measure step size in policy space through the Fisher matrix.
7. TRPO approximately constrains KL drift; PPO clips a sampled surrogate and therefore needs explicit monitoring.
8. DDPG, TD3, and SAC use critics to optimize continuous-action policies, making critic reliability and action support central concerns.

---

## Knowledge check

1. Why does the derivative of the environment transition probability not appear in the score-function policy gradient?
2. Under the start-state discounted objective, why does REINFORCE contain $\gamma^tG_t$ rather than only $G_t$?
3. Prove that subtracting any state-only baseline preserves the expected policy gradient.
4. Give an example in which an inaccurate baseline is harmless for bias but an inaccurate bootstrap target is not.
5. Derive the backward recursion for GAE.
6. Starting from a local KL constraint, derive the natural-gradient direction.
7. Explain why PPO clipping does not imply a hard bound on full-policy KL.
8. Identify the three separate stabilizers introduced by TD3.
9. Derive the SAC actor objective from the Boltzmann policy-improvement target.

## Exercises

### 1. Exact gradient versus REINFORCE

For a two-action softmax bandit with known reward means:

1. derive $J(\theta)$ analytically;
2. derive its exact gradient;
3. estimate the gradient with REINFORCE;
4. compare estimator variance with and without a learned baseline.

### 2. GAE bias-variance study

On a small episodic MDP:

1. compute exact $v_\pi$ and $A_\pi$;
2. corrupt the critic by a controlled amount;
3. estimate advantages with $\lambda\in\{0,0.5,0.9,0.95,1\}$;
4. report bias, variance, and mean-squared error separately.

### 3. PPO diagnostic lab

Train PPO on a small continuous-control task and log after every optimization epoch:

- approximate KL;
- ratio median, p95, and p99;
- clip fraction;
- raw and normalized advantage percentiles;
- policy entropy and action standard deviation;
- critic prediction versus empirical return.

Repeat with different numbers of epochs per rollout batch. Explain any collapse in terms of estimator staleness rather than only final reward.

### 4. Rare-action counterexample

Construct a categorical policy in which:

- every sampled action ratio lies inside the clipping interval;
- one unsampled action changes probability by at least a factor of ten;
- the full KL is materially different from what the sampled ratios suggest.

### 5. TD3 versus SAC

On the same continuous-control environment and interaction budget:

1. match network sizes and replay settings;
2. compare TD3 and SAC across independent seeds;
3. plot critic disagreement, action spread, and return;
4. explain whether differences arise from entropy, target construction, or optimization stability.

## Primary readings

- Williams (1992), **Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning**.
- Sutton, McAllester, Singh, and Mansour (2000), **Policy Gradient Methods for Reinforcement Learning with Function Approximation**.
- Silver et al. (2014), **Deterministic Policy Gradient Algorithms**.
- Schulman et al. (2015), **Trust Region Policy Optimization**.
- Schulman et al. (2016), **High-Dimensional Continuous Control Using Generalized Advantage Estimation**.
- Schulman et al. (2017), **Proximal Policy Optimization Algorithms**.
- Lillicrap et al. (2015), **Continuous Control with Deep Reinforcement Learning**.
- Fujimoto, van Hoof, and Meger (2018), **Addressing Function Approximation Error in Actor-Critic Methods**.
- Haarnoja et al. (2018), **Soft Actor-Critic** and **Soft Actor-Critic Algorithms and Applications**.

---

*Next: Part V — Model-Based Reinforcement Learning.*
