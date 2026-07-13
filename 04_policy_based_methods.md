# Part IV: Policy-Based Methods

---

## Learning objectives

By the end of this chapter, you should be able to:

- derive the score-function policy gradient under a stated objective;
- distinguish a variance-reducing baseline from a bootstrapped critic;
- explain what TRPO constrains and what PPO clipping does—and does not—guarantee; and
- compare stochastic and deterministic actor-critic methods for continuous control.

**Prerequisites:** Parts I–III, multivariable calculus, and probability densities.

## 9. Policy Gradient Methods

The policy-optimization landscape branches from a single idea — optimize the policy directly — into a family of algorithms tailored to discrete vs. continuous actions and on- vs. off-policy learning.

![Family tree of policy optimization methods, from REINFORCE through Actor-Critic to the PPO, TD3, and SAC branches.](figures/04_algorithm_family_tree.png)

### Plain English

Instead of learning a value function and deriving a policy from it (indirect), why not optimize the policy **directly**? Parameterize the policy as $\pi(a|s; \boldsymbol{\theta})$ and adjust θ to maximize expected return.

Why go direct?
- **Continuous actions:** A value-based method needs $\arg\max_a Q(s,a)$ which requires solving an optimization problem at every step for continuous action spaces. A policy network just outputs the action directly.
- **Stochastic policies:** Sometimes the optimal policy IS stochastic (rock-paper-scissors, partially observable environments). Value-based methods produce deterministic policies.
- **Smoother optimization:** Small changes in θ produce small changes in policy behavior. With value-based methods, a tiny change in Q can flip the argmax completely.

![Value-based methods learn Q and take a discrete argmax, while policy-based methods output an action distribution directly — handling continuous actions naturally.](figures/04_value_vs_policy.png)

### Policy Parameterization

**Discrete actions — Softmax policy:**

$$\pi(a|s; \boldsymbol{\theta}) = \frac{e^{h(s,a; \boldsymbol{\theta})}}{\sum_{a'} e^{h(s,a'; \boldsymbol{\theta})}}$$

where $h(s,a;\boldsymbol{\theta})$ is a preference function (e.g., linear: $\boldsymbol{\theta}^\top \mathbf{x}(s,a)$, or a neural net).

**Continuous actions — Gaussian policy:**

$$\pi(a|s;\boldsymbol\theta)=\frac{1}{\sigma_\theta(s)\sqrt{2\pi}}\exp\left[-\frac{(a-\mu_\theta(s))^2}{2\sigma_\theta(s)^2}\right].$$

The network outputs $\mu_\theta(s)$ and usually $\log\sigma_\theta(s)$ for numerical stability. For vector actions, a common choice is a diagonal multivariate Gaussian. Bounded-control implementations often sample an unconstrained Gaussian variable and pass it through $\tanh$; likelihoods must then include the change-of-variables correction.

![A Gaussian policy: the network maps each state to a mean and standard deviation, defining a bell curve over the continuous action axis — narrow when confident, wide when uncertain.](figures/04_gaussian_policy.png)

### The Objective

Let $S_0\sim\rho_0$. For the discounted episodic objective,

$$J(\boldsymbol{\theta}) = \mathbb{E}_{\tau \sim \pi_\theta,\,S_0\sim\rho_0}\left[ \sum_{t=0}^{T-1} \gamma^t R_{t+1} \right].$$

where $\tau = (S_0, A_0, R_1, S_1, A_1, \ldots)$ is a trajectory.

Define the unnormalized discounted occupancy

$$d_{\pi,\rho_0}^{\gamma}(s)=\sum_{t=0}^{\infty}\gamma^t\Pr_\pi(S_t=s,\,t<T\mid S_0\sim\rho_0).$$

The event $t<T$ stops occupancy at a terminal state; for continuing tasks take $T=\infty$.

Average-reward continuing tasks use a different objective and stationary distribution; the two conventions should not be mixed silently.

### The Policy Gradient Theorem

The fundamental result that makes policy optimization tractable:

$$\boxed{\nabla_\theta J(\boldsymbol{\theta})=\sum_s d_{\pi,\rho_0}^{\gamma}(s)\sum_a\pi_\theta(a\mid s)q_\pi(s,a)\nabla_\theta\log\pi_\theta(a\mid s)}.$$

**Why is this remarkable?** The occupancy depends on $\theta$ through every preceding action, yet the final estimator does not require an explicit derivative of the occupancy. Sampling trajectories supplies the correct weighting.

**Proof:**

Starting from $J(\theta)=\mathbb E_{S_0\sim\rho_0}[v_\pi(S_0)]$:

$$\nabla_\theta v_\pi(s) = \nabla_\theta \left[ \sum_a \pi(a|s;\boldsymbol{\theta}) q_\pi(s,a) \right]$$

$$= \sum_a \left[ \nabla_\theta \pi(a|s;\boldsymbol{\theta}) \cdot q_\pi(s,a) + \pi(a|s;\boldsymbol{\theta}) \cdot \nabla_\theta q_\pi(s,a) \right]$$

Expanding $q_\pi(s,a) = r(s,a) + \gamma \sum_{s'} P(s'|s,a) v_\pi(s')$ and recursing:

$$\nabla_\theta v_\pi(s) = \sum_a \nabla_\theta \pi(a|s;\boldsymbol{\theta}) q_\pi(s,a) + \gamma \sum_a \pi(a|s;\boldsymbol{\theta}) \sum_{s'} P(s'|s,a) \nabla_\theta v_\pi(s')$$

Unrolling the recursion from the initial-state distribution gives:

$$\nabla_\theta J = \sum_s d_{\pi,\rho_0}^{\gamma}(s) \sum_a \nabla_\theta \pi(a|s;\boldsymbol{\theta}) \, q_\pi(s,a).$$

Using the log-derivative trick: $\nabla_\theta \pi = \pi \cdot \nabla_\theta \ln \pi$:

$$= \sum_s d_{\pi,\rho_0}^{\gamma}(s) \sum_a \pi(a|s;\boldsymbol{\theta}) \, q_\pi(s,a) \, \nabla_\theta \ln \pi(a|s;\boldsymbol{\theta}).$$

This is the stated theorem. Equivalently, one may write an expectation over time with the matching $\gamma^t$ weighting. $\blacksquare$

### REINFORCE Algorithm

The simplest policy gradient method. Use the actual return $G_t$ as an unbiased estimate of $q_\pi(S_t, A_t)$:

For the discounted start-state objective used above,

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \alpha \,\gamma^t G_t \, \nabla_\theta \ln \pi(A_t | S_t; \boldsymbol{\theta}_t).$$

Some presentations omit $\gamma^t$ because they optimize a different time-weighted objective. Either convention is valid when stated consistently.

```
For each episode:
    Generate trajectory τ = (s₀, a₀, r₁, s₁, ..., sT)
    For t = 0, 1, ..., T-1:
        Compute Gₜ = Σ γᵏ rₜ₊ₖ₊₁
        θ ← θ + α γᵗ Gₜ ∇ ln π(aₜ|sₜ; θ)
```

**Problem:** Very high variance. $G_t$ depends on all future randomness (stochastic policy + stochastic transitions). This makes learning slow and unstable.

### Variance Reduction: Baselines

Key insight: we can subtract any function $b(s)$ that doesn't depend on the action without introducing bias:

$$\nabla_\theta J = \mathbb{E}_\pi \left[ (q_\pi(S_t, A_t) - b(S_t)) \nabla_\theta \ln \pi(A_t|S_t;\boldsymbol{\theta}) \right]$$

**Proof of unbiasedness:**

$$\sum_s d_{\pi,\rho_0}^{\gamma}(s)b(s)\sum_a\pi(a\mid s)\nabla_\theta\log\pi(a\mid s)=\sum_s d_{\pi,\rho_0}^{\gamma}(s)b(s)\nabla_\theta\underbrace{\sum_a\pi(a\mid s)}_{=1}=0.$$

The optimal baseline (minimizing variance) is approximately:

$$b^*(s) \approx \mathbb{E}[G_t^2 \cdot \|\nabla \ln \pi\|^2 | S_t = s] / \mathbb{E}[\|\nabla \ln \pi\|^2 | S_t = s]$$

In practice, using $b(s) = V(s) \approx v_\pi(s)$ works very well and gives us the **advantage**:

$$A_\pi(s,a) = q_\pi(s,a) - v_\pi(s)$$

Intuition: the advantage says "how much better is this action compared to what I usually do from this state?" Positive advantage = better than average, negative = worse.

### Actor-Critic Methods

Maintain two networks:
- **Actor** $\pi(a|s; \boldsymbol{\theta})$: the policy
- **Critic** $\hat{v}(s; \mathbf{w})$: approximates $v_\pi$ (serves as baseline and bootstrap)

![Actor-Critic architecture: the actor picks actions and the critic estimates state value; their shared TD error δ updates both networks within the environment interaction loop.](figures/04_actor_critic.png)

Update:

$$\delta_t = R_{t+1} + \gamma(1-d_{t+1})\hat{v}(S_{t+1}; \mathbf{w}) - \hat{v}(S_t; \mathbf{w})$$
$$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha_w \, \delta_t \, \nabla_w \hat{v}(S_t; \mathbf{w})$$
$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \alpha_\theta \, \delta_t \, \nabla_\theta \ln \pi(A_t|S_t; \boldsymbol{\theta})$$

If the critic is exact, the conditional expectation of the TD error is the advantage:

$$\mathbb{E}[\delta_t\mid S_t=s,A_t=a]=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_\pi(s')-v_\pi(s)=A_\pi(s,a).$$

With an approximate critic, $\delta_t$ is generally biased as an advantage estimator. This is the price paid for lower variance and online bootstrapping.

Benefits over REINFORCE:
- Lower variance (single-step TD error vs. full return)
- Online (updates every step, not only at episode end)
- Works for continuing tasks

---

## 10. Advanced Policy Optimization

### Generalized Advantage Estimation (GAE)

GAE (Schulman, 2016) provides a smooth interpolation between bias and variance for advantage estimates, analogous to TD(λ) for value estimation.

Define the k-step advantage estimate:

$$\hat{A}_t^{(1)} = \delta_t = R_{t+1} + \gamma(1-d_{t+1})V(S_{t+1}) - V(S_t)$$
$$\hat{A}_t^{(2)} = \delta_t + \gamma \delta_{t+1}$$
$$\hat{A}_t^{(k)} = \sum_{l=0}^{k-1} \gamma^l \delta_{t+l}$$

GAE averages these with exponential weights:

$$\boxed{\hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}}$$

- $\lambda = 0$: $\hat{A}_t = \delta_t$ (low variance, high bias — only one-step)
- $\lambda = 1$: on a complete, correctly terminated episode, $\hat{A}_t = G_t - V(S_t)$ (higher variance and no bootstrap bias; truncation can reintroduce bias)
- $\lambda \approx 0.95$: good practical tradeoff

![GAE bias-variance tradeoff: λ controls the geometric decay of weights on future TD errors, smoothly interpolating between low-variance TD (λ=0) and unbiased Monte Carlo (λ=1).](figures/04_gae_lambda.png)

### Trust Region Policy Optimization (TRPO)

**Problem with vanilla policy gradients:** Too-large updates can destroy the policy. Performance collapses and is hard to recover from.

**Idea:** Constrain each update to keep the new policy "close" to the old one, measured by KL divergence.

Maximize the surrogate objective:

$$L(\boldsymbol{\theta}) = \mathbb{E}_t \left[ \frac{\pi(A_t|S_t; \boldsymbol{\theta})}{\pi(A_t|S_t; \boldsymbol{\theta}_{old})} \hat{A}_t \right]$$

Subject to:

$$\mathbb{E}_t \left[ D_{KL}\left( \pi(\cdot|S_t; \boldsymbol{\theta}_{old}) \| \pi(\cdot|S_t; \boldsymbol{\theta}) \right) \right] \leq \delta$$

**Theoretical motivation:** TRPO begins from a policy-improvement bound involving the exact advantage and a worst-case statewise divergence. The practical method replaces inaccessible quantities with sampled advantages, an average-KL approximation, conjugate gradient, and line search. The implementation therefore inherits motivation—not an unconditional monotonic-improvement guarantee.

$$J(\pi_{new}) \geq L_{\pi_{old}}(\pi_{new}) - \frac{4 \epsilon \gamma}{(1-\gamma)^2} \max_s D_{KL}(\pi_{old} \| \pi_{new})$$

where $\epsilon = \max_{s,a} |A_{\pi_{old}}(s,a)|$.

**Implementation:** Uses conjugate gradient + line search to approximately solve the constrained optimization. The constraint defines a "trust region" in policy space.

Natural gradient direction: $\mathbf{F}^{-1} \nabla_\theta J$ where $\mathbf{F}$ is the Fisher information matrix. TRPO approximates this without explicitly forming $\mathbf{F}$.

### Proximal Policy Optimization (PPO)

PPO (Schulman, 2017) achieves similar performance to TRPO with much simpler implementation.

Let $r_t(\boldsymbol{\theta}) = \frac{\pi(A_t|S_t; \boldsymbol{\theta})}{\pi(A_t|S_t; \boldsymbol{\theta}_{old})}$ (probability ratio).

**PPO-Clip objective:**

$$\boxed{L^{CLIP}(\boldsymbol{\theta}) = \mathbb{E}_t \left[ \min\left( r_t(\boldsymbol{\theta}) \hat{A}_t, \; \text{clip}(r_t(\boldsymbol{\theta}), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]}$$

Typical $\epsilon = 0.2$.

![PPO clipped surrogate: for a positive estimated advantage the sampled objective becomes flat above $1+\epsilon$, and for a negative estimated advantage it becomes flat below $1-\epsilon$. This removes local incentive beyond the threshold; it does not constrain the global KL or all action probabilities.](figures/04_ppo_clip.png)

How it works:
- If $\hat{A}_t > 0$ (good action): we want to increase $r_t$, but clip prevents it from going above $1+\epsilon$
- If $\hat{A}_t < 0$ (bad action): we want to decrease $r_t$, but clip prevents it from going below $1-\epsilon$

This reduces the incentive to change the probability of sampled actions beyond the clipping range. It does **not** prevent a large global policy change: unsampled actions, shared network parameters, repeated epochs, and state-distribution shift can still produce a large KL. Monitor KL and ratio tails explicitly.

**PPO-Penalty (alternative):**

$$L^{KPEN}(\boldsymbol{\theta}) = \mathbb{E}_t \left[ r_t(\boldsymbol{\theta}) \hat{A}_t - \beta \, D_{KL}(\pi_{old} \| \pi_\theta) \right]$$

Adaptively adjust β: increase if KL too large, decrease if too small.

**Practical PPO implementation:**

Combined loss:

$$L = L^{CLIP} - c_1 L^{VF} + c_2 S[\pi_\theta]$$

- $L^{VF} = (V_\theta(s) - V_{target})^2$: value function loss
- $S[\pi_\theta] = -\sum_a \pi(a|s) \ln \pi(a|s)$: entropy bonus (encourages exploration)
- Typical: $c_1 = 0.5$, $c_2 = 0.01$

PPO became a widely used baseline in robotics, games, and early RLHF systems because it is comparatively simple and performs well across many settings. Its popularity is an empirical fact, not a guarantee that it is best for a new task.

### Natural Policy Gradients

Standard gradient descent ignores the geometry of the parameter space. A small change in θ might cause a huge change in policy behavior (or vice versa).

The **natural gradient** accounts for the information geometry of the policy distribution:

$$\tilde{\nabla}_\theta J = \mathbf{F}^{-1} \nabla_\theta J$$

where $\mathbf{F}$ is the Fisher Information Matrix:

$$F_{ij} = \mathbb{E}_\pi\left[ \frac{\partial \ln \pi(a|s;\boldsymbol{\theta})}{\partial \theta_i} \frac{\partial \ln \pi(a|s;\boldsymbol{\theta})}{\partial \theta_j} \right]$$

The Fisher matrix defines a Riemannian metric on the space of policies. The natural gradient is the steepest ascent direction in this curved space — it answers "what direction in θ-space changes the *distribution* most efficiently?"

Connection to TRPO: the trust region constraint $D_{KL} \leq \delta$ is locally equivalent to a natural gradient step with appropriate step size.

### Deterministic Policy Gradient (DPG) / DDPG

For continuous actions, we can use a **deterministic** policy $\mu(s; \boldsymbol{\theta})$ (outputs one action, not a distribution).

**Deterministic Policy Gradient Theorem (Silver et al., 2014):**

$$\nabla_\theta J = \mathbb{E}_{s \sim d_\mu} \left[ \nabla_\theta \mu(s; \boldsymbol{\theta}) \, \nabla_a Q(s, a; \mathbf{w})\big|_{a=\mu(s)} \right]$$

No integral over actions — just the chain rule through the Q-network. Much lower variance than stochastic policy gradients in high-dimensional action spaces.

**DDPG (Deep Deterministic Policy Gradient):**
- Actor: deterministic policy $\mu(s; \boldsymbol{\theta})$
- Critic: Q-function $Q(s, a; \mathbf{w})$
- Uses experience replay and target networks (like DQN)
- Exploration: add noise to actions (Ornstein-Uhlenbeck process or Gaussian)

Actor loss: $-\mathbb{E}[Q(s, \mu(s; \boldsymbol{\theta}); \mathbf{w})]$ (maximize Q by adjusting μ)

Critic loss: $\mathbb{E}[(Q(s,a;\mathbf{w}) - (r + \gamma(1-d) Q(s', \mu(s';\boldsymbol{\theta}^-); \mathbf{w}^-)))^2]$

### Twin Delayed DDPG (TD3)

Three tricks to address DDPG's overestimation and instability:

1. **Twin critics:** Maintain two Q-networks, use the minimum for targets:
$$y = r + \gamma(1-d) \min_{i=1,2} Q(s', \mu(s'; \boldsymbol{\theta}^-); \mathbf{w}_i^-)$$

2. **Delayed policy updates:** Update actor less frequently than critics (every $d$ steps). Gives critics time to converge before the actor chases a moving target.

3. **Target policy smoothing:** Add noise to target actions:
$$a' = \mu(s'; \boldsymbol{\theta}^-) + \text{clip}(\epsilon, -c, c), \quad \epsilon \sim \mathcal{N}(0, \sigma)$$
This regularizes the value estimate by smoothing over similar actions.

### Soft Actor-Critic (SAC)

SAC adds an entropy term to the objective — the agent maximizes reward AND policy entropy:

$$J(\pi) = \sum_t \mathbb{E}\left[ r(S_t, A_t) + \alpha \mathcal{H}(\pi(\cdot | S_t)) \right]$$

where $\alpha$ is the temperature. For discrete actions, $\mathcal H(\pi)=-\sum_a\pi(a|s)\log\pi(a|s)$; for continuous actions SAC uses differential entropy, $-\mathbb E_{a\sim\pi}[\log\pi(a|s)]$.

**Soft Bellman equation:**

$$Q^*(s,a) = r(s,a) + \gamma \mathbb{E}_{s'}\left[ V^*(s') \right]$$
$$V^*(s) = \mathbb{E}_{a \sim \pi^*}\left[ Q^*(s,a) - \alpha \ln \pi^*(a|s) \right]$$

**Optimal policy (soft, for an unrestricted policy class and a normalizable density):**

$$\pi^*(a|s) = \frac{\exp(Q^*(s,a) / \alpha)}{Z(s)}$$

The policy is Boltzmann-rational: higher-Q actions are more probable, but the agent still maintains randomness proportional to α.

**Why entropy maximization?**
- Explores more thoroughly (avoids premature convergence)
- More robust (doesn't commit to a single narrow strategy)
- Learns multiple ways to solve the task
- Better transfer and adaptation

**Automatic temperature tuning:** α is adjusted to maintain a target entropy $\bar{\mathcal{H}}$:

$$\alpha^* = \arg\min_\alpha \mathbb{E}_{a \sim \pi^*}[-\alpha \ln \pi^*(a|s) - \alpha \bar{\mathcal{H}}]$$

SAC is a strong and widely used off-policy baseline for continuous control. Its sample efficiency and stability still depend on implementation, task, reward scale, and hyperparameter choices.

---

## Knowledge check and exercises

1. Derive the score-function identity $\nabla_\theta\pi=\pi\nabla_\theta\log\pi$.
2. Explain why a state-only baseline preserves the expected gradient but a bootstrapped critic can bias it.
3. Construct a two-action example in which every sampled PPO ratio is clipped but the policy KL is still large elsewhere.
4. **Implementation:** train PPO on a small continuous-control task and log raw advantages, ratio percentiles, clip fraction, entropy, and KL after every epoch.

**Primary readings:** Williams (1992), “REINFORCE”; Sutton et al. (2000), “Policy Gradient Methods”; Schulman et al. (2015, 2016, 2017), TRPO, GAE, and PPO; Haarnoja et al. (2018), SAC.

---

*Next: Part V — Model-Based RL (learning the environment itself)*
