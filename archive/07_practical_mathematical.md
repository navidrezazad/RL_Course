# Part VII: Practical & Mathematical Foundations

---

## Learning objectives

By the end of this chapter, you should be able to:

- use conditional expectation, variance, importance weights, entropy, KL, and contractions in RL derivations;
- state the support and stochastic-approximation assumptions that the formulas require;
- design a debugging protocol that separates implementation bugs from estimator noise; and
- plan evaluation around independent experimental units rather than raw timestep counts.

**How to use this chapter:** it is a just-in-time reference. Read the relevant section when the concept first appears in earlier chapters.

## 18. Mathematical Toolkit

### Probability & Expectation

**Plain English.** Expectation is a probability-weighted average. Conditional expectation asks for that average after revealing information. A value function is therefore not a mysterious new object—it is an expected future return after revealing the current state.

**Random variables and expectation:**

$$\mathbb{E}[X] = \sum_x x \, P(X=x) \quad \text{(discrete)}$$
$$\mathbb{E}[X] = \int x \, p(x) \, dx \quad \text{(continuous)}$$

**Linearity of expectation** (always holds, even for dependent variables):

$$\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$$

**Law of total expectation (tower property):**

$$\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X|Y]]$$

This is used constantly in RL — e.g., decomposing the return: $\mathbb{E}[G_t] = \mathbb{E}[\mathbb{E}[G_t | S_t]]$.

**Variance:**

$$\text{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

**Conditional expectation as an operator:**

$$\mathbb{E}[G_t | S_t = s] = v_\pi(s)$$

This is the core of value functions — value IS conditional expectation of return.

### Stochastic Gradient Descent & Optimization

**Gradient descent:** For a loss $L(\theta)$:

$$\theta_{t+1} = \theta_t - \alpha \nabla_\theta L(\theta_t)$$

**Stochastic gradient descent:** Replace exact gradient with a noisy estimate from a sample:

$$\theta_{t+1} = \theta_t - \alpha \hat{g}_t, \quad \text{ideally with} \quad \mathbb{E}[\hat{g}_t\mid\theta_t] = \nabla_\theta L(\theta_t).$$

In RL, bootstrapping, replay, stale policies, and nonstationary data can violate this ideal. The update may be biased even when the optimizer is implemented correctly.

**Convergence conditions (Robbins-Monro):**

$$\sum_{t=1}^\infty \alpha_t = \infty \quad \text{and} \quad \sum_{t=1}^\infty \alpha_t^2 < \infty$$

First condition: steps are large enough to reach anywhere. Second condition: steps shrink enough to converge.

Example: $\alpha_t = 1/t$ satisfies both. Constant $\alpha$ satisfies neither (but works well in practice for non-stationary problems like RL).

**Adam optimizer (Kingma & Ba):**

Adaptive learning rates with momentum:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\hat{m}_t = m_t / (1 - \beta_1^t), \quad \hat{v}_t = v_t / (1 - \beta_2^t)$$
$$\theta_{t+1} = \theta_t - \alpha \, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$$

Standard in deep RL. The adaptive scaling handles the wildly varying gradient magnitudes across different parts of the network.

![SGD vs full-batch gradient descent: the exact-gradient path descends smoothly, while the noisy SGD estimate zig-zags around it but still converges toward the minimum.](figures/07_sgd_convergence.png)

### Importance Sampling

**Plain English.** Importance sampling corrects a biased sample by upweighting examples that the target distribution considers more likely and downweighting examples it considers less likely. It cannot recover an event the sampling distribution never produces.

Estimate expectations under distribution $p$ using samples from distribution $q$:

$$\mathbb{E}_p[f(X)] = \mathbb{E}_q\left[\frac{p(X)}{q(X)} f(X)\right]$$

This identity requires $q(x)>0$ wherever $p(x)f(x)\neq0$ and suitable integrability.

The ratio $w(x) = p(x)/q(x)$ is the **importance weight**.

**Unbiased** but variance depends on the mismatch between $p$ and $q$:

$$\text{Var}_q[w(X) f(X)] = \mathbb{E}_q[w(X)^2 f(X)^2] - (\mathbb{E}_p[f(X)])^2$$

When $p$ and $q$ are very different, weights can be extreme → high variance.

![Importance sampling: when proposal $q$ overlaps target $p$ the weights $w=p/q$ stay near 1, but when they are mismatched the weights explode in $p$'s tail, causing high variance.](figures/07_importance_sampling.png)

**In RL:** Used for off-policy learning — learning about target policy π from data collected under behavior policy $b$:

$$\rho_t = \frac{\pi(A_t|S_t)}{b(A_t|S_t)}$$

For multi-step returns, the product of ratios can explode:

$$\rho_{t:t+n} = \prod_{k=t}^{t+n} \frac{\pi(A_k|S_k)}{b(A_k|S_k)}$$

**Truncated importance sampling** in methods such as V-trace clips ratios to control variance at the cost of bias. PPO also clips a probability ratio, but inside a policy surrogate; it is not an ordinary importance-sampling estimator of return.

### KL Divergence & Entropy

**Plain English.** Entropy measures how spread out one distribution is. KL measures how surprising samples from one distribution would look under another. KL is directional, so always ask which distribution supplies the expectation.

**Entropy** — uncertainty / randomness of a distribution:

$$\mathcal{H}(\pi) = -\sum_a \pi(a) \ln \pi(a) = \mathbb{E}_\pi[-\ln \pi(A)]$$

- Maximum entropy: uniform distribution
- Zero entropy: deterministic (one action has probability 1)
- Used as exploration bonus (SAC) or regularizer (PPO entropy term)

![Entropy measures uncertainty: it is maximal for a uniform distribution (most random) and falls to zero as the distribution becomes peaked/deterministic — the Bernoulli case peaks at $p=0.5$.](figures/07_entropy.png)

**KL divergence** — "distance" between distributions (asymmetric):

$$D_{KL}(p \| q) = \sum_x p(x) \ln \frac{p(x)}{q(x)} = \mathbb{E}_p\left[\ln \frac{p(X)}{q(X)}\right]$$

Properties:
- $D_{KL}(p \| q) \geq 0$ (Gibbs' inequality)
- $D_{KL}(p \| q) = 0$ iff $p = q$
- NOT symmetric: $D_{KL}(p\|q) \neq D_{KL}(q\|p)$ in general
- NOT a metric (doesn't satisfy triangle inequality)

**In RL:**
- TRPO: approximately constrains an average $D_{KL}(\pi_{old}\|\pi_{new})$; PPO clips a sampled-action surrogate and often only monitors KL
- SAC: maximum entropy = minimize $D_{KL}(\pi \| \text{uniform})$
- RLHF: penalize $D_{KL}(\pi_\theta \| \pi_{ref})$
- DPO: the implicit reward IS a function of the KL

**Forward vs. reverse KL:**
- $D_{KL}(p\|q)$ (forward): $q$ must cover all of $p$'s support → mean-seeking
- $D_{KL}(q\|p)$ (reverse): $q$ can ignore parts of $p$ → mode-seeking

TRPO uses $D_{KL}(\pi_{old}\|\pi_{new})$ — prevents the new policy from collapsing modes of the old policy.

![Forward vs. reverse KL when fitting a single Gaussian $q$ to a bimodal target $p$: forward KL $D_{KL}(p\|q)$ is mass-covering and spreads $q$ across both modes, while reverse KL $D_{KL}(q\|p)$ is mode-seeking and collapses $q$ onto one mode.](figures/07_forward_vs_reverse_kl.png)

### Contraction Mappings & Fixed-Point Theorems

**Definition:** An operator $T$ is a contraction with modulus $\gamma < 1$ if:

$$\|Tx - Ty\| \leq \gamma \|x - y\| \quad \forall x, y$$

**Banach Fixed-Point Theorem:** Every contraction on a complete metric space has exactly one fixed point, and iterating $T$ from any starting point converges to it:

$$x^* = Tx^*, \quad \|T^n x_0 - x^*\| \leq \gamma^n \|x_0 - x^*\|$$

Convergence is geometric with rate $\gamma$.

![Contraction mapping (Banach fixed point): the error $\|v_k - v^*\|$ decays geometrically as $\gamma^k$ (left), and the cobweb plot shows repeated applications of a contraction operator spiralling into the unique fixed point $v^*$ (right).](figures/07_contraction_mapping.png)

**In RL — the Bellman operators:**

The Bellman expectation operator $T^\pi$:

$$(T^\pi v)(s) = \sum_a \pi(a|s)[r(s,a) + \gamma \sum_{s'} P(s'|s,a) v(s')]$$

Is a contraction in $\|\cdot\|_\infty$ with modulus $\gamma$:

$$\|T^\pi v_1 - T^\pi v_2\|_\infty \leq \gamma \|v_1 - v_2\|_\infty$$

Proof:
$$|(T^\pi v_1)(s) - (T^\pi v_2)(s)| = \gamma \left| \sum_a \pi(a|s) \sum_{s'} P(s'|s,a)(v_1(s') - v_2(s')) \right|$$
$$\leq \gamma \sum_a \pi(a|s) \sum_{s'} P(s'|s,a) |v_1(s') - v_2(s')| \leq \gamma \|v_1 - v_2\|_\infty$$

Therefore $v_\pi$ is the unique fixed point of $T^\pi$, and policy evaluation converges.

Similarly, $T^*$ (Bellman optimality operator) is a contraction → value iteration converges to $v_*$.

**This is why $\gamma<1$ is central to the discounted sup-norm contraction proof.** With $\gamma=1$, this operator is non-expansive rather than contractive, so the same uniqueness and convergence argument is unavailable. Average-reward and other continuing formulations use different assumptions and tools.

---

## 19. Implementation & Debugging

### Common RL Pitfalls

**Reward shaping gone wrong:**
- Dense rewards can create local optima (agent farms easy rewards instead of solving the task)
- Reward hacking: agent finds unintended ways to maximize reward
- Sign errors: accidentally rewarding bad behavior

**Hyperparameter sensitivity:**
RL is notoriously sensitive to hyperparameters. Small changes in learning rate, batch size, or network architecture can swing performance from optimal to catastrophic.

Critical hyperparameters by algorithm:
- **PPO:** clip ratio (ε), GAE λ, number of epochs per batch, minibatch size, entropy coefficient
- **SAC:** temperature α (or target entropy), critic learning rate
- **DQN:** replay buffer size, target update frequency, exploration schedule

**Non-stationarity:**
The data distribution changes as the policy improves. Techniques that work in supervised learning (small learning rates, large batches) may be suboptimal because the problem IS non-stationary.

### Reproducibility Challenges

RL results are notoriously hard to reproduce:
- High variance across random seeds
- Implementation details matter enormously (code-level optimizations, initialization, normalization)
- Hyperparameter tuning on test environments is common but not always reported

**Best practices:**
- Choose the number of independent training seeds using expected variance, desired precision, and available power; report the resulting uncertainty rather than treating five as a universal magic number
- Use standardized implementations (CleanRL, Stable-Baselines3)
- Log everything: hyperparameters, code version, hardware
- Open-source your code

### Key Libraries

| Library | Description | Best for |
|---------|-------------|----------|
| Gymnasium (OpenAI Gym) | Standard environment interface | Environments |
| Stable-Baselines3 | Production-quality implementations | Using standard algorithms |
| CleanRL | Single-file implementations | Understanding algorithms |
| RLlib (Ray) | Distributed, scalable RL | Large-scale training |
| Tianshou | Modular, PyTorch-based | Research |
| JAX-based (PureJaxRL, Brax) | Hardware-accelerated | Speed, massive parallelism |

### Debugging RL: What to Look At

![RL debugging diagnostics: (a) a healthy reward curve rises and plateaus while an unhealthy one collapses, (b) a healthy critic's predicted values track actual returns whereas an overestimating one drifts off the diagonal, and (c) policy entropy should decay gradually rather than collapse too fast.](figures/07_debugging_curves.png)

**Reward curves** — but be careful:
- Smooth with large windows (RL is noisy)
- Compare to random and "ceiling" baselines
- Plot episode length too (sometimes more informative than reward)

**Value function diagnostics:**
- Plot predicted value vs. actual return — should correlate
- Explained variance: $1 - \text{Var}(V_{pred} - G_{actual}) / \text{Var}(G_{actual})$
- If value estimates are much higher than actual returns → overestimation problem

**Policy diagnostics:**
- Entropy over time: should decrease but not collapse to zero too fast
- Action distribution: is it exploring enough? Too much?
- KL between successive policies: sudden jumps indicate instability

**Gradient diagnostics:**
- Gradient norms: should be stable, not exploding or vanishing
- If training goes flat, check if gradients are zero (dead network)

### Sanity Checks Before Scaling Up

1. **Does your code solve trivial problems?** CartPole, simple gridworld. If not, you have a bug.
2. **Do supervised sub-losses behave as expected?** A critic or reconstruction loss should fit a frozen diagnostic batch; an actor surrogate need not decrease monotonically.
3. **Can a supervised component overfit one batch?** If a value or model loss cannot fit a tiny frozen batch, inspect architecture, targets, masking, and gradient flow. This test does not imply that a PPO objective should go to zero.
4. **Does adding capacity help?** If bigger network doesn't help, the algorithm or reward is the issue, not representation.
5. **Does the value function track returns?** If not, critic is broken.

### Compute Considerations & Scaling

**Wall-clock bottlenecks:**
- Environment simulation (often CPU-bound)
- Policy inference during data collection
- Gradient computation
- Replay buffer operations (for off-policy methods)

**Parallelization strategies:**
- Vectorized environments (multiple envs in parallel on CPU/GPU)
- Distributed workers (A3C/IMPALA style)
- Batched GPU inference
- JAX compilation of large training-loop regions; the speedup is workload- and hardware-dependent and should be measured

**Practical scaling rules of thumb:**
- PPO: more independent environments can improve diversity, but batch size also changes the update/data ratio, optimizer dynamics, and staleness
- SAC: scales with replay ratio (more gradient steps per environment step)
- Model-based: scales with imagination (more model rollouts per real step)

**Memory considerations:**
- Replay buffers: 1M transitions × state size can be gigabytes
- On-policy methods (PPO): memory-efficient but sample-inefficient
- Image observations: frame stacking + replay buffer = large RAM requirements

---

## Knowledge check and exercises

1. Construct a two-point example in which importance sampling is undefined because support is missing.
2. Explain forward versus reverse KL by fitting one Gaussian to a bimodal target.
3. List the independent experimental units in a multi-task, multi-seed RL benchmark.
4. **Implementation:** add terminal/truncation tests, gradient-norm logging, ratio percentiles, value-versus-return calibration, and seed-level confidence intervals to one earlier lab.

**Primary readings:** Robbins and Monro (1951); Owen, *Monte Carlo Theory, Methods and Examples*, importance sampling chapters; Henderson et al. (2018), “Deep Reinforcement Learning that Matters”; Agarwal et al. (2021), “The Statistical Precipice.”

---

*Next: Part VIII — Reinforcement Learning in Large Language Models*
