# Part IX: Statistical Corner Cases in RL

---

## Learning objectives

By the end of this chapter, you should be able to diagnose an RL result in terms of bias, variance, dependence, support, nonstationarity, proxy error, and evaluation uncertainty; distinguish a state-only baseline from a bootstrapped target; and choose diagnostics that could falsify a proposed explanation.

**Prerequisites:** Parts II, IV, and the probability/importance-sampling material in Part VII.

## Overview

Most RL algorithms are easy to write down and hard to trust.

The earlier chapters introduced the main tools: value functions, TD learning, function approximation, policy gradients, actor-critic methods, GAE, TRPO, PPO, entropy bonuses, KL penalties, offline RL, and RLHF. This chapter asks a different question:

**What goes wrong statistically when the equations are correct?**

RL data is not iid. Samples are correlated across time. The data distribution changes as the policy changes. Bootstrapped targets use predictions as labels. Off-policy corrections multiply probability ratios across long horizons. Evaluation itself is noisy. A single lucky seed can look like a breakthrough. A reward proxy can improve while the real objective gets worse.

This chapter is about those corner cases.

---

## 30. Why RL Statistics Are Hard

### Plain English

In supervised learning, the usual idealized setup is:

1. Sample $(x_i, y_i)$ independently from a fixed data distribution
2. Fit a model $f_\theta(x_i)$ to $y_i$
3. Evaluate on held-out iid data

RL breaks almost every part of that story.

In RL:

1. The current policy samples trajectories
2. The sampled trajectories determine the update
3. The update changes the policy
4. The changed policy changes which states are visited
5. The critic changes the training targets
6. The next batch comes from a different distribution

So an RL learner is not just fitting a model. It is changing the data-generating process that produces its future data.

### The Policy Gradient Estimator Is a Random Object

A typical policy-gradient update uses an estimator like:

$$\hat{g} = \frac{1}{N}\sum_{i=1}^N \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(A_t^{(i)} \mid S_t^{(i)}) \, \hat{A}_t^{(i)}$$

This estimator is random because of:

- Random initial states
- Stochastic actions
- Stochastic transitions
- Stochastic rewards
- Finite trajectory count
- Bootstrapped critic errors
- Minibatch sampling
- Optimizer noise
- Random initialization
- Environment seed

A learner often says:

> PPO is unstable on this environment.

A more statistical statement is often:

> The gradient estimator has high variance, the critic is biased, the policy distribution is drifting, and the evaluation confidence interval is wider than the claimed improvement.

### Sources of Statistical Error

| Source | Where it enters | Typical symptom |
|--------|-----------------|-----------------|
| Finite-sample noise | Few trajectories or rare events | Reward curve jumps around |
| Temporal correlation | Consecutive states are similar | Batch looks larger than it really is |
| Bootstrapping bias | TD target uses learned value | Critic confidently wrong |
| Off-policy mismatch | Data from old or different policy | Importance weights explode |
| Function approximation | Generalization outside data | Q-values hallucinate |
| Nonstationarity | Policy and target keep changing | Loss improves while return collapses |
| Seed sensitivity | Different initialization/exploration | One seed succeeds, others fail |
| Reward misspecification | Proxy differs from true goal | Agent exploits loopholes |
| Evaluation noise | Few eval episodes/seeds | False algorithmic conclusions |

### Central Mental Model

RL algorithms are not just optimization algorithms.

They are **statistical estimators inside a feedback loop**.

| Question | Statistical name | RL example |
|----------|------------------|------------|
| Is the estimator pointing in the right direction? | Bias | Bootstrapped advantage bias |
| How noisy is the direction? | Variance | REINFORCE return variance |
| How much independent data do we really have? | Effective sample size | Correlated rollout timesteps |
| Are we evaluating the policy we trained? | Distribution shift | Stale PPO batches, replay buffers |
| Did we optimize the right objective? | Proxy error | Reward hacking, Goodhart effects |

![RL statistical feedback loop: the policy generates correlated rollout data, an estimator turns it into a noisy or biased learning signal, and the update changes the policy—and therefore the next data distribution. Dependence, staleness, estimator error, and proxy error enter at different points; held-out evaluation measures the full loop.](figures/09_statistical_feedback_loop.png)

---

## 31. Finite Samples, Correlation, and Stale Data

### Plain English

A PPO run might collect:

$$64 \text{ environments} \times 2048 \text{ steps} = 131{,}072 \text{ transitions}$$

That sounds like a huge batch.

But those transitions are not independent. Consecutive states in the same episode are correlated. Environments may share simulator dynamics, reset distributions, or curricula. If rewards are sparse, most timesteps contain little information about the final outcome.

The true amount of information may be much smaller than the raw transition count.

### Effective Sample Size

For iid samples $X_1, \ldots, X_n$ with variance $\sigma^2$:

$$\text{Var}(\bar{X}) = \frac{\sigma^2}{n}$$

For a scalar, stationary sequence with a well-defined integrated autocorrelation time:

$$\text{Var}(\bar{X}) \approx \frac{\sigma^2}{n}\left(1 + 2\sum_{k=1}^{\infty} \rho_k\right)$$

where $\rho_k$ is the autocorrelation at lag $k$.

Define the approximate effective sample size:

$$n_{\text{eff}} = \frac{n}{1 + 2\sum_{k=1}^{\infty} \rho_k}$$

If samples are positively correlated, then $n_{\text{eff}}\ll n$. In practice the infinite sum must be truncated or modeled, and the estimate can be unstable; this is a diagnostic approximation, not an exact sample count for an arbitrary RL batch.

### Numerical Sanity Check

Suppose a rollout batch has $n=131{,}072$ timesteps, but the autocorrelation decays like:

$$\rho_k = 0.9^k$$

Then:

$$\sum_{k=1}^{\infty} \rho_k = \frac{0.9}{1-0.9} = 9$$

The variance inflation factor is:

$$1 + 2(9) = 19$$

So:

$$n_{\text{eff}} \approx \frac{131{,}072}{19} \approx 6{,}899$$

The batch looks like 131k samples, but statistically behaves more like 7k independent samples.

This does not mean PPO is invalid. It means the learner should not treat every timestep as independent evidence.

![Temporal correlation and effective sample size: autocorrelation decays slowly when consecutive samples are redundant (left); for an AR(1) diagnostic approximation, the same nominal batch of 131,072 transitions can contain orders of magnitude fewer effective samples as lag-one correlation approaches one (right).](figures/09_autocorrelation_ess.png)

### PPO and Stale Batches

On-policy methods ideally use data sampled from the current policy and then discard it. PPO bends this rule by doing several epochs over the same rollout batch.

The probability ratio is:

$$r_t(\theta) = \frac{\pi_\theta(A_t \mid S_t)}{\pi_{\theta_{\text{old}}}(A_t \mid S_t)}$$

PPO uses this ratio to reuse data from $\pi_{\theta_{\text{old}}}$ while updating $\pi_\theta$.

More epochs per batch:

- Improve data reuse
- Reduce environment interaction cost
- Increase overfitting to the batch
- Increase policy staleness
- Increase KL drift
- Increase the chance that clipped samples dominate the objective

There is no free lunch. PPO's multiple-epoch trick is a controlled violation of pure on-policy learning.

### Common Pitfall: Counting Timesteps as Independent Samples

Bad reasoning:

> I used 1 million timesteps, so my estimate is precise.

Better reasoning:

> I used 1 million correlated timesteps, only $K$ independent training seeds, and only $M$ independent evaluation episodes.

For training stability, timesteps help. For statistical claims, independent seeds and independent episodes matter more.

### Diagnostics

| Diagnostic | What to check |
|------------|---------------|
| Autocorrelation of rewards/advantages | Are nearby timesteps nearly redundant? |
| Batch-level gradient variance | Does the gradient direction change wildly across batches? |
| Per-trajectory returns | Are a few episodes dominating the update? |
| PPO clip fraction | Are many samples saturated by clipping? |
| Approximate KL | Is the policy drifting over epochs? |
| Ratio histogram | Are there heavy tails in $r_t(\theta)$? |
| State visitation diversity | Are rollouts exploring genuinely different regions? |

### Practical Fixes

- Use more independent environments, not just longer rollouts.
- Shuffle minibatches, but do not pretend shuffling removes all correlation.
- Reduce PPO epochs when KL or clip fraction grows too fast.
- Stop PPO epochs early when KL exceeds a target.
- Evaluate on independent episodes not used for training.
- For recurrent policies, preserve sequence structure during training.
- For sparse rewards, inspect per-episode outcomes, not just per-timestep losses.

---

## 32. Bootstrapping Bias and the Critic

### Plain English

Bootstrapping means using a learned estimate as part of a target.

That is the central trick behind TD learning and actor-critic methods. It reduces variance because the agent does not have to wait for a full return. But it can introduce bias because the target contains the critic's own mistakes.

The critic is supposed to stabilize the actor. A biased critic can confidently push the actor in the wrong direction.

### TD Targets

The one-step TD target is:

$$Y_t = R_{t+1} + \gamma \hat{V}(S_{t+1})$$

The TD error is:

$$\delta_t = R_{t+1} + \gamma \hat{V}(S_{t+1}) - \hat{V}(S_t)$$

If $\hat{V} = v_\pi$, then:

$$\mathbb{E}[\delta_t \mid S_t=s, A_t=a] = A_\pi(s,a)$$

That is why actor-critic can use $\delta_t$ as an advantage estimate.

But if $\hat{V}$ is wrong, then $\delta_t$ is not an unbiased advantage estimate. The actor may increase the probability of actions that only look good under the critic's mistaken values.

### n-Step Targets

The n-step target is:

$$G_t^{(n)} = \sum_{k=0}^{n-1}\gamma^k R_{t+k+1} + \gamma^n \hat{V}(S_{t+n})$$

As $n$ increases:

- Less of the target comes from the critic
- More of the target comes from sampled rewards
- Bias tends to decrease
- Variance tends to increase

This is the same bias-variance tradeoff as TD vs. Monte Carlo.

![Bootstrapping horizon: one-step TD places most trust in a critic bootstrap, longer n-step targets replace part of that guess with sampled rewards, and Monte Carlo removes the bootstrap. The right panel is a schematic showing bootstrap bias falling and sampling variance rising with horizon; the best horizon depends on critic quality and environment noise.](figures/09_bootstrap_bias_horizon.png)

### Baseline vs. Bootstrapped Target

There is an important distinction:

**State-only baseline with Monte Carlo return:**

$$\hat{g} = \nabla_\theta \log \pi_\theta(A_t \mid S_t) \, (G_t - b(S_t))$$

This remains unbiased for any state-only function $b(S_t)$, even if $b$ is a poor value estimate.

**Bootstrapped advantage estimate:**

$$\hat{A}_t = R_{t+1} + \gamma \hat{V}(S_{t+1}) - \hat{V}(S_t)$$

This can be biased if $\hat{V}$ is wrong, because the critic is inside the target, not merely subtracted from an unbiased return.

### Numerical Sanity Check

Suppose $\gamma=0.9$ and the true next-state value is:

$$v_\pi(S_{t+1}) = 10$$

but the critic predicts:

$$\hat{V}(S_{t+1}) = 5$$

If the immediate reward is $0$, then the bootstrapped target is:

$$Y_t = 0 + 0.9(5) = 4.5$$

The target using the true value would be:

$$0 + 0.9(10) = 9$$

The critic has cut the target in half. If this state-action pair is actually good, the actor may fail to reinforce it because the critic underestimates what happens next.

### Failure Modes

| Failure mode | Symptom |
|--------------|---------|
| Critic underestimates rare successes | Actor stops exploring successful paths |
| Critic overestimates bad regions | Actor moves toward brittle behavior |
| Value loss decreases on biased targets | Training looks healthy while return worsens |
| Shared encoder overfits critic loss | Policy representation becomes worse |
| Time-limit truncation handled as termination | Values near episode cutoff are biased downward |

### Diagnostics

- Compare predicted values to empirical returns.
- Track explained variance, but do not rely on it alone.
- Plot value prediction error by timestep and by return bucket.
- Check whether high-advantage samples are real successes or critic artifacts.
- Separate true environment termination from time-limit truncation.
- Watch whether policy entropy collapses after critic overconfidence.

---

## 33. Off-Policy Evaluation and Importance Sampling Pathologies

### Plain English

Off-policy evaluation asks:

> How good is policy $\pi$ if my data came from another policy $b$?

Importance sampling gives a mathematically correct answer when the target policy is supported by the behavior policy. But in RL, the ratios multiply over time, so the variance can explode.

### Trajectory Importance Sampling

For a trajectory $\tau = (S_0,A_0,R_1,\ldots,S_T)$, the trajectory ratio is:

$$\rho(\tau) = \prod_{t=0}^{T-1} \frac{\pi(A_t \mid S_t)}{b(A_t \mid S_t)}$$

Then:

$$\mathbb{E}_{\tau \sim \pi}[G(\tau)] = \mathbb{E}_{\tau \sim b}[\rho(\tau)G(\tau)]$$

This is unbiased if $b(a \mid s) > 0$ whenever $\pi(a \mid s) > 0$.

That support condition is not a technicality. It is the whole problem.

### The Product Problem

Even mild per-step mismatch becomes severe over a long horizon.

Suppose:

$$\frac{\pi(A_t \mid S_t)}{b(A_t \mid S_t)} = 1.1$$

for 100 steps. Then:

$$\rho(\tau) = 1.1^{100} \approx 13{,}781$$

A tiny per-step mismatch became a huge trajectory weight.

Now suppose the ratio is $0.9$ for 100 steps:

$$0.9^{100} \approx 0.0000266$$

Most trajectories get nearly zero weight, while a few rare trajectories dominate the estimate.

### Effective Sample Size for Weights

A useful diagnostic is:

$$ESS = \frac{\left(\sum_{i=1}^N \rho_i\right)^2}{\sum_{i=1}^N \rho_i^2}$$

If all weights are equal, $ESS=N$.

If one trajectory has almost all the weight, $ESS \approx 1$.

### Numerical Sanity Check

Suppose an off-policy evaluator has 100 trajectories. The importance weights are:

- One trajectory has weight 100
- The other 99 trajectories have weight 0

Then:

$$ESS = \frac{(100)^2}{100^2} = 1$$

Even though the dataset has 100 trajectories, the weighted estimate behaves like it has one useful trajectory.

![Importance-weight collapse: a mild per-step ratio above or below one compounds exponentially over the trajectory horizon (left); a heavy-tailed set of trajectory weights can place almost all normalized mass on a small fraction of the dataset, producing an ESS far below the raw trajectory count (right, illustrative sample).](figures/09_importance_weight_collapse.png)

### Ordinary vs. Weighted Importance Sampling

Ordinary importance sampling:

$$\hat{V}_{OIS} = \frac{1}{N}\sum_{i=1}^N \rho_i G_i$$

- Unbiased under support overlap
- Can have enormous variance

Weighted/self-normalized importance sampling:

$$\hat{V}_{WIS} = \frac{\sum_{i=1}^N \rho_i G_i}{\sum_{i=1}^N \rho_i}$$

- Usually lower variance
- Biased for finite $N$
- Often more stable in practice

### Support Mismatch

If the behavior policy never tries an action:

$$b(a \mid s) = 0$$

but the target policy would take it:

$$\pi(a \mid s) > 0$$

then no amount of reweighting can evaluate that action from the data alone.

This is why offline RL is hard. The dataset does not merely have noise. It may be missing the counterfactuals needed to know whether a policy is good.

### Common Pitfalls

| Pitfall | Why it is dangerous |
|---------|---------------------|
| Reporting OPE without ESS | Estimate may be dominated by a few trajectories |
| Ignoring support mismatch | Target policy may use actions absent from data |
| Clipping ratios without acknowledging bias | Variance falls, but the estimand changes |
| Evaluating deterministic target policies from narrow stochastic data | Ratios become brittle |
| Using replay data from many old policies as if it had one behavior policy | Behavior distribution is misspecified |

### Practical Fixes

- Track ESS and weight quantiles.
- Use per-decision ratios when possible.
- Clip or truncate ratios knowingly, and report the induced bias risk.
- Prefer doubly robust methods when you have a reasonably calibrated model.
- In offline RL, constrain the learned policy toward the dataset support.
- When possible, collect new data instead of relying on fragile counterfactual estimates.

---

## 34. Variance Reduction in Policy Gradients

### Plain English

Policy gradients are noisy because the update is based on sampled actions and sampled returns.

The score term:

$$\nabla_\theta \log \pi_\theta(A_t \mid S_t)$$

tells us how changing $\theta$ changes the probability of the sampled action.

The advantage term:

$$\hat{A}_t$$

tells us whether that action was better or worse than expected.

Variance reduction is about keeping the useful sign and direction while removing noise that is unrelated to action quality.

### The Score Function Estimator

The basic estimator is:

$$\hat{g}_t = \nabla_\theta \log \pi_\theta(A_t \mid S_t) G_t$$

If $G_t$ contains a large state-dependent component shared by all actions, the gradient can have huge variance.

### State-Only Baselines

Subtracting any state-only baseline does not change the expected policy gradient:

$$\mathbb{E}_\pi[b(S_t)\nabla_\theta \log \pi_\theta(A_t \mid S_t)] = 0$$

because:

$$\sum_a \pi_\theta(a \mid s)\nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta \pi_\theta(a \mid s) = \nabla_\theta 1 = 0$$

So:

$$\nabla_\theta J(\theta) = \mathbb{E}_\pi[(G_t - b(S_t))\nabla_\theta \log \pi_\theta(A_t \mid S_t)]$$

In practice, $b(S_t) \approx \hat{V}(S_t)$, giving:

$$\hat{A}_t = G_t - \hat{V}(S_t)$$

### Numerical Sanity Check: Why Baselines Help

Suppose there is one state and two actions.

- Action $a_1$ gives return 101
- Action $a_2$ gives return 99
- The policy chooses each with probability 0.5

The expected return is 100. The action difference is only 2, but raw returns are around 100.

Using raw returns, the gradient samples are large because both actions get large positive weights.

Using baseline $b=100$:

- $a_1$: advantage $101 - 100 = +1$
- $a_2$: advantage $99 - 100 = -1$

The baseline removes the large common reward level and keeps the action-relevant difference.

### Advantage Normalization

Many PPO implementations normalize advantages within a batch:

$$\tilde{A}_t = \frac{\hat{A}_t - \text{mean}(\hat{A})}{\text{std}(\hat{A}) + \epsilon}$$

This often stabilizes optimization because it keeps gradient scale predictable.

But it is not completely neutral:

- It can change which samples are above or below the batch average.
- It makes learning-rate sensitivity depend on batch composition.
- It can interact with clipping, entropy bonus, and value loss coefficients.
- It can hide the absolute scale of returns.

### Reward Normalization

Reward normalization can help, especially across tasks with different reward scales. But changing reward scale changes the relative strength of:

- Policy gradient
- Value loss
- Entropy bonus
- KL penalty
- Gradient clipping
- Adam's adaptive statistics

If rewards are normalized, log exactly how and where the normalization is applied.

### Common Variance Reduction Pitfalls

| Pitfall | Better view |
|---------|-------------|
| "The critic is just a baseline." | True only when subtracting from an unbiased return; bootstrapped targets can bias the actor. |
| "Advantage normalization is harmless." | Useful, but it changes batch-relative scale and signs. |
| "More minibatch epochs always reduce noise." | They can overfit noise in the same rollout batch. |
| "Large advantages are always important." | They may be rare successes, reward bugs, or critic errors. |

---

## 35. GAE: A Bias-Variance Knob, Not Magic

### Plain English

Generalized Advantage Estimation (GAE) is often treated as a default recipe:

> Use $\lambda=0.95$.

That default is often good, but it is not magic. GAE controls how much the actor trusts the critic versus sampled rewards.

### Definition

The TD error is:

$$\delta_t = R_{t+1} + \gamma \hat{V}(S_{t+1}) - \hat{V}(S_t)$$

GAE forms a discounted sum of future TD errors:

$$\hat{A}_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{T-t-1}(\gamma\lambda)^l \delta_{t+l}$$

The product $\gamma\lambda$ controls how far credit propagates.

### Bias-Variance Tradeoff

| $\lambda$ | Behavior | Statistical effect |
|-----------|----------|--------------------|
| 0 | One-step TD error | Low variance, more critic bias |
| Between 0 and 1 | Weighted TD errors | Smooth interpolation |
| 1 | Monte Carlo-style advantage | Lower bootstrap bias, higher variance |

![GAE as a bias-variance and credit-horizon knob: lambda geometrically controls the weight assigned to later TD errors, interpolating between short, critic-dependent TD credit and long, higher-variance Monte Carlo-style credit.](figures/04_gae_lambda.png)

The effective GAE horizon is approximately:

$$H_{GAE} \approx \frac{1}{1-\gamma\lambda}$$

### Numerical Examples

| $\gamma$ | $\lambda$ | $\gamma\lambda$ | $H_{GAE}$ |
|----------|-----------|-----------------|-----------|
| 0.99 | 0.80 | 0.792 | 4.8 steps |
| 0.99 | 0.90 | 0.891 | 9.2 steps |
| 0.99 | 0.95 | 0.9405 | 16.8 steps |
| 0.99 | 0.99 | 0.9801 | 50.3 steps |
| 0.995 | 0.97 | 0.96515 | 28.7 steps |

Small changes in $\lambda$ can materially change how far credit assignment reaches.

### When Lower Lambda Helps

Lower $\lambda$ can help when:

- The critic is accurate locally
- Rewards are dense
- Long-horizon returns have high variance
- The environment is noisy
- PPO batches are small

### When Higher Lambda Helps

Higher $\lambda$ can help when:

- Rewards are sparse or delayed
- The critic is biased
- Short-horizon TD errors miss the real consequence of an action
- The task requires long-horizon credit assignment

### Common GAE Pitfalls

| Pitfall | Consequence |
|---------|-------------|
| Treating $\lambda=0.95$ as universal | Wrong credit horizon for some tasks |
| Ignoring time-limit truncation | Advantages near cutoff become biased |
| Using stale value estimates after many PPO epochs | Advantage estimates stop matching current policy |
| Normalizing advantages without inspecting raw values | Outliers and critic failures become harder to notice |

### Diagnostics

- Plot advantage mean, standard deviation, min, max, and percentiles.
- Compare GAE advantages to Monte Carlo advantages on short episodes.
- Check whether high advantages correspond to real high-return trajectories.
- Tune $\lambda$ together with rollout length and discount factor.
- Inspect value errors by timestep, especially near truncation.

---

## 36. Entropy, KL, and Support Mismatch

### Plain English

Entropy and KL are not decorative regularizers. They are statistical controls.

They help preserve overlap between the old policy, the new policy, and the data distribution. Without overlap, gradients and off-policy estimates become brittle.

### Entropy

Entropy measures how spread out a policy is:

$$\mathcal{H}(\pi(\cdot \mid s)) = -\sum_a \pi(a \mid s)\log \pi(a \mid s)$$

High entropy means the policy keeps multiple actions alive. Low entropy means it is close to deterministic.

Entropy bonuses help because:

- They encourage exploration.
- They prevent premature collapse.
- They preserve support for future learning.

But too much entropy can prevent exploitation. An agent that never commits to good actions may learn slowly or plateau.

### KL Divergence

KL measures policy drift:

$$D_{KL}(\pi_{\text{old}}(\cdot \mid s)\|\pi_\theta(\cdot \mid s)) = \sum_a \pi_{\text{old}}(a \mid s)\log \frac{\pi_{\text{old}}(a \mid s)}{\pi_\theta(a \mid s)}$$

TRPO constrains a KL estimate. PPO often monitors approximate KL and sometimes uses early stopping.

But the KL is usually estimated on sampled states. A small sampled KL does not prove the policy changed little everywhere.

### PPO Clipping Is Not a Hard Safety Guarantee

PPO-Clip uses:

$$L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t\right)\right]$$

Clipping reduces the incentive to move sampled action probabilities too far.

It does not guarantee:

- Small KL everywhere
- Safe updates on unsampled actions
- No distribution shift
- No critic bias
- No reward hacking

### Rare Action Problem

Suppose under the old policy:

$$\pi_{\text{old}}(a_{\text{rare}}\mid s)=0.001$$

and under the new policy:

$$\pi_{\text{new}}(a_{\text{rare}}\mid s)=0.010$$

The rare action probability increased by 10x. But in a finite batch, that action may appear rarely or not at all. The sampled objective may not clearly reveal the change.

This is one reason to track full action-distribution statistics, not only sampled action ratios.

### Support Mismatch in Continuous Actions

In continuous control, a Gaussian policy might reduce its standard deviation too quickly.

If old data mostly covers actions near $a=0.0$, but the new actor proposes $a=0.8$, then the critic may have little evidence about that region. The actor can exploit extrapolation error:

$$\mu_\theta(s) = \arg\max_a \hat{Q}(s,a)$$

If $\hat{Q}$ is wrong outside the data support, the actor may chase hallucinated value.

This is a core failure mode in DDPG, TD3, SAC, and offline actor-critic methods.

![Support mismatch in discrete and continuous actions: a target policy cannot be reweighted into existence for an action the behavior policy never sampled (left), while a shifted continuous actor can propose actions outside the region where its critic has data, inviting extrapolation exploitation (right).](figures/09_support_mismatch.png)

### Diagnostics

| Diagnostic | Why it matters |
|------------|----------------|
| Entropy over time | Detects premature collapse |
| Approximate KL | Tracks policy drift |
| Ratio percentiles | Reveals heavy tails hidden by mean ratio |
| Clip fraction | Shows how much PPO objective is saturated |
| Action standard deviation | Detects lost exploration in continuous control |
| Dataset action coverage | Checks whether critic sees proposed actions |
| Old-vs-new action distributions | Reveals unsampled policy drift |

---

## 37. Nonstationarity and Distribution Shift

### Plain English

In RL, the data distribution moves while learning happens.

The current policy may be $\pi_k$, the replay buffer may contain data from $\pi_1,\ldots,\pi_k$, the critic may be trained on stale targets, and the environment itself may change through curriculum, opponents, or nonstationary users.

### Replay Buffers

Experience replay helps by:

- Reusing data
- Breaking short-range temporal correlation
- Smoothing the training distribution

But the replay buffer is a mixture of old policies:

$$\mu_{\mathcal{D}}(s,a) \approx \sum_{i=1}^k w_i d_{\pi_i}(s)\pi_i(a \mid s)$$

The critic trains on $\mu_{\mathcal{D}}$, while the actor may optimize for $d_{\pi_\theta}$.

That mismatch matters.

### Target Networks

Target networks slow down nonstationarity by freezing part of the target:

$$Y_t = R_{t+1} + \gamma \max_{a'} Q_{\text{target}}(S_{t+1},a')$$

This stabilizes learning, but it also makes targets stale. If updated too slowly, the critic learns from outdated estimates. If updated too quickly, the target becomes a moving object again.

### Multi-Agent and Self-Play

In multi-agent RL, each agent's environment includes the other agents. If the other agents learn, then the transition/reward distribution changes from the perspective of any one learner.

Independent learners may think they are solving an MDP, but they are actually solving a moving game.

### Practical Fixes

- Use target networks or slow-moving critics.
- Keep replay buffers large enough for diversity but not so large that old data dominates.
- Track replay age and policy version.
- In offline RL, constrain the learned policy toward dataset support.
- In self-play, evaluate against fixed opponent snapshots, not only the latest opponent.
- Use held-out environment variants when distribution shift matters.

---

## 38. Seed Sensitivity and Evaluation Uncertainty

### Plain English

An RL training run is one draw from a distribution over outcomes.

Different seeds change:

- Initial network weights
- Exploration trajectories
- Environment randomness
- Minibatch order
- Parallel simulator scheduling
- Stochastic policy samples

One good run proves the method can work once. It does not prove the method is reliable.

### Confidence Intervals Across Seeds

Suppose we run $K$ independent training seeds and get final returns:

$$R_1,\ldots,R_K$$

The sample mean is:

$$\bar{R} = \frac{1}{K}\sum_{i=1}^K R_i$$

A rough 95% confidence interval is:

$$\bar{R} \pm t_{K-1,0.975}\frac{s}{\sqrt{K}}$$

where $s$ is the sample standard deviation across seeds. This interval treats independent seed outcomes as approximately normal. With very few or heavy-tailed runs, show the individual outcomes and use a design appropriate to the estimand rather than relying on the formula alone.

With small $K$, the interval can be very wide.

### Evaluation Episodes Are Also Random

If an evaluation measures success/failure over $n$ episodes with success probability $p$, the standard error is:

$$SE = \sqrt{\frac{p(1-p)}{n}}$$

If a plug-in estimate is $\hat p=0.8$ and $n=5$:

$$SE = \sqrt{\frac{0.8(0.2)}{5}} \approx 0.179$$

Five evaluation episodes are not enough to precisely estimate an 80% success rate, and the normal approximation is itself poor at such small $n$. Use a Wilson or exact binomial interval for reporting.

### Checkpoint Selection Bias

If you evaluate many checkpoints and report the best one, you are selecting partly on noise.

A rough extreme-value heuristic:

$$\mathbb{E}[\max_i \epsilon_i] \approx \sigma \sqrt{2\log N}$$

where $N$ is the number of noisy checkpoints considered and $\epsilon_i$ is evaluation noise.

The more checkpoints you try, the more likely one looks good by chance.

![Evaluation uncertainty: independent training seeds produce a distribution of learning outcomes rather than one deterministic curve (left); selecting the largest noisy checkpoint estimate also selects positive evaluation noise, creating a gap between the reported maximum and its true expected score (right, schematic).](figures/09_seed_selection_uncertainty.png)

### Common Evaluation Pitfalls

| Pitfall | Better practice |
|---------|-----------------|
| One training seed | Report several seeds |
| Reporting best checkpoint only | Report final and best, clearly labeled |
| Few eval episodes | Increase eval episodes or show uncertainty |
| Tuning on test environments | Keep held-out tasks or seeds |
| Mean only | Report median, interquartile mean, and worst-case when relevant |
| Smoothing curves without raw variability | Show seed bands or individual runs |

### Practical Reporting Checklist

- Number of training seeds
- Number of evaluation episodes per seed
- Mean and uncertainty interval
- Median or interquartile mean for heavy-tailed outcomes
- Random baseline and known strong baseline
- Hyperparameter selection protocol
- Whether reported score is final, best, or averaged over checkpoints

---

## 39. Reward Hacking, Goodhart Effects, and Policy Optimization Failures

### Plain English

The agent optimizes the reward you gave it, not the goal you meant.

When the reward is a proxy for the true objective, optimization can amplify proxy errors. This is Goodhart's law in RL form:

> When a measure becomes a target, it stops being a good measure.

### Proxy Reward Model

Let the true utility of a trajectory be $U(\tau)$, but the agent receives reward:

$$R(\tau) = U(\tau) + \epsilon(\tau)$$

where $\epsilon(\tau)$ is proxy error.

The optimizer selects trajectories with high $R$, not necessarily high $U$.

If the policy searches over many possible behaviors, it is likely to find trajectories where $\epsilon(\tau)$ is unusually positive.

A rough heuristic:

$$\mathbb{E}[\max_{i=1,\ldots,N}\epsilon_i] \approx \sigma \sqrt{2\log N}$$

More optimization pressure can mean more reward-model error exploitation.

![Reward-model overoptimization: as optimization pressure moves a policy farther from its reference, a proxy reward can continue rising after true or held-out quality has peaked and begun to decline. The curves are illustrative and the functional form is not a universal law.](figures/08_overoptimization.png)

### Reward Shaping Corner Case

Dense shaping rewards often help exploration, but they can create loopholes.

Example: suppose the designer gives a **positive proximity reward** each step,

$$R_t=c-\operatorname{distance}(S_t,\text{goal}),$$

but forgets a sufficient terminal bonus or continuing-time cost. The agent may earn more discounted return by hovering near the goal than by terminating. The failure comes from the cumulative incentive and termination design, not from distance shaping in isolation.

Potential-based shaping is safer:

$$F(s,a,s') = \gamma \Phi(s') - \Phi(s)$$

Under standard assumptions, this preserves the optimal policy while changing the learning signal.

### PPO and Actor-Critic Failure Modes

| Failure mode | Statistical cause | Symptom | Diagnostic |
|--------------|-------------------|---------|------------|
| Clipping does not control KL | Clipping acts on sampled ratios, not all distribution changes | KL spike despite clipped objective | Approx KL, ratio p99 |
| Too many epochs over one batch | Overfitting to noisy advantages | Reward improves then collapses | KL by epoch, clip fraction |
| Advantage outliers dominate | Rare trajectories or critic errors | Large unstable updates | Advantage percentiles |
| Entropy collapse | Policy becomes deterministic too early | Exploration disappears | Entropy/action std |
| Critic overconfidence | Bootstrapped targets reinforce errors | Actor chases false value | Value vs. return plots |
| Value clipping hides critic problems | Loss is clipped, not necessarily correct | Stable value loss, bad policy | Raw value error |
| Off-policy actor update | Replay/support mismatch | Actor exploits Q extrapolation | Action coverage, Q by data density |
| Reward hacking | Proxy optimized beyond validity | Reward rises, real task worsens | Human/held-out eval |

### Worked Mini-Case: PPO Collapse

Suppose PPO is training a continuous-control policy.

Initial settings:

- Rollout steps: 2048
- Number of environments: 8
- Epochs per batch: 20
- Clip epsilon: 0.2
- Learning rate: high
- GAE lambda: 0.95
- Entropy coefficient: low

Observed curve:

- Updates 1-50: reward improves
- Updates 51-60: KL spikes
- Updates 61-70: entropy collapses
- Updates 71+: reward crashes

Superficial diagnosis:

> PPO is unstable.

Statistical diagnosis:

1. A few lucky trajectories created large positive advantages.
2. Twenty epochs repeatedly optimized the same lucky batch.
3. The policy moved far from the data distribution.
4. Many ratios clipped, so the objective stopped giving useful local information.
5. Low entropy allowed the action distribution to collapse.
6. Future rollouts stopped exploring alternatives.
7. The critic overfit recent high-return trajectories and inflated advantages.
8. A single evaluation seed briefly looked excellent, hiding fragility.

Candidate diagnostic ablations—not conclusions from the curve alone—include:

- Reduce learning rate.
- Reduce PPO epochs.
- Increase rollout diversity.
- Increase entropy coefficient or schedule it down slowly.
- Normalize or clip advantages carefully.
- Early-stop epochs when KL exceeds a target.
- Improve critic regularization.
- Evaluate across more seeds.
- Inspect ratio histograms.

The point is not that any one hyperparameter was "wrong." The point is that PPO stability depends on several statistical safeguards working together.

---

## 40. Diagnostics Checklist

### Training Distribution

| Quantity | Why it matters |
|----------|----------------|
| State visitation | Detects exploration collapse |
| Action distribution | Reveals support shrinkage |
| Episode length | Shows termination changes |
| Replay age | Measures staleness |
| Environment seed diversity | Checks independence |

### Policy Optimization

| Quantity | Why it matters |
|----------|----------------|
| Policy entropy | Detects premature determinism |
| Approximate KL | Tracks update size |
| Ratio mean/std/p95/p99 | Reveals heavy tails |
| PPO clip fraction | Shows objective saturation |
| Gradient norm | Detects unstable updates |
| Advantage distribution | Finds outliers and scaling issues |

### Critic

| Quantity | Why it matters |
|----------|----------------|
| Value loss | Basic fitting signal |
| Explained variance | Rough calibration check |
| Predicted value vs. empirical return | Detects over/underestimation |
| TD error distribution | Finds biased bootstrapping |
| Value by timestep | Catches truncation bugs |

### Evaluation

| Quantity | Why it matters |
|----------|----------------|
| Multiple training seeds | Measures run-to-run variability |
| Many eval episodes | Reduces evaluation noise |
| Final and best checkpoint | Exposes selection effects |
| Held-out tasks/seeds | Tests generalization |
| Human or true-objective eval | Detects reward hacking |

---

## 41. Intuition Summary

| Idea | One-liner |
|------|-----------|
| Finite samples | RL gradients are noisy estimates, not exact directions |
| Correlation | A million timesteps may contain far less than a million independent facts |
| Stale data | PPO and replay reuse data after the policy has moved |
| Bootstrapping | Using guesses as labels reduces variance but can bias learning |
| Baselines | State-only baselines reduce variance without changing the expected gradient |
| GAE | $\lambda$ controls how much you trust the critic versus sampled rewards |
| Importance sampling | Correct in theory, often dominated by rare huge weights |
| Support mismatch | You cannot evaluate actions the data never tried without assumptions |
| KL and entropy | Regularizers preserve overlap and prevent brittle policy jumps |
| PPO clipping | A useful heuristic, not a hard safety guarantee |
| Nonstationarity | The policy changes the data distribution it learns from |
| Seed sensitivity | One run is one draw from a wide distribution |
| Evaluation uncertainty | Report uncertainty over seeds and episodes, not just curves |
| Reward hacking | The agent optimizes the reward you wrote, not the goal you imagined |
| Diagnostics | Watch distributions, ratios, entropy, KL, critic calibration, and seeds |

### Final Mental Model

A policy optimization method is trying to answer:

> Which small change to the policy will improve future return?

But it answers using:

- Finite samples
- Correlated trajectories
- Data from an older policy
- Noisy advantages
- A possibly biased critic
- A possibly misspecified reward
- Limited evaluation seeds

So the practical question is not:

> Is this algorithm unbiased in an ideal theorem?

The practical question is:

> Are the bias, variance, correlation, support mismatch, and evaluation uncertainty small enough that I can trust this update?

Good RL engineering is mostly the art of making that answer "yes" often enough.

## Knowledge check and exercises

1. Explain why a million correlated timesteps do not constitute a million independent replications.
2. Give an example where a baseline is inaccurate but does not bias REINFORCE, and another where a bootstrapped critic does bias the actor.
3. Design a checkpoint-selection protocol that avoids reporting the luckiest noisy checkpoint.
4. **Implementation:** reproduce the toy ESS calculation, then estimate autocorrelation and seed-level uncertainty from an earlier lab without bootstrapping raw timesteps.

**Primary readings:** Henderson et al. (2018), Colas et al. (2019), Agarwal et al. (2021), and Patterson et al. (2023). Full references appear in Part X.

*Next: Part X — Mitigating Statistical Problems in RL (variance control, critic-error control, off-policy evaluation, trust regions, and robust evaluation)*
