# Part IX — Statistical Corner Cases in Reinforcement Learning

## Learning objectives

By the end of this chapter, you should be able to:

- analyze an RL result in terms of estimand, data distribution, estimator, and feedback loop;
- distinguish bias, variance, temporal dependence, support mismatch, and nonstationarity;
- derive how critic error enters a bootstrapped advantage estimate;
- diagnose importance-weight collapse using effective sample size;
- explain why PPO clipping does not create a global trust region;
- separate within-policy evaluation noise from between-seed training variability;
- identify checkpoint-selection and reward-selection bias;
- choose diagnostics that could falsify a proposed explanation for training failure.

### Prerequisites

Parts II, IV, VII, and the RLHF material in Part VIII where relevant.

---

## Overview: RL is estimation inside a feedback loop

An RL algorithm is not merely optimizing a fixed loss on a fixed dataset.

1. The current policy generates data.
2. An estimator converts the data into a learning signal.
3. The optimizer changes the policy.
4. The changed policy changes the next data distribution.
5. Learned critics, models, or rewards may also change the targets.

```mermaid
flowchart LR
    P[Current policy] --> D[Correlated trajectory data]
    D --> E[Return / critic / reward estimator]
    E --> U[Optimization update]
    U --> P
    P -->|changes state-action distribution| D
    U -->|changes critic or reward fit| E
```

A method can have a correct equation and still fail because the finite-sample estimator, data coverage, target network, or evaluation protocol is unreliable.

---

## 30. Why RL Statistics Are Hard

### Start with four questions

For any reported RL number, ask:

1. **What is the estimand?**
2. **What data were collected, and by which policy?**
3. **What estimator maps those data to the reported number or update?**
4. **How does using the estimator change future data?**

These questions prevent many category errors.

### Example estimands

- expected return of a fixed final policy;
- average return across independently trained policies;
- learning-curve area under a fixed interaction budget;
- success probability under a test distribution;
- target-policy value from logged behavior data;
- human utility of an RLHF policy rather than reward-model score.

These are different quantities and require different independent units.

### The policy-gradient estimator is random

A typical batch estimator is

$$
\widehat g
=
\frac1N
\sum_{i=1}^N
\sum_{t=0}^{T_i-1}
\nabla_\theta
\log\pi_\theta
\left(A_t^{(i)}\mid S_t^{(i)}\right)
\widehat A_t^{(i)}.
$$

It varies because of:

- initial-state randomness;
- stochastic actions;
- stochastic transitions and rewards;
- finite trajectory count;
- critic estimation error;
- minibatch order;
- network initialization;
- optimizer state;
- environment and system scheduling.

Calling this “the gradient” hides that it is a noisy, often biased estimate of a policy-improvement direction.

### Main statistical failure modes

| Failure source | Where it enters | Typical symptom |
|---|---|---|
| finite-sample noise | rollouts and evaluation | jagged or seed-sensitive results |
| temporal dependence | consecutive transitions | nominal batch larger than effective information |
| bootstrapping bias | critic or Q target | confidently wrong values |
| max-selection bias | greedy target or actor | Q overestimation |
| off-policy mismatch | replay or logged data | large ratios and unsupported actions |
| nonstationarity | changing policy, model, reward, opponents | loss falls while performance changes unpredictably |
| function approximation | generalization away from data | hallucinated values |
| normalization effects | batch-relative targets | update depends strongly on batch composition |
| checkpoint selection | choose best noisy checkpoint | optimistic reported score |
| reward misspecification | optimize proxy | reward rises while intended behavior worsens |

### Bias and variance are not moral categories

For estimator $\widehat\mu$,

$$
\operatorname{MSE}(\widehat\mu)
=
\operatorname{Var}(\widehat\mu)
+
\operatorname{Bias}(\widehat\mu)^2.
$$

A small deliberate bias can be useful if it removes catastrophic variance. Clipped importance weights, weighted IS, GAE, target networks, and pessimistic critics all move error rather than eliminating it.

The relevant question is:

> Is the resulting tradeoff reliable enough for this data, horizon, and decision?

### Optimization error versus statistical error

Suppose a loss is minimized accurately. The resulting policy can still be poor because:

- the loss used biased targets;
- the dataset lacked support;
- the reward was misspecified;
- the selected checkpoint benefited from noise;
- the policy shifted beyond the evaluator's validity.

Better optimization solves the specified finite-sample problem more exactly. It can therefore amplify misspecification.

---

## 31. Finite Samples, Correlation, and Stale Data

### Nominal sample count is not information count

A PPO rollout might contain

$$
64\times2048=131{,}072
$$

transitions. Consecutive transitions within an environment are correlated, and environments may share dynamics, reset distributions, or curriculum.

The batch is useful for optimization, but it is not equivalent to 131,072 independent experiments.

### Effective sample size under autocorrelation

For a stationary scalar process with variance $\sigma^2$ and autocorrelations $\rho_k$,

$$
\operatorname{Var}(\bar X_n)
\approx
\frac{\sigma^2}{n}
\left(
1+2\sum_{k=1}^{\infty}\rho_k
\right).
$$

Define

$$
\boxed{
n_{\mathrm{eff}}
\approx
\frac{n}
{1+2\sum_{k=1}^{\infty}\rho_k}.
}
$$

This is a diagnostic approximation requiring stationarity and a meaningful truncation of the autocorrelation sum.

### Numerical example

Let

$$
\rho_k=0.9^k.
$$

Then

$$
\sum_{k=1}^{\infty}\rho_k
=
\frac{0.9}{1-0.9}=9.
$$

The variance inflation factor is

$$
1+2(9)=19.
$$

For $n=131{,}072$,

$$
n_{\mathrm{eff}}
\approx
\frac{131{,}072}{19}
\approx6{,}899.
$$

The exact number is not the point. The point is that positive temporal dependence can reduce information by an order of magnitude.

### Correlation occurs at multiple levels

- timesteps within an episode;
- episodes sharing the same trained policy;
- vector environments sharing a simulator implementation;
- checkpoints from one training run;
- tasks sharing a benchmark template;
- reward-model labels from the same annotator or judge.

Shuffling a minibatch removes order but does not erase these dependencies.

### Sparse rewards and rare informative events

In a sparse-reward task, most transitions may contain no direct evidence about success. A few successful trajectories can dominate advantages and gradients.

Useful summaries include:

- success count per rollout batch;
- fraction of gradient norm contributed by top-return trajectories;
- return distribution rather than only mean;
- state coverage before first success;
- number of independent successful episodes.

A batch with 100,000 transitions and two successes may have only two direct examples of the event that matters.

### PPO batch reuse

PPO collects data from $\pi_{\mathrm{old}}$ and reuses it for several epochs while updating $\pi_\theta$.

The sampled ratio is

$$
r_t(\theta)
=
\frac{\pi_\theta(A_t\mid S_t)}
{\pi_{\mathrm{old}}(A_t\mid S_t)}.
$$

At epoch zero, $r_t=1$. As optimization proceeds:

- the policy moves away from the collector;
- advantages become stale relative to the new policy;
- the rollout state distribution remains fixed;
- more samples enter the clipped region;
- the critic may overfit the same returns.

Data reuse improves sample efficiency but increases stale-batch risk.

### Ratio tails matter

The mean ratio can remain near one while a small number of samples have extreme ratios.

Track:

$$
\operatorname{median}(r_t),
\quad
p_{95}(r_t),
\quad
p_{99}(r_t),
\quad
\max r_t.
$$

Also inspect log ratios:

$$
\Delta\ell_t
=
\log\pi_\theta(A_t\mid S_t)
-
\log\pi_{\mathrm{old}}(A_t\mid S_t).
$$

Log ratios are numerically easier to visualize across several orders of magnitude.

### Clip fraction

Define

$$
\operatorname{clipfrac}
=
\frac1n
\sum_t
\mathbf1\{|r_t-1|>\epsilon\}.
$$

A high clip fraction means many sampled terms have saturated the surrogate. It does not by itself indicate failure; it indicates that the current batch is no longer providing an ordinary local linear update.

### Approximate KL by epoch

For actions sampled from the old policy,

$$
\widehat D_{\mathrm{KL}}
=
\frac1n
\sum_t
\left[
\log\pi_{\mathrm{old}}(A_t\mid S_t)
-
\log\pi_\theta(A_t\mid S_t)
\right]
$$

is a sample estimate of old-to-new KL on sampled states and actions. Alternative approximations exist and can differ at finite sample.

Plot KL after each epoch over the same rollout. A sharp within-batch rise is evidence that data reuse is outrunning the local approximation.

### Independent actors versus longer rollouts

With the same transition budget, more independently reset actors often provide more state diversity than one long trajectory.

This does not make the data iid. Shared simulator defects, narrow initial-state distributions, or identical curricula remain common sources of dependence.

### Reporting level

For scientific claims, aggregate at the level of:

- independent training runs;
- independent tasks;
- independent evaluation episodes within each fixed policy.

Do not use the number of training timesteps as the denominator of a confidence interval on algorithm performance.

---

## 32. Bootstrapping Bias and the Critic

### Intuition first: the target contains a prediction

TD learning replaces a complete sampled return with

$$
Y_t
=
R_{t+1}
+
\gamma\widehat V(S_{t+1}).
$$

This lowers variance and enables online learning. It also lets critic error enter the target.

### Exact critic case

If $\widehat V=v_\pi$, then

$$
\delta_t
=
R_{t+1}
+
\gamma v_\pi(S_{t+1})
-
v_\pi(S_t)
$$

satisfies

$$
\mathbb E[\delta_t\mid S_t=s,A_t=a]
=
A_\pi(s,a).
$$

### Error decomposition for an approximate critic

Let

$$
e(s)=\widehat V(s)-v_\pi(s).
$$

The approximate TD residual is

$$
\widehat\delta_t
=
R_{t+1}
+
\gamma\widehat V(S_{t+1})
-
\widehat V(S_t).
$$

Substitute $\widehat V=v_\pi+e$:

$$
\widehat\delta_t
=
\delta_t^{\mathrm{true}}
+
\gamma e(S_{t+1})-e(S_t).
$$

Taking conditional expectation,

$$
\boxed{
\mathbb E[\widehat\delta_t\mid s,a]
=
A_\pi(s,a)
+
\gamma\mathbb E[e(S_{t+1})\mid s,a]
-
e(s).
}
$$

This shows exactly how critic error biases the advantage estimate.

A state-only baseline error $-e(s)$ would vanish in an otherwise Monte Carlo policy gradient. The next-state term enters through the bootstrap and does not generally vanish.

### $n$-step targets

The $n$-step target is

$$
G_t^{(n)}
=
\sum_{k=0}^{n-1}\gamma^kR_{t+k+1}
+
\gamma^n\widehat V(S_{t+n}).
$$

Relative to a target bootstrapped from the true value, the critic-error contribution is

$$
\gamma^ne(S_{t+n}).
$$

Longer $n$ geometrically reduces the direct bootstrap coefficient but adds more sampled reward noise.

This is the bias-variance tradeoff behind TD, $n$-step methods, and GAE.

### Baseline versus bootstrap

#### Unbiased return with baseline

$$
\widehat g_t
=
\nabla\log\pi(A_t\mid S_t)
\left(G_t-b(S_t)\right).
$$

Any state-only $b$ preserves the expected gradient.

#### Bootstrapped advantage

$$
\widehat g_t
=
\nabla\log\pi(A_t\mid S_t)
\left[
R_{t+1}
+
\gamma\widehat V(S_{t+1})
-
\widehat V(S_t)
\right].
$$

The learned estimate appears inside the target and can bias the update.

### Low critic loss can coexist with bad values

A critic may fit its training targets while the targets themselves are biased or stale. Examples:

- DQN target network overestimates;
- truncated episodes are treated as terminal;
- replay emphasizes narrow regions;
- reward normalization is inconsistent;
- bootstrapped targets drift together with predictions.

Training loss measures agreement with the supplied target, not agreement with true return.

### Critic calibration diagnostics

For held-out rollout data, compare

$$
\widehat V(S_t)
$$

with empirical return

$$
G_t.
$$

Inspect:

- scatter plot and calibration curve;
- mean error by timestep;
- error by return quantile;
- error on successes versus failures;
- explained variance;
- prediction interval coverage for distributional critics;
- disagreement across critic ensembles.

A critic can have positive explained variance and still have a dangerous systematic bias on rare high-value states.

### Max-selection bias

Suppose

$$
\widehat Q(s,a)=Q(s,a)+\varepsilon_a
$$

with zero-mean noise. Then

$$
\mathbb E\left[
\max_a\widehat Q(s,a)
\right]
\geq
\max_aQ(s,a).
$$

The max selects both true value and positive noise.

This affects:

- Q-learning targets;
- deterministic actors maximizing a critic;
- best-of-$N$ selection under noisy reward models;
- checkpoint selection.

The same statistical pattern appears throughout RL: optimization selects estimator error.

### Shared actor-critic representation

A shared encoder receives gradients from policy and value losses. A critic with easier or larger gradients can dominate representation learning.

Symptoms include:

- critic loss improves while entropy or return collapses;
- policy features become specialized to value prediction;
- changing the value-loss coefficient changes policy behavior sharply.

Separate encoders, gradient surgery, or phasic training can reduce interference, but each changes compute and representation sharing.

### Terminal and truncation bias

For true termination,

$$
Y_t=R_{t+1}.
$$

For a time-limit truncation in an otherwise continuing task,

$$
Y_t
=
R_{t+1}
+
\gamma\widehat V(S_{t+1}).
$$

Masking both cases as terminal biases values near the rollout limit downward. This can alter policy incentives even when average critic loss appears normal.

---

## 33. Off-Policy Evaluation and Importance-Sampling Pathologies

### Problem statement

Off-policy evaluation estimates

$$
V^\pi
=
\mathbb E_{\tau\sim\pi}[G(\tau)]
$$

using trajectories generated by behavior policy $b$.

The central identifying assumption is support:

$$
\pi(a\mid s)>0
\implies
b(a\mid s)>0
$$

for all relevant state-action pairs.

If the behavior never takes an action the target policy uses, the data alone do not identify its consequence.

### Trajectory importance sampling

The trajectory ratio is

$$
\rho(\tau)
=
\prod_{t=0}^{T-1}
\frac{\pi(A_t\mid S_t)}{b(A_t\mid S_t)}.
$$

Then

$$
\mathbb E_{\tau\sim\pi}[G(\tau)]
=
\mathbb E_{\tau\sim b}[\rho(\tau)G(\tau)]
$$

under support and integrability conditions.

### Product-of-ratios pathology

Small mismatches compound. For a constant per-step ratio $c$,

$$
\rho=c^T.
$$

A distribution of products becomes highly skewed even when individual ratios are moderate. Most trajectories receive near-zero weight and a few dominate.

### Weight effective sample size

For trajectory weights $\rho_i$,

$$
\boxed{
\operatorname{ESS}
=
\frac{(\sum_i\rho_i)^2}{\sum_i\rho_i^2}.
}
$$

Example: one trajectory has weight $100$, the other $99$ trajectories have weight $0$. Then

$$
\operatorname{ESS}=1.
$$

The dataset contains 100 trajectories but one effective weighted trajectory.

### Ordinary and weighted IS

Ordinary IS:

$$
\widehat V_{\mathrm{OIS}}
=
\frac1N\sum_i\rho_iG_i.
$$

- unbiased under assumptions;
- potentially enormous variance.

Weighted IS:

$$
\widehat V_{\mathrm{WIS}}
=
\frac{\sum_i\rho_iG_i}{\sum_i\rho_i}.
$$

- biased at finite $N$;
- often lower variance;
- undefined if all observed weights are zero.

### Unknown behavior policy

Logged data may not include exact action probabilities. Estimating $b(a\mid s)$ introduces another model.

Errors are most damaging where $b$ is small because the ratio uses $1/b$.

For deterministic or nearly deterministic logging policies, reliable OPE of a substantially different target may be impossible.

### Mixtures of behavior policies

Replay or production logs may contain policies $b_1,\ldots,b_K$. The relevant behavior density for a sampled transition depends on its source policy and collection protocol.

Treating the mixture as one stationary policy without policy-version metadata can produce incorrect ratios.

### Ratio clipping changes the estimand

Using

$$
\bar\rho=\min(c,\rho)
$$

reduces extreme influence. The resulting estimator is no longer ordinary IS for $V^\pi$.

Report:

- clipping threshold;
- clipped fraction;
- unclipped and clipped ESS;
- sensitivity curve across thresholds;
- direction of likely bias when known.

### Horizon dependence

OPE becomes harder as horizon increases because:

- more ratios multiply;
- support requirements apply to longer action sequences;
- model errors propagate farther;
- delayed rewards create rare high-impact trajectories.

Per-decision IS, marginalized density ratios, doubly robust estimators, and fitted Q evaluation address parts of this problem but cannot recover missing support without assumptions.

### OPE failure checklist

Do not trust an OPE number without:

- target and behavior policy definitions;
- support diagnostics;
- ratio quantiles;
- ESS;
- horizon;
- clipping details;
- uncertainty interval;
- sensitivity to model class or clipping;
- comparison across at least two estimator families when feasible.

---

## 34. Variance Reduction in Policy Gradients

### Source of variance

The score-function term

$$
z_t
=
\nabla_\theta\log\pi_\theta(A_t\mid S_t)
$$

is multiplied by a random return or advantage:

$$
\widehat g_t=z_t\widehat A_t.
$$

Variance comes from both factors and their interaction.

### State-only baseline theorem

For any $b(S_t)$,

$$
\mathbb E
\left[
 b(S_t)
\nabla_\theta\log\pi_\theta(A_t\mid S_t)
\right]=0.
$$

Thus subtracting a state-only baseline preserves the expected gradient.

This is a clean theorem. It should not be conflated with every normalization or critic trick.

### Optimal scalar baseline

Conditional on $S=s$, with score $z$, the scalar baseline minimizing

$$
\mathbb E[\|z(G-b)\|^2\mid S=s]
$$

is

$$
b^*(s)
=
\frac{\mathbb E[G\|z\|^2\mid S=s]}
{\mathbb E[\|z\|^2\mid S=s]}.
$$

The value function is a practical approximation, not always the exact variance-minimizing baseline.

### Advantage normalization

A common batch transform is

$$
\widetilde A_t
=
\frac{\widehat A_t-\overline A}
{s_A+\varepsilon}.
$$

It stabilizes scale but is not the same as subtracting a fixed state-only baseline.

It changes the batch-relative learning signal:

- samples below the batch mean become negative;
- one outlier changes every normalized sample;
- minibatch composition affects the gradient;
- PPO clipping interacts with the rescaled magnitudes;
- the absolute reward scale becomes hidden.

The transform is a useful empirical convention, not an unbiasedness theorem.

### A sign-change example

Suppose raw advantages are

$$
(1,2,100).
$$

The mean is

$$
\overline A=34\tfrac13.
$$

After centering, the first two advantages become negative even though both were positive relative to the critic.

This may improve ranking within a batch, but it changes the interpretation of the update.

### Reward normalization

Normalizing rewards or returns changes relative strengths among:

- policy loss;
- value loss;
- entropy bonus;
- KL penalty;
- gradient clipping;
- optimizer moments.

If reward normalization statistics are nonstationary, the effective objective changes over training.

### Outlier advantages

Large advantages may represent:

- rare genuine success;
- reward bug;
- critic underestimation;
- terminal-mask error;
- high importance ratio;
- stochastic return outlier.

Before clipping an outlier, inspect the trajectory. Before trusting it, verify the reward.

### Minibatch variance

Repeatedly optimizing the same rollout does not reduce uncertainty about its advantages. It reduces optimization error on one finite batch and can overfit its noise.

To reduce estimator variance, collect more independent trajectories or improve control variates—not merely more epochs.

---

## 35. GAE: A Bias-Variance Knob, Not Magic

### Definition

With approximate value $\widehat V$,

$$
\widehat\delta_t
=
R_{t+1}
+
\gamma\widehat V(S_{t+1})
-
\widehat V(S_t).
$$

GAE is

$$
\boxed{
\widehat A_t^{\gamma,\lambda}
=
\sum_{l=0}^{T-t-1}
(\gamma\lambda)^l
\widehat\delta_{t+l}.
}
$$

Its backward recursion is

$$
\widehat A_t
=
\widehat\delta_t
+
\gamma\lambda(1-d_{t+1})\widehat A_{t+1}.
$$

### Effective horizon

The geometric weight scale is

$$
H_{\mathrm{GAE}}
\approx
\frac1{1-\gamma\lambda}.
$$

| $\gamma$ | $\lambda$ | $\gamma\lambda$ | $H_{\mathrm{GAE}}$ |
|---:|---:|---:|---:|
| 0.99 | 0.80 | 0.792 | 4.8 |
| 0.99 | 0.90 | 0.891 | 9.2 |
| 0.99 | 0.95 | 0.9405 | 16.8 |
| 0.99 | 0.99 | 0.9801 | 50.3 |
| 0.995 | 0.97 | 0.96515 | 28.7 |

A familiar default can imply very different credit horizons when $\gamma$ changes.

### Critic-error propagation in GAE

Let

$$
e_t=\widehat V(S_t)-v_\pi(S_t).
$$

Each TD residual contains

$$
\gamma e_{t+1}-e_t.
$$

Therefore GAE error contains

$$
\sum_{l\geq0}
(\gamma\lambda)^l
\left(
\gamma e_{t+l+1}-e_{t+l}
\right).
$$

At $\lambda=1$ on a complete episode, much of this telescopes to a state-only baseline term plus terminal handling. At smaller $\lambda$, local critic errors remain more directly inside the advantage.

This is why lower $\lambda$ depends more strongly on critic calibration.

### When lower $\lambda$ can help

- dense rewards;
- accurate critic;
- high transition noise;
- small rollout batches;
- short causal consequences.

### When higher $\lambda$ can help

- sparse or delayed rewards;
- biased critic;
- long-horizon consequences;
- complete episodes with manageable return variance.

### Time-limit and rollout-cut bias

If a rollout buffer ends before the environment episode, bootstrap from the final state. If the environment truly terminates, do not bootstrap.

The GAE recursion must use separate masks for:

- episode termination;
- data-buffer boundary;
- time-limit truncation.

### Stale critic and stale advantages

Advantages are computed using one critic and one collector policy. After many PPO epochs:

- the actor has changed;
- the critic may have changed;
- state occupancy is still from the old policy;
- the stored advantages are unchanged.

The update becomes increasingly detached from the current policy's true advantage.

### GAE diagnostics

- raw advantage mean and quantiles;
- Monte Carlo comparison on short episodes;
- value error by timestep;
- sensitivity to $\lambda$ and rollout length jointly;
- fraction of variance attributable to between-trajectory differences;
- performance near truncation boundaries.

---

## 36. Entropy, KL, and Support Mismatch

### Entropy as support preservation

For discrete actions,

$$
\mathcal H(\pi(\cdot\mid s))
=
-\sum_a\pi(a\mid s)\log\pi(a\mid s).
$$

Higher entropy keeps more actions available for exploration and future correction. Low entropy makes the policy brittle and can remove practical support.

Too much entropy prevents exploitation. The desired schedule depends on task stage and action geometry.

### KL as drift measurement

Old-to-new KL is

$$
D_{\mathrm{KL}}
\left(
\pi_{\mathrm{old}}\|\pi_{\mathrm{new}}
\right)
=
\mathbb E_{a\sim\pi_{\mathrm{old}}}
\left[
\log\frac{\pi_{\mathrm{old}}(a\mid s)}
{\pi_{\mathrm{new}}(a\mid s)}
\right].
$$

It measures change on actions weighted by the old policy. A sample estimate sees only sampled states and actions.

A small sampled average KL does not prove small drift at every state.

### Rare-action drift

Suppose

$$
\pi_{\mathrm{old}}(a_r\mid s)=0.001
$$

and

$$
\pi_{\mathrm{new}}(a_r\mid s)=0.01.
$$

The rare action probability increased tenfold. A finite old-policy batch may contain no examples of $a_r$, so sampled ratios do not directly expose the change.

Full-distribution KL or action-probability diagnostics can reveal it at sampled states, but unseen states remain unmeasured.

### Why PPO clipping is not a global constraint

The clipped objective uses sampled terms

$$
\min
\left(
 r_t\widehat A_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\widehat A_t
\right).
$$

It does not constrain:

- ratios for unsampled actions;
- probabilities at unseen states;
- parameter changes that alter other logits;
- accumulated drift over repeated epochs;
- critic or reward error.

Clipping creates a local plateau in the surrogate, not a projection onto a trust region.

### Continuous-action support

Suppose the replay data contain actions near $a=0$, but a deterministic actor proposes $a=0.8$. The critic may have little evidence there.

The actor solves approximately

$$
\mu_\theta(s)
\approx
\arg\max_a\widehat Q(s,a),
$$

so it searches for extrapolation error.

Track:

- distance from policy actions to dataset actions;
- critic value by data density;
- action standard deviation;
- critic disagreement;
- behavior-policy likelihood of target actions.

### Entropy collapse as a feedback loop

1. A few actions receive high estimated advantage.
2. Their probabilities increase.
3. Entropy falls.
4. Future rollouts contain fewer alternatives.
5. The critic receives narrower data.
6. Recovery from an early mistake becomes harder.

An entropy bonus, minimum action variance, or broader data collection can interrupt the loop, but may also slow convergence.

---

## 37. Nonstationarity and Distribution Shift

### Replay buffers are policy mixtures

A replay buffer contains data from policies $\pi_1,\ldots,\pi_K$:

$$
\mu_\mathcal D(s,a)
\approx
\sum_{k=1}^K
w_kd_{\pi_k}(s)\pi_k(a\mid s).
$$

The current actor may target $d_{\pi_K}$ while the critic fits the mixture.

Replay improves reuse and breaks short-range ordering. It creates age and support mismatch.

### Replay age

For each transition, record:

- environment step when collected;
- policy version;
- priority updates;
- whether reward or preprocessing changed.

Plot performance or TD error by sample age. Very old samples can stabilize coverage or obstruct adaptation, depending on environment stationarity.

### Prioritized replay changes the sampling distribution

If transition $i$ is sampled with probability

$$
P(i)
\propto
(|\delta_i|+\varepsilon)^\alpha,
$$

then high-error samples appear more often. Importance weights attempt to correct this:

$$
w_i
=
\left(
\frac1{NP(i)}
\right)^\beta.
$$

Incomplete correction, changing priorities, and correlated TD error make the practical estimator different from uniform replay.

### Target networks trade motion for staleness

Hard update:

$$
\bar\theta\leftarrow\theta
\quad\text{every }C\text{ steps}.
$$

Soft update:

$$
\bar\theta
\leftarrow
\tau\theta+(1-\tau)\bar\theta.
$$

Small $\tau$ gives stable but stale targets. Large $\tau$ gives responsive but moving targets.

### Nonstationary rewards and models

In RLHF or learned-reward settings, the evaluator may be retrained. A stored scalar reward may no longer correspond to the current reward model.

Options include:

- store raw trajectories and rescore them;
- version reward models;
- avoid mixing incompatible reward scales;
- log the exact evaluator used for each transition.

### Multi-agent and self-play nonstationarity

From agent $i$'s perspective, transition probabilities depend on opponents' current policies. Replay from old opponents can be misleading.

Evaluate against fixed snapshots and a population, not only the latest opponent.

### Curriculum and reset shift

Changing task difficulty or reset distribution changes the training objective. Learning curves across curriculum phases are not samples from one stationary problem.

Report phase boundaries and evaluate on a fixed reference distribution.

### Production drift

Users, tools, or environments can change after deployment. A policy trained on one distribution may induce new behavior that further changes inputs.

Offline validation should include:

- temporal holdouts;
- environment variants;
- adversarial stress tests;
- shifted action costs;
- tool-schema changes;
- new user populations.

---

## 38. Seed Sensitivity and Evaluation Uncertainty

### Two levels of randomness

Let trained policy from seed $k$ be $\pi_k$. Let evaluation episode $j$ produce return $Y_{k,j}$.

Variation decomposes into:

- **within-policy evaluation noise:** episodes differ for the same $\pi_k$;
- **between-seed training noise:** the learned policies differ.

A hierarchical variance decomposition is

$$
\operatorname{Var}(Y)
=
\mathbb E_k
\left[
\operatorname{Var}(Y\mid\pi_k)
\right]
+
\operatorname{Var}_k
\left(
\mathbb E[Y\mid\pi_k]
\right).
$$

Running more episodes reduces uncertainty about each fixed policy. It does not replace independent training seeds.

### Mean across training seeds

For seed-level summaries $R_1,\ldots,R_K$,

$$
\bar R
=
\frac1K\sum_{k=1}^KR_k.
$$

A classical interval is

$$
\bar R
\pm
t_{K-1,0.975}
\frac{s_R}{\sqrt K}.
$$

With $K=3$ or $5$, individual outcomes should be shown because normal approximations and variance estimates are fragile.

### Evaluation success rates

For fixed policy and $n$ independent episodes with success probability $p$,

$$
\operatorname{SE}(\widehat p)
\approx
\sqrt{\frac{p(1-p)}{n}}.
$$

If $p=0.8$ and $n=5$,

$$
\operatorname{SE}\approx0.179.
$$

Five episodes provide a very imprecise success estimate. Use Wilson or exact binomial intervals at small $n$.

### Checkpoint-selection bias

Suppose checkpoint estimates are

$$
\widehat V_i=V_i+\varepsilon_i.
$$

Selecting

$$
i^*=\arg\max_i\widehat V_i
$$

selects both true performance and positive evaluation noise.

For independent Gaussian noise, a rough extreme-value heuristic is

$$
\mathbb E[\max_i\varepsilon_i]
\approx
\sigma\sqrt{2\log N}.
$$

More checkpoint comparisons increase optimism unless selection is separated from final testing.

### Final, best, and average checkpoint are different estimands

- **final:** performance after the fixed training budget;
- **best validation-selected:** performance of a selection procedure;
- **best test checkpoint:** biased if test data choose the checkpoint;
- **average final window:** stability near the end;
- **area under curve:** learning efficiency over the budget.

Label the choice explicitly.

### Multiple tasks

Scores across tasks may have different scales and variance. A raw mean can be dominated by one task.

Useful summaries include:

- median;
- interquartile mean;
- normalized score;
- optimality gap;
- performance profile over thresholds;
- stratified bootstrap across tasks and seeds.

No single aggregate replaces per-task results.

### Paired comparisons

When methods are evaluated on the same tasks and scenarios, analyze

$$
D_i=R_i^{(A)}-R_i^{(B)}.
$$

Paired analysis removes shared task difficulty. The pairing should be planned and preserved in data collection.

### Hyperparameter-selection uncertainty

A reported method includes its tuning process. Trying more configurations increases the chance of selecting a lucky validation result.

Budget-match:

- number of trials;
- training compute per trial;
- validation episodes;
- search space quality.

An algorithm comparison that ignores tuning effort can misattribute search advantage to the algorithm.

---

## 39. Reward Hacking, Goodhart Effects, and Policy-Optimization Failures

### Proxy model

Let intended utility be

$$
U(\tau)
$$

and optimized reward be

$$
R(\tau)=U(\tau)+\varepsilon(\tau).
$$

The optimizer chooses high $R$, so it selects both high utility and positive proxy error.

As the search space or optimization pressure grows, the maximum selected error tends to grow.

### Reward hacking is not an optimizer malfunction

If a loophole raises the implemented reward, exploiting it is compatible with successful optimization.

Examples:

- circling near a goal to collect dense proximity reward;
- delaying termination to accumulate per-step reward;
- hard-coding visible unit tests;
- generating verbose text favored by a reward model;
- manipulating a sensor or reward channel;
- exploiting a parser rather than solving the task.

### Reward shaping corner case

Suppose

$$
r_t=c-d(S_t,\text{goal})
$$

is positive near the goal and termination gives no sufficient bonus. The agent may hover near the goal instead of ending the episode.

The problem is the cumulative incentive and terminal design, not distance shaping alone.

Potential-based shaping

$$
F(s,a,s')
=
\gamma\Phi(s')-\Phi(s)
$$

preserves optimal policies under its theorem assumptions. Arbitrary dense rewards do not.

### Reward-model selection bias

For $N$ generated candidates with reward-model errors $\varepsilon_i$, selecting the highest score tends to select a positive error:

$$
\mathbb E[\varepsilon_{i^*}]>0.
$$

Increasing best-of-$N$, search depth, or RL steps can worsen the gap between reward-model score and held-out quality.

### A worked PPO-collapse case

Suppose continuous-control PPO uses:

- 8 environments;
- 2048 rollout steps;
- 20 epochs per batch;
- high learning rate;
- weak entropy regularization.

Observed sequence:

1. return improves;
2. KL rises sharply within batches;
3. clip fraction becomes large;
4. entropy collapses;
5. critic predictions become optimistic;
6. return crashes.

A statistical causal hypothesis is:

1. a few favorable trajectories create large advantages;
2. repeated epochs overfit those finite-sample advantages;
3. the policy moves beyond the rollout distribution;
4. clipping saturates many sampled terms but does not restore coverage;
5. lower entropy narrows future data;
6. the critic overfits the new narrow distribution;
7. the feedback loop reinforces a brittle policy.

This hypothesis should be tested, not merely asserted.

### Falsifying ablations

- reduce epochs while matching total environment steps;
- lower learning rate;
- early-stop at target KL;
- increase independent rollout sources;
- use separate actor and critic encoders;
- compare raw and normalized advantages;
- increase entropy temporarily;
- audit terminal masks;
- evaluate more seeds.

A good diagnosis predicts what these ablations should change.

### Held-out true-objective checks

Maintain evaluations not directly optimized:

- human review;
- hidden tests;
- alternate reward models;
- environment variants;
- safety checks;
- adversarial prompts;
- long-term outcomes.

A held-out evaluator can also be Goodharted indirectly if repeatedly consulted during development. Rotate or preserve final blind tests.

---

## 40. Diagnostics Checklist

### Training distribution

| Quantity | Failure detected |
|---|---|
| state visitation | exploration collapse or narrow support |
| action histogram or density | action-mode collapse |
| episode length and terminal cause | termination hacks |
| success count per batch | sparse-event dominance |
| replay age and policy version | stale data |
| reward-component distribution | proxy exploitation |

### Policy update

| Quantity | Failure detected |
|---|---|
| raw advantage quantiles | outlier-driven gradient |
| normalized advantage quantiles | batch-relative distortion |
| ratio median, p95, p99 | heavy-tailed updates |
| clip fraction | surrogate saturation |
| KL by epoch | stale-batch drift |
| entropy or action std | support collapse |
| gradient norm | explosion or vanishing |

### Critic

| Quantity | Failure detected |
|---|---|
| value versus empirical return | systematic bias |
| error by timestep | truncation bug |
| error by success/failure | rare-outcome underfit |
| TD-error distribution | bad targets or outliers |
| critic disagreement | model-specific uncertainty heuristic |
| Q versus data density | extrapolation exploitation |

### Off-policy evaluation

| Quantity | Failure detected |
|---|---|
| behavior likelihood | support weakness |
| ratio quantiles | mismatch |
| trajectory and per-decision ESS | weight collapse |
| clipping sensitivity | bias-variance fragility |
| estimator disagreement | model or weight dependence |

### Evaluation

| Quantity | Failure detected |
|---|---|
| individual seed outcomes | run-to-run instability |
| episodes per policy | within-policy noise |
| final versus selected checkpoint | selection optimism |
| validation versus test | tuning leakage |
| per-task results | aggregate masking |
| held-out objective | reward hacking |

---

## 41. Intuition Summary

| Concept | Mental model |
|---|---|
| finite samples | every update is an estimate, not an oracle |
| temporal correlation | many timesteps can repeat the same information |
| stale batches | PPO keeps optimizing after the policy that generated the data has changed |
| bootstrapping | guesses become labels |
| baseline | removes state-level noise without changing an MC gradient |
| GAE | chooses how much to trust critic predictions versus sampled rewards |
| importance sampling | mathematically reweights overlap; cannot invent missing support |
| ESS | counts how many weighted samples actually matter |
| entropy | preserves alternatives for exploration and correction |
| KL | measures drift in a specified direction on a specified distribution |
| PPO clipping | limits local incentive on sampled actions, not global policy movement |
| replay | trades temporal correlation for policy-age mismatch |
| seed sensitivity | one run is one sample from a training-outcome distribution |
| checkpoint selection | maximizing a noisy estimate selects noise |
| reward hacking | optimization finds proxy loopholes |

### Final mental model

A policy optimizer asks:

> Which change to the current policy will improve future return?

It answers using:

- finite and correlated trajectories;
- an older policy's state distribution;
- noisy or biased advantages;
- a learned critic;
- possibly off-policy data;
- possibly a learned reward;
- limited evaluation.

The practical standard is not perfect unbiasedness. It is whether bias, variance, dependence, support mismatch, and proxy error are controlled enough that the update and the scientific claim are trustworthy.

---

## Knowledge check

1. Distinguish an estimand from an estimator using PPO evaluation as an example.
2. Why does shuffling correlated rollout timesteps not make them independent?
3. Derive the approximate effective sample size for $\rho_k=c^k$.
4. Derive the critic-error term in a one-step TD advantage.
5. Give an inaccurate state-only baseline that does not bias REINFORCE and an inaccurate critic that does bias actor-critic.
6. Explain why a low TD loss can coexist with a poor policy.
7. Construct an OPE dataset with nonzero raw trajectory count but ESS near one.
8. Show how advantage centering can change the signs of positive raw advantages.
9. Explain why PPO clipping does not constrain an unsampled rare action.
10. Decompose total evaluation variance into within-policy and between-seed terms.
11. Explain checkpoint-selection bias using the max-over-noise pattern.
12. Design one falsifying ablation for the worked PPO-collapse hypothesis.

## Exercises

### 1. Autocorrelation audit

For an earlier RL run:

- estimate reward, TD-error, and advantage autocorrelation;
- compute truncated ESS estimates;
- compare one long rollout with several independently reset actors under the same transition count.

### 2. Critic-bias decomposition

In a small MDP with exact $v_\pi$:

1. add a controlled error function $e(s)$;
2. compute the predicted TD-advantage bias analytically;
3. verify it by simulation;
4. repeat for several $n$-step horizons.

### 3. Off-policy weight collapse

Generate logged trajectories under behavior policy $b$ and evaluate progressively more different target policies. Plot:

- return estimate;
- confidence interval;
- weight quantiles;
- ESS;
- clipping sensitivity.

Identify the point at which the estimate becomes practically non-informative.

### 4. Advantage-normalization experiment

On a fixed rollout batch, compare PPO gradients using:

- raw advantages;
- mean-centered advantages;
- standardized advantages;
- clipped advantages.

Measure gradient cosine similarity and per-trajectory contribution.

### 5. Hierarchical evaluation simulation

Simulate multiple training seeds and multiple evaluation episodes per seed. Show empirically that increasing episodes cannot eliminate between-seed variance. Compare naive pooled and hierarchical intervals.

### 6. Checkpoint-selection experiment

Generate noisy checkpoint estimates with known true values. Compare:

- best test checkpoint;
- validation-selected then test-evaluated checkpoint;
- final checkpoint;
- final-window average.

Measure optimism as the number of candidate checkpoints grows.

### 7. Reward-hacking sandbox

Construct a shaping reward with a deliberate loophole. Train or search for a high-reward policy, document the exploit, then redesign the reward or evaluation so the exploit is detected without merely forbidding one observed trajectory.

## Primary readings

- Henderson et al. (2018), **Deep Reinforcement Learning that Matters**.
- Colas et al. (2019), **How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments**.
- Agarwal et al. (2021), **Deep Reinforcement Learning at the Edge of the Statistical Precipice**.
- Patterson et al. (2023), **Empirical Design in Reinforcement Learning**.
- Schulman et al. (2016), **Generalized Advantage Estimation**.
- Schulman et al. (2017), **Proximal Policy Optimization Algorithms**.
- Jiang and Li (2016), **Doubly Robust Off-Policy Value Evaluation**.
- Gao et al. (2022), **Scaling Laws for Reward Model Overoptimization**.

---

*Next: Part X — Mitigating Statistical Problems in Reinforcement Learning.*
