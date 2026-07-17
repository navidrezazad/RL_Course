# Part X — Mitigating Statistical Problems in Reinforcement Learning

## Learning objectives

By the end of this chapter, you should be able to:

- map a diagnosed failure to a family of mitigations;
- state which bias, variance, coverage, or compute cost each mitigation introduces;
- derive Double-Q, doubly robust, Retrace, V-trace, and trust-region mechanisms;
- design monitored PPO and replay protocols rather than relying on one loss equation;
- choose an off-policy evaluation method based on support, model quality, and horizon;
- construct budget-matched, paired comparisons with seed- and task-level uncertainty;
- design held-out evaluations that detect reward or verifier exploitation;
- pre-register a diagnostic hypothesis and a falsifying ablation.

### Prerequisite

Part IX. This chapter assumes the failure modes have already been diagnosed.

---

## Overview: every mitigation moves error

A mitigation rarely removes a problem without creating another.

| Intervention | Primary benefit | New cost or risk |
|---|---|---|
| bootstrapping | lower return variance | critic bias |
| longer returns | less bootstrap bias | higher sampling variance |
| target network | slower target drift | stale target |
| double critic | lower optimistic selection bias | pessimism and extra compute |
| importance sampling | off-policy correction | high variance |
| ratio clipping | variance control | bias |
| behavior constraint | support preservation | limits improvement |
| entropy bonus | maintains exploration | slower concentration |
| KL penalty | limits policy drift | can block useful change |
| more PPO epochs | better batch fitting | stale-batch overfit |
| advantage normalization | stable scale | batch-relative distortion |
| reward ensemble | reduces idiosyncratic error | shared blind spots and compute |
| robust aggregate metric | less outlier sensitivity | may hide tail behavior unless also reported |

The goal is not a perfectly unbiased RL system. The goal is a system whose remaining errors are measured, bounded enough for the decision, and exposed by diagnostics.

---

## 42. A Mitigation Taxonomy

### Four intervention layers

A useful taxonomy separates four layers.

#### 1. Data collection

Improve what evidence enters training:

- more independent actors;
- broader reset distribution;
- directed exploration;
- fresh on-policy samples;
- balanced tasks and prompts;
- active acquisition near uncertainty.

#### 2. Estimation

Improve how values, advantages, or policy performance are estimated:

- baselines and control variates;
- multi-step returns;
- Double Q;
- critic ensembles;
- doubly robust OPE;
- density-ratio methods.

#### 3. Optimization and policy drift

Control how aggressively estimates are converted into policy changes:

- trust regions;
- KL penalties;
- PPO clipping and early stopping;
- entropy regularization;
- gradient clipping;
- behavior constraints and pessimism.

#### 4. Evaluation

Determine whether the complete loop actually improved:

- independent seeds;
- held-out tasks;
- robust aggregate metrics;
- paired comparisons;
- hidden objective checks;
- reward-hacking audits.

### The four-question mitigation protocol

For every intervention, write:

1. **Diagnosis:** Which failure is being addressed?
2. **Mechanism:** Why should this intervention affect that failure?
3. **Cost:** What error or resource cost does it introduce?
4. **Falsification:** What observation would show that the mechanism is not working?

Example:

| Item | PPO target-KL early stopping |
|---|---|
| Diagnosis | repeated epochs move policy too far from rollout collector |
| Mechanism | stop batch reuse when sampled KL exceeds a threshold |
| Cost | less optimization per rollout and possible underfitting |
| Falsification | collapse persists with low per-epoch KL and unchanged ratio tails |

### Problem-to-mitigation map

| Diagnosed problem | Candidate mitigations | Diagnostic that must improve |
|---|---|---|
| temporal correlation | independent actors, diverse resets, trajectory-level aggregation | autocorrelation, state diversity, seed variance |
| rare success | curriculum, HER, structured exploration, more rollouts | success count and coverage |
| critic overestimation | Double Q, twin critics, ensembles, pessimism | value-versus-return bias |
| critic underestimation | longer returns, less pessimism, better coverage | rare-success value error |
| OPE weight collapse | closer behavior policy, per-decision IS, DR, FQE | ESS and interval width |
| offline support mismatch | behavior constraints, CQL, IQL, uncertainty penalty | target-action support |
| policy-gradient variance | baselines, GAE tuning, control variates, larger independent batches | gradient variance |
| PPO drift | fewer epochs, lower LR, KL stop, larger rollout diversity | KL, ratio tails, clip fraction |
| replay staleness | age limits, policy metadata, off-policy corrections | performance by replay age |
| seed sensitivity | more runs, robust metrics, paired design | interval width and run reliability |
| reward hacking | held-out objective, ensembles, pessimism, KL limits | proxy-versus-true quality gap |

### Theory, approximation, and heuristic

Label interventions honestly.

#### Clean theoretical identities

- state-only policy-gradient baselines preserve expectation;
- importance sampling is unbiased under support and integrability;
- Bellman operators are contractions in finite discounted tabular settings;
- potential-based shaping preserves optimal policies under its assumptions.

#### Theory-motivated approximations

- TRPO's sampled average-KL implementation;
- Double DQN with neural target networks;
- doubly robust estimators with learned models;
- pessimistic offline RL with approximate function classes.

#### Primarily empirical stabilizers

- advantage standardization;
- value clipping;
- reward normalization;
- PPO epoch counts;
- target-network schedules;
- entropy schedules;
- replay-buffer size.

Empirical does not mean unimportant. It means the behavior should be validated rather than presented as a universal guarantee.

---

## 43. Finite-Sample Noise and Correlated Trajectories

### Increase independent information, not only raw transitions

The most direct mitigation for correlation is more independent rollout sources:

- independently seeded environments;
- diverse initial states;
- distinct task instances;
- separate opponent snapshots;
- independent training runs;
- independent evaluation episodes.

Parallelism improves evidence only when the parallel streams differ meaningfully.

### Actor diversity

If all actors share the same narrow reset distribution, more actors reproduce the same region faster.

Diversify through:

- randomized starts;
- domain randomization;
- task or prompt stratification;
- policy-temperature mixtures;
- opponent populations;
- curriculum stages with explicit evaluation weights.

### Rollout allocation

Under a fixed transition budget $B$, choose number of actors $M$ and horizon $H$ such that

$$
B=M H.
$$

Longer $H$ captures delayed consequences but increases within-trajectory dependence. Larger $M$ increases independent starts but may truncate credit or increase bootstrapping.

Tune $M$ and $H$ jointly with GAE $\lambda$ and critic quality.

### Block and trajectory-level statistics

When dependence is local, aggregate into episodes or blocks before estimating uncertainty.

For episode returns $G_1,\ldots,G_n$, use those episodes as units rather than individual rewards.

For continuing tasks, divide trajectories into blocks longer than the dominant autocorrelation scale, then test sensitivity to block length.

### Sparse-reward amplification

If informative events are too rare, variance reduction alone is insufficient. Change data collection.

#### Hindsight relabeling

For goal-conditioned tasks, relabel achieved goals to turn failed attempts into informative successes.

#### Curiosity or information gain

Increase visitation of novel or uncertain states. Audit for noisy-TV exploitation.

#### Bootstrapped exploration

Use coherent randomized value hypotheses rather than independent action noise.

#### Curriculum

Shift training mass toward tasks with nondegenerate success probability. Maintain a fixed evaluation distribution so curriculum improvement is not confused with easier data.

### Rare-event estimators

For a success probability $p$, observing zero successes in $n$ episodes does not prove $p=0$. The one-sided upper confidence bound can still be substantial.

When rare failures matter, report:

- exact event counts;
- exposure time;
- binomial or survival intervals;
- worst-case task slices;
- importance of each event, not only frequency.

### Robust aggregation

Across tasks and seeds, report more than a mean.

#### Median

Less sensitive to extreme tasks, but ignores magnitude beyond rank.

#### Interquartile mean

Sort all scores, remove the lowest and highest quartiles by mass, and average the middle half. IQM uses more data than a median while reducing extreme influence.

#### Performance profile

For normalized score $X$, plot

$$
P(X\geq\tau)
$$

as threshold $\tau$ varies. This reveals whether one method wins broadly or only on a few tasks.

#### Optimality gap

If score is normalized so $1$ is a target level,

$$
\operatorname{Gap}
=
\mathbb E[\max(0,1-X)].
$$

The exact normalization and reference score must be stated.

### Stratified bootstrap

For multi-task, multi-seed benchmarks:

1. resample tasks;
2. within each selected task, resample seed outcomes;
3. recompute the aggregate metric;
4. use the bootstrap distribution for intervals.

The hierarchy should match the generalization claim.

### Diagnostic target

A finite-sample mitigation should improve at least one of:

- gradient stability across independent rollout subsets;
- effective sample size;
- success-event count;
- interval width;
- reliability across seeds;
- state-coverage diversity.

More wall-clock throughput alone is not statistical evidence.

---

## 44. Critic Error and Bootstrapping Bias

### Double estimators

The max of noisy estimates is optimistically biased:

$$
\mathbb E[\max_a\widehat Q(s,a)]
\geq
\max_aQ(s,a).
$$

Double estimators separate selection from evaluation.

### Double DQN

The online network selects

$$
a^*
=
\arg\max_{a'}Q_\theta(S_{t+1},a'),
$$

and the target network evaluates:

$$
\boxed{
Y_t^{\mathrm{DDQN}}
=
R_{t+1}
+
\gamma(1-d_{t+1})
Q_{\bar\theta}
\left(S_{t+1},a^*\right).
}
$$

Selection and evaluation errors are less correlated than in a single-network max, though not independent because networks share data and parameters over time.

### Twin critics in TD3

For target action $\widetilde A_{t+1}$,

$$
\boxed{
Y_t
=
R_{t+1}
+
\gamma(1-d_{t+1})
\min_{i=1,2}
Q_{\bar\phi_i}(S_{t+1},\widetilde A_{t+1}).
}
$$

The minimum protects against critic-specific positive spikes.

It can introduce negative bias when one critic is systematically low. Monitor both individual critics and realized returns.

### Target-policy smoothing

TD3 perturbs the target action:

$$
\widetilde A_{t+1}
=
\mu_{\bar\theta}(S_{t+1})
+
\operatorname{clip}(\varepsilon,-c,c),
$$

$$
\varepsilon\sim\mathcal N(0,\sigma^2I).
$$

This estimates value in a neighborhood rather than at one narrow action peak.

### Delayed actor updates

Updating the actor less frequently gives the critic more steps to fit new data before the actor chases its surface.

Ablate the actor-to-critic update ratio while holding environment interactions and total critic updates fixed.

### Target networks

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

Tune against two diagnostics:

- target drift between updates;
- target staleness relative to current realized returns.

A slowly changing wrong target is still wrong.

### Averaging and ensembles

An ensemble target can be

$$
Y_t
=
R_{t+1}
+
\gamma
\operatorname{Agg}
\left
\{
Q_{\bar\phi_1}(S',A'),\ldots,Q_{\bar\phi_K}(S',A')
\right\}.
$$

Possible aggregators:

- mean;
- minimum;
- lower quantile;
- truncated mean;
- minimum of a random subset.

The aggregator encodes optimism or pessimism.

### Ensemble disagreement

Define

$$
u_Q(s,a)
=
\operatorname{Std}_k
\left[Q_{\phi_k}(s,a)\right].
$$

Use disagreement to:

- flag unsupported actor actions;
- penalize uncertain targets;
- allocate real data collection;
- stop model rollouts.

Validate that disagreement predicts actual error. Identical data pipelines and architectures can produce falsely low disagreement.

### Distributional critics

A distributional critic estimates a return distribution $Z(s,a)$ rather than only the mean.

Risk-aware summaries include:

- quantiles;
- lower-tail value;
- conditional value at risk;
- truncated upper quantiles.

Distributional modeling represents return randomness. It does not automatically distinguish epistemic uncertainty from aleatoric return variation.

### Pessimism in offline RL

The offline actor should not exploit unsupported critic values.

#### Behavior constraints

Restrict $\pi$ toward behavior support:

$$
D(\pi(\cdot\mid s),\beta(\cdot\mid s))
\leq\varepsilon.
$$

#### Conservative Q penalty

Lower values away from dataset actions, as in CQL.

#### Advantage-weighted behavior cloning

Use only observed actions and weight them by estimated advantage, as in IQL.

#### Lower-confidence value

Optimize

$$
Q_{\mathrm{pess}}(s,a)
=
\overline Q(s,a)-\alpha\nu_Q(s,a).
$$

The confidence penalty is only as meaningful as the uncertainty estimate.

### Safe policy improvement

A conservative update can require evidence before deviating from a baseline. In low-count state-action regions, retain baseline behavior; in high-confidence regions, permit improvement.

This protects against unsupported changes but can be overly conservative in large spaces where count or confidence estimates are weak.

### Critic mitigation checklist

- compare predicted value with realized return;
- stratify by action support and return quantile;
- inspect both critics, not only their minimum;
- test longer-return targets;
- audit terminal masks;
- vary target-update speed;
- measure actor action distance from replay support;
- ablate pessimism strength.

---

## 45. Off-Policy Evaluation and Support Mismatch

### Begin with identifiability

Before choosing an estimator, ask whether the target policy is covered by the data.

If

$$
b(a\mid s)=0
\quad\text{and}\quad
\pi(a\mid s)>0,
$$

no importance-weight estimator can recover the missing outcome.

Mitigations are:

- collect new data;
- restrict the target policy;
- introduce a model with explicit extrapolation assumptions;
- return a partial-identification or sensitivity interval rather than a point estimate.

### Weighted importance sampling

$$
\widehat V_{\mathrm{WIS}}
=
\frac{\sum_i\rho_iG_i}{\sum_i\rho_i}.
$$

Use when ordinary IS variance is prohibitive and finite-sample bias is acceptable.

Always report ESS and the largest normalized weight

$$
\max_i
\frac{\rho_i}{\sum_j\rho_j}.
$$

### Per-decision importance sampling

For each reward, use only the ratios needed to reach it:

$$
\widehat V_{\mathrm{PDIS}}
=
\frac1N
\sum_i
\sum_{t=0}^{T_i-1}
\gamma^t
\rho_{0:t}^{(i)}R_{t+1}^{(i)}.
$$

This reduces unnecessary horizon products but does not solve missing support.

### Truncated ratios

Use

$$
\bar\rho_t=\min(c,\rho_t).
$$

Choose $c$ through a predeclared bias-variance analysis, not by selecting the threshold with the best test result.

Plot the estimate and interval as functions of $c$.

### Doubly robust OPE

A doubly robust estimator combines a learned value model with IS corrections.

Let

$$
\widehat V(s)
=
\sum_a\pi(a\mid s)\widehat Q(s,a).
$$

A finite-horizon sequential form is

$$
\boxed{
\widehat V_{\mathrm{DR}}
=
\widehat V(S_0)
+
\sum_{t=0}^{T-1}
\gamma^t\rho_{0:t}
\left[
R_{t+1}
+
\gamma\widehat V(S_{t+1})
-
\widehat Q(S_t,A_t)
\right].
}
$$

The model supplies a low-variance baseline. Importance-weighted TD residuals correct model error.

The “doubly robust” name refers to consistency under alternative nuisance-model correctness conditions in the appropriate statistical setup. Finite-sample reliability still depends on support, horizon, model quality, and weight tails.

### Weighted doubly robust and MAGIC

Weighted variants normalize ratios to reduce variance. MAGIC combines estimators with different truncation horizons to trade bias and variance adaptively.

These methods require careful covariance estimation and can become unstable with few trajectories.

### Fitted Q Evaluation

FQE learns $Q^\pi$ from offline data while holding the target policy fixed.

At iteration $k$, solve approximately

$$
\widehat Q_{k+1}
=
\arg\min_Q
\sum_{(s,a,r,s',d)\in\mathcal D}
\left[
Q(s,a)
-
\left(
 r+
\gamma(1-d)
\mathbb E_{a'\sim\pi(\cdot\mid s')}
\widehat Q_k(s',a')
\right)
\right]^2.
$$

Then estimate

$$
\widehat V^\pi
=
\mathbb E_{S_0\sim\rho_0,\,A_0\sim\pi}
\left[
\widehat Q(S_0,A_0)
\right].
$$

FQE avoids trajectory-ratio products. It replaces them with function-approximation and coverage assumptions.

### Occupancy-ratio methods

Instead of trajectory products, estimate

$$
w(s,a)
=
\frac{d^\pi(s,a)}{d^b(s,a)}.
$$

Then

$$
V^\pi
=
\frac1{1-\gamma}
\mathbb E_{(s,a)\sim d^b}
\left[
 w(s,a)r(s,a)
\right]
$$

under the normalized discounted-occupancy convention.

DICE-style methods estimate $w$ through moment or saddle-point conditions induced by stationary flow constraints.

They avoid explicit horizon products but introduce density-ratio function approximation and optimization error.

### Model-based OPE

Fit a dynamics and reward model, simulate the target policy, and estimate return.

This can work with strong predictive structure and poor action-probability logging. It is vulnerable to model exploitation and compounding error.

Use:

- ensemble uncertainty;
- horizon sensitivity;
- real-data calibration;
- alternative model classes;
- pessimistic intervals.

### OPE estimator selection guide

| Data and target relationship | Preferred starting point | Main warning |
|---|---|---|
| target very close to known behavior, short horizon | IS or WIS | weight tails |
| moderate mismatch, reasonable value model | DR or weighted DR | both model and weights can fail |
| long horizon, broad data coverage | FQE plus sensitivity checks | function-approximation bias |
| stationary logged process with ratio modeling | occupancy-ratio method | difficult density-ratio optimization |
| known or highly predictable dynamics | model-based OPE | compounding model error |
| support missing | constrain policy or collect data | point identification impossible |

### OPE reporting protocol

Report:

- dataset size in trajectories and transitions;
- behavior-policy source and probability logging;
- target policy;
- horizon and discount;
- ratio quantiles and ESS;
- clipping or normalization;
- model architecture and validation;
- estimator disagreement;
- interval construction;
- sensitivity to target-policy distance.

---

## 46. Policy-Gradient Variance Reduction

### State-only baselines

For score

$$
z_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t),
$$

and any $b(S_t)$,

$$
\mathbb E[b(S_t)z_t]=0.
$$

This is the first mitigation to use because it reduces variance without changing expectation.

### Learn the baseline on separate targets

Fit $V_\phi$ to returns or $\lambda$-returns:

$$
L_V(\phi)
=
\mathbb E
\left[
\left(V_\phi(S_t)-\widehat V_t^{\mathrm{target}}\right)^2
\right].
$$

Prevent leakage by:

- computing targets with stop-gradient;
- using held-out or cross-fitted predictions when estimating scientific quantities;
- monitoring value calibration, not only training loss.

### Action-dependent control variates

Subtracting an arbitrary $b(s,a)$ biases the policy gradient because

$$
\mathbb E_{a\sim\pi}
\left[b(s,a)\nabla\log\pi(a\mid s)\right]
$$

need not vanish.

Structured action-dependent baselines can remain unbiased when an analytic correction term is added or when the policy factorizes and the baseline excludes the sampled component appropriately.

The design must show the cancellation explicitly.

### Q-Prop principle

Q-Prop combines:

- an on-policy Monte Carlo residual, preserving correction for critic error;
- a first-order expansion of an off-policy critic as a control variate.

The central idea is not “replace return with Q.” It is “subtract a correlated critic approximation and add back its tractable expectation.”

Implement the exact estimator from the paper; an incomplete pseudo-equation can omit the correction that preserves expectation.

### Reparameterization gradients

For a differentiable stochastic policy

$$
A=f_\theta(S,\varepsilon),
\qquad
\varepsilon\sim p(\varepsilon),
$$

one can differentiate through $f_\theta$ and a differentiable critic:

$$
\nabla_\theta
\mathbb E_\varepsilon
\left[Q(S,f_\theta(S,\varepsilon))\right].
$$

This often has lower variance than a score-function gradient, but it depends directly on critic derivatives and model smoothness.

### Common random numbers

For comparing two policies or hyperparameters in simulation, use matched environment randomness where valid. Paired returns

$$
G_i^{(A)}-G_i^{(B)}
$$

can have lower variance than independent comparisons.

This is an evaluation control variate, not a training theorem.

### Advantage normalization safeguards

If advantages are standardized:

1. log raw advantages;
2. normalize over the intended unit—global batch, task, prompt group, or minibatch;
3. avoid silently changing the unit across implementations;
4. test sensitivity with and without centering;
5. report interactions with clipping and reward scale.

### Gradient clipping

Clip global norm:

$$
g
\leftarrow
 g\min\left(1,\frac{c}{\|g\|}\right).
$$

This prevents a single batch from causing an arbitrarily large parameter step. It biases the stochastic gradient and can hide recurring outliers. Log the pre-clip norm and clipped fraction.

### Larger batches

Larger batches reduce sampling noise only when they add sufficiently independent trajectories. Increasing batch size while holding the number of actors fixed may mostly add correlated timesteps.

Match optimizer learning rate and update count when comparing batch sizes.

---

## 47. GAE, Retrace, and V-Trace

### GAE tuning as critic-trust tuning

$$
\widehat A_t^{\gamma,\lambda}
=
\sum_{l\geq0}
(\gamma\lambda)^l\delta_{t+l}.
$$

Tune $\lambda$ jointly with:

- rollout horizon;
- discount;
- reward sparsity;
- critic architecture;
- value-loss coefficient;
- terminal handling.

Use Monte Carlo comparison on short complete episodes to estimate critic-induced bias.

### Retrace

Retrace constructs a multi-step off-policy return with truncated coefficients.

Let

$$
\rho_t
=
\frac{\pi(A_t\mid S_t)}{b(A_t\mid S_t)}
$$

and

$$
c_t
=
\lambda\min(1,\rho_t).
$$

Define TD residual

$$
\delta_t^Q
=
R_{t+1}
+
\gamma\mathbb E_{a'\sim\pi(\cdot\mid S_{t+1})}
Q(S_{t+1},a')
-
Q(S_t,A_t).
$$

A Retrace target has the form

$$
\boxed{
Q_t^{\mathrm{ret}}
=
Q(S_t,A_t)
+
\sum_{k=t}^{T-1}
\gamma^{k-t}
\left(
\prod_{i=t+1}^{k}c_i
\right)
\delta_k^Q.
}
$$

The empty product for $k=t$ is $1$.

Truncation controls variance while preserving a contraction-style fixed-point property under the method's assumptions.

### Interpreting Retrace coefficients

- if behavior and target agree, $\rho\approx1$ and traces extend;
- if mismatch is large, $c_t$ is capped;
- $\lambda$ controls trace length;
- unsupported actions remain impossible to correct.

### V-trace

V-trace addresses actor-learner policy lag in distributed systems.

Let behavior be $\mu$ and target be $\pi$. Define

$$
\rho_t
=
\min\left(
\bar\rho,
\frac{\pi(A_t\mid X_t)}{\mu(A_t\mid X_t)}
\right),
$$

$$
c_t
=
\min\left(
\bar c,
\frac{\pi(A_t\mid X_t)}{\mu(A_t\mid X_t)}
\right).
$$

The corrected residual is

$$
\delta_t^V
=
\rho_t
\left[
R_{t+1}
+
\gamma V(X_{t+1})
-
V(X_t)
\right].
$$

The target is

$$
\boxed{
v_s
=
V(X_s)
+
\sum_{t=s}^{s+n-1}
\gamma^{t-s}
\left(
\prod_{i=s}^{t-1}c_i
\right)
\delta_t^V.
}
$$

The $\rho$ coefficient controls the immediate correction; $c$ controls trace propagation.

### Policy-lag diagnostics

In distributed training, log:

- actor policy version;
- learner policy version;
- distribution of policy age;
- ratio quantiles by age;
- V-trace coefficient saturation;
- performance by actor lag.

Adding V-trace does not make arbitrarily stale data harmless.

### Choosing among GAE, Retrace, and V-trace

| Setting | Natural choice | Main condition |
|---|---|---|
| fresh on-policy rollouts | GAE | critic and truncation quality |
| replayed off-policy trajectories | Retrace | behavior probabilities and support |
| distributed actor-learner lag | V-trace | logged behavior policy and bounded lag |

---

## 48. Trust Regions, Entropy, and PPO Stabilization

### Trust-region principle

An update should not move the policy so far that the data used to justify it become irrelevant.

TRPO solves approximately

$$
\max_\theta
\mathbb E_t
\left[
\frac{\pi_\theta(A_t\mid S_t)}
{\pi_{\mathrm{old}}(A_t\mid S_t)}
\widehat A_t
\right]
$$

subject to

$$
\mathbb E_t
D_{\mathrm{KL}}
\left(
\pi_{\mathrm{old}}(\cdot\mid S_t)
\|\pi_\theta(\cdot\mid S_t)
\right)
\leq\delta.
$$

The practical constraint is sampled and average, not worst-case over all states.

### PPO stabilization package

PPO-Clip is

$$
L^{\mathrm{CLIP}}
=
\mathbb E_t
\min
\left(
 r_t\widehat A_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\widehat A_t
\right).
$$

A robust implementation adds:

- fresh rollout collection;
- raw-advantage logging;
- target-KL monitoring;
- ratio-tail monitoring;
- clip-fraction monitoring;
- value calibration;
- entropy monitoring;
- gradient clipping;
- early stopping of epochs;
- independent evaluation.

### Target-KL early stopping

After each epoch, estimate

$$
\widehat D_{\mathrm{KL}}
\left(
\pi_{\mathrm{old}}\|\pi_\theta
\right).
$$

Stop reusing the batch if

$$
\widehat D_{\mathrm{KL}}>d_{\mathrm{target}}.
$$

This directly addresses accumulated drift. It does not control unseen states or correct bad advantages.

### Adaptive KL penalty

Optimize

$$
L^{\mathrm{sur}}
-
\beta D_{\mathrm{KL}}.
$$

Adjust $\beta$ based on measured KL. Use positive parameterization such as $\log\beta$.

The controller needs its own stability settings. Aggressive adaptation can oscillate.

### Entropy regularization

Add

$$
\alpha\mathcal H(\pi(\cdot\mid s)).
$$

Possible schedules:

- fixed coefficient;
- linear decay;
- performance-triggered decay;
- target-entropy adaptation.

Monitor actual entropy. The same coefficient can have different effects across action dimensions and reward scales.

### Minimum action variance

For Gaussian policies, constrain

$$
\sigma_\theta(s)\geq\sigma_{\min}.
$$

This preserves exploration but can prevent precise control. Use as a temporary safeguard or stress-test parameter rather than an unexamined default.

### Value clipping

PPO implementations sometimes clip value updates around the old prediction:

$$
V_{\mathrm{clip}}
=
V_{\mathrm{old}}
+
\operatorname{clip}
\left(
V_\theta-V_{\mathrm{old}},
-\epsilon_V,
\epsilon_V
\right).
$$

The value loss uses the worse of clipped and unclipped errors. This limits rapid value changes but can slow correction of a badly wrong critic.

Always log raw value error.

### Separate actor and critic optimization

Mitigations for interference include:

- separate networks;
- separate optimizers;
- different learning rates;
- alternating policy and value phases;
- auxiliary distillation to preserve actor features.

Phasic Policy Gradient separates policy and auxiliary value phases to reduce destructive interference while retaining representation sharing.

### Maximum a Posteriori Policy Optimization

MPO separates policy improvement and projection.

#### E-step

Construct a nonparametric improved action distribution under a KL constraint. A solution has Boltzmann form

$$
q(a\mid s)
\propto
\pi_{\mathrm{old}}(a\mid s)
\exp\left(\frac{Q(s,a)}{\eta}\right).
$$

#### M-step

Fit the parametric policy to $q$ while constraining policy change.

This makes distribution-shift control explicit and separates value-based improvement from policy fitting.

### PPO safeguard pseudocode

```text
for each update:
    collect fresh rollouts from pi_old
    compute raw returns and GAE advantages
    audit terminal and truncation masks
    log raw advantage and critic-error distributions

    optionally normalize advantages once over the full rollout batch

    for epoch in 1, ..., K:
        for minibatch:
            compute log-ratio and ratio
            compute clipped policy objective
            compute value loss and entropy bonus
            backpropagate
            log pre-clip gradient norm
            clip gradient norm
            optimizer step

        compute sampled KL, ratio p95/p99, and clip fraction
        if KL exceeds predeclared target:
            break

    evaluate the current policy on independent episodes
```

### Falsifying the “policy drift” diagnosis

If reducing epochs and enforcing low KL do not change collapse, investigate:

- critic target bias;
- reward bugs;
- environment nonstationarity;
- advantage outliers;
- action scaling;
- insufficient exploration.

A safeguard is useful only when it changes the mechanism it targets.

---

## 49. Replay, Nonstationarity, and Distribution Shift

### Replay-buffer controls

Track for each sample:

- collection time;
- policy version;
- environment version;
- reward-model version;
- priority;
- episode identity;
- recurrent sequence boundaries.

### Buffer-size tradeoff

Large buffer:

- more diversity;
- better rare-event retention;
- older policy mixture;
- more stale reward or dynamics.

Small buffer:

- fresher data;
- less coverage;
- greater temporal correlation;
- catastrophic forgetting of rare events.

Choose buffer size based on environment stationarity and actor update speed, not a universal transition count.

### Age-based sampling

Possible strategies:

- hard maximum age;
- exponential recency weighting;
- stratified fresh-and-old mixture;
- separate rare-event reservoir;
- policy-distance-based filtering.

Recency weighting reduces staleness but can discard useful broad support.

### Prioritized replay safeguards

- log sampling probability and importance weight;
- anneal correction exponent $\beta$ explicitly;
- cap priorities;
- retain some uniform sampling;
- update priorities after learning;
- monitor whether a few transitions dominate updates.

High TD error may indicate learning value, noise, reward bugs, or irreducible stochasticity.

### Recurrent policies

Do not sample isolated timesteps when the hidden state depends on prior context. Sample contiguous sequences and either:

- store the initial hidden state;
- burn in the recurrent network before computing loss;
- reconstruct hidden state from preceding observations.

Shuffling sequences is compatible with preserving within-sequence order.

### Off-policy actor-critic corrections

Methods such as ACER combine replay with truncated importance sampling and bias correction. Distributed methods such as IMPALA use V-trace for policy lag.

Deterministic actor-critic methods rely more strongly on critic generalization because exact action-probability ratios may not be available.

### Target-network schedules

A target update is a low-pass filter. Tune using:

- autocorrelation of target values;
- online-target parameter distance;
- value calibration;
- learning stability;
- adaptation after environment change.

### Multi-agent opponent pools

Maintain:

- current opponents;
- historical checkpoints;
- exploiters or best responses;
- fixed evaluation bots.

Sample from the pool with an explicit distribution. Report cross-play matrices and population composition.

### Reward-model and tool-version shift

For agent or RLHF logs, changing judges or tools alters the environment.

Store raw outputs so they can be rescored. Avoid mixing scalar rewards from incompatible versions without calibration.

---

## 50. Reliable Evaluation and Statistical Reporting

### Separate two questions

1. How good is this fixed trained policy?
2. How reliable is this training method across reruns?

The first needs evaluation episodes. The second needs independent training runs.

### Seed-level summaries

For each seed, compute a predeclared policy summary, such as mean return over $m$ episodes. Then aggregate across seeds.

Show individual seed values, especially when $K$ is small.

### Robust metrics

Report a set rather than one scalar:

- mean;
- median;
- IQM;
- lower-tail or worst-task score;
- performance profile;
- optimality gap.

The metric should match the claim. Safety or reliability claims need tail metrics, not only average score.

### Paired budget-matched comparison

A strong comparison uses:

- same task instances;
- same interaction budget;
- same evaluation episodes or controlled common randomness where valid;
- same checkpoint rule;
- comparable hyperparameter-search budget;
- same model size or separately reported scaling;
- same wall-clock or accelerator budget when claiming efficiency.

Analyze paired differences by task or scenario.

### Power and precision

Before running, specify a smallest effect of practical interest $\Delta$. Use pilot variance to estimate how many independent runs are needed for desired precision or power.

When compute is limited, report that the interval is too wide rather than converting uncertainty into a confident claim.

### Stratified bootstrap protocol

For task-general performance:

1. sample tasks with replacement;
2. sample seed outcomes within each task;
3. compute the aggregate;
4. repeat many times;
5. report percentile or bias-corrected intervals as appropriate.

The exact bootstrap design should be published with code.

### Learning curves

Plot:

- environment steps on one axis;
- wall-clock time on another when relevant;
- median or mean line;
- seed uncertainty band;
- unsmoothed summary points;
- evaluation frequency.

Avoid selecting a smoothing window that visually favors one method.

### Checkpoint protocol

Choose before test evaluation:

- final checkpoint;
- validation-selected checkpoint;
- average of final checkpoints;
- best validation checkpoint with one final blind test.

Report validation and test separately.

### Multiple comparisons

Testing many algorithms, tasks, and metrics increases false discoveries.

Mitigations include:

- predeclared primary metric;
- family-wise or false-discovery adjustment when appropriate;
- replication on held-out tasks;
- reporting all tested variants;
- emphasizing effect sizes and intervals over thresholded significance.

### Evaluation report template

```text
Estimand:
Training budget:
Independent training runs:
Evaluation episodes per run:
Tasks and environment versions:
Checkpoint rule:
Hyperparameter search budget:
Primary metric:
Secondary and tail metrics:
Uncertainty method:
Paired design:
Raw per-seed results location:
```

---

## 51. Reward Hacking and Goodhart Mitigations

### Limit optimization pressure

Use:

- KL constraints;
- smaller policy steps;
- fewer best-of-$N$ candidates;
- early stopping based on held-out quality;
- conservative reward thresholds;
- trust regions around validated data.

This reduces how far the optimizer searches the proxy's error surface. It can also leave genuine improvements unrealized.

### Improve reward validity

- collect comparisons on current-policy outputs;
- stratify labels by task and failure mode;
- use domain experts where needed;
- separate objective dimensions;
- calibrate against human or oracle evaluation;
- adversarially search for reward-model failures;
- preserve a final held-out judge.

### Reward-model ensembles

For rewards $r_1,\ldots,r_K$,

$$
\overline r(x,y)
=
\frac1K\sum_{k=1}^Kr_k(x,y),
$$

$$
u_r(x,y)
=
\operatorname{Std}_k[r_k(x,y)].
$$

A pessimistic reward is

$$
\boxed{
r_{\mathrm{pess}}(x,y)
=
\overline r(x,y)-\alpha\nu_r(x,y).
}
$$

This protects against idiosyncratic disagreement. It does not protect against a shared missing criterion.

### Diverse ensembles

Increase error diversity through:

- different data resamples;
- architectures;
- objectives;
- labeler groups;
- feature subsets;
- training seeds;
- adversarially generated data.

Diversity should be evaluated by error correlation, not assumed from different random initialization.

### Hold-out true-objective gate

Use an evaluator not optimized as reward:

- human panel;
- hidden tests;
- alternative formal verifier;
- red-team suite;
- environment perturbation;
- long-term outcome metric.

A deployment gate can reject policies whose proxy score rises but held-out objective falls.

### Multi-dimensional rewards

Instead of one scalar model, predict components:

$$
r(x,y)
=
\sum_jw_jr_j(x,y).
$$

Report each $r_j$ separately. Changing weights remains a normative choice, but factorization makes tradeoffs and failures visible.

### Distribution-shift detection

Measure how far optimized outputs move from reward-model training data using:

- policy-reference KL;
- embedding distance;
- reward-model ensemble disagreement;
- classifier-based density ratio;
- labeler disagreement;
- out-of-domain prompt slices.

High distance is not proof of failure, but it signals that reward validity needs rechecking.

### Adversarial reward-model evaluation

Generate candidates specifically to maximize reward-model score under constraints. Have humans or a stronger independent evaluator inspect the top-scoring samples.

This tests the regime the policy optimizer will search, not only random held-out pairs.

### Reward tampering

An agent may influence the reward channel itself rather than merely exploit an imperfect proxy.

Examples:

- disabling a sensor;
- changing a log file;
- manipulating a judge prompt;
- choosing which evidence the evaluator sees;
- interfering with a human feedback process.

Mitigations include:

- causal separation of action and reward measurement;
- tamper-evident logging;
- redundant sensors;
- restricted tool permissions;
- independent audits;
- approval-based channels outside agent control.

### Pessimism is not a complete answer

If every reward model omits the same safety dimension, low ensemble disagreement can coexist with severe error. Pessimism only helps where uncertainty estimates detect the weakness.

---

## 52. Practical Mitigation Protocol

## Before training

### Define the objective

- What behavior is desired?
- What scalar or vector reward is implemented?
- Which objective dimensions are held out from optimization?
- What is the deployment distribution?

### Validate the environment

- terminal versus truncation;
- reward sign and scale;
- reset distribution;
- action bounds;
- random and scripted baselines;
- hidden state and observability.

### Define the scientific claim

- sample efficiency;
- final performance;
- robustness;
- compute efficiency;
- safety;
- generalization.

Each claim requires a matching budget and evaluation design.

### Pre-register the diagnosis

Write:

```text
Observed symptom:
Primary causal hypothesis:
Mechanism:
Diagnostic metric:
Falsifying result:
First ablation:
Budget to hold fixed:
```

## During training

### Data

Log:

- state and action coverage;
- success counts;
- replay age;
- policy versions;
- environment or prompt strata.

### Policy

Log:

- entropy or action standard deviation;
- KL;
- ratio tails;
- clip fraction;
- gradient norm;
- update-to-data ratio.

### Critic

Log:

- value versus return;
- TD-error quantiles;
- error by timestep and data density;
- critic disagreement;
- target drift.

### Reward or model

Log:

- component rewards;
- evaluator disagreement;
- predicted-versus-realized plan return;
- model rollout error by horizon;
- held-out objective checks.

### Stop conditions

Predefine conditions such as:

- KL exceeds threshold repeatedly;
- NaNs or invalid actions;
- held-out safety regression;
- reward rises while true objective falls;
- model prediction gap exceeds limit;
- evaluation interval rules out practical improvement.

## After training

Evaluate:

- independent seeds;
- enough episodes per seed;
- fixed and shifted environments;
- per-task and aggregate metrics;
- lower-tail performance;
- final and selected checkpoint according to protocol;
- compute and data budget;
- held-out reward-hacking tests;
- ablations of major mitigations.

### Symptom triage table

| Symptom | Hypothesis | First ablation | Metric to watch |
|---|---|---|---|
| reward jumps then crashes | stale PPO batch | fewer epochs or KL stop | KL by epoch, clip fraction |
| entropy collapses | support loss | larger entropy coefficient | action spread, recovery |
| critic loss low, return poor | biased targets | Monte Carlo comparison | value-return gap |
| Q high on strange actions | support mismatch | behavior constraint | action density, real return |
| OPE interval huge | weight collapse | closer target or FQE | ESS, interval width |
| one seed works | rare exploration | more actors and seeds | success-count distribution |
| model plan score high, real score low | model exploitation | shorter horizon | predicted-real gap |
| reward improves, human quality falls | Goodharting | KL limit and fresh labels | held-out quality |

### Change one causal mechanism at a time

Avoid simultaneously changing learning rate, architecture, reward, batch size, and entropy. Such a run may improve, but it does not identify why.

Use factorial or sequential ablations where feasible.

---

## 53. Open Problems

### Simple policy optimization with stronger guarantees

PPO is easy to implement but its clipping is not a global trust region.

Open question:

> Can a first-order method retain PPO's systems simplicity while providing useful finite-sample policy-drift guarantees under function approximation?

### Advantage normalization theory

Batch standardization interacts with:

- clipping;
- minibatch reuse;
- Adam;
- entropy;
- multi-task reward scale;
- group-relative estimators.

Open question:

> What objective is effectively optimized under common normalization and sampling conventions?

### Calibrated pessimism

Too little pessimism permits extrapolation exploitation. Too much blocks improvement.

Open question:

> Can conservatism be set from validated coverage and uncertainty rather than a global tuned coefficient?

### Reliable uncertainty under shared models

Deep ensembles can agree because they share data and inductive bias.

Open question:

> How can critic, world-model, or reward-model uncertainty be stress-tested against shared blind spots?

### Long-horizon OPE

Trajectory ratios collapse and learned models accumulate error.

Open question:

> Which combinations of partial observability, missing rewards, policy shift, and weak coverage still permit useful partial identification?

### Affordable evaluation

Modern runs are expensive, but few seeds produce weak evidence.

Open question:

> How can adaptive experiment design allocate compute across seeds, tasks, checkpoints, and episodes while preserving valid uncertainty?

### Reward validity under optimization

Static reward-model validation does not measure policy-induced shift.

Open question:

> Can evaluators expose when optimization has entered a regime where their scores are no longer causally connected to intended quality?

### Multi-turn credit assignment

Agent rewards may arrive after thousands of tokens and many tool calls.

Open question:

> Can trajectory-level success be decomposed into robust, non-gameable intermediate feedback without changing the optimal strategy?

---

## 54. Intuition Summary

| Mitigation | Core intuition | Cost to remember |
|---|---|---|
| independent actors | collect genuinely different experience | shared environment biases remain |
| robust metrics | reduce domination by outliers | still report tails and per-task results |
| Double Q | do not select and evaluate with the same noise | residual correlation and pessimism |
| target network | slow the moving target | staleness |
| critic ensemble | expose model-specific disagreement | shared blind spots |
| longer returns | rely less on critic | more reward variance |
| WIS | prevent raw scale of a few weights from dominating | finite-sample bias |
| doubly robust OPE | use a model as a control variate plus correction | model and weights can both fail |
| FQE | replace horizon products with value regression | coverage and approximation bias |
| GAE | tune critic trust and credit horizon | no universal $\lambda$ |
| Retrace/V-trace | truncate off-policy corrections | controlled bias |
| trust region or KL stop | do not outrun rollout evidence | smaller updates |
| entropy | keep alternatives alive | slower exploitation |
| replay age control | reduce policy mismatch | less data reuse |
| pessimistic offline RL | distrust unsupported actions | over-conservatism |
| paired evaluation | remove shared task noise | requires genuine matching |
| reward ensemble | reduce idiosyncratic proxy errors | common missing criteria remain |
| held-out objective | detect optimization of the wrong thing | can itself become overused |

### Final mental model

A trustworthy RL update combines four controls:

$$
\boxed{
\text{trustworthy update}
\approx
\text{variance control}
+
\text{coverage control}
+
\text{critic/reward error control}
+
\text{honest evaluation}.
}
$$

No term can be omitted safely in a difficult problem.

The correct mitigation is not the one with the most sophisticated name. It is the one whose mechanism matches the diagnosed failure, whose new cost is measured, and whose effect survives a falsifying ablation.

---

## Knowledge check

1. For each of bootstrapping, clipping, entropy, and pessimism, state the error it reduces and the cost it introduces.
2. Derive the Double-DQN target and identify the selection and evaluation networks.
3. Explain why the minimum of two critics can trade overestimation for underestimation.
4. Derive the sequential doubly robust estimator from a model baseline plus weighted TD residuals.
5. Compare FQE with trajectory importance sampling.
6. Explain why an arbitrary action-dependent baseline biases a policy gradient.
7. State the roles of $\rho_t$ and $c_t$ in V-trace.
8. Design a budget-matched comparison of PPO with and without target-KL early stopping.
9. Explain why a larger replay buffer can both help and hurt.
10. Distinguish evaluation episodes from independent training seeds.
11. Give an example where a reward-model ensemble has low disagreement but is jointly wrong.
12. Write a pre-registered falsification test for one failure observed in an earlier lab.

## Exercises

### 1. Mitigation matrix

Choose one unstable training run. Build a table with:

- symptom;
- primary hypothesis;
- candidate mitigation;
- expected diagnostic movement;
- new bias or cost;
- falsifying outcome.

Run only the first diagnostic ablation before changing the full system.

### 2. Double-estimator experiment

Construct noisy Q estimates with known true values. Compare:

- single max;
- Double-Q selection/evaluation;
- minimum of two critics;
- mean of an ensemble;
- lower-confidence estimate.

Measure over- and underestimation as noise correlation changes.

### 3. OPE estimator comparison

On a small environment with known target value, compare:

- ordinary IS;
- WIS;
- per-decision IS;
- doubly robust;
- FQE.

Sweep target-policy distance and horizon. Report bias, variance, MSE, ESS, and interval coverage.

### 4. GAE, Retrace, and V-trace implementation

Generate trajectories with controlled policy lag. Implement all three estimators where applicable. Measure target error and variance as clipping thresholds and $\lambda$ vary.

### 5. PPO protocol ablation

Under matched environment interactions and optimizer steps, compare:

- baseline PPO;
- target-KL early stopping;
- fewer epochs;
- separate actor and critic;
- altered entropy schedule.

Use multiple seeds and report KL, clip fraction, critic calibration, and final return.

### 6. Replay-age experiment

Tag every replay sample with policy age. Train critics on:

- all data;
- recent data only;
- stratified fresh/old data;
- age-weighted data.

Measure value error and policy performance by state-action support.

### 7. Reward-hacking defense stack

Create a toy reward model with a known blind spot. Compare:

- unconstrained optimization;
- KL constraint;
- reward ensemble;
- pessimistic ensemble reward;
- held-out objective gate;
- fresh preference data.

Show which defenses detect idiosyncratic error and which fail on shared misspecification.

### 8. Evaluation pre-registration

Before rerunning an experiment, write:

- primary estimand;
- smallest meaningful effect;
- seed count;
- episodes per seed;
- checkpoint rule;
- paired design;
- aggregate metric;
- interval method;
- stopping rule.

Compare the pre-registered conclusion with what would have been claimed from the single best curve.

## Primary readings

### Evaluation and statistical design

- Henderson et al. (2018), **Deep Reinforcement Learning that Matters**.
- Colas et al. (2019), **How Many Random Seeds?**
- Agarwal et al. (2021), **Deep Reinforcement Learning at the Edge of the Statistical Precipice**.
- Patterson et al. (2023), **Empirical Design in Reinforcement Learning**.

### Critic error and offline RL

- van Hasselt et al. (2016), **Deep Reinforcement Learning with Double Q-Learning**.
- Fujimoto, van Hoof, and Meger (2018), **Addressing Function Approximation Error in Actor-Critic Methods**.
- Kumar et al. (2020), **Conservative Q-Learning**.
- Kostrikov, Nair, and Levine (2022), **Implicit Q-Learning**.
- Chen et al. (2021), **Randomized Ensembled Double Q-Learning**.

### Off-policy evaluation

- Jiang and Li (2016), **Doubly Robust Off-Policy Value Evaluation**.
- Thomas and Brunskill (2016), **Data-Efficient Off-Policy Policy Evaluation**.
- Munos et al. (2016), **Safe and Efficient Off-Policy Reinforcement Learning**.
- Espeholt et al. (2018), **IMPALA**.
- Nachum et al. (2019), **DualDICE**.

### Policy optimization

- Schulman et al. (2015), **Trust Region Policy Optimization**.
- Schulman et al. (2016), **Generalized Advantage Estimation**.
- Schulman et al. (2017), **Proximal Policy Optimization Algorithms**.
- Abdolmaleki et al. (2018), **Maximum a Posteriori Policy Optimisation**.
- Cobbe et al. (2021), **Phasic Policy Gradient**.

### Reward hacking

- Amodei et al. (2016), **Concrete Problems in AI Safety**.
- Everitt et al. (2019), **Reward Tampering Problems and Solutions in Reinforcement Learning**.
- Gao et al. (2022), **Scaling Laws for Reward Model Overoptimization**.
- Eisenstein et al. (2023), **Reward Model Ensembles Mitigate but Do Not Eliminate Reward Hacking**.

---

*End of the core rewritten course sequence.*
