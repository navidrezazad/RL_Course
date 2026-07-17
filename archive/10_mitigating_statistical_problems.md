# Part X: Mitigating Statistical Problems in RL

---

## Learning objectives

By the end of this chapter, you should be able to map a diagnosed statistical failure to candidate mitigations, state the bias or coverage cost of each mitigation, design budget-matched comparisons, and report uncertainty at the seed/task level.

**Prerequisites:** Part IX; this chapter assumes the failure modes there rather than redefining every one from scratch.

## Overview

Part IX diagnosed the statistical corner cases:

- RL samples are correlated.
- The policy changes the future data distribution.
- Bootstrapped critics can turn prediction error into policy error.
- Off-policy ratios can explode.
- PPO clipping is useful but not a safety proof.
- Evaluation with too few seeds can create false conclusions.
- Proxy rewards can be optimized past their validity.

This chapter is about mitigation.

The central pattern is:

$$\text{safer RL update} = \text{variance control} + \text{distribution-shift control} + \text{critic-error control} + \text{honest evaluation}$$

No method removes all statistical problems. Every mitigation moves error around:

| Mitigation | Helps with | Costs / risks |
|------------|------------|---------------|
| Bootstrapping | Lower variance | Critic bias |
| Importance sampling | Off-policy correction | Huge variance |
| Ratio clipping | Lower variance | Biased estimator |
| Entropy bonus | Support preservation | Slower exploitation |
| KL penalty | Policy drift control | Can block useful improvement |
| Offline pessimism | Extrapolation control | Over-conservatism |
| More PPO epochs | Better data reuse | Stale-batch overfitting |
| Advantage normalization | Stable gradient scale | Batch-relative distortion |

The practical goal is not to make RL perfectly unbiased. It is to keep bias, variance, support mismatch, and evaluation uncertainty small enough that the update is trustworthy.

---

## 42. A Mitigation Taxonomy

### Plain English

A good RL training system is not just an algorithm. It is a statistical protocol.

For example, PPO is often described by one objective:

$$L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t\right)\right]$$

But practical PPO also depends on:

- Rollout length
- Number of environments
- Advantage estimator
- Advantage normalization
- Value-function training
- Learning rate
- PPO epochs per batch
- Minibatch size
- Entropy coefficient
- KL monitoring
- Gradient clipping
- Evaluation protocol

The loss alone is not the method. The surrounding statistical safeguards are part of the method.

### Problem-to-Mitigation Map

| Statistical problem | Main mitigation families | Key papers |
|---------------------|--------------------------|------------|
| Finite-sample noise and correlation | More independent actors, trajectory-level statistics, robust aggregate metrics | A3C ([arXiv:1602.01783](https://arxiv.org/abs/1602.01783)), IMPALA ([arXiv:1802.01561](https://arxiv.org/abs/1802.01561)), Statistical Precipice ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)) |
| Sparse rewards / rare events | Hindsight relabeling, curiosity, bootstrapped exploration | HER ([arXiv:1707.01495](https://arxiv.org/abs/1707.01495)), Curiosity ([arXiv:1705.05363](https://arxiv.org/abs/1705.05363)), Bootstrapped DQN ([arXiv:1602.04621](https://arxiv.org/abs/1602.04621)) |
| Bootstrapping bias | Double estimators, target networks, ensembles, pessimistic critics | Double DQN ([arXiv:1509.06461](https://arxiv.org/abs/1509.06461)), TD3 ([arXiv:1802.09477](https://arxiv.org/abs/1802.09477)), REDQ ([arXiv:2101.05982](https://arxiv.org/abs/2101.05982)) |
| Off-policy evaluation variance | Per-decision IS, weighted IS, doubly robust OPE, FQE, DICE | DR OPE ([arXiv:1511.03722](https://arxiv.org/abs/1511.03722)), MAGIC ([arXiv:1604.00923](https://arxiv.org/abs/1604.00923)), DualDICE ([arXiv:1906.04733](https://arxiv.org/abs/1906.04733)) |
| Support mismatch / offline extrapolation | Behavior constraints, pessimism, conservative Q-values | BCQ ([arXiv:1812.02900](https://arxiv.org/abs/1812.02900)), BEAR ([arXiv:1906.00949](https://arxiv.org/abs/1906.00949)), CQL ([arXiv:2006.04779](https://arxiv.org/abs/2006.04779)), IQL ([arXiv:2110.06169](https://arxiv.org/abs/2110.06169)) |
| Policy-gradient variance | Baselines, control variates, Q-Prop, SVRPG, advantage normalization | GAE ([arXiv:1506.02438](https://arxiv.org/abs/1506.02438)), Q-Prop ([arXiv:1611.02247](https://arxiv.org/abs/1611.02247)), SVRPG ([arXiv:1806.05618](https://arxiv.org/abs/1806.05618)) |
| Policy drift | Trust regions, KL penalties, entropy regularization | TRPO ([arXiv:1502.05477](https://arxiv.org/abs/1502.05477)), PPO ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)), SAC ([arXiv:1801.01290](https://arxiv.org/abs/1801.01290)) |
| Replay staleness | Target networks, replay age control, off-policy corrections | DQN ([arXiv:1312.5602](https://arxiv.org/abs/1312.5602)), PER ([arXiv:1511.05952](https://arxiv.org/abs/1511.05952)), ACER ([arXiv:1611.01224](https://arxiv.org/abs/1611.01224)), IMPALA ([arXiv:1802.01561](https://arxiv.org/abs/1802.01561)) |
| Seed sensitivity | Multiple seeds, bootstrap CIs, IQM, performance profiles | Deep RL That Matters ([arXiv:1709.06560](https://arxiv.org/abs/1709.06560)), How Many Seeds? ([arXiv:1806.08295](https://arxiv.org/abs/1806.08295)), Statistical Precipice ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)) |
| Reward hacking / Goodharting | KL constraints, reward-model ensembles, pessimism, hold-out eval | Concrete Problems ([arXiv:1606.06565](https://arxiv.org/abs/1606.06565)), Reward Overoptimization ([arXiv:2210.10760](https://arxiv.org/abs/2210.10760)), RM Ensembles ([arXiv:2312.09244](https://arxiv.org/abs/2312.09244)) |
| PPO-specific instability | KL early stopping, fewer epochs, value clipping, implementation audits | Implementation Matters ([arXiv:2005.12729](https://arxiv.org/abs/2005.12729)), What Matters in On-Policy RL? ([arXiv:2006.05990](https://arxiv.org/abs/2006.05990)), Truly PPO ([arXiv:1903.07940](https://arxiv.org/abs/1903.07940)) |

### Theory vs. Heuristic

Some tools have clean theoretical justification:

- State-only policy-gradient baselines preserve unbiasedness.
- TRPO has approximate monotonic-improvement motivation under KL constraints.
- Doubly robust OPE is justified under support/model assumptions.
- Retrace and V-trace have truncated off-policy correction analyses.
- Conservative offline RL has explicit coverage/pessimism arguments.

Other tools are mostly empirical stabilizers:

- PPO clipping
- Advantage normalization
- Reward normalization
- Value clipping
- Entropy schedules
- Target-network update schedules
- Replay-buffer sizing
- PPO/RLHF implementation details

These empirical stabilizers are often essential. They are just not complete statistical guarantees.

![Mitigation taxonomy organized as four linked decisions: diagnose the statistical failure, choose an intervention, state the new cost or bias introduced by that intervention, and verify the mechanism with targeted diagnostics. Rows cover dependence, critic error, support/drift, and proxy/evaluation error.](figures/10_mitigation_taxonomy.png)

---

## 43. Finite-Sample Noise and Correlated Trajectories

### Plain English

If rollout timesteps are strongly correlated, collecting more consecutive timesteps may not buy as much information as expected.

The effective sample size approximation from Part IX was:

$$n_{\text{eff}} = \frac{n}{1 + 2\sum_{k=1}^{\infty}\rho_k}$$

The simplest mitigation is not clever math. It is more independent sources of data.

### Independent Rollout Sources

Use:

- More independently seeded environments
- More randomized initial states
- More diverse task instances
- More independent training seeds
- More evaluation episodes
- More opponent snapshots in self-play

A3C (Mnih et al., [arXiv:1602.01783](https://arxiv.org/abs/1602.01783)) used parallel actor-learners to decorrelate experience and stabilize deep RL. IMPALA (Espeholt et al., [arXiv:1802.01561](https://arxiv.org/abs/1802.01561)) scaled this idea further with many actors feeding a central learner, while correcting actor-learner policy lag with V-trace.

### Important Caveat

Parallel environments reduce short-range temporal correlation.

They do not make the whole dataset iid.

If all environments share the same simulator bug, reward misspecification, curriculum, or narrow reset distribution, more parallelism just gives more correlated evidence.

![One long rollout versus several independently reset rollout sources: both contain 64 transitions, but the single trajectory contains long blocks of similar state information, whereas parallel environments expose the learner to more distinct initial conditions and trajectory histories. Shuffling the left-hand samples would change their order, not their dependence.](figures/10_independent_rollouts.png)

### Trajectory-Level Statistics

For reporting, aggregate over:

- Episodes
- Training seeds
- Environment variants
- Tasks
- Checkpoints, if checkpoint selection is part of the method

Do not bootstrap over raw timesteps as if they were iid.

Agarwal et al. ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)) argue for robust aggregate metrics such as interquartile mean (IQM), stratified bootstrap confidence intervals, and performance profiles. Henderson et al. ([arXiv:1709.06560](https://arxiv.org/abs/1709.06560)) and Colas et al. ([arXiv:1806.08295](https://arxiv.org/abs/1806.08295)) emphasize reproducibility, multiple seeds, and statistical power analysis.

### Sparse Rewards and Rare Events

Sometimes the problem is not only variance, but lack of informative events.

Mitigation methods include:

| Method | Core idea | Paper |
|--------|-----------|-------|
| Hindsight Experience Replay | Relabel failed trajectories as successes for achieved goals | Andrychowicz et al., [arXiv:1707.01495](https://arxiv.org/abs/1707.01495) |
| Curiosity / intrinsic motivation | Reward prediction error or novelty | Pathak et al., [arXiv:1705.05363](https://arxiv.org/abs/1705.05363) |
| Bootstrapped exploration | Use randomized value heads for temporally extended exploration | Osband et al., [arXiv:1602.04621](https://arxiv.org/abs/1602.04621) |

These methods do not make statistics magically clean. They change the data collection process so informative events happen more often.

### Practical Diagnostics

| Diagnostic | What to look for |
|------------|------------------|
| Reward autocorrelation | Long positive tails mean low effective sample size |
| Advantage autocorrelation | Correlated updates may overcount evidence |
| Per-episode return histogram | Rare successes or heavy tails |
| Seed-level variance | Whether the method is reliable or just lucky |
| State visitation diversity | Whether more data is genuinely different |

---

## 44. Critic Error and Bootstrapping Bias

### Plain English

The critic is not just a predictor. In actor-critic methods, it shapes the actor's update.

If the critic is wrong in a way the actor can exploit, the actor may chase critic artifacts instead of real return.

This is especially dangerous in continuous control and offline RL, where the actor can propose actions far from the data.

### Double Estimators

The max over unbiased noisy Q estimates creates positive selection bias:

$$\mathbb{E}[\max_a \hat{Q}(s,a)] \geq \max_a Q(s,a)$$

Double DQN reduces overestimation by using one network to select the action and another to evaluate it:

$$Y_t=R_{t+1}+\gamma(1-d_{t+1})Q_{\bar\theta}\left(S_{t+1},\arg\max_{a'}Q_\theta(S_{t+1},a')\right).$$

Key paper: van Hasselt et al., Double DQN, [arXiv:1509.06461](https://arxiv.org/abs/1509.06461).

### Clipped Double Q in TD3

TD3 uses two critics and takes the smaller target:

$$Y_t=R_{t+1}+\gamma(1-d_{t+1})\min_{i=1,2}Q_{\bar\phi_i}(S_{t+1},\tilde A_{t+1}).$$

with:

$$\tilde{A}_{t+1} = \pi_{\bar{\theta}}(S_{t+1}) + \epsilon$$

where $\epsilon$ is clipped target-policy smoothing noise.

TD3 combines:

- Clipped double Q-learning
- Delayed actor updates
- Target-policy smoothing
- Target networks

Key paper: Fujimoto et al., [arXiv:1802.09477](https://arxiv.org/abs/1802.09477).

The statistical idea: prevent the actor from exploiting narrow, noisy Q peaks.

![Double-estimator mechanisms: maximizing one noisy critic selects positive estimation error (left); Double DQN uses the online network for action selection and a separate target network for evaluation (center); TD3 takes the minimum of two critics so idiosyncratic value spikes are not attractive to the actor (right). These controls can trade overestimation for pessimism.](figures/10_double_q_pessimism.png)

### Target Networks and Averaging

DQN uses a target network:

$$Y_t=R_{t+1}+\gamma(1-d_{t+1})\max_{a'}Q_{\bar\theta}(S_{t+1},a').$$

where $\bar{\theta}$ is updated more slowly than $\theta$.

This slows the moving-target problem. But the update frequency is a hyperparameter:

- Too fast: target moves with the online network
- Too slow: target becomes stale

Averaged-DQN (Anschel et al., [arXiv:1611.01929](https://arxiv.org/abs/1611.01929)) averages past Q estimates to reduce target variance.

### Ensembles and Pessimistic Aggregation

Critic ensembles provide disagreement and can reduce single-network hallucination. Disagreement is not automatically calibrated epistemic uncertainty: shared data, architecture, initialization, and optimization can produce shared blind spots.

A generic ensemble target is:

$$Y_t = R_{t+1} + \gamma \operatorname{Agg}\{Q_{\bar{\phi}_1}(S_{t+1},A'),\ldots,Q_{\bar{\phi}_K}(S_{t+1},A')\}$$

where $\operatorname{Agg}$ may be:

- Minimum
- Clipped minimum
- Lower quantile
- Truncated average
- Random subset minimum

Examples:

| Method | Mitigation |
|--------|------------|
| REDQ ([arXiv:2101.05982](https://arxiv.org/abs/2101.05982)) | Ensemble critics with randomized in-target minimization |
| TQC ([arXiv:2005.04269](https://arxiv.org/abs/2005.04269)) | Distributional critics plus truncation of high quantiles |
| SAC variants | Entropy-regularized stochastic actors with double critics |

More pessimism reduces overestimation, but can underexploit real high-value actions.

### Offline Critic Pessimism

Offline RL makes bootstrapping bias worse because Bellman backups can query unseen actions.

Mitigations:

| Method | Core idea | Paper |
|--------|-----------|-------|
| BCQ | Restrict candidate actions toward data-supported actions | [arXiv:1812.02900](https://arxiv.org/abs/1812.02900) |
| BEAR | Constrain learned policy to stay near behavior support | [arXiv:1906.00949](https://arxiv.org/abs/1906.00949) |
| CQL | Penalize high Q-values on out-of-distribution actions | [arXiv:2006.04779](https://arxiv.org/abs/2006.04779) |
| TD3+BC | Add behavior-cloning regularization to TD3 actor | [arXiv:2106.06860](https://arxiv.org/abs/2106.06860) |
| IQL | Avoid querying unseen actions by expectile value learning and advantage-weighted BC | [arXiv:2110.06169](https://arxiv.org/abs/2110.06169) |
| SPIBB | Safe policy improvement with baseline bootstrapping | [arXiv:1712.06924](https://arxiv.org/abs/1712.06924) |

Teaching line:

> Critic error is not just prediction error; in actor-critic, critic error is optimization bait.

---

## 45. Off-Policy Evaluation and Support Mismatch

### Plain English

Off-policy evaluation asks:

> How good is target policy $\pi$ using data from behavior policy $b$?

The core obstacle is support:

$$b(a \mid s) = 0, \quad \pi(a \mid s) > 0$$

If the behavior policy never tried the action, the data alone cannot tell us whether it is good.

### Importance Sampling Diagnostics

Trajectory importance sampling uses:

$$\rho(\tau) = \prod_{t=0}^{T-1}\frac{\pi(A_t \mid S_t)}{b(A_t \mid S_t)}$$

A required diagnostic is the effective sample size of weights:

$$ESS = \frac{\left(\sum_{i=1}^N \rho_i\right)^2}{\sum_{i=1}^N \rho_i^2}$$

If $ESS$ is small, the estimate is dominated by a few trajectories.

### Weighted and Truncated IS

Weighted/self-normalized importance sampling:

$$\hat{V}_{WIS} = \frac{\sum_i \rho_i G_i}{\sum_i \rho_i}$$

usually lowers variance but introduces finite-sample bias.

Truncated importance sampling:

$$\bar{\rho}_t = \min(c,\rho_t)$$

also lowers variance but changes the estimator.

Teaching point:

> Clipping ratios is not free stability. It trades variance for bias.

### Doubly Robust OPE

Doubly robust estimators combine:

- A model or value estimate
- Importance-sampling corrections

Stylized one-step form:

$$\hat{V}_{DR} = \hat{V}(S_0) + \rho_0\left(R_1 + \gamma \hat{V}(S_1) - \hat{Q}(S_0,A_0)\right)$$

In sequential settings, the recursion continues over the trajectory.

Key papers:

- Jiang and Li, Doubly Robust Off-policy Value Evaluation, [arXiv:1511.03722](https://arxiv.org/abs/1511.03722)
- Thomas and Brunskill, Data-Efficient OPE / MAGIC, [arXiv:1604.00923](https://arxiv.org/abs/1604.00923)

DR can reduce variance when the model is good, while remaining unbiased under the right conditions. If both the model and weights are poor, it can still fail.

### Marginalized and Density-Ratio Methods

Instead of multiplying action ratios over entire trajectories, marginalized IS and DICE-style methods estimate state-action occupancy ratios:

$$w(s,a) = \frac{d^\pi(s,a)}{d^b(s,a)}$$

This can reduce horizon-dependent variance.

Representative papers:

- Marginalized IS, Xie et al., [arXiv:1906.03393](https://arxiv.org/abs/1906.03393)
- DualDICE, Nachum et al., [arXiv:1906.04733](https://arxiv.org/abs/1906.04733)
- GenDICE, Zhang et al., [arXiv:2002.09072](https://arxiv.org/abs/2002.09072)
- CoinDICE, Dai et al., [arXiv:2010.11652](https://arxiv.org/abs/2010.11652)

### Fitted Q Evaluation

Fitted Q Evaluation (FQE) learns a value function for a fixed policy from offline data:

$$\hat{Q}_{k+1}\leftarrow\arg\min_Q\sum_{(s,a,r,s',d)\in\mathcal D}\left(Q(s,a)-[r+\gamma(1-d)\mathbb E_{a'\sim\pi(\cdot|s')}\hat Q_k(s',a')]\right)^2.$$

It avoids explicit trajectory-ratio products, but depends on function approximation and coverage.

Key papers include minimax and differentiable FQE analyses such as Duan and Wang ([arXiv:2002.09516](https://arxiv.org/abs/2002.09516)) and Zhang et al. ([arXiv:2202.04970](https://arxiv.org/abs/2202.04970)).

![Schematic OPE estimator tradeoff map: ordinary and weighted importance sampling depend strongly on trajectory weights; doubly robust estimators combine weights with a learned model; occupancy-ratio methods replace trajectory products with density-ratio estimation; and FQE relies most strongly on learned values. Every method still needs coverage or additional identifying assumptions.](figures/10_ope_estimator_tradeoffs.png)

### Practical Checklist

Before trusting OPE, report:

- Behavior policy, if known
- Target policy
- Support diagnostics
- Weight quantiles
- ESS
- Horizon
- Whether ratios were clipped
- Model class for FQE/DR
- Confidence intervals
- Sensitivity to clipping thresholds

---

## 46. Policy-Gradient Variance Reduction

### Plain English

Policy-gradient estimators are noisy because they multiply:

$$\nabla_\theta \log \pi_\theta(A_t \mid S_t)$$

by a sampled return or advantage.

Variance reduction removes parts of the learning signal that do not help distinguish good actions from bad actions.

### State-Only Baselines

Subtracting any state-only baseline does not bias the policy gradient:

$$\mathbb{E}_\pi[b(S_t)\nabla_\theta \log \pi_\theta(A_t \mid S_t)] = 0$$

So:

$$\nabla_\theta J(\theta)=\mathbb{E}_\pi[(G_t-b(S_t))\nabla_\theta\log\pi_\theta(A_t\mid S_t)]$$

This is one of the cleanest theoretical results in policy-gradient methods.

### Action-Dependent Baselines

State-only baselines are not the only possible control variates. Action-dependent baselines can also be unbiased if constructed carefully.

Wu et al. ([arXiv:1803.07246](https://arxiv.org/abs/1803.07246)) study action-dependent factorized baselines for variance reduction.

The teaching distinction:

- Arbitrary action-dependent subtraction can bias the gradient.
- Structured action-dependent control variates can be unbiased.

### Q-Prop

Q-Prop uses a first-order Taylor expansion of an off-policy critic as a control variate while retaining an on-policy residual correction. The exact estimator depends on the reparameterized policy and critic derivative; a vague pseudo-equation can hide the cancellation, so consult the paper's estimator before implementation. The teaching idea is to reduce variance without replacing the on-policy signal entirely with the critic.

Key paper: Gu et al., [arXiv:1611.02247](https://arxiv.org/abs/1611.02247).

### Trajectory-Wise and SVRG-Style Control Variates

Other variance-reduction methods borrow ideas from stochastic optimization:

| Method | Idea | Paper |
|--------|------|-------|
| Trajectory-wise control variates | Build control variates over full trajectories | Cheng et al., [arXiv:1908.03263](https://arxiv.org/abs/1908.03263) |
| SVRPG | Stochastic variance-reduced policy gradient | Papini et al., [arXiv:1806.05618](https://arxiv.org/abs/1806.05618) |
| ACKTR | Natural-gradient-style actor-critic approximation | Wu et al., [arXiv:1708.05144](https://arxiv.org/abs/1708.05144) |

These methods are useful for teaching because they connect RL variance reduction to standard estimator design.

### Advantage Normalization

Many PPO implementations use:

$$\tilde{A}_t = \frac{\hat{A}_t - \mu_A}{\sigma_A + \epsilon}$$

This stabilizes gradient scale and optimizer behavior.

But it is heuristic:

- It changes the batch-relative weighting of samples.
- It can change signs relative to the batch mean.
- It interacts with PPO clipping and entropy bonuses.
- It makes the update depend on other samples in the batch.

Teaching line:

> State-only baselines have a clean unbiasedness proof. Batch advantage normalization is a practical stabilizer, not the same theorem.

---

## 47. GAE, Retrace, and V-Trace

### Plain English

GAE controls the trust placed in the critic.

Retrace and V-trace extend the same idea to off-policy or distributed settings, using truncated corrections to control variance.

### GAE Recap

GAE uses:

$$\hat{A}_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}$$

where:

$$\delta_t = R_{t+1}+\gamma \hat{V}(S_{t+1})-\hat{V}(S_t)$$

The effective horizon is:

$$H_{GAE} \approx \frac{1}{1-\gamma\lambda}$$

Key paper: Schulman et al., [arXiv:1506.02438](https://arxiv.org/abs/1506.02438).

### How to Tune Lambda

Lower $\lambda$:

- Lower variance
- More dependence on critic correctness
- Often good for dense rewards and accurate critics

Higher $\lambda$:

- More sampled-return information
- Less one-step critic bias
- Higher variance
- Often useful for sparse or delayed rewards

Do not tune $\lambda$ alone. Tune it with:

- Rollout length
- Discount factor
- Value-loss coefficient
- Critic architecture
- Reward normalization
- Time-limit handling

### Retrace

Retrace uses truncated importance weights for off-policy multi-step returns.

A simplified form:

$$Q^{ret}_t = Q(S_t,A_t) + \sum_{k=t}^{T-1}\gamma^{k-t}\left(\prod_{i=t+1}^{k} c_i\right)\delta_k Q$$

where:

$$c_i = \lambda \min\left(1,\frac{\pi(A_i|S_i)}{b(A_i|S_i)}\right)$$

Key paper: Munos et al., Safe and Efficient Off-Policy RL, [arXiv:1606.02647](https://arxiv.org/abs/1606.02647).

Retrace's lesson: truncate ratios to control variance, but preserve enough correction to make off-policy data useful.

### V-Trace

V-trace corrects policy lag in distributed actor-learner systems such as IMPALA.

Stylized target:

$$v_s = V(x_s) + \sum_{t=s}^{s+n-1}\gamma^{t-s}\left(\prod_{i=s}^{t-1}c_i\right)\rho_t\left(r_t+\gamma V(x_{t+1})-V(x_t)\right)$$

with clipped weights:

$$\rho_t = \min(\bar{\rho}, \frac{\pi(a_t|x_t)}{\mu(a_t|x_t)}), \quad c_t = \min(\bar{c}, \frac{\pi(a_t|x_t)}{\mu(a_t|x_t)})$$

Key paper: IMPALA, [arXiv:1802.01561](https://arxiv.org/abs/1802.01561).

![Retrace and V-trace correction mechanisms: clipped coefficients cap the influence of large importance ratios (left), while an actor-learner sequence shows how per-step coefficients prevent a single policy-lag mismatch from exploding through a multi-step trace (right). Truncation controls variance at the cost of bias.](figures/10_retrace_vtrace.png)

### Practical Diagnostics

- Compare GAE advantages to Monte Carlo returns on short episodes.
- Track value error by timestep.
- Sweep $\lambda$ and rollout length together.
- Monitor off-policy ratio distributions for Retrace/V-trace.
- Check whether clipping thresholds make ESS reasonable.

---

## 48. Trust Regions, Entropy, and PPO Stabilization

### Plain English

Policy optimization fails when the new policy moves too far from the data that justified the update.

Trust regions, KL penalties, entropy bonuses, and PPO clipping all try to preserve overlap between the policy that collected data and the policy being trained.

### TRPO

TRPO optimizes a surrogate objective subject to a KL constraint:

$$\max_\theta \mathbb{E}_t\left[\frac{\pi_\theta(A_t|S_t)}{\pi_{\theta_{\text{old}}}(A_t|S_t)}\hat{A}_t\right]$$

subject to:

$$\mathbb{E}_t[D_{KL}(\pi_{\theta_{\text{old}}}(\cdot|S_t)\|\pi_\theta(\cdot|S_t))]\leq \delta$$

Key paper: Schulman et al., [arXiv:1502.05477](https://arxiv.org/abs/1502.05477).

TRPO has a clearer approximate trust-region story than PPO, but practical neural TRPO still uses approximations: sampled KL, estimated advantages, conjugate gradient, and line search.

### PPO

PPO-Clip replaces the hard constraint with clipping:

$$L^{CLIP}(\theta) = \mathbb{E}_t\left[\min(r_t(\theta)\hat{A}_t,\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t)\right]$$

Key paper: Schulman et al., [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

PPO is simple and effective, but clipping only limits the sampled-action surrogate. It does not guarantee small KL everywhere.

Relevant critiques and refinements:

- Truly PPO, [arXiv:1903.07940](https://arxiv.org/abs/1903.07940)
- Revisiting Design Choices in PPO, [arXiv:2009.10897](https://arxiv.org/abs/2009.10897)
- Implementation Matters in Deep Policy Gradients, [arXiv:2005.12729](https://arxiv.org/abs/2005.12729)
- What Matters in On-Policy RL?, [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)

### Entropy Regularization

Entropy regularization encourages stochastic policies:

$$J(\pi) = \mathbb{E}\left[\sum_t \gamma^t(R_{t+1} + \alpha \mathcal{H}(\pi(\cdot|S_t)))\right]$$

It preserves action support and helps exploration.

Soft Actor-Critic (SAC) turns this into a central objective and adapts entropy-regularized actor-critic to continuous control. Key papers: [arXiv:1801.01290](https://arxiv.org/abs/1801.01290) and [arXiv:1812.05905](https://arxiv.org/abs/1812.05905).

### Maximum a Posteriori Policy Optimization

MPO frames policy improvement as a constrained inference/update problem. It separates:

- An E-step that improves an action distribution under a KL constraint
- An M-step that fits the parametric policy

Key paper: Abdolmaleki et al., [arXiv:1806.06920](https://arxiv.org/abs/1806.06920).

This is another way to teach policy updates as distribution-shift-controlled estimation.

### PPO Failure Mitigations

| PPO failure | Mitigation | Status |
|-------------|------------|--------|
| KL spike | Target-KL early stopping, lower LR, fewer epochs | Empirical stabilizer |
| Stale-batch overfitting | Fewer epochs, larger/more diverse rollouts | Empirical |
| Advantage outliers | Advantage clipping/normalization, inspect raw advantages | Heuristic |
| Entropy collapse | Entropy bonus or schedule, action std floor | Empirical |
| Critic interference | Separate networks, PPG, value-loss tuning | Empirical |
| Reward-scale sensitivity | Reward normalization, PopArt | Empirical / theory-lite |
| Gradient explosion | Gradient clipping, optimizer tuning | Empirical |

Phasic Policy Gradient (PPG, [arXiv:2009.04416](https://arxiv.org/abs/2009.04416)) separates policy and value phases to reduce destructive interference between actor and critic learning.

### PPO With Statistical Safeguards

```text
for each update:
    collect rollouts from pi_old
    compute raw returns and raw GAE advantages
    log advantage percentiles and value errors
    normalize advantages for optimization, if desired

    for epoch in PPO_epochs:
        for minibatch in rollout_batch:
            compute ratio r_t = pi_theta(a|s) / pi_old(a|s)
            compute clipped surrogate
            add value loss and entropy bonus
            clip gradients
            update theta

        estimate KL(pi_old || pi_theta)
        log clip fraction and ratio p95/p99
        if KL > target_KL:
            stop PPO epochs early

    evaluate periodically on independent episodes and seeds
```

This does not make PPO theoretically safe. It adds monitors that detect when the empirical approximation has left its useful regime.

![PPO as a monitored protocol rather than one loss: diverse rollout collection feeds advantage and critic estimation, repeated minibatch epochs, and a changed policy. Data, critic, update, and policy guardrails monitor coverage, value calibration, ratio tails, clip fraction, KL, entropy, and action spread.](figures/10_ppo_safeguards.png)

---

## 49. Replay, Nonstationarity, and Distribution Shift

### Plain English

Replay buffers solve one statistical problem and create another.

They break short-range correlation and improve sample reuse, but they train on a mixture of old policies:

$$\mu_{\mathcal{D}}(s,a) \approx \sum_i w_i d_{\pi_i}(s)\pi_i(a|s)$$

The learner may be optimizing the current policy $\pi_\theta$ using critic targets from a stale behavior mixture.

### Replay Buffer Controls

Mitigations:

- Track sample age.
- Track policy version.
- Limit buffer size in nonstationary tasks.
- Use prioritization carefully.
- Rebalance rare but important transitions.
- Avoid training recurrent policies on shuffled single timesteps.

Prioritized Experience Replay (Schaul et al., [arXiv:1511.05952](https://arxiv.org/abs/1511.05952)) samples transitions with high TD error more often. This can improve learning efficiency, but it changes the sampling distribution and requires correction weights.

### Off-Policy Actor-Critic Corrections

ACER (Wang et al., [arXiv:1611.01224](https://arxiv.org/abs/1611.01224)) combines experience replay with actor-critic updates, truncated importance sampling, and bias correction.

IMPALA ([arXiv:1802.01561](https://arxiv.org/abs/1802.01561)) addresses distributed actor-learner policy lag with V-trace.

DDPG ([arXiv:1509.02971](https://arxiv.org/abs/1509.02971)), TD3 ([arXiv:1802.09477](https://arxiv.org/abs/1802.09477)), and SAC ([arXiv:1801.01290](https://arxiv.org/abs/1801.01290)) use replay with off-policy actor-critic updates, relying on critic learning and regularization to manage mismatch.

### Target Network Nonstationarity

Target networks slow target drift, but introduce stale targets.

Hard update:

$$\bar{\theta} \leftarrow \theta \quad \text{every } C \text{ steps}$$

Soft update:

$$\bar{\theta} \leftarrow \tau \theta + (1-\tau)\bar{\theta}$$

Small $\tau$ means stable but stale. Large $\tau$ means responsive but less stable.

### Multi-Agent and Self-Play

In self-play or multi-agent RL, the environment is nonstationary from each learner's perspective.

Mitigations:

- Evaluate against fixed opponent snapshots.
- Maintain opponent pools.
- Separate training opponents from evaluation opponents.
- Track exploitability or win-rate matrices, not only latest-opponent win rate.

---

## 50. Reliable Evaluation and Statistical Reporting

### Plain English

Evaluation is itself an estimator.

If the evaluation protocol is noisy, the reported improvement may be noise.

### Seeds

With $K$ training seeds and returns $R_1,\ldots,R_K$:

$$\bar{R} = \frac{1}{K}\sum_{i=1}^K R_i$$

and a rough 95% confidence interval is:

$$\bar{R} \pm t_{K-1,0.975}\frac{s}{\sqrt{K}}$$

But with $K=3$ or $K=5$, this interval is often wide. Choose $K$ using expected run-to-run variance and the precision or power required for the main claim; no fixed seed count is universally sufficient.

### Robust Aggregate Metrics

Agarwal et al. recommend reporting more than a mean:

| Metric | Why useful |
|--------|------------|
| Median | Less sensitive to outlier tasks |
| Interquartile mean | Robust but still uses much of the data |
| Optimality gap | Measures distance from best-known score |
| Performance profile | Shows distribution over score thresholds |
| Stratified bootstrap CI | Gives uncertainty over tasks/seeds |

### Paired Comparisons

When comparing two algorithms, use matched evaluation settings:

- Same task suite
- Same evaluation seeds when possible
- Same number of episodes
- Same checkpoint selection rule
- Same compute budget

Paired bootstrap over matched tasks and common evaluation episodes can be more informative than comparing unrelated means. Merely using the same integer training seed across two implementations does not guarantee meaningful pairing unless it creates controlled common randomness.

![Reliable evaluation hierarchy: held-out tasks contain paired method comparisons across independent training seeds, and aggregation happens at the task/seed level rather than over raw timesteps (left). Individual paired differences expose task heterogeneity before a robust aggregate and stratified bootstrap interval compress the result (right, illustrative data).](figures/10_evaluation_protocol.png)

### Reporting Checklist

Report:

- Training seeds
- Evaluation episodes per seed
- Environment versions
- Hyperparameter search space
- Validation vs. test split
- Whether score is final, best, or average checkpoint
- Smoothing window for plots
- Individual seed curves or seed bands
- Confidence intervals
- Compute budget

Key papers:

- Henderson et al., Deep RL That Matters, [arXiv:1709.06560](https://arxiv.org/abs/1709.06560)
- Colas et al., How Many Random Seeds?, [arXiv:1806.08295](https://arxiv.org/abs/1806.08295)
- Agarwal et al., Statistical Precipice, [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)
- Patterson et al., Empirical Design in RL, [arXiv:2304.01315](https://arxiv.org/abs/2304.01315)

---

## 51. Reward Hacking and Goodhart Mitigations

### Plain English

If the true objective is $U(\tau)$ and the observed reward is:

$$R(\tau) = U(\tau) + \epsilon(\tau)$$

then stronger optimization may select trajectories where $\epsilon(\tau)$ is unusually positive.

Mitigation means limiting optimization pressure, improving reward validity, or detecting proxy exploitation.

### Hold-Out True-Objective Evaluation

Always maintain evaluations that are not directly optimized:

- Human review
- Hidden test cases
- Held-out tasks
- Alternative reward models
- Environment variants
- Safety-specific checks
- Regression tests for known reward hacks

This does not solve reward hacking, but it detects some failures before deployment.

### KL Constraints in RLHF

RLHF commonly uses:

$$\max_\theta \mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r_\phi(x,y)] - \beta D_{KL}(\pi_\theta(\cdot|x)\|\pi_{\text{ref}}(\cdot|x))$$

The KL penalty limits how far optimization moves away from the reference policy.

This can slow reward-model overoptimization, but it does not prove alignment with true utility.

Relevant papers:

- Ziegler et al., [arXiv:1909.08593](https://arxiv.org/abs/1909.08593)
- Bai et al., [arXiv:2204.05862](https://arxiv.org/abs/2204.05862)
- Gao et al., Scaling Laws for Reward Model Overoptimization, [arXiv:2210.10760](https://arxiv.org/abs/2210.10760)

### Reward-Model Ensembles

Reward-model ensembles reduce idiosyncratic proxy errors:

$$r_{\text{ens}}(x,y) = \frac{1}{K}\sum_{k=1}^K r_{\phi_k}(x,y)$$

Uncertainty can be estimated by disagreement:

$$u(x,y) = \operatorname{Std}_k[r_{\phi_k}(x,y)]$$

Then optimize a pessimistic reward:

$$r_{\text{pess}}(x,y) = r_{\text{ens}}(x,y) - \alpha u(x,y)$$

Reward-model ensembles mitigate but do not eliminate reward hacking when the models share systematic errors. See Eisenstein et al., [arXiv:2312.09244](https://arxiv.org/abs/2312.09244).

### Pessimistic Reward Models

Pessimistic reward modeling tries to lower-bound reward where the model is uncertain or likely to be exploited.

This is analogous to conservative Q-learning: when the estimator is unreliable, prefer pessimism.

Example paper: Learning a Pessimistic Reward Model in RLHF, [arXiv:2505.20556](https://arxiv.org/abs/2505.20556).

![Reward-hacking defense pipeline: policy proposals are scored by an ensemble, disagreement supplies a pessimism penalty, and a KL term limits optimization pressure. A separate held-out true-objective gate—human review, hidden tests, or alternate judges—is not optimized as reward and can reject shared reward-model errors or novel hacks.](figures/10_reward_hacking_defenses.png)

### Reward Tampering and Causal Design

Reward hacking can include tampering with the reward channel itself.

Everitt et al. ([arXiv:1908.04734](https://arxiv.org/abs/1908.04734)) formalize reward tampering using causal influence diagrams. Amodei et al. ([arXiv:1606.06565](https://arxiv.org/abs/1606.06565)) frame reward hacking, side effects, scalable supervision, safe exploration, and distribution shift as practical AI safety problems.

Teaching line:

> Reward hacking is not an optimization bug. It is what optimization does when the proxy is incomplete.

---

## 52. Practical Mitigation Protocol

### Before Training

Check:

- Is the reward aligned with the real objective?
- Are terminations and truncations handled correctly?
- Are reset distributions diverse enough?
- Is there a random baseline?
- Is there a simple heuristic baseline?
- Are evaluation seeds separated from training seeds?
- Is the logging sufficient to diagnose failure?

### During Training

Log:

| Quantity | Failure detected |
|----------|------------------|
| Reward mean and distribution | Sparse success, heavy tails |
| Episode length | Termination hacks |
| Policy entropy | Premature collapse |
| Approx KL | Policy drift |
| PPO clip fraction | Surrogate saturation |
| Ratio p95/p99 | Heavy-tailed updates |
| Advantage percentiles | Outlier-driven gradients |
| Value vs. return | Critic bias |
| TD error distribution | Bad bootstrapping |
| Replay age | Stale data |
| OPE ESS | Weight degeneracy |

### After Training

Evaluate:

- Multiple seeds
- Multiple episodes per seed
- Held-out task variants
- Robust aggregate metrics
- Worst-case or lower-tail performance
- Human/true-objective checks for proxy rewards
- Ablations of major stabilizers

### What To Do When Things Break

| Symptom | Hypothesis to test | First diagnostic ablation |
|---------|--------------------|---------------------------|
| Reward jumps then crashes | PPO batch overfit or KL spike | Log KL by epoch; rerun with lower LR/fewer epochs |
| Entropy collapses early | Effective support loss | Compare entropy schedules and action distributions |
| Critic loss low but return bad | Biased targets or reward bug | Compare values to returns; audit termination/truncation |
| OPE estimate has huge CI | Weight degeneracy | Inspect ESS/weights; compare WIS, DR, and FQE |
| Offline actor chooses strange actions | Support mismatch | Plot dataset coverage; add a behavior constraint |
| One seed works | High run-to-run variance | Add independent runs and inspect exploration histories |
| Reward improves but behavior worsens | Goodharting | Evaluate held-out true-objective checks before changing training |

---

## 53. Open Problems

### PPO Is Still Under-Theorized

TRPO has a cleaner trust-region motivation. PPO is simpler and widely used, but clipping does not enforce a true global trust region.

Open question:

> Can we get PPO-level simplicity with stronger finite-sample policy-drift guarantees?

### Advantage Normalization Is Useful but Murky

State-only baselines have a clean unbiasedness proof. Batch advantage normalization changes scale and sometimes signs relative to the batch mean.

Open question:

> How exactly does advantage normalization interact with clipping, entropy, Adam, minibatch reuse, and nonstationary rewards?

### Offline RL Pessimism Is Hard to Calibrate

Too little pessimism lets the actor exploit extrapolation error. Too much pessimism prevents improvement.

Open question:

> How do we set conservatism automatically from data coverage and uncertainty?

### Reward-Model Mitigation Is Incomplete

KL penalties, reward-model ensembles, and pessimistic rewards reduce some Goodhart pressure. They do not fix systematic missing dimensions in the reward.

Open question:

> How can we tell whether reward-model uncertainty reflects true objective uncertainty rather than shared blind spots?

### Evaluation Remains Expensive

The field knows better evaluation protocols, but compute pressure pushes papers toward too few seeds and too many noisy benchmark claims.

Open question:

> How do we design affordable evaluation protocols with enough statistical power for modern RL?

---

## 54. Intuition Summary

| Mitigation | Core intuition |
|------------|----------------|
| More independent actors | Reduce temporal correlation and improve diversity |
| Robust metrics | Avoid overclaiming from noisy seeds/tasks |
| Double critics | Reduce max-over-noise bias |
| Target networks | Slow the moving-target problem |
| Ensembles | Detect and reduce critic hallucination |
| Offline pessimism | Avoid unsupported action extrapolation |
| Weighted IS | Reduce variance at the cost of finite-sample bias |
| Doubly robust OPE | Use models as control variates for off-policy estimates |
| GAE | Tune trust in critic vs. sampled rewards |
| Retrace/V-trace | Reuse off-policy data with truncated corrections |
| KL constraints | Limit policy drift from the data distribution |
| Entropy | Preserve action support and exploration |
| PPO early stopping | Detect when minibatch reuse has gone too far |
| Reward-model ensembles | Reduce idiosyncratic proxy errors |
| Hold-out evaluation | Catch optimization of the wrong objective |

### Final Mental Model

Part IX asked:

> What goes wrong statistically in RL?

Part X answers:

> Make the estimator less noisy, keep the policy near supported data, prevent the actor from exploiting critic/reward errors, and evaluate with enough uncertainty accounting to know whether the method really improved.

No mitigation is free. Good RL practice is choosing which bias-variance-distribution-shift tradeoff is least dangerous for the task.

---

## Knowledge check and exercises

1. For weighted IS, identify the source of finite-sample bias and the variance it trades away.
2. Explain why two critics with identical data and optimization may underestimate ensemble uncertainty.
3. Design a paired, budget-matched comparison of PPO with and without target-KL early stopping.
4. **Implementation:** take one failure from Part IX, pre-register a diagnosis, a primary metric, a falsifying ablation, and the seed/task-level uncertainty calculation before rerunning it.

## Key References

### Evaluation and Statistics

- Henderson et al., **Deep Reinforcement Learning that Matters**, [arXiv:1709.06560](https://arxiv.org/abs/1709.06560)
- Colas et al., **How Many Random Seeds? Statistical Power Analysis in Deep RL Experiments**, [arXiv:1806.08295](https://arxiv.org/abs/1806.08295)
- Agarwal et al., **Deep Reinforcement Learning at the Edge of the Statistical Precipice**, [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)
- Patterson et al., **Empirical Design in Reinforcement Learning**, [arXiv:2304.01315](https://arxiv.org/abs/2304.01315)
- Islam et al., **Reproducibility of Benchmarked Deep RL Tasks for Continuous Control**, [arXiv:1708.04133](https://arxiv.org/abs/1708.04133)

### Finite Samples, Exploration, and Distributed RL

- Mnih et al., **Asynchronous Methods for Deep Reinforcement Learning**, [arXiv:1602.01783](https://arxiv.org/abs/1602.01783)
- Espeholt et al., **IMPALA**, [arXiv:1802.01561](https://arxiv.org/abs/1802.01561)
- Bhandari et al., **A Finite Time Analysis of TD Learning with Linear Function Approximation**, [arXiv:1806.02450](https://arxiv.org/abs/1806.02450)
- Dann and Brunskill, **Sample Complexity of Episodic Fixed-Horizon RL**, [arXiv:1510.08906](https://arxiv.org/abs/1510.08906)
- Andrychowicz et al., **Hindsight Experience Replay**, [arXiv:1707.01495](https://arxiv.org/abs/1707.01495)
- Pathak et al., **Curiosity-driven Exploration by Self-supervised Prediction**, [arXiv:1705.05363](https://arxiv.org/abs/1705.05363)
- Osband et al., **Deep Exploration via Bootstrapped DQN**, [arXiv:1602.04621](https://arxiv.org/abs/1602.04621)

### Critic Error, Replay, and Offline RL

- Mnih et al., **Playing Atari with Deep Reinforcement Learning**, [arXiv:1312.5602](https://arxiv.org/abs/1312.5602)
- van Hasselt et al., **Deep Reinforcement Learning with Double Q-learning**, [arXiv:1509.06461](https://arxiv.org/abs/1509.06461)
- Lillicrap et al., **Continuous Control with Deep Reinforcement Learning**, [arXiv:1509.02971](https://arxiv.org/abs/1509.02971)
- Schaul et al., **Prioritized Experience Replay**, [arXiv:1511.05952](https://arxiv.org/abs/1511.05952)
- Fujimoto et al., **Addressing Function Approximation Error in Actor-Critic Methods**, [arXiv:1802.09477](https://arxiv.org/abs/1802.09477)
- Kuznetsov et al., **Truncated Quantile Critics**, [arXiv:2005.04269](https://arxiv.org/abs/2005.04269)
- Chen et al., **Randomized Ensembled Double Q-Learning**, [arXiv:2101.05982](https://arxiv.org/abs/2101.05982)
- Fujimoto et al., **Off-Policy Deep RL without Exploration / BCQ**, [arXiv:1812.02900](https://arxiv.org/abs/1812.02900)
- Kumar et al., **BEAR**, [arXiv:1906.00949](https://arxiv.org/abs/1906.00949)
- Kumar et al., **Conservative Q-Learning**, [arXiv:2006.04779](https://arxiv.org/abs/2006.04779)
- Fujimoto and Gu, **TD3+BC**, [arXiv:2106.06860](https://arxiv.org/abs/2106.06860)
- Kostrikov et al., **Implicit Q-Learning**, [arXiv:2110.06169](https://arxiv.org/abs/2110.06169)
- Laroche et al., **Safe Policy Improvement with Baseline Bootstrapping**, [arXiv:1712.06924](https://arxiv.org/abs/1712.06924)

### Off-Policy Evaluation

- Jiang and Li, **Doubly Robust Off-policy Value Evaluation**, [arXiv:1511.03722](https://arxiv.org/abs/1511.03722)
- Thomas and Brunskill, **Data-Efficient Off-Policy Policy Evaluation**, [arXiv:1604.00923](https://arxiv.org/abs/1604.00923)
- Munos et al., **Safe and Efficient Off-Policy Reinforcement Learning / Retrace**, [arXiv:1606.02647](https://arxiv.org/abs/1606.02647)
- Wang et al., **Sample Efficient Actor-Critic with Experience Replay / ACER**, [arXiv:1611.01224](https://arxiv.org/abs/1611.01224)
- Xie et al., **Marginalized Importance Sampling**, [arXiv:1906.03393](https://arxiv.org/abs/1906.03393)
- Nachum et al., **DualDICE**, [arXiv:1906.04733](https://arxiv.org/abs/1906.04733)
- Zhang et al., **GenDICE**, [arXiv:2002.09072](https://arxiv.org/abs/2002.09072)
- Dai et al., **CoinDICE**, [arXiv:2010.11652](https://arxiv.org/abs/2010.11652)
- Duan and Wang, **Minimax-Optimal OPE with Linear Function Approximation**, [arXiv:2002.09516](https://arxiv.org/abs/2002.09516)

### Policy Gradients and Trust Regions

- Schulman et al., **Generalized Advantage Estimation**, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
- Schulman et al., **Trust Region Policy Optimization**, [arXiv:1502.05477](https://arxiv.org/abs/1502.05477)
- Schulman et al., **Proximal Policy Optimization Algorithms**, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Gu et al., **Q-Prop**, [arXiv:1611.02247](https://arxiv.org/abs/1611.02247)
- Wu et al., **Action-Dependent Factorized Baselines**, [arXiv:1803.07246](https://arxiv.org/abs/1803.07246)
- Papini et al., **Stochastic Variance-Reduced Policy Gradient**, [arXiv:1806.05618](https://arxiv.org/abs/1806.05618)
- Haarnoja et al., **Soft Actor-Critic**, [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
- Haarnoja et al., **Soft Actor-Critic Algorithms and Applications**, [arXiv:1812.05905](https://arxiv.org/abs/1812.05905)
- Abdolmaleki et al., **Maximum a Posteriori Policy Optimisation**, [arXiv:1806.06920](https://arxiv.org/abs/1806.06920)

### PPO and Implementation Studies

- Wang et al., **Truly Proximal Policy Optimization**, [arXiv:1903.07940](https://arxiv.org/abs/1903.07940)
- Engstrom et al., **Implementation Matters in Deep Policy Gradients**, [arXiv:2005.12729](https://arxiv.org/abs/2005.12729)
- Andrychowicz et al., **What Matters In On-Policy Reinforcement Learning?**, [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)
- Hsu et al., **Revisiting Design Choices in PPO**, [arXiv:2009.10897](https://arxiv.org/abs/2009.10897)
- Cobbe et al., **Phasic Policy Gradient**, [arXiv:2009.04416](https://arxiv.org/abs/2009.04416)
- Zheng et al., **Secrets of RLHF in Large Language Models Part I: PPO**, [arXiv:2307.04964](https://arxiv.org/abs/2307.04964)
- Huang et al., **The N+ Implementation Details of RLHF with PPO**, [arXiv:2403.17031](https://arxiv.org/abs/2403.17031)

### Reward Hacking and Reward Models

- Amodei et al., **Concrete Problems in AI Safety**, [arXiv:1606.06565](https://arxiv.org/abs/1606.06565)
- Everitt et al., **Reward Tampering Problems and Solutions in RL**, [arXiv:1908.04734](https://arxiv.org/abs/1908.04734)
- Ziegler et al., **Fine-Tuning Language Models from Human Preferences**, [arXiv:1909.08593](https://arxiv.org/abs/1909.08593)
- Bai et al., **Training a Helpful and Harmless Assistant with RLHF**, [arXiv:2204.05862](https://arxiv.org/abs/2204.05862)
- Gao et al., **Scaling Laws for Reward Model Overoptimization**, [arXiv:2210.10760](https://arxiv.org/abs/2210.10760)
- Eisenstein et al., **Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking**, [arXiv:2312.09244](https://arxiv.org/abs/2312.09244)
- Rafailov et al., **Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms**, [arXiv:2406.02900](https://arxiv.org/abs/2406.02900)
- Xu et al., **Learning a Pessimistic Reward Model in RLHF**, [arXiv:2505.20556](https://arxiv.org/abs/2505.20556)

---

*Next: Part XI — RL Research Open Problems from the 2026 Paper Landscape (ICML 2026 signals, NeurIPS 2026 caveats, and project ideas around robust rewards, tool-use RL, RLVR efficiency, OPE, MARL, and scalable critics)*
