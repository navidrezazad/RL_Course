# Part VII — Practical and Mathematical Foundations

## Learning objectives

By the end of this chapter, you should be able to:

- use conditional expectation, variance decomposition, and martingale-difference noise in RL derivations;
- state the support assumptions behind importance sampling and off-policy learning;
- distinguish unbiasedness, consistency, variance, and finite-sample reliability;
- use entropy, KL divergence, Fisher geometry, and contraction mappings correctly;
- identify the independent experimental units in an RL study;
- build a debugging protocol that separates environment bugs, target bugs, estimator noise, and optimization failure;
- design reproducible experiments with explicit stopping, checkpoint, and evaluation rules.

### How to use this chapter

This is a just-in-time reference. Read each mathematical section when the concept first appears in an earlier chapter. Return to the implementation section before writing a new algorithm from scratch.

---

## 18. Mathematical Toolkit

## 18.1 Random variables and expectation

### Intuition first: values are conditional averages

A value function is not an extra physical quantity in the environment. It is a conditional expectation of future return.

For a discrete random variable $X$,

$$
\mathbb E[X]
=
\sum_x x\,P(X=x).
$$

For a continuous random variable with density $p$,

$$
\mathbb E[X]
=
\int x\,p(x)\,dx.
$$

Expectation is linear even when random variables are dependent:

$$
\mathbb E[aX+bY]
=
a\mathbb E[X]+b\mathbb E[Y].
$$

### Conditional expectation

The conditional expectation

$$
\mathbb E[X\mid Y]
$$

is itself a random variable: it is a function of the information revealed by $Y$.

In RL,

$$
v_\pi(s)
=
\mathbb E_\pi[G_t\mid S_t=s]
$$

and

$$
q_\pi(s,a)
=
\mathbb E_\pi[G_t\mid S_t=s,A_t=a].
$$

The Markov property allows the full past to be replaced by the current state in these conditionals.

### Tower property

If $\mathcal G$ contains less information than $\mathcal H$, then

$$
\mathbb E\left[
\mathbb E[X\mid\mathcal H]
\mid\mathcal G
\right]
=
\mathbb E[X\mid\mathcal G].
$$

A familiar special case is

$$
\mathbb E[X]
=
\mathbb E\left[
\mathbb E[X\mid Y]
\right].
$$

The Bellman equation is an application of this principle: condition first on the next transition, then average over it.

### Indicator variables

For event $A$, let $\mathbf1_A$ equal $1$ when $A$ occurs and $0$ otherwise. Then

$$
\mathbb E[\mathbf1_A]=P(A).
$$

Indicators are useful for terminal masks, visitation counts, and decomposing events.

For example, an asynchronous tabular update can be written

$$
V_{t+1}(s)
=
V_t(s)
+
\alpha_t(s)\mathbf1\{S_t=s\}\delta_t.
$$

### Variance

The variance is

$$
\operatorname{Var}(X)
=
\mathbb E\left[(X-\mathbb E[X])^2\right]
=
\mathbb E[X^2]-\mathbb E[X]^2.
$$

For constants $a,b$,

$$
\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X).
$$

For two variables,

$$
\operatorname{Var}(X+Y)
=
\operatorname{Var}(X)
+
\operatorname{Var}(Y)
+
2\operatorname{Cov}(X,Y).
$$

Dependence matters through covariance.

### Law of total variance

Conditioning separates within-condition noise from between-condition variation:

$$
\boxed{
\operatorname{Var}(X)
=
\mathbb E\left[
\operatorname{Var}(X\mid Y)
\right]
+
\operatorname{Var}\left(
\mathbb E[X\mid Y]
\right).
}
$$

In policy gradients, this helps distinguish:

- randomness in return given a state-action pair;
- variation in expected return across state-action pairs.

A good baseline removes some between-state variation but cannot remove transition noise that remains after conditioning.

### Covariance and temporal dependence

For a stationary scalar process $X_t$, define lag-$k$ autocorrelation

$$
\rho_k
=
\frac{\operatorname{Cov}(X_t,X_{t+k})}
{\operatorname{Var}(X_t)}.
$$

When the integrated autocorrelation time is well defined,

$$
\operatorname{Var}(\bar X_n)
\approx
\frac{\sigma^2}{n}
\left(
1+2\sum_{k=1}^{\infty}\rho_k
\right).
$$

This motivates the diagnostic effective sample size

$$
\boxed{
n_{\mathrm{eff}}
\approx
\frac{n}
{1+2\sum_{k=1}^{\infty}\rho_k}.
}
$$

The formula is not exact for arbitrary nonstationary RL data. It is a warning against treating consecutive timesteps as independent replications.

---

## 18.2 Filtrations, conditional noise, and stochastic approximation

### Information available at time $t$

Let $\mathcal F_t$ denote the history available through time $t$. A sequence $M_{t+1}$ is a martingale-difference sequence when

$$
\mathbb E[M_{t+1}\mid\mathcal F_t]=0.
$$

This does not mean $M_{t+1}$ is independent of the past. It means the past cannot predict a nonzero conditional mean.

### TD noise as a martingale difference

For fixed policy $\pi$, define

$$
M_{t+1}
=
R_{t+1}
+
\gamma V_t(S_{t+1})
-
(T^\pi V_t)(S_t).
$$

Given $\mathcal F_t$ and $S_t$, the environment samples according to the MDP dynamics, so

$$
\mathbb E[M_{t+1}\mid\mathcal F_t]=0.
$$

The TD update can be decomposed into mean drift plus noise:

$$
V_{t+1}(S_t)
=
V_t(S_t)
+
\alpha_t
\left[
(T^\pi V_t)(S_t)-V_t(S_t)+M_{t+1}
\right].
$$

The mean drift points toward the Bellman fixed point; the martingale-difference term is sampling noise.

### Robbins-Monro step sizes

Classical stochastic approximation uses step sizes satisfying

$$
\sum_{t=1}^{\infty}\alpha_t=\infty,
\qquad
\sum_{t=1}^{\infty}\alpha_t^2<\infty.
$$

Interpretation:

- the first sum ensures learning does not stop too early;
- the second ensures accumulated noise remains controlled.

Examples:

- $\alpha_t=1/t$: satisfies both;
- constant $\alpha$: satisfies neither;
- $\alpha_t=t^{-p}$ satisfies both for $1/2<p\leq1$.

Deep RL often uses constant or scheduled Adam learning rates, so classical almost-sure convergence theorems do not directly apply.

### Stochastic gradient descent

For loss $L(\theta)$, full-gradient descent is

$$
\theta_{t+1}
=
\theta_t-\alpha_t\nabla L(\theta_t).
$$

SGD uses estimator $\widehat g_t$:

$$
\theta_{t+1}
=
\theta_t-\alpha_t\widehat g_t.
$$

An ideal condition is

$$
\mathbb E[\widehat g_t\mid\theta_t]
=
\nabla L(\theta_t).
$$

RL can violate this because:

- bootstrapped targets depend on learned parameters;
- replay data come from old policies;
- policy-gradient advantages are estimated;
- minibatches are correlated;
- the data distribution changes with the policy.

An optimizer can be implemented perfectly while following a biased or stale learning signal.

### Bias, variance, consistency, and mean-squared error

For estimator $\widehat\theta$ of parameter $\theta$,

$$
\operatorname{Bias}(\widehat\theta)
=
\mathbb E[\widehat\theta]-\theta.
$$

The mean-squared error decomposes as

$$
\boxed{
\mathbb E[(\widehat\theta-\theta)^2]
=
\operatorname{Var}(\widehat\theta)
+
\operatorname{Bias}(\widehat\theta)^2.
}
$$

An estimator can be biased but have lower MSE in finite samples. Weighted importance sampling and clipped ratios are common examples.

**Consistency** means

$$
\widehat\theta_n\xrightarrow{P}\theta
$$

as sample size grows. Unbiasedness at finite $n$ does not imply low variance or practical usefulness.

### Adam

Adam tracks exponentially weighted first and second moments:

$$
m_t
=
\beta_1m_{t-1}+(1-\beta_1)g_t,
$$

$$
v_t
=
\beta_2v_{t-1}+(1-\beta_2)g_t^2.
$$

Bias-corrected moments are

$$
\widehat m_t
=
\frac{m_t}{1-\beta_1^t},
\qquad
\widehat v_t
=
\frac{v_t}{1-\beta_2^t}.
$$

The update is

$$
\theta_{t+1}
=
\theta_t
-
\alpha
\frac{\widehat m_t}{\sqrt{\widehat v_t}+\varepsilon}.
$$

Adam rescales gradients coordinate-wise. It does not correct a biased target, missing support, or reward misspecification.

---

## 18.3 Importance sampling

### Intuition first: reweight what you saw

Suppose data come from proposal distribution $q$, but the desired expectation is under target distribution $p$.

If $q(x)>0$ whenever $p(x)f(x)\neq0$, then

$$
\begin{aligned}
\mathbb E_p[f(X)]
&=
\int f(x)p(x)\,dx\\
&=
\int f(x)\frac{p(x)}{q(x)}q(x)\,dx\\
&=
\mathbb E_q\left[w(X)f(X)\right],
\end{aligned}
$$

where

$$
w(x)=\frac{p(x)}{q(x)}.
$$

The support condition is essential. Reweighting cannot create an event that $q$ never produces.

### Ordinary importance sampling

With samples $X_i\sim q$,

$$
\widehat\mu_{\mathrm{OIS}}
=
\frac1N\sum_{i=1}^Nw_i f(X_i).
$$

Under integrability and support assumptions, it is unbiased:

$$
\mathbb E[\widehat\mu_{\mathrm{OIS}}]
=
\mathbb E_p[f(X)].
$$

Its variance is

$$
\operatorname{Var}_q(wf)
=
\mathbb E_q[w^2f^2]-\mathbb E_p[f]^2.
$$

Large weights dominate the second moment.

### Self-normalized importance sampling

Weighted or self-normalized IS is

$$
\widehat\mu_{\mathrm{SNIS}}
=
\frac{\sum_iw_if(X_i)}{\sum_iw_i}.
$$

It is generally biased at finite $N$ but often has lower variance and is consistent under standard conditions.

### Effective sample size of weights

A common diagnostic is

$$
\boxed{
\operatorname{ESS}
=
\frac{\left(\sum_iw_i\right)^2}
{\sum_iw_i^2}.
}
$$

If all weights are equal, ESS is $N$. If one weight dominates, ESS approaches $1$.

ESS is a summary of weight concentration, not a full uncertainty analysis.

### Off-policy action ratios

For target policy $\pi$ and behavior policy $b$,

$$
\rho_t
=
\frac{\pi(A_t\mid S_t)}{b(A_t\mid S_t)}.
$$

A trajectory ratio is

$$
\rho_{0:T-1}
=
\prod_{t=0}^{T-1}\rho_t.
$$

Even mild per-step mismatch compounds exponentially. If $\rho_t=1.1$ for $100$ steps,

$$
1.1^{100}\approx13{,}781.
$$

If $\rho_t=0.9$,

$$
0.9^{100}\approx2.66\times10^{-5}.
$$

This is why long-horizon off-policy evaluation is statistically difficult.

### Per-decision importance sampling

Rewards at time $t$ depend only on actions up to $t$. Per-decision IS uses shorter products for earlier rewards:

$$
\widehat V
=
\frac1N
\sum_{i=1}^N
\sum_{t=0}^{T_i-1}
\gamma^t
\rho_{0:t}^{(i)}R_{t+1}^{(i)}.
$$

This can reduce variance relative to multiplying every reward by the full trajectory ratio.

### Clipping and truncation

Define

$$
\bar\rho_t=\min(c,\rho_t).
$$

Clipping controls variance but introduces bias. The threshold should be reported and sensitivity-tested.

V-trace and Retrace use carefully structured truncated corrections. PPO also clips a probability ratio, but it does so inside a policy surrogate; PPO clipping is not an ordinary unbiased estimator of target-policy return.

### Support diagnostics

Before trusting an off-policy estimate, inspect:

- fraction of target actions with very low behavior probability;
- ratio quantiles;
- maximum ratio;
- trajectory and per-decision ESS;
- sensitivity to clipping;
- behavior-policy estimation error;
- whether the dataset is a mixture of policies.

---

## 18.4 Entropy, cross-entropy, and KL divergence

### Entropy

For a discrete distribution $p$,

$$
\mathcal H(p)
=
-\sum_xp(x)\log p(x)
=
\mathbb E_p[-\log p(X)].
$$

Entropy is largest for the uniform distribution over a finite support and zero for a deterministic distribution.

For continuous densities, differential entropy can be negative and changes under reparameterization. It should not be interpreted exactly like discrete entropy.

### Cross-entropy

The cross-entropy of target $p$ relative to model $q$ is

$$
H(p,q)
=
-\mathbb E_p[\log q(X)].
$$

Maximum likelihood minimizes empirical cross-entropy.

### KL divergence

$$
\boxed{
D_{\mathrm{KL}}(p\|q)
=
\mathbb E_p
\left[
\log\frac{p(X)}{q(X)}
\right].
}
$$

It satisfies

$$
D_{\mathrm{KL}}(p\|q)\geq0,
$$

with equality if $p=q$ almost everywhere.

The decomposition

$$
H(p,q)=\mathcal H(p)+D_{\mathrm{KL}}(p\|q)
$$

shows why minimizing cross-entropy over $q$ is equivalent to minimizing forward KL when $p$ is fixed.

### Direction matters

#### Forward KL

$$
D_{\mathrm{KL}}(p\|q)
$$

penalizes $q$ heavily when it assigns low probability where $p$ has mass. It tends to be mass-covering.

#### Reverse KL

$$
D_{\mathrm{KL}}(q\|p)
$$

can prefer one mode of a multimodal $p$ when $q$ cannot cover all modes. It tends to be mode-seeking.

These are tendencies under constrained approximation families, not universal colloquial definitions.

### KL in RL

- TRPO approximately constrains $D_{\mathrm{KL}}(\pi_{\mathrm{old}}\|\pi_{\mathrm{new}})$ on sampled states.
- PPO often monitors the same direction while clipping sampled ratios.
- RLHF often penalizes $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})$.
- Maximum-entropy RL can be expressed as KL projection toward a Boltzmann distribution.
- DPO uses policy-to-reference log ratios as implicit rewards.

Always state which distribution supplies the expectation.

### Pinsker's inequality

For total variation distance

$$
\|p-q\|_{\mathrm{TV}}
=
\frac12\sum_x|p(x)-q(x)|,
$$

Pinsker's inequality states

$$
\|p-q\|_{\mathrm{TV}}
\leq
\sqrt{\frac12D_{\mathrm{KL}}(p\|q)}.
$$

A small KL therefore implies a small total-variation distance. The reverse implication requires additional conditions.

### Fisher information

For policy $\pi_\theta$,

$$
F(\theta)
=
\mathbb E
\left[
\nabla_\theta\log\pi_\theta(A\mid S)
\nabla_\theta\log\pi_\theta(A\mid S)^\top
\right].
$$

It is the local Hessian of KL under regularity conditions and defines the natural-gradient geometry.

### Stable log computations

For logits $x_i$, compute

$$
\log\sum_i\exp x_i
=
m+
\log\sum_i\exp(x_i-m),
$$

where

$$
m=\max_i x_i.
$$

This log-sum-exp trick prevents overflow and underflow.

For products of probabilities, work in log space:

$$
\log\prod_t p_t
=
\sum_t\log p_t.
$$

---

## 18.5 Contractions and fixed points

### Contraction mapping

Let $(X,d)$ be a complete metric space. A map $T:X\to X$ is a contraction with modulus $c<1$ if

$$
d(Tx,Ty)
\leq
c\,d(x,y)
$$

for all $x,y$.

### Banach fixed-point theorem

A contraction has a unique fixed point $x^*$, and iteration

$$
x_{k+1}=Tx_k
$$

converges from any $x_0$.

Moreover,

$$
d(x_k,x^*)
\leq
c^kd(x_0,x^*).
$$

### Proof sketch

Consecutive iterates satisfy

$$
d(x_{k+1},x_k)
\leq
c^kd(x_1,x_0).
$$

For $m>n$,

$$
\begin{aligned}
d(x_m,x_n)
&\leq
\sum_{k=n}^{m-1}d(x_{k+1},x_k)\\
&\leq
\sum_{k=n}^{m-1}c^kd(x_1,x_0)\\
&\leq
\frac{c^n}{1-c}d(x_1,x_0).
\end{aligned}
$$

Thus $(x_k)$ is Cauchy and converges in a complete space. Continuity of $T$ gives $Tx^*=x^*$. If $y^*$ is another fixed point,

$$
d(x^*,y^*)
=d(Tx^*,Ty^*)
\leq
c\,d(x^*,y^*),
$$

which forces equality of the fixed points.

### Bellman expectation operator

For fixed policy $\pi$,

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

For two value functions,

$$
\begin{aligned}
|(T^\pi v)(s)-(T^\pi w)(s)|
&\leq
\gamma
\sum_a\pi(a\mid s)
\sum_{s'}P(s'\mid s,a)
|v(s')-w(s')|\\
&\leq
\gamma\|v-w\|_\infty.
\end{aligned}
$$

Taking the maximum over $s$ gives

$$
\|T^\pi v-T^\pi w\|_\infty
\leq
\gamma\|v-w\|_\infty.
$$

Thus, for $\gamma<1$, policy evaluation converges to the unique fixed point $v_\pi$.

### Bellman optimality operator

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

Using

$$
|\max_ax_a-\max_ay_a|
\leq
\max_a|x_a-y_a|,
$$

we obtain

$$
\|T^*v-T^*w\|_\infty
\leq
\gamma\|v-w\|_\infty.
$$

Its unique fixed point is $v_*$. This proves value-iteration convergence in finite discounted MDPs.

### Residual-to-error bound

If $T$ is a $\gamma$-contraction with fixed point $v^*$, then

$$
\|v-v^*\|
\leq
\frac{\|Tv-v\|}{1-\gamma}.
$$

Proof:

$$
\begin{aligned}
\|v-v^*\|
&\leq
\|v-Tv\|+\|Tv-Tv^*\|\\
&\leq
\|v-Tv\|+\gamma\|v-v^*\|.
\end{aligned}
$$

Rearrange. This converts a Bellman residual into a value-error certificate under contraction assumptions.

### What changes at $\gamma=1$

The discounted sup-norm contraction proof disappears. Episodic undiscounted tasks can still be well posed under proper termination or finite horizon, but they require different arguments.

---

## 18.6 Basic statistical intervals for RL evaluation

### Independent unit first

A confidence interval is only meaningful after identifying the independent observations.

Possible units include:

- independent training seeds;
- independent evaluation episodes conditional on one fixed policy;
- independent tasks;
- independent environment instances;
- independently trained populations.

Raw timesteps inside one trajectory are not independent experimental replications.

### Mean across independent runs

For independent outcomes $X_1,\ldots,X_K$, define

$$
\bar X
=
\frac1K\sum_{i=1}^KX_i,
$$

and sample standard deviation

$$
s
=
\sqrt{
\frac1{K-1}
\sum_{i=1}^K(X_i-\bar X)^2
}.
$$

A classical $t$ interval is

$$
\bar X
\pm
t_{K-1,1-\alpha/2}\frac{s}{\sqrt K}.
$$

With very small $K$, this interval is wide and sensitive to heavy tails. Show individual runs.

### Bernoulli success rates

For $x$ successes in $n$ independent evaluation episodes,

$$
\widehat p=x/n.
$$

A Wilson interval is preferable to the naive normal interval at small $n$ or near $0$ and $1$. With $z=z_{1-\alpha/2}$, its center and half-width are

$$
\frac{
\widehat p+z^2/(2n)
}{
1+z^2/n
}
$$

and

$$
\frac{z}{1+z^2/n}
\sqrt{
\frac{\widehat p(1-\widehat p)}{n}
+
\frac{z^2}{4n^2}
}.
$$

### Paired comparisons

If methods $A$ and $B$ are evaluated on matched tasks or common random scenarios, analyze differences

$$
D_i=X_i^{(A)}-X_i^{(B)}.
$$

A confidence interval on $\mathbb E[D]$ removes shared task difficulty and can be more precise than comparing unrelated means.

The pairing must be real. Reusing the same integer seed in two different implementations does not automatically create controlled common randomness.

### Bootstrap units

Bootstrap the highest-level independent units relevant to the claim:

- tasks for a task-generalization claim;
- training seeds for run-to-run reliability;
- episodes for a fixed-policy evaluation claim.

Do not resample raw timesteps as if they were iid.

### Checkpoint-selection bias

If many noisy checkpoints are evaluated and the best is reported, selection favors positive noise.

The evaluation rule should be fixed before looking at test results, for example:

- final checkpoint;
- average of the final $m$ checkpoints;
- validation-selected checkpoint, followed by one test evaluation;
- area under the learning curve under a fixed budget.

---

## 19. Implementation and Debugging

## 19.1 Treat the environment interface as a contract

Before debugging an algorithm, verify the environment.

### Observation contract

Record:

- shape and dtype;
- bounds and normalization;
- whether observations are Markov;
- whether frame stacking or recurrence is required;
- whether hidden simulator state leaks into training.

### Action contract

Record:

- discrete or continuous;
- valid bounds;
- action scaling;
- whether illegal actions are masked;
- whether the environment clips actions silently.

### Reward contract

Record:

- scale and sign;
- dense versus sparse components;
- terminal bonus or penalty;
- whether rewards are clipped or normalized;
- whether the logged reward is raw or transformed.

### Termination contract

Distinguish:

- **termination:** the task ended in the MDP;
- **truncation:** the rollout stopped for an external reason such as a time limit.

For a target,

$$
y_t
=
r_t+
\gamma(1-d_{t+1})V(s_{t+1}),
$$

set $d_{t+1}=1$ only for true terminal transitions unless the task definition explicitly treats the time limit as terminal.

A time-limit bug can bias values near the horizon downward.

### Reset contract

Check:

- initial-state distribution;
- randomization range;
- whether hidden state is fully reset;
- whether vector environments reset asynchronously;
- whether evaluation resets differ from training resets.

---

## 19.2 Build tests before full training

### Test 1: deterministic stepping

With a fixed seed and action sequence, verify that the environment produces the expected trajectory when deterministic behavior is promised.

### Test 2: terminal target

Construct one terminal transition and one truncation. Assert:

$$
y_{\mathrm{terminal}}=r,
$$

but

$$
y_{\mathrm{truncated}}
=
r+\gamma V(s').
$$

### Test 3: exact tiny MDP

Create a two- or three-state MDP whose values can be solved by hand. Compare:

- direct linear solve;
- iterative policy evaluation;
- Monte Carlo estimates;
- TD estimates.

### Test 4: frozen-batch overfit

A supervised component should fit a tiny frozen batch:

- critic regression;
- dynamics prediction;
- behavior cloning;
- reward-model classification.

Failure suggests a target, masking, architecture, or gradient-flow bug.

A PPO surrogate need not converge to zero because it is not an ordinary fixed-label regression loss.

### Test 5: random and scripted baselines

Compare against:

- random actions;
- no-op or constant action;
- a simple heuristic;
- an oracle or planning upper bound when available.

A learned agent that does not beat a trivial baseline should not be scaled up.

### Test 6: gradient-flow audit

Verify:

- intended parameters receive nonzero gradients;
- target networks do not receive gradients;
- detached advantages remain detached if intended;
- actor gradients flow through actions in reparameterized methods;
- recurrent hidden states are detached at the intended boundaries.

### Test 7: one-update arithmetic

For a hand-constructed batch, compute one update target manually and compare every intermediate tensor:

- returns;
- masks;
- log probabilities;
- ratios;
- advantages;
- losses;
- gradient norms.

This catches more bugs than staring at a full learning curve.

---

## 19.3 Logging as a diagnostic instrument

A scalar return curve is necessary but insufficient.

### Environment and data distribution

Log:

- episodic return;
- episode length;
- success rate;
- terminal cause;
- state and action summaries;
- replay age or policy version;
- fraction of invalid or clipped actions.

### Critic

Log:

- value or Q loss;
- predicted values and empirical returns;
- explained variance;
- TD-error quantiles;
- target and prediction scales;
- critic disagreement when using ensembles.

Explained variance is

$$
1-
\frac{\operatorname{Var}(G-V)}
{\operatorname{Var}(G)}.
$$

It can be misleading when return variance is tiny, so inspect scatter plots and calibration by return bucket.

### Policy

For stochastic policies, log:

- entropy;
- action probabilities or Gaussian standard deviations;
- KL to the previous policy;
- log-probability range;
- fraction of saturated tanh actions.

For PPO, also log:

- ratio median, p95, and p99;
- clip fraction;
- raw advantage percentiles;
- KL by optimization epoch.

### Optimization

Log:

- gradient norm before and after clipping;
- parameter norm;
- learning rate;
- fraction of NaN or infinite tensors;
- optimizer moments when diagnosing scale problems;
- throughput and update-to-data ratio.

### Model-based methods

Log:

- one-step validation loss;
- free-running rollout error by horizon;
- reward and terminal prediction error;
- ensemble disagreement;
- predicted-versus-realized plan return;
- fraction of imagined samples used in each update.

---

## 19.4 A symptom-to-test debugging table

| Symptom | Plausible causes | First tests |
|---|---|---|
| Return never exceeds random | reward sign, action scaling, target bug, no exploration | inspect raw transitions; solve a tiny environment |
| Return improves then crashes | excessive policy drift, critic overfit, replay instability | KL by epoch, ratio tails, value calibration |
| Critic loss falls while policy worsens | biased target, reward bug, support mismatch | compare values to realized returns; inspect action coverage |
| Entropy collapses immediately | excessive learning rate, weak entropy term, bad initialization | action distributions before/after one update |
| Q-values explode | terminal-mask bug, overestimation, reward scale, target leakage | terminal unit test; target statistics; Double Q ablation |
| Model loss low but MPC fails | planner exploits model error, horizon too long | predicted-versus-real return; real-simulator planner |
| One seed succeeds | rare exploration event or unstable optimization | more independent seeds; trajectory-level comparison |
| NaNs appear | invalid log probability, zero variance, overflow, unbounded target | finite checks at every pipeline stage |
| Training slows over time | replay bottleneck, environment leak, compilation churn | profiler and queue statistics |

Debug a causal chain rather than changing many hyperparameters at once.

---

## 19.5 Reward design and reward auditing

### Reward is the optimization target

An agent maximizes the implemented return, not the designer's prose description.

A reward audit should ask:

1. Can the agent obtain reward without accomplishing the task?
2. Can it delay termination to collect more shaping reward?
3. Can it trigger terminal bonuses repeatedly?
4. Are safety costs discounted too heavily?
5. Does reward clipping erase meaningful distinctions?
6. Can the agent manipulate the measurement process?

### Potential-based shaping

A shaping term

$$
F(s,a,s')
=
\gamma\Phi(s')-\Phi(s)
$$

preserves optimal policies under the standard theorem assumptions.

The shaped return telescopes:

$$
\sum_{t=0}^{T-1}\gamma^tF_t
=
-\Phi(S_0)+\gamma^T\Phi(S_T).
$$

With compatible terminal handling, the difference between policies is unaffected except for state-dependent constants.

A learned, changing, or history-dependent potential may not satisfy the theorem.

### Reward scaling

Multiplying reward by $c$ scales:

- policy advantages;
- critic targets;
- gradient magnitudes;
- relative strength of entropy and KL terms;
- clipping and optimizer dynamics.

Reward normalization is therefore not a neutral preprocessing step. Report it as part of the algorithm.

---

## 19.6 Experimental design

### Define the estimand

Examples:

- expected final return after $10^6$ environment steps;
- success rate of the final policy;
- area under the learning curve;
- median score across tasks;
- worst-decile performance under dynamics shift;
- compute needed to reach a target score.

A plot without an estimand encourages post-hoc interpretation.

### Match budgets

When comparing algorithms, hold fixed the resource relevant to the claim:

- environment interactions for sample efficiency;
- wall-clock time for practical speed;
- accelerator hours for compute efficiency;
- model size for representation comparisons;
- number of reward-model or verifier calls for LLM post-training.

One comparison may require multiple budget views because methods allocate computation differently.

### Separate training, validation, and test decisions

Use validation environments or seeds for:

- hyperparameter selection;
- early stopping;
- checkpoint selection;
- architecture choice.

Reserve test environments or seeds for the final estimate.

Repeatedly checking the test set turns it into training data.

### Seeds

A training seed changes more than initialization. It can alter:

- exploration trajectories;
- minibatch order;
- environment randomness;
- network initialization;
- parallel scheduling;
- stochastic policy samples.

Choose the number of seeds based on expected run-to-run variance and desired precision. There is no universal magic number.

### Evaluation episodes

For each trained policy, use enough independent evaluation episodes to estimate its conditional performance. Then treat independent training runs as separate units for algorithm reliability.

Do not pool all episodes across seeds and pretend the resulting count is the number of independent training replications.

### Smoothing learning curves

Smoothing is for visualization, not inference.

Report:

- smoothing window;
- unsmoothed or lightly smoothed supplemental curves;
- seed-level curves or uncertainty bands;
- exact final summary metric.

### Hyperparameter search accounting

Report:

- search space;
- number of trials;
- selection metric;
- validation budget;
- whether all algorithms received comparable tuning effort.

A heavily tuned method and an untuned baseline are not a clean algorithm comparison.

---

## 19.7 Reproducibility record

A minimal experiment record should include:

- code commit;
- environment name and version;
- dependency lock file;
- hardware and precision;
- all random seeds;
- model architecture;
- optimizer and schedules;
- data-collection and update ratio;
- terminal and truncation handling;
- reward transformations;
- evaluation and checkpoint rules;
- raw metrics, not only figures.

### Configuration immutability

Save the resolved configuration at run start. Do not rely on a default configuration that may change later.

### Artifact integrity

Store:

- checkpoints;
- normalization statistics;
- replay metadata if needed;
- exact environment wrappers;
- evaluation scripts;
- model cards or experiment notes.

A checkpoint without its observation normalization can be unusable.

### Determinism caveat

Setting seeds does not guarantee bitwise reproducibility across hardware, library versions, asynchronous simulators, or nondeterministic accelerator kernels. Report the level of reproducibility actually achieved.

---

## 19.8 Libraries and implementation strategy

Common ecosystems include:

| Tool family | Typical use |
|---|---|
| Gymnasium-style environments | standardized environment API |
| Stable-Baselines3 | reliable standard baselines |
| CleanRL | compact, readable reference implementations |
| RLlib | distributed training and production orchestration |
| Tianshou | modular PyTorch research workflows |
| JAX/Brax/PureJaxRL-style stacks | compiled, massively vectorized experiments |

Library APIs evolve. Pin exact versions and consult the documentation corresponding to the installed release.

### Recommended learning sequence

1. Implement tabular algorithms from scratch.
2. Implement one small policy-gradient method from scratch.
3. Reproduce a trusted baseline on a standard environment.
4. Compare tensors and diagnostics against the trusted implementation.
5. Only then introduce architectural or algorithmic novelty.

Using a library is not a substitute for understanding targets and masks. Reimplementing every infrastructure component is not a substitute for reliable baselines.

---

## 19.9 Compute and systems considerations

### Main bottlenecks

- environment stepping;
- policy inference during rollout;
- neural-network optimization;
- replay sampling and transfer;
- model or reward inference;
- interprocess communication;
- evaluation.

### Update-to-data ratio

For replay-based methods, define roughly

$$
\operatorname{UTD}
=
\frac{\text{gradient updates}\times\text{batch size}}
{\text{new environment transitions}}.
$$

Higher UTD reuses data more but can overfit stale data or critic errors.

### Parallel environments

More environments can improve state diversity and throughput. They also change:

- batch size;
- policy lag;
- optimizer update frequency;
- effective horizon represented per environment;
- correlation structure.

A throughput change is also an algorithmic change unless these quantities are controlled.

### Replay memory

Memory scales with

$$
N_{\mathrm{transitions}}
\times
\text{bytes per transition}.
$$

Image replay can dominate memory. Common strategies include frame compression, shared frame storage, reduced precision, and prioritized disk-backed storage.

### Profiling rule

Measure before optimizing. A faster learner is irrelevant if environment collection is the bottleneck, and a faster environment is irrelevant if the GPU waits on small unbatched inference calls.

---

## 19.10 A complete preflight checklist

### Environment

- [ ] Observation and action shapes verified.
- [ ] Reward sign and magnitude verified.
- [ ] Termination and truncation tested separately.
- [ ] Reset distribution inspected.
- [ ] Random and scripted baselines recorded.

### Algorithm

- [ ] One-update arithmetic checked by hand.
- [ ] Target networks detached.
- [ ] Policy log probabilities finite.
- [ ] Action scaling correct.
- [ ] Tiny supervised components can overfit.
- [ ] Exact tiny MDP solved.

### Diagnostics

- [ ] Returns and episode lengths logged.
- [ ] Critic calibration logged.
- [ ] Entropy or action spread logged.
- [ ] Gradient norms logged.
- [ ] KL and ratio tails logged for policy updates.
- [ ] Replay age or model uncertainty logged when relevant.

### Evaluation

- [ ] Estimand predeclared.
- [ ] Compute or interaction budget matched.
- [ ] Independent training seeds chosen.
- [ ] Evaluation episodes sufficient.
- [ ] Checkpoint rule fixed.
- [ ] Test data separated from tuning.

### Reproducibility

- [ ] Code commit saved.
- [ ] Resolved configuration saved.
- [ ] Dependencies pinned.
- [ ] Environment versions recorded.
- [ ] Raw metrics and checkpoints retained.

---

## Common misconceptions

### “A large replay batch is approximately iid because it was shuffled”

Shuffling changes order, not the data-generating dependence or policy mixture.

### “An unbiased estimator is automatically preferable”

An unbiased estimator can have unusably large variance. Finite-sample MSE and support matter.

### “A low training loss means the policy should improve”

The loss may use biased targets, stale data, or a misspecified reward.

### “Five seeds are enough”

The needed number depends on run variance and the precision of the claim.

### “A smooth reward curve is statistically reliable”

Smoothing can hide instability and says nothing about independent-run uncertainty.

### “Setting a random seed makes an experiment reproducible”

It helps, but software, hardware, wrappers, and nondeterministic kernels also matter.

### “More compute only makes the same algorithm run faster”

Changing actors, batch sizes, replay ratios, or update frequency changes the learning process.

---

## Chapter summary

1. Value functions are conditional expectations; Bellman equations rely on the tower property and Markov state design.
2. RL convergence proofs often decompose updates into contraction drift plus martingale-difference noise.
3. Importance sampling requires support and can suffer catastrophic weight concentration.
4. KL is directional and serves different roles in trust regions, entropy regularization, and reference-policy control.
5. Bellman contractions provide unique fixed points and geometric convergence in discounted tabular problems.
6. Evaluation must aggregate over independent experimental units, not raw timesteps.
7. Reliable RL engineering begins with environment contracts, exact tiny tests, target audits, and distributional diagnostics.
8. Reproducibility requires preserving the complete experiment, not only the final checkpoint.

---

## Knowledge check

1. Use the tower property to derive the Bellman expectation equation.
2. Explain why a martingale-difference sequence need not be independent.
3. Give a biased estimator with lower MSE than an unbiased alternative.
4. Construct a two-point example where importance sampling is undefined because support is missing.
5. Explain why trajectory ratios can have high variance even when every per-step ratio is near one.
6. Derive the relationship between cross-entropy and forward KL.
7. Use the contraction property to derive the residual-to-value-error bound.
8. Identify the independent units in a benchmark with ten tasks, five training seeds per task, and one hundred evaluation episodes per seed.
9. Explain why pooling all evaluation episodes across seeds understates algorithmic uncertainty.
10. Give a unit test that distinguishes terminal transitions from time-limit truncations.

## Exercises

### 1. Conditional-expectation derivation

For a finite MDP, write every conditioning step needed to derive

$$
q_\pi(s,a)
=
r(s,a)
+
\gamma\sum_{s'}P(s'\mid s,a)
\sum_{a'}\pi(a'\mid s')q_\pi(s',a').
$$

### 2. Importance-weight collapse

Simulate trajectory ratios for horizons $T\in\{10,50,100,500\}$ when log ratios are small random perturbations around zero. Plot the ratio distribution and ESS. Compare ordinary, self-normalized, and clipped estimators.

### 3. Bellman residual certificate

For a small discounted MDP:

1. choose an approximate value $v$;
2. compute $\|T^\pi v-v\|_\infty$;
3. compute the true error $\|v-v_\pi\|_\infty$;
4. verify the residual bound.

### 4. Terminal-mask test suite

Write tests for:

- true terminal success;
- true terminal failure;
- time-limit truncation;
- vectorized partial reset;
- continuing task with artificial rollout cut.

### 5. Evaluation hierarchy

Using synthetic multi-task, multi-seed scores, compare:

- naive standard error over every episode;
- standard error over seed means;
- stratified bootstrap over tasks and seeds;
- paired differences between two methods.

Explain which uncertainty each interval represents.

### 6. Reproducibility audit

Choose one earlier lab and create a complete reproducibility package containing configuration, environment wrappers, dependency lock, seeds, logs, checkpoint rule, and evaluation script. Re-run it in a clean environment and document every discrepancy.

## Primary readings

- Robbins and Monro (1951), **A Stochastic Approximation Method**.
- Bertsekas and Tsitsiklis, **Neuro-Dynamic Programming**, stochastic-approximation chapters.
- Owen, **Monte Carlo Theory, Methods and Examples**, importance-sampling chapters.
- Sutton and Barto, **Reinforcement Learning: An Introduction**, mathematical appendices and relevant chapters.
- Henderson et al. (2018), **Deep Reinforcement Learning that Matters**.
- Colas et al. (2019), **How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments**.
- Agarwal et al. (2021), **Deep Reinforcement Learning at the Edge of the Statistical Precipice**.
- Patterson et al. (2023), **Empirical Design in Reinforcement Learning**.

---

*Next: Part VIII — Reinforcement Learning in Large Language Models.*
