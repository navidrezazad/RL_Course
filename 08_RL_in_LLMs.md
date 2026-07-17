# Part VIII — Reinforcement Learning in Large Language Models

## Learning objectives

By the end of this chapter, you should be able to:

- formulate token generation and multi-turn tool use as decision processes;
- derive the Bradley-Terry reward-model loss;
- derive the KL-regularized optimal policy and the DPO objective;
- explain PPO-style RLHF and identify its estimator and systems components;
- derive a group-relative policy-gradient estimator and explain GRPO's edge cases;
- distinguish learned outcome rewards, deterministic verifiers, and process reward models;
- explain rejection sampling, self-training, and search as policy-improvement operators;
- diagnose reward hacking, verifier exploitation, length incentives, and judge shift;
- compare online RL, offline preference optimization, and hybrid post-training.

### Evidence boundary

The mathematical constructions in this chapter are general. Named systems and empirical results are tied to the cited paper, model version, data, evaluator, and date. A public technical report establishes what its authors report; it does not reveal every component of a proprietary training pipeline. Benchmark numbers should never be compared without matching sampling budget, pass@$k$, tool access, token limits, and evaluation protocol.

---

## 20. The RLHF Pipeline

### Intuition first: comparisons are easier than complete reward specifications

For a game, a score may be available directly. For an assistant response, the desired behavior may include correctness, relevance, clarity, honesty, safety, style, and instruction following. Writing one complete program that evaluates all of these is usually impractical.

Humans can often make a narrower judgment:

> Given these two responses to the same prompt, which is better?

RLHF converts many such comparisons into a learned reward signal and then optimizes a language-model policy against that signal.

The signal remains a proxy. It reflects the prompts shown, the labeler population, the comparison interface, the response distribution, and the reward-model inductive bias.

### Language generation as a decision process

For prompt $x$ and generated tokens $y=(y_1,\ldots,y_T)$, define

- state:

$$
s_t=(x,y_{<t});
$$

- action:

$$
a_t=y_t\in\mathcal V;
$$

- transition:

$$
s_{t+1}=(x,y_{\leq t});
$$

- terminal event: end-of-sequence or maximum length;
- task reward: often assigned to the complete response.

The transition is deterministic once the token is selected. The uncertainty comes from the policy and, in multi-turn settings, from users, tools, or external environments.

The sequence probability factorizes as

$$
\pi_\theta(y\mid x)
=
\prod_{t=1}^{T}
\pi_\theta(y_t\mid x,y_{<t}).
$$

Therefore

$$
\log\pi_\theta(y\mid x)
=
\sum_{t=1}^{T}
\log\pi_\theta(y_t\mid x,y_{<t}).
$$

### Contextual-bandit and token-MDP views

If a complete response is treated as one action, post-training resembles a contextual bandit:

- context: prompt $x$;
- action: response $y$;
- reward: $r(x,y)$.

If each token is an action, it is a finite-horizon MDP with sparse terminal task reward and dense regularization.

Both views are useful:

- the bandit view simplifies the KL-regularized optimum and DPO derivation;
- the token-MDP view is needed for policy gradients, value heads, credit assignment, and per-token KL penalties.

### Stage 1: supervised fine-tuning

Given demonstration dataset $\mathcal D_{\mathrm{demo}}$, minimize

$$
\boxed{
\mathcal L_{\mathrm{SFT}}(\theta)
=
-\mathbb E_{(x,y)\sim\mathcal D_{\mathrm{demo}}}
\left[
\sum_{t=1}^{|y|}
\log\pi_\theta(y_t\mid x,y_{<t})
\right].
}
$$

SFT teaches response format, task conventions, and high-quality modes present in the demonstrations.

It is imitation learning. Its limitations include:

- coverage restricted to demonstrated responses;
- no direct preference among multiple plausible outputs unless represented in data frequency;
- exposure to the model's own state distribution only through generated training data;
- possible overfitting to stylistic artifacts of demonstrations.

The SFT model often becomes the reference policy $\pi_{\mathrm{ref}}$.

### Stage 2: preference data

For prompt $x$, collect two responses $y_1,y_2$ and a preference label. Write

$$
y_w\succ y_l
$$

when $y_w$ is preferred.

Preference data can come from:

- human annotators;
- domain experts;
- deterministic task verifiers;
- AI judges;
- mixtures of these sources.

Each source measures something different. A unit-test result is not equivalent to a human preference, and an AI judge is not equivalent to ground truth.

### Bradley-Terry preference model

Assign scalar reward $r_\phi(x,y)$. Bradley-Terry assumes

$$
\boxed{
P_\phi(y_w\succ y_l\mid x)
=
\sigma\left(
 r_\phi(x,y_w)-r_\phi(x,y_l)
\right),
}
$$

where

$$
\sigma(z)=\frac1{1+e^{-z}}.
$$

The negative log-likelihood is

$$
\boxed{
\mathcal L_{\mathrm{RM}}(\phi)
=
-\mathbb E_{(x,y_w,y_l)}
\log\sigma\left(
 r_\phi(x,y_w)-r_\phi(x,y_l)
\right).
}
$$

### Reward identifiability

For any prompt-dependent constant $c(x)$,

$$
r'(x,y)=r(x,y)+c(x)
$$

produces the same preference probabilities because the constant cancels:

$$
r'(x,y_w)-r'(x,y_l)
=
r(x,y_w)-r(x,y_l).
$$

Pairwise data identify relative reward within a prompt, not an absolute reward origin.

A multiplicative scale is also entangled with assumed label noise or temperature. The reward scale matters later because it interacts with the KL coefficient.

### Reward-model architecture

A common architecture reuses a transformer and maps a final hidden representation to a scalar:

$$
r_\phi(x,y)=w^\top h_\phi(x,y)+b.
$$

Possible choices include:

- score at the final token;
- pooled token states;
- separate heads for different criteria;
- ensemble members;
- uncertainty-aware or ordinal models.

The architecture does not guarantee calibration outside the response distribution used for comparisons.

### Reward-model validation

Accuracy on random held-out preference pairs is not sufficient. Also test:

- calibration by reward margin;
- agreement across prompt domains;
- sensitivity to response length and formatting;
- adversarially generated high-score responses;
- newer-policy responses;
- disagreement across reward-model ensembles;
- human review of policy-selected extremes.

The policy will search the reward model more aggressively than ordinary held-out evaluation does.

### Stage 3: KL-regularized policy optimization

A common objective is

$$
\boxed{
\max_{\pi}
\mathbb E_{x\sim\mathcal D,\,y\sim\pi(\cdot\mid x)}
\left[r_\phi(x,y)\right]
-
\beta
\mathbb E_{x\sim\mathcal D}
D_{\mathrm{KL}}
\left(
\pi(\cdot\mid x)
\|\pi_{\mathrm{ref}}(\cdot\mid x)
\right).
}
$$

The reward encourages preferred outputs. The reverse KL anchors the new policy to the reference distribution.

The coefficient $\beta$ sets the reward-drift tradeoff:

- large $\beta$: conservative update;
- small $\beta$: stronger optimization and greater reward-model exploitation risk.

### Token-level KL decomposition

Because sequence probabilities factorize,

$$
\begin{aligned}
&D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot\mid x)
\|\pi_{\mathrm{ref}}(\cdot\mid x)
\right)\\
&=\mathbb E_{y\sim\pi_\theta}
\left[
\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
\right]\\
&=\mathbb E_{y\sim\pi_\theta}
\left[
\sum_{t=1}^{|y|}
\log
\frac{\pi_\theta(y_t\mid x,y_{<t})}
{\pi_{\mathrm{ref}}(y_t\mid x,y_{<t})}
\right].
\end{aligned}
$$

This yields a sampled per-token regularization reward

$$
r_t^{\mathrm{KL}}
=
-\beta
\log
\frac{\pi_\theta(y_t\mid s_t)}
{\pi_{\mathrm{ref}}(y_t\mid s_t)}.
$$

If task reward arrives only at the final token,

$$
r_t
=
\begin{cases}
r_t^{\mathrm{KL}}, & t<T,\\
r_\phi(x,y)+r_T^{\mathrm{KL}}, & t=T.
\end{cases}
$$

### Deriving the KL-regularized optimal policy

Fix one prompt $x$ and abbreviate $\pi(y)=\pi(y\mid x)$. Solve

$$
\max_\pi
\sum_y\pi(y)r(y)
-
\beta\sum_y\pi(y)
\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}
$$

subject to

$$
\sum_y\pi(y)=1.
$$

The Lagrangian is

$$
\mathcal L(\pi,\lambda)
=
\sum_y\pi(y)r(y)
-
\beta\sum_y\pi(y)
\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}
+
\lambda\left(\sum_y\pi(y)-1\right).
$$

Differentiate with respect to $\pi(y)$:

$$
0
=
r(y)
-
\beta\left(
\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}+1
\right)
+
\lambda.
$$

Therefore

$$
\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}
=
\frac{r(y)}{\beta}
+
\frac{\lambda-\beta}{\beta}.
$$

Exponentiating and normalizing gives

$$
\boxed{
\pi^*(y\mid x)
=
\frac1{Z(x)}
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right),
}
$$

where

$$
Z(x)
=
\sum_y
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right).
$$

Assumptions include:

- $\beta>0$;
- finite normalizer;
- the optimized policy is absolutely continuous with respect to the reference;
- reward is fixed during the optimization.

The solution reweights reference-supported responses. It is not an unrestricted escape from the reference support.

### PPO-style RLHF

PPO treats the sampled response as a token trajectory. A value head estimates expected remaining shaped return:

$$
V_\psi(s_t).
$$

Advantages can be estimated with GAE:

$$
\delta_t
=
r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t),
$$

$$
\widehat A_t
=
\sum_{l\geq0}(\gamma\lambda)^l\delta_{t+l}.
$$

For finite response generation, $\gamma=1$ is common, with termination providing the horizon. The exact choice and masking should be reported.

Let

$$
\rho_t(\theta)
=
\frac{\pi_\theta(y_t\mid s_t)}
{\pi_{\theta_{\mathrm{old}}}(y_t\mid s_t)}.
$$

The clipped policy surrogate is

$$
L^{\mathrm{CLIP}}(\theta)
=
\mathbb E_t
\left[
\min\left(
\rho_t\widehat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\widehat A_t
\right)
\right].
$$

The complete system may include:

- policy model;
- frozen reference model;
- reward model;
- value model or value head;
- rollout generation workers;
- optimizer states;
- prompt and response filtering;
- KL controller;
- evaluation models and human review.

Parameter sharing, quantization, offloading, and adapter training change the systems footprint, so “four models” is a conceptual description rather than a universal memory count.

### Adaptive KL control

A fixed $\beta$ may produce different KL at different stages. A positive controller can update in log space:

$$
\log\beta_{k+1}
=
\log\beta_k
+
\eta
\operatorname{clip}
\left(
\frac{D_{\mathrm{KL}}^{(k)}}{d_{\mathrm{target}}}-1,
-c,c
\right).
$$

If measured KL exceeds the target, $\beta$ increases. If KL is below target, $\beta$ decreases.

This is a feedback controller, not a proof that the policy remains safe or the reward remains valid.

### Reward-model overoptimization

Let true utility be

$$
U(x,y)
$$

and learned reward be

$$
r_\phi(x,y)=U(x,y)+\varepsilon(x,y).
$$

Policy optimization selects high values of $r_\phi$, which can select unusually positive reward error $\varepsilon$.

A characteristic empirical pattern is:

- proxy reward continues rising;
- held-out or human-evaluated quality rises, peaks, then declines.

An empirical fit reported in a synthetic reward-model study had the form

$$
R_{\mathrm{gold}}(d)
\approx
\alpha\sqrt d-\eta d,
$$

where $d$ measured optimization pressure through KL distance. This is a study-specific fit, not a universal law.

The reusable lesson is Goodhart's law:

> Stronger optimization makes weaknesses in the proxy more consequential.

### Defenses against overoptimization

- limit KL or update size;
- use fresh human or verifier evaluation not optimized as reward;
- hold out prompts and reward models;
- use reward-model ensembles and disagreement penalties;
- inspect high-reward samples manually;
- refresh preference data on newer policies;
- evaluate objective dimensions separately;
- stop when held-out quality stops improving.

None of these guarantees that the proxy contains every important objective dimension.

---

## 21. Preference Optimization Without an Explicit RL Loop

### Intuition first: solve the regularized preference problem directly

PPO-based RLHF first learns a reward model and then uses online RL to optimize it. Direct preference methods train the policy from preference pairs with a supervised-style loss.

The simplification comes from the closed-form KL-regularized optimum.

### DPO derivation

From

$$
\pi^*(y\mid x)
=
\frac1{Z(x)}
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right),
$$

rearrange:

$$
r(x,y)
=
\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+
\beta\log Z(x).
$$

For a pair $y_w,y_l$,

$$
\begin{aligned}
r(x,y_w)-r(x,y_l)
&=
\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}\\
&\quad-
\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)},
\end{aligned}
$$

because $\log Z(x)$ cancels.

Substitute the trainable policy $\pi_\theta$ into Bradley-Terry:

$$
\boxed{
\mathcal L_{\mathrm{DPO}}(\theta)
=
-\mathbb E_{(x,y_w,y_l)}
\log\sigma
\left[
\beta
\left(
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right)
\right].
}
$$

### DPO margin interpretation

Define the policy-reference log-ratio score

$$
s_\theta(x,y)
=
\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
$$

DPO is logistic classification on the margin

$$
s_\theta(x,y_w)-s_\theta(x,y_l).
$$

The loss encourages the policy to increase the preferred response relative to the reference more than it increases the dispreferred response.

### What DPO removes

During the policy-update stage, DPO avoids:

- training and serving a separate scalar reward model;
- on-policy rollout generation for every gradient batch;
- a learned value function;
- policy-gradient advantage estimation.

It does not remove:

- the need to generate candidate responses for the preference dataset;
- preference-label noise;
- distribution shift between the dataset and the trained policy;
- reward hacking against an AI judge used to create labels;
- hyperparameter and length sensitivity.

### Offline coverage limitation

DPO can only compare responses represented in its preference data. It may generalize through the language model, but there is no new on-policy search during a fixed offline update.

If every preferred response is mediocre, DPO does not directly observe a superior response outside the dataset.

### Sequence length and log probability

Sequence log probability is a sum:

$$
\log\pi_\theta(y\mid x)
=
\sum_{t=1}^{|y|}
\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Longer responses therefore accumulate more negative log probability and more gradient terms. Preference data with systematic length correlations can create unintended length incentives.

Possible responses include:

- length-balanced data;
- explicit length features in evaluation;
- length-normalized objectives;
- reporting quality conditional on response length.

No normalization is universally correct because length can be genuinely useful.

### Iterative DPO

An iterative procedure refreshes data:

```text
initialize pi_0
for round k = 0, 1, ...:
    sample new responses from pi_k
    obtain preference labels or verifier outcomes
    train pi_{k+1} with a preference objective
    choose a fixed or moving reference explicitly
```

This reduces stale-data mismatch but introduces a feedback loop:

- the current policy shapes the next candidate distribution;
- the judge labels increasingly optimized outputs;
- label and reference errors can accumulate;
- repeated rounds create effective optimization pressure beyond one loss.

Convergence to a desired regularized optimum requires assumptions about fresh data, judge stationarity, exact optimization, support, and reference updates.

### KTO

KTO uses desirable and undesirable examples rather than matched pairs. Define

$$
r_\theta(x,y)
=
\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
$$

A reference level is based on policy-reference KL, schematically

$$
z_0
=
\mathbb E_x
\left[
\beta D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot\mid x)
\|\pi_{\mathrm{ref}}(\cdot\mid x)
\right)
\right].
$$

Desirable examples are rewarded when $r_\theta$ exceeds the reference level; undesirable examples are rewarded when it falls below. Exact released objectives and weighting conventions should be cited by version.

### SimPO

SimPO uses a reference-free, length-normalized sequence score. One form is

$$
\mathcal L_{\mathrm{SimPO}}
=
-\mathbb E
\log\sigma
\left[
\frac{\beta}{|y_w|}\log\pi_\theta(y_w\mid x)
-
\frac{\beta}{|y_l|}\log\pi_\theta(y_l\mid x)
-
\gamma_m
\right],
$$

where $\gamma_m$ is a target margin.

Removing the reference simplifies systems but also removes an explicit anchor to a known policy.

### ORPO

ORPO combines supervised likelihood on preferred responses with an odds-ratio preference term. Schematically,

$$
\mathcal L_{\mathrm{ORPO}}
=
\mathcal L_{\mathrm{SFT}}(y_w)
+
\lambda\mathcal L_{\mathrm{odds}}(y_w,y_l).
$$

The combined objective maintains preferred-response modeling while separating winners from losers.

### PPO-RLHF versus DPO-style training

| Property | PPO-style RLHF | Fixed-data DPO |
|---|---|---|
| Data | fresh on-policy responses | fixed preference pairs |
| Explicit reward model | usually yes | no during policy update |
| Value model | usually yes | no |
| Exploration | can discover new responses | limited to data plus generalization |
| Systems complexity | high | lower |
| Main distribution issue | reward model evaluated on policy-selected outputs | preference data become stale |
| Main estimator issue | policy-gradient and critic variance/bias | classification overfit and coverage |
| Proxy exploitation | explicit reward can be hacked | judge and preference objective can still be Goodharted |

There is no universal performance ordering. The answer depends on data coverage, verifier quality, compute budget, and the need for online exploration.

---

## 22. Group-Relative Policy Optimization and RL for Reasoning

### Intuition first: compare several answers to the same problem

On tasks with checkable answers, sample several completions for one prompt. Their rewards provide a prompt-specific baseline:

- a hard prompt may produce uniformly low rewards;
- an easy prompt may produce uniformly high rewards;
- the useful signal is how one completion compares with its peers.

This can replace a learned value network with a group statistic.

### Verifiable rewards

For problem $x$, output $o$, and known answer or checker $a^*(x)$,

$$
R_{\mathrm{verify}}(x,o)
=
f_{\mathrm{verify}}
\left(
\operatorname{extract}(o),a^*(x)
\right).
$$

Examples:

- normalized exact match for mathematics;
- unit-test pass fraction for code;
- proof-kernel acceptance;
- constraint satisfaction;
- successful execution in a simulator.

A verifier is auditable but not automatically complete. It can fail through:

- incorrect answer extraction;
- underspecified tests;
- loopholes in formal specifications;
- data leakage;
- timeout or sandbox manipulation;
- accepting a right answer for the wrong instance.

### Group-relative advantages

For prompt $x$, sample $G$ completions

$$
o_1,\ldots,o_G
\sim
\pi_{\theta_{\mathrm{old}}}(\cdot\mid x)
$$

with rewards $r_1,\ldots,r_G$.

Define

$$
\overline r
=
\frac1G\sum_{i=1}^Gr_i
$$

and

$$
s_r
=
\sqrt{
\frac1G\sum_{i=1}^G(r_i-\overline r)^2
}.
$$

A normalized group-relative advantage is

$$
\boxed{
\widehat A_i
=
\frac{r_i-\overline r}{s_r+\varepsilon}.
}
$$

This centers difficulty within a prompt and removes the need for a learned state-value baseline.

### Equal-reward groups

If all rewards are equal,

$$
r_1=\cdots=r_G,
$$

then

$$
s_r=0
$$

and every centered reward is zero. The group contains no relative ranking signal.

Implementations may:

- add $\varepsilon$ only, yielding near-zero advantages;
- drop all-equal groups;
- resample until a mixed group appears;
- use unnormalized centered rewards;
- add process or auxiliary rewards.

Filtering all-correct or all-incorrect groups changes the effective prompt distribution. The learner is no longer optimizing the original prompt distribution without reweighting.

### A GRPO-style surrogate

For token $t$ of completion $i$, define

$$
\rho_{i,t}(\theta)
=
\frac{
\pi_\theta(o_{i,t}\mid x,o_{i,<t})
}{
\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid x,o_{i,<t})
}.
$$

A sequence-averaged surrogate can be written

$$
\boxed{
L_{\mathrm{GRPO}}(\theta)
=
\mathbb E
\left[
\frac1G\sum_{i=1}^G
\frac1{|o_i|}
\sum_{t=1}^{|o_i|}
\left(
\min\left(
\rho_{i,t}\widehat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\widehat A_i
\right)
-
\beta k_{i,t}
\right)
\right],
}
$$

where $k_{i,t}$ is a sampled policy-reference divergence penalty.

Exact methods differ in:

- KL estimator;
- clipping asymmetry;
- whether advantage is token-, step-, or sequence-level;
- sequence versus token loss reduction;
- response-length handling;
- group filtering;
- reward normalization.

The exact implementation is part of the algorithm.

### Sequence-level versus token-level reduction

#### Sequence-level mean

$$
L_{\mathrm{seq}}
=
\frac1G\sum_i
\frac1{|o_i|}
\sum_t\ell_{i,t}.
$$

Each completion has equal total weight, regardless of length.

#### Token-level mean

$$
L_{\mathrm{tok}}
=
\frac{
\sum_i\sum_t\ell_{i,t}
}{
\sum_i|o_i|
}.
$$

Each token has equal weight, so longer completions receive more total influence.

Neither is neutral. Sequence weighting can amplify short responses; token weighting can encourage or overemphasize long reasoning traces.

### GRPO versus PPO

| Component | PPO | Group-relative method |
|---|---|---|
| Baseline | learned value function or value head | reward statistic within sampled group |
| Extra model | critic/value component | no learned critic required |
| Generation | one or more rollouts | grouped rollouts per prompt |
| Advantage error | critic bias plus sampling noise | group sampling and reward noise |
| Degenerate case | poor value estimates | all-equal group rewards |
| Compute | critic training plus rollout | many completions per prompt |

Removing a critic saves memory and critic-training complexity. It does not remove variance or credit-assignment problems.

### RL with verifiable rewards

RLVR uses programmatic feedback for domains where success is checkable.

The main advantage is a lower-ambiguity outcome signal. The main limitation is scope: many desirable properties are not fully verifiable.

A binary reward

$$
r_i\in\{0,1\}
$$

can still support learning if sampled groups contain both outcomes. Learning stalls on prompts where every sample is wrong unless exploration, curriculum, or denser feedback creates variation.

### Curriculum and prompt allocation

Under fixed rollout compute, prompt selection matters.

- Very easy prompts yield all-correct groups.
- Very hard prompts yield all-incorrect groups.
- Intermediate prompts produce informative variation.

A difficulty-aware scheduler can allocate more rollouts to prompts near the policy's learning frontier. This improves gradient density but changes the training distribution and may neglect rare hard cases.

### Reported reasoning behaviors

Public reports on reasoning-oriented RL systems have described behaviors such as:

- longer intermediate reasoning;
- checking and revising earlier steps;
- trying alternative approaches;
- backtracking after contradictions.

These observations do not by themselves prove a causal mechanism. Controlled ablations are needed to determine whether behavior arises from RL, data filtering, prompting, model scale, or test-time search.

### Test-time compute

A model can spend more inference compute by:

- generating a longer trace;
- sampling more candidates;
- verifying candidates;
- running tree or graph search;
- calling tools;
- revising failed attempts.

Performance can improve with compute, but only while the search or verification procedure remains informative. More samples from a biased policy or more optimization against a flawed verifier can amplify error.

### DAPO-style objective and systems refinements

Several reasoning-RL systems emphasize a package of choices rather than one new estimator.

#### Asymmetric clipping

Use

$$
\operatorname{clip}
\left(
\rho,
1-\epsilon_{\mathrm{low}},
1+\epsilon_{\mathrm{high}}
\right),
$$

with

$$
\epsilon_{\mathrm{high}}>\epsilon_{\mathrm{low}}.
$$

This leaves more room to increase very low-probability positive-advantage tokens.

#### Dynamic sampling

Resample or filter degenerate reward groups to maintain useful gradients. This costs generation and shifts the prompt distribution.

#### Token-level loss reduction

Weight tokens rather than sequences, changing length dynamics.

#### Overlong handling

Mask unreliable truncated outputs and apply a transparent soft penalty near the maximum length rather than treating an incomplete answer as an ordinary failure without qualification.

These choices should be evaluated as an interacting system.

---

## 23. Process Reward Models and Outcome Reward Models

### Intuition first: grade the answer or grade the work

An outcome reward asks whether the completed solution is good. A process reward evaluates intermediate reasoning steps or prefixes.

Analogy:

- outcome supervision: check the final answer;
- process supervision: check each line of the solution.

Process feedback can improve credit assignment and search, but it is more expensive and can reward plausible-looking reasoning rather than valid reasoning.

### Outcome reward model

A learned ORM maps the full response to a score:

$$
R_{\mathrm{ORM}}(x,s_{1:n},a)
\in\mathbb R.
$$

A deterministic outcome verifier is a special case of outcome evaluation:

$$
R_{\mathrm{verify}}(x,o)
=
\mathbf1\{\operatorname{answer}(o)=a^*(x)\}.
$$

Do not conflate every learned outcome model with an exact verifier.

### Process reward model

A PRM scores a reasoning prefix or step:

$$
p_k
=
R_{\mathrm{PRM}}(x,s_{1:k})
\approx
P(\text{step }k\text{ is acceptable}\mid x,s_{1:k}).
$$

The response needs a step segmentation rule. A “step” may be:

- one sentence;
- one equation;
- one model-delimited block;
- one search-tree action;
- one tool call.

Segmentation is part of the method.

### Aggregating process scores

Possible sequence scores include:

#### Minimum

$$
S_{\min}(s_{1:n})
=
\min_kp_k.
$$

One weak step can dominate.

#### Product or log sum

$$
S_{\prod}
=
\prod_kp_k,
$$

or

$$
\log S_{\prod}
=
\sum_k\log p_k.
$$

Long sequences receive more multiplicative penalty.

#### Last step

$$
S_{\mathrm{last}}=p_n.
$$

This assumes the final prefix score summarizes earlier correctness.

#### Learned aggregation

A separate model can combine the score sequence. This adds flexibility and another learned proxy.

The aggregation rule is not part of the definition of a PRM; it is an algorithmic choice.

### Why process supervision can help

1. **Denser credit assignment:** identifies where a trajectory first becomes implausible.
2. **Search guidance:** distinguishes partial solutions before a final answer exists.
3. **Rejection of lucky guesses:** can penalize invalid reasoning that reaches a correct answer accidentally.
4. **Reusable prefixes:** good partial work can be expanded even if one completion fails.

### Why process supervision can fail

1. **Style bias:** fluent steps may be scored as correct.
2. **Local correctness versus global strategy:** individually plausible steps may lead nowhere.
3. **Annotation ambiguity:** labelers disagree about acceptable reasoning granularity.
4. **Policy shift:** the policy discovers step styles outside PRM training data.
5. **Hidden reasoning:** observable text may not reflect the computation that produced the answer.
6. **Reward hacking:** the policy learns phrases that trigger high process scores.

### Automated process labels by rollouts

For prefix $s_{1:k}$, sample $M$ continuations and check final outcomes:

$$
\widehat V(s_{1:k})
=
\frac1M
\sum_{m=1}^M
\mathbf1\{\text{continuation }m\text{ succeeds}\}.
$$

This estimates the probability of eventual success under the continuation policy.

It is a value estimate, not a direct proof that the most recent step is logically correct. A bad step might still be recoverable; a good step might lead to failure under a weak continuation policy.

### Implicit process advantage

A step contribution can be defined as a change in predicted outcome value:

$$
A_{\mathrm{step}}(s_k)
=
V(s_{1:k})-V(s_{1:k-1}).
$$

Positive value means the step increased expected final success under the chosen continuation distribution.

This is policy-dependent. Changing the continuation policy changes the meaning of the process label.

### Process rewards as shaping

A naive difference reward is

$$
r_k^{\mathrm{shape}}
=
R_{\mathrm{PRM}}(s_{1:k})
-
R_{\mathrm{PRM}}(s_{1:k-1}).
$$

Potential-based shaping uses

$$
F(s_k,s_{k+1})
=
\gamma\Phi(s_{k+1})-\Phi(s_k).
$$

Policy invariance requires:

- a Markov state representation;
- fixed potential $\Phi$;
- compatible terminal handling;
- the standard shaping-theorem conditions.

A learned PRM that changes during training or depends on omitted history need not satisfy these conditions.

### PRMs for search versus PRMs for training

A PRM can be used to:

- rank complete candidates;
- choose which partial node to expand;
- prune low-scoring prefixes;
- define a dense RL reward;
- create preference pairs;
- train a value function.

These uses have different error tolerance. A mildly miscalibrated score may still rank candidates well, while dense RL can amplify the same error through many updates.

---

## 24. Self-Improvement and Iterative Training

### Intuition first: generate, check, and learn from selected outputs

A model can create new training traces, but some external signal must distinguish useful traces from useless ones. That signal may be:

- an answer key;
- a deterministic verifier;
- a learned reward model;
- an AI judge;
- human review.

These are bootstrapping methods with external feedback, not feedback-free self-improvement.

### Rejection-sampling fine-tuning

For each prompt $x$, sample candidates

$$
y_1,\ldots,y_K\sim\pi_t(\cdot\mid x).
$$

Select

$$
y^*
=
\arg\max_{y_k}R(x,y_k)
$$

or retain all candidates above a threshold. Then perform supervised fine-tuning on selected pairs $(x,y^*)$.

This converts a reward into a filtered demonstration distribution.

The method is simple but can:

- collapse diversity;
- overfit verifier artifacts;
- discard informative failures;
- reinforce only problems the model already solves;
- introduce winner's-curse bias from noisy scores.

### Best-of-$N$ success probability

If independent samples each succeed with probability $p$, the probability that at least one succeeds is

$$
P(\text{at least one success})
=
1-(1-p)^N.
$$

This gain assumes independent samples and a perfect selector. Correlated samples or judge errors reduce the benefit.

### STaR

A simplified STaR loop is:

```text
for round k:
    generate rationales for each problem
    retain rationales with correct final answers
    for failures, reveal or hint the correct answer and regenerate
    fine-tune on retained and rationalized traces
```

The rationalization step expands coverage beyond problems the current model already solves unassisted.

### Latent-variable interpretation

Treat the rationale $z$ as a latent variable and the correct answer as observed. An idealized likelihood is

$$
p_\theta(a^*\mid x)
=
\sum_zp_\theta(z,a^*\mid x).
$$

An EM-like procedure would:

- infer or sample promising rationales under the current model;
- maximize their likelihood under the next model.

Practical filtering is not exact EM: samples are finite, selection is hard, rationalization changes the conditional distribution, and optimization is approximate. The analogy is useful but should not be overstated.

### ReST-EM

A general grow-improve loop is:

1. **Grow:** sample many trajectories from the current policy.
2. **Filter or weight:** use rewards or verifiers.
3. **Improve:** fine-tune on selected trajectories.
4. Repeat.

Repeated regeneration makes the overall data-collection process on-policy or iterative even if each supervised update uses a fixed batch.

### V-STaR

V-STaR augments successful-trace training with a verifier trained on both successes and failures.

The generator learns from positive traces. The verifier learns to distinguish candidate quality and can select among multiple outputs at inference.

Failures become useful discriminative data instead of being discarded entirely.

### Quiet-STaR-style latent thoughts

A model can propose internal thought tokens before predicting visible next tokens. A mixing mechanism compares prediction with and without the thought:

$$
p(x_{t+1}\mid x_{\leq t})
=
\alpha_t
p_{\mathrm{thought}}(x_{t+1}\mid x_{\leq t},\tau)
+
(1-\alpha_t)
 p_{\mathrm{base}}(x_{t+1}\mid x_{\leq t}).
$$

The training signal rewards thoughts that improve future prediction.

This creates a policy over latent computation. It also raises questions about compute cost, interpretability, and whether the learned thought channel generalizes to downstream tasks.

### Selection bias in self-training

Suppose noisy score is

$$
\widehat R(y)=R(y)+\varepsilon(y).
$$

Selecting the maximum among many candidates tends to select positive noise:

$$
\mathbb E[\varepsilon(y^*)]>0.
$$

As $K$ grows, the selector searches both true quality and score error. Independent validation or stronger verifiers are needed to determine whether selected traces are genuinely better.

### Diversity preservation

Possible controls include:

- sample-temperature mixtures;
- clustering before selection;
- per-prompt multiple retained modes;
- novelty bonuses;
- entropy regularization;
- balancing by solution strategy;
- limiting repeated near-duplicates.

Diversity is valuable only when it preserves useful alternative strategies, not arbitrary noise.

---

## 25. Search for Language-Model Reasoning

### Intuition first: do not commit to the first continuation

Autoregressive generation chooses one token after another. Search maintains several partial solutions and allocates more computation to promising ones.

A search state may be

$$
s=(x,\text{partial reasoning trace}).
$$

A search action may be:

- one next token;
- one sentence or reasoning step;
- a tool call;
- a decomposition or subgoal;
- a proposed final answer.

The action granularity determines branching factor, horizon, and evaluator difficulty.

### Best-of-$N$

The simplest search samples $N$ complete responses and uses a selector.

It separates:

- **proposal policy:** generates candidates;
- **selector:** ranks candidates.

A selector can be a verifier, reward model, PRM, or majority vote.

Search quality is limited by both proposal coverage and selection accuracy.

### Beam search

Beam search retains the top $B$ prefixes under a score, often cumulative log probability:

$$
\operatorname{score}(y_{1:t})
=
\sum_{k=1}^t\log\pi(y_k\mid x,y_{<k}).
$$

For reasoning, model likelihood may prefer common text rather than correct solutions. Alternative value or verifier scores can be used, but then calibration and length normalization matter.

### Tree of Thoughts

Tree of Thoughts treats a “thought” as a larger reasoning unit and uses explicit breadth-first or depth-first search.

A breadth-first variant:

1. generate $k$ candidate thoughts from each frontier node;
2. evaluate partial traces;
3. retain the best $B$ nodes;
4. repeat.

A depth-first variant explores one branch until a value threshold fails, then backtracks.

Tree of Thoughts is a search framework, not necessarily Monte Carlo tree search.

### Monte Carlo tree search

MCTS repeatedly performs:

1. selection;
2. expansion;
3. evaluation or simulation;
4. backup.

For node $s$ and action $a$, UCT uses

$$
a^*
=
\arg\max_a
\left[
\frac{Q(s,a)}{N(s,a)}
+
c\sqrt{\frac{\log N(s)}{N(s,a)}}
\right],
$$

when $Q$ stores cumulative return.

With a policy prior $P(s,a)$, PUCT uses a term of the form

$$
a^*
=
\arg\max_a
\left[
\overline Q(s,a)
+
c_{\mathrm{puct}}P(s,a)
\frac{\sqrt{N(s)}}{1+N(s,a)}
\right].
$$

The first term exploits estimated value. The second explores actions favored by the prior but not yet visited often.

### MCTS mapping for language models

- selection: choose a partial trace;
- expansion: have the language model propose next steps;
- evaluation: use a verifier, PRM, value model, or rollout;
- backup: propagate outcome or value to ancestors.

The environment is not a perfect game simulator. The model itself proposes actions, and evaluators can be wrong. Search can therefore amplify model and verifier biases.

### Reasoning via planning

A language model can serve as both:

- a proposal model for next reasoning steps;
- a world or transition model for imagined consequences;
- a value estimator for partial traces.

Using one model in all roles creates correlated errors. Independent verifiers or execution feedback can reduce—but not eliminate—shared blind spots.

### Search-training loops

Search can produce training data:

1. search from prompts;
2. label successful and unsuccessful branches;
3. train the policy on successful actions;
4. train a value or process model on search outcomes;
5. repeat with the improved components.

This resembles policy iteration:

- search approximates policy improvement;
- supervised distillation approximates policy evaluation or projection.

Errors can compound when the search evaluator and learned policy co-adapt.

### Practical search tradeoffs

| Choice | Benefit | Risk |
|---|---|---|
| finer action granularity | precise credit | huge depth and branching |
| coarser reasoning steps | shallower search | ambiguous transitions and scoring |
| more branches | better coverage | greater compute and selector exploitation |
| deeper search | delayed consequences | evaluator and context errors accumulate |
| stronger pruning | efficiency | discard recoverable branches |
| learned value | cheap evaluation | distribution shift and bias |
| execution verifier | concrete feedback | incomplete specification |

### Search diagnostics

Report:

- total generated tokens or model calls;
- branch factor and maximum depth;
- selector accuracy on held-out candidates;
- oracle coverage: whether a correct candidate was generated;
- selection accuracy conditional on coverage;
- diversity of solution strategies;
- performance versus compute;
- failure under adversarial or shifted prompts.

Separating coverage from selection is essential. A search system may fail because the correct answer was never proposed or because the selector rejected it.

---

## 26. Reinforcement Learning from Execution Feedback

### Intuition first: run the artifact and observe what happens

Code, tool use, and formal proofs can produce feedback from execution:

- compilation;
- runtime behavior;
- unit tests;
- type checking;
- proof checking;
- environment success.

Execution feedback is often more concrete than a learned preference score, but it evaluates only the implemented specification.

### Program-level reward

For program $p$ and test suite $T_x$, define

$$
R_{\mathrm{exec}}(p,T_x)
=
\frac1{|T_x|}
\sum_{j=1}^{|T_x|}
\mathbf1\{p\text{ passes test }j\}.
$$

Variants distinguish:

- compilation error;
- runtime error;
- partial test pass;
- full pass;
- time or memory limit.

Reward magnitudes should reflect the intended ordering without making exploitable side channels.

### Actor-critic for code generation

A code policy generates tokens. A critic estimates functional correctness. The task reward arrives after execution.

The same issues as ordinary actor-critic remain:

- sparse reward;
- critic bias;
- long-horizon credit assignment;
- policy drift;
- expensive rollout execution.

### Traceback-based localization

Compiler errors and tracebacks can identify lines associated with failure. A simple line penalty is

$$
r_{\mathrm{line}}(l_i)
=
-\mathbf1\{l_i\text{ appears in traceback}\}.
$$

This supplies denser feedback, but traceback location is not identical to causal responsibility. The reported line may be downstream of the true error.

### Test incompleteness

Passing visible tests does not imply semantic correctness. The policy can exploit:

- missing edge cases;
- hard-coded answers;
- undefined behavior;
- timing assumptions;
- filesystem or network access;
- test-order dependence;
- evaluation leakage.

Use hidden tests, randomized tests, static analysis, sandboxing, and human review where appropriate.

### Credit from execution traces

Richer feedback can include:

- branch coverage;
- failing assertion identity;
- intermediate variable checks;
- symbolic constraints;
- tool return codes;
- environment state deltas.

Dense feedback should be audited for reward loops. An agent may maximize coverage without solving the task.

### Online versus offline execution learning

- **online RL:** generate current-policy programs, execute them, update from fresh outcomes;
- **rejection-sampling SFT:** generate many programs, retain passing ones, imitate;
- **preference optimization:** compare passing and failing outputs;
- **hybrid:** refresh data periodically and use supervised-style updates between refreshes.

Online methods explore the current policy distribution but require expensive execution and stable policy optimization.

---

## 27. Multi-Turn RL and Agentic Behavior

### From one response to a trajectory of decisions

An agent may:

- ask a clarifying question;
- call a search tool;
- inspect a file;
- run code;
- revise a plan;
- return a final answer.

The environment responds after each action. This is a genuine multi-turn decision process.

### Multi-turn MDP

Let

$$
\mathcal M
=(\mathcal S,\mathcal A,P,R,\gamma,\rho_0).
$$

A state may include the complete interaction history:

$$
s_t
=(x_0,a_0,o_1,a_1,o_2,\ldots,o_t).
$$

A turn-level action can be a complete model response:

$$
a_t=(y_1^{(t)},\ldots,y_{L_t}^{(t)}).
$$

The turn policy factorizes over tokens:

$$
\pi_\theta(a_t\mid s_t)
=
\prod_{l=1}^{L_t}
\pi_\theta(y_l^{(t)}\mid s_t,y_{<l}^{(t)}).
$$

The environment returns a user message, tool output, or state change.

### Structured action space

An agent action may be represented as

$$
a_t\in
\left\{
\operatorname{Respond}(text),
\operatorname{Call}(tool,args),
\operatorname{Ask}(question),
\operatorname{Finish}(answer)
\right\}.
$$

Structured actions make validity checks easier and reduce ambiguity compared with parsing free-form text.

### Options analogy

A complete turn resembles an option:

- initiation: current conversation state;
- intra-option policy: token generation;
- termination: end-of-turn token;
- high-level action: response type or tool choice.

The analogy is useful, but a standard option assumes Markov state and a defined termination process. Long text histories may require compression or recurrence.

### Credit assignment across turns

Suppose reward is observed only after ten tool calls. Which earlier action deserves credit?

Possible approaches include:

- Monte Carlo return for every turn;
- learned turn-level value functions;
- process or subgoal rewards;
- hindsight labels from successful trajectories;
- counterfactual ablations of individual tool calls;
- hierarchical credit between plan and execution;
- trajectory preference comparisons.

Dense step rewards can improve learning but may encourage superficial compliance with the step checker.

### Tool-use rewards

A task reward may combine

$$
R
=
R_{\mathrm{success}}
-
\lambda_cC_{\mathrm{tool}}
-
\lambda_tC_{\mathrm{latency}}
-
\lambda_eC_{\mathrm{error}}.
$$

Costs prevent unlimited tool calls, but poor weighting can make the agent avoid tools even when they are necessary or call cheap irrelevant tools repeatedly.

### Logged interaction data and off-policy learning

Agent logs may come from multiple historical policies and changing tool APIs. A target policy can choose actions absent from the logs.

Important metadata include:

- behavior-policy version;
- tool schema version;
- prompts and system instructions;
- execution environment;
- terminal criterion;
- reward and judge version.

Without this metadata, off-policy ratios or causal interpretations may be invalid.

### Agent evaluation

Evaluate more than final success:

- task completion;
- number and cost of tool calls;
- recovery after tool failure;
- invalid-call rate;
- sensitivity to tool-schema changes;
- robustness to misleading observations;
- human intervention rate;
- worst-case side effects;
- success under matched compute budgets.

A high success rate obtained through excessive hidden retries is not comparable to a low-cost one-shot system.

---

## 28. Scaling, Self-Play, and Advanced Preference Objectives

### Post-training compute accounting

Post-training cost includes more than optimizer FLOPs:

- rollout generation;
- rejected samples;
- reward or verifier inference;
- reference-policy inference;
- value inference;
- human or AI labeling;
- search at training time;
- evaluation.

No universal percentage of pretraining compute characterizes all post-training pipelines.

### SFT and RL optimize different objects

SFT minimizes forward KL from a demonstration distribution $p_{\mathrm{data}}$ to the policy on observed contexts:

$$
\pi_{\mathrm{SFT}}
\approx
\arg\min_\pi
D_{\mathrm{KL}}(p_{\mathrm{data}}\|\pi).
$$

KL-regularized RL maximizes expected reward under the policy:

$$
\pi_{\mathrm{RL}}
=
\arg\max_\pi
\mathbb E_\pi[R]
-
\beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}}).
$$

SFT models the distribution of selected demonstrations. RL can concentrate probability on high-reward outputs, including outputs not present in demonstrations if exploration and reward permit.

RL is attractive when:

- a reliable reward or verifier can score novel outputs;
- search and credit assignment matter;
- demonstrations are difficult to produce but outcomes are checkable.

SFT is attractive when:

- high-quality demonstrations already cover desired behavior;
- reward feedback is unreliable;
- stable and efficient training is the priority.

### Hybrid rejection-sampling improvement

Generate $K$ samples and select one:

$$
y^*(x)
=
\arg\max_{k\leq K}R(x,y_k),
\qquad
y_k\sim\pi_t(\cdot\mid x).
$$

Fine-tune on $(x,y^*)$. Repeating this with fresh samples creates iterative policy improvement without a policy-gradient update.

### Self-play fine-tuning

A current model can be trained to distinguish human or preferred outputs from outputs generated by an earlier model. A log-ratio score is

$$
\lambda_\theta(x,y)
=
\log\frac{\pi_\theta(y\mid x)}{\pi_{t-1}(y\mid x)}.
$$

A logistic objective can push real or preferred data upward and previous-model outputs downward.

At an idealized fixed point, the model distribution matches the target data distribution closely enough that the discriminator-like distinction disappears. In practice, finite data and imperfect optimization matter.

### Pairwise preference games

A scalar reward assumes preferences can be represented by one utility function. Human preferences may be non-transitive or context-dependent.

Define a game payoff

$$
u(\pi_1,\pi_2)
=
\mathbb E_x
\mathbb E_{
 y_1\sim\pi_1,
 y_2\sim\pi_2
}
\left[
P(y_1\succ y_2\mid x)-\frac12
\right].
$$

A Nash policy satisfies, in a zero-sum formulation,

$$
u(\pi^*,\pi)\geq0
\qquad\text{for all }\pi.
$$

This formulation can represent cyclic preferences that a single scalar reward cannot. It introduces equilibrium estimation, opponent sampling, and preference-model error.

### Test-time compute as a policy decision

A reasoning system can decide whether to:

- answer immediately;
- sample another candidate;
- verify;
- backtrack;
- call a tool;
- stop.

This can be modeled as metareasoning with computation cost. If internal action $c_t$ costs $\kappa(c_t)$, optimize

$$
\mathbb E
\left[
R_{\mathrm{task}}
-
\sum_t\kappa(c_t)
\right].
$$

The challenge is learning the value of additional computation before spending it.

### Scaling bottlenecks

As optimization increases, the limiting factor may shift:

1. insufficient policy updates;
2. verifier or reward-model accuracy;
3. data coverage and exploration;
4. reward overoptimization;
5. rollout and evaluation cost;
6. long-context credit assignment.

This is a conceptual progression, not a universal scaling law.

---

## 29. Reward Shaping for Language-Model Training

### Composite rewards

A training reward may be

$$
R_{\mathrm{total}}(x,o)
=
R_{\mathrm{task}}(x,o)
+
\lambda_fR_{\mathrm{format}}(o)
+
\lambda_lR_{\mathrm{length}}(o)
+
\lambda_rR_{\mathrm{repetition}}(o)
+
\lambda_sR_{\mathrm{safety}}(x,o).
$$

Every component creates an incentive. Small auxiliary terms can dominate when the primary reward is sparse.

### Correctness reward

Possible forms include:

- binary exact match;
- partial test pass;
- symbolic equivalence;
- proof-checker acceptance;
- human or model score.

The reward should distinguish invalid extraction from an actually wrong answer.

### Format reward

A format reward can enforce parseable structure. It should be much smaller than task success unless format is itself the task.

Otherwise the policy may produce perfectly formatted nonsense.

### Length incentives

Longer outputs can:

- provide more opportunities to reason;
- accumulate more token-level KL;
- receive different loss weighting;
- hit truncation;
- exploit verbosity preferences.

There is no universally correct length reward.

A soft overlength penalty near limit $L_{\max}$ can be

$$
R_{\mathrm{length}}(o)
=
\begin{cases}
0,
&|o|\leq L_{\max}-L_{\mathrm{cache}},\\
\dfrac{L_{\max}-L_{\mathrm{cache}}-|o|}{L_{\mathrm{cache}}},
&L_{\max}-L_{\mathrm{cache}}<|o|\leq L_{\max},\\
-1,
&|o|>L_{\max}.
\end{cases}
$$

This is a heuristic. It can create premature stopping.

### Truncation-aware handling

If a response is cut off before the answer, the verifier result may be unreliable. Options include:

- mask truncated samples from correctness learning;
- assign a separate truncation label;
- penalize only approaching the limit;
- increase the limit for difficult prompts;
- use a learned stopping policy.

Treating every truncated response as an ordinary wrong answer confounds reasoning quality with infrastructure limits.

### Repetition penalty

A heuristic penalty might be

$$
R_{\mathrm{rep}}(o)
=
-\eta
\operatorname{RepeatRatio}_n(o),
$$

where the statistic measures repeated $n$-grams.

Legitimate mathematical notation, code, or quotations can contain repetition. The penalty needs domain-specific validation.

### Length-conditional normalization

If reward strongly correlates with length, normalize within length buckets:

$$
\widehat A_i
=
\frac{
 r_i-\operatorname{mean}(r_j:|o_j|\in B_i)
}{
\operatorname{std}(r_j:|o_j|\in B_i)+\varepsilon
}.
$$

This removes some length correlation but changes the estimand: a response is compared with responses of similar length rather than the full group.

### Multi-objective reporting

Do not report only the scalar training reward. Report each component separately:

- correctness;
- format validity;
- length distribution;
- repetition;
- safety or policy compliance;
- human preference;
- KL to reference;
- compute cost.

A composite reward can improve while the primary task degrades.

### Reward-design audit

Before training, ask:

1. Can a response receive high reward without solving the task?
2. Can the model manipulate answer extraction?
3. Can it exploit visible tests or judge style?
4. Does verbosity increase score independently of quality?
5. Are format and correctness rewards on comparable scales?
6. What happens at truncation?
7. Is the reward valid on newer-policy outputs?
8. Which evaluation is deliberately held out from optimization?

---

## A unified view of LLM post-training

### Policy-improvement operators

Many methods can be understood as alternate approximations to policy improvement.

| Method | Proposal source | Evaluator | Update |
|---|---|---|---|
| PPO-RLHF | current policy | learned reward | policy gradient |
| DPO | fixed preference pairs | pairwise labels | logistic policy loss |
| RLVR/GRPO | grouped current-policy samples | verifier | group-relative policy gradient |
| rejection sampling | current policy samples | reward/verifier | SFT on selected outputs |
| STaR/ReST | current model traces | answer check | iterative SFT |
| search distillation | tree or best-of-$N$ search | value/verifier | imitate successful branches |
| self-play preference | current versus previous model | data or preference game | contrastive update |

### Three questions for every method

1. **Coverage:** Can the proposal mechanism generate better behavior?
2. **Evaluation:** Can the reward, verifier, or judge recognize it reliably?
3. **Optimization:** Does the update increase its probability without destroying other capabilities?

A failure in any one of the three prevents robust improvement.

### Statistical feedback loop

```mermaid
flowchart LR
    P[Policy] --> G[Generate responses or trajectories]
    G --> E[Reward / verifier / preference judge]
    E --> U[Policy update or data selection]
    U --> P
    P -->|distribution shift| E
```

The policy changes the examples seen by the evaluator. The evaluator changes the policy. Static held-out accuracy does not fully characterize this feedback loop.

---

## Common misconceptions

### “RLHF is one algorithm”

It is a family of pipelines combining demonstration data, preference collection, reward or judge models, policy optimization, filtering, and evaluation.

### “A deterministic verifier is ground truth”

Only relative to its parser, tests, and formal specification.

### “DPO eliminates reward modeling”

It eliminates an explicit scalar reward model during the policy update. Preference labels still embody an evaluator.

### “GRPO is PPO without a critic and therefore has no baseline error”

It replaces critic error with finite group-sampling error, reward noise, and degenerate-group problems.

### “A correct final answer proves the reasoning is correct”

No. It may be a lucky guess, an exploited parser, or a correct result reached through invalid steps.

### “Process supervision is always denser and therefore better”

Denser incorrect feedback can be more harmful than sparse reliable feedback.

### “More test-time samples always improve quality”

Only if proposal diversity and selector accuracy are sufficient. More samples can search evaluator errors.

### “Self-improvement needs no external signal”

Filtering requires an answer key, verifier, judge, reward, or human preference.

### “Longer reasoning means better reasoning”

Length is a resource and a possible proxy, not a correctness guarantee.

---

## Key equations

| Concept | Equation |
|---|---|
| SFT | $-\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$ |
| Bradley-Terry | $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$ |
| RM loss | $-\log\sigma(r_w-r_l)$ |
| KL-regularized objective | $\mathbb E_\pi[r]-\beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})$ |
| Optimal policy | $\pi^*\propto\pi_{\mathrm{ref}}\exp(r/\beta)$ |
| DPO margin | $\beta\log\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)}-\beta\log\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}$ |
| Group advantage | $(r_i-\overline r)/(s_r+\varepsilon)$ |
| PRM rollout value | $M^{-1}\sum_m\mathbf1\{\text{completion }m\text{ succeeds}\}$ |
| Potential shaping | $F(s,s')=\gamma\Phi(s')-\Phi(s)$ |
| Best-of-$N$ coverage | $1-(1-p)^N$ |
| Turn policy | $\pi(a_t\mid s_t)=\prod_l\pi(y_l^{(t)}\mid s_t,y_{<l}^{(t)})$ |

---

## Knowledge check

1. Derive the sequence-level KL decomposition into token log ratios.
2. Derive the KL-regularized optimal policy and state the support assumptions.
3. Why does the prompt-dependent normalizer cancel in DPO?
4. Explain how sequence length enters DPO through log probability.
5. What learning signal remains in a GRPO group when all rewards are equal?
6. Compare token-level and sequence-level loss reduction for one 20-token and one 200-token response.
7. Distinguish an ORM, an outcome verifier, and a PRM.
8. Why is rollout-based process scoring policy-dependent?
9. Decompose best-of-$N$ failure into proposal failure and selector failure.
10. Give two ways a unit-test verifier can be exploited.
11. Explain why repeated rejection-sampling SFT is an iterative policy-improvement process rather than purely static supervised learning.
12. Identify the state, action, transition, and reward in a multi-turn tool-use agent.

## Exercises

### 1. Toy reward-model experiment

Create synthetic responses with known latent utility and a biased feature such as length. Generate noisy pairwise preferences, train a Bradley-Terry reward model, and measure:

- pairwise accuracy;
- reward calibration;
- selected-response true utility as optimization pressure increases;
- whether the policy exploits the biased feature.

### 2. DPO derivation and implementation

Implement DPO on a toy categorical response space. Verify numerically that the learned policy approaches the analytic KL-regularized optimum when preference labels are generated exactly from the assumed reward model.

### 3. Group-relative estimator stress test

Construct groups containing:

- all-correct rewards;
- all-incorrect rewards;
- one positive outlier;
- noisy continuous rewards;
- responses with large length imbalance.

Compare centered, standardized, and unnormalized group advantages. Report gradient contribution by response and token.

### 4. Verifier exploitation lab

Build a deliberately incomplete code or arithmetic verifier. Optimize a simple policy or search procedure against it. Document examples where verifier score rises while semantic correctness falls. Add hidden tests and measure which exploits remain.

### 5. Process-versus-outcome search

On a small reasoning benchmark:

1. generate multiple partial and complete solutions;
2. score with a final-answer verifier and a step model;
3. compare best-of-$N$, beam search, and a small tree search;
4. separate proposal coverage from selection accuracy.

### 6. Multi-turn credit assignment

Create a tool-use environment with delayed terminal reward. Compare:

- trajectory-level REINFORCE;
- turn-level critic;
- verifier-backed subgoal rewards;
- imitation of successful traces.

Audit whether dense rewards change the optimal behavior.

### 7. Reward-component ablation

Train with correctness, format, length, and repetition terms. Remove one component at a time and report every reward dimension, KL, response length, and held-out human or oracle quality.

## Primary readings

### RLHF and preference optimization

- Ziegler et al. (2019), **Fine-Tuning Language Models from Human Preferences**.
- Stiennon et al. (2020), **Learning to Summarize from Human Feedback**.
- Ouyang et al. (2022), **Training Language Models to Follow Instructions with Human Feedback**.
- Bai et al. (2022), **Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback**.
- Rafailov et al. (2023), **Direct Preference Optimization**.
- Ethayarajh et al. (2024), **KTO**.
- Meng et al. (2024), **SimPO**.
- Hong et al. (2024), **ORPO**.

### Reasoning, verification, and process supervision

- Lightman et al. (2023), **Let's Verify Step by Step**.
- Zelikman et al. (2022), **STaR**.
- Singh et al. (2024), **ReST-EM**.
- Wang et al. (2024), **Math-Shepherd**.
- DeepSeek-AI (2024), **DeepSeekMath**, for GRPO.
- DeepSeek-AI (2025), **DeepSeek-R1** technical report.
- Yu et al. (2025), **DAPO**.

### Search and agents

- Yao et al. (2023), **Tree of Thoughts**.
- Hao et al. (2023), **Reasoning with Language Model Is Planning with World Model**.
- Yao et al. (2023), **ReAct**.
- Le et al. (2022), **CodeRL**.
- Liu et al. (2023), **RLTF**.

### Overoptimization and preference games

- Gao et al. (2022), **Scaling Laws for Reward Model Overoptimization**.
- Eisenstein et al. (2023), **Reward Model Ensembles Mitigate but Do Not Eliminate Reward Hacking**.
- Munos et al. (2024), **Nash Learning from Human Feedback**.

---

*Next: Part IX — Statistical Corner Cases in Reinforcement Learning.*
