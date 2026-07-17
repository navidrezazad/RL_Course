# Part V — Model-Based Reinforcement Learning

## Learning objectives

By the end of this chapter, you should be able to:

- distinguish a model of the environment from a value function or policy;
- explain where model-based and model-free methods lie on a continuum;
- derive the Dyna update pattern and the receding-horizon objective used by model-predictive control;
- explain why low one-step prediction error does not imply reliable long-horizon planning;
- separate epistemic model uncertainty from irreducible environment stochasticity;
- describe the data flow in Dyna, PETS-style planning, MuZero, and Dreamer;
- choose rollout horizons, terminal values, or fallback policies based on model reliability;
- design diagnostics that test whether a planner is exploiting model error.

### Standing assumptions

We use an MDP

$$
\mathcal M=(\mathcal S,\mathcal A,P,r,\gamma,\rho_0).
$$

A learned model is denoted

$$
\widehat{\mathcal M}_\phi
=(\mathcal S,\mathcal A,\widehat P_\phi,\widehat r_\phi,\gamma,\rho_0).
$$

The model may predict observations, latent states, rewards, termination, or only the quantities required by a planner. A model is useful for control only to the extent that its predictions remain reliable on the state-action distribution induced by planning and policy improvement.

---

## 11. Learning and Using World Models

### Intuition first: learn enough physics to think before acting

A model-free agent learns a direct mapping from experience to values or actions. A model-based agent also learns or uses a description of how the environment responds:

$$
(s,a)\longmapsto (r,s').
$$

Once the agent has a model, it can simulate candidate futures without paying for every real interaction.

This creates a basic tradeoff:

- **model reuse:** one real transition may support many planning updates;
- **model bias:** imagined experience can be systematically wrong.

A model-based agent is not automatically more intelligent. It has simply moved some of the difficulty from value or policy learning into prediction and planning.

### A continuum, not a binary distinction

Methods differ in how much they rely on a model.

| Method | Model use | Planning at decision time? | Learned value or policy? |
|---|---|---:|---:|
| Q-learning | none | no | value |
| Dyna | synthetic transitions for extra updates | usually no | value or policy |
| Model-based value expansion | short imagined rollout inside a target | no | value or policy |
| MPC | optimize action sequences in a model | yes | optional terminal value |
| MuZero | learned latent dynamics inside tree search | yes | policy and value also learned |
| Dreamer | imagined latent trajectories train actor-critic | usually no expensive search at deployment | actor and critic |

The important question is not merely “Does the algorithm have a model?” It is:

> Where does the model enter the learning and decision pipeline, and what happens when it is wrong?

### Known models and learned models

Dynamic programming in Part II was already model-based: it assumed that $P$ and $r$ were known.

When the model is learned, a basic one-step predictor might be

$$
\widehat s_{t+1}=f_\phi(s_t,a_t),
\qquad
\widehat r_{t+1}=g_\phi(s_t,a_t).
$$

For deterministic dynamics, one may minimize

$$
L(\phi)
=
\mathbb E_{(s,a,r,s')\sim\mathcal D}
\left[
\|f_\phi(s,a)-s'\|^2
+
\lambda_r\bigl(g_\phi(s,a)-r\bigr)^2
\right].
$$

For stochastic dynamics, a probabilistic model is more appropriate:

$$
\widehat P_\phi(s'\mid s,a),
$$

trained by negative log likelihood:

$$
L_P(\phi)
=
-\mathbb E_{(s,a,s')\sim\mathcal D}
\left[
\log\widehat P_\phi(s'\mid s,a)
\right].
$$

The model may also predict termination:

$$
\widehat p_\phi(d_{t+1}=1\mid s_t,a_t).
$$

Termination errors can be especially damaging because they alter whether future rewards are included at all.

### Generative models versus expected models

A **generative model** can sample

$$
(\widehat R_{t+1},\widehat S_{t+1})
\sim
\widehat P_\phi(\cdot,\cdot\mid S_t,A_t).
$$

An **expected model** may return only quantities such as

$$
\widehat r(s,a)
\quad\text{and}\quad
\mathbb E_{\widehat P}[V(S')\mid s,a].
$$

Planning algorithms that branch over possible outcomes need a distribution or simulator. A Bellman-style expected backup may need only expected next-value information.

### Observation-space and latent-space models

A model can predict:

1. **raw observations:** pixels, proprioception, or text;
2. **task-state variables:** position, velocity, inventory;
3. **latent states:** compressed representations learned for prediction or control;
4. **value-relevant quantities only:** rewards, policies, and values needed by search.

Predicting every pixel can waste capacity on details irrelevant to decisions. Latent models can be more efficient, but their representations may omit information that later becomes important.

### Prediction loss is not planning loss

A model is commonly trained with an average prediction loss under the dataset distribution:

$$
\mathbb E_{(s,a)\sim d_{\mathcal D}}
\left[
\ell\bigl(\widehat P_\phi(\cdot\mid s,a),P(\cdot\mid s,a)\bigr)
\right].
$$

A planner cares about errors under a different distribution:

$$
(s,a)\sim d_{\pi_{\text{plan}}}.
$$

Even a small average error can be dangerous if it is concentrated on actions the planner finds attractive.

This is the control-specific form of distribution shift:

> The planner searches for high predicted return, so it also searches for places where the model is optimistically wrong.

### A one-step Bellman-error bound

Suppose, uniformly over $(s,a)$,

$$
|r(s,a)-\widehat r(s,a)|\leq\varepsilon_r
$$

and

$$
\|P(\cdot\mid s,a)-\widehat P(\cdot\mid s,a)\|_1
\leq\varepsilon_P.
$$

For any bounded $V$,

$$
\begin{aligned}
&\left|
\left(r(s,a)+\gamma\mathbb E_P[V(S')]\right)
-
\left(\widehat r(s,a)+\gamma\mathbb E_{\widehat P}[V(S')]\right)
\right|\\
&\qquad\leq
\varepsilon_r
+
\gamma\varepsilon_P\|V\|_\infty.
\end{aligned}
$$

The exact constant depends on whether total variation is defined as half the $L_1$ distance. The lesson is invariant: transition error is multiplied by the scale of future value.

If rewards are bounded by $R_{\max}$ and $\gamma<1$, then

$$
\|V\|_\infty\leq\frac{R_{\max}}{1-\gamma}.
$$

For a fixed policy, contraction arguments yield a simulation-lemma-style bound of the form

$$
\|V_{\mathcal M}^\pi-V_{\widehat{\mathcal M}}^\pi\|_\infty
\leq
\frac{\varepsilon_r}{1-\gamma}
+
\frac{\gamma\varepsilon_PR_{\max}}{(1-\gamma)^2},
$$

under the stated uniform assumptions and the chosen norm convention.

This is a worst-case bound, not a prediction of empirical error. It also fixes $\pi$. Planning is harder because the learned policy itself depends on the model and can select the model's largest errors.

### Why rollout error compounds

Suppose a deterministic model makes a small state error at the first imagined step. The second prediction is then evaluated at an input that may not occur in the real dataset. Further errors are therefore not independent copies of the first error; the model can drift into increasingly unsupported states.

This produces two mechanisms:

1. **recursive error propagation:** later predictions depend on earlier predicted states;
2. **distributional drift:** imagined states move away from the model's training distribution.

A low teacher-forced one-step loss tests predictions on real states. It does not directly test free-running rollouts on model-generated states.

### Epistemic and aleatoric uncertainty

#### Aleatoric uncertainty

The environment may be intrinsically stochastic:

$$
P(S'\mid s,a)
$$

has genuine spread even with unlimited data. This uncertainty cannot be eliminated by collecting more samples at the same $(s,a)$.

#### Epistemic uncertainty

The model may be uncertain because data are limited. Different plausible models fit the observed data but disagree elsewhere.

This uncertainty can shrink with informative data.

The distinction matters:

- aleatoric uncertainty should be represented in the predictive distribution;
- epistemic uncertainty should make the planner cautious or motivate exploration.

### Ensembles as an uncertainty heuristic

Train $K$ models on different bootstrap samples, initializations, or data orderings:

$$
\widehat f_1,\ldots,\widehat f_K.
$$

For a candidate transition, use disagreement such as

$$
u(s,a)
=
\frac1K
\sum_{k=1}^K
\left\|
\widehat f_k(s,a)-\overline f(s,a)
\right\|^2,
$$

where

$$
\overline f(s,a)=\frac1K\sum_{k=1}^K\widehat f_k(s,a).
$$

High disagreement can indicate unsupported inputs. It is not automatically calibrated uncertainty: shared architecture, data, optimization, and inductive bias can produce shared blind spots.

---

## Dyna: integrate learning, acting, and planning

### Core idea

Dyna uses each real transition in two ways:

1. update the value function or policy directly;
2. update a model that generates additional synthetic transitions.

```mermaid
flowchart LR
    E[Real environment] -->|s,a,r,s'| D[Replay / experience]
    D --> R[Direct RL update]
    D --> M[Model update]
    M -->|imagined transitions| P[Planning updates]
    R --> Q[Value or policy]
    P --> Q
    Q -->|action| E
```

### Tabular Dyna-Q

For each real interaction:

```text
observe real transition (s, a, r, s')
Q(s,a) <- Q-learning update from the real transition
model(s,a) <- estimated reward and next state

repeat n_plan times:
    sample a previously observed pair (s_tilde, a_tilde)
    sample or predict (r_tilde, s_tilde') from the model
    Q(s_tilde,a_tilde) <- Q-learning update from the imagined transition
```

The real update grounds learning in actual experience. Planning spreads information to other previously modeled state-action pairs.

### What extra planning updates do—and do not—mean

If one real transition is followed by $50$ model updates, the agent has performed $51$ optimization updates. It has not obtained $51$ independent real observations.

Synthetic updates can be valuable because they propagate known information quickly. Their statistical value is limited by:

- model accuracy;
- coverage of sampled planning states;
- correlation among imagined targets;
- the stability of the value learner.

### Dyna-Q+

In changing environments, a state-action pair not tried recently may have changed. Dyna-Q+ adds an exploration bonus that grows with time since last real use, schematically

$$
r^+(s,a)
=
r(s,a)+\kappa\sqrt{\tau(s,a)},
$$

where $\tau(s,a)$ is elapsed time since the pair was executed. The bonus encourages the agent to recheck stale parts of its model.

### Prioritized sweeping

Uniformly sampling modeled transitions can waste planning updates. Prioritized sweeping focuses on states whose values may change most.

If a transition produces TD error

$$
\delta=r+\gamma\max_{a'}Q(s',a')-Q(s,a),
$$

then predecessors of $s$ are inserted into a priority queue with priority related to

$$
P(s\mid \bar s,\bar a)|\delta|.
$$

Large downstream changes are propagated backward first.

This is an early example of a general principle:

> Planning computation should be allocated where it can most change the decision.

---

## Model-Predictive Control

### Intuition first: plan, act once, then reconsider

MPC repeatedly solves a finite-horizon planning problem from the current real state. It executes only the first action of the best sequence and replans after observing the real next state.

At state $s_t$, choose an action sequence

$$
a_{t:t+H-1}
=(a_t,a_{t+1},\ldots,a_{t+H-1})
$$

to maximize predicted return:

$$
\max_{a_{t:t+H-1}}
\mathbb E_{\widehat{\mathcal M}}
\left[
\sum_{k=0}^{H-1}\gamma^k
\widehat r(\widehat S_{t+k},a_{t+k})
+
\gamma^H V_{\mathrm{term}}(\widehat S_{t+H})
\right].
$$

Then execute only $a_t$.

### Why replanning helps

The model may be wrong, but after one real step the controller receives a corrected state observation. Replanning prevents an entire open-loop action sequence from being executed under accumulated model error.

This is the **receding-horizon** principle.

### Planning horizon and terminal value

A longer horizon can expose delayed consequences but increases sensitivity to model error and computation.

A learned terminal value

$$
V_{\mathrm{term}}(s)
$$

can summarize rewards beyond the model rollout. This creates a hybrid target:

- short horizon: more trust in the critic;
- long horizon: more trust in the model.

The best horizon depends on which estimator is more reliable in the relevant region.

### Random shooting

Sample $N$ candidate action sequences from a proposal distribution, simulate each, and choose the sequence with largest predicted return.

This is simple and parallelizable, but inefficient in high-dimensional or long-horizon action spaces.

### Cross-Entropy Method

CEM iteratively fits a proposal distribution to high-scoring action sequences.

```text
initialize a distribution q_0 over action sequences
for iteration j = 0, ..., J - 1:
    sample N sequences from q_j
    evaluate their predicted returns
    select the top rho fraction as elites
    fit q_{j+1} to the elite sequences
return the mean or best sequence from the final distribution
```

For a Gaussian sequence distribution with mean $m_j$ and covariance $\Sigma_j$, the elite maximum-likelihood update is

$$
m_{j+1}
=
\frac1{|\mathcal E_j|}
\sum_{u\in\mathcal E_j}u,
$$

$$
\Sigma_{j+1}
=
\frac1{|\mathcal E_j|}
\sum_{u\in\mathcal E_j}
(u-m_{j+1})(u-m_{j+1})^\top.
$$

Smoothing these updates can prevent premature collapse.

### Model-Predictive Path Integral control

MPPI uses soft weighting rather than a hard elite set. For sampled perturbation sequence $i$ with predicted return $J_i$, a schematic normalized weight is

$$
w_i
=
\frac{\exp(J_i/\lambda)}
{\sum_j\exp(J_j/\lambda)}.
$$

The nominal action sequence is shifted toward high-weight perturbations. Exact MPPI objectives include control-cost and sampling-distribution terms; the exponential weighting is the central intuition, not the complete derivation.

### MPC failure modes

- The optimizer exploits model inaccuracies.
- The horizon is too short to see delayed effects.
- The horizon is too long for reliable prediction.
- Candidate-sequence search misses useful action modes.
- The terminal value is poorly calibrated.
- Model uncertainty is ignored.
- Inference latency is too high for the control rate.

---

## Probabilistic ensembles and PETS-style planning

PETS combines:

- probabilistic neural dynamics;
- an ensemble for epistemic uncertainty;
- trajectory sampling through stochastic models;
- MPC, often with CEM.

A probabilistic model may predict Gaussian parameters:

$$
S_{t+1}
\sim
\mathcal N\!\left(
\mu_\phi(S_t,A_t),
\Sigma_\phi(S_t,A_t)
\right).
$$

Different particles sample both model identity and transition noise. This separates, imperfectly, uncertainty about the dynamics from stochasticity within a dynamics model.

A planner can penalize uncertain trajectories:

$$
J_{\text{pess}}(\tau)
=
\mathbb E[\widehat G(\tau)]
-
\beta\operatorname{Uncertainty}(\tau).
$$

Pessimism can prevent model exploitation, but too much pessimism blocks useful novelty.

---

## Short model rollouts and model-based value expansion

### Why short rollouts are often safer

Instead of optimizing a policy entirely inside a learned model, use only a few imagined steps and then bootstrap from a value function.

An $H$-step model-based target is

$$
\widehat G_t^{(H)}
=
\sum_{k=0}^{H-1}
\gamma^k\widehat R_{t+k+1}
+
\gamma^HV(\widehat S_{t+H}).
$$

As $H$ increases:

- critic dependence decreases;
- model dependence increases;
- synthetic reward information extends farther;
- compounding model error grows.

### MBPO-style principle

Model-Based Policy Optimization uses short model rollouts starting from real replay states. The synthetic transitions augment real replay rather than replacing it entirely.

Starting imagined rollouts from real states reduces the chance that the first model input is already unsupported. Short horizons limit drift.

A rollout horizon can be scheduled upward as model validation improves, but a fixed schedule is only a heuristic. A stronger system adapts horizon to local uncertainty or prediction error.

---

## Policy-induced model error

### The feedback loop

```mermaid
flowchart LR
    D[Dataset from current policy] --> M[Fit model]
    M --> P[Plan or improve policy]
    P --> N[New policy visits new states]
    N --> D
```

The model determines the policy, and the policy determines the next model-training distribution. This feedback can be beneficial—new data repairs the model—or unstable—the planner repeatedly enters unsupported regions.

### Model exploitation test

A direct diagnostic is to compare predicted and realized returns for planned trajectories:

$$
\operatorname{Gap}
=
\widehat G_{\text{model}}
-
G_{\text{real}}.
$$

If the gap grows as optimization becomes more aggressive, the planner may be selecting model errors.

Useful stress tests include:

- increase the number of planning candidates while holding real data fixed;
- lengthen the model horizon;
- compare high- and low-ensemble-disagreement trajectories;
- execute plans under perturbed dynamics;
- replace the learned model with the real simulator in a controlled environment.

If predicted return rises while real return falls, more planning is amplifying model bias rather than improving control.

### Dataset aggregation for models

One remedy is iterative data collection:

1. fit the model on current data;
2. plan with the model;
3. execute cautiously in the real environment;
4. add the resulting transitions;
5. refit.

This resembles DAgger: train on the distribution induced by the learner rather than only the original dataset.

Safety-critical systems may add a fallback controller when uncertainty exceeds a threshold.

---

## World Models

The World Models architecture separates representation, dynamics, and control.

### 1. Vision model

A variational autoencoder maps an observation to a latent variable:

$$
z_t\sim q_\phi(z_t\mid o_t),
$$

and reconstructs

$$
\widehat o_t\sim p_\psi(o_t\mid z_t).
$$

A standard evidence lower bound contains reconstruction and KL terms:

$$
\mathcal L_{\mathrm{VAE}}
=
-\mathbb E_{q_\phi(z\mid o)}[\log p_\psi(o\mid z)]
+
D_{\mathrm{KL}}
\left(q_\phi(z\mid o)\|p(z)\right).
$$

### 2. Memory model

An RNN models latent dynamics:

$$
h_t=\operatorname{RNN}(h_{t-1},z_t,a_t),
$$

and an MDN head predicts a mixture distribution for $z_{t+1}$.

### 3. Controller

A compact controller maps latent state and memory to an action:

$$
a_t=C_\theta(z_t,h_t).
$$

The controller can be optimized in the learned “dream” environment.

### Central risk

A controller trained only in imagination can exploit inaccuracies invisible to the model-training objective. Dream randomization or model stochasticity can make exploitation harder, but does not prove transfer to the real environment.

---

## MuZero

### Key idea: predict what search needs, not every observation

MuZero learns a latent model used inside Monte Carlo tree search. It has three main functions.

#### Representation

Map observation history to an initial latent state:

$$
h_0=h_\theta(o_{\leq t}).
$$

#### Dynamics

Given latent state and action, predict the next latent state and reward:

$$
(r_k,h_k)=g_\theta(h_{k-1},a_k).
$$

#### Prediction

Predict policy logits and value:

$$
(p_k,v_k)=f_\theta(h_k).
$$

The latent state need not reconstruct the observation. It needs to support accurate rewards, values, and search policies.

### Search and training loop

1. Encode the current observation history.
2. Run MCTS in latent space.
3. Use visit counts to define an improved search policy.
4. Act in the real environment.
5. Train unrolled predictions against observed rewards, value targets, and search policies.

A schematic unrolled loss is

$$
\mathcal L(\theta)
=
\sum_{k=0}^{K}
\left[
\ell_r(r_{t+k},\widehat r_k)
+
\ell_v(z_{t+k},\widehat v_k)
+
\ell_p(\pi_{t+k}^{\mathrm{MCTS}},\widehat p_k)
\right]
+
c\|\theta\|^2.
$$

The value target $z_{t+k}$ may combine observed rewards and a bootstrapped value.

### What MuZero changes conceptually

Classical model learning asks:

> Can the model predict the next observation?

MuZero asks:

> Can the latent transition support planning decisions that predict reward, value, and policy targets?

This task-focused representation can ignore irrelevant observation detail. It can also hide model defects that do not appear in the training targets until search visits a new regime.

---

## Dreamer

### Recurrent state-space model

Dreamer learns a latent dynamics model with deterministic and stochastic components.

A simplified recurrent state-space model uses

$$
h_t=f_\phi(h_{t-1},z_{t-1},a_{t-1}),
$$

posterior state

$$
z_t\sim q_\phi(z_t\mid h_t,o_t),
$$

and prior state

$$
\widehat z_t\sim p_\phi(z_t\mid h_t).
$$

The posterior incorporates the real observation. The prior predicts without it and is therefore used for imagination.

The model learns to predict quantities such as:

- observations or embeddings;
- rewards;
- continuation or termination;
- latent-state consistency.

### Imagination-based actor-critic

Start from latent states inferred from real replay data. Then:

1. sample actions from the actor;
2. advance the latent prior;
3. predict rewards and continuation;
4. compute imagined $\lambda$-returns;
5. update actor and critic from imagined trajectories.

A finite imagined return can be written

$$
V_t^\lambda
=
\widehat r_{t+1}
+
\gamma\widehat c_{t+1}
\left[
(1-\lambda)v_\psi(h_{t+1},z_{t+1})
+
\lambda V_{t+1}^\lambda
\right],
$$

where $\widehat c_{t+1}$ predicts continuation.

The critic minimizes

$$
L_V(\psi)
=
\mathbb E
\left[
\left(v_\psi(h_t,z_t)-\operatorname{sg}(V_t^\lambda)\right)^2
\right],
$$

where $\operatorname{sg}$ denotes stop-gradient.

The actor maximizes imagined returns, with gradients obtained through the learned dynamics or through a policy-gradient estimator depending on the implementation.

### Why Dreamer can be efficient

Many actor-critic updates occur in latent imagination rather than through new real interaction. The representation, model, actor, and critic are trained jointly enough that the latent state is useful for control.

### Dreamer failure modes

- latent features omit a task-relevant variable;
- continuation predictions create termination errors;
- imagined trajectories drift off support;
- actor gradients exploit differentiable model artifacts;
- reward predictions are accurate on average but wrong for selected actions.

---

## Choosing a model-based strategy

| Situation | Plausible strategy | Main check |
|---|---|---|
| Small known MDP | dynamic programming or exact planning | computational scale |
| Expensive continuous control, moderate-dimensional state | probabilistic ensemble plus MPC | model disagreement versus real error |
| Need fast deployment policy | Dyna, short model rollouts, or Dreamer-style actor | synthetic-to-real return gap |
| Complex observations | latent model | whether latent state preserves control-relevant information |
| Board game or structured search | latent/tree-search method | search calibration and model consistency |
| Highly chaotic or weakly predictable dynamics | stronger model-free baseline or very short model use | model horizon at which errors become decision-changing |

### When model-based methods are attractive

- Real interactions are expensive.
- Dynamics have exploitable structure.
- Planning computation is cheaper than environment interaction.
- Objectives may change and can be replanned without retraining everything.
- Safety constraints can be checked in simulation, with appropriate conservatism.

### When model-free methods may be simpler

- A fast simulator provides abundant interaction.
- Long-horizon predictions are unreliable.
- The environment is highly stochastic or partially observed.
- Deployment latency rules out online planning.
- A strong model-free baseline already solves the task robustly.

Hybrid methods are often preferable because they combine model reuse with real-data grounding.

---

## A model-validation protocol for control

### 1. One-step predictive quality

Report held-out likelihood or prediction error, stratified by state-action region rather than only one global mean.

### 2. Free-running rollout quality

Initialize from real states and compare predicted trajectories with real or simulator trajectories as horizon increases.

### 3. Reward and termination calibration

A visually plausible state prediction can still have the wrong reward or terminal flag.

### 4. Policy-shift evaluation

Evaluate the model on data from policies newer or more aggressive than the model-training policy.

### 5. Disagreement calibration

Check whether ensemble disagreement predicts actual rollout or return error.

### 6. Planner exploitation test

Increase planning optimization pressure while holding model data fixed. Compare predicted and realized returns.

### 7. Ablate model horizon

Measure performance for horizons $H\in\{0,1,3,5,10,\ldots\}$. A sharp decline at larger $H$ is evidence of compounding model bias.

### 8. Compare against the real simulator

When possible, run the same planner with:

- the learned model;
- the true simulator;
- no planning.

This separates planning-search failure from learned-model failure.

---

## Common misconceptions

### “Model-based RL means predicting pixels”

No. A model may operate in state space, latent space, or only in the reward/value quantities used by planning.

### “Low validation loss means the model is safe for planning”

No. Average one-step loss under old data may miss errors selected by the planner.

### “An ensemble gives calibrated uncertainty”

Not automatically. Ensemble members can share blind spots.

### “Longer planning is always better”

Longer horizons expose delayed rewards but also accumulate model error.

### “Synthetic transitions multiply the amount of real data”

They multiply computation and target reuse, not independent environmental evidence.

### “Replanning eliminates model bias”

Replanning corrects the state after each real step, but the selected first action can still be based on an incorrect imagined future.

### “A latent model that cannot reconstruct observations is defective”

Not necessarily. MuZero-style models intentionally predict decision-relevant quantities rather than every observation detail.

---

## Chapter summary

1. Model-based RL learns or uses transition and reward structure to support planning or synthetic learning.
2. A model's value depends on accuracy under the planner-induced state-action distribution, not only the training distribution.
3. Dyna uses real experience directly and through model-generated planning updates.
4. MPC repeatedly plans over a finite horizon, executes one action, and replans from the real next state.
5. Short rollouts plus a terminal value trade model error against critic error.
6. Ensembles can expose epistemic uncertainty but require calibration tests.
7. MuZero learns latent dynamics tailored to tree search; Dreamer trains actor-critic components on imagined latent trajectories.
8. The decisive diagnostic is whether predicted improvement survives contact with the real environment.

---

## Knowledge check

1. Why is dynamic programming model-based even though it does not learn a neural world model?
2. Give a formal distinction between a generative model and an expected model.
3. Explain why teacher-forced one-step prediction can be accurate while free-running rollout prediction fails.
4. Derive the one-step Bellman-error bound from reward and transition-model error.
5. Why can a planner exploit a model even if the model is unbiased on average under the dataset?
6. Explain the difference between aleatoric and epistemic uncertainty.
7. What does Dyna gain from synthetic updates, and what information does it not gain?
8. Why can a short rollout plus a terminal value outperform either a zero-step or very long rollout?
9. What quantities does MuZero's model predict, and why does it not need to reconstruct observations?
10. In Dreamer, what is the difference between the posterior and prior latent state?

## Exercises

### 1. Dyna gridworld

Implement tabular Q-learning and Dyna-Q on a changing gridworld.

- Match the number of real environment steps.
- Vary planning updates per real step.
- Add an obstacle after learning has begun.
- Compare Dyna-Q and Dyna-Q+.
- Explain adaptation in terms of model staleness and exploration.

### 2. Rollout-error experiment

Fit a deterministic or probabilistic model on a small continuous-control dataset.

1. measure one-step prediction error;
2. measure free-running state error for horizons $1$ through $50$;
3. measure return-prediction error over the same horizons;
4. repeat under a policy not represented in the training data.

### 3. Ensemble calibration

Train at least five dynamics models. Bin imagined transitions by ensemble disagreement and report actual prediction error in each bin. Determine whether disagreement is monotonic and calibrated enough to serve as a stopping rule.

### 4. MPC horizon study

Implement random-shooting or CEM MPC. Sweep:

- planning horizon;
- number of candidate sequences;
- terminal value on/off;
- uncertainty penalty on/off.

Report both predicted and realized return. Identify the point at which additional optimization begins to exploit model error.

### 5. Model-based value expansion

Construct targets

$$
\widehat G_t^{(H)}
=
\sum_{k=0}^{H-1}\gamma^k\widehat R_{t+k+1}
+
\gamma^HV(\widehat S_{t+H})
$$

for several $H$. With access to a simulator, decompose target mean-squared error into empirical bias and variance.

### 6. Latent-state audit

For a latent world model, train probes to predict known task variables from the latent state. Identify variables that are predictable from observations but missing from the latent representation, and test whether their absence changes control performance.

## Primary readings

- Sutton (1991), **Dyna, an Integrated Architecture for Learning, Planning, and Reacting**.
- Moore and Atkeson (1993), **Prioritized Sweeping**.
- Chua et al. (2018), **Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models**.
- Janner et al. (2019), **When to Trust Your Model: Model-Based Policy Optimization**.
- Ha and Schmidhuber (2018), **World Models**.
- Schrittwieser et al. (2020), **Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model**.
- Hafner et al. (2020–2023), the **Dreamer** family.

---

*Next: Part VI — Advanced Topics in Reinforcement Learning.*
