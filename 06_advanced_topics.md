# Part VI — Advanced Topics

## Learning objectives and scope

This chapter is a structured survey of six major research areas. It is not a substitute for a specialized course in any one of them.

By the end, you should be able to:

- state the formal problem each area is trying to solve;
- identify the central statistical or computational obstacle;
- derive the core equations behind representative methods;
- distinguish a reusable principle from an algorithm-specific heuristic;
- identify the assumptions that make a method plausible;
- design a stress test that could reveal when the method fails.

### Prerequisites

Parts I–V, especially Bellman equations, policy gradients, function approximation, support mismatch, and model error.

---

## 12. Exploration Strategies

### Intuition first: information has long-term value

An agent must sometimes choose an action that looks worse under its current estimates because the action may reveal information that improves future decisions.

This is the exploration-exploitation dilemma:

- **exploitation:** choose the action currently believed to be best;
- **exploration:** choose an action partly because of what it may teach us.

Random exploration is often enough in small problems. In long-horizon tasks, however, useful discoveries may require a coordinated sequence of actions. Independent random deviations at each step can destroy that coordination.

### Bandit baseline: $\varepsilon$-greedy

With probability $1-\varepsilon$, choose a greedy action. With probability $\varepsilon$, choose from an exploration distribution, often uniform:

$$
A_t=
\begin{cases}
\arg\max_a Q_t(a), & \text{with probability }1-\varepsilon,\\
\text{random action}, & \text{with probability }\varepsilon.
\end{cases}
$$

Advantages:

- simple;
- robust to reward-scale changes;
- ensures persistent action coverage when $\varepsilon>0$.

Limitations:

- all non-greedy actions are explored without regard to uncertainty;
- one-step randomization is weak for temporally extended exploration;
- constant $\varepsilon$ prevents convergence to a deterministic greedy policy;
- rapidly decaying $\varepsilon$ can freeze an early mistake.

### Boltzmann exploration

A softmax policy based on action values is

$$
\pi_\tau(a\mid s)
=
\frac{\exp(Q(s,a)/\tau)}
{\sum_{a'}\exp(Q(s,a')/\tau)}.
$$

The temperature $\tau>0$ controls spread:

- $\tau\to0$: nearly greedy;
- $\tau\to\infty$: nearly uniform.

Boltzmann exploration uses relative value estimates, but its behavior changes if rewards are rescaled. It is not automatically uncertainty-aware: a high estimated value may reflect confidence or estimation error.

### Upper confidence bounds in bandits

For a stationary stochastic bandit, UCB1 chooses

$$
A_t
=
\arg\max_a
\left[
\widehat\mu_t(a)
+
\sqrt{\frac{2\log t}{N_t(a)}}
\right].
$$

The first term exploits estimated reward. The second is an optimism bonus that shrinks as the action is sampled.

Under the bandit assumptions, UCB obtains logarithmic expected regret in time for suboptimal arms.

> [!WARNING]
> Replacing $N_t(a)$ with $N_t(s,a)$ inside a large MDP does not automatically inherit the bandit guarantee. State visitation depends on earlier actions, transition uncertainty matters, and many states may never be revisited.

### Optimism in an MDP

The reusable principle is:

> Construct a plausible optimistic model or value estimate, then act as if the optimistic possibility were true.

A schematic optimistic action value is

$$
Q^+(s,a)
=
\widehat Q(s,a)+b(s,a),
$$

where $b(s,a)$ is large when uncertainty is high.

In tabular finite-horizon RL, theoretically grounded bonuses depend on visit counts, horizon, confidence level, and propagated transition uncertainty. In deep RL, bonuses are usually learned heuristics rather than exact confidence bounds.

### Count-based exploration

In a tabular state space, a common intrinsic bonus is

$$
r_t^{\mathrm{count}}
=
\frac{\beta}{\sqrt{N(S_t)}}
$$

or

$$
r_t^{\mathrm{count}}
=
\frac{\beta}{\sqrt{N(S_t,A_t)}}.
$$

The bonus is large for rare states or actions and decays with visitation.

#### Pseudo-counts

For high-dimensional observations, exact equality is unhelpful. A density model $\rho$ can define a pseudo-count. Let

- $\rho(s)$ be the density before updating on $s$;
- $\rho'(s)$ be the density after one additional update on $s$.

Matching this change to a tabular count yields

$$
\widehat N(s)
=
\frac{\rho(s)\bigl(1-\rho'(s)\bigr)}
{\rho'(s)-\rho(s)}.
$$

A useful density model must improve its assigned probability when observing a state. If the model generalizes poorly or forgets, the pseudo-count can cease to behave like novelty.

### Prediction-error curiosity

Intrinsic motivation adds a learned reward:

$$
r_t^{\mathrm{total}}
=
r_t^{\mathrm{external}}
+
\beta r_t^{\mathrm{intrinsic}}.
$$

A forward-model bonus is

$$
r_t^{\mathrm{intrinsic}}
=
\left\|
\widehat\phi_{t+1}-\phi(S_{t+1})
\right\|^2,
$$

where

$$
\widehat\phi_{t+1}=f_\psi(\phi(S_t),A_t).
$$

Large prediction error is treated as novelty.

### Intrinsic Curiosity Module

ICM learns a feature representation using an inverse model:

$$
\widehat A_t
=g_\eta(\phi(S_t),\phi(S_{t+1})).
$$

The forward model predicts the next feature from the current feature and action. The inverse-model objective encourages features that retain action-relevant information while discarding some uncontrollable observation noise.

This reduces, but does not eliminate, the **noisy-TV problem**: an agent may seek stochastic observations that remain unpredictable but are not useful.

### Random Network Distillation

RND uses:

- a fixed random target network $f$;
- a trainable predictor $g_\psi$.

The intrinsic reward is

$$
r_t^{\mathrm{RND}}
=
\left\|
g_\psi(S_t)-f(S_t)
\right\|^2.
$$

Familiar states become easier to predict. Novel states retain higher error.

RND avoids learning an action-conditioned forward model, but its bonus can still be distorted by:

- stochastic observations;
- nonstationary preprocessing;
- catastrophic forgetting;
- uneven predictor capacity;
- reward normalization choices.

### Information-gain exploration

A more explicitly Bayesian objective rewards reduction in uncertainty about latent environment parameters $\Theta$:

$$
r_t^{\mathrm{IG}}
=
D_{\mathrm{KL}}
\left(
 p(\Theta\mid\mathcal D_{t+1})
\,\|\,
 p(\Theta\mid\mathcal D_t)
\right).
$$

The expected information gain of an action is

$$
\mathbb E_{S_{t+1}}
\left[
D_{\mathrm{KL}}
\left(
 p(\Theta\mid\mathcal D_t,S_{t+1})
\,\|\,
 p(\Theta\mid\mathcal D_t)
\right)
\right].
$$

This targets learnable uncertainty rather than raw surprise. Exact Bayesian inference is usually intractable in deep RL, so practical methods approximate the posterior.

### Deep exploration with randomized value functions

Bootstrapped DQN maintains several value heads. At the start of an episode, one head is selected and used consistently for action choice.

This creates **temporally coherent exploration**: the agent follows one plausible value hypothesis over many steps rather than injecting independent random actions at every step.

The broader principle is posterior sampling:

1. sample a plausible environment or value hypothesis;
2. act optimally under that hypothesis for a meaningful duration;
3. update beliefs from the resulting trajectory.

### Go-Explore

Go-Explore separates discovery from robust execution.

#### Phase 1: explore from an archive

Maintain an archive of interesting states. Repeatedly:

1. select an archived state;
2. return to it, using reset access or a learned return policy;
3. explore outward;
4. add newly discovered states and trajectories.

#### Phase 2: robustify

Train a policy to reproduce successful trajectories under environment stochasticity, often using imitation or RL.

The method addresses two different failures:

- **detachment:** the agent leaves a promising region and cannot return;
- **derailment:** random exploration prevents it from following a delicate path.

### Exploration diagnostics

| Diagnostic | Question |
|---|---|
| state visitation histogram | Is novelty actually increasing coverage? |
| success by exploration seed | Is discovery reliable or lucky? |
| intrinsic versus external reward | Is the agent optimizing curiosity instead of the task? |
| bonus decay | Does a familiar state become less rewarding? |
| model disagreement calibration | Does uncertainty predict real error? |
| trajectory diversity | Are explorations coherent or merely noisy? |
| held-out state coverage | Does the method generalize novelty rather than memorize pixels? |

### Exploration design principle

A good exploration signal should be:

- high for learnable, decision-relevant uncertainty;
- low for irreducible noise;
- consistent across enough time to reach new regions;
- scaled so it does not permanently dominate the task reward.

---

## 13. Multi-Agent Reinforcement Learning

### Intuition first: other learners make the world move

In single-agent RL, the transition law is assumed stationary. In multi-agent RL, one agent's environment includes the policies of the other agents. When they learn, the effective dynamics change.

This turns ordinary control into a game.

### Markov games

A discounted Markov game with $N$ agents can be written

$$
\mathcal G
=
\left(
\mathcal S,
\{\mathcal A_i\}_{i=1}^N,
P,
\{r_i\}_{i=1}^N,
\gamma,
\rho_0
\right).
$$

At state $s$, agents choose joint action

$$
\mathbf a=(a_1,\ldots,a_N).
$$

The environment transitions according to

$$
P(s'\mid s,\mathbf a),
$$

and agent $i$ receives

$$
r_i(s,\mathbf a).
$$

Settings include:

- **fully cooperative:** all agents share a reward;
- **zero-sum:** one agent's gain is another's loss;
- **general-sum:** incentives partly align and partly conflict.

In decentralized partially observed games, agent $i$ sees observation $o_i$ rather than the full state.

### Joint policies and values

For joint policy

$$
\boldsymbol\pi(\mathbf a\mid s)
=
\prod_i\pi_i(a_i\mid o_i),
$$

agent $i$ has value

$$
V_i^{\boldsymbol\pi}(s)
=
\mathbb E_{\boldsymbol\pi}
\left[
\sum_{t=0}^{\infty}\gamma^tR_{i,t+1}
\mid S_0=s
\right].
$$

An optimal response generally depends on the other agents' policies. There may be no single policy that is best against every opponent.

### Independent learners

The simplest baseline lets each agent run a single-agent algorithm while treating other agents as part of the environment.

This is attractive because it scales and requires no centralized information. It violates stationarity assumptions because

$$
P_i^{(t)}(s'\mid s,a_i)
=
\sum_{\mathbf a_{-i}}
P(s'\mid s,a_i,\mathbf a_{-i})
\prod_{j\neq i}\pi_j^{(t)}(a_j\mid o_j)
$$

changes as the other policies change.

Symptoms include:

- replay data becoming stale quickly;
- cycling strategies;
- unstable value targets;
- apparent environmental randomness caused by other learners;
- convergence to poor coordination conventions.

### Centralized training, decentralized execution

CTDE permits global information during training while requiring local policies at deployment.

- **centralized critic:** conditions on the state and possibly all agents' actions;
- **decentralized actors:** agent $i$ acts using only $o_i$ and allowed messages.

This reduces critic ambiguity during training without requiring centralized control at execution.

### Value decomposition

In a cooperative game, a centralized action-value function is

$$
Q_{\mathrm{tot}}(s,\mathbf a).
$$

#### VDN

Value Decomposition Networks assume an additive factorization:

$$
Q_{\mathrm{tot}}(s,\mathbf a)
=
\sum_{i=1}^NQ_i(o_i,a_i).
$$

Then each agent can choose its local maximizing action and the joint choice maximizes the sum.

The additive restriction can be too weak for interactions that require non-additive coordination.

#### QMIX

QMIX uses a state-conditioned mixing network:

$$
Q_{\mathrm{tot}}(s,\mathbf a)
=
f_s\left(Q_1(o_1,a_1),\ldots,Q_N(o_N,a_N)\right).
$$

It enforces

$$
\frac{\partial Q_{\mathrm{tot}}}{\partial Q_i}\geq0.
$$

This monotonicity implies

$$
\arg\max_{\mathbf a}Q_{\mathrm{tot}}(s,\mathbf a)
=
\left(
\arg\max_{a_1}Q_1(o_1,a_1),
\ldots,
\arg\max_{a_N}Q_N(o_N,a_N)
\right).
$$

Thus decentralized greedy execution is consistent with the centralized value.

The cost is representational: some joint action-value functions cannot be represented by a monotonic factorization.

### Centralized critics and MAPPO

MAPPO applies PPO-style updates to decentralized actors while using a centralized value critic:

$$
V_\phi(s)
\quad\text{or}\quad
V_\phi(s,o_1,\ldots,o_N).
$$

The critic can explain reward variation caused by teammates more effectively than a local-observation critic. The actors remain

$$
\pi_{\theta_i}(a_i\mid o_i).
$$

MAPPO's strength is often practical simplicity rather than a unique theoretical guarantee.

### Multi-agent credit assignment

In a cooperative task, a shared terminal reward does not identify which agent's action mattered.

A counterfactual baseline asks what would have happened if agent $i$ changed its action while teammates kept theirs fixed. COMA uses an advantage of the form

$$
A_i(s,\mathbf a)
=
Q(s,\mathbf a)
-
\sum_{a_i'}
\pi_i(a_i'\mid o_i)
Q(s,(a_i',\mathbf a_{-i})).
$$

This isolates agent $i$'s contribution relative to its own action distribution.

The critic must estimate counterfactual joint actions accurately, which becomes difficult as the joint action space grows.

### Communication

A communication policy may produce a message

$$
m_i=\mu_i(o_i,h_i)
$$

that influences other agents' actions.

Questions include:

- who sends to whom;
- bandwidth and delay;
- whether messages are differentiable during training;
- robustness to missing or adversarial messages;
- whether the learned protocol transfers to new team sizes.

Emergent communication can coordinate behavior, but a message code is not necessarily interpretable or stable under policy updates.

### Self-play

In a two-player zero-sum game, repeated approximate best responses create a curriculum:

$$
\pi_{k+1}\approx\operatorname{BestResponse}(\pi_k).
$$

Naive self-play can cycle. Rock-paper-scissors is the simplest example: a best response to the current opponent need not be robust to earlier strategies.

Mitigations include:

- opponent pools;
- fictitious play against an average of past policies;
- population-based training;
- league training;
- equilibrium-oriented meta-solvers.

### Evaluating multi-agent systems

A single win rate against the latest opponent is insufficient. Report:

- a cross-play matrix among policy checkpoints;
- performance against fixed reference opponents;
- exploitability when computable;
- robustness to teammate or opponent replacement;
- performance under communication failure;
- seed and population variability.

A policy can improve against its training population while becoming more exploitable outside it.

---

## 14. Hierarchical Reinforcement Learning

### Intuition first: reason at more than one timescale

A flat policy chooses a primitive action at every step. Hierarchical RL introduces temporally extended decisions such as “go to the doorway,” “pick up the key,” or “navigate to room three.”

This can improve:

- long-horizon credit assignment;
- exploration;
- transfer of reusable skills;
- interpretability of high-level plans.

A poor hierarchy can also constrain the agent to the wrong abstractions.

### Options

An option $\omega$ is a triple

$$
\omega=(\mathcal I_\omega,\pi_\omega,\beta_\omega),
$$

where:

- $\mathcal I_\omega\subseteq\mathcal S$ is the initiation set;
- $\pi_\omega(a\mid s)$ is the intra-option policy;
- $\beta_\omega(s)\in[0,1]$ is the termination probability.

A policy over options selects

$$
\mu(\omega\mid s).
$$

Once initiated, the option chooses primitive actions until termination.

### Semi-Markov decision process view

Suppose option $\omega$ initiated at $S_t=s$ terminates after random duration $K$. Its discounted cumulative reward is

$$
R_t^\omega
=
\sum_{j=0}^{K-1}\gamma^jR_{t+j+1}.
$$

The option-value Bellman equation is

$$
Q_\mu(s,\omega)
=
\mathbb E
\left[
R_t^\omega
+
\gamma^K
\sum_{\omega'}
\mu(\omega'\mid S_{t+K})
Q_\mu(S_{t+K},\omega')
\right].
$$

The duration-dependent discount $\gamma^K$ is the central semi-MDP modification.

### Intra-option values

One can also learn while an option is executing. Define

$$
U(\omega,s')
=
(1-\beta_\omega(s'))Q(s',\omega)
+
\beta_\omega(s')\max_{\omega'}Q(s',\omega').
$$

Then

$$
Q(s,\omega)
=
\sum_a\pi_\omega(a\mid s)
\left[
 r(s,a)
+
\gamma\sum_{s'}P(s'\mid s,a)U(\omega,s')
\right].
$$

### Option discovery

Hand-designed options can encode useful domain structure. Learned options must solve three problems:

1. what skill should exist;
2. where it should start;
3. when it should terminate.

Option-Critic differentiates intra-option policies and termination functions under an end-to-end objective. Without regularization, options can collapse into nearly identical behaviors or terminate at every step.

### Goal-conditioned policies

A goal-conditioned policy is

$$
\pi(a\mid s,g).
$$

A sparse goal reward might be

$$
r_g(s,a,s')
=
\mathbf1\{d(s',g)\leq\varepsilon\}.
$$

A dense alternative is

$$
r_g(s,a,s')=-d(s',g),
$$

but dense shaping can change incentives unless designed carefully.

### Hindsight Experience Replay

A trajectory may fail at the intended goal $g$ but reach another state $g'$. HER relabels the transition with an achieved goal:

$$
(s_t,a_t,r_g,s_{t+1},g)
\quad\longrightarrow\quad
(s_t,a_t,r_{g'},s_{t+1},g').
$$

This converts failures into successful examples for other goals.

HER is valid when the environment dynamics do not depend on the declared goal and the reward can be recomputed for the relabeled goal. The relabeling changes the goal distribution, so evaluation must remain on the intended test-goal distribution.

### Manager-worker architectures

A high-level manager emits a subgoal every $c$ steps:

$$
g_k=\pi_H(S_{kc}).
$$

The low-level worker acts conditionally:

$$
A_t\sim\pi_L(\cdot\mid S_t,g_k),
\qquad kc\leq t<(k+1)c.
$$

The manager receives task reward. The worker often receives an intrinsic reward for making progress toward the subgoal.

A latent-direction reward can be

$$
r_t^{\mathrm{worker}}
=
\frac{
(\phi(S_{t+c})-\phi(S_t))^\top g_t
}
{
\|\phi(S_{t+c})-\phi(S_t)\|\,\|g_t\|
}.
$$

The latent geometry must remain stable enough that a direction retains meaning while both levels learn.

### Unsupervised skill discovery

A skill variable $Z$ indexes different behaviors. One objective is to maximize mutual information between skill and visited states:

$$
I(Z;S_T\mid S_0).
$$

Using a discriminator $q_\psi(z\mid s)$, a variational lower bound gives intrinsic reward roughly

$$
r^{\mathrm{skill}}(s,z)
=
\log q_\psi(z\mid s)-\log p(z).
$$

The agent is rewarded when the resulting state reveals which skill was selected.

This produces diverse skills, not necessarily task-useful skills. Downstream composition remains a separate problem.

### Hierarchy failure modes

- subgoals are unreachable by the worker;
- the worker changes, making old manager actions nonstationary;
- options collapse to identical behaviors;
- options terminate too quickly or never terminate;
- intrinsic worker reward conflicts with external reward;
- abstraction hides safety-critical details;
- a fixed temporal scale is wrong for the task.

---

## 15. Offline or Batch Reinforcement Learning

### Intuition first: improve without new interaction

Offline RL receives a fixed dataset

$$
\mathcal D
=
\{(s_i,a_i,r_i,s_i',d_i)\}_{i=1}^N
$$

collected by one or more behavior policies. The learner cannot query the environment during training.

The goal is often to produce a policy better than the behavior that generated the data.

This requires counterfactual reasoning:

> What would happen under actions that may be rare or absent in the dataset?

That question is not always identifiable from the data.

### Support and coverage

Let $d^\beta(s,a)$ be the dataset occupancy and $d^\pi(s,a)$ the target-policy occupancy.

A strong coverage condition has the form

$$
d^\pi(s,a)>0
\implies
d^\beta(s,a)>0.
$$

Quantitative analyses often use a concentrability coefficient such as

$$
C
=
\sup_{s,a}
\frac{d^\pi(s,a)}{d^\beta(s,a)}.
$$

If $C$ is infinite, the target policy relies on unsupported state-action pairs.

No algorithm can infer arbitrary counterfactual outcomes from absent data without additional assumptions about smoothness, dynamics, causality, or model class.

### Extrapolation error

A critic is trained on dataset actions but queried on policy actions:

$$
A'\sim\pi(\cdot\mid S').
$$

If $A'$ is out of distribution, $Q(S',A')$ may be arbitrarily wrong. Bootstrapping then propagates the error:

$$
y=r+\gamma Q(S',A').
$$

The actor selects high predicted values, so it preferentially chooses positive critic errors.

### Behavioral cloning as a required baseline

Behavioral cloning solves

$$
\min_\theta
-\mathbb E_{(s,a)\sim\mathcal D}
\left[
\log\pi_\theta(a\mid s)
\right].
$$

It does not improve beyond the demonstrated action distribution through Bellman reasoning, but it avoids many unsupported-action failures. An offline RL method should beat a well-tuned cloning baseline under the same evaluation protocol.

### Behavior-constrained methods

BCQ and BEAR restrict the learned policy toward data-supported actions.

A generic constrained objective is

$$
\max_\pi
\mathbb E_{s\sim\mathcal D,\,a\sim\pi}[Q(s,a)]
$$

subject to

$$
D(\pi(\cdot\mid s),\beta(\cdot\mid s))\leq\varepsilon,
$$

where $D$ may be KL, maximum mean discrepancy, or another divergence.

The constraint lowers extrapolation risk but can prevent improvement when the behavior policy is poor.

### Conservative Q-Learning

CQL penalizes high values on actions not supported by the dataset. For discrete actions, a common regularizer is

$$
\mathcal R_{\mathrm{CQL}}(Q)
=
\mathbb E_{s\sim\mathcal D}
\left[
\log\sum_a\exp Q(s,a)
-
\mathbb E_{a\sim\mathcal D(\cdot\mid s)}Q(s,a)
\right].
$$

The total critic objective is schematically

$$
\boxed{
\min_Q
\quad
\alpha\mathcal R_{\mathrm{CQL}}(Q)
+
\frac12\mathbb E_{\mathcal D}
\left[
Q(s,a)-y(s,a,r,s')
\right]^2.
}
$$

The log-sum-exp term raises pressure on high-valued actions broadly, while the dataset-action term counteracts pressure on observed actions. The net effect is conservative value estimation away from data support.

Particular CQL variants have formal conservative guarantees under explicit assumptions. A neural implementation is not automatically a pointwise lower bound everywhere.

### Implicit Q-Learning

IQL avoids maximizing $Q$ over arbitrary unseen actions.

#### Expectile value regression

For expectile parameter $\tau\in(0.5,1)$, define

$$
L_2^\tau(u)
=
|\tau-\mathbf1\{u<0\}|u^2.
$$

Fit the value function to dataset action values:

$$
L_V(\psi)
=
\mathbb E_{(s,a)\sim\mathcal D}
\left[
L_2^\tau
\left(Q_{\bar\phi}(s,a)-V_\psi(s)\right)
\right].
$$

For large $\tau$, $V$ tracks the upper tail of $Q$ under dataset actions without evaluating arbitrary actions.

#### Q regression

Use

$$
y=r+\gamma(1-d)V_\psi(s')
$$

and minimize

$$
L_Q(\phi)
=
\mathbb E_\mathcal D
\left[
\left(Q_\phi(s,a)-y\right)^2
\right].
$$

#### Advantage-weighted policy extraction

Define

$$
\widehat A(s,a)=Q_\phi(s,a)-V_\psi(s).
$$

Fit the policy with weighted behavioral cloning:

$$
L_\pi(\theta)
=
-\mathbb E_{(s,a)\sim\mathcal D}
\left[
\exp\left(\frac{\widehat A(s,a)}{\beta}\right)
\log\pi_\theta(a\mid s)
\right],
$$

usually with clipped weights.

The actor remains tied to observed actions while favoring those with higher estimated advantage.

### Decision Transformer

Decision Transformer treats offline trajectories as sequences. A token stream may contain

$$
(G_t,S_t,A_t,G_{t+1},S_{t+1},A_{t+1},\ldots),
$$

where $G_t$ is return-to-go.

The model predicts

$$
\pi_\theta(A_t\mid G_t,S_{\leq t},A_{<t}).
$$

At inference, the user specifies a desired return and updates the remaining return as rewards arrive.

This approach avoids explicit Bellman backups. Its performance depends heavily on dataset coverage and whether high-return conditioning corresponds to coherent action patterns in the data.

It does not create evidence for returns larger than those supported by the dataset merely because a larger number is supplied at inference.

### Offline model-based RL

A learned dynamics model can generate counterfactual transitions, but it faces the same support problem. The policy may exploit model error in unseen regions.

Offline model-based methods therefore combine:

- uncertainty penalties;
- short rollouts;
- behavior constraints;
- pessimistic value estimates;
- model ensembles.

The absence of online correction makes calibration especially important.

### Offline evaluation

Before deployment, one may use:

- importance sampling;
- doubly robust estimators;
- fitted Q evaluation;
- model-based simulation;
- held-out environment tests when available.

Every method requires support or modeling assumptions. Report weight effective sample size, model class, uncertainty intervals, and sensitivity to clipping or pessimism.

### Offline RL comparison

| Family | Main defense | Main limitation |
|---|---|---|
| Behavioral cloning | never leaves demonstrated policy intentionally | cannot use reward to improve much beyond data behavior |
| Behavior-constrained actor-critic | limits policy divergence | may be overly conservative |
| CQL-style pessimism | lowers unsupported Q-values | conservatism is hard to calibrate |
| IQL-style extraction | avoids explicit OOD action maximization | depends on dataset action quality and advantage estimates |
| Return-conditioned sequence model | imitates high-return trajectory patterns | weak extrapolation and no explicit Bellman stitching guarantee |
| Offline model-based | simulates counterfactuals | model exploitation without online repair |

---

## 16. Reinforcement Learning from Human Feedback

### Why preferences enter the loop

For open-ended outputs, designers may not be able to write a complete scalar reward. Humans can often compare two concrete outputs more reliably than they can specify a full reward function.

RLHF converts preference comparisons into a training signal. It does not eliminate reward design; it replaces a hand-coded reward with a learned and imperfect proxy.

Part VIII develops this topic in depth. This section establishes the connection to standard RL.

### Stage 1: supervised fine-tuning

Given demonstrations $(x,y)$, minimize token-level negative log likelihood:

$$
\mathcal L_{\mathrm{SFT}}
=
-\mathbb E_{(x,y)}
\left[
\sum_{t=1}^{|y|}
\log\pi_\theta(y_t\mid x,y_{<t})
\right].
$$

The resulting policy often serves as a reference $\pi_{\mathrm{ref}}$.

### Stage 2: preference or reward modeling

Given prompt $x$, preferred response $y_w$, and dispreferred response $y_l$, the Bradley-Terry model assumes

$$
P(y_w\succ y_l\mid x)
=
\sigma\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right).
$$

The loss is

$$
\mathcal L_{\mathrm{RM}}(\phi)
=
-\mathbb E
\left[
\log\sigma\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right)
\right].
$$

The model identifies reward differences, not an absolute reward origin. Adding the same prompt-dependent constant to all response rewards changes no pairwise probability.

### Stage 3: KL-regularized policy optimization

A common objective is

$$
\boxed{
\max_\pi
\mathbb E_{x,\,y\sim\pi(\cdot\mid x)}
\left[r_\phi(x,y)\right]
-
\beta
\mathbb E_x
D_{\mathrm{KL}}
\left(
\pi(\cdot\mid x)
\|\pi_{\mathrm{ref}}(\cdot\mid x)
\right).
}
$$

The KL term limits drift and can slow exploitation of reward-model errors. It does not prove alignment with human intent.

### Closed-form optimum

For fixed $x$, fixed reward, $\beta>0$, and finite normalizer, the optimizer is

$$
\boxed{
\pi^*(y\mid x)
=
\frac1{Z(x)}
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right).
}
$$

This is a Boltzmann reweighting of the reference policy. It cannot place probability outside the reference support.

### Direct Preference Optimization

Rearrange the optimal policy:

$$
r(x,y)
=
\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+
\beta\log Z(x).
$$

Substituting into the Bradley-Terry model cancels $Z(x)$, yielding the DPO loss

$$
\boxed{
\mathcal L_{\mathrm{DPO}}(\theta)
=
-\mathbb E
\log\sigma
\left(
\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right).
}
$$

DPO removes an explicit reward model and online RL loop from the policy-update stage. It remains limited by preference-data quality and coverage.

### Constitutional AI and RLAIF

An explicit constitution can guide critique and revision. AI-generated comparisons can then replace some human labels.

This changes the source of supervision; it does not remove supervision error. Bias can enter through:

- the constitution;
- the critique model;
- the preference judge;
- prompt selection;
- policy-induced judge exploitation.

### RLHF as an RL problem

For token generation:

- state: prompt plus generated prefix;
- action: next token;
- transition: append the token;
- terminal reward: learned preference or task score;
- shaped reward: per-token KL penalty;
- episode: one response.

The environment transition is deterministic within generation, but the action space is large and reward is often sparse.

---

## 17. Inverse RL and Imitation Learning

### Intuition first: learn from behavior when reward is absent

Demonstrations provide actions, not necessarily the objective that produced them.

Two broad strategies are:

- **imitation learning:** reproduce expert behavior directly;
- **inverse reinforcement learning:** infer a reward under which the behavior is plausible, then solve the resulting control problem.

The distinction is important because a recovered reward may transfer across changed dynamics, but rewards are generally not uniquely identifiable from behavior alone.

### Behavioral cloning

Given expert dataset

$$
\mathcal D_E=\{(s_i,a_i)\},
$$

behavioral cloning minimizes

$$
\mathcal L_{\mathrm{BC}}(\theta)
=
-\mathbb E_{(s,a)\sim\mathcal D_E}
\left[
\log\pi_\theta(a\mid s)
\right].
$$

This is supervised learning under the expert's state distribution.

### Compounding error

Suppose the cloned policy makes an action error with probability at most $\varepsilon$ on expert-distributed states. An early error can move the learner into states absent from the training data, where later error may be much larger.

Under standard finite-horizon imitation analyses, naive behavioral cloning can incur a performance gap scaling like

$$
O(T^2\varepsilon),
$$

rather than merely $O(T\varepsilon)$.

The quadratic term reflects distribution shift: each error can affect all remaining steps.

### DAgger

Dataset Aggregation trains on the learner's own visited states.

```text
initialize dataset with expert demonstrations
train pi_1

for iteration i = 1, ..., K:
    execute a mixture involving pi_i
    collect states visited by the learner
    ask the expert for the correct action at those states
    aggregate the new labeled states into the dataset
    train pi_{i+1} on the aggregate
```

DAgger converts sequential imitation into an online supervised-learning problem. Under its assumptions, it can reduce the horizon dependence from the quadratic compounding behavior toward a linear dependence on horizon and classification regret.

The practical cost is an interactive expert capable of labeling states the learner visits, including unsafe or nonsensical ones.

### Reward non-identifiability

Different rewards can induce the same optimal policy.

A particularly important equivalence is potential-based shaping:

$$
r'(s,a,s')
=
r(s,a,s')
+
\gamma\Phi(s')-\Phi(s).
$$

Under standard assumptions, $r$ and $r'$ have the same optimal policies.

Therefore demonstrations alone cannot distinguish all behaviorally equivalent rewards. IRL requires assumptions or priors, such as:

- linear rewards in known features;
- maximum-entropy behavior;
- simplicity or smoothness priors;
- multiple environments;
- suboptimality models.

### Maximum-entropy inverse RL

Assume a trajectory reward

$$
R_\theta(\tau)
=
\theta^\top f(\tau),
$$

where

$$
f(\tau)=\sum_t f(S_t,A_t).
$$

Maximum-entropy IRL models expert trajectories as

$$
p_\theta(\tau)
=
\frac1{Z(\theta)}
\exp\left(\theta^\top f(\tau)\right)
\,p_{\mathrm{dyn}}(\tau),
$$

where $p_{\mathrm{dyn}}$ contains initial-state and transition probabilities.

For expert trajectories $\mathcal D_E$, the log likelihood is

$$
\ell(\theta)
=
\sum_{\tau\in\mathcal D_E}
\theta^\top f(\tau)
-
|\mathcal D_E|\log Z(\theta)
+
\text{constant}.
$$

Its gradient is

$$
\boxed{
\nabla_\theta\ell(\theta)
=
|\mathcal D_E|
\left(
\mathbb E_{\tau\sim\mathcal D_E}[f(\tau)]
-
\mathbb E_{\tau\sim p_\theta}[f(\tau)]
\right).
}
$$

Learning matches expert feature expectations to those induced by the current reward model.

Computing the model expectation requires solving a forward soft-control problem or an equivalent dynamic program.

### Generative Adversarial Imitation Learning

Let $D_\phi(s,a)$ denote the probability that a state-action pair came from the expert. GAIL solves a game of the form

$$
\min_\pi\max_D
\quad
\mathbb E_{(s,a)\sim d_E}
[\log D(s,a)]
+
\mathbb E_{(s,a)\sim d_\pi}
[\log(1-D(s,a))]
-
\lambda\mathcal H(\pi).
$$

The discriminator learns to separate expert and learner occupancy measures. The policy learns to make its occupancy indistinguishable from the expert's.

With this label convention, a policy reward can be chosen as

$$
r_D(s,a)=-\log(1-D_\phi(s,a)),
$$

which is large when the discriminator views the learner transition as expert-like.

Other papers reverse the discriminator labels; the objective and reward must be changed consistently.

### Occupancy-measure view

The discounted occupancy of a policy is

$$
d_\pi(s,a)
=
(1-\gamma)
\sum_{t=0}^{\infty}
\gamma^t
\Pr_\pi(S_t=s,A_t=a).
$$

Imitation can be viewed as matching

$$
d_\pi\approx d_E.
$$

Behavioral cloning matches conditional actions on expert states. GAIL trains on learner-generated states and therefore addresses some covariate shift, but introduces adversarial optimization and a nonstationary learned reward.

### Comparing imitation and inverse RL

| Method | Learns explicit reward? | Needs environment interaction? | Main strength | Main failure mode |
|---|---:|---:|---|---|
| Behavioral cloning | no | no | simple supervised baseline | compounding distribution shift |
| DAgger | no | yes, plus expert queries | labels learner states | expensive interactive expert |
| MaxEnt IRL | yes | requires forward solves or model | transferable objective under assumptions | reward non-identifiability and computation |
| GAIL | implicit discriminator reward | yes | occupancy matching on learner distribution | adversarial instability and opaque reward |

---

## Cross-cutting themes

### 1. Distribution shift

- exploration changes where data are collected;
- other agents change effective dynamics;
- a manager changes the worker's goal distribution;
- offline RL evaluates actions absent from data;
- imitation learners visit states absent from demonstrations;
- RLHF policies generate outputs unlike reward-model training data.

### 2. Credit assignment

- curiosity must identify useful novelty;
- teams must assign shared reward to individuals;
- hierarchies must assign task reward across timescales;
- offline critics must infer which dataset actions were good;
- preference learning assigns one comparison to long sequences.

### 3. Proxy objectives

- intrinsic reward is a proxy for useful information;
- centralized critics proxy decentralized contribution;
- skill diversity is a proxy for downstream usefulness;
- pessimism is a proxy for unsupported uncertainty;
- learned human preference is a proxy for intended quality;
- discriminator reward is a proxy for expert occupancy.

### 4. Identifiability

Sometimes the data do not contain enough information to answer the desired question:

- an unvisited action cannot be evaluated offline;
- one trajectory may not reveal which teammate mattered;
- expert behavior may be optimal for many rewards;
- a preference comparison does not reveal absolute utility;
- stochastic novelty may not be learnable uncertainty.

Recognizing non-identifiability is more important than applying a more complicated optimizer.

---

## Common misconceptions

### “Exploration means adding more random noise”

Useful long-horizon exploration often requires coherent hypotheses or skills, not independent noise.

### “A multi-agent environment is just a larger MDP”

A centralized joint controller can be written as an MDP, but decentralized learning faces changing opponents, partial observations, and equilibrium issues.

### “Hierarchy always improves long-horizon credit assignment”

Only when the learned temporal abstraction matches the task. A poor hierarchy can make the optimal behavior unreachable.

### “Offline RL is supervised learning on rewards”

Offline RL must estimate consequences under a changed policy, creating a counterfactual support problem.

### “DPO contains no RL ideas”

Its derivation comes from a KL-regularized reward-maximization problem, even though its policy update is supervised-style.

### “Inverse RL recovers the true reward”

Behavior generally identifies only an equivalence class of rewards under the chosen assumptions.

### “Imitating occupancy guarantees identical intent”

Matching behavior on one environment does not uniquely determine the objective or guarantee transfer under changed dynamics.

---

## Chapter summary

1. Directed exploration values information, not merely random action diversity.
2. Multi-agent RL replaces a stationary control problem with a game involving coordination, competition, and nonstationarity.
3. Hierarchical RL introduces temporally extended actions or goals, trading flexibility for reusable abstraction.
4. Offline RL is fundamentally limited by dataset support and critic extrapolation.
5. RLHF learns and optimizes a preference proxy under a policy-drift constraint.
6. Imitation learning copies behavior; inverse RL tries to infer an objective, but that objective is not uniquely identifiable without assumptions.
7. Across all six areas, distribution shift, credit assignment, proxy error, and missing counterfactuals are the recurring difficulties.

---

## Knowledge check

1. Why do bandit UCB guarantees not directly transfer to a deep MDP?
2. Give an example of a curiosity signal that rewards irreducible noise.
3. Prove that QMIX's monotonicity constraint makes decentralized greedy action selection consistent with centralized maximization.
4. Write the option Bellman equation and explain the factor $\gamma^K$.
5. State a support condition required for offline policy evaluation.
6. Explain how CQL and IQL avoid unsupported-action overestimation in different ways.
7. Derive DPO from the KL-regularized optimal policy and Bradley-Terry preferences.
8. Give two behaviorally equivalent reward functions related by potential shaping.
9. Explain why DAgger changes the state distribution on which the classifier is trained.
10. Distinguish behavior cloning, occupancy matching, and reward inference.

## Research exercises

### 1. Exploration stress test

Create an environment with both:

- a stochastic “noisy TV” state;
- a difficult but learnable sparse-reward path.

Compare $\varepsilon$-greedy, RND, and an ensemble-information bonus. Report whether intrinsic reward correlates with task progress and epistemic uncertainty.

### 2. Multi-agent cross-play

Train several independent populations in a small coordination or competitive game. Produce a checkpoint-by-checkpoint cross-play matrix. Show whether performance against the latest opponent predicts robustness to the full population.

### 3. Option-collapse audit

Train a skill-discovery or option method. Measure:

- state-visitation diversity by skill;
- pairwise policy divergence;
- option duration;
- downstream transfer.

Test whether high mutual information actually yields task-useful skills.

### 4. Offline support stress test

Construct a dataset that omits one high-reward action in a subset of states. Compare behavioral cloning, CQL, IQL, and an unconstrained actor-critic. Explain which conclusions are identifiable from the data and which depend on function-approximation extrapolation.

### 5. Preference-model shift

Train a toy reward model on comparisons from one policy, then optimize a new policy against it. Measure reward-model score, held-out true reward, and distance from the comparison-data distribution. Identify the onset of proxy exploitation.

### 6. Imitation under dynamics shift

Train behavioral cloning, DAgger, and GAIL in one dynamics setting. Evaluate under changed transition noise. Determine whether any inferred or implicit objective transfers better than direct action imitation.

## Primary readings

### Exploration

- Auer, Cesa-Bianchi, and Fischer (2002), **Finite-Time Analysis of the Multiarmed Bandit Problem**.
- Bellemare et al. (2016), **Unifying Count-Based Exploration and Intrinsic Motivation**.
- Pathak et al. (2017), **Curiosity-Driven Exploration by Self-Supervised Prediction**.
- Burda et al. (2019), **Exploration by Random Network Distillation**.
- Osband et al. (2016), **Deep Exploration via Bootstrapped DQN**.
- Ecoffet et al. (2019/2021), **Go-Explore**.

### Multi-agent RL

- Littman (1994), **Markov Games as a Framework for Multi-Agent Reinforcement Learning**.
- Sunehag et al. (2018), **Value-Decomposition Networks**.
- Rashid et al. (2018), **QMIX**.
- Foerster et al. (2018), **Counterfactual Multi-Agent Policy Gradients**.
- Yu et al. (2022), **The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games**.

### Hierarchical RL

- Sutton, Precup, and Singh (1999), **Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning**.
- Bacon, Harb, and Precup (2017), **The Option-Critic Architecture**.
- Andrychowicz et al. (2017), **Hindsight Experience Replay**.
- Vezhnevets et al. (2017), **FeUdal Networks for Hierarchical Reinforcement Learning**.

### Offline RL

- Fujimoto, Meger, and Precup (2019), **Off-Policy Deep Reinforcement Learning without Exploration**.
- Kumar et al. (2019), **Stabilizing Off-Policy Q-Learning via Bootstrapping Error Reduction**.
- Kumar et al. (2020), **Conservative Q-Learning for Offline Reinforcement Learning**.
- Kostrikov, Nair, and Levine (2022), **Offline Reinforcement Learning with Implicit Q-Learning**.
- Chen et al. (2021), **Decision Transformer**.

### Preferences and imitation

- Ziebart et al. (2008), **Maximum Entropy Inverse Reinforcement Learning**.
- Ross, Gordon, and Bagnell (2011), **A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning**.
- Ho and Ermon (2016), **Generative Adversarial Imitation Learning**.
- Ouyang et al. (2022), **Training Language Models to Follow Instructions with Human Feedback**.
- Rafailov et al. (2023), **Direct Preference Optimization**.

---

*Next: Part VII — Practical and Mathematical Foundations.*
