# Part VI: Advanced Topics

---

## Learning objectives and scope

This chapter is a **survey**, not a claim of mastery over six research areas. By the end, you should be able to identify each area's problem formulation, central statistical obstacle, representative methods, and the assumptions that make those methods plausible.

**Prerequisites:** Parts I–V. Follow the primary readings at the end before using any one method in research.

## 12. Exploration Strategies

### Plain English

Exploration is RL's chicken-and-egg problem: you need to explore to find good rewards, but you need rewards to know where to explore. Simple strategies like ε-greedy explore uniformly at random — they have no notion of *where* uncertainty lies. Advanced exploration methods direct the agent toward informative states.

### ε-greedy, Boltzmann, UCB

**ε-greedy:** With probability ε, take a random action. Simple but undirected — explores everywhere equally regardless of uncertainty.

**Boltzmann (softmax) exploration:**

$$\pi(a|s) = \frac{\exp(Q(s,a)/\tau)}{\sum_{a'}\exp(Q(s,a')/\tau)}$$

Temperature τ controls exploration: high τ approaches uniform and low τ approaches greedy behavior. It uses relative value estimates, but it is sensitive to their scale and is not uniformly more principled than ε-greedy.

**Upper Confidence Bound (UCB):**

$$A_t = \arg\max_a \left[ Q(s,a) + c \sqrt{\frac{\ln t}{N(s,a)}} \right]$$

Optimism in the face of uncertainty: prefer actions that are either good (high Q) or uncertain (low visit count). Classical UCB has regret guarantees in bandits; inserting state-action counts into a general MDP is a heuristic unless the corresponding exploration analysis is supplied.

![ε-greedy explores all non-greedy actions uniformly, Boltzmann scales exploration by value via temperature τ, and UCB adds an optimism bonus that shrinks as an action is visited more.](figures/06_exploration_strategies.png)

### Intrinsic Motivation / Curiosity

Add a **bonus reward** for visiting novel or surprising states:

$$r_t^{total} = r_t^{extrinsic} + \beta \cdot r_t^{intrinsic}$$

**Prediction error as curiosity (ICM — Pathak et al., 2017):**

Train a forward model $\hat{\phi}_{t+1} = f(\phi_t, a_t)$ in a learned feature space. The intrinsic reward is the prediction error:

$$r_t^{intrinsic} = \| \hat{\phi}_{t+1} - \phi_{t+1} \|^2$$

States where the model is wrong are "surprising" → worth exploring. The feature space (trained via an inverse model) filters out unpredictable but irrelevant noise (e.g., leaves blowing in the wind).

### Count-Based Exploration

In tabular settings: $r^+ = \frac{1}{\sqrt{N(s)}}$ — bonus inversely proportional to visit count.

For large state spaces, use **pseudo-counts** from a density model $\rho$:

$$\hat{N}(s) = \frac{\rho(s)(1-\rho'(s))}{\rho'(s) - \rho(s)}$$

where $\rho'$ is the density after observing $s$ one more time.

### Random Network Distillation (RND)

Two networks:
- **Fixed random network** $f(s)$: random weights, never trained
- **Predictor network** $\hat{f}(s; \theta)$: trained to match the fixed network

Intrinsic reward: $r_t^{intrinsic} = \| \hat{f}(s_t) - f(s_t) \|^2$

States visited many times → predictor has learned them → low error → low bonus. Novel states → predictor hasn't learned them → high error → high bonus.

Compared with action-conditioned prediction error, RND removes one route to the “noisy TV” failure. It does not eliminate the problem: stochastic or continually changing observations can remain difficult for the predictor and keep producing intrinsic reward.

![RND derives intrinsic reward from the error between a frozen random target network and a trained predictor: novel states yield high error (big bonus), familiar states yield low error (no bonus).](figures/06_intrinsic_motivation.png)

### Go-Explore (Ecoffet et al., 2019)

For hard exploration problems (Montezuma's Revenge, Pitfall):

1. **Explore phase:** Maintain an archive of interesting states. Repeatedly: go back to a state (via reset or goal-conditioned policy), then explore from there.
2. **Robustify phase:** Distill discovered trajectories into a robust policy via imitation learning.

Key insight: *detachment* (exploring far from archive) and *derailment* (exploring near archive but taking different actions) require different solutions. Go-Explore separates finding solutions from learning to execute them reliably.

---

## 13. Multi-Agent RL

### Plain English

When multiple agents interact, the environment becomes non-stationary from each agent's perspective — the "environment" includes other learning agents whose behavior changes over time. This breaks the theoretical foundations of single-agent RL (MDPs assume stationary dynamics).

### Framework: Stochastic Games

A stochastic game (Markov game) extends MDPs to $N$ agents:

$$(\mathcal{S}, \{\mathcal{A}_i\}_{i=1}^N, P, \{R_i\}_{i=1}^N, \gamma)$$

- Joint action: $\mathbf{a} = (a_1, \ldots, a_N)$
- Transition: $P(s' | s, \mathbf{a})$
- Each agent has its own reward: $R_i(s, \mathbf{a})$

Settings:
- **Cooperative:** All agents share the same reward ($R_1 = R_2 = \ldots$)
- **Competitive:** Zero-sum ($\sum_i R_i = 0$)
- **Mixed:** General-sum (most realistic)

### Independent Learners

Simplest approach: each agent runs its own RL algorithm, treating other agents as part of the environment.

Problems:
- Non-stationarity: other agents' policies change → the "MDP" keeps shifting
- Credit assignment: in cooperative settings, hard to tell which agent's action caused the reward
- Exponential joint action space: coordination becomes exponentially hard

Despite these issues, independent learners often work surprisingly well in practice.

### Centralized Training, Decentralized Execution (CTDE)

A widely used paradigm in multi-agent RL:

- **Training:** Agents can share information (other agents' observations, actions, global state)
- **Execution:** Each agent acts based only on its local observations

**QMIX:** Factorize the joint Q-function into individual utilities:

$$Q_{total}(\mathbf{s}, \mathbf{a}) = f(Q_1(o_1, a_1), \ldots, Q_N(o_N, a_N); s)$$

Constraint: $f$ must be monotonic in each $Q_i$ (so individual argmax = joint argmax):

$$\frac{\partial Q_{total}}{\partial Q_i} \geq 0 \quad \forall i$$

**MAPPO (Multi-Agent PPO):** Each agent runs PPO with a centralized critic $V(s)$ that sees the global state, but individual actors $\pi_i(a_i | o_i)$ that only see local observations. Simple and highly effective.

![Under CTDE, a centralized critic sees every agent's observations during training, but at deployment that critic is discarded and each agent acts from its local observations alone.](figures/06_ctde.png)

### Communication

Agents can learn to communicate:
- **CommNet:** Agents' hidden states are averaged and broadcast
- **DIAL:** Differentiable inter-agent learning — gradients flow through messages during training
- **TarMAC:** Attention-based communication — agents learn who to talk to

Emergent communication: agents develop simple "languages" to coordinate, even without being told what to communicate.

### Self-Play

In competitive games, train against yourself:

$$\pi_{k+1} = \text{BestResponse}(\pi_k) \quad \text{(ideally)}$$

This creates a curriculum of increasing difficulty. The agent improves by finding weaknesses in its own strategy.

**Challenges:**
- Strategy cycling (rock beats scissors beats paper beats rock...)
- Forgetting earlier strategies
- Overfitting to the current opponent

**Solutions:**
- **Fictitious play:** Best respond to the *average* of all past policies
- **Population-based training:** Maintain a population of diverse agents
- **Nash averaging:** Regularize toward Nash equilibrium

---

## 14. Hierarchical RL

### Plain English

Flat RL struggles with long-horizon tasks because credit assignment becomes extremely difficult — a reward 1000 steps later doesn't tell you which of the 1000 actions mattered. Hierarchical RL decomposes problems into levels: a high-level controller sets goals, a low-level controller achieves them.

Analogy: you don't plan a road trip turn-by-turn. You decide "drive to gas station, then take highway, then exit at city." Each sub-goal is achieved by lower-level driving skills.

### Options Framework (Sutton et al., 1999)

An **option** $\omega = (\mathcal{I}_\omega, \pi_\omega, \beta_\omega)$ is a temporally extended action:
- $\mathcal{I}_\omega \subseteq \mathcal{S}$: initiation set (where this option can start)
- $\pi_\omega(a|s)$: intra-option policy (how to execute)
- $\beta_\omega(s) \in [0,1]$: termination condition (when to stop)

A policy over options $\pi(\omega | s)$ creates a semi-MDP: the agent picks an option, follows it until termination, then picks the next.

**Option-value function:**

$$Q_\Omega(s, \omega) = \sum_a \pi_\omega(a|s) \left[ r(s,a) + \gamma \sum_{s'} P(s'|s,a) U(\omega, s') \right]$$

where:
$$U(\omega, s') = (1-\beta_\omega(s')) Q_\Omega(s', \omega) + \beta_\omega(s') \max_{\omega'} Q_\Omega(s', \omega')$$

![A high-level policy selects among temporally-extended options; each option runs its own intra-option policy over primitive actions until its termination condition fires, then control returns to the manager (a semi-MDP).](figures/06_hierarchical_options.png)

### Goal-Conditioned Policies

Train a universal policy $\pi(a | s, g)$ that can achieve arbitrary goals:

$$r_t = -\|s_{t+1} - g\| \quad \text{or} \quad r_t = \mathbf{1}[\|s_{t+1} - g\| < \epsilon]$$

**Hindsight Experience Replay (HER):** Even if the agent fails to reach goal $g$, it *did* reach some state $s'$. Re-label the trajectory with $g' = s'$ — now it's a successful episode. This dramatically accelerates learning in sparse-reward goal-conditioned settings.

**Hierarchical with goals:**
- High-level policy: $g = \pi_{high}(s)$ — sets sub-goals every $k$ steps
- Low-level policy: $a = \pi_{low}(s, g)$ — achieves sub-goals

### Feudal Networks (FuN, Vezhnevets et al., 2017)

Manager-Worker architecture:
- **Manager:** operates at lower temporal resolution, sets direction vectors in a learned latent space
- **Worker:** operates at every step, intrinsically rewarded for following the manager's direction

Manager's reward: extrinsic task reward
Worker's reward: cosine similarity between direction moved and direction commanded

$$r_t^{worker} = \frac{(s_{t+c} - s_t) \cdot g_t}{\|s_{t+c} - s_t\| \|g_t\|}$$

### Sub-Goal Discovery

How to find good sub-goals automatically?

- **Bottleneck states:** States with high betweenness centrality in the state graph (doorways, corridors)
- **Landmark discovery:** States that are visited on many successful trajectories
- **Skill discovery via mutual information:** Find options that maximally distinguish themselves:
$$\max_\omega I(\omega; s_T | s_0)$$
Maximize mutual information between the option chosen and the terminal state — ensures each option "goes somewhere different."

---

## 15. Offline / Batch RL

### Plain English

Standard RL requires ongoing interaction with the environment. But what if interaction is expensive or dangerous (healthcare, autonomous driving, robotics)? **Offline RL** learns from a fixed dataset of previously collected transitions — no new exploration.

This sounds like supervised learning, but there's a crucial difference: we want to find a *better* policy than the one that collected the data. We must reason counterfactually — "what would happen if I took different actions?"

### The Core Challenge: Distribution Shift

If the learned policy visits states not covered by the dataset, we have no idea what happens there. The Q-function can hallucinate arbitrarily high values in unseen regions, causing the policy to confidently take terrible actions.

Formal performance bounds require explicit coverage or concentrability assumptions. The practical lesson is that a small average policy divergence is not enough when the new policy puts probability on actions whose consequences are absent from the dataset.

![The dataset only covers part of the action space; outside that support the learned Q-function extrapolates and overestimates, so a greedy policy is lured into out-of-distribution actions that are actually poor.](figures/06_offline_rl_shift.png)

### Conservative Q-Learning (CQL, Kumar et al., 2020)

Idea: learn a Q-function that is a **lower bound** on the true Q. This prevents the policy from exploiting overestimated out-of-distribution actions.

Add a regularizer that pushes down Q-values for actions the policy might take, and pushes up Q-values for actions in the dataset:

$$\min_Q \alpha \left( \mathbb{E}_{s \sim \mathcal{D}, a \sim \mu(a|s)}[Q(s,a)] - \mathbb{E}_{s,a \sim \mathcal{D}}[Q(s,a)] \right) + \frac{1}{2} \mathbb{E}_{s,a,s' \sim \mathcal{D}}\left[ (Q - \hat{\mathcal{B}}^\pi \hat{Q})^2 \right]$$

where $\mu$ is the current policy. The first term penalizes high Q-values under the policy while rewarding high Q-values where we have data. The second term is the standard Bellman error.

**Theory boundary:** Particular tabular and function-approximation variants of CQL obtain conservative policy-value or expected-Q guarantees under stated coverage, optimization, and regularization assumptions. This should not be read as a universal pointwise lower bound for every state-action pair in a neural implementation.

### Decision Transformer (Chen et al., 2021)

Reframes RL as **sequence modeling** — no Bellman equations, no value functions.

Input sequence: $(R_1, s_1, a_1, R_2, s_2, a_2, \ldots)$ where $R_t$ is the return-to-go (desired future return from step $t$).

Architecture: GPT-style transformer that predicts actions given the history and desired return.

At test time: condition on a high return-to-go → the model generates actions that achieve high returns (because it learned the pattern: "when return-to-go is high, these are the actions that were taken").

**Limitations:**
- Stitching can be difficult because return-conditioned sequence modeling does not explicitly perform Bellman backups; it is a tendency, not an impossibility theorem
- Doesn't do credit assignment — relies on return labels in the data
- Extrapolation beyond demonstrated returns is unreliable and depends on coverage, representation, and conditioning

### Implicit Q-Learning (IQL, Kostrikov et al., 2022)

Avoids querying out-of-distribution actions entirely. Key trick: use expectile regression to approximate the maximum over actions without ever evaluating OOD actions.

Value function trained with expectile loss:

$$L_V(\psi) = \mathbb{E}_{(s,a) \sim \mathcal{D}}\left[ L_2^\tau(Q_{\hat{\theta}}(s,a) - V_\psi(s)) \right]$$

where $L_2^\tau(u) = |\tau - \mathbf{1}(u < 0)| u^2$ and $\tau \in (0.5, 1)$.

As $\tau\to1$, the expectile approaches the upper tail—the essential supremum under the dataset's conditional action distribution—rather than an unconstrained maximum over arbitrary actions. IQL then extracts a policy with advantage-weighted behavioral cloning, keeping the actor tied to observed actions while favoring high-advantage ones.

---

## 16. RL from Human Feedback (RLHF)

### Plain English

Traditional RL optimizes a scalar reward, but for tasks such as helpful dialogue or image quality, writing a sufficiently complete reward by hand is often impractical. RLHF estimates a preference signal from comparisons and then optimizes against that imperfect proxy.

Preference-based post-training became an important family of techniques for instruction following and alignment. Public information does not justify attributing any proprietary assistant to one method alone. Part VIII gives a dated, deeper treatment.

### The RLHF Pipeline

**Step 1: Supervised Fine-Tuning (SFT)**
Start with a pretrained LLM, fine-tune on high-quality demonstrations.

**Step 2: Reward Modeling**
Collect preference data: given prompt $x$ and two responses $y_1, y_2$, a human labels which is better.

Train a reward model $r_\phi(x, y)$ using the Bradley-Terry model:

$$P(y_1 \succ y_2 | x) = \sigma(r_\phi(x, y_1) - r_\phi(x, y_2))$$

Loss:

$$L(\phi) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l)) \right]$$

where $y_w$ is the preferred (winning) response and $y_l$ is the dispreferred (losing) one.

**Step 3: Policy Optimization**
Optimize the LLM policy $\pi_\theta$ to maximize the learned reward while staying close to the reference policy $\pi_{ref}$ (the SFT model):

$$\max_\theta \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)} \left[ r_\phi(x, y) - \beta D_{KL}(\pi_\theta(\cdot|x) \| \pi_{ref}(\cdot|x)) \right]$$

The KL penalty limits drift from the reference policy and can slow exploitation of reward-model errors. It does not prevent reward hacking or prove alignment with human intent.

In PPO-style RLHF, a prompt begins an episode, each generated token is an action, the learned task reward is usually terminal, and a token-level KL term supplies dense regularization.

![The RLHF pipeline: supervised fine-tuning produces a reference policy, a reward model is trained from human preference comparisons, then PPO optimizes the policy against that reward with a KL penalty anchoring it to the reference.](figures/06_rlhf_pipeline.png)

### Direct Preference Optimization (DPO, Rafailov et al., 2023)

Key insight: the optimal policy under the RLHF objective has a closed form:

$$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{ref}(y|x) \exp\left(\frac{r(x,y)}{\beta}\right)$$

Rearranging: $r(x,y) = \beta \log \frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta \log Z(x)$

Substituting into the Bradley-Terry preference model, the $Z(x)$ terms cancel:

$$\boxed{L_{DPO}(\theta) = -\mathbb{E}_{(x,y_w,y_l)}\left[ \log \sigma\left( \beta \log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)} \right) \right]}$$

DPO eliminates from the policy-update stage the need for:
- Training a separate reward model
- Running RL optimization (PPO)
- On-policy generation during that update; the preference dataset still had to be collected, often from model samples

It directly optimizes the policy on preference data using a classification-like loss.

**Tradeoffs:**
- DPO: simpler, faster, no reward model — but on-policy data can help PPO-based methods generalize better
- PPO-based RLHF: more complex, but can explore and potentially find better solutions than what's in the preference data

### Constitutional AI / RLAIF

Constitutional AI separates two related ideas:
1. a supervised phase in which a model critiques and revises responses using an explicit constitution; and
2. an RLAIF phase in which AI-generated preferences train a preference/reward model used for policy optimization.

This can reduce reliance on direct human comparison labels and makes some principles explicit, but it transfers error and bias to the constitution, critique model, and AI judge rather than eliminating supervision problems.

### Connections to RL Theory

RLHF maps to the standard RL framework:
- **State:** prompt $x$ + tokens generated so far
- **Action:** next token
- **Policy:** the language model $\pi_\theta(a_t | s_t)$
- **Reward:** sparse — assigned at end of generation by reward model (or shaped)
- **Episode:** generating one complete response
- **KL constraint:** acts like a trust region, preventing policy collapse

The KL-constrained objective has an analytic solution (see DPO above), which is why the problem admits simpler optimization than general RL. But the bandit-like structure (one reward per episode) and high-dimensional action space (vocabulary size per token) make it distinct from classic RL settings.

---

## 17. Inverse RL & Imitation Learning

### Plain English

What if you have expert demonstrations but no reward function? Two approaches:
1. **Imitation learning:** Directly copy the expert's behavior
2. **Inverse RL:** Infer what reward function the expert must be optimizing, then optimize that

The distinction matters, but neither method guarantees recovery of a unique underlying objective. Many reward functions induce the same behavior, and inverse RL requires structural assumptions or priors to resolve this non-identifiability. A recovered reward may generalize beyond demonstrations when those assumptions are appropriate.

### Behavioral Cloning

The simplest approach — treat it as supervised learning:

$$\min_\theta \mathbb{E}_{(s,a) \sim \mathcal{D}_{expert}} \left[ -\log \pi_\theta(a | s) \right]$$

**Problem: compounding errors.** The learned policy makes a small mistake, enters a state the expert never visited, makes a bigger mistake, and rapidly diverges. A policy with error $\epsilon$ per step accumulates $O(T^2 \epsilon)$ total error over $T$ steps (the errors compound quadratically because each error shifts the state distribution).

### DAgger (Dataset Aggregation, Ross et al., 2011)

Fixes compounding errors by iteratively collecting expert labels on the *learner's* state distribution:

```
1. Train π₁ on expert demonstrations D
2. For i = 1, 2, ...:
   a. Execute πᵢ to collect states
   b. Query expert for labels on these states
   c. Aggregate: D ← D ∪ new_data
   d. Train πᵢ₊₁ on D
```

**Guarantee, informally:** Under the online-learning and bounded cost-to-go assumptions in the DAgger analysis, the learned mixture contains a policy whose performance gap scales roughly linearly with horizon and classification regret, rather than the $O(T^2\epsilon)$ compounding behavior of naive behavioral cloning. The exact bound retains horizon and problem-dependent constants; it is not simply $O(\epsilon_{class})$.

**Limitation:** Requires an interactive expert that can label any state — often impractical.

![Behavioral cloning drifts: a small error moves the learner into states the expert never visited, where errors compound quadratically; DAgger fixes this by querying the expert for correct actions on the learner's own visited states and aggregating them into training.](figures/06_imitation_learning.png)

### Maximum Entropy Inverse RL (Ziebart et al., 2008)

Assume the expert is Boltzmann-rational — more likely to choose higher-reward trajectories:

$$P(\tau) \propto \exp\left( \sum_t r(s_t, a_t) \right)$$

The reward is linear in features: $r(s,a) = \boldsymbol{\theta}^\top \mathbf{f}(s,a)$.

Find θ such that the policy induced by this reward matches the expert's feature expectations:

$$\mathbb{E}_{\pi_\theta}[\mathbf{f}] = \mathbb{E}_{\pi_{expert}}[\mathbf{f}]$$

This is equivalent to maximum likelihood:

$$\max_\theta \sum_{\tau \in \mathcal{D}} \log P(\tau | \theta) = \max_\theta \sum_\tau \left[ \theta^\top \mathbf{f}(\tau) - \log Z(\theta) \right]$$

The partition function $Z(\theta)$ requires solving the forward RL problem (finding the optimal policy for reward θ) at each gradient step — expensive but principled.

### GAIL (Generative Adversarial Imitation Learning, Ho & Ermon, 2016)

Frames imitation learning as a GAN. Using the convention that $D_\phi(s,a)$ is the probability that a transition came from the learner:
- **Discriminator** $D_\phi(s,a)$: distinguishes learner transitions from expert transitions
- **Policy** $\pi_\theta$: generates transitions that fool the discriminator

$$\min_\theta \max_\phi \mathbb{E}_{\pi_\theta}[\log D_\phi(s,a)] + \mathbb{E}_{\pi_{expert}}[\log(1 - D_\phi(s,a))]$$

The policy can use $r_t=-\log D_\phi(s_t,a_t)$, rewarding transitions that the discriminator considers expert-like. Other presentations reverse the discriminator labels; the objective and reward must change consistently with the convention.

**Connection to IRL:** GAIL matches occupancy measures through adversarial training and has a maximum-causal-entropy IRL interpretation. It avoids repeatedly solving a separately parameterized outer reward-learning problem, but policy optimization still requires RL updates. The discriminator supplies a learned, nonstationary surrogate reward; it is not necessarily an interpretable or transferable task reward.

**Advantages over behavioral cloning:**
- Handles the distribution shift problem (trains on its own state distribution)
- Can recover from mistakes (because it gets reward signal everywhere, not just in expert states)

**Advantages over classical IRL:**
- Avoids explicit reward recovery and repeated full forward solves in the classical formulation
- Optimizes occupancy matching directly, at the cost of adversarial-training instability

---

## Knowledge check and exercises

1. Explain why bandit UCB guarantees do not automatically transfer to deep MDPs.
2. Give an example of support mismatch that no offline estimator can resolve without additional assumptions.
3. Describe one reward-identifiability ambiguity in inverse RL.
4. **Research exercise:** choose one surveyed area, write its formal problem statement, strongest coverage or observability assumption, and one falsifying stress test.

**Primary readings:** Pathak et al. (2017), ICM; Rashid et al. (2018), QMIX; Sutton et al. (1999), Options; Kumar et al. (2020), CQL; Kostrikov et al. (2022), IQL; Ross et al. (2011), DAgger; Ho and Ermon (2016), GAIL.

---

*Next: Part VII — Practical & Mathematical Foundations*
