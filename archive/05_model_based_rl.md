# Part V: Model-Based RL

---

## Learning objectives

By the end of this chapter, you should be able to:

- distinguish learned and known models from model-free value or policy learning;
- explain Dyna, model-predictive control, MuZero, and Dreamer at the level of their data flow;
- diagnose policy-induced model error and uncertainty; and
- choose a planning horizon or fallback based on model reliability rather than a universal rule.

**Prerequisites:** Bellman backups, actor-critic methods, and basic supervised learning.

## 11. Learning & Using World Models

### Plain English

Most learning algorithms since the dynamic-programming chapter were **model-free**: they learned values or policies directly from experience. Dynamic programming was already model-based because it assumed the transition and reward model were known.

**Model-based RL** takes a different approach: learn a model of the environment (predict what happens when you take actions), then use that model to plan, simulate, or generate synthetic experience. The potential payoff is enormous — if you have a good model, you can "think ahead" instead of blindly trying things.

Analogy: memorized opening theory is closer to a cached policy or value function. Model-based reasoning uses the rules of chess to simulate candidate moves and replies before acting.

![Model-free RL learns a policy or value function directly from experience, while model-based RL inserts an extra step — learn a model, then plan with it.](figures/05_modelbased_vs_modelfree.png)

### Model-Based vs. Model-Free Tradeoffs

| Aspect | Model-Free | Model-Based |
|--------|-----------|-------------|
| Sample efficiency | Often lower when real data is scarce | Can be higher when the learned model is accurate where planning uses it |
| Computation | Often cheaper at action selection | Often higher because of model learning or online planning |
| Limiting factor | Value/policy approximation and coverage | Model error, planning error, and policy-induced shift |
| Model error | N/A | Compounds over planning horizon |
| Best fit | Cheap interaction or strong model-free baselines | Expensive interaction and dynamics that are predictable enough for control |

The fundamental tension is **model error versus reuse of real experience**. A useful model can reduce real interaction substantially, but the gain is environment- and algorithm-dependent; no universal interaction multiplier applies.

### What Does "Learning a Model" Mean?

A model predicts the next state and reward given current state and action:

$$\hat{s}_{t+1}, \hat{r}_{t+1} = f_\phi(s_t, a_t)$$

This can be:
- **Deterministic:** $\hat{s}_{t+1} = f_\phi(s_t, a_t)$
- **Stochastic:** $p_\phi(s_{t+1} | s_t, a_t)$ — a distribution over next states
- **Ensemble:** multiple models to estimate uncertainty

Training objective (simplest case):

$$\min_\phi \sum_{(s,a,s',r) \in \mathcal{D}} \| f_\phi(s,a) - s' \|^2 + \| r_\phi(s,a) - r \|^2$$

For stochastic models (e.g., Gaussian):

$$\min_\phi -\sum \log p_\phi(s' | s, a)$$

### The Dyna Architecture

Dyna (Sutton, 1991) is the simplest integration of learning and planning:

![In Dyna, each real transition updates both the value/policy (direct RL) and a learned model, which then generates simulated experience for k extra planning updates.](figures/05_dyna_architecture.png)

```
For each real step:
    1. Take action a in state s, observe s', r
    2. Direct RL update: Q(s,a) ← using real (s,a,r,s')
    3. Model update: learn f_φ from (s,a) → (s',r)
    4. Planning: repeat k times:
         - Sample a previously visited state s̃
         - Choose action ã
         - Simulate: s̃', r̃ = f_φ(s̃, ã)
         - Update Q(s̃,ã) using simulated (s̃, ã, r̃, s̃')
```

Each real interaction can support $k$ additional model-generated planning updates. With $k=50$ there are 50 simulated updates—not 50 independent real observations. Their value depends on model accuracy, state selection, and how correlated the simulated targets are.

**Dyna-Q+ extension:** Adds an exploration bonus for states not visited recently — the model might be wrong for states you haven't checked in a while.

### Model Predictive Control (MPC)

Instead of learning a value function or policy, use the model for **online planning** at each step:

![MPC samples many candidate action sequences over a planning horizon, evaluates each with the model, executes only the first action of the best one, then re-plans (receding horizon).](figures/05_mpc_planning.png)

```
At each timestep:
    1. From current state s, simulate many action sequences
    2. Evaluate each sequence using the model (sum of predicted rewards)
    3. Execute the first action of the best sequence
    4. Observe real next state, repeat
```

Planning methods:
- **Random shooting:** sample N random action sequences, pick the best
- **Cross-Entropy Method (CEM):** iteratively refine a distribution over action sequences — sample, evaluate, fit distribution to top-k, repeat
- **Model Predictive Path Integral (MPPI):** weight trajectories by exponentiated returns

$$w_i = \frac{\exp(\frac{1}{\lambda} \sum_t r(s_t^i, a_t^i))}{\sum_j \exp(\frac{1}{\lambda} \sum_t r(s_t^j, a_t^j))}$$

**Advantages of MPC:**
- No policy network needed — planning is the policy
- Adapts immediately to model updates
- Naturally handles changing objectives

**Disadvantages:**
- Expensive at inference time (must plan every step)
- Planning horizon limited by model accuracy
- Struggles with long-horizon tasks

### Learned Models with Neural Networks

**Types of dynamics models:**

1. **Forward model:** $\hat{s}_{t+1} = f(s_t, a_t)$ — predicts next state
2. **Inverse model:** $\hat{a}_t = g(s_t, s_{t+1})$ — what action caused this transition?
3. **Reward model:** $\hat{r} = r(s_t, a_t)$ — predicts reward
4. **Latent dynamics model:** operates in a learned latent space rather than observation space

**Challenges with learned models:**

- **Rollout error and distribution shift:** one-step errors can move a simulated trajectory into states absent from the model's training data, where later predictions may be worse. Error accumulation is not generally a fixed multiplicative percentage.
- **Distribution shift:** The model is trained on data from past policies. When the policy improves and visits new states, the model has no data there.
- **Objective mismatch:** The model is trained to minimize prediction error, but we use it for control. A model that's accurate everywhere equally might be worse for planning than one that's accurate where it matters.

![Schematic of policy-induced model error: uncertainty and disagreement often grow as an imagined rollout moves away from data-supported states. The shape is conceptual, not a universal error law.](figures/05_compounding_error.png)

**Mitigations:**
- **Ensembles:** Train $M$ models, use disagreement as uncertainty. Stop planning when models diverge.
- **Short rollouts:** Only use the model for short horizons (e.g., 1-5 steps), combine with model-free value function for the rest.
- **Adaptive horizon:** Increase rollout length as the model improves.

### World Models (Ha & Schmidhuber, 2018)

Learn a compressed representation of the environment in three parts:

![World Models has three components: a Vision (VAE) that compresses observations into a latent z, a Memory (MDN-RNN) that predicts the next latent, and a Controller that maps the latent state to actions.](figures/05_world_model.png)

1. **Vision model (VAE):** Encodes observations into a compact latent state $z_t$
$$z_t = \text{Encoder}(o_t), \quad o_t \approx \text{Decoder}(z_t)$$

2. **Memory model (RNN/MDN-RNN):** Predicts future latent states
$$h_t = \text{RNN}(h_{t-1}, z_t, a_t)$$
$$p(z_{t+1}) = \text{MDN}(h_t)$$

3. **Controller:** A simple linear policy on top of the latent representation
$$a_t = W \cdot [z_t, h_t] + b$$

Key insight: train the controller **entirely inside the dream** (model's imagination). The agent never interacts with the real environment during policy optimization — it learns to act in its own hallucinated world.

This works when:
- The world model is accurate enough
- The latent space captures task-relevant features
- The controller can generalize from dream to reality

### MuZero (Schrittwieser et al., 2020)

MuZero combines learned models with Monte Carlo Tree Search (MCTS). Unlike earlier work (AlphaGo/AlphaZero which used known rules), MuZero learns the dynamics model.

Three learned functions:
- **Representation:** $h_0 = h_\theta(o_1, \ldots, o_t)$ — maps observations to latent state
- **Dynamics:** $r_k, h_k = g_\theta(h_{k-1}, a_k)$ — predicts reward and next latent state
- **Prediction:** $p_k, v_k = f_\theta(h_k)$ — predicts policy and value from latent state

The model doesn't predict observations — only what's needed for planning (rewards and values). This is the key insight: **plan in value-relevant space, not observation space.**

Training: match the model's predictions to real targets using search results:
$$L = \sum_k \left[ l^r(u_k, r_k) + l^v(z_k, v_k) + l^p(\pi_k, p_k) \right] + c \|\theta\|^2$$

where $u_k, z_k, \pi_k$ are real rewards, bootstrapped values, and MCTS policies.

### Dreamer Family (Hafner et al., 2020-2023)

Dreamer learns a world model in latent space and optimizes a policy using imagined rollouts:

![Dreamer learns a latent dynamics model from real data, then trains its actor-critic entirely on imagined latent rollouts — no real environment interaction during policy optimization.](figures/05_dreamer_imagination.png)

**World model (RSSM — Recurrent State Space Model):**
- Deterministic state: $h_t = f(h_{t-1}, z_{t-1}, a_{t-1})$
- Stochastic state: $z_t \sim q(z_t | h_t, o_t)$ (posterior) or $z_t \sim p(z_t | h_t)$ (prior)
- The model predicts in latent space; posterior uses observations, prior doesn't

**Actor-Critic in imagination:**
1. Start from real states in the replay buffer
2. Roll forward using the prior (no observations needed)
3. Compute λ-returns in imagination
4. Update actor and critic using imagined trajectories

$$\text{Actor: } \max_\theta \mathbb{E}_{p_\theta}\left[ \sum_{t=1}^H V_\lambda(h_t, z_t) \right]$$
$$\text{Critic: } \min_\psi \mathbb{E}\left[ \sum_{t=1}^H (v_\psi(h_t, z_t) - V_\lambda^{target})^2 \right]$$

**DreamerV3** (2023) scales to diverse domains (Atari, continuous control, Minecraft) with a single set of hyperparameters — a significant practical achievement.

### When to Use Model-Based Methods

**Model-based methods are especially attractive when:**
- Real interactions are expensive (robotics, healthcare)
- The environment has learnable, relatively smooth dynamics
- You need sample efficiency more than asymptotic performance
- The planning horizon is manageable

**Model-free methods are often simpler when:**
- Dynamics are complex/chaotic and hard to model
- Computation budget is limited (planning is expensive)
- You have abundant cheap interactions (simulators)
- a learned model is systematically wrong in the regions that the planner exploits

**Hybrid approaches** (Dyna-style) often give the best of both worlds — use the model to accelerate learning but don't abandon model-free updates that ground the agent in reality.

---

## Knowledge check and exercises

1. Explain why low one-step prediction loss does not imply low planning error.
2. Distinguish model uncertainty from environment stochasticity.
3. Describe when short model rollouts plus a learned terminal value can outperform long rollouts.
4. **Implementation:** fit a dynamics ensemble on a small control task, plot disagreement versus rollout horizon, and test whether disagreement predicts return error under a changed policy.

**Primary readings:** Sutton (1991), Dyna; Chua et al. (2018), PETS; Schrittwieser et al. (2020), MuZero; Hafner et al. (2023), DreamerV3.

---

*Next: Part VI — Advanced Topics (exploration, multi-agent, hierarchical, offline RL, RLHF)*
