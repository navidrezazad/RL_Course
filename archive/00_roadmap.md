# Reinforcement Learning — Ground-Up Learning Roadmap

Status: **Complete draft; technical and pedagogical revision in progress**

## How the course is organized

This roadmap supports three reading paths:

1. **Core RL:** Parts I–V, followed by the implementation material in Part VII.
2. **Full graduate sequence:** Parts I–VII, then the statistical diagnosis and mitigation chapters in Parts IX–X.
3. **LLM post-training and research:** Core RL through policy optimization, then Parts VIII–XI.

![Course concept map showing four cumulative stages: core MDP and tabular language; function approximation, policy optimization, and planning; modern extensions including RLHF; and trustworthy statistical research. Three reading-path arrows show where the core, graduate, and LLM/research routes travel, while Part VII supplies mathematics just in time.](figures/00_course_map.png)

The mathematical toolkit in Part VII is a just-in-time reference. Read its probability, importance-sampling, KL, and contraction sections when those ideas first appear rather than waiting until the end.

Each chapter uses the same teaching pattern: learning objectives, plain-language intuition, formal assumptions and equations, worked examples, limitations, a short knowledge check, exercises, and primary readings. Claims labeled **theorem**, **empirical result**, **heuristic**, and **schematic** carry different levels of evidence.

### Notation and evidence conventions

- $R_{t+1}$ is the reward observed after action $A_t$; $G_t$ is the return from time $t$.
- Lowercase $v_\pi,q_\pi$ denote mathematical value functions; uppercase $V,Q$ denote estimates or learned approximators when the distinction matters.
- A terminal mask $d_{t+1}$ equals 1 only for a true terminal transition. Time-limit truncation is recorded separately and normally retains bootstrapping.
- $\pi_{old}$ is the snapshot that collected a policy-optimization batch; a behavior policy $b$ or $\mu$ may be a more general data-collection policy; $\pi_{ref}$ is a regularization reference.
- A theorem is stated with assumptions. An empirical result is tied to a paper, model, metric, and date. A heuristic has no general guarantee. A schematic figure carries no quantitative evidence.

---

## Part I: Foundations

### 1. Core Concepts & Problem Formulation
- [ ] Agent, environment, state, action, reward
- [ ] The RL loop: observation → action → reward → next state
- [ ] Episodic vs. continuing tasks
- [ ] Reward hypothesis
- [ ] Exploration vs. exploitation tradeoff

### 2. Markov Decision Processes (MDPs)
- [ ] Markov property
- [ ] Formal MDP definition (S, A, P, R, γ)
- [ ] State transition dynamics
- [ ] Discount factor γ — why and how
- [ ] Partially Observable MDPs (POMDPs)

### 3. Returns, Value Functions & Bellman Equations
- [ ] Return (cumulative discounted reward)
- [ ] State-value function V(s)
- [ ] Action-value function Q(s,a)
- [ ] Bellman expectation equation
- [ ] Bellman optimality equation
- [ ] Optimal policy π*
- [ ] Matrix formulation and direct policy evaluation

---

## Part II: Tabular Methods

### 4. Dynamic Programming
- [ ] Policy evaluation (iterative)
- [ ] Policy improvement
- [ ] Policy iteration
- [ ] Value iteration
- [ ] Limitations: requires full model of environment

### 5. Monte Carlo Methods
- [ ] First-visit vs. every-visit MC
- [ ] MC prediction (estimating V or Q)
- [ ] MC control (finding optimal policy)
- [ ] Importance sampling (off-policy MC)
- [ ] High variance; estimator-dependent finite-sample bias

### 6. Temporal Difference Learning
- [ ] TD(0) prediction
- [ ] TD vs. MC vs. DP (the unifying view)
- [ ] SARSA (on-policy TD control)
- [ ] Q-Learning (off-policy TD control)
- [ ] Expected SARSA
- [ ] n-step TD methods
- [ ] TD(λ) and eligibility traces

---

## Part III: Function Approximation

### 7. Value Function Approximation
- [ ] Why tabular methods break in large/continuous spaces
- [ ] Linear function approximation
- [ ] Feature engineering / basis functions
- [ ] Semi-gradient methods
- [ ] The deadly triad (function approx + bootstrapping + off-policy)
- [ ] Neural networks as function approximators

### 8. Deep Q-Networks (DQN) & Extensions
- [ ] Experience replay
- [ ] Target networks
- [ ] Double DQN
- [ ] Dueling DQN
- [ ] Prioritized experience replay
- [ ] Noisy Nets
- [ ] Rainbow DQN

---

## Part IV: Policy-Based Methods

### 9. Policy Gradient Methods
- [ ] Why optimize the policy directly?
- [ ] Policy parameterization (softmax, Gaussian)
- [ ] The policy gradient theorem
- [ ] REINFORCE algorithm
- [ ] Variance reduction: baselines
- [ ] Actor-Critic methods

### 10. Advanced Policy Optimization
- [ ] Advantage function A(s,a)
- [ ] Generalized Advantage Estimation (GAE)
- [ ] Trust Region Policy Optimization (TRPO)
- [ ] Proximal Policy Optimization (PPO) — clipped & penalty versions
- [ ] Natural policy gradients
- [ ] Deterministic Policy Gradient (DPG) / DDPG
- [ ] Twin Delayed DDPG (TD3)
- [ ] Soft Actor-Critic (SAC) — maximum entropy RL

---

## Part V: Model-Based RL

### 11. Learning & Using World Models
- [ ] Model-based vs. model-free tradeoffs
- [ ] Dyna architecture (planning + learning)
- [ ] Learned dynamics models
- [ ] Model Predictive Control (MPC) with learned models
- [ ] World Models (Ha & Schmidhuber)
- [ ] MuZero / Dreamer family
- [ ] When model-based helps: sample efficiency vs. model error

---

## Part VI: Advanced Topics

### 12. Exploration Strategies
- [ ] ε-greedy, Boltzmann, UCB
- [ ] Intrinsic motivation / curiosity-driven exploration
- [ ] Count-based exploration
- [ ] Random Network Distillation (RND)
- [ ] Go-Explore

### 13. Multi-Agent RL
- [ ] Cooperative vs. competitive settings
- [ ] Independent learners
- [ ] Centralized training, decentralized execution (CTDE)
- [ ] Communication in multi-agent systems
- [ ] Self-play

### 14. Hierarchical RL
- [ ] Options framework
- [ ] Goal-conditioned policies
- [ ] Feudal networks
- [ ] Sub-goal discovery

### 15. Offline / Batch RL
- [ ] Learning from fixed datasets (no interaction)
- [ ] Distribution shift problem
- [ ] Conservative Q-Learning (CQL)
- [ ] Decision Transformer
- [ ] Implicit Q-Learning (IQL)

### 16. RL from Human Feedback (RLHF)
- [ ] Reward modeling from preferences
- [ ] PPO for language model alignment
- [ ] Direct Preference Optimization (DPO)
- [ ] Constitutional AI / RLAIF
- [ ] Connections to your existing research

### 17. Inverse RL & Imitation Learning
- [ ] Behavioral cloning
- [ ] DAgger
- [ ] Maximum entropy IRL
- [ ] Generative Adversarial Imitation Learning (GAIL)

---

## Part VII: Practical & Mathematical Foundations

### 18. Mathematical Toolkit
- [ ] Probability & expectation refresher
- [ ] Stochastic gradient descent & optimization
- [ ] Importance sampling
- [ ] KL divergence & entropy
- [ ] Contraction mappings & fixed-point theorems

### 19. Implementation & Debugging
- [ ] Common RL pitfalls (reward shaping, hyperparameter sensitivity)
- [ ] Reproducibility challenges
- [ ] Key libraries: Gymnasium, Stable-Baselines3, CleanRL, RLlib
- [ ] Debugging RL: reward curves, diagnostics, sanity checks
- [ ] Compute considerations & scaling

---

## Part VIII: RL in Large Language Models

### 20. The RLHF Pipeline
- [ ] Three-stage pipeline (SFT → RM → RL)
- [ ] Token-level MDP formulation for LLMs
- [ ] PPO adapted for language models
- [ ] Reward model training (Bradley-Terry, Plackett-Luce)
- [ ] Reward hacking & overoptimization (Goodhart's law)
- [ ] Adaptive KL controllers

### 21. Preference Optimization Without RL
- [ ] Direct Preference Optimization (DPO)
- [ ] Iterative / Online DPO
- [ ] KTO, SimPO, ORPO
- [ ] DPO vs PPO tradeoffs

### 22. GRPO and RL for Reasoning
- [ ] Group Relative Policy Optimization (GRPO)
- [ ] DeepSeek-R1 / R1-Zero — emergent reasoning
- [ ] OpenAI o1/o3 — test-time compute scaling
- [ ] RLVR (RL with Verifiable Rewards)
- [ ] DAPO reward design principles

### 23. Process Reward Models vs Outcome Reward Models
- [ ] PRM formulation & min-aggregation scoring
- [ ] Let's Verify Step by Step (PRM800K)
- [ ] Automated process supervision (Math-Shepherd, PRIME)
- [ ] PRMs as potential-based reward shaping

### 24. Self-Improvement and Iterative Training
- [ ] STaR (Self-Taught Reasoner)
- [ ] ReST-EM
- [ ] V-STaR (verifier + generator co-training)
- [ ] Quiet-STaR (thoughts at every token)

### 25. MCTS and Search for LLM Reasoning
- [ ] Tree of Thoughts
- [ ] RAP (Reasoning via Planning)
- [ ] rStar — mutual reinforcement
- [ ] Practical MCTS for LLMs

### 26. RL from Execution Feedback
- [ ] CodeRL (actor-critic with unit tests)
- [ ] RLTF (token-level rewards from tracebacks)
- [ ] RLEF at scale (Llama 70B)

### 27. Multi-Turn RL and Agentic Behavior
- [ ] Multi-turn MDP formulation
- [ ] ReAct framework
- [ ] RL for tool use (AgentQ, ARCHER)
- [ ] Connection to options framework

### 28. Scaling Laws and Advanced Methods
- [ ] RL compute scaling laws
- [ ] RLHF vs SFT — when RL wins
- [ ] SPIN (Self-Play Fine-Tuning)
- [ ] Nash Learning from Human Feedback
- [ ] Online vs offline RL for LLMs

### 29. Reward Shaping for LLM Training
- [ ] Composite reward design
- [ ] Length penalties and normalization
- [ ] Format rewards
- [ ] Length-conditional advantage normalization

---

## Part IX: Statistical Corner Cases in RL

### 30. Why RL Statistics Are Hard
- [ ] RL data is not iid
- [ ] Policy gradients as noisy statistical estimators
- [ ] Bias, variance, correlation, and proxy error

### 31. Finite Samples, Correlation, and Stale Data
- [ ] Effective sample size
- [ ] Autocorrelated rollouts
- [ ] PPO stale batches and ratio drift

### 32. Bootstrapping Bias and the Critic
- [ ] TD targets and critic error
- [ ] n-step bias-variance tradeoff
- [ ] Baselines vs. bootstrapped targets

### 33. Off-Policy Evaluation and Importance Sampling Pathologies
- [ ] Trajectory importance ratios
- [ ] Effective sample size for weights
- [ ] Support mismatch

### 34. Variance Reduction in Policy Gradients
- [ ] State-only baselines
- [ ] Advantage normalization
- [ ] Reward normalization side effects

### 35. GAE: A Bias-Variance Knob, Not Magic
- [ ] GAE definition and effective horizon
- [ ] Choosing lambda
- [ ] Time-limit and stale-value pitfalls

### 36. Entropy, KL, and Support Mismatch
- [ ] Entropy as support preservation
- [ ] KL as policy drift control
- [ ] Why PPO clipping is not a hard safety guarantee

### 37. Nonstationarity and Distribution Shift
- [ ] Replay buffers as mixtures of old policies
- [ ] Target network staleness
- [ ] Multi-agent and self-play nonstationarity

### 38. Seed Sensitivity and Evaluation Uncertainty
- [ ] Confidence intervals across seeds
- [ ] Evaluation episode uncertainty
- [ ] Checkpoint selection bias

### 39. Reward Hacking, Goodhart Effects, and Policy Optimization Failures
- [ ] Proxy reward optimization
- [ ] Reward shaping corner cases
- [ ] PPO and actor-critic failure modes

### 40. Diagnostics Checklist
- [ ] Training distribution diagnostics
- [ ] Policy optimization diagnostics
- [ ] Critic diagnostics
- [ ] Evaluation diagnostics

### 41. Intuition Summary
- [ ] Statistical mental model for policy optimization
- [ ] Practical trust checks for RL updates

---

## Part X: Mitigating Statistical Problems in RL

### 42. A Mitigation Taxonomy
- [ ] Variance control
- [ ] Distribution-shift control
- [ ] Critic-error control
- [ ] Honest evaluation

### 43. Finite-Sample Noise and Correlated Trajectories
- [ ] Independent rollout sources
- [ ] Trajectory-level statistics
- [ ] Sparse-reward and rare-event amplification

### 44. Critic Error and Bootstrapping Bias
- [ ] Double estimators
- [ ] Clipped double Q and TD3
- [ ] Target networks and critic ensembles
- [ ] Offline critic pessimism

### 45. Off-Policy Evaluation and Support Mismatch
- [ ] Importance-sampling diagnostics
- [ ] Weighted and truncated IS
- [ ] Doubly robust OPE
- [ ] Marginalized density-ratio methods
- [ ] Fitted Q Evaluation

### 46. Policy-Gradient Variance Reduction
- [ ] State-only baselines
- [ ] Action-dependent baselines
- [ ] Q-Prop and control variates
- [ ] Advantage normalization caveats

### 47. GAE, Retrace, and V-Trace
- [ ] GAE lambda tuning
- [ ] Retrace off-policy corrections
- [ ] V-trace for actor-learner lag

### 48. Trust Regions, Entropy, and PPO Stabilization
- [ ] TRPO and KL-constrained updates
- [ ] PPO clipping limitations
- [ ] Entropy regularization
- [ ] PPO safeguards and diagnostics

### 49. Replay, Nonstationarity, and Distribution Shift
- [ ] Replay-buffer controls
- [ ] Off-policy actor-critic corrections
- [ ] Target network update schedules
- [ ] Multi-agent and self-play evaluation

### 50. Reliable Evaluation and Statistical Reporting
- [ ] Multiple seeds and confidence intervals
- [ ] Robust aggregate metrics
- [ ] Paired comparisons and reporting checklists

### 51. Reward Hacking and Goodhart Mitigations
- [ ] Hold-out true-objective evaluation
- [ ] KL constraints in RLHF
- [ ] Reward-model ensembles
- [ ] Pessimistic reward models
- [ ] Reward tampering and causal design

### 52. Practical Mitigation Protocol
- [ ] Before-training checks
- [ ] During-training diagnostics
- [ ] After-training evaluation
- [ ] Failure symptom triage

### 53. Open Problems
- [ ] PPO finite-sample guarantees
- [ ] Advantage normalization theory
- [ ] Offline RL pessimism calibration
- [ ] Reward-model uncertainty
- [ ] Affordable robust evaluation

### 54. Intuition Summary
- [ ] Mitigation tradeoffs
- [ ] Bias-variance-distribution-shift mental model

---

## Part XI: Selected 2026 Signals in Trustworthy RL and LLM Post-Training

### 55. Source Availability and Evidence Boundaries
- [ ] ICML 2026 public accepted-paper sources
- [ ] NeurIPS 2026 availability caveat
- [ ] Direct evidence vs. synthesis

### 56. What the 2026 RL Signals Say
- [ ] RL for LLM post-training
- [ ] Long-horizon tool-use agents
- [ ] Offline RL, preference RL, and OPE
- [ ] Scalable critics and reward models
- [ ] Model-based adaptation and MARL robustness

### 57. How to Turn These Signals into Research Problems
- [ ] Statistical failure mode
- [ ] Controlled failure case
- [ ] Stress-test design
- [ ] Budget-matched evaluation

### 58. Judge-Robust RL for Non-Verifiable Tasks
- [ ] Reward confounding
- [ ] Factorized reward models
- [ ] Uncertainty-aware policy optimization
- [ ] Human and judge-robust evaluation

### 59. Long-Horizon Tool-Use RL without Brittle Step Rewards
- [ ] Trajectory-invariant execution rewards
- [ ] Verifier-backed subgoal automata
- [ ] Tool-schema drift and recovery

### 60. Compute-Aware RLVR and GRPO
- [ ] Difficulty-aware prompt scheduling
- [ ] Rollout allocation
- [ ] Replay staleness
- [ ] Diversity preservation under fixed compute

### 61. Useful Textual Feedback, Not Just Plausible Textual Feedback
- [ ] Feedback utility vs. feedback correctness
- [ ] Bilevel critic training
- [ ] Counterfactual policy-improvement labels

### 62. Semi-Supervised Preference RL with Segment-Level Credit Assignment
- [ ] Pseudo-preference labels
- [ ] Segment-level advantages
- [ ] Label-noise and confidence filtering

### 63. OPE under MNAR Rewards, Partial Observability, and Shift
- [ ] Reward-dependent missingness
- [ ] Shadow variables and bridge functions
- [ ] Sensitivity intervals
- [ ] Deployment-shift robustness

### 64. Self-Diagnosing World Models under Dynamics Shift
- [ ] Latent dynamics geometry
- [ ] Model uncertainty and value inconsistency
- [ ] Rollout truncation and fallback policies

### 65. Vulnerability-Aware MARL and Agent Orchestration
- [ ] Vulnerable-agent identification
- [ ] Counterfactual orchestration rewards
- [ ] CVaR and worst-case partner failure

### 66. Scalable Critics and Reward Models
- [ ] Transformer critic attention collapse
- [ ] Deployment-weighted reward calibration
- [ ] Policy-induced critic/reward error

### 67. RL-Before-SFT and Mixed RL/SFT Schedules
- [ ] Pipeline order as an optimization variable
- [ ] Capability retention
- [ ] Schedule evaluation under fixed compute

### 68. Research Triage
- [ ] Short-runway projects
- [ ] High-upside research programs
- [ ] Project selection criteria

### 69. Key References
- [ ] Venue availability sources
- [ ] ICML 2026 RL papers
- [ ] NeurIPS 2026 preprints and recent arXiv trend papers

---

## How to Use This Roadmap

1. Pick one of the three reading paths above; the entire document is not strictly linear.
2. Treat the checkboxes as a syllabus coverage list, not as a claim of mastery.
3. Complete the knowledge checks, derivations, and implementation exercises rather than only reading the prose.
4. Cross-reference with `RL_deepreport.md` and `failure_density_policy_optimization.md` for connections to your research.

---

*Last updated: 2026-07-12*
