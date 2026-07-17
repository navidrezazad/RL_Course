# Reinforcement Learning — Course Roadmap

## 1. What this course is trying to teach

Reinforcement learning is often presented as a catalog of algorithms. That presentation is useful for implementation, but it hides the deeper structure. The same few questions recur in nearly every RL method:

- What random quantity are we trying to estimate?
- Which distribution generated the data?
- Where does bootstrapping enter?
- What controls exploration and policy drift?
- Which theorem applies, and which part of the method is only a heuristic?
- How do we know that an apparent improvement is not noise, distribution shift, or reward exploitation?

The course therefore has two parallel goals:

1. **Algorithmic fluency:** derive and implement the main families of RL methods.
2. **Statistical judgment:** understand when their estimates are trustworthy.

By the end, a strong student should be able to read a modern RL paper and reconstruct its problem formulation, objective, estimator, assumptions, failure surface, and evaluation protocol.

## 2. The conceptual spine

The course is organized around a sequence of increasingly difficult approximations.

```mermaid
flowchart LR
    A[Exact finite MDP] --> B[Sampled returns]
    B --> C[Bootstrapped value estimates]
    C --> D[Function approximation]
    D --> E[Direct policy optimization]
    E --> F[Learned models and planning]
    F --> G[Offline, multi-agent, hierarchical, and LLM settings]
    G --> H[Statistical diagnosis and mitigation]

    A -. Bellman equations .-> C
    C -. critic .-> E
    D -. learned representations .-> F
    H -. audits every stage .-> A
```

A useful way to remember the progression is:

$$
\text{exact expectation}
\longrightarrow
\text{sample estimate}
\longrightarrow
\text{bootstrap}
\longrightarrow
\text{generalization}
\longrightarrow
\text{distribution shift}.
$$

Every arrow buys scalability and introduces a new source of error.

## 3. Reading paths

### Core RL track

Read Parts I–V, then the implementation half of Part VII.

This path covers:

- MDPs and Bellman equations;
- dynamic programming, Monte Carlo, and TD learning;
- value-function approximation and DQN;
- policy gradients, PPO, and SAC;
- model-based RL and planning.

### Full graduate track

Read Parts I–VII, then Parts IX–X.

This adds:

- exploration, multi-agent RL, hierarchy, offline RL, imitation, and inverse RL;
- the mathematical toolkit needed to audit derivations;
- statistical failure modes and mitigation protocols.

### LLM post-training track

Read Parts I–IV, the KL and importance-sampling material in Part VII, then Part VIII and Parts IX–X.

This path emphasizes:

- sequence generation as decision making;
- KL-regularized policy optimization;
- preference modeling and DPO;
- GRPO and verifiable rewards;
- process reward models, search, and multi-turn agents;
- reward overoptimization and evaluation uncertainty.

## 4. Course-wide notation

| Symbol | Meaning |
|---|---|
| $S_t$ | state at time $t$ |
| $A_t$ | action selected at time $t$ |
| $R_{t+1}$ | reward observed after taking $A_t$ |
| $G_t$ | return from time $t$ onward |
| $\gamma$ | discount factor |
| $\pi(a\mid s)$ | policy probability or density |
| $v_\pi(s)$ | true state-value function under policy $\pi$ |
| $q_\pi(s,a)$ | true action-value function under policy $\pi$ |
| $V,Q$ | estimates or learned approximations when the distinction matters |
| $d_{t+1}$ | indicator for a true terminal transition |
| $\pi_{\mathrm{old}}$ | policy snapshot that collected an optimization batch |
| $b$ or $\mu$ | behavior policy that generated data |
| $\pi_{\mathrm{ref}}$ | fixed reference policy used for regularization |
| $\rho_t$ | probability ratio between target and behavior policies |

> [!WARNING]
> A time-limit truncation is not automatically a terminal state. In most continuing-task formulations, truncation retains a bootstrap term; a true terminal transition does not.

## 5. Evidence labels

The course distinguishes four kinds of statements.

| Label | Meaning |
|---|---|
| **Theorem** | A mathematical claim with explicit assumptions |
| **Derivation** | Algebraic or probabilistic reasoning from stated definitions |
| **Empirical result** | A measurement tied to a particular paper, implementation, task, and metric |
| **Heuristic** | A practical technique without a general guarantee |

A fifth label, **schematic**, is used for diagrams or toy curves that illustrate a mechanism without claiming measured values.

This distinction matters because deep RL often mixes a theoretically motivated objective with several empirically essential implementation choices. The complete method is the objective plus the data-collection protocol, estimator, optimizer, regularization, diagnostics, and evaluation design.

## 6. How to study each chapter

Use four passes rather than reading linearly once.

### Pass 1: verbal model

Explain the algorithm without equations. Identify:

- what information it uses;
- what it predicts or optimizes;
- whether it needs a model;
- whether it bootstraps;
- whether it is on-policy or off-policy.

### Pass 2: mathematical model

Write the objective, target, or fixed-point equation from memory. State the distribution under every expectation.

### Pass 3: estimator audit

Ask:

- Is the estimator unbiased?
- If biased, what reduces the bias?
- What controls variance?
- What support assumption is required?
- Which quantities are learned and therefore moving?

### Pass 4: implementation audit

Check:

- terminal versus truncation handling;
- data freshness and replay age;
- target-network or reference-policy updates;
- gradient, ratio, entropy, and KL diagnostics;
- seed- and task-level uncertainty.

## 7. Chapter map

### Part I — Foundations

Builds the language of sequential decision making:

- agent, environment, state, action, reward, and horizon;
- Markov property and state design;
- MDPs and POMDPs;
- returns, value functions, and Bellman equations;
- direct policy evaluation as a linear system.

### Part II — Tabular methods

Introduces the central backup mechanisms:

- full expected backups in dynamic programming;
- complete sampled returns in Monte Carlo;
- sampled bootstrapped targets in TD learning;
- SARSA, Q-learning, Expected SARSA, $n$-step methods, and eligibility traces.

### Part III — Function approximation

Explains what changes when a table is replaced by a parameterized function:

- linear value approximation;
- projected Bellman equations;
- semi-gradients and the deadly triad;
- DQN, replay, target networks, Double DQN, dueling networks, and distributional RL.

### Part IV — Policy-based methods

Derives direct policy optimization:

- score-function gradients and REINFORCE;
- baselines, advantages, and actor-critic;
- GAE, natural gradients, TRPO, and PPO;
- deterministic policy gradients, TD3, and SAC.

### Part V — Model-based RL

Studies learned or known environment models:

- Dyna and synthetic planning updates;
- model-predictive control and CEM;
- compounding model error and uncertainty;
- latent world models, MuZero, and Dreamer.

### Part VI — Advanced topics

Surveys major problem families:

- directed exploration and intrinsic motivation;
- multi-agent stochastic games and CTDE;
- hierarchical RL and options;
- offline RL and support mismatch;
- RLHF as preference-based policy optimization;
- imitation learning and inverse RL.

### Part VII — Mathematical and practical foundations

Provides a just-in-time reference for:

- conditional expectation, variance, and stochastic approximation;
- importance sampling, entropy, and KL;
- contractions and fixed points;
- implementation tests, debugging, reproducibility, and experiment design.

### Part VIII — RL in large language models

Treats language generation as a sequence decision problem:

- SFT, reward modeling, and KL-regularized RLHF;
- DPO and related preference objectives;
- GRPO, RLVR, and reasoning policies;
- process versus outcome feedback;
- search, execution feedback, and multi-turn agents.

### Part IX — Statistical corner cases

Diagnoses why mathematically valid updates can be empirically misleading:

- temporal dependence and effective sample size;
- critic bias and bootstrap error;
- importance-weight collapse and support mismatch;
- stale data, nonstationarity, seed sensitivity, and checkpoint selection;
- reward hacking and Goodhart effects.

### Part X — Mitigation

Connects each failure mode to candidate safeguards:

- independent data sources and robust aggregation;
- double estimators, target networks, ensembles, and pessimism;
- doubly robust OPE, FQE, Retrace, and V-trace;
- trust regions, entropy, KL monitoring, and PPO early stopping;
- hold-out objectives and statistically honest reporting.

### Part XI — Research frontier and capstone design (planned extension)

The uploaded roadmap included an outline for a research-frontier chapter, but no corresponding Part XI source chapter was supplied. The outline is retained as an optional extension rather than filled with unsupported claims.

A future, date-stamped Part XI should cover:

- source availability and evidence boundaries for current papers;
- judge-robust RL for tasks without deterministic verifiers;
- long-horizon tool-use learning without brittle step rewards;
- compute-aware rollout allocation for RLVR and group-relative methods;
- useful textual feedback and counterfactual policy-improvement labels;
- semi-supervised preference learning with segment-level credit;
- off-policy evaluation under missing-not-at-random rewards, partial observability, and deployment shift;
- self-diagnosing world models under dynamics shift;
- vulnerability-aware multi-agent orchestration;
- scalable critics and reward models under policy-induced distribution shift;
- mixed RL/SFT schedules and capability retention;
- research triage using failure cases, kill criteria, and budget-matched evaluation.

Any such survey should state its evidence cutoff and re-verify venue status, model versions, and benchmark protocols before publication.

## 8. Suggested 14-week schedule

| Week | Main topics | Suggested deliverable |
|---|---|---|
| 1 | RL formulation, MDPs, returns | Model a real decision problem as an MDP |
| 2 | Bellman equations and matrix evaluation | Solve a small MDP two ways |
| 3 | Dynamic programming | Policy iteration and value iteration lab |
| 4 | Monte Carlo and TD | Compare MC and TD estimation error |
| 5 | SARSA, Q-learning, $n$-step methods | Cliff-walking experiment with uncertainty bands |
| 6 | Function approximation and DQN | DQN stabilizer ablation |
| 7 | Policy gradient theorem and actor-critic | REINFORCE baseline experiment |
| 8 | GAE, TRPO, PPO | PPO diagnostic report |
| 9 | TD3, SAC, model-based RL | Continuous-control comparison |
| 10 | Exploration, hierarchy, MARL | Survey presentation with formal problem statement |
| 11 | Offline RL, imitation, inverse RL | Support-mismatch stress test |
| 12 | RL for LLMs | Derive DPO and implement a toy preference objective |
| 13 | Statistical corner cases | Reanalyze an earlier result with seed-level uncertainty |
| 14 | Mitigation and research design | Pre-registered final project proposal |

## 9. Assessment philosophy

A complete answer in this course has four layers:

1. **Definition:** what object is being computed?
2. **Derivation:** why does the equation follow?
3. **Assumptions:** when is the claim valid?
4. **Diagnosis:** what would failure look like in data or logs?

An implementation that obtains a high return but cannot answer these questions is not yet a complete scientific result.

## 10. Capstone standard

A strong final project should contain:

- a formal problem statement and estimand;
- at least one simple baseline and one strong baseline;
- a budget-matched comparison;
- a prespecified primary metric;
- independent training seeds and evaluation episodes;
- a mechanism-focused ablation;
- uncertainty intervals at the correct experimental level;
- a discussion of support, drift, critic error, and reward validity.

The objective is not merely to make an agent score higher. It is to make a claim about why it improved and how much confidence that claim deserves.
