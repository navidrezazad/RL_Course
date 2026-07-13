# Part VIII: Reinforcement Learning in Large Language Models

---

## Learning objectives and evidence boundary

By the end of this chapter, you should be able to:

- formulate sequence generation as token-level or turn-level decision making;
- derive the KL-regularized optimal policy and the DPO loss under their assumptions;
- explain PPO-, GRPO-, verifier-, process-reward-, and search-based training without treating their empirical tradeoffs as universal; and
- identify reward, verifier, data, and evaluation failure modes in LLM post-training.

**Evidence snapshot:** foundational material is stable; method and benchmark claims are dated to **2026-07-12**. A company report establishes only what it publicly documents. An arXiv preprint is not treated as peer-reviewed evidence, and schematic figures are explicitly labeled.

## Overview

This chapter is a dated survey of RL and preference-based post-training for LLMs, from the classical RLHF pipeline to reasoning, verification, search, and tool-use methods. It explains public techniques; it does not infer the complete proprietary training pipeline of any deployed assistant.

---

## 20. The RLHF Pipeline

### Plain English

RLHF is one family of techniques for turning preference comparisons into a post-training signal. The core insight is that writing a complete reward for “helpful, harmless, and honest” is impractical, while people can often compare two concrete responses. Those comparisons remain noisy, incomplete measurements of human intent.

Modern assistants also use supervised instruction tuning, data curation, safety training, tool scaffolding, and other methods. Public evidence does not support attributing their behavior to RLHF alone.

### The Three-Stage Pipeline

**Stage 1: Supervised Fine-Tuning (SFT)**

Fine-tune the pretrained LM on high-quality demonstrations:

$$\mathcal{L}_{\text{SFT}} = -\mathbb{E}_{(x,y) \sim \mathcal{D}_{\text{demo}}} \left[ \sum_{t=1}^{T} \log \pi_{\text{SFT}}(y_t \mid x, y_{<t}) \right]$$

This produces the reference policy $\pi_{\text{ref}}$ — our starting point for RL.

**Stage 2: Reward Model Training**

Collect pairwise comparisons: given prompt $x$ and responses $(y_w, y_l)$ where $y_w$ is preferred by a human labeler. Train a reward model using the **Bradley-Terry** preference model:

$$P(y_w \succ y_l \mid x) = \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)$$

Loss:

$$\boxed{\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right) \right]}$$

Architecture: same transformer backbone as the policy, with the final unembedding layer replaced by a scalar projection $r_\phi(x,y) = \mathbf{w}^\top h_L + b$ on the last token's hidden state.

**Stage 3: RL Fine-Tuning**

Optimize the policy to maximize reward while staying close to the reference:

$$\boxed{\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot|x)} \left[ r_\phi(x, y) - \beta \, D_{\text{KL}}\left(\pi_\theta(\cdot|x) \| \pi_{\text{ref}}(\cdot|x)\right) \right]}$$

The KL penalty limits drift from the reference policy and can slow exploitation of reward-model quirks. It does not prevent reward hacking or establish alignment with true human utility.

![The three-stage RLHF pipeline: SFT produces the reference policy $\pi_{\text{ref}}$, a reward model is trained from pairwise human preferences via Bradley-Terry, and PPO optimizes the policy against that reward with a KL penalty back to $\pi_{\text{ref}}$.](figures/08_rlhf_pipeline.png)

### Token-Level MDP Formulation

Language generation is formulated as a finite-horizon MDP:
- **State** $s_t = (x, y_1, \ldots, y_{t-1})$: prompt + tokens generated so far
- **Action** $a_t = y_t \in \mathcal{V}$: next token (vocabulary size 32k–100k+)
- **Transition**: deterministic (append chosen token)
- **Reward**: sparse terminal reward from RM + per-token KL penalty

Per-token reward signal:

$$r_t = \begin{cases} -\beta \log \frac{\pi_\theta(y_t|s_t)}{\pi_{\text{ref}}(y_t|s_t)} & t < T \\ r_\phi(x, y) - \beta \log \frac{\pi_\theta(y_T|s_T)}{\pi_{\text{ref}}(y_T|s_T)} & t = T \end{cases}$$

![Token-level MDP for LLMs: each state is the prompt plus tokens generated so far, each action appends the next token (a deterministic transition), and the only task reward $r_\phi(x,y)$ arrives sparsely at the terminal token.](figures/08_token_mdp.png)

### PPO for LLMs

The PPO clipped objective applied to LLM training:

$$\mathcal{L}_{\text{PPO}}(\theta) = \mathbb{E}_t \left[ \min\left( \rho_t \hat{A}_t, \; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$

where $\rho_t = \frac{\pi_\theta(y_t|s_t)}{\pi_{\theta_{\text{old}}}(y_t|s_t)}$ and advantages are computed via GAE with $\gamma = 1$ (finite horizon).

**Key differences from standard RL PPO:**

| Aspect | Standard PPO (games) | PPO for LLMs |
|--------|---------------------|--------------|
| Action space | Small discrete (18 Atari actions) | Huge discrete (32k–100k+ tokens) |
| Episode length | Thousands of steps | Tens to hundreds of tokens |
| Reward | Dense, per-step | Sparse terminal + KL shaping |
| Discount | $\gamma < 1$ | $\gamma = 1$ (finite horizon) |
| Architecture | Small CNN/MLP | Billion-parameter transformer |
| Reference policy | N/A | Frozen $\pi_{\text{ref}}$ for KL |
| Memory | Depends on actor/critic design | Often policy, reference, reward, and value components; sharing, offloading, and parameter-efficient training change the count |

### Adaptive KL Controller

Rather than fixed $\beta$, adapt it to maintain a target KL budget $d_{\text{target}}$:

One simple positive controller updates in log space:

$$\log\beta_{t+1}=\log\beta_t+\eta\,\operatorname{clip}\left(\frac{D_{KL}^{(t)}}{d_{target}}-1,-c,c\right).$$

InstructGPT used $d_{\text{target}} \approx 6$ nats with a proportional controller.

### Reward Model Overoptimization (Goodhart's Law)

In a synthetic setup where a larger “gold” reward model stood in for human judgment, Gao et al. (2022) fit the empirical RL curve

$$\boxed{R^*_{\text{gold}}(d) \approx \alpha \sqrt{d} - \beta \cdot d}$$

where $d = D_{\text{KL}}(\pi \| \pi_{\text{ref}})$ is the optimization pressure.

- **Proxy reward** (RM score) keeps increasing: $\hat{R}(d) \approx \alpha_{\text{proxy}} \sqrt{d}$
- **Gold reward** (true quality) rises then falls — the hallmark of overoptimization

Optimal KL budget:

$$d^* = \left(\frac{\alpha}{2\beta}\right)^2, \quad R^*_{\max} = \frac{\alpha^2}{4\beta}$$

![Reward-model overoptimization (Gao et al.): as optimization pressure (KL distance $d$ from the reference) grows, the proxy RM score keeps rising while true gold quality follows $\alpha\sqrt{d}-\beta d$, peaking at $d^*$ then falling — Goodhart's law. Curves are illustrative/schematic.](figures/08_overoptimization.png)

**Scope and correction:** the functional form is an empirical fit, not a universal law. In that study, RL was *less* KL-efficient than Best-of-$N$: both optimization and overoptimization occurred at larger KL under RL. The proxy-versus-gold curves looked more similar when proxy score, rather than KL, measured optimization pressure.

### The Closed-Form Optimal Policy

The KL-constrained RLHF objective has an analytic solution:

$$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left(\frac{r(x,y)}{\beta}\right)$$

This assumes a fixed reward, $\beta>0$, support contained in $\pi_{ref}$, and a finite normalizer $Z(x)$. It is a Boltzmann reweighting of the reference, not an unrestricted escape from its support. This closed form motivates DPO's reparameterization.

---

## 21. Preference Optimization Without RL

### Plain English

PPO-based RLHF works but is complex — it requires maintaining 4 models simultaneously and careful hyperparameter tuning. A family of methods bypasses RL entirely by optimizing the policy directly on preference data.

### Direct Preference Optimization (DPO)

Rearranging the optimal policy gives an implicit reward: $r(x,y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$

Substituting into Bradley-Terry (the $Z(x)$ terms cancel):

$$\boxed{\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x,y_w,y_l)}\left[ \log \sigma\left( \beta \log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]}$$

DPO eliminates an explicit reward model, on-policy RL loop, and generation during the policy-update stage. The fixed preference dataset still had to be generated and labeled, and its coverage limits what the update can learn.

![DPO vs PPO-RLHF: PPO-RLHF trains a separate reward model and runs an on-policy RL loop (top), whereas DPO collapses the whole pipeline into a single supervised-style step on preference pairs — no reward model, no RL loop, no generation during training (bottom).](figures/08_dpo_vs_ppo.png)

### Iterative DPO

Standard DPO is limited to the offline preference dataset. Iterative DPO generates fresh data each round:

```
For iteration t = 0, 1, 2, ...:
    1. Generate: y₁, y₂ ~ π_t(·|x) for prompts x ∈ D
    2. Label: obtain preferences (y_w, y_l) from RM or oracle
    3. Update: train π_{t+1} with DPO using π_t as reference
```

Updating the reference each round is one design choice, not a free guarantee. Repeated moving-reference updates can accumulate label noise, reference error, and effective optimization pressure. Convergence to the one-step KL-regularized RLHF optimum requires additional assumptions about fresh preference data, exact optimization, reward stationarity, and how the per-round regularization is scaled; it should not be asserted from Bradley–Terry alone.

### Other Preference Optimization Methods

**KTO (Kahneman-Tversky Optimization):** Works with desirable/undesirable examples rather than paired responses. Define

$$r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{ref}(y\mid x)},\qquad z_0=\mathbb E_{x',y'\sim\mathcal D}\left[\beta D_{KL}(\pi_\theta(\cdot\mid x')\|\pi_{ref}(\cdot\mid x'))\right].$$

Its value term uses opposite signs for desirable and undesirable examples:

$$v(x,y)=\begin{cases}\lambda_D\,\sigma(r_\theta(x,y)-z_0),&y\text{ desirable},\\
\lambda_U\,\sigma(z_0-r_\theta(x,y)),&y\text{ undesirable},\end{cases}\qquad \mathcal L_{KTO}=\mathbb E[\lambda_y-v(x,y)].$$

Implementation details differ across released versions; cite the exact version used.

**SimPO:** Length-normalized reward without reference model:

$$\mathcal{L}_{\text{SimPO}} = -\log \sigma\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l|x) - \gamma\right)$$

**ORPO:** Combines SFT and preference optimization in one loss:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w) + \lambda \cdot \left[-\log \sigma\left(\log \frac{\text{odds}_\theta(y_w|x)}{\text{odds}_\theta(y_l|x)}\right)\right]$$

### DPO vs PPO-RLHF Tradeoffs

| Aspect | PPO-RLHF | DPO |
|--------|----------|-----|
| Complexity | High (4 models, RL loop) | Low (supervised loss) |
| Stability | Sensitive to systems and estimator choices | Often simpler to optimize, but can still overfit or collapse |
| Exploration | On-policy (generates new responses) | Offline (fixed dataset) |
| Performance ceiling | Fresh on-policy data can discover new responses | Fixed-data performance depends strongly on coverage; no universal ordering |
| Proxy exploitation | Explicit reward model can be exploited | Implicit objectives can still Goodhart on preference data and judges |
| Compute | Very expensive | Moderate |

---

## 22. GRPO and RL for Reasoning

### Plain English

One important recent direction uses RL to improve performance on tasks with checkable answers. DeepSeek-R1-Zero reported self-verification and backtracking after RL from a pretrained base model without supervised *reasoning-trace* fine-tuning. “Pure RL” here does not mean training from scratch or learning without pretraining data.

The key insight: give the model a correctness signal (is the final answer right?) and let RL figure out what internal reasoning process produces correct answers.

### Group Relative Policy Optimization (GRPO)

GRPO (DeepSeek, 2024) eliminates the value network entirely — the baseline is computed from a group of sampled completions.

For prompt $x$, sample $G$ outputs $\{o_1, \ldots, o_G\}$ from $\pi_{\theta_{\text{old}}}$. Compute rewards $\{r_1, \ldots, r_G\}$. The group-relative advantage:

$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \ldots, r_G\})}{\text{std}(\{r_1, \ldots, r_G\})}$$

One common sequence-averaged GRPO surrogate is

$$\boxed{\mathcal{L}_{\text{GRPO}}(\theta)=\mathbb E\left[\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_t\left(\min(\rho_{i,t}\hat A_i,\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i)-\beta k_{i,t}\right)\right]}$$

where $\rho_{i,t}=\pi_\theta(o_{i,t}\mid x,o_{i,<t})/\pi_{\theta_{old}}(o_{i,t}\mid x,o_{i,<t})$ and $k_{i,t}$ is the implementation's sampled KL penalty relative to $\pi_{ref}$. Original GRPO and later systems differ in KL estimator, clipping, and token-versus-sequence loss reduction, so an implementation should cite its exact objective.

If all rewards in a group are equal, the empirical standard deviation is zero and the group supplies no relative learning signal. Implementations use an $\epsilon$ denominator and may filter all-correct or all-incorrect groups; that filtering changes which prompts define the update distribution.

**GRPO vs PPO:**

| Aspect | PPO | GRPO |
|--------|-----|------|
| Value network | Usually required; sharing is possible | Not required by the group-relative estimator |
| Advantage estimate | GAE using learned V | Group-relative normalization |
| Memory | Depends on sharing, optimizer state, and serving layout | Saves a learned value model but requires grouped generation |
| Group size | N/A | A tunable estimator/compute choice, not a universal 8–64 rule |

![GRPO vs PPO: PPO estimates the advantage baseline with a separate learned value network (left), while GRPO drops the critic and instead samples a group of $G$ completions per prompt, computing a group-relative advantage $\hat{A}_i=(r_i-\text{mean})/\text{std}$ (right). Reward values shown are illustrative.](figures/08_grpo_vs_ppo.png)

### DeepSeek-R1: Emergent Reasoning via RL

**DeepSeek-R1-Zero** — RL from a pretrained base model, without reasoning-trace SFT:
- Base: DeepSeek-V3-Base (671B MoE, 37B active)
- Algorithm: GRPO
- Reward: binary correctness + format adherence
- No process reward model, no length reward

**Behaviors reported by the authors** (not directly supervised as labeled behaviors):
- Spontaneous chain-of-thought reasoning
- Self-verification ("let me check this...")
- Backtracking on errors
- Progressive lengthening of reasoning traces (500 → 5000+ tokens)
- "Aha moment": model discovers that re-reading and self-correcting improves reward

The technical report contains benchmark results under its own sampling and aggregation settings. Cross-company numbers should not be placed in one table unless model versions, pass@$k$, tool access, token budgets, and evaluation dates are matched.

**Full R1 Pipeline** (4 stages):
1. Cold-start SFT: small amount of long-CoT data for formatting
2. Reasoning RL: GRPO with rule-based rewards on math/code/science
3. Rejection sampling + SFT: generate many, filter correct, retrain broadly
4. All-scenario RL: final RL with helpfulness and safety rewards

### Public reports on o-series reasoning models

OpenAI has publicly described o-series models as using reinforcement learning and additional test-time reasoning compute. The complete architecture, training data, reward design, and optimization recipe are not public, so claims such as “GPT-4-class,” a particular hidden chain-of-thought action space, or a direct algorithmic equivalence to GRPO should not be presented as confirmed. Benchmark figures belong with a dated primary model report and its precise evaluation protocol, not as timeless course facts.

The broader research hypothesis is that training can teach a policy how to allocate computation—whether to verify, backtrack, or try alternatives—but any causal claim requires controlled ablations.

![Test-time compute scaling (o1/R1 style): accuracy rises as the model is allowed more reasoning tokens at inference (left, log axis), and likewise with more RL training compute (right). Values are illustrative/schematic, not measured.](figures/08_test_time_scaling.png)

### RLVR: RL with Verifiable Rewards

For domains where correctness is programmatically checkable (math, code, formal proofs), we can bypass learned reward models entirely:

$$R_{\text{verify}}(x, o) = f_{\text{verify}}(\text{extract\_answer}(o),\; a^*(x))$$

Types of verifiable rewards:
- **Math**: exact match after symbolic normalization
- **Code**: fraction of unit tests passed
- **Proofs**: formal proof checker (Lean, Isabelle)
- **Constraints**: satisfaction of verifiable conditions

**Advantage and boundary:** a deterministic verifier can be more auditable than a learned preference model. It is not automatically ground truth: answer extraction can be wrong, unit tests can be incomplete, formal specifications can omit intent, and a policy may exploit the verifier or evaluation harness.

**SimpleRL** (Zeng et al., 2025) showed even minimal RLVR setups work: Qwen-2.5-7B achieves 53.2% on MATH-500 (vs 40.8% base) using just binary reward GRPO.

---

## 23. Process Reward Models vs Outcome Reward Models

### Plain English

When training a model to reason, should you reward only the final answer (outcome), or each reasoning step (process)? Process rewards provide denser feedback but are expensive to collect. The tradeoff is like grading: outcome = check the final answer; process = check every line of working.

### Formal Definitions

**Outcome reward model (ORM):** produces a learned scalar score for the complete solution. A programmatic exact-answer check is an **outcome verifier**, a special case that should not be conflated with every ORM.

$$R_{\text{outcome}}(x,s_{1:n},a)\in\mathbb R,\qquad R_{\text{verifier}}=\mathbb 1[a=a^*]\text{ in a binary verified task}.$$

Single scalar for the complete solution.

**Process Reward Model (PRM):**

$$R_{\text{PRM}}(x, s_1, \ldots, s_k) = p(\text{step } s_k \text{ correct} \mid x, s_1, \ldots, s_k)$$

Evaluates prefixes or steps. One possible overall score is

$$\text{Score}(x, s_{1:n}) = \min_{k=1}^n R_{\text{PRM}}(x, s_1, \ldots, s_k)$$

Min aggregation emphasizes the weakest predicted step, but product, last-step, learned aggregation, and search-specific rules are also used. The aggregation rule is part of the method, not the definition of a PRM.

![Process vs outcome reward on a reasoning chain: an ORM emits a single reward at the final answer (top), while a PRM scores every intermediate step (bottom), letting min-aggregation pinpoint the weakest step. Per-step scores shown are illustrative.](figures/08_prm_vs_orm.png)

### Let's Verify Step by Step (Lightman et al., 2023)

**PRM800K**: 800,000 step-level human labels on GPT-4 math reasoning traces.

**Best-of-N evaluation on MATH:**

| Method | Best-of-1 | Best-of-100 | Best-of-1860 |
|--------|-----------|-------------|--------------|
| ORM | 72.4% | 84.5% | 86.8% |
| PRM | 72.4% | 86.7% | 88.7% |
| Majority voting | 72.4% | 85.0% | — |

In this MATH best-of-$N$ setup, the reported PRM outperformed the compared ORM and the gap widened with $N$. This is evidence for that model, dataset, labeling process, and search procedure—not a universal ordering of process and outcome supervision.

### Why PRMs Can Help—and Fail

1. **Denser credit assignment**: identifies where reasoning goes wrong
2. **Better search guidance**: step-level scores are more discriminative
3. **Different failure surface**: can reject lucky answers with bad reasoning, but may reward plausible-looking or stylistically preferred steps
4. **Compositionality**: good steps can be reused even if the overall solution fails

### Automated Process Supervision

Human step labels are expensive. Automated alternatives:

**Math-Shepherd** (Wang et al., 2024): Monte Carlo estimation of step correctness:

$$\hat{R}(x, s_1, \ldots, s_k) = \frac{1}{M} \sum_{m=1}^M \mathbb{1}[\text{completion}_m \text{ from } s_k \text{ is correct}]$$

This is essentially the value function estimate at step $k$.

**PRIME** (Cui et al., 2025): Implicit process rewards from outcome verification:

$$R_{\text{implicit}}(s_t) = \mathbb{E}_\pi[R_{\text{outcome}} | s_{1:t}] - \mathbb{E}_\pi[R_{\text{outcome}} | s_{1:t-1}]$$

The "advantage" of step $s_t$ — how much it increases expected final reward.

### Using PRMs in RL Training

One naive per-step shaping rule is

$$r_{\text{step}}(s_t) = R_{\text{PRM}}(x, s_{1:t}) - R_{\text{PRM}}(x, s_{1:t-1})$$

This raw difference is not generally policy-invariant when $\gamma\neq1$. Potential-based shaping instead uses

$$F(s_t,s_{t+1})=\gamma\Phi(s_{t+1})-\Phi(s_t).$$

Policy invariance requires a fixed potential on a Markov state representation, compatible terminal handling, and the usual assumptions of the shaping theorem. A learned or co-adapting PRM need not satisfy them.

---

## 24. Self-Improvement and Iterative Training

### Plain English

Can LLMs improve without new human-written rationales? These methods generate traces, use an external answer key, verifier, judge, or reward to filter them, and retrain on selected outputs. They are therefore forms of bootstrapping with external feedback—not feedback-free self-improvement.

### STaR: Self-Taught Reasoner (Zelikman et al., 2022)

```
For iteration k:
    1. GENERATE: For each problem x, sample rationale r ~ M_k(·|x)
    2. FILTER: Keep (x, r) where the final answer is correct
    3. RATIONALIZE: For failures, hint the answer and re-generate
    4. FINE-TUNE: M_{k+1} = SFT(M_k, correct ∪ rationalized)
```

**EM interpretation:**
- E-step: sample reasoning traces conditional on correctness (the latent variable)
- M-step: maximize likelihood of successful traces

$$\theta_{k+1} = \arg\max_\theta \sum_{i: \text{correct}} \log p_\theta(r_i | x_i)$$

The rationalization step is critical — without it, the model only trains on problems it can already solve, creating a coverage bottleneck.

### ReST-EM (Singh et al., 2024)

Generalizes STaR as an expectation-maximization-style self-training procedure with a KL-regularized RL interpretation:

**GROW step (E-step):** Sample $N$ solutions per problem, keep correct ones.

**IMPROVE step (M-step):** Fine-tune on filtered correct solutions.

Connection to KL-regularized RL:

$$\max_\pi \mathbb{E}_{x}\left[ \mathbb{E}_{s \sim \pi(\cdot|x)}[R(x,s)] - \beta \, D_{\text{KL}}(\pi(\cdot|x) \| \pi_0(\cdot|x)) \right]$$

Results: PaLM 2-L on MATH: 40.6% → 52.4% after 3 iterations.

### V-STaR (Hosseini et al., 2024)

STaR only uses correct solutions. V-STaR also trains a **verifier** on incorrect solutions:

```
For iteration k:
    1. Generate solutions, label correct/incorrect
    2. Train generator on correct solutions (STaR step)
    3. Train verifier on (correct, incorrect) pairs (new step)
    4. At inference: generate multiple, select with verifier
```

The verifier provides a discriminative signal that helps select among candidates at test time.

### Quiet-STaR (Zelikman et al., 2024)

Teaches the model to generate internal "thoughts" at *every* token position:

$$p(x_{t+1} | x_{\leq t}) = \alpha_t \cdot p_{\text{think}}(x_{t+1} | x_{\leq t}, \tau_{1:k}) + (1-\alpha_t) \cdot p_{\text{base}}(x_{t+1} | x_{\leq t})$$

Trained with REINFORCE — reward is improvement in next-token prediction. The model learns *when* thinking helps.

---

## 25. MCTS and Search for LLM Reasoning

### Plain English

Instead of generating once from left to right, search over multiple reasoning paths. MCTS is one option; beam search, best-first search, breadth-first search, and depth-first search are distinct alternatives. Each node is a partial trace and each branch is a proposed next step.

### Adapting MCTS to LLMs

Mapping:
- **State**: partial reasoning trace $(x, s_1, \ldots, s_k)$
- **Action**: next reasoning step (sentence/paragraph)
- **Terminal state**: complete solution with final answer
- **Reward**: correctness (binary) or PRM score

UCT selection:

$$a^* = \arg\max_a \left[ \frac{Q(s,a)}{N(s,a)} + c \sqrt{\frac{\ln N(s)}{N(s,a)}} \right]$$

### RAP: Reasoning via Planning (Hao et al., 2023)

Uses the LLM as both world model and value estimator:
- **Expansion**: LLM generates candidate next steps
- **Evaluation**: LLM self-evaluation as reward estimate
- **Selection**: UCT balances exploration/exploitation

### Tree of Thoughts (Yao et al., 2023)

Tree of Thoughts uses explicit breadth-first or depth-first search variants; it is not itself MCTS:
- **BFS variant**: generate $k$ thoughts at each level, evaluate all, keep top-$b$
- **DFS variant**: depth-first with backtracking based on value threshold

Results on Game of 24: 4% (standard prompting) → 74% (ToT with BFS).

### rStar: Mutual Reinforcement (Qi et al., 2024)

Co-trains reasoning policy and process verifier:
1. MCTS with diverse action types (decomposition, analogy, code-based reasoning)
2. PRM provides value estimate for UCT selection
3. Successful traces train the policy; outcomes train the PRM

Small models (1.5B–7B) achieve reasoning comparable to 70B+ models.

### Practical Considerations

| Challenge | Approach |
|-----------|----------|
| Expensive rollouts | Limit depth, cache KV states |
| Action granularity | Sentence or paragraph-level steps |
| Branching factor | 3–8 children per node |
| Evaluation | PRM, ORM, or LLM self-evaluation |
| Compute budget | 8–256 iterations |

---

## 26. RL from Execution Feedback

### Plain English

Code execution supplies a concrete and often inexpensive signal: does the program compile and pass the available tests? The signal is still an incomplete specification. Hidden tests may miss semantic requirements, evaluation data can leak, and agents can exploit sandboxes, timeouts, or harness behavior.

### CodeRL (Le et al., 2022)

Actor-critic for program synthesis:
- **Actor**: code-generating LM
- **Critic**: predicts functional correctness
- **Reward**: unit test execution results

Reward signal:

$$R(p) = \begin{cases} +1 & \text{all tests pass} \\ +0.5 \cdot \frac{|\text{passed}|}{|T|} & \text{compiles, partial pass} \\ -0.5 & \text{compiles, all fail} \\ -1 & \text{compilation/runtime error} \end{cases}$$

### RLTF: Token-Level Rewards from Tracebacks (Liu et al., 2023)

Innovation: use error tracebacks to assign **token-level** rewards:

$$R_{\text{line}}(l_i) = \begin{cases} -1 & l_i \text{ appears in error traceback} \\ 0 & \text{otherwise} \end{cases}$$

This provides dense credit assignment — the model learns *which specific lines* cause errors.

### RLEF at Scale (Gehring et al., 2024)

Online PPO with execution-based reward applied to Llama 3.1 70B:

$$\max_\theta \mathbb{E}_{x, p \sim \pi_\theta} \left[ R_{\text{exec}}(p, T_x) \right] - \beta \, D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$

The RLEF paper reports results for a particular Llama 3.1 70B setup on HumanEval+ and MBPP+ and compares online RL with selected offline baselines. Preserve the paper's model versions, test suites, sampling budgets, and date when citing that result; do not generalize it to a universal online-versus-offline ordering.

---

## 27. Multi-Turn RL and Agentic Behavior

### Plain English

When an LLM agent interacts over multiple turns — answering follow-ups, calling tools, receiving results — each turn is an action in a multi-turn MDP. The challenge: credit assignment across turns. If the agent fails after 10 steps, which steps were the mistakes?

### Multi-Turn MDP Formulation

$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, T, R, \gamma, \rho_0)$$

- **State** $s_t = (x_0, a_0, o_1, a_1, o_2, \ldots, o_t)$: full conversation history
- **Action** $a_t$: complete agent response (a sequence of tokens)
- **Transition** $T(s_{t+1}|s_t, a_t)$: environment response (user reply, tool output)
- **Reward** $R(s_t, a_t)$: often sparse terminal (task success/failure)

Turn-level policy factorizes over tokens:

$$\pi_\theta(a_t | s_t) = \prod_{l=1}^{L_t} \pi_\theta(y_l^{(t)} | s_t, y_{<l}^{(t)})$$

### Connection to Options Framework

Each conversational turn can be modeled **by analogy** to an option:
- Intra-option policy: token-level generation within a turn
- Termination condition: end-of-turn token
- High-level policy selects response type: respond, call tool, ask clarification, terminate

### RL for Tool Use

**ReAct** (Yao et al., 2023) is a prompting/agent framework that interleaves reasoning and actions. It defines a useful trajectory structure but is not by itself an RL algorithm:

$$\tau = (o_1, \text{thought}_1, \text{action}_1, o_2, \text{thought}_2, \text{action}_2, \ldots)$$

**Structured action space:**

$$a_t = \begin{cases} \text{Thought}(t) & \text{internal reasoning} \\ \text{Action[tool]}(args) & \text{tool invocation} \\ \text{Finish}(answer) & \text{terminal} \end{cases}$$

**AgentQ** (Putta et al., 2024): combines MCTS for exploration with DPO for training:

$$\mathcal{L}_{\text{AgentQ}} = -\mathbb{E}_{(s, a_w, a_l) \sim \mathcal{D}_{\text{MCTS}}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(a_w|s)}{\pi_{\text{ref}}(a_w|s)} - \beta \log \frac{\pi_\theta(a_l|s)}{\pi_{\text{ref}}(a_l|s)}\right)\right]$$

---

## 28. Scaling Laws and Advanced Methods

### Scaling Laws for RL in LLMs

Post-training compute is often smaller than pretraining compute, but there is no stable universal 1–10% ratio: accounting differs across organizations, and generation, reward inference, rejected rollouts, and evaluation may dominate.

As RL scales, the binding constraint shifts:
1. **Small budget**: optimization-limited (not enough updates)
2. **Medium budget**: RM-limited (reward model accuracy caps progress)
3. **Large budget**: overoptimization-limited (Goodhart's law)

In the InstructGPT study, a 1.3B PPO-ptx model was preferred to the much larger original GPT-3 baseline under that study's human evaluation. State the exact models and evaluation rather than turning this result into a universal compute multiplier.

### RLHF vs SFT: When RL Wins

Maximum-likelihood SFT can be interpreted as minimizing forward KL from the demonstration distribution to the model on the training contexts:

$$\pi_{\text{SFT}}=\arg\min_\pi D_{KL}(\pi_{data}\|\pi).$$

RLHF optimizes reward (mode-seeking): $\pi_{\text{RL}} = \arg\max_\pi \mathbb{E}_\pi[R] - \beta D_{\text{KL}}(\pi \| \pi_{\text{ref}})$

| Regime | SFT wins | RL wins |
|--------|----------|---------|
| Data | Strong demonstrations cover desired behavior | A reliable reward/verifier can score useful novel samples |
| Task | Density estimation closely matches the goal | Search and credit assignment add value beyond imitation |
| Main risk | Compounding imitation error and limited coverage | Reward error, verifier exploitation, and unstable optimization |

How capability and safety tradeoffs change with model scale is an empirical question. Do not assume that an “alignment tax” monotonically shrinks without a matched scaling study.

### SPIN: Self-Play Fine-Tuning (Chen et al., 2024)

Two-player game: current model vs previous iteration:

$$\mathcal{L}_{\text{SPIN}}(\theta) = \mathbb{E}\left[\log(1 + e^{-\lambda(y_{\text{real}}, x; \theta)}) + \log(1 + e^{\lambda(y_{\text{fake}}, x; \theta)})\right]$$

where $\lambda(y, x; \theta) = \log \frac{\pi_\theta(y|x)}{\pi_{t-1}(y|x)}$.

**Fixed point**: $\pi^* = p_{\text{data}}$ — converges when the model can't distinguish its outputs from human data. Analogous to a GAN with the policy as both generator and discriminator.

### Nash Learning from Human Feedback (Munos et al., 2024)

Replaces pointwise reward with a preference game:

$$u(\pi_1, \pi_2) = \mathbb{E}_{x}\left[\mathbb{E}_{\substack{y_1 \sim \pi_1 \\ y_2 \sim \pi_2}}\left[P(y_1 \succ y_2 | x) - \frac{1}{2}\right]\right]$$

Nash policy: $u(\pi^*_{\text{Nash}}, \pi) \geq 0 \quad \forall \pi$

Nash-MD update:

$$\pi_{t+1}(y|x) \propto \pi_t(y|x) \exp\left(\eta \cdot \mathbb{E}_{y' \sim \pi_t}\left[P(y \succ y'|x) - \frac{1}{2}\right]\right)$$

**What the game formulation addresses:** it works directly with pairwise preferences and can represent non-transitivity that a single scalar reward cannot. It introduces its own sampling, equilibrium-computation, and preference-model errors and is not uniformly superior to scalar-reward RLHF.

### KL Divergence Management

The KL decomposes over tokens:

$$D_{\text{KL}}(\pi_\theta(\cdot|x) \| \pi_{\text{ref}}(\cdot|x)) = \mathbb{E}_{y \sim \pi_\theta}\left[\sum_{t=1}^{|y|} \log \frac{\pi_\theta(y_t | x, y_{<t})}{\pi_{\text{ref}}(y_t | x, y_{<t})}\right]$$

**Alternative divergences explored:**
- Jensen-Shannon: $D_{\text{JS}} = \frac{1}{2}D_{\text{KL}}(\pi\|m) + \frac{1}{2}D_{\text{KL}}(\pi_{\text{ref}}\|m)$
- Chi-squared: stronger penalty on large deviations
- Renyi ($\alpha$-divergence): interpolates between behaviors

### DAPO: A systems-and-objective recipe (Yu et al., 2025)

Key findings for reasoning RL:

1. **Clip-Higher:** retain clipping but decouple the lower and upper ranges, using a larger $\varepsilon_{high}$ to leave more room for low-probability positive-advantage tokens:

$$L=\min\left(\rho A,\operatorname{clip}(\rho,1-\varepsilon_{low},1+\varepsilon_{high})A\right),\qquad \varepsilon_{high}>\varepsilon_{low}.$$

2. **Dynamic sampling:** resample/filter all-correct and all-incorrect groups so a batch contains a controlled number of nonzero relative-advantage groups. This improves useful-gradient density but changes the prompt distribution and costs extra generation.

3. **Token-level loss reduction:** average over all valid tokens in the batch instead of giving every sequence equal total weight. Relative to sequence-level averaging, long responses receive more aggregate weight, so length dynamics must be monitored.

4. **Overlong handling:** first mask unreliable truncated samples, then use a soft piecewise penalty near the maximum length rather than the unrelated cosine rule below.

### Online vs Offline RL for LLMs

| Property | Online (PPO) | Offline (DPO) | Hybrid |
|----------|-------------|---------------|--------|
| Distribution mismatch | Data become stale during updates and prompts may shift | Response data can be far from the current policy | Depends on refresh schedule |
| Compute | High (generation) | Low (fixed data) | Medium |
| Exploration | Natural | Limited to data | Periodic |
| Potential | Can discover new responses if the reward is reliable | Strong when fixed data cover desired behavior | Can combine fresh data with simpler updates |
| Stability | Sensitive to estimators and systems | Simpler loop but still vulnerable to overfitting | Inherits both design choices |

**Hybrid approach** (Rejection Sampling Fine-Tuning):

$$\mathcal{D}_{\text{RFT}} = \{(x, y^*) : y^* = \arg\max_{y \in \{y_1,...,y_K\}} R(x,y),\; y_k \sim \pi_t(\cdot|x)\}$$

Then SFT on $\mathcal{D}_{\text{RFT}}$. A single update is fixed-data self-training; repeatedly regenerating from $\pi_t$ makes the overall procedure iterative/on-policy data collection, not purely offline RL.

---

## 29. Reward Shaping for LLM Training

### Composite Reward Design

$$R_{\text{total}}(x, o) = \underbrace{R_{\text{correct}}(x, o)}_{\text{primary}} + \underbrace{\lambda_1 R_{\text{format}}(o) + \lambda_2 R_{\text{length}}(o) + \lambda_3 R_{\text{rep}}(o)}_{\text{auxiliary}}$$

**Correctness**: binary or partial credit.

**Format**: small reward for structured output (e.g., `<think>...</think><answer>...</answer>`).

**Length shaping:** there is no generally correct length penalty. If truncation makes the correctness label unreliable, one transparent option is DAPO's soft overlong punishment:

$$R_{length}(o)=\begin{cases}0,&|o|\le L_{max}-L_{cache},\\
\dfrac{L_{max}-L_{cache}-|o|}{L_{cache}},&L_{max}-L_{cache}<|o|\le L_{max},\\
-1,&|o|>L_{max}.
\end{cases}$$

This is an implementation-specific heuristic and can create its own incentive to stop early.

**Length-conditional normalization** (prevents length-reward correlation):

$$\hat{A}_i = \frac{r_i - \text{mean}(r_j : |o_j| \in \text{same bucket})}{\text{std}(r_j : |o_j| \in \text{same bucket})}$$

**Repetition penalty**: $R_{\text{rep}}(o) = -\gamma \cdot \text{max\_ngram\_repeat\_ratio}(o)$

---

## Summary: Key Equations

| Method | Core Equation |
|--------|--------------|
| RLHF objective | $\max_\theta \mathbb{E}_\pi[r_\phi(x,y)] - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ |
| Optimal policy | $\pi^*(y|x) = \frac{1}{Z}\pi_{\text{ref}}(y|x)\exp(r(x,y)/\beta)$ |
| RM loss (Bradley-Terry) | $-\log\sigma(r_\phi(x,y_w) - r_\phi(x,y_l))$ |
| DPO loss | $-\log\sigma(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)})$ |
| GRPO advantage | $\hat{A}_i = (r_i - \bar{r}) / \sigma_r$ |
| One PRM aggregation | $\min_{k=1}^n p_\phi(\text{correct} \mid x, s_{1:k})$ |
| One empirical RL overoptimization fit | $R^*_{gold}(d) = \alpha\sqrt{d} - \beta d$ in the cited synthetic setup |
| Nash RLHF | $\pi^* = \arg\max_\pi \min_\mu [u(\pi,\mu) - \tau D_{\text{KL}}(\pi\|\pi_{\text{ref}})]$ |
| STaR/ReST-EM | $\theta_{k+1} = \arg\max_\theta \sum_{s: R(x,s)=1} \log\pi_\theta(s|x)$ |

---

## Key References

### Foundational RLHF
- [Ouyang et al. (2022), InstructGPT](https://arxiv.org/abs/2203.02155)
- [Stiennon et al. (2020), Learning to Summarize](https://arxiv.org/abs/2009.01325)
- [Bai et al. (2022), Helpful and Harmless Assistant](https://arxiv.org/abs/2204.05862)
- [Ziegler et al. (2019), Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)

### Preference Optimization
- [Rafailov et al. (2023), DPO](https://arxiv.org/abs/2305.18290)
- [Ethayarajh et al. (2024), KTO](https://arxiv.org/abs/2402.01306)
- [Meng et al. (2024), SimPO](https://arxiv.org/abs/2405.14734)
- [Hong et al. (2024), ORPO](https://arxiv.org/abs/2403.07691)

### Reasoning RL
- [DeepSeek-AI (2025; revised 2026), DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [DeepSeek-AI (2024), DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
- [Lightman et al. (2023), Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)
- [Wang et al. (2024), Math-Shepherd](https://arxiv.org/abs/2312.08935)
- [Zelikman et al. (2022), STaR](https://arxiv.org/abs/2203.14465)
- [Singh et al. (2024), ReST-EM](https://arxiv.org/abs/2312.06585)
- [Yu et al. (2025), DAPO](https://arxiv.org/abs/2503.14476)

### Search & Planning
- [Hao et al. (2023), RAP](https://arxiv.org/abs/2305.14992)
- [Yao et al. (2023), Tree of Thoughts](https://arxiv.org/abs/2305.10601)
- [Qi et al. (2024), rStar](https://arxiv.org/abs/2408.06195)

### Code RL
- [Le et al. (2022), CodeRL](https://arxiv.org/abs/2207.01780)
- [Liu et al. (2023), RLTF](https://arxiv.org/abs/2307.04349)
- [Gehring et al. (2024), RLEF](https://arxiv.org/abs/2410.02089)

### Scaling & Overoptimization
- [Gao et al. (2022), Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)
- [Eisenstein et al. (2023), Reward-Model Ensembles](https://arxiv.org/abs/2312.09244)

### Advanced Methods
- [Chen et al. (2024), SPIN](https://arxiv.org/abs/2401.01335)
- [Munos et al. (2024), Nash Learning from Human Feedback](https://arxiv.org/abs/2312.00886)
- [Putta et al. (2024), Agent Q](https://arxiv.org/abs/2408.07199)
- [Zhou et al. (2024), ArCHer](https://arxiv.org/abs/2402.19446)
- [Cui et al. (2025), PRIME](https://arxiv.org/abs/2502.01456)

---

## Bridge to the 2026 research snapshot

1. **Credit assignment in long chains**: propagating sparse rewards through 10,000+ token reasoning traces
2. **Scaling test-time compute**: formalizing when to train larger vs. let smaller models "think longer"
3. **Exploration in reasoning**: moving beyond local optima to discover new reasoning strategies
4. **Verification of unverifiable domains**: extending RLVR beyond math/code to open-ended reasoning
5. **Multi-turn credit assignment**: which turn in a 10-turn agent interaction mattered?
6. **Safety-reasoning tension**: reasoning RL (longer chains) vs. safety training (RLHF) can conflict
7. **Efficiency**: generating $G=64$ completions per prompt for GRPO is expensive
8. **Reward model collapse**: PRMs trained on model-generated data may not generalize as policy improves

---

These themes are expanded, with source-status labels and project kill criteria, in Part XI. This chapter's evidence snapshot is 2026-07-12; future updates should revise the date and primary references rather than silently replacing claims.

## Knowledge check and exercises

1. Derive the KL-regularized optimal policy and state the support/normalization assumptions required for $Z(x)$ to be finite.
2. Explain two ways a programmatic verifier can be exploited without the final answer being semantically correct.
3. Compare sequence-level and token-level loss reduction for one short and one long GRPO response.
4. **Implementation:** construct a toy grouped-reward estimator with all-equal groups, length imbalance, and a noisy verifier; report how filtering and normalization change the estimator.

**Reading exercise:** for one benchmark claim in this chapter, record the exact model checkpoint, pass@$k$, sampling temperature, token budget, tool access, and evaluation date. If any field is unavailable, label the comparison incomplete.

*Next: Part IX — Statistical Corner Cases in RL (finite-sample effects, bootstrapping, off-policy pathologies, and policy-gradient failure modes)*
