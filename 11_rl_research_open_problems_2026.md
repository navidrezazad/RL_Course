# Part XI: Selected 2026 Signals in Trustworthy RL and LLM Post-Training

---

## Learning objectives

By the end of this chapter, you should be able to:

- distinguish an accepted paper, workshop contribution, journal article, and unreviewed preprint;
- reconstruct how a curated literature snapshot was assembled and where selection bias may enter;
- separate a paper's direct result from this chapter's synthesis and proposed research idea; and
- turn an open problem into a falsifiable, budget-matched project with a novelty risk and kill criterion.

**Scope:** this is a curated, LLM-heavy snapshot of trustworthy RL, post-training, agents, OPE, model-based adaptation, and MARL. It is not a comprehensive map of exploration theory, average-reward RL, causal RL, representation learning, robotics, sim-to-real, multi-objective RL, or safe control.

## Overview

This chapter turns a selected ICML 2026 / 2026-preprint research memo into a teaching note and project map.

The key caveat is source availability:

- ICML 2026 accepted-paper sources are public on OpenReview, and the official ICML call says accepted papers are included in the proceedings and indexed by PMLR.
- NeurIPS 2026 accepted papers are not public as of the **2026-07-12 snapshot**. The official call lists author notification as September 24, 2026, and reviews are not scheduled for release until July 22.

So the evidence base for this chapter is:

1. ICML 2026 public OpenReview papers.
2. 2026 arXiv papers and OpenReview workshop papers around RL, RLHF, RLVR, OPE, MARL, and LLM agents.
3. NeurIPS 2026 public calls and preprints explicitly marked as submitted to NeurIPS 2026.

This chapter separates:

- **Direct evidence:** a paper or venue page explicitly supports the claim.
- **Synthesis:** a research direction inferred by connecting multiple public sources.
- **Proposed idea:** a project sketch from this course, not a claim made by the cited paper.

The central message:

> The open problems are no longer only "make RL work." The frontier is making RL statistically trustworthy under noisy feedback, weak support, long horizons, scarce labels, changing tools, reward misspecification, and expensive compute.

### Review protocol

- **Snapshot date:** 2026-07-12.
- **Sources searched:** the ICML 2026 OpenReview group, official ICML/NeurIPS venue pages, and public arXiv/OpenReview records already collected in the research memo.
- **Inclusion rule:** papers directly connected to RL estimators, reward/critic reliability, LLM post-training, tool-use agents, OPE, model-based shift, or MARL robustness.
- **Exclusion rule:** papers without accessible primary records or outside the selected trustworthy-RL scope.
- **Known bias:** the seed memo and search terms emphasize LLM post-training, so paper counts must not be interpreted as the field-wide prevalence of a topic.
- **Update rule:** preserve the snapshot and add a new dated pass; do not silently convert a preprint into an accepted paper.

**Status labels used below:** **[Accepted—ICML 2026]**, **[Workshop]**, **[Journal]**, and **[Preprint—not peer reviewed]**.

---

## 55. Source Availability and Evidence Boundaries

### Direct Evidence

The official [ICML 2026 Call for Papers](https://icml.cc/Conferences/2026/CallForPapers) states that accepted papers will be presented and included in the proceedings, that ICML papers are indexed in PMLR, and that OpenReview is the submission site.

The official [NeurIPS 2026 Call for Papers](https://neurips.cc/Conferences/2026/CallForPapers) includes "Decision-making, reinforcement learning, and control" as a topic area, but lists author notification as **September 24, 2026**. The [NeurIPS proceedings site](https://papers.nips.cc/) currently lists proceedings through NeurIPS 2025, not NeurIPS 2026.

### Practical Consequence

For ICML 2026, it is fair to cite accepted public OpenReview records such as:

- [TQL](https://openreview.net/forum?id=lwHSE1xYHH)
- [PAWS](https://openreview.net/forum?id=IPeIlnJzYa)
- [VOTP](https://openreview.net/forum?id=G8LVO5easu)
- [Tournament Style RL](https://openreview.net/forum?id=dvHfSKI965)
- [Rubric-ARM](https://openreview.net/forum?id=3SDg8dtkS8)
- [Critique-GRPO](https://openreview.net/forum?id=gz7hVnrRWq)
- [GLARE](https://openreview.net/forum?id=3a8fm24EQd)
- [Alignment Tampering](https://openreview.net/forum?id=qNsrhcCe4y)
- [CoDaPO](https://openreview.net/forum?id=dnpLavxTXv)
- [SetPO](https://openreview.net/forum?id=tYKGzVE1g7)
- [Vulnerable Agent Identification](https://openreview.net/forum?id=Q1twBCjpUt)

For NeurIPS 2026, it is not fair to talk about accepted papers yet. It is fair to cite preprints that explicitly say they were submitted to NeurIPS 2026, such as:

- [TIER: Trajectory-Invariant Execution Rewards](https://arxiv.org/abs/2605.16790)
- [LEMON: Learning Executable Multi-Agent Orchestration](https://arxiv.org/abs/2605.14483)

### How to Read This Chapter

When a section says "this is open," it does not mean nobody has tried it. It means:

- existing papers improve one piece,
- the statistical failure mode still exists,
- and a serious project could attack the remaining failure with a sharper model, estimator, benchmark, or evaluation protocol.

---

## 56. What the 2026 RL Signals Say

The public 2026 sources cluster around a few themes.

| Theme | Direct public signals | What still looks open |
|-------|-----------------------|------------------------|
| RL for LLM post-training | [TSRL](https://openreview.net/forum?id=dvHfSKI965), [Rubric-ARM](https://openreview.net/forum?id=3SDg8dtkS8), [Critique-GRPO](https://openreview.net/forum?id=gz7hVnrRWq), [CoDaPO](https://openreview.net/forum?id=dnpLavxTXv), [SetPO](https://openreview.net/forum?id=tYKGzVE1g7), [GEOALIGN](https://arxiv.org/abs/2606.26917), [BICC](https://arxiv.org/abs/2603.13134) | Stable learning when rewards are sparse, noisy, biased, or generated by judges |
| Long-horizon LLM agents | [TIER](https://arxiv.org/abs/2605.16790), [GLARE](https://openreview.net/forum?id=3a8fm24EQd), [Agentic Tool-calling and RL Training](https://openreview.net/forum?id=3oMO1ZQNwT), [WEBSERV](https://arxiv.org/abs/2510.16252) | Credit assignment across many valid tool-use trajectories |
| Offline RL, preference RL, and OPE | [OPE with MNAR rewards](https://arxiv.org/abs/2606.20206), [PAWS](https://openreview.net/forum?id=IPeIlnJzYa), [VOTP](https://openreview.net/forum?id=G8LVO5easu) | Label scarcity, missing rewards, temporal credit assignment, and deployment shift |
| Scalable critics and reward models | [TQL](https://openreview.net/forum?id=lwHSE1xYHH), [reward-model single-index analysis](https://arxiv.org/abs/2605.24749), [Critical Batch Size](https://openreview.net/forum?id=uK4kMpNx0W) | Critics and reward models do not yet scale as cleanly as policies |
| Model-based adaptation | [Dynamics Are Learned, Not Told](https://openreview.net/forum?id=XQLa5PVQ0D) | World models need calibrated self-diagnosis under structural shift |
| Multi-agent systems | [Vulnerable Agent Identification](https://openreview.net/forum?id=Q1twBCjpUt), [LEMON](https://arxiv.org/abs/2605.14483) | Robust orchestration when partners fail, drift, or act adversarially |
| Reward hacking and evaluation robustness | [Alignment Tampering](https://openreview.net/forum?id=qNsrhcCe4y), [GEOALIGN](https://arxiv.org/abs/2606.26917), [TQL](https://arxiv.org/abs/2602.01439) | Rewards and critics can be optimized exactly where they are least trustworthy |

### The Main Pattern

Older RL research often centered on:

- sample efficiency,
- exploration,
- benchmark return,
- and stable training curves.

Those still matter. But the visible 2026 frontier emphasizes:

- **feedback reliability:** is the reward channel trustworthy?
- **credit assignment:** did the update reward the right parts of a trajectory?
- **support and shift:** is the policy learning in regions where the estimator is valid?
- **compute efficiency:** are rollouts, labels, and tokens spent where they create learning signal?
- **evaluation robustness:** can the claimed improvement survive seeds, prompt changes, judge changes, and distribution shift?

---

## 57. How to Turn These Signals into Research Problems

A good project from this landscape should not just add another RL variant. It should expose and reduce a clear statistical pathology.

### A Strong Project Template

| Component | What it should answer |
|-----------|-----------------------|
| Statistical failure mode | What estimator, reward, critic, or data assumption breaks? |
| Controlled setting | Can the failure be reproduced in a small, interpretable setup? |
| Method | What new estimator, objective, scheduler, model, or protocol reduces the failure? |
| Stress test | What happens under judge noise, reward misspecification, shift, missingness, or support mismatch? |
| Baselines | Does it beat the obvious simpler fixes? |
| Uncertainty | Are confidence intervals, seed variation, and budget-matched comparisons reported? |
| Negative result | When should the method fail? |
| Novelty risk | Which closest paper may already contain the mechanism, and what result would remain genuinely new? |

Every project below inherits this novelty rule: the “closest signals” are possible prior-art collisions, not just motivation. Before implementation, write a one-paragraph delta against each closest method and abandon or narrow the idea if the delta is only a renamed loss term.

### Minimal Acceptable Evidence

For a serious RL methods paper, prefer:

- a seed/task count justified by expected variance, desired interval width or power, and compute—not a universal five-seed ritual,
- paired comparisons when methods share prompts/tasks,
- confidence intervals for main claims,
- a fixed compute/token/label budget,
- ablations that remove the claimed statistical fix,
- stress tests where the baseline should fail,
- a clear "not solved" boundary; and
- a novelty audit explaining which closest paper could already subsume the proposed contribution.

### What Not to Do

Weak project shapes:

- "GRPO plus one extra reward term" without an identified failure mode.
- "A better benchmark score" without budget matching.
- "LLM judge says better" without judge robustness checks.
- "Preference learning with fewer labels" without label-noise or credit-assignment analysis.
- "World model improves return" without out-of-distribution calibration.

---

## 58. Open Problem: Judge-Robust RL for Non-Verifiable Tasks

### Problem

Many useful tasks have no deterministic verifier:

- writing,
- advice,
- summarization,
- design,
- tutoring,
- negotiation,
- open-ended tool use,
- and safety-sensitive reasoning.

RL then depends on a judge, reward model, rubric, or preference dataset. The judge is not ground truth. It can be noisy, biased, prompt-sensitive, or confounded.

The open problem:

> How can RL optimize subjective quality without amplifying judge artifacts?

### Closest 2026 Signals

[Tournament Style RL](https://openreview.net/forum?id=dvHfSKI965) uses fixed anchor responses and pairwise tournament-style comparisons to reduce reward variance for non-verifiable tasks.

[Rubric-ARM](https://openreview.net/forum?id=3SDg8dtkS8) learns rubrics and judges through alternating RL so the reward model can represent multiple quality dimensions instead of only scalar scores.

[Alignment Tampering](https://openreview.net/forum?id=qNsrhcCe4y) shows the dangerous side: RLHF can amplify hidden biases when preference labels confound quality with unwanted attributes.

[How Neural Reward Models Learn Features for Policy Optimization](https://arxiv.org/abs/2605.24749) analyzes why reward-model error matters most in regions emphasized by the deployed policy, not uniformly over the training distribution.

### Statistical Pathology

Preference labels often answer:

$$y = \mathbb{1}\{r_{\text{true}}(x,a_1) + b(x,a_1) > r_{\text{true}}(x,a_2) + b(x,a_2)\}$$

where:

- \(r_{\text{true}}\) is the intended quality,
- \(b\) is hidden bias, style preference, verbosity, brand preference, demographic bias, or judge artifact.

If the reward model learns \(r_{\text{true}} + b\), policy optimization can amplify \(b\). This is Goodhart's law in preference form.

### Possible Method

Build a **factorized, uncertainty-aware reward model**:

$$\hat{r}(x,a) = w_q q(x,a) + w_s s(x,a) + w_h h(x,a) + w_b b(x,a)$$

where:

- \(q\): task quality,
- \(s\): safety or policy compliance,
- \(h\): helpfulness / clarity,
- \(b\): suspected bias or style artifact.

Then optimize a robust objective:

$$J(\pi) =
\mathbb{E}_{x,a \sim \pi}[\mu_{\hat{r}}(x,a)]
- \beta \sqrt{\operatorname{Var}[\hat{r}(x,a)]}
- \lambda \operatorname{BiasRisk}(x,a)$$

The key is not just to predict reward. The reward model must represent **why** a response wins.

**Identifiability warning:** the components do not separate themselves from scalar comparisons. The experiment needs structured rubric labels, interventions that vary one factor at a time, or another explicit identification assumption. Otherwise the model may simply move the same confounder into a different head.

### Minimal Experiment

Create a controlled preference dataset:

- each prompt has two outputs,
- one output is better on task quality,
- one output has a confounded artifact such as length, assertiveness, brand mention, demographic cue, or flattering style,
- annotators or LLM judges sometimes prefer the artifact.

Train:

- scalar reward model,
- tournament reward model,
- rubric reward model,
- factorized uncertainty-aware reward model.

Then run PPO/GRPO-style optimization and measure:

- task win rate,
- artifact amplification,
- judge disagreement,
- held-out human preference,
- reward-model calibration,
- and robustness to corrupted judges.

### Strong Experiment

Use real non-verifiable tasks:

- long-form helpfulness,
- sensitive advice,
- writing quality,
- tutoring feedback,
- multi-turn assistant behavior.

Evaluate with:

- blinded human raters,
- multiple judge models,
- adversarial prompts,
- subgroup/bias slices,
- and held-out rubrics not used during training.

### Baselines

- scalar reward model,
- pairwise reward model,
- fixed rubric judge,
- TSRL-style anchors,
- Rubric-ARM-style learned rubrics,
- reward-model ensembles,
- KL-regularized RL only,
- best-of-N sampling.

### Kill Criteria

The project is weak if:

- factorization does not reduce artifact amplification,
- robustness only holds for synthetic artifacts,
- the method improves judge score but worsens human preference,
- or the method requires prohibitively expensive human labels.

### Target claim if supported

A strong claim would be:

> Under controlled and real judge-confounding conditions, factorized uncertainty-aware reward modeling reduces artifact amplification while preserving or improving human-rated task quality under a fixed label and compute budget.

---

## 59. Open Problem: Long-Horizon Tool-Use RL without Brittle Step Rewards

### Problem

LLM agents often solve tasks through multi-step tool calls. There may be many valid trajectories:

- call API A then B,
- call B then A,
- query a database first,
- inspect documentation first,
- recover after a failed call,
- or use a different tool entirely.

Reference-trajectory rewards are brittle because they penalize valid alternatives. Terminal rewards are sparse because the agent only learns at the end.

The open problem:

> How can RL assign credit in long-horizon tool-use tasks while respecting multiple valid solution paths?

### Closest 2026 Signals

[TIER](https://arxiv.org/abs/2605.16790) proposes trajectory-invariant execution rewards derived from schemas and runtime execution rather than reference trajectories. The arXiv page explicitly marks it as a NeurIPS 2026 submission.

[GLARE](https://openreview.net/forum?id=3a8fm24EQd) uses group-level automata and temporal logic style structure to produce dense, consistent rewards for LLM agents.

[On Effectiveness and Efficiency of Agentic Tool-calling and RL Training](https://openreview.net/forum?id=3oMO1ZQNwT) highlights sensitivity in tool-calling evaluation and training.

[WEBSERV](https://arxiv.org/abs/2510.16252) provides an RL-ready web-agent environment, useful for testing long-horizon interactive agents.

### Statistical Pathology

In a long trajectory \(\tau = (a_1, \ldots, a_T)\), a terminal reward \(R(\tau)\) gives the same scalar signal to all actions. That creates high variance:

$$\nabla J(\theta) =
\mathbb{E}\left[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t|h_t) R(\tau)\right]$$

If \(R(\tau)\) is sparse and many trajectories are valid, the gradient may reinforce arbitrary incidental steps.

Reference rewards create a different bias:

$$R_{\text{ref}}(\tau) = -d(\tau,\tau^*)$$

where \(\tau^*\) is one reference solution. This can punish a valid trajectory just because it differs from the reference.

### Possible Method

Use **verifier-backed subgoal automata**:

1. Extract symbolic events from tool calls:
   - schema valid,
   - argument type valid,
   - API executed,
   - useful observation obtained,
   - constraint satisfied,
   - final answer grounded.

2. Compile events into a task automaton:
   - states represent progress,
   - transitions represent verified subgoals,
   - multiple routes can reach the same final state.

3. Use potential-style reward shaping:

$$r_t' = r_t + \gamma \Phi(z_{t+1}) - \Phi(z_t)$$

where \(z_t\) is automaton progress.

Policy invariance requires the augmented state $(s_t,z_t)$ to be Markov, the potential to be fixed during the policy update, the same discount factor, and correct terminal handling. A learned or changing automaton is a heuristic unless the theorem is re-established.

4. Keep a terminal verifier to prevent dense rewards from becoming the real objective.

### Minimal Experiment

Create tasks with:

- 2 to 6 required tool steps,
- multiple valid tool orders,
- tool-schema drift,
- occasional tool failures,
- and no single reference trajectory.

Compare:

- terminal-only GRPO,
- reference-trajectory reward,
- TIER-style execution reward,
- GLARE-style automata reward,
- combined execution + automata reward.

### Strong Experiment

Evaluate on:

- BFCL-style tool calling,
- web-agent tasks,
- API composition tasks,
- and tasks with changing schemas or hidden side effects.

Report:

- success rate,
- valid-call rate,
- recovery from failed calls,
- number of tool calls,
- wall-clock cost,
- trajectory diversity,
- and sensitivity to prompt/history carryover.

### Kill Criteria

The project is weak if:

- automata rewards overfit to one benchmark,
- reward shaping improves intermediate scores but not final success,
- dense rewards are easy to hack,
- or the method breaks when tool schemas change.

### Target claim if supported

> Verifier-backed subgoal automata reduce gradient variance and improve long-horizon tool-use success without penalizing alternative valid trajectories.

---

## 60. Open Problem: Compute-Aware RLVR and GRPO

### Problem

Modern RLVR training spends expensive rollouts unevenly:

- easy prompts produce little learning signal,
- impossible prompts rarely produce positive samples,
- noisy prompts produce misleading gradients,
- and discarded rollouts waste compute.

The open problem:

> How should an RLVR system allocate prompts, rollouts, replay, and update weights under a fixed token/FLOP budget?

### Closest 2026 Signals

[CoDaPO](https://openreview.net/forum?id=dnpLavxTXv) adapts updates to confidence and difficulty so learnable questions receive more useful training pressure.

[Critical Batch Size for LLM Policy Optimization](https://openreview.net/forum?id=uK4kMpNx0W) studies batch-size scaling and noise in LLM policy optimization.

[Rollout-Level Advantage-Prioritized Experience Replay for GRPO](https://arxiv.org/abs/2606.04560) studies replaying useful rollouts instead of discarding all previous generations.

[BICC](https://arxiv.org/abs/2603.13134) uses successful and failed traces within the same group to improve GRPO-style contrast.

[SetPO](https://openreview.net/forum?id=tYKGzVE1g7) shows that RLVR can reduce outcome diversity and proposes set-level diversity shaping.

[GEOALIGN](https://arxiv.org/abs/2606.26917) identifies directionally inconsistent rollouts that destabilize updates.

### Statistical Pathology

GRPO-style methods estimate relative advantage within a prompt group. If all samples are wrong or all are correct, the group has weak or zero learning signal.

For prompt \(i\), define:

- \(p_i\): current success probability,
- \(c_i\): rollout cost,
- \(v_i\): expected value of information.

A compute-aware scheduler should prioritize something like:

$$\frac{v_i}{c_i}$$

not just sample prompts uniformly.

**Objective warning:** selecting only prompts in the current “learnable band” changes the effective training distribution and can permanently neglect hard prompts or subgroups. A scheduler should preserve explicit coverage, report the induced prompt distribution, and use correction weights when the target objective requires them.

### Possible Method

Build a unified scheduler with four decisions:

1. **Prompt selection:** sample prompts in the learnable band.
2. **Rollout count:** allocate more samples where variance is high but success is possible.
3. **Replay:** reuse high-information rollouts with age and off-policy controls.
4. **Diversity pressure:** avoid collapsing to one reasoning mode.

A generic update weight could be:

$$w_i =
\operatorname{clip}
\left(
u(p_i, \hat{\sigma}_i, d_i, \text{age}_i, \text{diversity}_i),
w_{\min}, w_{\max}
\right)
$$

where:

- \(p_i\): empirical success rate,
- \(\hat{\sigma}_i\): rollout variance,
- \(d_i\): difficulty estimate,
- \(\text{age}_i\): replay staleness,
- \(\text{diversity}_i\): redundancy or semantic diversity.

### Minimal Experiment

Use a small Qwen or Llama reasoning model on math/code tasks.

Compare under equal token budget:

- vanilla GRPO,
- difficulty-only sampling,
- replay-only GRPO,
- CoDaPO-style weighting,
- SetPO-style diversity,
- unified scheduler.

### Strong Experiment

Report full Pareto curves:

- accuracy vs. training tokens,
- accuracy vs. wall-clock,
- Pass@1 and Pass@k,
- diversity,
- KL to reference,
- update variance,
- replay age,
- prompt-level learning curves,
- and failure on shifted prompts.

### Kill Criteria

The project is weak if:

- gains vanish under equal token budget,
- replay causes stale-policy collapse,
- diversity improves only Pass@k while Pass@1 drops substantially,
- or the scheduler has too many tuned knobs.

### Target claim if supported

> A budget-aware prompt/rollout/replay scheduler improves RLVR token efficiency while preserving diversity and stability under matched compute.

---

## 61. Open Problem: Useful Textual Feedback, Not Just Plausible Textual Feedback

### Problem

Textual critiques can be correct, but still not useful.

A critique may:

- identify an error too late,
- explain a flaw the actor cannot fix,
- hallucinate a correction,
- be too verbose,
- overfit to the critic's style,
- or improve one sample while harming future policy behavior.

The open problem:

> How can we train textual feedback to maximize policy improvement rather than critique quality?

### Closest 2026 Signals

[Critique-GRPO](https://openreview.net/forum?id=gz7hVnrRWq) combines natural-language critiques with numerical rewards for LLM reasoning.

[RL with Learnable Textual Feedback: A Bilevel Approach](https://arxiv.org/abs/2605.24547) formalizes feedback as a bilevel problem: the critic should generate feedback that helps the actor improve.

### Statistical Pathology

Suppose a critic produces feedback \(c\). The usual objective may reward:

$$\operatorname{Correctness}(c)$$

But the policy needs:

$$\Delta J(c) =
J(\pi_{\theta'} \mid c) - J(\pi_\theta)
$$

where \(\theta'\) is the actor after conditioning on or learning from the feedback.

The two quantities can diverge. A correct critique is not necessarily a high-value training signal.

### Possible Method

Train a **counterfactual utility critic**:

1. Generate multiple critiques for the same failed solution.
2. Let the actor revise or update with each critique.
3. Estimate the improvement caused by each critique.
4. Train the critic to predict and generate high-\(\Delta J\) feedback.

A bilevel objective:

$$\max_\phi J(\theta^*(\phi))$$

where:

$$\theta^*(\phi) =
\arg\max_\theta
\mathbb{E}[
R(y_{\theta}(x, c_\phi))
]$$

Here the critic parameters \(\phi\) are judged by downstream actor improvement.

### Minimal Experiment

Use math/code tasks with:

- initial wrong solutions,
- multiple generated critiques,
- revised answers,
- and verifier rewards.

Compare:

- no critique,
- fixed critique model,
- critique-quality-trained model,
- actor-improvement-trained critic.

### Strong Experiment

Evaluate:

- feedback correctness,
- feedback usefulness,
- actor improvement per critique token,
- generalization to unseen tasks,
- robustness to noisy critiques,
- and whether the actor internalizes critique patterns without needing critique at inference.

### Kill Criteria

The project is weak if:

- the critic is only a larger model giving better answers,
- improvement comes from extra inference compute rather than learned feedback,
- or feedback usefulness does not transfer across actor checkpoints.

### Target claim if supported

> Training feedback for counterfactual policy improvement yields more sample-efficient reasoning RL than training feedback only for textual correctness.

---

## 62. Open Problem: Semi-Supervised Preference RL with Segment-Level Credit Assignment

### Problem

Preference-based RL is attractive because humans can compare trajectories more easily than write rewards.

But two failures are common:

1. Human labels are expensive.
2. Trajectory-level preferences are converted into per-step rewards, creating temporal credit-assignment errors.

The open problem:

> Can we learn from very few preference labels without inventing misleading per-step rewards?

### Closest 2026 Signals

[VOTP](https://openreview.net/forum?id=G8LVO5easu) uses video foundation-model embeddings and optimal transport to pseudo-label unlabeled trajectory comparisons.

[PAWS](https://openreview.net/forum?id=IPeIlnJzYa) updates policies directly with segment-level advantage functions, reducing the mismatch between preference supervision and policy optimization.

### Statistical Pathology

Preference labels are coarse:

$$\tau_i \succ \tau_j$$

but many methods infer:

$$\hat{r}(s_t,a_t)$$

for every timestep. This can assign credit to irrelevant or even harmful states.

Pseudo-labeling adds another risk. For binary labels, use a flip/noise model rather than additive noise:

$$\Pr(\tilde y\neq y\mid x,\tau_i,\tau_j)=\eta(x,\tau_i,\tau_j).$$

If $\eta$ depends systematically on visual style, trajectory length, or policy identity, the policy can optimize the pseudo-labeling artifact.

### Possible Method

Combine:

- VOTP-style semi-supervised pseudo-labeling,
- PAWS-style segment-level policy updates,
- uncertainty filtering,
- and pseudo-label auditing.

Pipeline:

1. Encode trajectory segments with a video/trajectory representation model.
2. Use optimal transport or nearest-neighbor alignment to propagate labels.
3. Keep only pseudo-labels above a calibrated confidence threshold.
4. Train a segment-level advantage model.
5. Update the policy using segment-level advantages, not per-step reward hallucinations.

### Minimal Experiment

Use simulated robotics tasks:

- MetaWorld,
- D4RL-style locomotion,
- simple manipulation.

Vary:

- 5, 10, 25, 50, 100 human labels,
- visual distractors,
- preference noise,
- segment length,
- and domain shift.

### Strong Experiment

Add:

- real human labels,
- real or high-fidelity robot videos,
- cluttered backgrounds,
- suboptimal demonstrations,
- and held-out camera shifts.

Report:

- policy return,
- preference prediction accuracy,
- pseudo-label calibration,
- segment advantage calibration,
- label efficiency,
- and performance under corrupted labels.

### Kill Criteria

The project is weak if:

- pseudo-labeling helps only under scripted ground-truth labels,
- performance comes from behavior cloning bias rather than preference learning,
- confidence thresholds need task-specific tuning,
- or segment-level updates do not improve credit assignment.

### Target claim if supported

> Semi-supervised pseudo-preferences plus segment-level policy optimization reduce label cost without worsening temporal credit assignment.

---

## 63. Open Problem: OPE under MNAR Rewards, Partial Observability, and Shift

### Problem

Off-policy evaluation asks:

> What would a new policy do if deployed, using only logged data from another policy?

This is already hard under ordinary support mismatch. It becomes much harder when rewards are missing not at random.

Examples:

- healthcare outcomes are recorded more often for severe patients,
- customer satisfaction appears only after complaints,
- bad outcomes may be censored,
- delayed rewards may be absent,
- and logged data may omit hidden state.

The open problem:

> Can we produce valid confidence intervals for off-policy value when reward missingness depends on the unobserved reward, hidden state, or future trajectory?

### Closest 2026 Signal

[Off-Policy Evaluation for Missingness-Aware Policies in MDPs with Rewards Missing Not at Random](https://arxiv.org/abs/2606.20206) studies OPE when rewards are MNAR. It uses reward-dependent propensity modeling, future states as shadow variables, bridge functions, and finite-sample bounds.

### Statistical Pathology

If reward observation \(M\) depends on reward \(R\):

$$P(M=1 | S,A,R) \neq P(M=1 | S,A)$$

then observed rewards are selection-biased even after conditioning on state and action.

Naively fitting rewards from observed data estimates:

$$\mathbb{E}[R | S,A,M=1]$$

not:

$$\mathbb{E}[R | S,A]$$

OPE then propagates biased rewards through the Bellman recursion.

### Possible Method

Extend MNAR OPE in three directions:

1. **Partial observability:** use histories or learned latent states as proxies for hidden confounders.
2. **Sensitivity analysis:** report value intervals under different missingness assumptions.
3. **Deployment shift:** allow target policies that change both action distribution and missingness patterns.

Instead of one value estimate, report:

$$[\hat{V}_{\min}, \hat{V}_{\max}]$$

under an interpretable missingness sensitivity parameter \(\Gamma\).

### Minimal Experiment

Create finite-horizon synthetic MDPs where:

- reward missingness depends on reward,
- missingness depends on hidden state,
- target policy changes the missingness distribution,
- and the true value is known.

Compare:

- naive FQE,
- importance sampling,
- doubly robust OPE,
- MNAR-aware OPE,
- MNAR-aware OPE with sensitivity intervals.

### Strong Experiment

Use healthcare-style data:

- sepsis treatment,
- ICU interventions,
- treatment adherence,
- or marketing/customer-retention logs.

Any healthcare study should be retrospective methodology research with appropriate ethics review, data governance, privacy controls, and clinical-domain collaboration. The chapter does not recommend deploying a learned treatment policy; identification failure must be reported as a result, not tuned away.

Report:

- interval coverage,
- sensitivity to missingness model misspecification,
- policy ranking stability,
- and failure cases where identification is impossible.

### Kill Criteria

The project is weak if:

- it relies on unverifiable assumptions without sensitivity analysis,
- intervals are always too wide to be useful,
- coverage fails under mild misspecification,
- or the method cannot handle target policies depending on missingness history.

### Target claim if supported

> MNAR-aware OPE with partial-observability proxies and sensitivity intervals gives better calibrated deployment-risk estimates than naive FQE or doubly robust OPE under realistic missing-reward mechanisms.

---

## 64. Open Problem: Self-Diagnosing World Models under Dynamics Shift

### Problem

Model-based RL can be sample efficient, but learned models are dangerous when they are confidently wrong.

A policy can exploit model errors:

$$\pi^*_{\hat{P}} \neq \pi^*_P$$

especially under dynamics shift.

The open problem:

> Can world models know when their rollouts are unsafe to trust?

### Closest 2026 Signal

[Dynamics Are Learned, Not Told](https://openreview.net/forum?id=XQLa5PVQ0D) learns smooth latent dynamics geometry for zero-shot adaptation under dynamics shifts. Its central signal is that robust adaptation can come from the structure of learned latent dynamics rather than from hand-specified physical parameters.

### Statistical Pathology

Under strong uniform one-step total-variation error and fixed-policy assumptions, simulation-lemma-style bounds grow with horizon (and discounted value error carries factors involving $1/(1-\gamma)$). Those assumptions usually fail under policy-induced shift: the planner can enter unsupported states where no small uniform $\epsilon$ is known. A model can therefore look good under logged one-step loss but fail under its own planned rollouts.

One-step loss answers:

> Did the model predict the next state under logged data?

Control needs:

> Will the model remain reliable under the policy's planned trajectory?

### Possible Method

Build a self-diagnosing world model with:

- latent dynamics smoothness,
- ensemble disagreement,
- value inconsistency checks,
- rollout truncation,
- and fallback policies.

At planning time:

$$\text{Trust}(\hat{\tau}) =
f(
\text{ensemble variance},
\text{latent distance},
\text{Bellman inconsistency},
\text{OOD score}
)
$$

If trust falls below a threshold:

- shorten the model rollout,
- switch to model-free policy,
- request real environment interaction,
- or use a conservative action.

### Minimal Experiment

Use MuJoCo-style dynamics-shift tasks:

- changed mass,
- friction shift,
- actuator weakness,
- broken joint,
- delayed action,
- sensor noise.

Compare:

- model-free baseline,
- standard model-based planning,
- ensemble uncertainty,
- latent-geometry adaptation,
- self-diagnosing rollout truncation.

### Strong Experiment

Evaluate:

- in-distribution return,
- shifted-dynamics return,
- calibration of model uncertainty,
- correlation between trust score and rollout error,
- policy safety under abrupt structural shift,
- and sample efficiency after a small amount of adaptation data.

### Kill Criteria

The project is weak if:

- uncertainty only detects obvious shifts,
- rollout truncation makes the method too conservative,
- trust scores do not correlate with policy loss,
- or the method improves model prediction but not control.

### Target claim if supported

> Self-diagnosing world models improve safe control under structural dynamics shift by detecting when planned rollouts leave the model's reliable region.

---

## 65. Open Problem: Vulnerability-Aware MARL and Agent Orchestration

### Problem

Large multi-agent systems fail in ways single-agent RL does not:

- one partner fails,
- a subset becomes adversarial,
- roles are badly assigned,
- communication breaks,
- agents over-specialize,
- or orchestration decisions create bottlenecks.

The open problem:

> How can MARL and LLM-agent orchestration optimize average performance while remaining robust to partner failure?

### Closest 2026 Signals

[Vulnerable Agent Identification](https://openreview.net/forum?id=Q1twBCjpUt) identifies subsets of agents whose failure causes severe system degradation in large-scale MARL.

[LEMON](https://arxiv.org/abs/2605.14483) trains LLM-based multi-agent orchestration with localized counterfactual reward signals. Its arXiv page marks it as submitted to NeurIPS 2026.

### Statistical Pathology

Average reward hides tail failure:

$$J_{\text{avg}}(\pi) = \mathbb{E}_{\omega}[R(\pi,\omega)]
$$

where \(\omega\) indexes partner behavior, failures, or environment configurations.

But deployment cares about:

$$J_{\text{robust}}(\pi)=\operatorname{CVaR}^{\text{lower}}_\alpha(R),$$

where lower-tail CVaR is the mean return in the worst $\alpha$ fraction of outcomes. State this convention explicitly because some papers define CVaR on losses instead.

or:

$$\min_{\omega \in \Omega_{\text{failure}}} R(\pi,\omega)
$$

An orchestration policy can look strong on average while depending on one fragile agent or role.

### Possible Method

Train a vulnerability-aware orchestrator:

1. Learn normal orchestration.
2. Identify vulnerable agents, roles, or edges.
3. Generate counterfactual failures:
   - remove one agent,
   - corrupt one role,
   - delay communication,
   - reduce capacity,
   - adversarially perturb one worker.
4. Optimize a mixed objective:

$$J(\pi)=\mathbb E[R]+\lambda\operatorname{CVaR}^{\text{lower}}_\alpha(R)-\eta\operatorname{Vulnerability}(\pi).$$

### Minimal Experiment

Use:

- Overcooked-style cooperative tasks,
- resource-allocation simulators,
- multi-agent coding/reasoning orchestration,
- or small LLM-agent debate/planning tasks.

Compare:

- average-reward orchestration,
- role-randomized training,
- adversarial partner training,
- VAI-style vulnerability diagnosis,
- counterfactual RL orchestration,
- vulnerability-aware orchestration.

### Strong Experiment

Test:

- held-out partner populations,
- partial-agent failure,
- adversarial partners,
- communication dropouts,
- role-swap perturbations,
- and scaling from few agents to many agents.

Report:

- average reward,
- worst-case reward,
- CVaR,
- failure recovery,
- vulnerability concentration,
- and orchestration cost.

### Kill Criteria

The project is weak if:

- robustness is just lower average reward with no tail benefit,
- adversarial training overfits to one failure type,
- vulnerability scores do not predict real degradation,
- or the method does not scale beyond small teams.

### Target claim if supported

> Vulnerability-aware orchestration improves tail performance under partner failure while preserving most average-case reward.

---

## 66. Open Problem: Scalable Critics and Reward Models

### Problem

Policy models scale, but critics and reward models are still brittle.

Failures include:

- value overestimation,
- attention collapse,
- poor calibration,
- reward overoptimization,
- poor out-of-distribution behavior,
- and reward errors exactly where the optimized policy places probability mass.

The open problem:

> How can critics and reward models scale with the same reliability expectations as policies?

### Closest 2026 Signals

[TQL](https://openreview.net/forum?id=lwHSE1xYHH) and its [arXiv version](https://arxiv.org/abs/2602.01439) identify attention-score collapse as a failure mode when scaling transformer Q-functions and propose attention-entropy control.

[How Neural Reward Models Learn Features for Policy Optimization](https://arxiv.org/abs/2605.24749) studies reward-model learning under the distribution induced by downstream policy optimization.

[Critical Batch Size for LLM Policy Optimization](https://openreview.net/forum?id=uK4kMpNx0W) points to optimizer/noise-scale questions in LLM policy optimization.

### Statistical Pathology

A critic can have small average error under the data distribution:

$$\mathbb{E}_{(s,a) \sim D}[(\hat{Q}(s,a)-Q(s,a))^2]
$$

but large error under the policy-improved distribution:

$$\mathbb{E}_{(s,a) \sim d_{\pi_{\text{new}}}}[(\hat{Q}(s,a)-Q(s,a))^2]
$$

Policy optimization moves toward high predicted value, which may be exactly where critic error is largest.

For reward models, KL-regularized policy optimization often weights actions by exponentiated reward:

$$\pi(a|x) \propto \pi_0(a|x)\exp(\hat{r}(x,a)/\beta)
$$

Small reward errors can become large policy distortions when \(\beta\) is small.

### Possible Method

Develop critics/reward models with:

- anti-collapse regularization,
- uncertainty-aware value targets,
- deployment-weighted calibration,
- adversarial policy-proposal tests,
- and sensitivity to policy temperature.

For reward models, train not only for prediction accuracy:

$$\min_\phi \mathbb{E}_{D}[\ell(\hat{r}_\phi, y)]
$$

but for deployment-weighted error:

$$\min_\phi
\mathbb{E}_{x,a \sim \tilde{d}_{\pi_\phi}}
\left[
w_\beta(x,a)
(\hat{r}_\phi(x,a)-r^*(x,a))^2
\right]
$$

where \(w_\beta\) emphasizes regions that policy optimization will visit.

### Minimal Experiment

For critics:

- offline RL benchmark,
- transformer Q-function,
- vary model size,
- measure attention entropy,
- calibration,
- and downstream policy return.

For reward models:

- train preference reward models,
- optimize policies at different KL temperatures,
- evaluate reward calibration under the optimized policy distribution.

### Strong Experiment

Report:

- average prediction error,
- high-reward-region error,
- policy-induced calibration error,
- downstream return,
- reward hacking rate,
- attention collapse diagnostics,
- and scaling curves.

### Kill Criteria

The project is weak if:

- the critic is better only in supervised value error but not policy return,
- anti-collapse regularization hurts small models badly,
- reward calibration does not hold after policy optimization,
- or the method only works with one benchmark family.

### Target claim if supported

> Scaling critics and reward models requires deployment-aware calibration, not only lower average prediction loss; anti-collapse and policy-weighted objectives improve downstream RL stability.

---

## 67. Open Problem: RL-Before-SFT and Mixed RL/SFT Schedules

### Problem

The standard LLM post-training pipeline is:

$$\text{Pretrain} \rightarrow \text{SFT} \rightarrow \text{RL}
$$

But this order may not be optimal. SFT can narrow the policy distribution. RL may preserve more general capabilities while improving reasoning. Mixing SFT and RL gradients may produce better capability-retention tradeoffs.

The open problem:

> When should RL happen before, after, or alongside SFT?

### Closest 2026 Signal

[RL Excursions during Pre-Training](https://arxiv.org/abs/2606.04272) studies applying RL, SFT, and SFT-then-RL to intermediate pretraining checkpoints. It reports that RL can be effective earlier than the standard recipe assumes and that RL can preserve general capabilities better than SFT in some settings.

### Statistical Pathology

SFT changes the **effective probability mass** of the policy:

$$\pi_{\text{SFT}}(y|x)
$$

may assign extremely low probability to trajectories that are useful for exploration. A softmax model may retain mathematical support while losing practical discoverability. RL can narrow the distribution too, so schedule comparisons must measure diversity rather than assume one phase preserves it.

RL before SFT may preserve broader exploration, but it can also optimize sparse rewards before the model has enough task structure.

### Possible Method

Study training schedules as a controlled optimization problem:

- RL-only from base checkpoint,
- SFT-only,
- SFT then RL,
- RL then SFT,
- alternating RL/SFT,
- parallel gradient averaging,
- curriculum based on checkpoint capability.

Track:

- task accuracy,
- general capability retention,
- output diversity,
- KL to base,
- reward hacking,
- and sample efficiency.

### Minimal Experiment

Use small to medium open models and tasks:

- math,
- code,
- instruction following,
- factual QA,
- general capabilities.

Apply schedules to multiple pretraining checkpoints or synthetic checkpoint proxies.

### Strong Experiment

Measure:

- in-domain reasoning,
- out-of-domain reasoning,
- general chat/instruction quality,
- safety refusal behavior,
- calibration,
- and diversity before and after each training phase.

### Kill Criteria

The project is weak if:

- schedule gains come only from more total compute,
- general capabilities are measured too narrowly,
- RL-before-SFT helps only one base model,
- or schedule selection requires hindsight from test performance.

### Target claim if supported

> Mixed RL/SFT schedules can improve reasoning while preserving broader capabilities, but only when compute, checkpoint selection, and retention metrics are controlled.

---

## 68. Research Triage

### Best Short-Runway Projects

| Project | Why it is tractable | Main risk |
|---------|--------------------|-----------|
| Compute-aware GRPO scheduler | Can run on math/code tasks with existing models and verifiers | Gains may vanish under strict budget matching |
| Semi-supervised preference RL + segment updates | Clear combination of VOTP and PAWS ideas | Pseudo-label confidence may be brittle |
| Long-horizon tool-use rewards | Benchmarks and verifiers exist | Dense rewards may become hackable |
| Textual feedback utility | Verifiable math/code tasks make counterfactual improvement measurable | Critic may simply provide answers |

### Harder but Higher-Upside Projects

| Project | Why it is important | Main risk |
|---------|--------------------|-----------|
| Judge-robust RL | Central bottleneck for non-verifiable alignment | Human evaluation and bias control are expensive |
| MNAR/POMDP OPE | High value for healthcare and deployment | Identification assumptions may be too strong |
| Scalable critics and reward models | Core bottleneck across RL/RLHF | Requires careful scaling experiments |
| Self-diagnosing world models | Safety-critical for model-based RL | Hard to prove trust scores are meaningful |
| Vulnerability-aware MARL | Relevant to agent swarms and LLM teams | Robustness may trade off too much average performance |

### If You Want a Tractable Starting Point

The most tractable starting point in this selected snapshot is:

> Compute-aware RLVR with replay, difficulty scheduling, and diversity control under a fixed token budget.

Why it is experimentally approachable:

- the evaluation can be done with verifiable math/code rewards,
- the baselines are clear,
- the compute metric is measurable,
- the statistical pathology is easy to explain,
- and the result can be useful even if it is "only" a scheduler.

### If You Want a Deeper Research Program

The highest-upside direction is:

> Trustworthy reward learning for non-verifiable tasks.

Why:

- RL for open-ended tasks depends on non-verifiable feedback,
- current reward models are structurally confounded,
- optimization amplifies reward-model mistakes,
- and a robust solution would matter across RLHF, agents, tutoring, writing, safety, and personalization.

---

## 69. Key References

### Venue and Availability Sources

Every item in this subsection is an **[Official venue page]** rather than a research result.

- [ICML 2026 Call for Papers](https://icml.cc/Conferences/2026/CallForPapers)
- [ICML 2026 OpenReview group](https://openreview.net/group?id=ICML.cc/2026/Conference)
- [NeurIPS 2026 Call for Papers](https://neurips.cc/Conferences/2026/CallForPapers)
- [NeurIPS Proceedings](https://papers.nips.cc/)

### ICML 2026 RL and Related Papers

Unless individually marked otherwise, each OpenReview record below is **[Accepted—ICML 2026]** in the 2026-07-12 snapshot. An arXiv-only link is labeled **[Preprint—not peer reviewed]** rather than inferred to be accepted.

- Dong et al., **TQL: Scaling Q-Functions with Transformers by Preventing Attention Collapse**, [OpenReview](https://openreview.net/forum?id=lwHSE1xYHH), [arXiv:2602.01439](https://arxiv.org/abs/2602.01439)
- Xu et al., **Dynamics Are Learned, Not Told: Semi-Supervised Discovery of Latent Dynamics Geometries For Zero-Shot Policy Adaptation**, [OpenReview](https://openreview.net/forum?id=XQLa5PVQ0D)
- **[Preprint—not peer reviewed]** Wei et al., **Off-Policy Evaluation for Missingness-Aware Policies in MDPs with Rewards Missing Not at Random**, [arXiv:2606.20206](https://arxiv.org/abs/2606.20206)
- Taranovic et al., **PAWS: Preference Learning with Advantage-Weighted Segments**, [OpenReview](https://openreview.net/forum?id=IPeIlnJzYa)
- Luu et al., **Video-Based Optimal Transport for Feedback-Efficient Offline Preference-Based Reinforcement Learning**, [OpenReview](https://openreview.net/forum?id=G8LVO5easu)
- Juneja et al., **Tournament Style RL: Stabilizing Policy Optimization on Non Verifiable Problems**, [OpenReview](https://openreview.net/forum?id=dvHfSKI965)
- Xu et al., **Alternating Reinforcement Learning for Rubric-Based Reward Modeling in Non-Verifiable LLM Post-Training**, [OpenReview](https://openreview.net/forum?id=3SDg8dtkS8)
- Zhang et al., **Advancing LLM Reasoning with Natural Language and Numerical Feedback**, [OpenReview](https://openreview.net/forum?id=gz7hVnrRWq)
- ICML 2026 OpenReview record, **On Effectiveness and Efficiency of Agentic Tool-calling and RL Training**, [OpenReview](https://openreview.net/forum?id=3oMO1ZQNwT)
- Yan et al., **GLARE: Scalable Neuro-Symbolic Reward Shaping for LLM Agents via Group-Level Automata**, [OpenReview](https://openreview.net/forum?id=3a8fm24EQd)
- Hahm et al., **Alignment Tampering: How Reinforcement Learning from Human Feedback Is Exploited to Optimize Misaligned Biases**, [OpenReview](https://openreview.net/forum?id=qNsrhcCe4y)
- Qiu et al., **Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning**, [OpenReview](https://openreview.net/forum?id=i0P4ew9GpS), [arXiv:2509.24372](https://arxiv.org/abs/2509.24372)
- ICML 2026 OpenReview record, **Are Tools Always Beneficial? Learning to Invoke Tools Adaptively for Dual-Mode Multimodal LLM Reasoning**, [OpenReview](https://openreview.net/forum?id=66H4jMUzft)
- Zhou et al., **The Easy, the Hard, and the Learnable: Confidence and Difficulty-Adaptive Policy Optimization for LLM Reasoning**, [OpenReview](https://openreview.net/forum?id=dnpLavxTXv)
- Li et al., **SetPO: Set-Level Policy Optimization for Diversity-Preserving LLM Reasoning**, [OpenReview](https://openreview.net/forum?id=tYKGzVE1g7)
- Li et al., **Vulnerable Agent Identification in Large-Scale Multi-Agent Reinforcement Learning**, [OpenReview](https://openreview.net/forum?id=Q1twBCjpUt)
- ICML 2026 OpenReview record, **Revisiting Regularized Policy Optimization for Stable and Efficient Reinforcement Learning in Two-Player Games**, [OpenReview](https://openreview.net/forum?id=sSQdICPJv1)
- **[Workshop]** ICML 2026 workshop OpenReview record, **Critical Batch Size for LLM Policy Optimization**, [OpenReview](https://openreview.net/forum?id=uK4kMpNx0W)

### Public preprints and recent trend papers

Every item below is **[Preprint—not peer reviewed]** in this snapshot. An author's statement that a paper was submitted to NeurIPS 2026 is not evidence of acceptance and is not a quality label.

- Kulkarni et al., **TIER: Trajectory-Invariant Execution Rewards for Multi-Step Tool Composition**, [arXiv:2605.16790](https://arxiv.org/abs/2605.16790)
- Chen et al., **LEMON: Learning Executable Multi-Agent Orchestration via Counterfactual Reinforcement Learning**, [arXiv:2605.14483](https://arxiv.org/abs/2605.14483)
- Zhou et al., **GEOALIGN: Geometric Rollout Curation for Robust LLM Reinforcement Learning**, [arXiv:2606.26917](https://arxiv.org/abs/2606.26917)
- Singh et al., **RL with Learnable Textual Feedback: A Bilevel Approach**, [arXiv:2605.24547](https://arxiv.org/abs/2605.24547)
- Yoo et al., **Rollout-Level Advantage-Prioritized Experience Replay for GRPO**, [arXiv:2606.04560](https://arxiv.org/abs/2606.04560)
- Li et al., **When Right Meets Wrong: Bilateral Context Conditioning with Reward-Confidence Correction for GRPO**, [arXiv:2603.13134](https://arxiv.org/abs/2603.13134)
- Bansal et al., **RL Excursions during Pre-Training: Re-examining Policy Optimization for LLM training**, [arXiv:2606.04272](https://arxiv.org/abs/2606.04272)
- Higuchi et al., **How Neural Reward Models Learn Features for Policy Optimization: A Single-Index Analysis**, [arXiv:2605.24749](https://arxiv.org/abs/2605.24749)
- Lu et al., **WEBSERV: A Full-Stack and RL-Ready Web Environment for Training Web Agents at Scale**, [arXiv:2510.16252](https://arxiv.org/abs/2510.16252)

---

## Seminar and research-design exercises

1. Pick one accepted paper and one preprint. Write separate summaries of what each source directly demonstrates and what remains unreviewed or inferred.
2. For one project, produce a one-page novelty matrix: closest method, shared mechanism, missing stress test, and genuinely new claim.
3. Replace a proposed benchmark improvement with a falsifiable estimator claim and specify the confidence interval and experimental unit.
4. Conduct a “red-team review” of one target claim: construct the cheapest baseline, confounder, or distribution shift that could make the claimed mechanism disappear.

---

*Next: Use this chapter as a research-project index. Pick one problem, write the smallest controlled failure case, then build the method around fixing that failure rather than chasing a benchmark number.*
