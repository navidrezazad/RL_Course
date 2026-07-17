# Part III — Function Approximation

## Learning objectives

By the end of this chapter, you should be able to:

- explain why generalization is necessary once a value table is too large;
- derive semi-gradient Monte Carlo and TD updates for linear value functions;
- interpret linear TD as solving a projected Bellman fixed-point equation;
- explain the deadly triad as a risk pattern rather than a complete safety theorem;
- derive the DQN and Double-DQN targets;
- distinguish changes to representation, targets, replay sampling, exploration, and return modeling.

### Standing assumptions

The first half considers prediction under a fixed policy. The DQN half considers discrete-action control with a neural action-value function. Whenever convergence is claimed, the relevant assumptions are stated explicitly.

---

## 7. Value Function Approximation

### Intuition first: replace memorization with generalization

A table assigns an unrelated parameter to every state. That is ideal when the state space is small, but impossible when states are continuous, combinatorial, or represented by images.

Function approximation replaces the table with

$$
\hat v(s;w),
$$

where one parameter vector $w\in\mathbb R^d$ determines values for many states. Updating one state can therefore change predictions at similar states.

This is the benefit and the danger:

- **benefit:** data from one state informs others;
- **danger:** an erroneous update can damage many states at once.

### Approximation objective

For a fixed policy $\pi$, suppose states are weighted by distribution $\mu$. A natural squared-value objective is

$$
\overline{\operatorname{VE}}(w)
=
\sum_s\mu(s)
\left[v_\pi(s)-\hat v(s;w)\right]^2.
$$

In vector notation, with diagonal matrix $D_\mu$,

$$
\overline{\operatorname{VE}}(w)
=
\|v_\pi-\hat v_w\|_{D_\mu}^2.
$$

The weighting distribution matters. An approximation can be accurate on frequently visited states and poor elsewhere.

### Generic stochastic-gradient update

If $U_t$ is a target for $v_\pi(S_t)$, the squared sample loss is

$$
\ell_t(w)
=
\frac12\left[U_t-\hat v(S_t;w)\right]^2.
$$

When the target is treated as fixed with respect to $w$,

$$
w_{t+1}
=
w_t
+
\alpha
\left[U_t-\hat v(S_t;w_t)\right]
\nabla_w\hat v(S_t;w_t).
$$

Different targets produce different algorithms.

### Monte Carlo target

With

$$
U_t=G_t,
$$

the target does not depend on the current parameters. The update is an ordinary stochastic gradient of squared return-prediction error:

$$
w_{t+1}
=
w_t
+
\alpha
\left[G_t-\hat v(S_t;w_t)\right]
\nabla_w\hat v(S_t;w_t).
$$

The sampled return is noisy but does not contain a learned bootstrap estimate.

### TD target and the semi-gradient

TD uses

$$
U_t
=
R_{t+1}
+
\gamma(1-d_{t+1})\hat v(S_{t+1};w_t).
$$

The target depends on $w_t$. Semi-gradient TD intentionally ignores the derivative through the target:

$$
\boxed{
w_{t+1}
=
w_t
+
\alpha\delta_t
\nabla_w\hat v(S_t;w_t),
}
$$

where

$$
\delta_t
=
R_{t+1}
+
\gamma(1-d_{t+1})\hat v(S_{t+1};w_t)
-
\hat v(S_t;w_t).
$$

It is called a **semi-gradient** because it differentiates only the prediction being corrected, not the bootstrap target.

> [!NOTE]
> Differentiating the squared TD error through both sides produces a residual-gradient method. That method optimizes a different objective and often has different variance and conditioning. The familiar TD update is not an accidental incomplete derivative.

### Linear function approximation

Let

$$
\hat v(s;w)=w^\top x(s),
$$

where $x(s)\in\mathbb R^d$ is a feature vector. Then

$$
\nabla_w\hat v(s;w)=x(s),
$$

and TD(0) becomes

$$
\boxed{
w_{t+1}=w_t+\alpha\delta_t x(S_t).
}
$$

Linear approximation is important because it separates representation from optimization. The features determine what can be represented; TD determines how the representable values are fitted.

### Feature design

Common choices include:

- **one-hot features:** recover the tabular case;
- **polynomial features:** simple global approximation, but poorly conditioned at high degree;
- **Fourier features:** useful for smooth periodic or bounded domains;
- **radial basis functions:** localized smooth responses;
- **tile coding:** sparse binary features from overlapping discretizations;
- **learned neural features:** flexible but harder to analyze.

For radial basis functions,

$$
x_i(s)
=
\exp\left(-\frac{\|s-c_i\|^2}{2\sigma_i^2}\right).
$$

For tile coding, a state activates one feature per tiling. Nearby states share some, but not all, active features. This gives local generalization with sparse updates.

### The projection view

Let $X\in\mathbb R^{|\mathcal S|\times d}$ contain one feature row per state. The representable value functions form the column space

$$
\mathcal V_X=\{Xw:w\in\mathbb R^d\}.
$$

A Bellman backup $T^\pi(Xw)$ need not lie in this space. Linear TD therefore combines two operations:

1. apply the Bellman operator;
2. project back into the feature space.

Let $D_\pi$ be the diagonal stationary-state distribution under the on-policy Markov chain, and let $\Pi_{D_\pi}$ be weighted least-squares projection onto $\mathcal V_X$. Under standard on-policy assumptions, linear TD converges to $w_{\mathrm{TD}}$ satisfying

$$
\boxed{
Xw_{\mathrm{TD}}
=
\Pi_{D_\pi}T^\pi(Xw_{\mathrm{TD}}).
}
$$

This is the **projected Bellman equation**.

### What the projected fixed point means

The TD solution is generally not

$$
\arg\min_w\|v_\pi-Xw\|_{D_\pi}^2,
$$

and it is generally not the minimizer of the unprojected Bellman residual

$$
\|Xw-T^\pi(Xw)\|_{D_\pi}^2.
$$

Instead, it is the representable value whose Bellman backup projects back to itself.

A classical bound is

$$
\|Xw_{\mathrm{TD}}-v_\pi\|_{D_\pi}
\leq
\frac{1}{\sqrt{1-\gamma^2}}
\|\Pi_{D_\pi}v_\pi-v_\pi\|_{D_\pi},
$$

under the assumptions of the linear on-policy analysis. The right-hand side is the unavoidable approximation error induced by the features, amplified by a discount-dependent factor.

### Linear TD convergence conditions

A standard convergence statement assumes:

- a fixed policy inducing an ergodic Markov chain;
- bounded rewards and features;
- full column rank of $X$ on the relevant state distribution;
- on-policy sampling;
- per-visit Robbins-Monro step sizes.

Then

$$
w_t\xrightarrow{\mathrm{a.s.}}w_{\mathrm{TD}}.
$$

Changing to off-policy sampling changes the weighting distribution and can destroy stability.

### The deadly triad

Three ingredients interact dangerously:

1. **function approximation:** updates generalize across states;
2. **bootstrapping:** targets contain current estimates;
3. **off-policy learning:** the data distribution differs from the target-policy distribution.

The triple combination can cause divergence even in simple linear problems.

```mermaid
flowchart TD
    F[Function approximation] --> R[Instability risk]
    B[Bootstrapping] --> R
    O[Off-policy data] --> R
    R --> D[Divergence or severe oscillation can occur]
```

The deadly triad is a warning pattern, not a necessary-and-sufficient theorem.

- Some algorithms remain stable with all three ingredients, such as gradient-TD methods under their assumptions.
- Nonlinear bootstrapping can be unstable even on-policy.
- Removing one ingredient often helps but does not guarantee success in every implementation.

### Why off-policy semi-gradient TD can diverge

The mean linear TD update has the form

$$
\mathbb E[\Delta w]
=
\alpha(b-Aw).
$$

On-policy, the matrix $A$ has properties that yield a stable fixed point. Off-policy weighting can make the effective dynamics non-contractive; an update intended to reduce local error can increase the global parameter norm.

Baird's counterexample provides a small seven-state MDP where off-policy linear semi-gradient TD diverges despite bounded features and rewards.

### Mitigation families

- use on-policy data;
- remove bootstrapping with Monte Carlo targets;
- constrain or regularize policy shift;
- use gradient-TD algorithms such as GTD2 or TDC;
- use emphatic weighting to correct state-distribution mismatch;
- use target networks, replay controls, double estimators, and conservative objectives in deep control.

These methods address different mechanisms; they are not interchangeable.

### Neural value functions

A neural network replaces hand-designed features with a learned representation:

$$
\hat v(s;\theta)=f_\theta(s).
$$

Advantages:

- high representational capacity;
- automatic feature learning;
- compatibility with images and other high-dimensional observations.

New difficulties:

- the target moves as the network changes;
- sequential samples are correlated;
- one update changes predictions at many states;
- optimization is nonconvex;
- shared representations can couple actor and critic errors.

DQN was successful because it combined Q-learning with stabilizers aimed directly at these problems.

---

## 8. Deep Q-Networks and Extensions

### Intuition first: DQN is Q-learning with a stabilization system

DQN approximates action values with a neural network:

$$
Q(s,a;\theta)\approx q_*(s,a).
$$

The control principle is still Q-learning. The breakthrough was a training architecture that made neural bootstrapping usable on high-dimensional observations.

### DQN target and loss

For transition $(s,a,r,s',d)$, define

$$
y
=
r+\gamma(1-d)\max_{a'}Q(s',a';\theta^-),
$$

where $\theta^-$ are target-network parameters.

The regression loss is

$$
\boxed{
L(\theta)
=
\frac12
\mathbb E_{(s,a,r,s',d)\sim\mathcal D}
\left[
y-Q(s,a;\theta)
\right]^2.
}
$$

Treating $y$ as a stop-gradient,

$$
\nabla_\theta L
=
-\mathbb E
\left[
\delta\nabla_\theta Q(s,a;\theta)
\right],
$$

where

$$
\delta=y-Q(s,a;\theta).
$$

Gradient descent therefore gives the semi-gradient update

$$
\theta\leftarrow\theta+\alpha\delta\nabla_\theta Q(s,a;\theta).
$$

### Experience replay

A replay buffer stores transitions and samples minibatches approximately uniformly:

$$
(s,a,r,s',d)\sim\mathcal D.
$$

Replay helps by:

- reducing short-range temporal correlation;
- reusing expensive experience;
- mixing data from multiple recent policies.

It also introduces a new issue: the buffer is off-policy and potentially stale. Shuffling does not turn the underlying data into truly independent observations.

### Target networks

The target network $Q(\cdot,\cdot;\theta^-)$ changes more slowly than the online network.

A hard update is

$$
\theta^-\leftarrow\theta
\quad\text{every }C\text{ learner steps}.
$$

A soft update is

$$
\theta^-
\leftarrow
\tau\theta+(1-\tau)\theta^-.
$$

The target network reduces rapid feedback between a prediction and the label generated from that same prediction. It trades a moving target for a stale target.

```mermaid
flowchart LR
    E[Environment transition] --> B[Replay buffer]
    B --> O[Online network $Q_\theta$]
    B --> T[Target network $Q_{\theta^-}$]
    T --> Y[TD target]
    O --> P[Current prediction]
    Y --> L[Squared TD loss]
    P --> L
    L --> O
    O -. periodic or soft copy .-> T
```

### Why the max causes overestimation

Suppose each action-value estimate is

$$
\hat Q_a=Q_a+\varepsilon_a,
$$

with zero-mean noise. The action selected by $\arg\max_a\hat Q_a$ is more likely to have a positive error. Reusing the same noisy estimates to evaluate the selected action creates selection bias:

$$
\mathbb E\left[\max_a\hat Q_a\right]
\geq
\max_a Q_a.
$$

The problem is not that every Q estimate is biased upward. It is that maximizing preferentially selects positive noise.

### Double DQN

Double DQN decouples selection and evaluation:

$$
a^*
=
\arg\max_{a'}Q(s',a';\theta),
$$

$$
\boxed{
y_{\mathrm{DDQN}}
=
r+\gamma(1-d)Q(s',a^*;\theta^-).
}
$$

- the online network selects the action;
- the target network evaluates that action.

The networks are correlated, so the bias is reduced rather than mathematically eliminated.

### Dueling architecture

Dueling networks decompose

$$
Q(s,a)
=
V(s)+A(s,a)-\frac{1}{|\mathcal A|}\sum_{a'}A(s,a').
$$

The subtraction resolves the non-identifiability

$$
V(s)+c,
\qquad
A(s,a)-c,
$$

which would otherwise produce the same Q-values.

The architecture helps when many actions have similar effects and a strong state-value representation can be learned independently of action-specific differences.

### Prioritized replay

Prioritized experience replay samples transitions according to a priority such as

$$
p_i=|\delta_i|+\varepsilon.
$$

The sampling probability is

$$
P(i)
=
\frac{p_i^\alpha}{\sum_jp_j^\alpha}.
$$

Because this changes the training distribution, use importance weights

$$
w_i
=
\left(\frac{1}{N P(i)}\right)^\beta,
$$

often normalized within a minibatch.

Interpretation:

- $\alpha=0$ gives uniform replay;
- larger $\alpha$ concentrates updates on high-error samples;
- $\beta\to1$ increases correction for the sampling bias.

High TD error can indicate useful surprise, but also reward noise, outliers, or a broken target. Prioritization is therefore a data-allocation heuristic, not a proof that every selected sample is informative.

### Multi-step targets

An $n$-step DQN target is

$$
y_t^{(n)}
=
\sum_{k=0}^{n-1}\gamma^kR_{t+k+1}
+
\gamma^n(1-d_{t+n})
\max_aQ(S_{t+n},a;\theta^-).
$$

Longer targets propagate rewards faster and reduce reliance on the bootstrap, while increasing variance and sensitivity to off-policy trajectory mismatch.

### Distributional RL

Instead of predicting only

$$
Q(s,a)=\mathbb E[G_t\mid s,a],
$$

distributional RL predicts a return distribution $Z(s,a)$.

For a fixed policy,

$$
Z^\pi(s,a)
\stackrel{D}{=}
R_{t+1}
+
\gamma(1-d_{t+1})Z^\pi(S_{t+1},A_{t+1}),
$$

where $A_{t+1}\sim\pi(\cdot\mid S_{t+1})$.

C51 represents the distribution using fixed atoms $z_1,\ldots,z_N$:

$$
Z(s,a)
\approx
\sum_{i=1}^Np_i(s,a)\delta_{z_i}.
$$

The shifted target distribution is projected back onto the fixed support, and the network is trained with cross-entropy.

The distributional Bellman operator has elegant contraction properties for policy evaluation under suitable probability metrics. Control with greedy action selection is more delicate and should not inherit those guarantees automatically.

### Noisy networks

Noisy networks replace or supplement action-space dithering with parameter noise. A linear layer can be written

$$
y
=
(W+\Sigma_W\odot\varepsilon_W)x
+
(b+\sigma_b\odot\varepsilon_b).
$$

Because one parameter sample affects many consecutive actions, exploration can be temporally coherent rather than independent random action noise.

### Rainbow

Rainbow combines six components:

1. Double DQN;
2. dueling architecture;
3. prioritized replay;
4. multi-step returns;
5. distributional value learning;
6. noisy-network exploration.

The components intervene at different points:

| Component | Primary intervention |
|---|---|
| Double DQN | Target selection bias |
| Dueling | Representation |
| Prioritized replay | Data sampling |
| Multi-step returns | Backup depth |
| Distributional RL | Prediction target |
| Noisy networks | Exploration |

The original ablations showed environment-dependent contributions. Rainbow is best taught as a systems composition, not as a theorem that every component helps every task.

### DQN implementation checklist

A credible DQN implementation should log or test:

- terminal versus truncation masks;
- replay-buffer warm-up and age distribution;
- target-network update schedule;
- exploration schedule;
- reward clipping or scaling;
- TD-error and Q-value distributions;
- evaluation with exploration disabled;
- several independent seeds.

A high training return does not reveal whether the network is calibrated, whether the replay distribution is stale, or whether one seed was unusually lucky.

---

## Common misconceptions

### “A neural network simply makes tabular Q-learning generalize”

It also couples estimates, creates nonstationary regression targets, and turns exact asynchronous stochastic approximation into nonlinear optimization.

### “Replay makes data i.i.d.”

Replay randomizes minibatch order and reduces local correlation. It does not remove dependence created by shared trajectories, policies, environments, or replay-buffer selection.

### “Target networks remove the deadly triad”

They slow one feedback loop. DQN still combines function approximation, bootstrapping, and off-policy replay.

### “Double DQN guarantees underestimation-free values”

It reduces max-selection bias but can still overestimate or underestimate because the two networks are correlated and both are imperfect.

---

## Chapter summary

Function approximation changes the problem from estimating independent table entries to finding a self-consistent approximation inside a restricted function class.

The key equations are:

$$
\hat v(s;w)=w^\top x(s),
$$

$$
w_{t+1}=w_t+\alpha\delta_t x(S_t),
$$

$$
Xw_{\mathrm{TD}}=\Pi_{D_\pi}T^\pi(Xw_{\mathrm{TD}}),
$$

and

$$
y_{\mathrm{DQN}}
=
r+\gamma(1-d)\max_{a'}Q(s',a';\theta^-).
$$

The practical lesson is equally important: deep value learning is not one loss function. It is a coupled data, target, exploration, and optimization system.

---

## Knowledge check and exercises

### Conceptual

1. Why does one parameter update affect many states under function approximation?
2. Explain the difference between the best least-squares approximation of $v_\pi$ and the projected Bellman fixed point.
3. Give an instability involving nonlinear approximation and bootstrapping that is not fully summarized by the deadly triad slogan.
4. Why can high TD error be a bad replay priority?
5. Separate the roles of replay and target networks in DQN.

### Derivations

6. Derive the linear semi-gradient TD update.
7. Write the normal equations for weighted least-squares projection onto $\operatorname{col}(X)$.
8. Derive the Double-DQN target and label the selection and evaluation networks.
9. Show why the dueling decomposition is non-identifiable without a centering constraint.
10. Derive normalized importance weights for prioritized replay.

### Implementation

11. Compare linear Monte Carlo and linear TD on the same feature set. Report approximation error under the visitation distribution and under a uniform state distribution.
12. Reproduce a small off-policy divergence example or a simplified Baird-style construction.
13. Train DQN with four configurations: neither stabilizer, replay only, target network only, and both. Report failure modes rather than only final scores.
14. Add Double DQN and inspect overestimation by comparing predicted Q-values with empirical returns.
15. Run a replay-age ablation and report how stale data affects learning.

### Primary readings

- Sutton and Barto, *Reinforcement Learning: An Introduction*, Chapters 9–11.
- John Tsitsiklis and Benjamin Van Roy, “An Analysis of Temporal-Difference Learning with Function Approximation” (1997).
- Volodymyr Mnih et al., “Human-level control through deep reinforcement learning” (2015).
- Hado van Hasselt, Arthur Guez, and David Silver, “Deep Reinforcement Learning with Double Q-learning” (2016).
- Matteo Hessel et al., “Rainbow: Combining Improvements in Deep Reinforcement Learning” (2018).
