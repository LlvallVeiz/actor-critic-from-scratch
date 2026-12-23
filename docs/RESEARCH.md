# Research notes

## Sources

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An
  Introduction* (2nd ed.). MIT Press. — Policy gradient methods (Ch. 13),
  actor-critic methods (§13.5), the windy gridworld (Example 6.5), and
  dynamic programming / value iteration (Ch. 4) used here as ground truth.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms
  for connectionist reinforcement learning. *Machine Learning*, 8, 229–256.
  — REINFORCE: the Monte Carlo policy-gradient baseline implemented in
  `src/reinforce.ts`.
- Mnih, V., et al. (2016). Asynchronous methods for deep reinforcement
  learning. *Proceedings of ICML 2016*. — A3C/A2C: an actor trained with an
  advantage estimate from a learned value critic, plus an entropy bonus to
  discourage premature convergence. This repo implements the synchronous
  (A2C) form with tabular features instead of a neural network.
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016).
  High-dimensional continuous control using generalized advantage
  estimation. *Proceedings of ICLR 2016*. arXiv:1506.02438. — GAE(λ),
  implemented in `src/gae.ts`.

## Key ideas, mapped to code

- **Policy gradient theorem** (Sutton & Barto §13.2): the gradient of the
  expected return is an expectation of `∇ log π(a|s)` weighted by a return
  or advantage term. `src/policy.ts` provides the exact softmax gradient
  `∇ log π(a|s) = one-hot(a) − π(·|s)`, verified by finite differences.
- **Baseline / advantage**: subtracting a state-dependent baseline `V(s)`
  from the return leaves the expected gradient unchanged but reduces its
  variance. The critic in `src/actor-critic.ts` learns `V(s)` by regressing
  onto λ-returns.
- **GAE(λ)** interpolates between the one-step TD error (λ=0, low variance,
  biased by critic error) and the Monte Carlo advantage (λ=1, unbiased,
  high variance): `A_t = Σ_l (γλ)^l δ_{t+l}`.
- **Entropy bonus** (Mnih et al., 2016): adding `β·H(π(·|s))` to the
  objective keeps the policy from collapsing before it has explored. The
  exact gradient `∂H/∂z_i = −π_i (log π_i + H)` is in `src/policy.ts`.
- **Exact evaluation**: because the gridworld model is known and small,
  value iteration (`src/value-iteration.ts`) gives the true optimum `V*`,
  and iterative policy evaluation grades the learned greedy policy exactly —
  no sampling noise in the headline numbers.

## What the comparison does and does not show

On this small tabular gridworld both A2C and REINFORCE reach a near-optimal
greedy policy; the critic's advantage is modest (slightly higher final
return, lower final policy entropy, and a usable value estimate), and
episodes-to-threshold is essentially tied across seeds. That is expected:
with one-hot features and short episodes, Monte Carlo returns are already
low-variance. The critic matters more as horizons lengthen and states are
represented by function approximation — see `docs/DESIGN.md`.
