# Design

## Layout

| File | Role |
| --- | --- |
| `src/rng.ts` | Seeded mulberry32 RNG; every run is reproducible. |
| `src/gridworld.ts` | Stochastic gridworld with optional wind; exact transition distribution + sampler. |
| `src/policy.ts` | Softmax, entropy, and their exact gradients. |
| `src/gae.ts` | TD errors, GAE(λ), discounted returns. Pure functions. |
| `src/value-iteration.ts` | Exact optimum `V*` and exact policy evaluation (ground truth). |
| `src/actor-critic.ts` | Shared synchronous policy-gradient loop + A2C (GAE + critic). |
| `src/reinforce.ts` | REINFORCE baseline on the same loop (Monte Carlo, no critic). |
| `src/stats.ts` | Mean/std, moving average, ASCII learning curve. |
| `src/index.ts` | Public exports. |
| `examples/demo.ts` | Single-seed training run graded against the optimum. |
| `examples/multi-seed.ts` | 10-seed A2C vs REINFORCE comparison. |

## Decisions

- **Tabular (one-hot) features.** Actor logits `θ[s][a]` and critic `w[s]`
  make every gradient exact and finite-difference checkable. The update
  equations are identical to the neural-network version; only the
  parameterization differs. This keeps the focus on the algorithm, not on
  representation learning.
- **Synchronous batches (A2C, not A3C).** Each update collects
  `batchEpisodes` episodes under the current policy, then takes one Adam
  step. No threads, no stale gradients, fully deterministic given a seed.
- **One shared loop for A2C and REINFORCE.** `trainPolicyGradient` takes an
  `advantagesFor` callback; the only difference between the two algorithms
  is how advantages (and optional critic targets) are computed. Same budget,
  seed, optimizer, and entropy bonus — the comparison isolates the critic.
- **Advantage normalization** across each batch keeps the actor step size
  independent of reward scale (standard A2C/PPO practice).
- **Truncation bootstrapping.** Episodes cut off at `maxSteps` bootstrap
  from `V(lastNext)` in GAE instead of being treated as terminal.
- **Exact grading.** Headline numbers come from iterative policy
  evaluation of the greedy policy under the known model, not from sampled
  rollouts, so they carry no evaluation noise.
- **No dependencies.** TypeScript runs directly on Node ≥ 22.6 type
  stripping (developed on Node 24); tests use the built-in `node:test`.

## Limitations

- One-hot features do not generalize across states; a neural actor/critic
  would be needed for large or continuous state spaces.
- The environment is small and episodes are short, so REINFORCE is a strong
  baseline here and the critic's sample-efficiency edge is small. Longer
  horizons and sparser rewards would separate them more.
- Hyperparameters (learning rates, entropy coefficient, λ) are fixed
  defaults chosen to train reliably on the default gridworld, not tuned by
  search.
- On-policy updates only; no replay, no importance weighting, no trust
  region (that is what PPO/TRPO add on top of this foundation).
