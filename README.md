# Actor-Critic from Scratch

An Actor-Critic (A2C-style) reinforcement learning agent implemented from
first principles in TypeScript — softmax policy, learned value critic,
Generalized Advantage Estimation (GAE), and an entropy bonus — trained on a
stochastic gridworld and graded against the **exact** optimum computed by
value iteration. A REINFORCE baseline (Monte Carlo, no critic) runs on the
identical training loop so the comparison isolates what the critic buys.
No ML libraries, no npm dependencies; every gradient is derived by hand and
checked against finite differences in the tests.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Results (real run, seed 42)

```text
$ node examples/demo.ts
Environment: 4x4 gridworld, slip=0.1, step=-0.01, goal=+1, gamma=0.99
Exact optimum (value iteration, 30 sweeps): V*(start) = 0.8910

Actor-Critic (A2C, GAE lambda=0.95) (4000 episodes, seed 42)
  learning curve (batch mean return):  ▄▆▆▇▇▇███████████████████████████████████
  first batch mean return >= 0.8: update 15 (256 episodes)
  final 20 batches: mean return 0.9433 (std 0.0023), mean length 6.67, entropy 0.2943
  greedy policy exact value: 0.8910 (100.0% of optimum)
    ↓ ↓ ↓ ↓
    ↓ → ↓ ↓
    → → → ↓
    → → → ★
  critic V(start) = 0.8942 (exact V* = 0.8910)

REINFORCE (Monte Carlo, mean baseline, no critic) (4000 episodes, seed 42)
  learning curve (batch mean return):  ▅▅▆▇▇▇▇██████████████████████████████████
  first batch mean return >= 0.8: update 10 (176 episodes)
  final 20 batches: mean return 0.9414 (std 0.0033), mean length 6.86, entropy 0.5322
  greedy policy exact value: 0.8906 (99.9% of optimum)
    → ↓ ↓ ↓
    → ↓ ↓ ↓
    → → → ↓
    → → → ★

Summary: A2C greedy 0.8910 vs REINFORCE greedy 0.8906 vs optimum 0.8910
```

Greedy-policy values are exact (iterative policy evaluation under the known
model), not sampled estimates. Across 10 seeds (`node examples/multi-seed.ts`):

```text
Exact optimum V*(start) = 0.8910 (10 seeds, 4000 episodes each)
Actor-Critic (A2C + GAE): greedy value 0.8906 ± 0.0001 (min 0.8905), final mean return 0.9427, episodes to batch return >= 0.8: 272 on average
REINFORCE (no critic)   : greedy value 0.8907 ± 0.0002 (min 0.8906), final mean return 0.9415, episodes to batch return >= 0.8: 278 on average
```

Honest read: on this small tabular gridworld with short episodes, REINFORCE
is already a strong baseline and the critic's edge is modest — slightly
higher final return, a sharper final policy, and an accurate value estimate
(`V(start) = 0.8942` vs exact `0.8910`). The critic matters more as horizons
lengthen and function approximation enters; see `docs/RESEARCH.md`.

## Theory

- **Policy gradient theorem** — `∇J(θ) = E[ ∇ log π(a|s) · A(s,a) ]`. For a
  softmax policy, `∇ log π(a|s) = one-hot(a) − π(·|s)` exactly
  (`src/policy.ts`, finite-difference tested).
- **Advantage** — `A(s,a) = Q(s,a) − V(s)`. Subtracting the critic's `V(s)`
  baseline leaves the expected gradient unchanged and cuts variance.
- **GAE(λ)** (Schulman et al., 2016) — `A_t = Σ_l (γλ)^l δ_{t+l}` with TD
  errors `δ_t = r_t + γV(s_{t+1}) − V(s_t)`, interpolating between one-step
  TD (λ=0) and Monte Carlo (λ=1). Here λ=0.95 (`src/gae.ts`).
- **Entropy bonus** (Mnih et al., 2016) — maximize `J + β·H(π(·|s))` with
  β=0.01 to delay premature convergence; exact gradient
  `∂H/∂z_i = −π_i (log π_i + H)`.
- **Critic** — `w[s]` regresses onto λ-returns `A_t + V(s_t)` by MSE.
- **Ground truth** — value iteration on the known model gives `V*`; exact
  policy evaluation grades the learned greedy policy (`src/value-iteration.ts`).

The environment is a 4×4 gridworld: start top-left, goal bottom-right (+1),
−0.01 per step, 10% action slip, γ=0.99. An optional per-column wind (after
Sutton & Barto's windy gridworld) is supported in the config. Actor and
critic use one-hot state features, so all gradients are exact; the update
equations are the same ones used with neural networks.

## Run

Requires Node ≥ 22.6 (native TypeScript type stripping; developed on Node 24).
No install step.

```bash
node examples/demo.ts        # or: npm run demo
node examples/multi-seed.ts  # or: npm run multi-seed
node --test tests/*.test.ts  # or: npm test
```

## Tests

22 tests (`node:test`), all passing: softmax/entropy identities,
finite-difference checks of the log-probability and entropy gradients,
hand-computed TD errors and GAE at λ ∈ {0, 0.5, 1}, transition-distribution
and wind checks, value iteration against a closed-form deterministic
optimum, exact policy evaluation, seeded reproducibility, and end-to-end
training reaching ≥98% of the exact optimum (A2C) / ≥97% (REINFORCE).

## Skills

Reinforcement learning, policy gradient methods, actor-critic (A2C),
generalized advantage estimation, dynamic programming (value iteration),
TypeScript, Node.js, numerical gradient verification, seeded reproducible
experiments, exact policy evaluation.

## Limitations

- One-hot state features do not generalize; large/continuous state spaces
  need a neural actor and critic.
- Short episodes make Monte Carlo returns low-variance, so REINFORCE nearly
  matches A2C here; longer horizons would separate them more.
- Fixed hyperparameters, chosen for reliable training on the default
  gridworld rather than tuned by search.
- On-policy only — no replay or trust region (PPO/TRPO build on this).

## References

See `docs/RESEARCH.md` (Sutton & Barto 2018; Williams 1992; Mnih et al.
2016; Schulman et al. 2016, arXiv:1506.02438) and `docs/DESIGN.md` for the
architecture and design decisions.

## License

MIT
