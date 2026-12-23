// TD errors, Generalized Advantage Estimation (Schulman et al., 2016),
// and discounted returns. All functions are pure and hand-verifiable.

/**
 * One-step TD errors: delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t).
 * `values` has one entry per step; `bootstrap` is V of the state after the
 * last step (used only when the last step is not terminal).
 */
export function tdErrors(
  rewards: readonly number[],
  values: readonly number[],
  dones: readonly boolean[],
  gamma: number,
  bootstrap = 0,
): number[] {
  const n = rewards.length;
  const out = new Array<number>(n);
  for (let t = 0; t < n; t++) {
    const nextV = dones[t] ? 0 : t + 1 < n ? values[t + 1] : bootstrap;
    out[t] = rewards[t] + gamma * nextV - values[t];
  }
  return out;
}

/**
 * GAE(lambda): A_t = sum_{l>=0} (gamma*lambda)^l * delta_{t+l}, computed
 * backwards. lambda=0 gives the one-step TD error (low variance, biased by
 * the critic); lambda=1 gives the Monte Carlo return minus V(s_t).
 */
export function computeGAE(
  rewards: readonly number[],
  values: readonly number[],
  dones: readonly boolean[],
  gamma: number,
  lambda: number,
  bootstrap = 0,
): number[] {
  const deltas = tdErrors(rewards, values, dones, gamma, bootstrap);
  const adv = new Array<number>(rewards.length);
  let acc = 0;
  for (let t = rewards.length - 1; t >= 0; t--) {
    acc = deltas[t] + (dones[t] ? 0 : gamma * lambda * acc);
    adv[t] = acc;
  }
  return adv;
}

/** Discounted return-to-go G_t = sum_{k>=t} gamma^(k-t) r_k (REINFORCE target). */
export function discountedReturns(
  rewards: readonly number[],
  gamma: number,
  bootstrap = 0,
): number[] {
  const out = new Array<number>(rewards.length);
  let acc = bootstrap;
  for (let t = rewards.length - 1; t >= 0; t--) {
    acc = rewards[t] + gamma * acc;
    out[t] = acc;
  }
  return out;
}
