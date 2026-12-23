import { numStates, transitions } from "./gridworld.ts";
import type { GridWorldConfig } from "./gridworld.ts";

// Exact dynamic programming on the known model: the ground truth the
// learned actor-critic is graded against.
export function qValues(
  cfg: GridWorldConfig,
  V: readonly number[],
  state: number,
  gamma: number,
): number[] {
  return [0, 1, 2, 3].map((a) =>
    transitions(cfg, state, a).reduce(
      (sum, t) => sum + t.prob * (t.reward + gamma * (t.done ? 0 : V[t.next])),
      0,
    ),
  );
}

export interface ValueIterationResult {
  V: number[];
  policy: number[]; // greedy action per state (-1 at the goal)
  iterations: number;
  residual: number; // max |V_new - V_old| on the final sweep
}

export function valueIteration(
  cfg: GridWorldConfig,
  gamma: number,
  tol = 1e-10,
  maxIter = 100000,
): ValueIterationResult {
  const n = numStates(cfg);
  let V = new Array<number>(n).fill(0);
  let iterations = 0;
  let residual = Infinity;
  while (residual > tol && iterations < maxIter) {
    const next = V.slice();
    residual = 0;
    for (let s = 0; s < n; s++) {
      if (s === cfg.goal) continue;
      next[s] = Math.max(...qValues(cfg, V, s, gamma));
      residual = Math.max(residual, Math.abs(next[s] - V[s]));
    }
    V = next;
    iterations++;
  }
  const policy = V.map((_, s) => {
    if (s === cfg.goal) return -1;
    const q = qValues(cfg, V, s, gamma);
    return q.indexOf(Math.max(...q));
  });
  return { V, policy, iterations, residual };
}

/** Exact expected discounted return of a deterministic policy, by iteration. */
export function evaluatePolicy(
  cfg: GridWorldConfig,
  policy: readonly number[],
  gamma: number,
  tol = 1e-12,
): number[] {
  const n = numStates(cfg);
  let V = new Array<number>(n).fill(0);
  for (let iter = 0; iter < 100000; iter++) {
    const next = V.slice();
    let delta = 0;
    for (let s = 0; s < n; s++) {
      if (s === cfg.goal) continue;
      next[s] = transitions(cfg, s, policy[s]).reduce(
        (sum, t) =>
          sum + t.prob * (t.reward + gamma * (t.done ? 0 : V[t.next])),
        0,
      );
      delta = Math.max(delta, Math.abs(next[s] - V[s]));
    }
    V = next;
    if (delta < tol) break;
  }
  return V;
}
