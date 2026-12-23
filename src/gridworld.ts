import { Rng } from "./rng.ts";

// Stochastic (optionally windy) gridworld. Actions: 0=up, 1=down, 2=left, 3=right.
// With probability `slip` a uniformly random action is executed instead of the
// intended one. `wind[col]` optionally pushes the agent that many rows up
// after each move (clamped at the top edge), like Sutton & Barto's windy gridworld.
export const ACTIONS = ["up", "down", "left", "right"] as const;
const DELTAS: ReadonlyArray<readonly [number, number]> = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];

export interface GridWorldConfig {
  rows: number;
  cols: number;
  start: number; // state index
  goal: number; // state index, terminal
  slip: number; // in [0, 1)
  stepReward: number;
  goalReward: number;
  maxSteps: number;
  wind?: readonly number[]; // upward push per column, default all zero
}

export const DEFAULT_ENV: GridWorldConfig = {
  rows: 4,
  cols: 4,
  start: 0, // top-left
  goal: 15, // bottom-right
  slip: 0.1,
  stepReward: -0.01,
  goalReward: 1,
  maxSteps: 100,
};

export function numStates(cfg: GridWorldConfig): number {
  return cfg.rows * cfg.cols;
}

function move(cfg: GridWorldConfig, state: number, action: number): number {
  let r = Math.floor(state / cfg.cols);
  let c = state % cfg.cols;
  const [dr, dc] = DELTAS[action];
  r = Math.min(cfg.rows - 1, Math.max(0, r + dr));
  c = Math.min(cfg.cols - 1, Math.max(0, c + dc));
  const wind = cfg.wind?.[c] ?? 0;
  r = Math.max(0, r - wind);
  return r * cfg.cols + c;
}

export interface Transition {
  next: number;
  prob: number;
  reward: number;
  done: boolean;
}

/** Exact transition distribution P(next, reward, done | state, action). */
export function transitions(
  cfg: GridWorldConfig,
  state: number,
  action: number,
): Transition[] {
  if (state === cfg.goal) return [];
  const byNext = new Map<number, number>();
  for (let executed = 0; executed < 4; executed++) {
    const p = (executed === action ? 1 - cfg.slip : 0) + cfg.slip / 4;
    if (p === 0) continue;
    const next = move(cfg, state, executed);
    byNext.set(next, (byNext.get(next) ?? 0) + p);
  }
  return [...byNext.entries()].map(([next, prob]) => ({
    next,
    prob,
    reward: next === cfg.goal ? cfg.goalReward : cfg.stepReward,
    done: next === cfg.goal,
  }));
}

export interface StepResult {
  next: number;
  reward: number;
  done: boolean;
}

export function step(
  cfg: GridWorldConfig,
  state: number,
  action: number,
  rng: Rng,
): StepResult {
  const dist = transitions(cfg, state, action);
  const idx = rng.categorical(dist.map((t) => t.prob));
  const t = dist[idx];
  return { next: t.next, reward: t.reward, done: t.done };
}
