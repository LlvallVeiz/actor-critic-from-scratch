import { numStates, step } from "./gridworld.ts";
import type { GridWorldConfig } from "./gridworld.ts";
import { entropy, gradEntropy, gradLogProb, softmax } from "./policy.ts";
import { computeGAE } from "./gae.ts";
import { Rng } from "./rng.ts";
import { mean, std } from "./stats.ts";

// Tabular-feature actor-critic (A2C style, synchronous batch updates):
//   actor  theta[s][a]  -- softmax policy pi(a|s)
//   critic w[s]         -- state-value estimate V(s)
// One-hot state features keep every gradient exact and hand-checkable;
// the update equations are the same ones used with neural networks.
export interface TrainConfig {
  updates: number;
  batchEpisodes: number; // episodes collected per synchronous update
  gamma: number;
  lambda: number; // GAE lambda (actor-critic only)
  actorLr: number;
  criticLr: number;
  entropyCoef: number;
  seed: number;
}

export const DEFAULT_TRAIN: TrainConfig = {
  updates: 250,
  batchEpisodes: 16,
  gamma: 0.99,
  lambda: 0.95,
  actorLr: 0.03,
  criticLr: 0.03,
  entropyCoef: 0.01,
  seed: 42,
};

export interface Episode {
  states: number[];
  actions: number[];
  rewards: number[];
  dones: boolean[];
  lastNext: number; // state after the final step (for bootstrapping)
  truncated: boolean; // hit maxSteps without reaching the goal
  totalReward: number;
}

export function collectEpisode(
  cfg: GridWorldConfig,
  theta: readonly (readonly number[])[],
  rng: Rng,
): Episode {
  const ep: Episode = {
    states: [],
    actions: [],
    rewards: [],
    dones: [],
    lastNext: cfg.start,
    truncated: false,
    totalReward: 0,
  };
  let s = cfg.start;
  for (let t = 0; t < cfg.maxSteps; t++) {
    const a = rng.categorical(softmax(theta[s]));
    const { next, reward, done } = step(cfg, s, a, rng);
    ep.states.push(s);
    ep.actions.push(a);
    ep.rewards.push(reward);
    ep.dones.push(done);
    ep.totalReward += reward;
    ep.lastNext = next;
    s = next;
    if (done) return ep;
  }
  ep.truncated = true;
  return ep;
}

/** Adam optimizer state for a flat parameter vector. */
export class Adam {
  private m: number[];
  private v: number[];
  private t = 0;
  constructor(size: number) {
    this.m = new Array<number>(size).fill(0);
    this.v = new Array<number>(size).fill(0);
  }
  /** One step: params += sign * lr * mHat / (sqrt(vHat) + eps). */
  step(params: number[], grads: readonly number[], lr: number, sign: 1 | -1): void {
    this.t++;
    const b1 = 0.9;
    const b2 = 0.999;
    for (let i = 0; i < params.length; i++) {
      this.m[i] = b1 * this.m[i] + (1 - b1) * grads[i];
      this.v[i] = b2 * this.v[i] + (1 - b2) * grads[i] ** 2;
      const mHat = this.m[i] / (1 - b1 ** this.t);
      const vHat = this.v[i] / (1 - b2 ** this.t);
      params[i] += (sign * lr * mHat) / (Math.sqrt(vHat) + 1e-8);
    }
  }
}

export interface HistoryPoint {
  update: number;
  meanReturn: number; // undiscounted episodic return, batch mean
  meanLength: number;
  meanEntropy: number;
}

export interface TrainResult {
  theta: number[][];
  w: number[] | null; // critic weights (null for REINFORCE)
  history: HistoryPoint[];
  greedyPolicy: number[];
  episodes: number; // total episodes consumed
}

export function greedyPolicy(theta: readonly (readonly number[])[]): number[] {
  return theta.map((row) => row.indexOf(Math.max(...row)));
}

/**
 * Shared synchronous policy-gradient loop. `advantagesFor` is the only
 * difference between A2C (GAE from a learned critic) and REINFORCE
 * (Monte Carlo return minus a scalar baseline).
 */
export function trainPolicyGradient(
  env: GridWorldConfig,
  cfg: TrainConfig,
  advantagesFor: (
    episodes: Episode[],
    theta: number[][],
    w: number[],
  ) => { advantages: number[][]; criticTargets: number[][] | null },
  useCritic: boolean,
): TrainResult {
  const n = numStates(env);
  const rng = new Rng(cfg.seed);
  const thetaFlat = new Array<number>(n * 4).fill(0);
  const w = new Array<number>(n).fill(0);
  const actorAdam = new Adam(n * 4);
  const criticAdam = new Adam(n);
  const history: HistoryPoint[] = [];
  const thetaView = (): number[][] =>
    Array.from({ length: n }, (_, s) => thetaFlat.slice(s * 4, s * 4 + 4));

  for (let update = 0; update < cfg.updates; update++) {
    const theta = thetaView();
    const episodes = Array.from({ length: cfg.batchEpisodes }, () =>
      collectEpisode(env, theta, rng),
    );
    const { advantages, criticTargets } = advantagesFor(episodes, theta, w);

    // Normalize advantages across the batch (standard A2C/PPO practice):
    // keeps the actor step size independent of the reward scale.
    const flatAdv = advantages.flat();
    const advMean = mean(flatAdv);
    const advStd = std(flatAdv) || 1;

    const actorGrad = new Array<number>(n * 4).fill(0);
    const criticGrad = new Array<number>(n).fill(0);
    const totalSteps = episodes.reduce((a, e) => a + e.states.length, 0);
    let entropySum = 0;

    episodes.forEach((ep, ei) => {
      ep.states.forEach((s, t) => {
        const probs = softmax(theta[s]);
        entropySum += entropy(probs);
        const adv = (advantages[ei][t] - advMean) / advStd;
        const gLog = gradLogProb(probs, ep.actions[t]);
        const gEnt = gradEntropy(probs);
        for (let a = 0; a < 4; a++) {
          actorGrad[s * 4 + a] +=
            (adv * gLog[a] + cfg.entropyCoef * gEnt[a]) / totalSteps;
        }
        if (criticTargets) {
          // d/dw 0.5*(V(s) - target)^2 = V(s) - target
          criticGrad[s] += (w[s] - criticTargets[ei][t]) / totalSteps;
        }
      });
    });

    actorAdam.step(thetaFlat, actorGrad, cfg.actorLr, 1); // gradient ascent
    if (useCritic) criticAdam.step(w, criticGrad, cfg.criticLr, -1);

    history.push({
      update,
      meanReturn: mean(episodes.map((e) => e.totalReward)),
      meanLength: mean(episodes.map((e) => e.states.length)),
      meanEntropy: entropySum / totalSteps,
    });
  }

  const theta = thetaView();
  return {
    theta,
    w: useCritic ? w : null,
    history,
    greedyPolicy: greedyPolicy(theta),
    episodes: cfg.updates * cfg.batchEpisodes,
  };
}

/** A2C: advantages from GAE(lambda) with a learned value critic. */
export function trainActorCritic(
  env: GridWorldConfig,
  cfg: TrainConfig = DEFAULT_TRAIN,
): TrainResult {
  return trainPolicyGradient(
    env,
    cfg,
    (episodes, _theta, w) => {
      const advantages: number[][] = [];
      const criticTargets: number[][] = [];
      for (const ep of episodes) {
        const values = ep.states.map((s) => w[s]);
        const bootstrap = ep.truncated ? w[ep.lastNext] : 0;
        const adv = computeGAE(
          ep.rewards,
          values,
          ep.dones,
          cfg.gamma,
          cfg.lambda,
          bootstrap,
        );
        advantages.push(adv);
        criticTargets.push(adv.map((a, t) => a + values[t])); // lambda-return
      }
      return { advantages, criticTargets };
    },
    true,
  );
}
