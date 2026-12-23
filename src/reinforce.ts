import type { GridWorldConfig } from "./gridworld.ts";
import { DEFAULT_TRAIN, trainPolicyGradient } from "./actor-critic.ts";
import type { TrainConfig, TrainResult } from "./actor-critic.ts";
import { discountedReturns } from "./gae.ts";
import { mean } from "./stats.ts";

/**
 * REINFORCE baseline (Williams, 1992): Monte Carlo return-to-go minus a
 * scalar mean-return baseline, no critic. Same budget, seed, optimizer and
 * entropy bonus as the actor-critic, so the comparison isolates the critic.
 */
export function trainReinforce(
  env: GridWorldConfig,
  cfg: TrainConfig = DEFAULT_TRAIN,
): TrainResult {
  return trainPolicyGradient(
    env,
    cfg,
    (episodes) => {
      const returns = episodes.map((ep) =>
        discountedReturns(ep.rewards, cfg.gamma),
      );
      const baseline = mean(returns.flat());
      return {
        advantages: returns.map((r) => r.map((g) => g - baseline)),
        criticTargets: null,
      };
    },
    false,
  );
}
