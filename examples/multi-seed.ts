// Multi-seed comparison: A2C vs REINFORCE over 10 seeds, same budget each.
// Run: node examples/multi-seed.ts
import { DEFAULT_ENV } from "../src/gridworld.ts";
import { DEFAULT_TRAIN, trainActorCritic } from "../src/actor-critic.ts";
import type { TrainResult } from "../src/actor-critic.ts";
import { trainReinforce } from "../src/reinforce.ts";
import { evaluatePolicy, valueIteration } from "../src/value-iteration.ts";
import { mean, std } from "../src/stats.ts";

const optimum = valueIteration(DEFAULT_ENV, DEFAULT_TRAIN.gamma).V[DEFAULT_ENV.start];
console.log(`Exact optimum V*(start) = ${optimum.toFixed(4)} (10 seeds, 4000 episodes each)`);

function summarize(name: string, train: typeof trainActorCritic) {
  const greedy: number[] = [];
  const finalReturn: number[] = [];
  const episodesToThreshold: number[] = [];
  for (let seed = 1; seed <= 10; seed++) {
    const r: TrainResult = train(DEFAULT_ENV, { ...DEFAULT_TRAIN, seed });
    greedy.push(evaluatePolicy(DEFAULT_ENV, r.greedyPolicy, DEFAULT_TRAIN.gamma)[DEFAULT_ENV.start]);
    finalReturn.push(mean(r.history.slice(-20).map((h) => h.meanReturn)));
    const hit = r.history.find((h) => h.meanReturn >= 0.8);
    episodesToThreshold.push(hit ? (hit.update + 1) * DEFAULT_TRAIN.batchEpisodes : NaN);
  }
  console.log(
    `${name}: greedy value ${mean(greedy).toFixed(4)} ± ${std(greedy).toFixed(4)} ` +
      `(min ${Math.min(...greedy).toFixed(4)}), final mean return ${mean(finalReturn).toFixed(4)}, ` +
      `episodes to batch return >= 0.8: ${mean(episodesToThreshold).toFixed(0)} on average`,
  );
}

summarize("Actor-Critic (A2C + GAE)", trainActorCritic);
summarize("REINFORCE (no critic)   ", trainReinforce);
