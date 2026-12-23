// Demo: train A2C and REINFORCE on the same stochastic gridworld with the
// same budget/seed, and grade both greedy policies against the exact
// optimum from value iteration. Run: node examples/demo.ts
import { DEFAULT_ENV } from "../src/gridworld.ts";
import { DEFAULT_TRAIN, trainActorCritic } from "../src/actor-critic.ts";
import { trainReinforce } from "../src/reinforce.ts";
import { evaluatePolicy, valueIteration } from "../src/value-iteration.ts";
import { asciiCurve, mean, std } from "../src/stats.ts";

const env = DEFAULT_ENV;
const cfg = DEFAULT_TRAIN;
const arrows = ["↑", "↓", "←", "→"];

const opt = valueIteration(env, cfg.gamma);
console.log(
  `Environment: ${env.rows}x${env.cols} gridworld, slip=${env.slip}, ` +
    `step=${env.stepReward}, goal=+${env.goalReward}, gamma=${cfg.gamma}`,
);
console.log(
  `Exact optimum (value iteration, ${opt.iterations} sweeps): ` +
    `V*(start) = ${opt.V[env.start].toFixed(4)}`,
);

function report(name: string, result: ReturnType<typeof trainActorCritic>) {
  const greedyV = evaluatePolicy(env, result.greedyPolicy, cfg.gamma)[env.start];
  const returns = result.history.map((h) => h.meanReturn);
  const last20 = returns.slice(-20);
  const threshold = 0.8;
  const hit = result.history.find((h) => h.meanReturn >= threshold);
  console.log(`\n${name} (${result.episodes} episodes, seed ${cfg.seed})`);
  console.log(`  learning curve (batch mean return): ${asciiCurve(returns)}`);
  console.log(
    `  first batch mean return >= ${threshold}: ` +
      (hit ? `update ${hit.update} (${(hit.update + 1) * cfg.batchEpisodes} episodes)` : "never"),
  );
  console.log(
    `  final 20 batches: mean return ${mean(last20).toFixed(4)} ` +
      `(std ${std(last20).toFixed(4)}), mean length ` +
      `${mean(result.history.slice(-20).map((h) => h.meanLength)).toFixed(2)}, ` +
      `entropy ${result.history.at(-1)!.meanEntropy.toFixed(4)}`,
  );
  console.log(
    `  greedy policy exact value: ${greedyV.toFixed(4)} ` +
      `(${(100 * greedyV / opt.V[env.start]).toFixed(1)}% of optimum)`,
  );
  for (let r = 0; r < env.rows; r++) {
    const row = Array.from({ length: env.cols }, (_, c) => {
      const s = r * env.cols + c;
      return s === env.goal ? "★" : arrows[result.greedyPolicy[s]];
    });
    console.log(`    ${row.join(" ")}`);
  }
  if (result.w) {
    console.log(
      `  critic V(start) = ${result.w[env.start].toFixed(4)} ` +
        `(exact V* = ${opt.V[env.start].toFixed(4)})`,
    );
  }
  return greedyV;
}

const a2c = trainActorCritic(env, cfg);
const reinforce = trainReinforce(env, cfg);
const a2cV = report("Actor-Critic (A2C, GAE lambda=0.95)", a2c);
const rfV = report("REINFORCE (Monte Carlo, mean baseline, no critic)", reinforce);
console.log(
  `\nSummary: A2C greedy ${a2cV.toFixed(4)} vs REINFORCE greedy ${rfV.toFixed(4)} ` +
    `vs optimum ${opt.V[env.start].toFixed(4)}`,
);
