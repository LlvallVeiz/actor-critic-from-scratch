import { test } from "node:test";
import assert from "node:assert/strict";
import { DEFAULT_ENV } from "../src/gridworld.ts";
import { DEFAULT_TRAIN, trainActorCritic } from "../src/actor-critic.ts";
import { trainReinforce } from "../src/reinforce.ts";
import { evaluatePolicy, valueIteration } from "../src/value-iteration.ts";
import { mean } from "../src/stats.ts";

const optimum = valueIteration(DEFAULT_ENV, DEFAULT_TRAIN.gamma).V[DEFAULT_ENV.start];

test("A2C greedy policy reaches at least 98% of the exact optimum", () => {
  const result = trainActorCritic(DEFAULT_ENV, DEFAULT_TRAIN);
  const greedyV = evaluatePolicy(
    DEFAULT_ENV,
    result.greedyPolicy,
    DEFAULT_TRAIN.gamma,
  )[DEFAULT_ENV.start];
  assert.ok(
    greedyV >= 0.98 * optimum,
    `greedy ${greedyV} vs optimum ${optimum}`,
  );
  const finalReturn = mean(result.history.slice(-20).map((h) => h.meanReturn));
  assert.ok(finalReturn > 0.9, `final mean return ${finalReturn}`);
  // Learning actually happened: final batches beat the first batches.
  const initialReturn = mean(result.history.slice(0, 5).map((h) => h.meanReturn));
  assert.ok(finalReturn > initialReturn + 0.3);
});

test("critic value at the start state is close to V*", () => {
  const result = trainActorCritic(DEFAULT_ENV, DEFAULT_TRAIN);
  assert.ok(result.w);
  assert.ok(
    Math.abs(result.w[DEFAULT_ENV.start] - optimum) < 0.05,
    `V(start)=${result.w[DEFAULT_ENV.start]} vs V*=${optimum}`,
  );
});

test("entropy decreases as the policy sharpens but stays positive", () => {
  const result = trainActorCritic(DEFAULT_ENV, DEFAULT_TRAIN);
  const first = result.history[0].meanEntropy;
  const last = result.history.at(-1)!.meanEntropy;
  assert.ok(Math.abs(first - Math.log(4)) < 0.01, `initial entropy ${first}`);
  assert.ok(last < first && last > 0, `final entropy ${last}`);
});

test("REINFORCE baseline also learns a near-optimal greedy policy", () => {
  const result = trainReinforce(DEFAULT_ENV, DEFAULT_TRAIN);
  assert.equal(result.w, null);
  const greedyV = evaluatePolicy(
    DEFAULT_ENV,
    result.greedyPolicy,
    DEFAULT_TRAIN.gamma,
  )[DEFAULT_ENV.start];
  assert.ok(greedyV >= 0.97 * optimum, `greedy ${greedyV} vs ${optimum}`);
});

test("training is reproducible for a fixed seed", () => {
  const cfg = { ...DEFAULT_TRAIN, updates: 30 };
  const a = trainActorCritic(DEFAULT_ENV, cfg);
  const b = trainActorCritic(DEFAULT_ENV, cfg);
  assert.deepEqual(a.history, b.history);
  assert.deepEqual(a.theta, b.theta);
});
