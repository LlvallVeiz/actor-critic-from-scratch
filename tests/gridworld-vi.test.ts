import { test } from "node:test";
import assert from "node:assert/strict";
import { DEFAULT_ENV, transitions } from "../src/gridworld.ts";
import type { GridWorldConfig } from "../src/gridworld.ts";
import { evaluatePolicy, valueIteration } from "../src/value-iteration.ts";

test("transition probabilities sum to 1 in every state/action", () => {
  for (let s = 0; s < 16; s++) {
    if (s === DEFAULT_ENV.goal) continue;
    for (let a = 0; a < 4; a++) {
      const total = transitions(DEFAULT_ENV, s, a).reduce(
        (sum, t) => sum + t.prob,
        0,
      );
      assert.ok(Math.abs(total - 1) < 1e-12, `s=${s} a=${a}`);
    }
  }
});

test("slip spreads probability; walls keep the agent in place", () => {
  const det: GridWorldConfig = { ...DEFAULT_ENV, slip: 0 };
  // From start (0,0), moving up or left hits a wall and stays.
  assert.deepEqual(transitions(det, 0, 0), [
    { next: 0, prob: 1, reward: -0.01, done: false },
  ]);
  assert.equal(transitions(det, 0, 3)[0].next, 1);
  // With slip, the intended move from start going right keeps 0.9 + 0.1/4.
  const stoch = transitions(DEFAULT_ENV, 0, 3);
  const right = stoch.find((t) => t.next === 1)!;
  assert.ok(Math.abs(right.prob - 0.925) < 1e-12);
});

test("wind pushes the agent up after moving", () => {
  const windy: GridWorldConfig = {
    ...DEFAULT_ENV,
    slip: 0,
    wind: [0, 1, 1, 0],
  };
  // State 9 = (2,1); moving right to (2,2) then wind pushes to (1,2) = 6.
  assert.equal(transitions(windy, 9, 3)[0].next, 6);
});

test("value iteration: deterministic optimum matches closed form", () => {
  const det: GridWorldConfig = { ...DEFAULT_ENV, slip: 0 };
  const gamma = 0.99;
  const { V, policy, residual } = valueIteration(det, gamma);
  // Shortest path is 6 moves: five -0.01 steps then +1 at t=5.
  let expected = 0;
  for (let t = 0; t < 5; t++) expected += gamma ** t * -0.01;
  expected += gamma ** 5 * 1;
  assert.ok(Math.abs(V[0] - expected) < 1e-9, `${V[0]} vs ${expected}`);
  assert.equal(V[det.goal], 0);
  assert.ok(residual < 1e-9);
  // Greedy policy reaches the goal in exactly 6 deterministic steps.
  let s = det.start;
  for (let steps = 0; steps < 6; steps++) {
    s = transitions(det, s, policy[s])[0].next;
  }
  assert.equal(s, det.goal);
});

test("exact policy evaluation of the VI policy equals V*", () => {
  const gamma = 0.99;
  const { V, policy } = valueIteration(DEFAULT_ENV, gamma);
  const evaluated = evaluatePolicy(DEFAULT_ENV, policy, gamma);
  assert.ok(Math.abs(evaluated[0] - V[0]) < 1e-9);
  assert.ok(V[0] > 0.85 && V[0] < 0.92, `V*(start)=${V[0]}`);
});
