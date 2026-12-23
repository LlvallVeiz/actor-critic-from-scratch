import { test } from "node:test";
import assert from "node:assert/strict";
import { computeGAE, discountedReturns, tdErrors } from "../src/gae.ts";

const close = (xs: number[], ys: number[]) =>
  xs.forEach((x, i) => assert.ok(Math.abs(x - ys[i]) < 1e-12, `${x} vs ${ys[i]}`));

test("TD errors mask the bootstrap at terminal steps", () => {
  // delta = [1 + .5 - .5, 1 + .5 - .5, 1 + 0 - .5] with gamma = 1
  close(tdErrors([1, 1, 1], [0.5, 0.5, 0.5], [false, false, true], 1), [1, 1, 0.5]);
});

test("TD error uses bootstrap value when truncated (not done)", () => {
  close(tdErrors([1], [0.5], [false], 0.9, 2), [1 + 0.9 * 2 - 0.5]);
});

test("GAE lambda=1 equals Monte Carlo return minus V", () => {
  const adv = computeGAE([1, 1, 1], [0.5, 0.5, 0.5], [false, false, true], 1, 1);
  close(adv, [2.5, 1.5, 0.5]);
});

test("GAE lambda=0 equals the one-step TD error", () => {
  const rewards = [0.2, -0.1, 1];
  const values = [0.3, 0.4, 0.1];
  const dones = [false, false, true];
  close(
    computeGAE(rewards, values, dones, 0.99, 0),
    tdErrors(rewards, values, dones, 0.99),
  );
});

test("GAE hand-computed intermediate lambda", () => {
  // gamma=1, lambda=0.5, deltas=[1,1,0.5]
  // A2=0.5, A1=1+0.5*0.5=1.25, A0=1+0.5*1.25=1.625
  close(
    computeGAE([1, 1, 1], [0.5, 0.5, 0.5], [false, false, true], 1, 0.5),
    [1.625, 1.25, 0.5],
  );
});

test("discounted returns match hand computation", () => {
  close(discountedReturns([1, 1, 1], 0.5), [1.75, 1.5, 1]);
  close(discountedReturns([-0.01, -0.01, 1], 1), [0.98, 0.99, 1]);
});
