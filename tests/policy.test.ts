import { test } from "node:test";
import assert from "node:assert/strict";
import {
  entropy,
  gradEntropy,
  gradLogProb,
  logSoftmax,
  softmax,
} from "../src/policy.ts";
import { Rng } from "../src/rng.ts";

test("softmax sums to 1 and is shift-invariant", () => {
  const p = softmax([1, 2, 3, -1]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  const q = softmax([101, 102, 103, 99]);
  p.forEach((v, i) => assert.ok(Math.abs(v - q[i]) < 1e-12));
});

test("logSoftmax matches log of softmax", () => {
  const logits = [0.3, -1.2, 2.0];
  logSoftmax(logits).forEach((v, i) =>
    assert.ok(Math.abs(v - Math.log(softmax(logits)[i])) < 1e-12),
  );
});

test("entropy: uniform is log n, deterministic is 0", () => {
  assert.ok(Math.abs(entropy([0.25, 0.25, 0.25, 0.25]) - Math.log(4)) < 1e-12);
  assert.equal(entropy([1, 0, 0, 0]), 0);
});

test("gradLogProb matches finite differences", () => {
  const logits = [0.4, -0.7, 1.1, 0.0];
  const action = 2;
  const analytic = gradLogProb(softmax(logits), action);
  const eps = 1e-6;
  for (let i = 0; i < 4; i++) {
    const plus = logits.slice();
    const minus = logits.slice();
    plus[i] += eps;
    minus[i] -= eps;
    const fd =
      (logSoftmax(plus)[action] - logSoftmax(minus)[action]) / (2 * eps);
    assert.ok(Math.abs(fd - analytic[i]) < 1e-6, `i=${i}`);
  }
});

test("gradEntropy matches finite differences", () => {
  const logits = [0.4, -0.7, 1.1, 0.0];
  const analytic = gradEntropy(softmax(logits));
  const eps = 1e-6;
  for (let i = 0; i < 4; i++) {
    const plus = logits.slice();
    const minus = logits.slice();
    plus[i] += eps;
    minus[i] -= eps;
    const fd =
      (entropy(softmax(plus)) - entropy(softmax(minus))) / (2 * eps);
    assert.ok(Math.abs(fd - analytic[i]) < 1e-6, `i=${i}`);
  }
});

test("seeded RNG is reproducible and categorical respects support", () => {
  const a = new Rng(7);
  const b = new Rng(7);
  for (let i = 0; i < 100; i++) assert.equal(a.next(), b.next());
  const rng = new Rng(1);
  for (let i = 0; i < 100; i++) assert.equal(rng.categorical([0, 1, 0]), 1);
});
