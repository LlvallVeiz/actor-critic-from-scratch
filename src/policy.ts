// Softmax policy primitives and their exact gradients (no autodiff).
export function softmax(logits: readonly number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function logSoftmax(logits: readonly number[]): number[] {
  const max = Math.max(...logits);
  const sum = logits.reduce((a, z) => a + Math.exp(z - max), 0);
  const logSum = max + Math.log(sum);
  return logits.map((z) => z - logSum);
}

/** Shannon entropy H(pi) = -sum_a pi(a) log pi(a), in nats. */
export function entropy(probs: readonly number[]): number {
  let h = 0;
  for (const p of probs) if (p > 0) h -= p * Math.log(p);
  return h;
}

/** d/dz log pi(action) for logits z: one-hot(action) - pi. */
export function gradLogProb(
  probs: readonly number[],
  action: number,
): number[] {
  return probs.map((p, i) => (i === action ? 1 : 0) - p);
}

/** dH/dz_i = -pi_i * (log pi_i + H). Derived from the softmax Jacobian. */
export function gradEntropy(probs: readonly number[]): number[] {
  const h = entropy(probs);
  return probs.map((p) => (p > 0 ? -p * (Math.log(p) + h) : 0));
}
