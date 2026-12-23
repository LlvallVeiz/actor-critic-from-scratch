export function mean(xs: readonly number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

export function std(xs: readonly number[]): number {
  const m = mean(xs);
  return Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
}

export function movingAverage(xs: readonly number[], window: number): number[] {
  return xs.map((_, i) => mean(xs.slice(Math.max(0, i - window + 1), i + 1)));
}

/** Compact ASCII learning curve: one block char per bucket. */
export function asciiCurve(xs: readonly number[], buckets = 40): string {
  const blocks = " ▁▂▃▄▅▆▇█";
  const per = Math.max(1, Math.floor(xs.length / buckets));
  const vals: number[] = [];
  for (let i = 0; i < xs.length; i += per) vals.push(mean(xs.slice(i, i + per)));
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const span = hi - lo || 1;
  return vals
    .map((v) => blocks[Math.round(((v - lo) / span) * (blocks.length - 1))])
    .join("");
}
