// 60 Hzの連続した2秒窓を使い、欠測箇所では窓を作り直します。
const N = 120;
const hann = Array.from(
  { length: N },
  (_, i) => (1 - Math.cos((2 * Math.PI * i) / N)) / 2,
);
const scale = 2 / (N * hann.reduce((s, v) => s + v * v, 0));
const basis = Array.from({ length: 19 }, (_, k) =>
  hann.map((h, i) => {
    const phase = (2 * Math.PI * i * (k + 1)) / N;
    return [h * Math.cos(phase), h * Math.sin(phase)];
  }),
);
export function spectrum(samples) {
  const power = basis.map(() => 0);
  let windows = 0,
    start = 0;
  for (let i = 0; i < samples.length; i++) {
    if (i && Math.abs(samples[i][0] - samples[i - 1][0] - 10000 / 60) > 10)
      start = i;
    if (i - start + 1 < N) continue;
    const a = samples.slice(start, i + 1).map((x) => x[1]);
    const mean = a.reduce((s, v) => s + v, 0) / N;
    basis.forEach((wave, k) => {
      let re = 0,
        im = 0;
      for (let j = 0; j < N; j++) {
        re += (a[j] - mean) * wave[j][0];
        im += (a[j] - mean) * wave[j][1];
      }
      power[k] += scale * (re * re + im * im);
    });
    windows++;
    start += N / 2;
  }
  if (!windows) return { windows, x: [null, null, null, null] };
  const band = (a, b) => power.slice(a, b).reduce((s, v) => s + v, 0) / windows;
  const peak = Math.max(...power);
  return {
    windows,
    x: [
      band(0, 3),
      band(3, 9),
      band(9, 19),
      peak ? 2 / (power.indexOf(peak) + 1) : null,
    ],
  };
}
