// Core math of the rope-scaling demo. Plain functions, no DOM: checked from node.
// Conventions are the course's (lesson 10.4): theta_i = base^(-2i/d), i = 0..d/2-1.
// Formulas: PI = Chen et al. 2023 (arXiv 2306.15595, eq. 4): position m -> m/s, i.e. every theta_i / s.
// NTK-aware = bloc97 2023, as written in the YaRN paper (arXiv 2309.00071, App. A.2, eq. 17-20):
//   base' = base * s^(d/(d-2)).
// YaRN = "NTK-by-parts" + attention temperature (same paper, sec. 3.2-3.3, eq. 10-13, 15):
//   r(i) = L / lambda_i = L * theta_i / (2 pi); gamma(r) = 0 if r < alpha, 1 if r > beta, else (r-alpha)/(beta-alpha);
//   h(theta_i) = (1 - gamma) * theta_i / s + gamma * theta_i; alpha = 1, beta = 32 (the paper's values for LLaMA).
(function (root) {
  const TWO_PI = 2 * Math.PI;
  const ALPHA = 1, BETA = 32;

  function baseFreqs(d, base) {
    const out = [];
    for (let i = 0; i < d / 2; i++) out.push(Math.pow(base, -2 * i / d));
    return out;
  }
  // Turns the pair makes over the trained length L (the paper's r(d) = L / wavelength).
  function turns(theta, L) { return L * theta / TWO_PI; }
  function ramp(r, alpha = ALPHA, beta = BETA) {
    if (r < alpha) return 0;
    if (r > beta) return 1;
    return (r - alpha) / (beta - alpha);
  }
  function ntkBase(base, s, d) { return base * Math.pow(s, d / (d - 2)); }
  function temperature(s) { return 0.1 * Math.log(s) + 1; }

  // Frequencies after scaling by `method` in {'none','pi','ntk','yarn'}; s = L'/L.
  function scaledFreqs(method, s, L, d, base) {
    const th = baseFreqs(d, base);
    if (method === 'none') return th.slice();
    if (method === 'pi') return th.map(t => t / s);
    if (method === 'ntk') return baseFreqs(d, ntkBase(base, s, d));
    if (method === 'yarn') return th.map(t => {
      const g = ramp(turns(t, L));
      return (1 - g) * t / s + g * t;
    });
    throw new Error('unknown method ' + method);
  }

  // What happens to pair i at position p (query at p, key at 0, so the angle between them is p * theta').
  // Training saw angles from 0 to L * theta_i (positions 0..L); a pair that made >= 1 full turn saw every direction.
  function pairInfo(theta, thetaNew, L, p) {
    const seenMax = L * theta;
    const fullCircle = seenMax >= TWO_PI;
    const angle = p * thetaNew;
    const isNew = !fullCircle && angle > seenMax * (1 + 1e-12);
    return { seenMax, fullCircle, angle, isNew, perToken: thetaNew, slowdown: theta / thetaNew, fast: fullCircle };
  }

  // Summary over all pairs at position p.
  function summary(method, s, L, d, base, p) {
    const th = baseFreqs(d, base), nw = scaledFreqs(method, s, L, d, base);
    let extrapolated = 0, fast = 0, fastSlowed = 0;
    for (let i = 0; i < th.length; i++) {
      const info = pairInfo(th[i], nw[i], L, p);
      if (info.isNew) extrapolated++;
      if (info.fast) { fast++; if (info.slowdown > 2) fastSlowed++; }
    }
    return { pairs: th.length, extrapolated, fast, fastSlowed };
  }

  const api = { baseFreqs, turns, ramp, ntkBase, temperature, scaledFreqs, pairInfo, summary, ALPHA, BETA, TWO_PI };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.RopeScaling = api;
})(typeof window !== 'undefined' ? window : globalThis);
