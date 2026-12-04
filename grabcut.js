'use strict';

/* =========================================================================
   GrabCut (Rother, Kolmogorov, Blake 2004) for "the object inside this box".
   - colour models: Gaussian mixtures (5 components, full covariance, CIELAB)
     for the object and for the background
   - energy: colour likelihood per pixel + a boundary term that makes cutting
     along image edges cheap (8-neighbourhood)
   - minimised exactly with a graph cut (Boykov–Kolmogorov max-flow on the
     pixel grid), then the colour models are re-estimated; a few rounds.
   Pixels outside the box (and any `hardBg` pixels) are always background.
   ========================================================================= */

const GrabCut = (() => {
  const K = 5;
  const DX = [1, -1, 0, 0, 1, -1, 1, -1], DY = [0, 0, 1, -1, 1, -1, -1, 1];
  const OPP = [1, 0, 3, 2, 5, 4, 7, 6];

  /* ---------- Gaussian mixture ---------- */
  function fitGMM(z, idx, n) {
    // k-means++-like init on a sample, then one EM-style hard assignment pass
    const step = Math.max(1, Math.floor(n / 4000));
    const smp = [];
    for (let i = 0; i < n; i += step) smp.push(idx[i]);
    const k = Math.min(K, smp.length);
    if (!k) return null;
    const C = new Float64Array(k * 3);
    for (let j = 0; j < k; j++) {
      const p = smp[Math.floor((j + 0.5) * smp.length / k)] * 3;
      C[j * 3] = z[p]; C[j * 3 + 1] = z[p + 1]; C[j * 3 + 2] = z[p + 2];
    }
    const lab = new Uint8Array(smp.length);
    for (let it = 0; it < 8; it++) {
      const S = new Float64Array(k * 3), N = new Float64Array(k);
      for (let s = 0; s < smp.length; s++) {
        const p = smp[s] * 3;
        let b = 0, bd = Infinity;
        for (let j = 0; j < k; j++) {
          const d = (z[p] - C[j * 3]) ** 2 + (z[p + 1] - C[j * 3 + 1]) ** 2 + (z[p + 2] - C[j * 3 + 2]) ** 2;
          if (d < bd) { bd = d; b = j; }
        }
        lab[s] = b; N[b]++; S[b * 3] += z[p]; S[b * 3 + 1] += z[p + 1]; S[b * 3 + 2] += z[p + 2];
      }
      for (let j = 0; j < k; j++) if (N[j]) for (let c = 0; c < 3; c++) C[j * 3 + c] = S[j * 3 + c] / N[j];
    }
    return componentsFrom(z, idx, n, C, k);
  }

  // assign all pixels to the nearest mean, compute weight / mean / covariance
  function componentsFrom(z, idx, n, C, k) {
    const N = new Float64Array(k), S = new Float64Array(k * 3), Q = new Float64Array(k * 9);
    for (let i = 0; i < n; i++) {
      const p = idx[i] * 3;
      let b = 0, bd = Infinity;
      for (let j = 0; j < k; j++) {
        const d = (z[p] - C[j * 3]) ** 2 + (z[p + 1] - C[j * 3 + 1]) ** 2 + (z[p + 2] - C[j * 3 + 2]) ** 2;
        if (d < bd) { bd = d; b = j; }
      }
      N[b]++;
      const v = [z[p], z[p + 1], z[p + 2]];
      for (let a = 0; a < 3; a++) { S[b * 3 + a] += v[a]; for (let c = 0; c < 3; c++) Q[b * 9 + a * 3 + c] += v[a] * v[c]; }
    }
    const comps = [];
    for (let j = 0; j < k; j++) {
      if (N[j] < 3) continue;
      const m = [S[j * 3] / N[j], S[j * 3 + 1] / N[j], S[j * 3 + 2] / N[j]];
      const cov = [];
      for (let a = 0; a < 3; a++) for (let c = 0; c < 3; c++) cov.push(Q[j * 9 + a * 3 + c] / N[j] - m[a] * m[c] + (a === c ? 0.8 : 0));
      const inv = inv3(cov);
      if (!inv) continue;
      comps.push({ w: N[j] / n, m, inv: inv.m, logNorm: Math.log(N[j] / n) - 0.5 * Math.log(inv.det) });
    }
    return comps;
  }

  function inv3(a) {
    const [A, B, C, D, E, F, G, H, I] = a;
    const det = A * (E * I - F * H) - B * (D * I - F * G) + C * (D * H - E * G);
    if (!(det > 1e-9)) return null;
    const m = [E * I - F * H, C * H - B * I, B * F - C * E, F * G - D * I, A * I - C * G, C * D - A * F, D * H - E * G, B * G - A * H, A * E - B * D].map((v) => v / det);
    return { m, det };
  }

  // −log p(z) under the mixture
  function negLog(comps, z0, z1, z2) {
    let best = -Infinity;
    const ls = [];
    for (const c of comps) {
      const d0 = z0 - c.m[0], d1 = z1 - c.m[1], d2 = z2 - c.m[2], v = c.inv;
      const q = d0 * (v[0] * d0 + v[1] * d1 + v[2] * d2) + d1 * (v[3] * d0 + v[4] * d1 + v[5] * d2) + d2 * (v[6] * d0 + v[7] * d1 + v[8] * d2);
      const l = c.logNorm - 0.5 * q;
      ls.push(l);
      if (l > best) best = l;
    }
    let s = 0;
    for (const l of ls) s += Math.exp(l - best);
    return -(best + Math.log(s));
  }

  /* ---------- Boykov–Kolmogorov max-flow on an 8-connected grid ----------
     cap[i*8+d]: residual capacity of the edge i → neighbour(i, d)
     tr[i] > 0: residual capacity source → i; tr[i] < 0: i → sink          */
  function maxflow(w, h, cap, tr) {
    const N = w * h;
    const TERM = 8, NONE = 9;
    const tree = new Uint8Array(N);          // 0 free, 1 source tree, 2 sink tree
    const parent = new Uint8Array(N).fill(NONE);
    const ts = new Int32Array(N), dist = new Int32Array(N);
    const q = new Int32Array(N + 1), inQ = new Uint8Array(N);
    let qh = 0, qt = 0;
    const push = (i) => { if (!inQ[i]) { inQ[i] = 1; q[qt] = i; qt = qt === N ? 0 : qt + 1; } };
    const nb = (i, d) => {
      const x = i % w + DX[d], y = (i / w | 0) + DY[d];
      return x < 0 || y < 0 || x >= w || y >= h ? -1 : y * w + x;
    };
    for (let i = 0; i < N; i++) {
      if (tr[i] > 0) { tree[i] = 1; parent[i] = TERM; dist[i] = 1; push(i); }
      else if (tr[i] < 0) { tree[i] = 2; parent[i] = TERM; dist[i] = 1; push(i); }
    }
    let time = 0;
    const orphans = [];
    for (;;) {
      // ---- growth
      let s = -1, t = -1, sd = -1;
      while (qh !== qt) {
        const p = q[qh];
        if (!tree[p]) { inQ[p] = 0; qh = qh === N ? 0 : qh + 1; continue; }
        const tp = tree[p];
        for (let d = 0; d < 8; d++) {
          const n = nb(p, d);
          if (n < 0) continue;
          const rc = tp === 1 ? cap[p * 8 + d] : cap[n * 8 + OPP[d]];
          if (rc <= 0) continue;
          if (!tree[n]) {
            tree[n] = tp; parent[n] = OPP[d]; ts[n] = ts[p]; dist[n] = dist[p] + 1; push(n);
          } else if (tree[n] !== tp) {
            if (tp === 1) { s = p; t = n; sd = d; } else { s = n; t = p; sd = OPP[d]; }
            break;
          }
        }
        if (s >= 0) break;
        inQ[p] = 0; qh = qh === N ? 0 : qh + 1;
      }
      if (s < 0) break;
      // ---- augmentation
      time++;
      let f = cap[s * 8 + sd];
      for (let x = s; ;) {
        const pd = parent[x];
        if (pd === TERM) { f = Math.min(f, tr[x]); break; }
        const y = nb(x, pd);
        f = Math.min(f, cap[y * 8 + OPP[pd]]); x = y;
      }
      for (let x = t; ;) {
        const pd = parent[x];
        if (pd === TERM) { f = Math.min(f, -tr[x]); break; }
        f = Math.min(f, cap[x * 8 + pd]); x = nb(x, pd);
      }
      cap[s * 8 + sd] -= f; cap[t * 8 + OPP[sd]] += f;
      for (let x = s; ;) {
        const pd = parent[x];
        if (pd === TERM) { tr[x] -= f; if (tr[x] <= 0) { parent[x] = NONE; orphans.push(x); } break; }
        const y = nb(x, pd);
        cap[y * 8 + OPP[pd]] -= f; cap[x * 8 + pd] += f;
        if (cap[y * 8 + OPP[pd]] <= 0) { parent[x] = NONE; orphans.push(x); }
        x = y;
      }
      for (let x = t; ;) {
        const pd = parent[x];
        if (pd === TERM) { tr[x] += f; if (tr[x] >= 0) { parent[x] = NONE; orphans.push(x); } break; }
        const y = nb(x, pd);
        cap[x * 8 + pd] -= f; cap[y * 8 + OPP[pd]] += f;
        if (cap[x * 8 + pd] <= 0) { parent[x] = NONE; orphans.push(x); }
        x = y;
      }
      // ---- adoption
      while (orphans.length) {
        const p = orphans.pop(), tp = tree[p];
        let bestD = -1, bestDist = Infinity;
        for (let d = 0; d < 8; d++) {
          const n = nb(p, d);
          if (n < 0 || tree[n] !== tp) continue;
          const rc = tp === 1 ? cap[n * 8 + OPP[d]] : cap[p * 8 + d];
          if (rc <= 0) continue;
          // does n still hang on a terminal?
          let x = n, k = 0, ok = false;
          for (;;) {
            if (ts[x] === time) { k += dist[x]; ok = true; break; }
            const pd = parent[x];
            k++;
            if (pd === TERM) { ts[x] = time; dist[x] = 1; ok = true; break; }
            if (pd === NONE) break;
            x = nb(x, pd);
          }
          if (!ok) continue;
          if (k < bestDist) { bestDist = k; bestD = d; }
          // mark the path as checked
          for (let y = n, kk = k; ts[y] !== time; ) { ts[y] = time; dist[y] = kk--; y = nb(y, parent[y]); }
        }
        if (bestD >= 0) {
          parent[p] = bestD; ts[p] = time; dist[p] = bestDist + 1;
        } else {
          for (let d = 0; d < 8; d++) {
            const n = nb(p, d);
            if (n < 0 || tree[n] !== tp) continue;
            const rc = tp === 1 ? cap[n * 8 + OPP[d]] : cap[p * 8 + d];
            if (rc > 0) push(n);
            const pd = parent[n];
            if (pd !== TERM && pd !== NONE && nb(n, pd) === p) { parent[n] = NONE; orphans.push(n); }
          }
          tree[p] = 0;
        }
      }
    }
    return tree;                             // 1 = source side (object)
  }

  /* ---------- segmentation ----------
     rgba: ImageData.data of the region (w × h), inner: {x0,y0,x1,y1} box in
     region coordinates (outside = background), hardBg: optional Uint8Array,
     bgHint: pixels that start as background and pay `hintCost` to be object,
     bias: > 0 favours object, < 0 background (the sensitivity setting)    */
  function segment(rgba, w, h, inner, { hardBg = null, bgHint = null, iters = 4, gamma = 50, hintCost = 4, bias = 0 } = {}) {
    const N = w * h;
    const z = toLab(rgba, N);
    const fixedBg = new Uint8Array(N);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
      if (x < inner.x0 || x > inner.x1 || y < inner.y0 || y > inner.y1 || (hardBg && hardBg[y * w + x])) fixedBg[y * w + x] = 1;
    // boundary term
    let sum = 0, cnt = 0;
    for (let i = 0; i < N; i++) for (const d of [0, 2, 4, 6]) {
      const x = i % w + DX[d], y = (i / w | 0) + DY[d];
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const j = (y * w + x) * 3;
      sum += (z[i * 3] - z[j]) ** 2 + (z[i * 3 + 1] - z[j + 1]) ** 2 + (z[i * 3 + 2] - z[j + 2]) ** 2; cnt++;
    }
    const beta = 1 / (2 * (sum / cnt || 1));
    const nl = new Float32Array(N * 8);
    for (let i = 0; i < N; i++) for (let d = 0; d < 8; d++) {
      const x = i % w + DX[d], y = (i / w | 0) + DY[d];
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const j = (y * w + x) * 3;
      const dd = (z[i * 3] - z[j]) ** 2 + (z[i * 3 + 1] - z[j + 1]) ** 2 + (z[i * 3 + 2] - z[j + 2]) ** 2;
      nl[i * 8 + d] = gamma / (d < 4 ? 1 : Math.SQRT2) * Math.exp(-beta * dd);
    }
    let fg = new Uint8Array(N);
    // bgHint (e.g. shadows): start as background and stay there unless clearly object
    for (let i = 0; i < N; i++) fg[i] = fixedBg[i] || (bgHint && bgHint[i]) ? 0 : 1;
    const idxF = new Int32Array(N), idxB = new Int32Array(N);
    const BIG = 1e9;
    for (let it = 0; it < iters; it++) {
      let nf = 0, nbg = 0;
      for (let i = 0; i < N; i++) if (fg[i]) idxF[nf++] = i; else idxB[nbg++] = i;
      if (nf < 10 || nbg < 10) break;
      const gF = fitGMM(z, idxF, nf), gB = fitGMM(z, idxB, nbg);
      if (!gF || !gF.length || !gB || !gB.length) break;
      const tr = new Float32Array(N);
      for (let i = 0; i < N; i++) {
        if (fixedBg[i]) { tr[i] = -BIG; continue; }
        const p = i * 3;
        tr[i] = negLog(gB, z[p], z[p + 1], z[p + 2]) - negLog(gF, z[p], z[p + 1], z[p + 2]) - (bgHint && bgHint[i] ? hintCost : 0) + bias;
      }
      const tree = maxflow(w, h, nl.slice(), tr);
      let changed = 0;
      const nfg = new Uint8Array(N);
      for (let i = 0; i < N; i++) { nfg[i] = tree[i] === 1 ? 1 : 0; if (nfg[i] !== fg[i]) changed++; }
      fg = nfg;
      if (changed < N * 0.001) break;
    }
    return fg;
  }

  function toLab(rgba, n) {
    const out = new Float32Array(n * 3), lin = new Float32Array(256);
    for (let i = 0; i < 256; i++) { const c = i / 255; lin[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    for (let i = 0; i < n; i++) {
      const r = lin[rgba[i * 4]], g = lin[rgba[i * 4 + 1]], b = lin[rgba[i * 4 + 2]];
      const fx = f((r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047), fy = f(r * 0.2126 + g * 0.7152 + b * 0.0722), fz = f((r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883);
      out[i * 3] = 116 * fy - 16; out[i * 3 + 1] = 500 * (fx - fy); out[i * 3 + 2] = 200 * (fy - fz);
    }
    return out;
  }

  return { segment, maxflow };
})();
