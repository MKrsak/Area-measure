#!/usr/bin/env node
/* Accuracy benchmark: loads the app headless, feeds every test photo and
   compares the measured area with the known one.

   node bench/run.js [cases.json ...] [--only name] [--out results.json]

   For every photo two measurements are reported:
     auto – exactly what a user gets without touching anything
     box  – after drawing a box around the object (as a user would when the
            wrong object was picked)
   and, to tell the error sources apart:
     scale – the scale the app read from the ruler vs. the true scale (where known)
     seg   – the outline alone: app's outline area at the TRUE scale vs. truth   */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const args = process.argv.slice(2);
const opt = (k) => { const i = args.indexOf(k); return i >= 0 ? args.splice(i, 2)[1] : null; };
const only = opt('--only'), outFile = opt('--out');
const conc = +(opt('--jobs') || 4);
const files = args.length ? args : [path.join(__dirname, 'cases-real.json'), path.join(__dirname, 'synth', 'cases-synth.json')];

const cases = [];
for (const f of files) {
  if (!fs.existsSync(f)) { console.error('missing', f); continue; }
  for (const c of JSON.parse(fs.readFileSync(f, 'utf8'))) cases.push({ ...c, dir: path.dirname(f) });
}
const sel = cases.filter((c) => !only || c.file.includes(only) || (c.name || '').includes(only));

async function measure(page, c) {
  const img = fs.readFileSync(path.join(c.dir, c.photo || c.file));
  return page.evaluate(async ({ b64, c }) => {
    const blob = await (await fetch('data:image/jpeg;base64,' + b64)).blob();
    const bmp = await createImageBitmap(blob);
    document.getElementById('unit').value = 'cm';
    const t0 = performance.now();
    await processPhoto(bmp, null);
    const ms = performance.now() - t0;
    const k = state.W / state.src.width;            // work px per source px
    const r = () => ({ ...state.result });
    const auto = r();
    const pxPerMm = auto.pxPerUnit / 10 / k;         // source px per mm (unit = cm)
    const out = { ms, auto, pxPerMm, rulerSource: state.rulerSource, quad: !!state.quad, twoRulers: !!ruler2Scale() };
    if (c.box) {
      const [x0, y0, x1, y1] = c.box;
      state.box = { x0: x0 * k, y0: y0 * k, x1: x1 * k, y1: y1 * k };
      state.boxFromAI = false;
      state.userBox = true;
      state.objectSource = 'bench box';
      segmentBox();
      out.box = r();
    }
    if (c.outline) {                                  // true outline, rasterised like the app's mask
      const m = polygonMask(c.outline.map(([x, y]) => ({ x: x * k, y: y * k })), state.W, state.H);
      let n = 0; for (const v of m) n += v;
      out.truePx = n;
    }
    out.k = k;
    return out;
  }, { b64: img.toString('base64'), c });
}

const pct = (v) => (v == null || !isFinite(v) ? '   –  ' : (v >= 0 ? '+' : '') + (v * 100).toFixed(1) + '%').padStart(7);

(async () => {
  const browser = await chromium.launch();
  const results = [];
  let next = 0;
  const appUrl = 'file://' + path.resolve(__dirname, '..', 'index.html');
  async function worker() {
    const page = await browser.newPage({ viewport: { width: 500, height: 900 } });
    page.on('pageerror', (e) => console.error('page error:', e.message));
    while (next < sel.length) {
      const c = sel[next++];
      await page.goto(appUrl);
      let res;
      try { res = await measure(page, c); } catch (e) { res = { error: String(e) }; }
      results.push({ c, res });
    }
    await page.close();
  }
  await Promise.all(Array.from({ length: Math.min(conc, sel.length) }, worker));
  await browser.close();

  results.sort((a, b) => a.c.file.localeCompare(b.c.file));
  console.log('photo'.padEnd(30), '  auto     box   | scale   seg(box) | time  scale source');
  const sum = { auto: [], box: [], scale: [], seg: [] };
  for (const { c, res } of results) {
    if (res.error) { console.log(c.file.padEnd(30), 'ERROR', res.error); continue; }
    const t = c.truth_cm2;
    const eA = res.auto.areaCm2 / t - 1;
    const eB = res.box ? res.box.areaCm2 / t - 1 : null;
    const trueScale = c.object_px_per_mm || c.ruler_px_per_mm;
    // two rulers: the app may number them the other way round – compare with the nearer one
    const refs = [c.ruler_px_per_mm || trueScale, c.ruler2_px_per_mm].filter(Boolean);
    const eS = trueScale ? refs.map((r) => res.pxPerMm / r - 1).sort((p, q) => Math.abs(p) - Math.abs(q))[0] : null;
    // outline alone: app's box mask at the true object scale (work px → mm²)
    const objScale = c.object_px_per_mm;
    const mask = res.box ? res.box.maskPx : res.auto.maskPx;
    const eSeg = res.truePx ? mask / res.truePx - 1 : objScale ? mask / (objScale * res.k) ** 2 / (t * 100) - 1 : null;
    for (const [k, v] of [['auto', eA], ['box', eB], ['scale', eS], ['seg', eSeg]]) if (v != null && isFinite(v)) sum[k].push(Math.abs(v));
    console.log(c.file.slice(0, 30).padEnd(30), pct(eA), pct(eB), '|', pct(eS), pct(eSeg), '|',
      (res.ms / 1000).toFixed(1).padStart(4) + 's', (res.twoRulers ? '[2 rulers] ' : '') + res.rulerSource.slice(0, 50));
    res.err = { auto: eA, box: eB, scale: eS, seg: eSeg };
  }
  const med = (a) => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
  const mean = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);
  console.log('-'.repeat(100));
  for (const k of Object.keys(sum)) console.log(`|error| ${k.padEnd(5)} median ${(med(sum[k]) * 100).toFixed(1)}%  mean ${(mean(sum[k]) * 100).toFixed(1)}%  max ${(Math.max(0, ...sum[k]) * 100).toFixed(1)}%  (n=${sum[k].length})`);
  if (outFile) fs.writeFileSync(outFile, JSON.stringify(results.map(({ c, res }) => ({ file: c.file, truth: c.truth_cm2, ...res })), null, 1));
})();
