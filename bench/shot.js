#!/usr/bin/env node
/* Debug view: run the app on one photo, print what it found and save the canvas.
   node bench/shot.js photo.jpg out.png ["js to run after loading"] */
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [img, out, extra] = process.argv.slice(2);
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 900, height: 1400 } });
  p.on('pageerror', (e) => console.log('ERR', e.message));
  p.on('console', (m) => console.log('console:', m.text()));
  await p.goto('file://' + path.resolve(__dirname, '..', 'index.html'));
  const info = await p.evaluate(async ({ b64, extra }) => {
    const bmp = await createImageBitmap(await (await fetch('data:image/jpeg;base64,' + b64)).blob());
    await processPhoto(bmp, null);
    if (extra) await eval('(async () => {' + extra + '})()');
    const k = state.W / state.src.width, r = state.ruler;
    return { a: { x: r.a.x / k, y: r.a.y / k }, b: { x: r.b.x / k, y: r.b.y / k }, len: document.getElementById('rulerLen').value,
      pxPerMm: state.result && state.result.pxPerUnit / 10 / k, kind: state.rulerKind, src: state.rulerSource,
      area: state.result && state.result.areaCm2, obj: state.objectSource };
  }, { b64: fs.readFileSync(img).toString('base64'), extra });
  console.log(JSON.stringify(info, (k, v) => typeof v === 'number' ? +v.toFixed(2) : v));
  await (await p.$('#canvas')).screenshot({ path: out });
  await b.close();
})();
