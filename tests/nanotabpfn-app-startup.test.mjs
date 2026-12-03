import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { scenes } from '../docs/nanotabpfn/scenes.mjs';
import { noiseSweepResults } from '../docs/nanotabpfn/data/noise-sweep-results.mjs';
const katex = createRequire(import.meta.url)('../docs/neural-networks/vendor/katex/katex.min.js');

const root = new URL('../', import.meta.url);
const [html, data, noise] = await Promise.all([
  readFile(new URL('docs/nanotabpfn/index.html', root), 'utf8'),
  readFile(new URL('docs/nanotabpfn/data/nano-traces.json', root), 'utf8').then(JSON.parse),
  readFile(new URL('docs/nanotabpfn/data/noise-traces.json', root), 'utf8').then(JSON.parse),
]);
// Keep the recorded production module mandatory for normal startup tests. Only the
// explicitly named animation-fixture tests below inject artificial chart geometry.
let recordedContextSweep;
try {
  ({contextSweepResults:recordedContextSweep}=await import('../docs/nanotabpfn/data/context-sweep-results.mjs'));
} catch(error) {
  if(error.code!=='ERR_MODULE_NOT_FOUND')throw error;
}
const modulePaths = ['math', 'scenes', 'noise', 'timeseries', 'residual', 'render', 'app'].map(name => `docs/nanotabpfn/${name}.mjs`);
const source = (await Promise.all(modulePaths.map(path => readFile(new URL(path, root), 'utf8'))))
  .map(js => js.replace(/^import[^\n]+\n/gm, '').replace(/\bexport (?=const |function )/g, '')).join('\n');
async function start({ denyHistory = false, hash = '', search = '', systemReduced = false, sweep = recordedContextSweep } = {}) {
  assert.ok(sweep, 'The recorded context-sweep-results.mjs module must exist for production startup checks');
  const markup = html;
  const elements = new Map(), anchors = [], tabs = [], contextChoices = [], frames = [], errors = [], events = new Map(), scrolls = [];
  let historyCalls = 0, fetchCalls = 0, blobCalls = 0, frameTime = 0;
  const mediaListeners = [];
  const reducedMedia = { matches: systemReduced, addEventListener(name, fn) { if(name==='change')mediaListeners.push(fn); } };
  const location = { hash, search };
  const attributes = text => Object.fromEntries([...text.matchAll(/([\w-]+)="([^"]*)"/g)].map(m => [m[1], m[2]]));

  function element(id = '', attrs = {}) {
    const listeners = new Map();
    let content = '';
    return {
      id, style: {}, dataset: {}, value: '', textContent: '', hidden: false, open: false,
      tagName: 'DIV', hash: attrs.href?.startsWith('#') ? attrs.href : '', href: attrs.href,
      classList: { add() {} },
      get innerHTML() { return content; },
      set innerHTML(value) {
        content = value;
        for (const [, tag] of value.matchAll(/<a\b([^>]*)>/g)) anchors.push(element('', attributes(tag)));
      },
      get offsetHeight() { return id === 'story' ? (parseFloat(this.style.height) || 1700) * 8 : 800; },
      offsetTop: 0,
      setAttribute(name, value) { attrs[name] = value; },
      getAttribute(name) { return attrs[name]; },
      addEventListener(name, fn) {
        if (!listeners.has(name)) listeners.set(name, []);
        listeners.get(name).push(fn);
      },
      dispatch(name, event = {}) {
        for (const fn of listeners.get(name) ?? []) fn({ target: this, preventDefault() {}, ...event });
      },
      querySelector() { return null; },
      showModal() { this.open = true; },
      close() { this.open = false; },
      scrollIntoView(options) {
        scrolls.push(options);
        context.scrollY = elements.get('story').offsetHeight;
        for (const fn of events.get('scroll') ?? []) fn();
      },
    };
  }
  for (const [tag] of markup.matchAll(/<[^>]+\bid="[^"]+"[^>]*>/g)) {
    const attrs = attributes(tag);
    if (!elements.has(attrs.id)) elements.set(attrs.id, element(attrs.id, attrs));
  }
  for (const [id, value] of Object.entries({ condition: 'shuffled', query: '3', block: '2', head: '0' })) elements.get(id).value = value;
  for (const [, tag] of markup.matchAll(/<a\b([^>]*)>/g)) anchors.push(element('', attributes(tag)));
  for (const [, view] of markup.matchAll(/<button\b[^>]*data-view="([^"]+)"/g)) {
    const tab = element(); tab.dataset.view = view; tabs.push(tab);
  }
  for (const [tag, tagName] of markup.matchAll(/<(span|button)\b[^>]*data-context-size="[^"]+"[^>]*>/g)) {
    const attrs = attributes(tag), indicator = element('', attrs);
    indicator.dataset.contextSize = attrs['data-context-size'];
    indicator.tagName = tagName.toUpperCase();
    contextChoices.push(indicator);
  }
  for (const [, attrs, content] of markup.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)) {
    const id = attributes(attrs).id;
    if (id) elements.get(id).textContent = content;
  }
  const document = {
    body: { dataset: {} }, activeElement: { tagName: 'BODY' },
    getElementById: id => elements.get(id),
    querySelector: selector => elements.get(selector.slice(1)),
    querySelectorAll(selector) {
      if (selector === '[data-view]') return tabs;
      if (selector === '[data-context-size]') return contextChoices;
      if (selector === 'a[href^="#"]') return anchors.filter(a => a.href?.startsWith('#'));
      const href = selector.match(/^a\[href="([^"]+)"\]$/)?.[1];
      if (href) return anchors.filter(a => a.href === href);
      throw new Error(`Unexpected selector: ${selector}`);
    },
    addEventListener() {},
    createElement(name) {
      assert.equal(name, 'canvas');
      return {
        getContext() { return { createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} }; },
        toDataURL: () => 'data:image/png;base64,iVBORw0KGgo=',
      };
    },
  };
  const context = vm.createContext({
    document, location, katex, contextSweepResults: sweep, innerHeight: 800, innerWidth: 1400, scrollY: 0, Blob, atob, URLSearchParams,
    matchMedia: query => query.includes('prefers-reduced-motion')?reducedMedia:{matches:false,addEventListener(){}},
    addEventListener(name, fn) {
      if (!events.has(name)) events.set(name, []);
      events.get(name).push(fn);
    },
    requestAnimationFrame: fn => frames.push(fn),
    scrollTo(options) { scrolls.push(options); context.scrollY = options.top; for (const fn of events.get('scroll') ?? []) fn(); },
    history: {
      replaceState(_state, _title, value) {
        historyCalls++;
        if (denyHistory) throw new DOMException('History URL change denied for this file preview', 'SecurityError');
        location.hash = value;
      },
    },
    fetch: async url => { fetchCalls++; assert.ok(['data/nano-traces.json','data/noise-traces.json'].includes(url)); return { ok: true, json: async () => url.includes('noise-traces') ? noise : data }; },
    URL: { createObjectURL: () => `blob:test-${++blobCalls}` },
    console: { error: e => errors.push(e), warn: e => errors.push(e) },
  });
  await vm.runInContext(`(async()=>{${source}\n})()`, context);
  function advance(milliseconds=16) {
    frameTime+=milliseconds;
    // A frame's newly queued callbacks belong to the next frame, like a browser.
    for(const callback of frames.splice(0))callback(frameTime);
  }
  function flush() {
    for(let frame=0;frames.length;frame++){
      assert.ok(frame<500,'Animation callbacks must settle');advance();
    }
  }
  flush();
  return {
    elements, document, context, tabs, contextChoices, errors, anchors, scrolls, flush, advance,
    pendingFrames:()=>frames.length,
    setReducedMotion(matches){reducedMedia.matches=matches;for(const fn of mediaListeners)fn({matches});},
    counts: () => ({ historyCalls, fetchCalls, blobCalls }),
    key(key) { for (const fn of events.get('keydown') ?? []) fn({ key, preventDefault() {} }); flush(); },
    scrollScene(id, phase) {
      const index = scenes.findIndex(scene => scene.id === id);
      assert.ok(index >= 0, `Unknown scene: ${id}`);
      const span = elements.get('story').offsetHeight - context.innerHeight;
      context.scrollTo({ top: span * (index + phase) / scenes.length });
      flush();
    },
  };
}

test('hosted app initializes the real scene and explorer after loading the recorded data', async () => {
  const app = await start();
  assert.deepEqual(app.errors, []);
  assert.equal(app.document.body.dataset.ready, 'true');
  assert.equal(app.document.body.dataset.scene, 'start');
  assert.ok(app.elements.get('graphic').innerHTML.includes('tabular-foundation-models/assets/learning-tables.png'));
  assert.ok(app.elements.get('explorer').innerHTML.includes('27.6%'));
  assert.equal(app.counts().fetchCalls, 2);
  assert.equal(app.context.location.hash, '#start');
  assert.equal(app.elements.get('graphic').dataset.phase, '0');
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'bear-rule');
  assert.equal(app.scrolls.at(-1).behavior, 'smooth');
});

test('hosted motion=reduce overrides animation at startup, keyboard navigation, and manual scroll', async () => {
  const app = await start({ search: '?motion=reduce' });
  assert.deepEqual(app.errors, []);
  assert.equal(app.document.body.dataset.ready, 'true');
  assert.equal(app.elements.get('graphic').dataset.phase, '1');
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'bear-rule');
  assert.equal(app.elements.get('graphic').dataset.phase, '1');
  assert.equal(app.scrolls.at(-1).behavior, 'auto');
  const span = app.elements.get('story').offsetHeight - app.context.innerHeight;
  app.context.scrollTo({ top: span * (scenes.findIndex(s => s.id === 'embed') + .3) / scenes.length });
  app.flush();
  assert.equal(app.document.body.dataset.scene, 'embed');
  assert.equal(app.elements.get('graphic').dataset.phase, '1');
  app.anchors.find(a => a.href === '#explore').dispatch('click');
  assert.equal(app.scrolls.at(-1).behavior, 'auto');
});

test('hosted system motion preference remains effective alongside the URL override', async () => {
  const app = await start({ search: '?motion=normal', systemReduced: true });
  assert.deepEqual(app.errors, []);
  assert.equal(app.elements.get('graphic').dataset.phase, '1');
  app.key('ArrowDown');
  assert.equal(app.scrolls.at(-1).behavior, 'auto');
  assert.equal(app.elements.get('graphic').dataset.phase, '1');
});

test('hosted app stays interactive when its environment rejects history updates', async () => {
  const app = await start({ denyHistory: true });
  assert.deepEqual(app.errors, []);
  assert.equal(app.document.body.dataset.ready, 'true');
  assert.ok(app.elements.get('graphic').innerHTML.includes('tabular-foundation-models/assets/learning-tables.png'));
  assert.equal(app.counts().fetchCalls, 2);
  assert.equal(app.counts().blobCalls, 0);
  assert.equal(app.counts().historyCalls, 1);
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'bear-rule');
  assert.equal(app.counts().historyCalls, 1, 'Do not repeatedly attempt forbidden history writes');
  app.elements.get('condition').value = 'allzero';
  app.elements.get('condition').dispatch('change');
  assert.ok(app.elements.get('explorer').innerHTML.includes('15.8%'));
  app.tabs.find(t => t.dataset.view === 'attention').dispatch('click');
  assert.ok(app.elements.get('explorer').innerHTML.includes('Across rows'));
  assert.equal(app.elements.get('attention-controls').hidden, false);
  app.elements.get('methods-open').dispatch('click');
  assert.equal(app.elements.get('methods').open, true);
  app.elements.get('methods-close').dispatch('click');
  assert.equal(app.elements.get('methods').open, false);
  assert.ok(app.anchors.some(a => a.href === 'downloads/nano-model.zip'));
});

test('hosted deep links render their recorded scene with history access denied', async () => {
  const app = await start({ denyHistory: true, hash: '#decode' });
  assert.deepEqual(app.errors, []);
  assert.equal(app.document.body.dataset.ready, 'true');
  assert.equal(app.document.body.dataset.scene, 'decode');
  for (const [, probability] of data.conditions.original.probabilities) {
    assert.ok(app.elements.get('graphic').innerHTML.includes(`${(probability * 100).toFixed(1)}%`));
  }
  const legacy = await start({ hash: '#row-matrices' });
  assert.deepEqual(legacy.errors, []);
  assert.equal(legacy.document.body.dataset.scene, 'rows');
  assert.equal(legacy.context.location.hash, '#rows');
});

test('retired label-manipulation links open the corresponding optional explorer view', async () => {
  const targets = {
    shuffle: ['shuffled', 'embeddings'],
    embeddings: ['shuffled', 'embeddings'],
    flip: ['flipped', 'embeddings'],
    zero: ['allzero', 'embeddings'],
    'zero-vector': ['allzero', 'embeddings'],
    'attention-changes': ['allzero', 'attention'],
  };
  for (const denyHistory of [false, true]) for (const [hash, [condition, view]] of Object.entries(targets)) {
    const app = await start({ hash: '#' + hash, denyHistory });
    assert.deepEqual(app.errors, [], hash);
    assert.equal(app.document.body.dataset.ready, 'true');
    assert.equal(app.context.scrollY, app.elements.get('story').offsetHeight, hash);
    assert.equal(app.elements.get('chapter').value, 'explore', hash);
    assert.equal(app.elements.get('condition').value, condition, hash);
    assert.equal(app.elements.get('explorer').dataset.condition, condition, hash);
    assert.equal(app.elements.get('explorer').dataset.view, view, hash);
    assert.equal(app.elements.get('attention-controls').hidden, view === 'embeddings', hash);
    assert.equal(app.tabs.find(tab => tab.dataset.view === view).getAttribute('aria-pressed'), 'true', hash);
    if (!denyHistory) assert.equal(app.context.location.hash, '#explore', hash);
    if (view === 'embeddings') {
      const expected = `${(data.conditions[condition].probabilities[3][1] * 100).toFixed(1)}%`;
      assert.ok(app.elements.get('explorer').innerHTML.includes(expected), hash);
    }
  }
});

test('decoding proceeds directly to evaluation and reverses by keyboard', async () => {
  const app = await start({ hash: '#decode', search: '?motion=reduce' });
  assert.equal(app.document.body.dataset.scene, 'decode');
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'performance');
  assert.equal(app.elements.get('chapter').value, 'performance');
  assert.equal(app.context.location.hash, '#performance');
  app.key('ArrowUp');
  assert.equal(app.document.body.dataset.scene, 'decode');
  assert.equal(app.elements.get('chapter').value, 'table');
  assert.equal(app.context.location.hash, '#decode');
  assert.deepEqual(app.errors, []);
});

test('attention captions typeset their LaTeX and clear it when leaving the slide', async () => {
  const app = await start({ hash: '#features' });
  assert.deepEqual(app.errors, []);
  const caption = app.elements.get('caption');
  assert.match(caption.innerHTML, /class="katex"/);
  assert.match(caption.innerHTML, /<math /);
  assert.ok(caption.innerHTML.includes(String.raw`A_h \in \mathbb{R}^{3\times3}`));
  app.key('ArrowDown');
  assert.ok(caption.innerHTML.includes(String.raw`A_h \in \mathbb{R}^{20\times16}`));
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'information-flow');
  assert.equal(caption.innerHTML, 'Across-row attention reads the vectors already updated within each row.');
});

test('the attention table changes reader and column with click and keyboard selection', async () => {
  const app = await start({ hash: '#rows' });
  const graphic = app.elements.get('graphic');
  assert.match(graphic.innerHTML, /data-row-reader="19" data-row-column="2" data-selected-reader="true"/);
  graphic.dispatch('click', { type: 'click', target: { closest: () => ({ dataset: { rowReader: '5', rowColumn: '0' } }) } });
  assert.match(graphic.innerHTML, /data-row-reader="5" data-row-column="0" data-attention-source="true" data-selected-reader="true"/);
  graphic.dispatch('keydown', { type: 'keydown', key: 'Enter', target: { closest: () => ({ dataset: { rowColumn: '1' } }) } });
  assert.match(graphic.innerHTML, /data-row-reader="5" data-row-column="1" data-attention-source="true" data-selected-reader="true"/);
  assert.deepEqual(app.errors, []);
});

test('comprehension answers are reachable by reveal or scrolling, before the noise section', async () => {
  const app = await start({ hash: '#check-order', search: '?motion=reduce' });
  const graphic = app.elements.get('graphic'), reveal = app.elements.get('check-reveal');
  assert.equal(app.document.body.dataset.section, 'check');
  assert.equal(reveal.hidden, false);
  assert.doesNotMatch(graphic.innerHTML, /Predictions stay the same/);
  reveal.dispatch('click'); app.flush();
  assert.equal(app.document.body.dataset.scene, 'check-order-answer');
  assert.match(graphic.innerHTML, /Keep each label attached to its row/);
  assert.equal(reveal.hidden, true);
  const span = app.elements.get('story').offsetHeight - app.context.innerHeight;
  const at = id => { app.context.scrollTo({ top: span * (scenes.findIndex(s => s.id === id) + .5) / scenes.length }); app.flush(); };
  at('check-order');
  assert.doesNotMatch(graphic.innerHTML, /Predictions stay the same/);
  at('check-extra-column-answer');
  assert.match(graphic.innerHTML, /Each new cell becomes another token/);
  assert.match(app.elements.get('caption').innerHTML, /class="katex"/);
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'noise');
  assert.equal(app.document.body.dataset.section, '');
  assert.deepEqual(app.errors, []);
});

test('the time-series extension follows noise and supports scroll, math, and explorer navigation', async () => {
  const app = await start({ hash: '#noise-performance', search: '?motion=reduce' });
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'noise-benchmark');
  assert.equal(app.elements.get('caption').innerHTML, '');
  assert.match(app.elements.get('stage-note').textContent, /All models: 16 labeled encounters/);
  assert.match(app.elements.get('graphic').innerHTML, /Random forest/);
  assert.match(app.elements.get('graphic').innerHTML, /TabICLv2/);
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'noise-benchmark-256');
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'noise-benchmark-1024');
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'ts-start');
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'ts-time');
  assert.match(app.elements.get('graphic').innerHTML, /class="katex"/);
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'ts-check-order');
  assert.equal(app.document.body.dataset.section, 'check');
  assert.doesNotMatch(app.elements.get('graphic').innerHTML, /No. Time is carried/);
  app.elements.get('check-reveal').dispatch('click'); app.flush();
  assert.equal(app.document.body.dataset.scene, 'ts-check-order-answer');
  assert.match(app.elements.get('graphic').innerHTML, /No. Time is carried by the features/);
  assert.match(app.elements.get('graphic').innerHTML, /their predictions reorder too/);
  assert.equal(app.elements.get('check-reveal').hidden, true);
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'ts-forecast');
  assert.equal(app.document.body.dataset.section, 'timeseries');
  const span = app.elements.get('story').offsetHeight - app.context.innerHeight;
  const at = (id, phase) => { app.context.scrollTo({ top: span * (scenes.findIndex(s => s.id === id) + phase) / scenes.length }); app.flush(); };
  at('ts-lags', .8);
  assert.match(app.elements.get('graphic').innerHTML, /Custom one-step TabPFN setup/);
  assert.match(app.elements.get('graphic').innerHTML, /Toy conditional mean/);
  app.key('ArrowUp');
  assert.equal(app.document.body.dataset.scene, 'ts-forecast');
  at('ts-lags', .8);
  app.key('ArrowDown');
  assert.equal(app.context.scrollY, app.elements.get('story').offsetHeight);
  assert.deepEqual(app.errors, []);
});

test('time cells and attention directions can be selected with click or keyboard', async () => {
  const app = await start({ hash: '#ts-time' }), graphic = app.elements.get('graphic');
  assert.match(graphic.innerHTML, /data-ts-row="6" data-ts-column="6" data-ts-reader="true"/);
  graphic.dispatch('click', { type: 'click', target: { closest: () => ({ dataset: { tsRow: '7', tsColumn: '5' } }) } });
  assert.match(graphic.innerHTML, /data-ts-row="7" data-ts-column="5" data-ts-reader="true"/);
  assert.equal((graphic.innerHTML.match(/data-ts-source="true"/g) ?? []).length, 6);
  graphic.dispatch('keydown', { type: 'keydown', key: 'Enter', target: { closest: () => ({ dataset: { tsAxis: 'columns' } }) } });
  assert.equal((graphic.innerHTML.match(/data-ts-source="true"/g) ?? []).length, 7);
  assert.match(graphic.innerHTML, /data-ts-row="7" data-ts-column="5" data-ts-source="true" data-ts-reader="true"/);
  assert.deepEqual(app.errors, []);
  const old = await start({ hash: '#ts-horizon' });
  assert.equal(old.document.body.dataset.scene, 'ts-lags');
});

// UI-only fixture: larger-context scores below are artificial offsets of the
// measured 16-row curves. They test animation geometry, never model performance,
// and are injected only into this VM; no production data module is generated.
const animationFixture={
  metadata:{...noiseSweepResults.metadata,context_sizes:[16,256,1024],test_fixture:true},
  summary:[16,256,1024].flatMap(n_context=>noiseSweepResults.summary.map(row=>({
    ...row,n_context,mean_auc:row.mean_auc+({16:0,256:.025,1024:.045})[n_context],
  }))),
};
const benchmarkPaths=svg=>Object.fromEntries([...svg.matchAll(/<path data-series="(nanotabpfn|tabicl_v2|random_forest)" d="([^"]+)"/g)].map(m=>[m[1],m[2]]));
const benchmarkCoordinates=svg=>Object.fromEntries(Object.entries(benchmarkPaths(svg)).map(([model,path])=>[model,[...path.matchAll(/[ML]([-\d.e+]+),([-\d.e+]+)/g)].map(m=>[Number(m[1]),Number(m[2])])]));
const activeContext = app => app.contextChoices.filter(choice => choice.getAttribute('aria-current') === 'step').map(choice => choice.dataset.contextSize);
const benchmarkOracle = svg => svg.match(/<line data-series="oracle"[^>]*>/)[0];

test('scrolling grows context from 16 to 256 to 1,024 with reversible measured geometry', async () => {
  const app = await start({ hash: '#noise-benchmark', sweep: animationFixture });
  const graphic = app.elements.get('graphic');
  assert.equal(app.elements.get('context-controls').hidden, false);
  assert.deepEqual(app.contextChoices.map(choice => choice.tagName), ['SPAN', 'SPAN', 'SPAN']);
  assert.deepEqual(app.contextChoices.map(choice => choice.dataset.contextSize), ['16', '256', '1024']);
  assert.deepEqual(activeContext(app), ['16']);
  app.scrollScene('noise-benchmark', .1);
  const sixteen = graphic.innerHTML;
  app.scrollScene('noise-benchmark', .9);
  assert.equal(graphic.innerHTML, sixteen, 'The initial comparison holds the 16-row measurement');
  const originalHeading = app.elements.get('headline').innerHTML;
  let previous = sixteen;
  for (const [id, size] of [['noise-benchmark-256', 256], ['noise-benchmark-1024', 1024]]) {
    app.scrollScene(id, 0);
    assert.equal(app.document.body.dataset.scene, id);
    assert.ok(Math.abs(Number(graphic.dataset.contextProgress)) < 1e-10);
    assert.deepEqual(benchmarkCoordinates(graphic.innerHTML), benchmarkCoordinates(previous));
    assert.deepEqual(activeContext(app), [String(size)]);
    assert.doesNotMatch(graphic.innerHTML, /data-tip=/);
    assert.equal(app.elements.get('headline').innerHTML, originalHeading);

    app.scrollScene(id, .325);
    const midwaySvg = graphic.innerHTML, midpoint = benchmarkCoordinates(midwaySvg);
    assert.ok(Math.abs(Number(graphic.dataset.contextProgress) - .5) < 1e-10);
    assert.doesNotMatch(midwaySvg, /data-tip=/, 'Intermediate frames are visual transitions, not recorded measurements');
    assert.equal(app.elements.get('headline').innerHTML, originalHeading);
    assert.equal(app.pendingFrames(), 0, 'A stationary scroll position needs no animation loop');
    app.advance(500);
    assert.equal(graphic.innerHTML, midwaySvg, 'Elapsed time cannot advance the curves');

    app.scrollScene(id, .65);
    const endpoint = graphic.innerHTML, before = benchmarkCoordinates(previous), after = benchmarkCoordinates(endpoint);
    assert.equal(graphic.dataset.contextSize, String(size));
    assert.equal(graphic.dataset.contextProgress, '1');
    assert.equal((endpoint.match(/data-tip=/g) ?? []).length, 195);
    assert.match(app.elements.get('stage-note').textContent, new RegExp(`${size.toLocaleString()} labeled encounters`));
    assert.equal(benchmarkOracle(endpoint), benchmarkOracle(previous));
    for (const model of Object.keys(before)) {
      assert.equal(before[model].length, 65);
      assert.notDeepEqual(before[model], after[model]);
      before[model].forEach(([x, y], index) => {
        assert.equal(midpoint[model][index][0], x);
        assert.equal(after[model][index][0], x);
        assert.ok(Math.abs(midpoint[model][index][1] - (y + after[model][index][1]) / 2) < 1e-9);
      });
    }
    if (size === 1024) {
      assert.match(app.elements.get('headline').innerHTML, /TabICLv2/);
      assert.match(app.elements.get('headline').innerHTML, /random forest/);
      assert.notEqual(app.elements.get('headline').innerHTML, originalHeading);
    }
    app.scrollScene(id, .95);
    assert.equal(graphic.innerHTML, endpoint, 'The settled segment holds the measured endpoint');
    app.scrollScene(id, .325);
    assert.equal(graphic.innerHTML, midwaySvg, 'Reverse scrolling restores exactly the same intermediate geometry');
    assert.equal(app.elements.get('headline').innerHTML, originalHeading);
    app.scrollScene(id, .65);
    assert.equal(graphic.innerHTML, endpoint);
    previous = endpoint;
  }
  app.scrollScene('noise-benchmark', .9);
  assert.equal(graphic.innerHTML, sixteen, 'Returning to 16 rows does not retain a later context size');
  const unchanged = graphic.innerHTML;
  app.contextChoices[2].dispatch('click');
  app.flush();
  assert.equal(graphic.innerHTML, unchanged, 'Context labels are indicators rather than click controls');
  assert.deepEqual(app.errors, []);
});

test('benchmark deep links and keyboard jumps open their own measured context sizes', async () => {
  for (const [id, size] of [['noise-benchmark', 16], ['noise-benchmark-256', 256], ['noise-benchmark-1024', 1024]]) {
    const app = await start({ hash: '#' + id, sweep: animationFixture });
    const graphic = app.elements.get('graphic');
    assert.equal(app.document.body.dataset.scene, id);
    assert.equal(graphic.dataset.contextSize, String(size));
    assert.equal(graphic.dataset.contextProgress, '1');
    assert.deepEqual(activeContext(app), [String(size)]);
    assert.equal((graphic.innerHTML.match(/data-tip=/g) ?? []).length, 195);
    assert.equal(app.pendingFrames(), 0);
    assert.deepEqual(app.errors, []);
  }
  const app = await start({ hash: '#noise-benchmark', sweep: animationFixture });
  for (const id of ['noise-benchmark-256', 'noise-benchmark-1024', 'ts-start']) {
    app.key('ArrowDown');
    assert.equal(app.document.body.dataset.scene, id);
  }
  assert.equal(app.elements.get('context-controls').hidden, true);
  const nextSlide = app.elements.get('graphic').innerHTML;
  app.advance(500);
  assert.equal(app.elements.get('graphic').innerHTML, nextSlide);
  assert.equal(app.pendingFrames(), 0);
  for (const [id, size] of [['noise-benchmark-1024', 1024], ['noise-benchmark-256', 256], ['noise-benchmark', 16]]) {
    app.key('ArrowUp');
    assert.equal(app.document.body.dataset.scene, id);
    assert.equal(app.elements.get('graphic').dataset.contextSize, String(size));
    assert.equal(app.elements.get('graphic').dataset.contextProgress, '1');
  }
  assert.deepEqual(app.errors, []);
});

test('reduced motion shows each context scene at its measured endpoint', async () => {
  for (const options of [{ search: '?motion=reduce' }, { systemReduced: true }]) {
    const app = await start({ hash: '#noise-benchmark', sweep: animationFixture, ...options });
    const graphic = app.elements.get('graphic');
    for (const [id, size] of [['noise-benchmark', 16], ['noise-benchmark-256', 256], ['noise-benchmark-1024', 1024]]) {
      app.scrollScene(id, .1);
      const early = graphic.innerHTML;
      assert.equal(graphic.dataset.contextSize, String(size));
      assert.equal(graphic.dataset.contextProgress, '1');
      assert.equal((early.match(/data-tip=/g) ?? []).length, 195);
      app.scrollScene(id, .9);
      assert.equal(graphic.innerHTML, early);
      assert.equal(app.pendingFrames(), 0);
    }
    assert.deepEqual(app.errors, []);
  }
  const app = await start({ hash: '#noise-benchmark-1024', sweep: animationFixture });
  const graphic = app.elements.get('graphic');
  const endpoint = graphic.innerHTML;
  app.scrollScene('noise-benchmark-1024', .325);
  const midway = graphic.innerHTML;
  app.setReducedMotion(true); app.flush();
  assert.equal(graphic.innerHTML, endpoint);
  assert.equal(graphic.dataset.contextProgress, '1');
  app.setReducedMotion(false); app.flush();
  assert.equal(graphic.innerHTML, midway, 'Restoring motion resumes the state specified by the current scroll position');
  assert.equal(app.pendingFrames(), 0);
  assert.deepEqual(app.errors, []);
});


test('section navigation jumps to complete scenes and tracks keyboard and explorer navigation', async () => {
  const app = await start();
  const chapter = app.elements.get('chapter');
  assert.equal(chapter.value, 'start');
  assert.equal(app.elements.get('scroll-cue').textContent, 'Scroll or use arrow keys');
  const chapterOptions = [...html.matchAll(/<option value="([^"]+)"/g)].map(match => match[1]);
  assert.ok(chapterOptions.includes('performance'));
  assert.ok(!chapterOptions.includes('shuffle'));
  for (const target of ['table', 'performance', 'noise', 'ts-start']) {
    chapter.value = target;
    chapter.dispatch('change');
    app.flush();
    assert.equal(app.document.body.dataset.scene, target);
    assert.equal(chapter.value, target);
    assert.equal(app.context.location.hash, '#' + target);
    assert.equal(app.scrolls.at(-1).behavior, 'smooth');
    assert.ok(Number(app.elements.get('graphic').dataset.phase) >= .8);
  }
  app.key('ArrowUp');
  assert.equal(app.document.body.dataset.scene, 'noise-benchmark-1024');
  assert.equal(chapter.value, 'noise');
  chapter.value = 'explore';
  chapter.dispatch('change');
  app.flush();
  assert.equal(chapter.value, 'explore');
  assert.equal(app.context.location.hash, '#explore');
  chapter.value = 'start';
  chapter.dispatch('change');
  app.flush();
  assert.equal(app.document.body.dataset.scene, 'start');
  assert.deepEqual(app.errors, []);
});
