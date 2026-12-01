import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { scenes } from '../docs/nanotabpfn/scenes.mjs';
const katex = createRequire(import.meta.url)('../docs/neural-networks/vendor/katex/katex.min.js');

const root = new URL('../', import.meta.url);
const [html, data, noise] = await Promise.all([
  readFile(new URL('docs/nanotabpfn/index.html', root), 'utf8'),
  readFile(new URL('docs/nanotabpfn/data/nano-traces.json', root), 'utf8').then(JSON.parse),
  readFile(new URL('docs/nanotabpfn/data/noise-traces.json', root), 'utf8').then(JSON.parse),
]);
const modulePaths = ['docs/nanotabpfn/data/noise-sweep-results.mjs', ...['math', 'scenes', 'noise', 'timeseries', 'residual', 'render', 'app'].map(name => `docs/nanotabpfn/${name}.mjs`)];
const source = (await Promise.all(modulePaths.map(path => readFile(new URL(path, root), 'utf8'))))
  .map(js => js.replace(/^import[^\n]+\n/gm, '').replace(/\bexport (?=const |function )/g, '')).join('\n');
async function start({ denyHistory = false, hash = '', search = '', systemReduced = false } = {}) {
  const markup = html;
  const elements = new Map(), anchors = [], tabs = [], frames = [], errors = [], events = new Map(), scrolls = [];
  let historyCalls = 0, fetchCalls = 0, blobCalls = 0;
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
      scrollIntoView(options) { scrolls.push(options); context.scrollY = elements.get('story').offsetHeight; },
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
    document, location, katex, innerHeight: 800, innerWidth: 1400, scrollY: 0, Blob, atob, URLSearchParams,
    matchMedia: query => ({ matches: query.includes('prefers-reduced-motion') && systemReduced, addEventListener() {} }),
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
  function flush() { while (frames.length) frames.shift()(); }
  flush();
  return {
    elements, document, context, tabs, errors, anchors, scrolls, flush,
    counts: () => ({ historyCalls, fetchCalls, blobCalls }),
    key(key) { for (const fn of events.get('keydown') ?? []) fn({ key, preventDefault() {} }); flush(); },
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
  const app = await start({ denyHistory: true, hash: '#zero-vector' });
  assert.deepEqual(app.errors, []);
  assert.equal(app.document.body.dataset.ready, 'true');
  assert.equal(app.document.body.dataset.scene, 'zero-vector');
  assert.ok(app.elements.get('graphic').innerHTML.includes('15.8%'));
  const legacy = await start({ hash: '#row-matrices' });
  assert.deepEqual(legacy.errors, []);
  assert.equal(legacy.document.body.dataset.scene, 'rows');
  assert.equal(legacy.context.location.hash, '#rows');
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
