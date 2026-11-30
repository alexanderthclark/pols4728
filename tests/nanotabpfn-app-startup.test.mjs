import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const root = new URL('../', import.meta.url);
const [html, data] = await Promise.all([
  readFile(new URL('docs/nanotabpfn/index.html', root), 'utf8'),
  readFile(new URL('docs/nanotabpfn/data/nano-traces.json', root), 'utf8').then(JSON.parse),
]);
const source = (await Promise.all(['math', 'scenes', 'render', 'app'].map(name =>
  readFile(new URL(`docs/nanotabpfn/${name}.mjs`, root), 'utf8'))))
  .map(js => js.replace(/^import[^\n]+\n/gm, '').replace(/\bexport (?=const |function )/g, '')).join('\n');
async function start({ denyHistory = false, hash = '' } = {}) {
  const markup = html;
  const elements = new Map(), anchors = [], tabs = [], frames = [], errors = [], events = new Map();
  let historyCalls = 0, fetchCalls = 0, blobCalls = 0;
  const location = { hash };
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
      showModal() { this.open = true; },
      close() { this.open = false; },
      scrollIntoView() { context.scrollY = elements.get('story').offsetHeight; },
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
    document, location, innerHeight: 800, innerWidth: 1400, scrollY: 0, Blob, atob,
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    addEventListener(name, fn) {
      if (!events.has(name)) events.set(name, []);
      events.get(name).push(fn);
    },
    requestAnimationFrame: fn => frames.push(fn),
    scrollTo({ top }) { context.scrollY = top; for (const fn of events.get('scroll') ?? []) fn(); },
    history: {
      replaceState(_state, _title, value) {
        historyCalls++;
        if (denyHistory) throw new DOMException('History URL change denied for this file preview', 'SecurityError');
        location.hash = value;
      },
    },
    fetch: async () => { fetchCalls++; return { ok: true, json: async () => data }; },
    URL: { createObjectURL: () => `blob:test-${++blobCalls}` },
    console: { error: e => errors.push(e), warn: e => errors.push(e) },
  });
  await vm.runInContext(`(async()=>{${source}\n})()`, context);
  function flush() { while (frames.length) frames.shift()(); }
  flush();
  return {
    elements, document, context, tabs, errors, anchors, flush,
    counts: () => ({ historyCalls, fetchCalls, blobCalls }),
    key(key) { for (const fn of events.get('keydown') ?? []) fn({ key, preventDefault() {} }); flush(); },
  };
}

test('hosted app initializes the real scene and explorer after loading the recorded data', async () => {
  const app = await start();
  assert.deepEqual(app.errors, []);
  assert.equal(app.document.body.dataset.ready, 'true');
  assert.equal(app.document.body.dataset.scene, 'start');
  assert.ok(app.elements.get('graphic').innerHTML.includes('<path'));
  assert.ok(app.elements.get('explorer').innerHTML.includes('27.6%'));
  assert.equal(app.counts().fetchCalls, 1);
  assert.equal(app.context.location.hash, '#start');
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'table');
});

test('hosted app stays interactive when its environment rejects history updates', async () => {
  const app = await start({ denyHistory: true });
  assert.deepEqual(app.errors, []);
  assert.equal(app.document.body.dataset.ready, 'true');
  assert.ok(app.elements.get('graphic').innerHTML.includes('<path'));
  assert.equal(app.counts().fetchCalls, 1);
  assert.equal(app.counts().blobCalls, 0);
  assert.equal(app.counts().historyCalls, 1);
  app.key('ArrowDown');
  assert.equal(app.document.body.dataset.scene, 'table');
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
});
