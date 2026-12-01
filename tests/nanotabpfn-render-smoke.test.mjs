import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
globalThis.katex = createRequire(import.meta.url)('../docs/neural-networks/vendor/katex/katex.min.js');
import { configure, renderScene, renderExplore } from '../docs/nanotabpfn/render.mjs';
import { scenes } from '../docs/nanotabpfn/scenes.mjs';
import { bearComparisonResults } from '../docs/tabular-foundation-models/bear-comparison-results.mjs';

const root = new URL('../', import.meta.url);
const data = JSON.parse(await readFile(new URL('docs/nanotabpfn/data/nano-traces.json', root), 'utf8'));
data.noise = JSON.parse(await readFile(new URL('docs/nanotabpfn/data/noise-traces.json', root), 'utf8'));
let rasterCalls = 0;

// This checks renderer execution and generated numbers, not browser layout.
// Only the small canvas API used to turn a vector into a raster strip is stubbed.
globalThis.document = {
  createElement(name) {
    assert.equal(name, 'canvas');
    const canvas = {
      width: 0, height: 0,
      getContext(kind) {
        assert.equal(kind, '2d');
        return {
          createImageData(width, height) {
            assert.ok(Number.isInteger(width) && width > 0);
            assert.equal(height, 1);
            return {
              width, height,
              data: {
                set(pixel, offset) {
                  assert.equal(pixel.length, 4);
                  assert.ok(Number.isInteger(offset) && offset >= 0 && offset < width * 4);
                  pixel.forEach(channel => {
                    assert.ok(Number.isFinite(channel));
                    assert.ok(channel >= 0 && channel <= 255);
                  });
                },
              },
            };
          },
          putImageData(image, x, y) {
            assert.equal(image.width, canvas.width);
            assert.equal(image.height, canvas.height);
            assert.equal(x, 0);
            assert.equal(y, 0);
          },
        };
      },
      toDataURL() {
        rasterCalls++;
        return 'data:image/png;base64,iVBORw0KGgo=';
      },
    };
    return canvas;
  },
};
configure(data);

function validSvg(fragment, label) {
  assert.ok(fragment.startsWith('<title>'), `${label}: missing accessible title`);
  assert.match(fragment, /<(?:rect|line|path|image|text)\b/, `${label}: empty drawing`);
  assert.doesNotMatch(fragment, /\b(?:NaN|undefined|Infinity)\b/, `${label}: invalid generated value`);
  // KaTeX embeds its own SVG using CSS units; validate our quantitative geometry separately.
  const drawing = fragment.replace(/<foreignObject\b[\s\S]*?<\/foreignObject>/g, '');
  const numeric = /\b(x|y|x1|x2|y1|y2|cx|cy|r|width|height|rx|ry|opacity|stroke-width|font-size|markerWidth|markerHeight|refX|refY)="([^"]*)"/g;
  for (const [, attribute, value] of drawing.matchAll(numeric)) {
    assert.notEqual(value, '', `${label}: empty ${attribute}`);
    assert.ok(Number.isFinite(Number(value)), `${label}: nonfinite ${attribute}=${value}`);
    if (['width', 'height', 'r', 'rx', 'ry', 'stroke-width'].includes(attribute)) {
      assert.ok(Number(value) >= 0, `${label}: negative ${attribute}`);
    }
    if (attribute === 'opacity') assert.ok(Number(value) >= 0 && Number(value) <= 1);
  }
  for (const [, path] of drawing.matchAll(/\bd="([^"]*)"/g)) {
    assert.match(path, /^[MmLlHhVvCcSsQqTtAaZz\d\s.,+eE-]+$/, `${label}: invalid path data`);
    for (const number of path.matchAll(/[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:e[-+]?\d+)?/gi)) {
      assert.ok(Number.isFinite(Number(number[0])), `${label}: nonfinite path coordinate`);
    }
  }
}

function actualPrediction(fragment, condition, query) {
  const expected = `${(data.conditions[condition].probabilities[query][1] * 100).toFixed(1)}%`;
  const text = [...fragment.matchAll(/<text\b[^>]*>([^<]*)<\/text>/g)].map(m => m[1]);
  assert.ok(text.includes(expected), `${condition}/query ${query}: missing actual prediction ${expected}`);
}

test('every story scene renders at start, middle, and end; existing scenes also keep mobile geometry', () => {
  let checked = 0;
  for (const mobile of [false, true]) for (const phase of [0, 0.5, 1]) for (const scene of scenes) {
    if (mobile && (scene.view.startsWith('noise') || scene.view.startsWith('ts') || ['informationFlow'].includes(scene.view))) continue;
    const svg = renderScene(data, scene, phase, mobile);
    validSvg(svg, `${scene.id}/phase ${phase}/mobile ${mobile}`);
    if (scene.view === 'comparison') actualPrediction(svg, scene.condition, 3);
    checked++;
  }
  assert.equal(checked, scenes.length * 3 + scenes.filter(s => !s.view.startsWith('noise') && !s.view.startsWith('ts') && !['informationFlow'].includes(s.view)).length * 3);
  assert.ok(rasterCalls > 0, 'Canvas strips must actually be exercised');
});

test('every explorer condition, view, query, block, and head renders in both geometries', () => {
  let checked = 0;
  for (const mobile of [false, true]) for (const condition of Object.keys(data.conditions)) {
    for (const view of ['embeddings', 'attention', 'values']) for (let query = 0; query < 4; query++) {
      for (let block = 0; block < 3; block++) for (let head = 0; head < 4; head++) {
        const options = { mobile, condition, view, query, block, head };
        const svg = renderExplore(data, options);
        validSvg(svg, JSON.stringify(options));
        if (view === 'embeddings') actualPrediction(svg, condition, query);
        checked++;
      }
    }
  }
  assert.equal(checked, 2 * 4 * 3 * 4 * 3 * 4);
});


test('the question and reveal follow the encoding scene and use real attention outputs', () => {
  const index = scenes.findIndex(s => s.id === 'embed');
  assert.deepEqual(scenes.slice(index + 1, index + 4).map(s => s.id), ['same-value', 'same-value-answer', 'features']);
  const answer = renderScene(data, scenes[index + 2], 1, false);
  for (const label of ['Context 4', 'Context 5', 'Query 1', 'Query 2', 'Before attention', 'After feature attention']) assert.ok(answer.includes(label));
  const feature = data.conditions.original.stages.find(s => s.id === 'block1-feature');
  for (const row of [3, 4, 16, 17]) assert.ok(answer.includes(`after feature attention · coordinate 1: ${feature.embeddings[row][0][0].toFixed(5)}`));
});

test('the larger-model comparison preserves the measured means and distinguishes its sample size', () => {
  const index = scenes.findIndex(s => s.id === 'noise-performance');
  const scene = scenes[index + 1], benchmark = bearComparisonResults;
  assert.equal(scene.id, 'noise-benchmark');
  assert.match(scene.caption, /Separate benchmark: 8,000 labeled encounters/);
  assert.match(scenes[index].note, /16 context rows/);
  assert.equal(benchmark.metadata.n_train, 8000);
  assert.equal(benchmark.metadata.n_test, 2000);
  assert.equal(benchmark.metadata.n_noise, 10);
  const svg = renderScene(data, scene, 1, false);
  for (const model of ['tabicl_v2', 'random_forest']) for (const id of ['signal_only', 'continuous_noise']) {
    const rows = benchmark.records.filter(r => r.model === model && r.id === id);
    assert.equal(rows.length, 12);
    assert.deepEqual(rows.map(r => r.seed).sort((a,b) => a-b), benchmark.metadata.seeds);
    assert.ok(rows.every(r => r.n_train === 8000 && r.n_test === 2000 && r.n_features === (id === 'signal_only' ? 2 : 12)));
    const mean = rows.reduce((sum, r) => sum + r.auc, 0) / rows.length;
    const summary = benchmark.cases.find(r => r.model === model && r.id === id);
    assert.ok(Math.abs(mean - summary.mean_auc) < 1e-12);
    assert.ok(svg.includes(`mean ROC AUC ${mean.toFixed(6)}`));
    assert.ok(svg.includes(`>${mean.toFixed(3)}</text>`));
  }
});

test('the attention table exposes all 20 rows and only same-column context sources', () => {
  const scene = scenes.find(s => s.id === 'rows');
  for (const reader of [0, 5, 19]) for (const column of [0, 1, 2]) {
    const svg = renderScene(data, { ...scene, reader, column }, 1, false);
    const cells = [...svg.matchAll(/<g data-row-reader="(\d+)" data-row-column="(\d+)"([^>]*)>/g)];
    assert.equal(cells.length, 60);
    const sources = cells.filter(m => m[3].includes('data-attention-source="true"'));
    assert.equal(sources.length, 16);
    assert.ok(sources.every(m => Number(m[1]) < 16 && Number(m[2]) === column));
    const selected = cells.filter(m => m[3].includes('data-selected-reader="true"'));
    assert.equal(selected.length, 1);
    assert.equal(Number(selected[0][1]), reader);
    assert.equal(Number(selected[0][2]), column);
    assert.equal(selected[0][3].includes('data-attention-source="true"'), reader < 16);
    assert.ok(svg.includes('Cell labels shown; attention uses updated vectors.'));
  }
});

test('the time table exposes the correct sources for every cell in both directions', () => {
  const scene = scenes.find(s => s.id === 'ts-time');
  for (const axis of ['rows', 'columns']) for (let reader = 0; reader < 8; reader++) for (let column = 0; column < 7; column++) {
    const svg = renderScene(data, { ...scene, axis, reader, column }, 1, false);
    const cells = [...svg.matchAll(/<g data-ts-row="(\d+)" data-ts-column="(\d+)"([^>]*)>/g)];
    assert.equal(cells.length, 56);
    const sources = cells.filter(m => m[3].includes('data-ts-source="true"'));
    assert.equal(sources.length, axis === 'rows' ? 6 : 7);
    assert.ok(sources.every(m => axis === 'rows' ? Number(m[1]) < 6 && Number(m[2]) === column : Number(m[1]) === reader));
    const selected = cells.filter(m => m[3].includes('data-ts-reader="true"'));
    assert.equal(selected.length, 1);
    assert.equal(Number(selected[0][1]), reader);
    assert.equal(Number(selected[0][2]), column);
    assert.equal(selected[0][3].includes('data-ts-source="true"'), axis === 'columns' || reader < 6);
  }
});
