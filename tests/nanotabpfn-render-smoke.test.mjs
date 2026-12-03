import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
globalThis.katex = createRequire(import.meta.url)('../docs/neural-networks/vendor/katex/katex.min.js');
import { configure, renderScene, renderExplore } from '../docs/nanotabpfn/render.mjs';
import { scenes } from '../docs/nanotabpfn/scenes.mjs';
import { noiseSweepResults } from '../docs/nanotabpfn/data/noise-sweep-results.mjs';
import { contextSweepResults } from '../docs/nanotabpfn/data/context-sweep-results.mjs';
import { contextSweepSummary, blendContextSummaries } from '../docs/nanotabpfn/noise.mjs';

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
    if (scene.view === 'comparison' && phase === 1) actualPrediction(svg, scene.condition, 3);
    checked++;
  }
  assert.equal(checked, scenes.length * 3 + scenes.filter(s => !s.view.startsWith('noise') && !s.view.startsWith('ts') && !['informationFlow'].includes(s.view)).length * 3);
  assert.ok(rasterCalls > 0, 'Canvas strips must actually be exercised');
});

function markedGroup(svg, attribute, value) {
  const match = svg.match(new RegExp(`<g ${attribute}="${value}">([\\s\\S]*?)<\\/g>`));
  assert.ok(match, `${attribute}=${value}: missing group`);
  return match[1];
}

function coordinateRects(fragment) {
  return [...fragment.matchAll(/<rect\b[^>]*data-tip="[^"]* · coordinate \d+: [^"]*"[^>]*\/>/g)].map(m => m[0]);
}

test('label comparisons reveal recorded coordinates, then differences, then the exact prediction', () => {
  for (const scene of scenes.filter(s => s.view === 'comparison')) {
    const phases = [0, .3, .5, 1];
    const renders = phases.map(phase => renderScene(data, scene, phase, false));
    const rows = renders.map(svg => [0, 1, 2].map(i => coordinateRects(markedGroup(svg, 'data-comparison-row', i))));
    assert.deepEqual(rows[0].map(row => row.length), [96, 0, 0]);
    assert.ok(rows[1][1].length > 0 && rows[1][1].length < 96);
    assert.equal(rows[1][2].length, 0, 'Differences wait for the changed vector');
    assert.equal(rows[2][1].length, 96);
    assert.ok(rows[2][2].length > 0 && rows[2][2].length < 96);
    assert.deepEqual(rows[3].map(row => row.length), [96, 96, 96]);

    const original = data.conditions.original.stages.at(-1).embeddings[19][2];
    const changed = data.conditions[scene.condition].stages.at(-1).embeddings[19][2];
    const recorded = [original, changed, original.map((v, i) => changed[i] - v)];
    for (let i = 0; i < 3; i++) {
      for (const phaseRows of rows) {
        assert.deepEqual(phaseRows[i], rows[3][i].slice(0, phaseRows[i].length), 'Reveals preserve exact colors, positions, and coordinate values');
        phaseRows[i].forEach((rect, j) => assert.ok(rect.includes(`coordinate ${j + 1}: ${recorded[i][j].toFixed(5)}`)));
      }
    }
    for (const svg of renders.slice(0, -1)) assert.doesNotMatch(svg, /data-comparison-prediction="changed"/);
    const prediction = markedGroup(renders.at(-1), 'data-comparison-prediction', 'changed');
    actualPrediction(prediction, scene.condition, 3);
    assert.equal(renderScene(data, scene, .5, false), renders[2], 'Backward scrolling restores the same partial reveal');
    assert.equal(renderScene(data, scene, 0, false), renders[0]);

    const explorer = renderExplore(data, { view: 'embeddings', condition: scene.condition, query: 3, mobile: false });
    for (let i = 0; i < 3; i++) assert.equal(markedGroup(explorer, 'data-comparison-row', i), markedGroup(renders.at(-1), 'data-comparison-row', i));
    assert.equal(markedGroup(explorer, 'data-comparison-prediction', 'changed'), prediction);
  }
});

test('changed head output is revealed only after its attention bars reach their measured lengths', () => {
  const scene = scenes.find(s => s.view === 'attentionComparison');
  const phases = [0, .3, .5, .65, 1];
  const renders = phases.map(phase => renderScene(data, scene, phase, false));
  const output = renders.map(svg => coordinateRects(markedGroup(svg, 'data-attention-output', 'changed')));
  const bars = renders.map(svg => [...svg.matchAll(/<rect\b[^>]*data-attention-condition="changed"[^>]*\/>/g)].map(m => m[0]));
  const width = rect => Number(rect.match(/\bwidth="([^"]+)"/)[1]);
  assert.ok(bars.every(values => values.length === 16));
  assert.ok(bars[0].every(rect => width(rect) === 0));
  assert.deepEqual(output.slice(0, 3).map(values => values.length), [0, 0, 0]);
  assert.ok(output[3].length > 0 && output[3].length < 24);
  assert.equal(output[4].length, 24);
  assert.deepEqual(bars[3], bars[4], 'Every source weight is complete before head-output coordinates appear');
  for (const rects of output) assert.deepEqual(rects, output[4].slice(0, rects.length));
  for (const rects of bars.slice(0, 3)) for (const rect of rects) assert.doesNotMatch(rect, /data-tip=/, 'Growing bars must not report endpoint values');

  const attention = data.conditions[scene.condition].stages.find(s => s.id === 'block3-row').attention;
  const weights = attention.weights[2][0][19], values = attention.values[2][0];
  const expected = values[0].map((_, k) => weights.reduce((sum, weight, i) => sum + weight * values[i][k], 0));
  output[4].forEach((rect, i) => assert.ok(rect.includes(`coordinate ${i + 1}: ${expected[i].toFixed(5)}`)));
  const scales = bars[4].map((rect, i) => width(rect) / weights[i]);
  assert.ok(scales.every(scale => Math.abs(scale - scales[0]) < 1e-9), 'Completed bars retain the exact relative source weights');
  assert.equal(renderScene(data, scene, .3, false), renders[1]);
  assert.equal(renderScene(data, scene, 1, false), renders[4]);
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

test('the context sweep plots all measured counts and recomputes means from the paired runs', () => {
  const scene = scenes.find(s => s.id === 'noise-benchmark'), benchmark = contextSweepResults;
  assert.match(scene.note, /All models: 16 labeled encounters/);
  assert.deepEqual(benchmark.metadata.context_sizes,[16,256,1024]);
  assert.equal(benchmark.metadata.n_test, 2000);
  const counts = Array.from({length:65},(_,i)=>i);
  assert.deepEqual(benchmark.metadata.noise_counts, counts);
  assert.equal(benchmark.metadata.seeds.length, 12);
  assert.equal(benchmark.summary.length,3*3*65);
  assert.equal(benchmark.records.length,3*3*65*12);
  const widths = {},colors={},axes=[];
  for(const n_context of benchmark.metadata.context_sizes){
    const svg=renderScene(data,{...scene,contextSize:n_context},1,false);
    validSvg(svg,`noise benchmark/context ${n_context}`);
    assert.match(svg, /data-series="oracle"[^>]+stroke-dasharray=/);
    assert.ok(svg.includes('>0.50</text>'));
    axes.push([...svg.matchAll(/<line\b[^>]*>/g)].map(m=>m[0]));
    for (const model of ['nanotabpfn', 'tabicl_v2', 'random_forest']) {
      const path = svg.match(new RegExp(`<path data-series="${model}" d="([^"]+)"[^>]+stroke="([^"]+)" stroke-width="([^"]+)"`));
      assert.ok(path, model);
      assert.equal((path[1].match(/[ML]/g)||[]).length,65);
      colors[model]=path[2];widths[model] = Number(path[3]);
      for (const n_noise of counts) {
        const rows = benchmark.records.filter(r => r.model === model && r.n_context===n_context && r.n_noise === n_noise);
        assert.equal(rows.length, 12);
        assert.deepEqual(rows.map(r=>r.seed).sort((a,b)=>a-b), benchmark.metadata.seeds);
        const mean = rows.reduce((sum,r)=>sum+r.auc,0)/rows.length;
        const summary = benchmark.summary.find(r=>r.model===model && r.n_context===n_context && r.n_noise===n_noise);
        assert.ok(Math.abs(mean-summary.mean_auc)<1e-12);
        assert.equal(summary.n_seeds,12);
        assert.ok(svg.includes(`${n_context.toLocaleString()} context rows · ${n_noise} noise columns · mean ROC AUC ${mean.toFixed(4)}`));
        if (mean < .5) assert.ok(svg.includes(`data-below-axis="${model}"`));
        if(n_context===16){
          const original=noiseSweepResults.summary.find(r=>r.model===model&&r.n_noise===n_noise);
          assert.equal(summary.mean_auc,original.mean_auc,'The original sixteen-context benchmark remains unchanged');
        }
      }
    }
  }
  assert.deepEqual(axes[0],axes[1],'All context sizes share the same axes and oracle');
  assert.deepEqual(axes[0],axes[2]);
  assert.deepEqual(colors,{nanotabpfn:'#6990af',tabicl_v2:'#234e70',random_forest:'#a54f32'});
  assert.ok(widths.tabicl_v2 > widths.nanotabpfn);
  assert.ok(widths.random_forest > widths.nanotabpfn);
});

test('context interpolation joins recorded endpoints while suppressing intermediate measurement tooltips',()=>{
  const scene=scenes.find(s=>s.id==='noise-benchmark');
  const from=contextSweepSummary(contextSweepResults,16),to=contextSweepSummary(contextSweepResults,1024);
  assert.equal(from.length,195);assert.equal(to.length,195);
  assert.deepEqual(blendContextSummaries(from,to,1),to);
  const first=blendContextSummaries(from,to,0),mid=blendContextSummaries(from,to,.5);
  for(const row of mid){
    const a=from.find(r=>r.model===row.model&&r.n_noise===row.n_noise),b=to.find(r=>r.model===row.model&&r.n_noise===row.n_noise);
    assert.ok(Math.abs(row.mean_auc-(a.mean_auc+b.mean_auc)/2)<1e-12);
    assert.equal(first.find(r=>r.model===row.model&&r.n_noise===row.n_noise).mean_auc,a.mean_auc);
  }
  const geometry=svg=>[...svg.matchAll(/<path data-series="(?:nanotabpfn|tabicl_v2|random_forest)" d="([^"]+)"/g)].map(m=>m[1]);
  const initial=renderScene(data,{...scene,contextSize:16},1,false);
  const atStart=renderScene(data,{...scene,contextSize:1024,contextFrom:from,contextProgress:0},1,false);
  assert.deepEqual(geometry(atStart),geometry(initial));
  const halfway=renderScene(data,{...scene,contextSize:1024,contextFrom:from,contextProgress:.5},1,false);
  validSvg(halfway,'context transition');assert.doesNotMatch(halfway,/data-tip=/);
  const end=renderScene(data,{...scene,contextSize:1024,contextFrom:from,contextProgress:1},1,false);
  const measured=renderScene(data,{...scene,contextSize:1024},1,false);
  assert.equal(end,measured);
  assert.equal((end.match(/data-tip=/g)??[]).length,195);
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
