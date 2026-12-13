// Run with: node --test tests/what-models-learn.test.mjs
import test, {after} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {attentionChapter, attentionExample, alternativeAttention} from '../docs/what-models-learn/attention.mjs';
import {
  DIRECTIONS, encode, simpleDecode, reconstructionLoss, sparsityTradeoff,
  TOY_CODE, TOY_RESIDUAL, TOY_RECONSTRUCTION, TOY_ACTIVATION, ONE_FEATURE_CODE,
  representationChapter, saeChapter
} from '../docs/what-models-learn/representations.mjs';
import {
  lossSample, squaredLoss, absoluteLoss, bearRows, signal, noiseSample,
  interpolatingRule, residualToy, residualSlope, recapChapter
} from '../docs/what-models-learn/recap.mjs';
import {probeToy, evidenceChapter} from '../docs/what-models-learn/evidence.mjs';

const require = createRequire(import.meta.url);
const katex = require('../docs/attention/vendor/katex/katex.min.js');
const previousKatex = globalThis.katex;
globalThis.katex = katex;
after(() => {
  if (previousKatex === undefined) delete globalThis.katex;
  else globalThis.katex = previousKatex;
});

function near(actual, expected, message = '', tolerance = 1e-12) {
  assert.ok(Number.isFinite(actual), `${message}: expected a finite value, received ${actual}`);
  assert.ok(Math.abs(actual - expected) <= tolerance, `${message}: expected ${expected}, received ${actual}`);
}
function nearVector(actual, expected, message = '') {
  assert.equal(actual.length, expected.length, `${message}: vector length`);
  actual.forEach((v, i) => near(v, expected[i], `${message}[${i}]`));
}
const dot = (a, b) => a.reduce((total, value, i) => total + value * b[i], 0);
const l1 = values => values.reduce((total, value) => total + Math.abs(value), 0);

test('fixed attention weights can yield larger or negative contributions', () => {
  const positive = attentionExample(10);
  const negative = attentionExample(-10);
  nearVector(positive.weights, [.8, .2], 'attention');
  near(positive.weights.reduce((a, b) => a + b, 0), 1, 'attention sum');
  nearVector(positive.contributions, [.8, 2], 'positive contributions');
  near(positive.score, 2.8, 'positive readout');
  nearVector(negative.weights, positive.weights, 'weights remain fixed');
  nearVector(negative.contributions, [.8, -2], 'signed contributions');
  near(negative.score, -1.2, 'negative readout');
  near(attentionExample(0).score, .8, 'zero projected value');
});

test('distinct attention maps preserve the scalar mixture along the whole path', () => {
  nearVector(alternativeAttention(0).weights, [.1, .8, .1], 'initial map');
  nearVector(alternativeAttention(1).weights, [.45, .1, .45], 'alternative map');
  for (let i = 0; i <= 100; i++) {
    const state = alternativeAttention(i / 100);
    assert.ok(state.weights.every(a => a >= 0), 'attention is nonnegative');
    near(state.weights.reduce((a, b) => a + b, 0), 1, 'attention sum');
    near(dot(state.weights, state.values), 1, 'weighted mixture');
    near(state.aggregate, 1, 'reported mixture');
  }
});

test('the three dictionary directions have unit norm and pairwise inner product -1/2', () => {
  DIRECTIONS.forEach((direction, i) => {
    near(dot(direction, direction), 1, `direction ${i} norm`);
    DIRECTIONS.slice(i + 1).forEach(other => near(dot(direction, other), -.5, 'cross-projection'));
  });
});

test('the simple decoder exactly recovers every nonnegative one-active code', () => {
  for (const amplitude of [0, .15, .8, 2]) {
    for (let active = 0; active < DIRECTIONS.length; active++) {
      const code = DIRECTIONS.map((_, i) => i === active ? amplitude : 0);
      nearVector(simpleDecode(encode(code)), code, `single feature ${active} at ${amplitude}`);
    }
  }
});

test('dense codes can collide and coactive features interfere with this decoder', () => {
  nearVector(encode([1, 1, 1]), [0, 0], 'dense cancellation');
  nearVector(encode([1, 1, 1]), encode([0, 0, 0]), 'collision with the empty code');
  nearVector(simpleDecode(encode([.4, .8, .2])), [0, .5, 0], 'interference example');
});

test('the SAE reconstruction leaves the displayed residual and squared error', () => {
  nearVector(encode(TOY_CODE), TOY_RECONSTRUCTION, 'decoded reconstruction');
  nearVector(TOY_ACTIVATION.map((value, i) => value - TOY_RECONSTRUCTION[i]), [.15, .1], 'residual');
  near(dot(TOY_RESIDUAL, TOY_RESIDUAL), .0325, 'squared residual norm');
  near(reconstructionLoss(TOY_ACTIVATION, TOY_CODE), .0325, 'reconstruction loss');
  near(reconstructionLoss(TOY_RECONSTRUCTION, TOY_CODE), 0, 'exact reconstruction');
});

test('increasing the sparsity penalty reverses the ranking of the two fixed codes', () => {
  const low = sparsityTradeoff(.05);
  const high = sparsityTradeoff(.45);
  assert.ok(low[0].total < low[1].total, 'two-active code wins at the initial penalty');
  assert.ok(high[1].total < high[0].total, 'one-active code wins at the final penalty');
  for (let i = 0; i < 2; i++) {
    near(low[i].reconstruction, high[i].reconstruction, 'fixed reconstruction error');
    near(low[i].total, low[i].reconstruction + low[i].sparsity, 'loss decomposition');
  }
  const crossing = (low[1].reconstruction - low[0].reconstruction) / (l1(TOY_CODE) - l1(ONE_FEATURE_CODE));
  assert.ok(crossing > .05 && crossing < .45, 'ranking changes within the animated interval');
  const tied = sparsityTradeoff(crossing);
  near(tied[0].total, tied[1].total, 'loss at the crossing');
});

test('squared and absolute loss select the displayed mean and median', () => {
  near(lossSample.reduce((a, b) => a + b, 0) / lossSample.length, 2, 'sample mean');
  near(squaredLoss(2), 3, 'minimum squared loss');
  near(absoluteLoss(1), 1, 'minimum absolute loss');
  for (const prediction of [-1, 0, .5, 1, 1.5, 2, 3, 5, 7]) {
    near(squaredLoss(prediction) - squaredLoss(2), (prediction - 2) ** 2, 'squared-loss excess');
    assert.ok(absoluteLoss(prediction) >= absoluteLoss(1), 'the median minimizes absolute loss');
  }
});

test('the product coordinate preserves the bear example truth table and probabilities', () => {
  assert.equal(bearRows.length, 4);
  const highProbability = 1 / (1 + Math.exp(-1));
  for (const {B, A, BA, p} of bearRows) {
    assert.equal(BA, B * A, 'product coordinate');
    assert.equal(1 - B - A + 2 * BA, Number(B === A), 'matching indicator identity');
    near(p, B === A ? highProbability : 1 - highProbability, 'conditional probability');
  }
});

test('the flexible rule interpolates observed outcomes, including their noise', () => {
  for (const {x, y} of noiseSample) {
    near(interpolatingRule(x), y, `interpolation at x=${x}`);
    assert.ok(Math.abs(interpolatingRule(x) - signal(x)) > .05, 'interpolating does not recover the generating mean');
  }
});

test('the displayed residual slope satisfies the least-squares moment condition', () => {
  near(residualSlope, .76, 'residual regression slope');
  const moment = residualToy.d.reduce((sum, d, i) => sum + d * (residualToy.y[i] - residualSlope * d), 0);
  near(moment, 0, 'residual regression moment');
});

test('speaker interventions change the probe while stance interventions change the model output', () => {
  const baseline = probeToy(.7, 1);
  for (const speaker of [0, .25, 1]) {
    const changed = probeToy(.7, speaker);
    near(changed.prediction, baseline.prediction, 'model output is independent of speaker');
    near(changed.probe, speaker, 'speaker is recoverable by the probe');
  }
  const changedStance = probeToy(.2, 1);
  near(changedStance.prediction - baseline.prediction, -.5, 'stance intervention effect');
  near(changedStance.probe, baseline.probe, 'probe is unchanged by stance');
});

const layouts = [
  {mobile: false, reducedMotion: false, width: 720, height: 480},
  {mobile: true, reducedMotion: false, width: 420, height: 400}
];
for (const chapter of [recapChapter, attentionChapter, representationChapter, saeChapter, evidenceChapter]) {
  test(`${chapter.label}: strict KaTeX and finite, reversible SVG in both layouts`, () => {
    for (const scene of chapter.scenes) {
      if (scene.formula) {
        assert.doesNotThrow(() => katex.renderToString(scene.formula, {
          displayMode: true, throwOnError: true, strict: 'error'
        }), `${scene.id}: scene equation`);
      }
      for (const ctx of layouts) {
        const description = `${scene.id} (${ctx.mobile ? 'mobile' : 'desktop'})`;
        const finalFrame = scene.draw(1, ctx);
        for (const phase of [0, .3, 1]) {
          // SVG math calls the shared helper, which also renders KaTeX strictly.
          let svg;
          assert.doesNotThrow(() => { svg = scene.draw(phase, ctx); }, `${description} at t=${phase}`);
          assert.equal(typeof svg, 'string', `${description}: SVG string`);
          assert.match(svg, /<(?:g|path|line|rect|circle|text|foreignObject)\b/, `${description}: nonempty geometry`);
          assert.doesNotMatch(svg, /\b(?:NaN|Infinity|undefined)\b/, `${description}: invalid numeric output`);
          assert.doesNotMatch(svg, /class="(?:math-fallback|katex-error)"/, `${description}: math must render`);
        }
        assert.equal(scene.draw(1, ctx), finalFrame, `${description}: returning to the same phase reproduces the frame`);
      }
    }
  });
}
