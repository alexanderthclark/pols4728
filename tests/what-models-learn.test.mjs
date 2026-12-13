// Run with: node --test tests/what-models-learn.test.mjs
import test, {after} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {attentionChapter, attentionExample, alternativeAttention, sensitivityExample, seedAttentionMaps} from '../docs/what-models-learn/attention.mjs';
import {
  DIRECTIONS, encode, simpleDecode, superpositionRisk, reconstructionLoss, sparsityTradeoff,
  TOY_CODE, TOY_RESIDUAL, TOY_RECONSTRUCTION, TOY_ACTIVATION, ONE_FEATURE_CODE,
  representationChapter, saeChapter
} from '../docs/what-models-learn/representations.mjs';
import {
  lossSample, squaredLoss, absoluteLoss, bearRows, signal, noiseSample,
  interpolatingRule, residualToy, residualSlope, recapChapter,
  optimizationSample, optimalSlope, optimizationLoss, bernoulliLogLoss,
  binaryEntropy, correlatedShap, reluBottleneck, minShap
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

test('the lecture retains all nine requested big ideas in the instructor’s order', () => {
  const expected = [
    'Machine learning is optimization',
    'Optimization requires value judgments',
    'Optimization has negative side effects',
    'Optimization has positive side effects',
    'Interpretability is in the eye of the beholder',
    'Good deep learning algorithms find good embeddings',
    'Fancy algorithms still need hints',
    'Causal ML is war against overfitting and regularization bias',
    "Double ML isn't very ML after you're done residualizing"
  ];
  const first = recapChapter.scenes.filter((scene, index, scenes) =>
    !scenes.slice(0, index).some(previous => previous.ideaNumber === scene.ideaNumber));
  assert.deepEqual(first.map(scene => scene.ideaNumber), [1,2,3,4,5,6,7,8,9]);
  assert.deepEqual(first.map(scene => scene.ideaTitle), expected);
  first.forEach((scene, index) => {
    assert.ok(scene.title.includes(expected[index]), `Idea ${index+1} must be a visible scene heading`);
    assert.ok(scene.notes?.length, `Idea ${index+1} needs a developed reading explanation`);
  });
  const numbers = recapChapter.scenes.map(scene => scene.ideaNumber);
  assert.deepEqual(numbers, [...numbers].sort((a,b) => a-b), 'Continuation scenes preserve the chapter order');
});

test('every teaching scene has a unique anchor and appears in both entry points', () => {
  const scenes = [recapChapter, attentionChapter, representationChapter, saeChapter, evidenceChapter].flatMap(chapter => chapter.scenes);
  assert.equal(new Set(scenes.map(scene => scene.id)).size, scenes.length);
  const index = readFileSync(new URL('../docs/what-models-learn/index.html', import.meta.url), 'utf8');
  const reading = readFileSync(new URL('../docs/what-models-learn/reading.html', import.meta.url), 'utf8');
  for (const scene of scenes) {
    assert.ok(index.includes(`id="scene-${scene.id}"`), `Scroll anchor missing for ${scene.id}`);
    assert.ok(reading.includes(`id="reading-${scene.id}"`), `Reading explanation missing for ${scene.id}`);
  }
  for (const html of [index, reading]) assert.match(html, /<meta name="robots" content="noindex">/);
  assert.equal((index.match(/class="idea-list"/g)||[]).length, 1);
});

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

test('the attention debate develops both objections and all four proposed tests', () => {
  const scenes = attentionChapter.scenes;
  assert.equal(scenes[0].debateRole, 'framing');
  assert.match(scenes[0].body, /Attention is not Explanation/);
  assert.match(scenes[0].body, /Attention is not not Explanation/);
  assert.match(scenes[0].detail, /Jain & Wallace/);
  assert.match(scenes[0].detail, /Wiegreffe & Pinter/);
  for (const role of ['jain-diagnostics','jain-counterfactuals','not-primitive','nonexclusivity','synthesis']) {
    assert.ok(scenes.some(scene => scene.debateRole === role), `Missing argument: ${role}`);
  }
  const experiments = scenes.filter(scene => scene.debateRole === 'alternative-test');
  assert.deepEqual(experiments.map(scene => scene.testNumber), [1,2,3,4]);
  experiments.forEach(scene => assert.ok(scene.notes?.length, `${scene.id} needs a developed experimental explanation`));
});

test('the sensitivity example distinguishes weights from exact derivatives and ablation effects', () => {
  const {weights, valueMultipliers, gradients, zeroAblation} = sensitivityExample;
  const score = x => dot(weights, x.map((value,j) => value * valueMultipliers[j]));
  const baseline = score([1,1,1]);
  for(let j=0;j<weights.length;j++) {
    const removed = [1,1,1]; removed[j] = 0;
    near(baseline-score(removed),zeroAblation[j],`remove token ${j}`);
    near(weights[j]*valueMultipliers[j],gradients[j],`derivative ${j}`);
  }
  assert.equal(weights.indexOf(Math.max(...weights)),0);
  assert.equal(gradients.indexOf(Math.max(...gradients)),1);
  for(const map of seedAttentionMaps) {
    assert.ok(map.every(weight=>weight>=0));
    near(map.reduce((a,b)=>a+b,0),1,'schematic seed map is a distribution');
  }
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

test('expected superposition losses agree with enumeration of all eight binary feature patterns', () => {
  for (const p of [0, .05, .25, .5, .8, 1]) {
    let triangle = 0, keepTwo = 0, probabilitySum = 0;
    for (let pattern = 0; pattern < 8; pattern++) {
      const z = [0, 1, 2].map(bit => (pattern >> bit) & 1);
      const active = z.reduce((sum, value) => sum + value, 0);
      const probability = p ** active * (1 - p) ** (3 - active);
      const decoded = simpleDecode(encode(z));
      const error = decoded.reduce((sum, value, j) => sum + (value - z[j]) ** 2, 0);
      near(error, [0, 0, .5, 3][active], 'triangle pattern error');
      triangle += probability * error;
      keepTwo += probability * z[2] ** 2;
      probabilitySum += probability;
    }
    near(probabilitySum, 1, 'binary feature probabilities sum to one');
    near(superpositionRisk(p).triangle, triangle, 'triangle expected error');
    near(superpositionRisk(p).keepTwo, keepTwo, 'keep-two expected error');
  }
  const sparse = superpositionRisk(.05), dense = superpositionRisk(1);
  near(sparse.triangle, .0039375, 'displayed sparse error');
  assert.ok(sparse.triangle < sparse.keepTwo, 'sparse features favor the triangle');
  assert.ok(dense.triangle > dense.keepTwo, 'dense features favor keeping two');
  const crossing = (Math.sqrt(11 / 3) - 1) / 2;
  near(superpositionRisk(crossing).triangle, superpositionRisk(crossing).keepTwo, 'positive crossover');
});

test('splitting a unit direction preserves reconstruction but increases the L1 code cost', () => {
  for (const angle of [0, 5, 15, 25]) {
    const a = angle * Math.PI / 180;
    const coefficient = 1 / (2 * Math.cos(a));
    const first = [Math.cos(a), Math.sin(a)], second = [Math.cos(a), -Math.sin(a)];
    near(dot(first, first), 1, 'first split direction is normalized');
    near(dot(second, second), 1, 'second split direction is normalized');
    nearVector(first.map((value, i) => coefficient * (value + second[i])), [1, 0], 'split reconstruction');
    near(2 * coefficient, 1 / Math.cos(a), 'split L1 cost');
    if (angle > 0) assert.ok(2 * coefficient > 1, 'split code has strictly greater sparsity cost');
  }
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

test('the optimization illustration minimizes its displayed empirical objective', () => {
  const moment = optimizationSample.reduce((sum,[x,y]) => sum+x*(y-optimalSlope*x),0);
  near(moment,0,'least-squares first-order condition');
  const curvature = optimizationSample.reduce((sum,[x])=>sum+x*x,0)/optimizationSample.length;
  for(const slope of [-1,0,.3,1,2]) {
    near(optimizationLoss(slope)-optimizationLoss(optimalSlope),curvature*(slope-optimalSlope)**2,'excess squared loss');
  }
});

test('log loss decomposes into entropy and a nonnegative distribution mismatch', () => {
  const q=.7;
  near(bernoulliLogLoss(q),binaryEntropy(q),'log-loss optimum');
  for(const p of [.1,.3,.5,.7,.9,.99]) {
    const divergence=q*Math.log(q/p)+(1-q)*Math.log((1-q)/(1-p));
    near(bernoulliLogLoss(p)-binaryEntropy(q),divergence,'cross-entropy decomposition');
    assert.ok(divergence>=-1e-12);
  }
});

test('the two SHAP games allocate the same prediction difference differently', () => {
  for(const rho of [0,.25,.5,.75,1]) {
    const {interventional,conditional}=correlatedShap(rho);
    nearVector(interventional,[.5,0],'interventional allocation for f(x)=x1');
    const vCopy=(1+rho)/2;
    nearVector(conditional,[.5*(1-.5+1-vCopy),.5*(vCopy-.5+1-1)],'conditional coalition calculation');
    near(conditional.reduce((a,b)=>a+b,0),.5,'conditional efficiency');
  }
  nearVector(correlatedShap(1).conditional,[.25,.25],'perfectly informative copy');
});

test('two ReLU units implement the outreach bottleneck throughout its domain', () => {
  for(const x1 of [0,.1,.3,.8,1])for(const x2 of [0,.2,.3,.8,1]) {
    const state=reluBottleneck(x1,x2);
    near(state.h1-state.h2,Math.min(x1,x2),'available minus unused capacity');
    near(state.output,Math.min(x1,x2),'bottleneck output');
  }
});

test('the minimum’s positive coalition attribution can coexist with a zero local derivative', () => {
  for(const x1 of [0,.3,.8,1])for(const x2 of [0,.3,.8,1]) {
    near(minShap(x1,x2).reduce((a,b)=>a+b,0),Math.min(x1,x2)-1/3,'SHAP efficiency under independent uniforms');
  }
  near(minShap(.8,.3)[0],23/240,'nonbinding input attribution');
  near(Math.min(.81,.3)-Math.min(.8,.3),0,'local outcome change');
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
      for(const paragraph of scene.notes||[]) {
        for(const match of paragraph.matchAll(/\$([^$]+)\$/g)) {
          assert.doesNotThrow(()=>katex.renderToString(match[1],{throwOnError:true,strict:'error'}),`${scene.id}: reading-note equation`);
        }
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
