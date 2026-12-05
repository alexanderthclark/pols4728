import assert from 'node:assert/strict';
import test from 'node:test';
import { socksAttention, socksPattern, SOCKS_WQ, SOCKS_WK, SOCKS_WV, SOCKS_WO } from '../docs/attention/socks-model.mjs';
import { matmul, transpose, softmax } from '../docs/attention/model.mjs';

const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
function matrixClose(actual, expected) {
  assert.equal(actual.length, expected.length);
  actual.forEach((row, i) => {
    assert.equal(row.length, expected[i].length);
    row.forEach((value, j) => close(value, expected[i][j]));
  });
}
const logThree = 1.0986122886681098;

test('both token orders match an independent finite-softmax hand calculation', () => {
  const examples = [
    { reverse: false, tokens: ['socks', 'shoes'],
      X: [[1, 0, 1], [0, 1, -1]], Q: [[0], [1]], K: [[logThree], [0]],
      S: [[0, 0], [logThree, 0]], A: [[.5, .5], [.75, .25]],
      U: [[0], [.5]], AX: [[.5, .5, 0], [.75, .25, .5]], pooled: .25, prediction: 1 },
    { reverse: true, tokens: ['shoes', 'socks'],
      X: [[0, 1, 1], [1, 0, -1]], Q: [[1], [0]], K: [[0], [logThree]],
      S: [[0, logThree], [0, 0]], A: [[.25, .75], [.5, .5]],
      U: [[-.5], [0]], AX: [[.75, .25, -.5], [.5, .5, 0]], pooled: -.25, prediction: 0 },
  ];
  for (const expected of examples) {
    const result = socksAttention({ reverse: expected.reverse });
    assert.deepEqual(result.tokens, expected.tokens);
    for (const name of ['X', 'Q', 'K', 'S', 'A', 'U', 'AX']) matrixClose(result[name], expected[name]);
    matrixClose(result.V, [[1], [-1]]);
    matrixClose(result.maskedScores, result.S);
    close(result.pooled, expected.pooled);
    close(result.prediction, expected.prediction);
    result.A.forEach(row => {
      close(row[0] + row[1], 1);
      row.forEach(weight => assert.ok(weight > 0 && weight < 1));
    });
  }
});

test('position removal or uniform attention erases the order contrast', () => {
  for (const reverse of [false, true]) {
    const original = socksAttention({ reverse });
    for (const options of [{ position: false }, { uniform: true }, { position: false, uniform: true }]) {
      const result = socksAttention({ reverse, ...options });
      matrixClose(result.U, [[0], [0]]);
      close(result.pooled, 0);
      close(result.prediction, 0.5);
      matrixClose(result.Q, original.Q);
      matrixClose(result.K, original.K);
      matrixClose(result.S, original.S);
      if (options.position === false) matrixClose(result.V, [[0], [0]]);
      if (options.uniform) matrixClose(result.A, [[.5, .5], [.5, .5]]);
      else matrixClose(result.A, original.A);
    }
  }
});

test('fixed identity-only queries and keys preserve source preference when positions swap', () => {
  assert.deepEqual(SOCKS_WQ, [[0], [1], [0]]);
  matrixClose(SOCKS_WK, [[logThree], [0], [0]]);
  assert.deepEqual(SOCKS_WV, [[0], [0], [1]]);
  const forward = socksAttention();
  const reverse = socksAttention({ reverse: true });
  for (const model of [forward, reverse]) {
    model.tokens.forEach((token, i) => {
      close(model.Q[i][0], token === 'shoes' ? 1 : 0);
      close(model.K[i][0], token === 'socks' ? logThree : 0);
      close(model.V[i][0], i === 0 ? 1 : -1);
    });
    close(model.A[model.tokens.indexOf('shoes')][model.tokens.indexOf('socks')], .75);
    close(model.A[model.tokens.indexOf('socks')][model.tokens.indexOf('shoes')], .5);
  }
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
    close(reverse.A[1 - i][1 - j], forward.A[i][j]);
  }
});

test('left mixing carries position into the pooled readout, with zero original position mean', () => {
  for (const reverse of [false, true]) {
    const { X, A, AX, V, U, pooled, prediction } = socksAttention({ reverse });
    for (let i = 0; i < 2; i++) {
      close(U[i][0], A[i][0] * V[0][0] + A[i][1] * V[1][0]);
      close(AX[i][2], U[i][0]);
    }
    close((X[0][2] + X[1][2]) / 2, 0);
    close(pooled, (U[0][0] + U[1][0]) / 2);
    close(prediction, U[0][0] + U[1][0] + .5);
  }
});

test('the output map writes the one-feature mixture into the position coordinate', () => {
  assert.deepEqual(SOCKS_WO, [[0, 0, 1]]);
  const expected = [
    { reverse: false, deltaX: [[0, 0, 0], [0, 0, .5]], updatedX: [[1, 0, 1], [0, 1, -.5]], prediction: 1 },
    { reverse: true, deltaX: [[0, 0, -.5], [0, 0, 0]], updatedX: [[0, 1, .5], [1, 0, -1]], prediction: 0 },
  ];
  for (const example of expected) {
    const result = socksAttention({ reverse: example.reverse });
    matrixClose(result.deltaX, example.deltaX);
    matrixClose(result.updatedX, example.updatedX);
    const meanRows = rows => rows[0].map((_, j) => rows.reduce((sum, row) => sum + row[j], 0) / rows.length);
    const sign = example.reverse ? -1 : 1;
    matrixClose([meanRows(result.X)], [[.5, .5, 0]]);
    matrixClose([meanRows(result.deltaX)], [[0, 0, sign * .25]]);
    const residualMean = meanRows(result.updatedX);
    matrixClose([residualMean], [[.5, .5, sign * .25]]);
    close(2 * residualMean[2] + .5, example.prediction);
    result.X.forEach((row, i) => {
      assert.equal(result.U[i].length, 1);
      assert.equal(result.deltaX[i].length, 3);
      assert.equal(result.updatedX[i].length, 3);
      close(result.deltaX[i][2], result.U[i][0]);
      close(result.updatedX[i][0], row[0]);
      close(result.updatedX[i][1], row[1]);
      close(result.updatedX[i][2] - row[2], result.U[i][0]);
    });
    close(result.prediction, example.prediction);
    close(result.prediction, result.U[0][0] + result.U[1][0] + .5);
  }
});

test('causal attention masks future scores before softmax while preserving self and past sources', () => {
  const expected = [
    { reverse: false, S: [[0, 0], [logThree, 0]], A: [[1, 0], [.75, .25]],
      U: [[1], [.5]], deltaX: [[0, 0, 1], [0, 0, .5]], updatedX: [[1, 0, 2], [0, 1, -.5]], prediction: 2 },
    { reverse: true, S: [[0, logThree], [0, 0]], A: [[1, 0], [.5, .5]],
      U: [[1], [0]], deltaX: [[0, 0, 1], [0, 0, 0]], updatedX: [[0, 1, 2], [1, 0, -1]], prediction: 1.5 },
  ];
  for (const example of expected) {
    const result = socksAttention({ reverse: example.reverse, causal: true });
    matrixClose(result.S, example.S);
    assert.equal(result.maskedScores[0][1], -Infinity);
    close(result.maskedScores[0][0], example.S[0][0]);
    result.maskedScores[1].forEach((score, j) => close(score, example.S[1][j]));
    for (const name of ['A', 'U', 'deltaX', 'updatedX']) matrixClose(result[name], example[name]);
    result.A.forEach((row, i) => {
      close(row[0] + row[1], 1);
      row.forEach((weight, j) => j <= i ? assert.ok(weight > 0) : assert.equal(weight, 0));
    });
    close(result.prediction, example.prediction);
  }
});

test('uniform causal intervention averages only allowed positions', () => {
  for (const reverse of [false, true]) {
    const result = socksAttention({ reverse, uniform: true, causal: true });
    matrixClose(result.A, [[1, 0], [.5, .5]]);
    matrixClose(result.U, [[1], [0]]);
    close(result.prediction, 1.5);
    const noPosition = socksAttention({ reverse, uniform: true, causal: true, position: false });
    matrixClose(noPosition.U, [[0], [0]]);
    matrixClose(noPosition.deltaX, [[0, 0, 0], [0, 0, 0]]);
    matrixClose(noPosition.updatedX, noPosition.X);
    close(noPosition.prediction, 0.5);
  }
});

test('balanced column totals erase the order signal beyond identity and uniform attention', () => {
  for (const [a, b] of [[1, 0], [0, 1], [.5, .5], [.8, .2]]) {
    for (const reverse of [false, true]) {
      const result = socksPattern(a, b, { reverse });
      close(result.pooled, 0);
      close((result.U[0][0] + result.U[1][0]) / 2, 0);
      result.columnSums.forEach(sum => close(sum, 1));
      assert.equal(result.coefficient, null);
      assert.equal(result.prediction, null);
      close(result.originalPrediction, 0.5);
    }
  }
});

test('unequal column totals separate both orders even with identical attention rows', () => {
  for (const [a, b] of [[.5, .75], [.75, .75], [.2, .4], [.9, .3], [1, 1], [.5, .500001]]) {
    const forward = socksPattern(a, b);
    const reverse = socksPattern(a, b, { reverse: true });
    // Independently sum the destination mixtures of the two position values.
    close(forward.pooled, ((a - (1 - a)) + (b - (1 - b))) / 2);
    close(reverse.pooled, -forward.pooled);
    for (const model of [forward, reverse]) {
      const pooledOutputs = (model.U[0][0] + model.U[1][0]) / 2;
      close(pooledOutputs, model.pooled);
      close(pooledOutputs, (model.columnSums[0] - model.columnSums[1]) / 2);
    }
    close(forward.prediction, 1);
    close(reverse.prediction, 0);
    close(forward.coefficient, reverse.coefficient);
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
      close(reverse.A[1 - i][1 - j], forward.A[i][j]);
    }
  }
  const rankOne = socksPattern(.75, .75);
  assert.deepEqual(rankOne.A[0], rankOne.A[1]);
  close(rankOne.pooled, .5);
  close(rankOne.coefficient, 1);
});

test('the original readout needs column totals 1.25 and .75 for the exact target scores', () => {
  for (const [a, b] of [[.5, .75], [.75, .5], [1, .25]]) {
    close(socksPattern(a, b).originalPrediction, 1);
    close(socksPattern(a, b, { reverse: true }).originalPrediction, 0);
  }
  const changed = socksPattern(.75, .75);
  close(changed.originalPrediction, 1.5);
  close(socksPattern(.75, .75, { reverse: true }).originalPrediction, -0.5);
  close(changed.prediction, 1);
  for (const reverse of [false, true]) {
    const pattern = socksPattern(.5, .75, { reverse });
    const worked = socksAttention({ reverse });
    matrixClose(pattern.A, worked.A);
    matrixClose(pattern.U, worked.U);
    close(pattern.pooled, worked.pooled);
    close(pattern.prediction, worked.prediction);
  }
});

test('one-dimensional identity-only queries and keys realize any strictly positive two-token pattern', () => {
  const logit = p => Math.log(p / (1 - p));
  for (const [a, b] of [[.2, .4], [.8, .2], [.75, .75], [.5, .75]]) {
    const WQ = [[logit(a)], [logit(b)], [0]];
    const WK = [[1], [0], [0]];
    for (const reverse of [false, true]) {
      const { X } = socksAttention({ reverse });
      const Q = matmul(X, WQ);
      const K = matmul(X, WK);
      const A = matmul(Q, transpose(K)).map(softmax);
      matrixClose(A, socksPattern(a, b, { reverse }).A);
    }
  }
});

test('generalized patterns reject weights outside the probability range', () => {
  for (const invalid of [-.1, 1.1, NaN, Infinity, '0.5', null]) {
    assert.throws(() => socksPattern(invalid, .5), RangeError);
    assert.throws(() => socksPattern(.5, invalid), RangeError);
  }
});
