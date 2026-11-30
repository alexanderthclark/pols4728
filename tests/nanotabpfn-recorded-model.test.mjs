import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { softmax, weighted } from '../docs/nanotabpfn/math.mjs';

const root = new URL('../', import.meta.url);
const raw = await readFile(new URL('docs/nanotabpfn/data/nano-traces.json', root));
const data = JSON.parse(raw);
const names = ['original', 'shuffled', 'flipped', 'allzero'];
const { conditions, meta, evaluation } = data;
const total = a => a.reduce((sum, v) => sum + v, 0);
const mean = a => total(a) / a.length;
const close = (a, b, tolerance = 1e-6, message = `${a} differs from ${b}`) => {
  assert.ok(Number.isFinite(a) && Number.isFinite(b), 'Both values must be finite');
  assert.ok(Math.abs(a - b) <= tolerance, message);
};

function tensor(value, dimensions, path = 'tensor') {
  if (!dimensions.length) {
    assert.equal(typeof value, 'number', `${path} must contain numbers`);
    assert.ok(Number.isFinite(value), `${path} must be finite`);
    return;
  }
  assert.ok(Array.isArray(value), `${path} must be an array`);
  assert.equal(value.length, dimensions[0], `${path} has the wrong dimension`);
  value.forEach((v, i) => tensor(v, dimensions.slice(1), `${path}[${i}]`));
}

test('the recorded table has sixteen balanced context rows and four distinct binary queries', () => {
  tensor(data.context.x, [16, 2]);
  tensor(data.context.y, [16]);
  assert.deepEqual(data.queries.x, [[0, 0], [0, 1], [1, 0], [1, 1]]);
  const counts = [0, 0, 0, 0];
  for (const row of data.context.x) {
    row.forEach(v => assert.ok(v === 0 || v === 1));
    counts[2 * row[0] + row[1]]++;
  }
  assert.deepEqual(counts, [4, 4, 4, 4]);
  assert.deepEqual(Object.keys(conditions), names);
  assert.deepEqual(meta.config, {
    embedding_size: 96, num_attention_heads: 4, mlp_hidden_size: 192,
    num_layers: 3, num_outputs: 2,
  });
});

test('every stage has finite cell embeddings, correctly oriented attention, and normalized source weights', () => {
  const order = ['embed', ...[1, 2, 3].flatMap(i =>
    [`block${i}-feature`, `block${i}-row`, `block${i}-mlp`])];
  assert.deepEqual(meta.stage_order, order);
  for (const [name, condition] of Object.entries(conditions)) {
    assert.deepEqual(condition.stages.map(s => s.id), order);
    for (const stage of condition.stages) {
      tensor(stage.embeddings, [20, 3, 96], `${name}/${stage.id}/embeddings`);
      const attention = stage.attention;
      if (!attention) {
        assert.ok(stage.id === 'embed' || stage.id.endsWith('-mlp'));
        continue;
      }
      const features = stage.id.endsWith('-feature');
      assert.equal(attention.kind, features ? 'feature' : 'row');
      tensor(attention.weights, features ? [20, 4, 3, 3] : [3, 4, 20, 16]);
      tensor(attention.values, features ? [20, 4, 3, 24] : [3, 4, 16, 24]);
      for (const slice of attention.weights) for (const head of slice) for (const weights of head) {
        weights.forEach(w => assert.ok(w >= 0 && w <= 1));
        // Six-decimal serialization accumulates at most 8e-6 over 16 sources.
        close(total(weights), 1, 1e-5, `${name}/${stage.id}: attention must sum to one`);
      }
    }
  }
});

test('displayed value mixtures use each source weight and remain in the coordinate-wise convex hull', () => {
  assert.deepEqual(weighted([0.25, 0.75], [[-4, 8], [4, 0]]), [2, 2]);
  for (const condition of Object.values(conditions)) for (const stage of condition.stages) {
    if (!stage.attention) continue;
    const { weights, values } = stage.attention;
    for (let s = 0; s < weights.length; s++) for (let h = 0; h < 4; h++) {
      const sources = values[s][h];
      for (const reader of weights[s][h]) {
        const mixture = weighted(reader, sources);
        tensor(mixture, [24]);
        for (let k = 0; k < 24; k++) {
          let direct = 0;
          const coordinates = [];
          for (let j = 0; j < sources.length; j++) {
            direct += reader[j] * sources[j][k];
            coordinates.push(sources[j][k]);
          }
          close(mixture[k], direct, 1e-12);
          const normalized = mixture[k] / total(reader);
          assert.ok(normalized >= Math.min(...coordinates) - 1e-10);
          assert.ok(normalized <= Math.max(...coordinates) + 1e-10);
        }
      }
    }
  }
});

test('both class probabilities agree with the recorded logits in every intervention', () => {
  for (const condition of Object.values(conditions)) {
    tensor(condition.logits, [4, 2]);
    tensor(condition.probabilities, [4, 2]);
    condition.probabilities.forEach((p, q) => {
      p.forEach(v => assert.ok(v > 0 && v < 1));
      close(total(p), 1);
      const logits = condition.logits[q];
      const survival = 1 / (1 + Math.exp(logits[0] - logits[1]));
      close(p[1], survival);
      softmax(logits).forEach((v, i) => close(v, p[i]));
    });
    assert.ok(condition.checks.max_logit_difference < 2e-5);
    assert.ok(condition.checks.max_value_mixing_difference < 2e-5);
  }
  // The all-zero context must not collapse the output to the wrapper's single class.
  assert.equal(conditions.allzero.probabilities[0].length, 2);
});

test('label interventions preserve feature encodings and implement the stated counts and placeholders', () => {
  const original = conditions.original;
  assert.deepEqual(original.labels, data.context.y);
  assert.equal(total(original.labels), 6);
  assert.deepEqual([...conditions.shuffled.labels].sort(), [...original.labels].sort());
  assert.notDeepEqual(conditions.shuffled.labels, original.labels);
  assert.deepEqual(conditions.flipped.labels, original.labels.map(v => 1 - v));
  assert.deepEqual(conditions.allzero.labels, Array(16).fill(0));
  for (const condition of Object.values(conditions)) {
    tensor(condition.labels, [16]);
    condition.labels.forEach(v => assert.ok(v === 0 || v === 1));
    close(condition.placeholder, mean(condition.labels), 1e-12);
    const encoded = condition.stages[0].embeddings;
    for (let row = 0; row < 20; row++) for (let column = 0; column < 2; column++) {
      assert.deepEqual(encoded[row][column], original.stages[0].embeddings[row][column]);
    }
    for (let row = 17; row < 20; row++) assert.deepEqual(encoded[row][2], encoded[16][2]);
  }
  assert.deepEqual(conditions.shuffled.stages[0].embeddings.slice(16), original.stages[0].embeddings.slice(16));
  assert.deepEqual(conditions.shuffled.stages[1].attention.weights.slice(16), original.stages[1].attention.weights.slice(16));
  assert.notDeepEqual(conditions.allzero.stages[0].embeddings[16][2], original.stages[0].embeddings[16][2]);
});

test('held-out evaluation contains paired interventions for every seed and summaries reproduce the records', () => {
  const evaluated = [...names, 'oracle'];
  assert.deepEqual(evaluation.seeds, Array.from({ length: 64 }, (_, i) => 71000 + i));
  assert.equal(new Set(evaluation.seeds).size, 64);
  assert.ok(!evaluation.seeds.includes(meta.training_seed));
  assert.ok(!evaluation.seeds.includes(meta.context_seed));
  assert.equal(evaluation.n_context, 16);
  assert.equal(evaluation.n_test, 2000);
  assert.equal(evaluation.n_features, 2);
  assert.equal(evaluation.n_distractors, 0);
  assert.equal(evaluation.unchanged_test_outcomes, true);
  assert.equal(evaluation.records.length, 64 * evaluated.length);
  for (const seed of evaluation.seeds) {
    const records = evaluation.records.filter(r => r.seed === seed);
    assert.deepEqual(records.map(r => r.condition).sort(), [...evaluated].sort());
    records.forEach(r => {
      assert.equal(r.n_context, 16);
      assert.equal(r.n_test, 2000);
      assert.ok(Number.isFinite(r.auc) && r.auc >= 0 && r.auc <= 1);
      assert.ok(Number.isFinite(r.log_loss) && r.log_loss >= 0);
      assert.ok(r.mean_predicted_survival >= 0 && r.mean_predicted_survival <= 1);
    });
  }
  for (const name of evaluated) {
    const rows = evaluation.records.filter(r => r.condition === name), summary = evaluation.summary[name];
    assert.equal(summary.n_seeds, 64);
    const auc = mean(rows.map(r => r.auc));
    close(summary.mean_auc, auc, 1e-12);
    close(summary.sd_auc, Math.sqrt(total(rows.map(r => (r.auc - auc) ** 2)) / (rows.length - 1)), 1e-12);
    close(summary.mean_log_loss, mean(rows.map(r => r.log_loss)), 1e-12);
    close(summary.mean_predicted_survival, mean(rows.map(r => r.mean_predicted_survival)), 1e-12);
  }
});

test('recorded provenance matches the downloadable model source, checkpoint, and verification report', async () => {
  const hash = bytes => createHash('sha256').update(bytes).digest('hex');
  const [source, checkpoint, verification, provenance, scores] = await Promise.all([
    readFile(new URL('examples/nanotabpfn/model.py', root)), readFile(new URL('examples/nanotabpfn/checkpoint.pt', root)),
    readFile(new URL('examples/nanotabpfn/verification.json', root), 'utf8'),
    readFile(new URL('examples/nanotabpfn/provenance.json', root), 'utf8'),
    readFile(new URL('examples/nanotabpfn/evaluation.json', root), 'utf8'),
  ]);
  assert.equal(hash(source), meta.source_sha256);
  assert.equal(hash(checkpoint), meta.checkpoint_sha256);
  assert.deepEqual(JSON.parse(provenance), meta);
  assert.deepEqual(JSON.parse(scores), evaluation);
  const verified = JSON.parse(verification);
  assert.equal(verified.export_sha256, hash(raw));
  for (const name of names) {
    assert.ok(verified[name].serialized_probability_error < 1e-6);
    assert.ok(verified[name].decoded_serialized_embedding_error < 2e-6);
    assert.ok(verified[name].query_independence_error < 2e-6);
  }
});

test('the comprehension check distinguishes shared initial encoding from contextual representations', () => {
  const x = [...data.context.x, ...data.queries.x];
  const original = conditions.original.stages;
  const initial = original.find(s => s.id === 'embed').embeddings;
  const contextual = original.find(s => s.id === 'block1-feature').embeddings;
  const reference = initial[16][0];
  for (const condition of Object.values(conditions)) {
    const encoded = condition.stages.find(s => s.id === 'embed').embeddings;
    x.forEach((row, i) => row.forEach((value, j) => {
      if (value === 0) assert.deepEqual(encoded[i][j], reference);
    }));
  }
  assert.notDeepEqual(initial[0][2], reference, 'Target zero uses a separate encoder');
  assert.notDeepEqual(contextual[16][0], contextual[17][0], 'Other predictors can change the brown-zero representation');
  assert.deepEqual(contextual[4], contextual[6], 'Identical whole context rows still match');
});
