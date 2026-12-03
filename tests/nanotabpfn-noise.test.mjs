import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { noiseSweepPlot, contextSweepSummary } from '../docs/nanotabpfn/noise.mjs';
import { contextSweepResults } from '../docs/nanotabpfn/data/context-sweep-results.mjs';

const root = new URL('../', import.meta.url);
const raw = await readFile(new URL('docs/nanotabpfn/data/noise-traces.json', root));
const noise = JSON.parse(raw);
const base = JSON.parse(await readFile(new URL('docs/nanotabpfn/data/nano-traces.json', root)));
const counts = [0, 3, 16, 64];
const original = base.conditions.original;
const sum = values => values.reduce((a, b) => a + b, 0);
const mean = values => sum(values) / values.length;
const sd = values => {
  const average = mean(values);
  return Math.sqrt(sum(values.map(value => (value - average) ** 2)) / (values.length - 1));
};
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

function close(actual, expected, tolerance = 1e-6) {
  assert.ok(Number.isFinite(actual) && Number.isFinite(expected), 'Values must be finite');
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected}`);
}

function tensor(value, dimensions, label = 'tensor') {
  if (!dimensions.length) {
    assert.equal(typeof value, 'number', `${label} must contain numbers`);
    assert.ok(Number.isFinite(value), `${label} must be finite`);
    return;
  }
  assert.ok(Array.isArray(value), `${label} must be an array`);
  assert.equal(value.length, dimensions[0], `${label} has the wrong dimension`);
  value.forEach((item, index) => tensor(item, dimensions.slice(1), `${label}[${index}]`));
}

function normalized(weights) {
  weights.forEach(weight => assert.ok(weight >= 0 && weight <= 1));
  // Each exported coefficient is rounded to six decimals. Larger tables need
  // the corresponding accumulated rounding allowance, not a looser model check.
  close(sum(weights), 1, weights.length * 0.5e-6 + 5e-7);
}

test('noise experiments preserve the checkpoint, true predictors, labels, and nested noise draws', async () => {
  assert.equal(noise.meta.checkpoint_sha256, base.meta.checkpoint_sha256);
  assert.equal(noise.meta.frozen_checkpoint, true);
  assert.equal(noise.meta.context_seed, base.meta.context_seed);
  assert.equal(noise.meta.n_context, 16);
  assert.equal(noise.meta.n_queries, 4);
  assert.deepEqual(noise.meta.training_feature_range, [2, 5]);
  assert.deepEqual(noise.meta.noise_counts, counts);
  assert.deepEqual(noise.conditions.map(condition => condition.n_noise), counts);
  assert.deepEqual(noise.context, base.context);
  assert.deepEqual(noise.queries, base.queries);
  assert.equal(noise.meta.noise_nested, true);

  const largest = noise.conditions.at(-1);
  for (const condition of noise.conditions) {
    assert.equal(condition.n_features, 2 + condition.n_noise);
    tensor(condition.noise_x, [20, condition.n_noise]);
    condition.noise_x.forEach((row, i) => {
      assert.deepEqual(row, largest.noise_x[i].slice(0, condition.n_noise));
    });
  }
  const checkpoint = await readFile(new URL('examples/nanotabpfn/checkpoint.pt', root));
  assert.equal(hash(checkpoint), noise.meta.checkpoint_sha256);
});

test('adding noise preserves all three original initial cell embeddings and reproduces the zero-noise run', () => {
  const encoded = original.stages.find(stage => stage.id === 'embed').embeddings;
  const final = original.stages.at(-1).embeddings;
  for (const condition of noise.conditions) {
    tensor(condition.initial_embeddings, [20, 3, 96]);
    tensor(condition.final_embeddings, [20, 3, 96]);
    assert.deepEqual(condition.initial_embeddings, encoded);
  }
  const zero = noise.conditions[0];
  assert.deepEqual(zero.final_embeddings, final);
  zero.logits.forEach((row, q) => row.forEach((value, k) => close(value, original.logits[q][k])));
  zero.probabilities.forEach((row, q) => row.forEach((value, k) => close(value, original.probabilities[q][k])));
  for (const block of zero.blocks) {
    const feature = original.stages.find(stage => stage.id === `block${block.block}-feature`);
    const rows = original.stages.find(stage => stage.id === `block${block.block}-row`);
    for (let q = 0; q < 4; q++) for (let h = 0; h < 4; h++) {
      assert.deepEqual(block.feature_target_weights[q][h], feature.attention.weights[16 + q][h][2]);
      assert.deepEqual(block.row_target_weights[q][h], rows.attention.weights[2][h][16 + q]);
    }
  }
});

test('attention adds feature sources while retaining sixteen context sources, and probabilities follow logits', () => {
  for (const condition of noise.conditions) {
    assert.deepEqual(condition.blocks.map(block => block.block), [1, 2, 3]);
    for (const block of condition.blocks) {
      tensor(block.feature_target_weights, [4, 4, condition.n_features + 1]);
      tensor(block.row_target_weights, [4, 4, 16]);
      for (let q = 0; q < 4; q++) for (let h = 0; h < 4; h++) {
        normalized(block.feature_target_weights[q][h]);
        normalized(block.row_target_weights[q][h]);
      }
    }
    tensor(condition.logits, [4, 2]);
    tensor(condition.probabilities, [4, 2]);
    condition.probabilities.forEach((probabilities, q) => {
      normalized(probabilities);
      const logits = condition.logits[q];
      close(probabilities[1], 1 / (1 + Math.exp(logits[0] - logits[1])));
    });
    assert.ok(condition.checks.max_logit_difference >= 0 && condition.checks.max_logit_difference < 2e-5);
    assert.ok(condition.checks.max_attention_rowsum_error >= 0 && condition.checks.max_attention_rowsum_error < 2e-6);
    assert.ok(condition.checks.max_value_mixing_difference >= 0 && condition.checks.max_value_mixing_difference < 2e-5);
  }
});

test('noise-replicate summaries describe repeated draws for the same four queries', () => {
  const replicates = noise.replicates;
  assert.equal(replicates.n, 32);
  assert.equal(replicates.seeds.length, 32);
  assert.equal(new Set(replicates.seeds).size, 32);
  assert.ok(!replicates.seeds.includes(noise.meta.noise_seed));
  assert.equal(replicates.records.length, 32 * 3);
  assert.deepEqual(replicates.summary.map(row => row.n_noise), counts.slice(1));
  for (const seed of replicates.seeds) {
    const rows = replicates.records.filter(row => row.seed === seed);
    assert.deepEqual(rows.map(row => row.n_noise).sort((a, b) => a - b), counts.slice(1));
    for (const row of rows) {
      tensor(row.probabilities, [4]);
      row.probabilities.forEach(value => assert.ok(value >= 0 && value <= 1));
    }
  }
  for (const summary of replicates.summary) {
    const rows = replicates.records.filter(row => row.n_noise === summary.n_noise);
    for (const name of ['mean', 'sd', 'minimum', 'maximum', 'q10', 'q90']) tensor(summary[name], [4]);
    for (let q = 0; q < 4; q++) {
      const values = rows.map(row => row.probabilities[q]).sort((a, b) => a - b);
      close(summary.mean[q], mean(values), 1e-12);
      close(summary.sd[q], sd(values), 1e-12);
      close(summary.minimum[q], values[0], 1e-12);
      close(summary.maximum[q], values.at(-1), 1e-12);
      for (const [key, fraction] of [['q10', 0.1], ['q90', 0.9]]) {
        const index = fraction * (values.length - 1), lo = Math.floor(index), hi = Math.ceil(index);
        close(summary[key][q], values[lo] + (values[hi] - values[lo]) * (index - lo), 1e-12);
      }
    }
  }
});

test('ROC AUC evaluation uses sixty-four paired held-out datasets with two thousand test outcomes each', () => {
  const evaluation = noise.evaluation;
  assert.deepEqual(evaluation.seeds, base.evaluation.seeds);
  assert.equal(evaluation.seeds.length, 64);
  assert.equal(new Set(evaluation.seeds).size, 64);
  assert.ok(!evaluation.seeds.includes(noise.meta.context_seed));
  assert.ok(!evaluation.seeds.includes(base.meta.training_seed));
  assert.equal(evaluation.n_context, 16);
  assert.equal(evaluation.n_test, 2000);
  assert.equal(evaluation.unchanged_test_outcomes, true);
  assert.equal(evaluation.records.length, 64 * (counts.length + 1));
  for (const seed of evaluation.seeds) {
    const rows = evaluation.records.filter(row => row.seed === seed);
    const fitted = rows.filter(row => row.condition !== 'oracle');
    assert.deepEqual(fitted.map(row => row.n_noise).sort((a, b) => a - b), counts);
    assert.equal(new Set(fitted.map(row => row.noise_seed)).size, 1);
    assert.ok(Number.isInteger(fitted[0].noise_seed));
    const oracles = rows.filter(row => row.condition === 'oracle');
    assert.equal(oracles.length, 1);
    assert.equal(oracles[0].n_noise, null);
    for (const row of rows) {
      assert.ok(Number.isFinite(row.auc) && row.auc >= 0 && row.auc <= 1);
      assert.ok(Number.isFinite(row.log_loss) && row.log_loss >= 0);
      if (row.condition !== 'oracle') {
        assert.ok(Number.isFinite(row.mean_predicted_survival));
        assert.ok(row.mean_predicted_survival >= 0 && row.mean_predicted_survival <= 1);
      }
    }
    // Matching both original-model and oracle metrics per seed verifies that
    // the comparison reuses the earlier benchmark, not the four display rows.
    const previous = base.evaluation.records.filter(row => row.seed === seed);
    for (const [actual, condition] of [[fitted.find(row => row.n_noise === 0), 'original'], [oracles[0], 'oracle']]) {
      const expected = previous.find(row => row.condition === condition);
      close(actual.auc, expected.auc, 1e-12);
      close(actual.log_loss, expected.log_loss, 1e-12);
    }
  }
});

test('reported ROC AUC changes and uncertainty reproduce the paired seed-level results', () => {
  const evaluation = noise.evaluation;
  assert.deepEqual(evaluation.summary.map(row => row.n_noise), counts);
  const zeroBySeed = new Map(evaluation.records.filter(row => row.n_noise === 0).map(row => [row.seed, row]));
  for (const summary of evaluation.summary) {
    const rows = evaluation.records.filter(row => row.n_noise === summary.n_noise);
    assert.equal(summary.n_seeds, 64);
    assert.equal(rows.length, 64);
    const auc = rows.map(row => row.auc);
    const changes = rows.map(row => row.auc - zeroBySeed.get(row.seed).auc);
    close(summary.mean_auc, mean(auc), 1e-12);
    close(summary.sd_auc, sd(auc), 1e-12);
    close(summary.mean_log_loss, mean(rows.map(row => row.log_loss)), 1e-12);
    close(summary.mean_auc_difference, mean(changes), 1e-12);
    close(summary.se_paired_auc_difference, sd(changes) / Math.sqrt(64), 1e-12);
  }
  close(evaluation.summary[0].mean_auc, base.evaluation.summary.original.mean_auc, 1e-12);
  assert.equal(evaluation.summary[0].mean_auc_difference, 0);
  assert.equal(evaluation.summary[0].se_paired_auc_difference, 0);
});

test('benchmark tooltips report the Monte Carlo SE of each measured mean, only at measured endpoints', () => {
  for (const contextSize of contextSweepResults.metadata.context_sizes) {
    const svg = noiseSweepPlot(contextSweepResults, { contextSize });
    const rows = contextSweepSummary(contextSweepResults, contextSize);
    assert.equal((svg.match(/data-tip=/g) ?? []).length, rows.length);
    for (const row of rows) {
      const expected = sd(row.seed_aucs) / Math.sqrt(row.n_seeds);
      close(row.se_auc, expected, 1e-12);
      assert.ok(svg.includes(`mean ROC AUC ${row.mean_auc.toFixed(4)} · Monte Carlo SE ${expected.toFixed(4)} across ${row.n_seeds} contexts`));
    }
  }
  const contextFrom = contextSweepSummary(contextSweepResults, 16);
  const transition = noiseSweepPlot(contextSweepResults, { contextSize: 1024, contextFrom, contextProgress: 0.5 });
  assert.doesNotMatch(transition, /data-tip=|Monte Carlo SE/);
  const completed = noiseSweepPlot(contextSweepResults, { contextSize: 1024, contextFrom, contextProgress: 1 });
  assert.equal(completed, noiseSweepPlot(contextSweepResults, { contextSize: 1024 }));
});

test('noise provenance and verification hashes identify the shipped traces, script, and frozen checkpoint', async () => {
  const [script, verificationRaw] = await Promise.all([
    readFile(new URL('examples/nanotabpfn/noise_experiment.py', root)),
    readFile(new URL('examples/nanotabpfn/noise-verification.json', root)),
  ]);
  const verification = JSON.parse(verificationRaw);
  assert.equal(noise.meta.script_sha256, hash(script));
  assert.equal(verification.script_sha256, hash(script));
  assert.equal(verification.checkpoint_sha256, base.meta.checkpoint_sha256);
  assert.equal(verification.noise_trace_sha256, hash(raw));
  assert.equal(verification.baseline_matches_original, true);
  assert.equal(verification.original_cell_initial_embeddings_unchanged, true);
  assert.equal(verification.nested_noise_prefixes_match, true);
  assert.equal(verification.evaluation_baseline_matches_original, true);
  assert.deepEqual(verification.checks, noise.conditions.map(condition => ({ n_noise: condition.n_noise, ...condition.checks })));
});
