"""Frozen-checkpoint test of independent noise columns, with real attention traces.

Run beside model.py with NumPy, PyTorch, and scikit-learn installed.
No training or checkpoint selection is performed.
"""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

from export_traces import (
    CONTEXT_SEED, EVALUATION_SEEDS, N_CONTEXT, P_MATCH, QUERIES, context, pack, values,
)
from model import NanoTabPFNModel

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'docs' / 'nanotabpfn' / 'data' / 'noise-traces.json'
COUNTS = [0, 3, 16, 64]
NOISE_SEED = 472806
REPLICATE_SEEDS = list(range(472900, 472932))
N_TEST = 2000
CHUNK = 256
torch.set_num_threads(2)


def with_noise(signal, noise, count):
    return np.column_stack([signal, noise[:, :count]]).astype(np.float32)


@torch.no_grad()
def predict(model, features, labels):
    x = torch.from_numpy(features).unsqueeze(0)
    y = torch.from_numpy(labels).reshape(1, N_CONTEXT, 1)
    return model((x, y), N_CONTEXT).softmax(-1)[0].numpy()


@torch.no_grad()
def trace(model, features, labels, count):
    x = torch.from_numpy(features).unsqueeze(0)
    y = torch.from_numpy(labels).reshape(1, N_CONTEXT, 1)
    native = model((x, y), N_CONTEXT)
    z = torch.cat([model.feature_encoder(x, N_CONTEXT), model.target_encoder(y, len(features))], 2)
    tracked = [0, 1, z.shape[2] - 1]
    initial = pack(z[0, :, tracked])
    blocks, normalization_checks, mixing_checks = [], [], []
    for index, block in enumerate(model.transformer_blocks, 1):
        _, rows, columns, width = z.shape
        source = z.reshape(rows, columns, width)
        output, weights = block.self_attention_between_features(
            source, source, source, need_weights=True, average_attn_weights=False)
        projected_values = values(block.self_attention_between_features, source)
        mixed = (weights @ projected_values).transpose(1, 2).reshape(rows, columns, width)
        reconstructed = block.self_attention_between_features.out_proj(mixed)
        mixing_checks.append(float((output - reconstructed).abs().max()))
        normalization_checks.append(float((weights.sum(-1) - 1).abs().max()))
        feature_weights = pack(weights[N_CONTEXT:, :, -1, :])
        z = block.norm1((output + source).reshape(1, rows, columns, width))

        source = z.transpose(1, 2).reshape(columns, rows, width)
        source_context = source[:, :N_CONTEXT]
        output_context, weights_context = block.self_attention_between_datapoints(
            source_context, source_context, source_context,
            need_weights=True, average_attn_weights=False)
        output_query, weights_query = block.self_attention_between_datapoints(
            source[:, N_CONTEXT:], source_context, source_context,
            need_weights=True, average_attn_weights=False)
        weights = torch.cat([weights_context, weights_query], 2)
        projected_values = values(block.self_attention_between_datapoints, source_context)
        mixed = (weights @ projected_values).transpose(1, 2).reshape(columns, rows, width)
        reconstructed = block.self_attention_between_datapoints.out_proj(mixed)
        raw_output = torch.cat([output_context, output_query], 1)
        mixing_checks.append(float((raw_output - reconstructed).abs().max()))
        normalization_checks.append(float((weights.sum(-1) - 1).abs().max()))
        # Transpose to query, head, context-source row for straightforward rendering.
        row_weights = pack(weights_query[-1].transpose(0, 1))
        z = block.norm2((raw_output + source).reshape(1, columns, rows, width).transpose(1, 2))
        z = block.norm3(block.linear2(F.gelu(block.linear1(z))) + z)
        blocks.append(dict(block=index, feature_target_weights=feature_weights,
                           row_target_weights=row_weights))

    logits = model.decoder(z[:, N_CONTEXT:, -1, :])
    error = float((logits - native).abs().max())
    assert torch.allclose(logits, native, atol=2e-5, rtol=2e-5), error
    assert max(normalization_checks) < 2e-6
    assert max(mixing_checks) < 2e-5
    return dict(n_noise=count, n_features=count + 2,
                noise_x=pack(torch.from_numpy(features[:, 2:])),
                logits=pack(logits[0]), probabilities=pack(logits.softmax(-1)[0]),
                initial_embeddings=initial, final_embeddings=pack(z[0, :, tracked]),
                blocks=blocks,
                checks=dict(max_logit_difference=error,
                            max_attention_rowsum_error=max(normalization_checks),
                            max_value_mixing_difference=max(mixing_checks)))


def noise_replicates(model, signal, labels):
    records = []
    for seed in REPLICATE_SEEDS:
        noise = np.random.default_rng(seed).normal(size=(len(signal), max(COUNTS))).astype(np.float32)
        for count in COUNTS[1:]:
            p = predict(model, with_noise(signal, noise, count), labels)[:, 1]
            records.append(dict(seed=seed, n_noise=count, probabilities=p.astype(float).tolist()))
    summary = []
    for count in COUNTS[1:]:
        ps = np.array([r['probabilities'] for r in records if r['n_noise'] == count])
        summary.append(dict(n_noise=count, mean=ps.mean(0).tolist(),
                            sd=ps.std(0, ddof=1).tolist(), minimum=ps.min(0).tolist(),
                            maximum=ps.max(0).tolist(), q10=np.quantile(ps, .1, axis=0).tolist(),
                            q90=np.quantile(ps, .9, axis=0).tolist()))
    return dict(n=len(REPLICATE_SEEDS), seeds=REPLICATE_SEEDS, records=records, summary=summary,
                scope='Independent noise draws for the same displayed context and four queries; not confidence intervals.')


def evaluate(model):
    records = []
    started = time.perf_counter()
    for index, seed in enumerate(EVALUATION_SEEDS):
        x, y = context(seed)
        rng = np.random.default_rng(seed + 100000)
        ids = rng.integers(0, 4, N_TEST)
        oracle = np.where(np.isin(ids, [0, 3]), P_MATCH, 1 - P_MATCH)
        test_y = rng.binomial(1, oracle)
        signal = np.concatenate([x, QUERIES[ids]])
        noise_seed = seed + 200000
        noise = np.random.default_rng(noise_seed).normal(size=(N_CONTEXT + N_TEST, max(COUNTS))).astype(np.float32)
        for count in COUNTS:
            if count == 0:
                p = predict(model, np.concatenate([x, QUERIES]), y)[ids, 1]
            else:
                features = with_noise(signal, noise, count)
                chunks = [predict(model, np.concatenate([features[:N_CONTEXT],
                          features[N_CONTEXT + lo:N_CONTEXT + lo + CHUNK]]), y)[:, 1]
                          for lo in range(0, N_TEST, CHUNK)]
                p = np.concatenate(chunks)
            records.append(dict(seed=seed, noise_seed=noise_seed, n_noise=count,
                                auc=float(roc_auc_score(test_y, p)),
                                log_loss=float(log_loss(test_y, p, labels=[0, 1])),
                                mean_predicted_survival=float(p.mean())))
        records.append(dict(seed=seed, n_noise=None, condition='oracle',
                            auc=float(roc_auc_score(test_y, oracle)),
                            log_loss=float(log_loss(test_y, oracle, labels=[0, 1]))))
        if (index + 1) % 8 == 0:
            print(json.dumps(dict(evaluation_contexts=index + 1,
                                  seconds=round(time.perf_counter() - started, 1))), flush=True)
    summary = []
    for count in COUNTS:
        rs = [r for r in records if r['n_noise'] == count and 'condition' not in r]
        base = [r for r in records if r['n_noise'] == 0 and 'condition' not in r]
        delta = np.array([r['auc'] - b['auc'] for r, b in zip(rs, base)])
        summary.append(dict(n_noise=count, n_seeds=len(rs),
                            mean_auc=float(np.mean([r['auc'] for r in rs])),
                            sd_auc=float(np.std([r['auc'] for r in rs], ddof=1)),
                            mean_log_loss=float(np.mean([r['log_loss'] for r in rs])),
                            mean_auc_difference=float(delta.mean()),
                            se_paired_auc_difference=float(delta.std(ddof=1) / np.sqrt(len(delta)))))
    return dict(seeds=EVALUATION_SEEDS, n_context=N_CONTEXT, n_test=N_TEST,
                sampling='Same contexts, true predictors, and test outcomes as the original evaluation; independent noise per context/test row, nested across column counts.',
                unchanged_test_outcomes=True, query_chunk_size=CHUNK,
                records=records, summary=summary, seconds=time.perf_counter() - started)


def main():
    started = time.perf_counter()
    checkpoint = torch.load(HERE / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model = NanoTabPFNModel(**checkpoint['config'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    x, labels = context(CONTEXT_SEED)
    signal = np.concatenate([x, QUERIES])
    full_noise = np.random.default_rng(NOISE_SEED).normal(size=(len(signal), max(COUNTS))).astype(np.float32)
    conditions = [trace(model, with_noise(signal, full_noise, n), labels, n) for n in COUNTS]
    for c in conditions:
        assert c['initial_embeddings'] == conditions[0]['initial_embeddings']
        assert np.array_equal(np.array(c['noise_x']), np.round(full_noise[:, :c['n_noise']].astype(np.float64), 6))
    original = json.loads((OUT.parent / 'nano-traces.json').read_text())
    assert np.max(np.abs(np.array(conditions[0]['probabilities']) -
                         np.array(original['conditions']['original']['probabilities']))) <= 1e-6
    assert conditions[0]['initial_embeddings'] == original['conditions']['original']['stages'][0]['embeddings']
    assert conditions[0]['final_embeddings'] == original['conditions']['original']['stages'][-1]['embeddings']
    meta = dict(noise_counts=COUNTS, noise_seed=NOISE_SEED, context_seed=CONTEXT_SEED,
                checkpoint_sha256=hashlib.sha256((HERE / 'checkpoint.pt').read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                noise_distribution='Independent N(0,1), independent of bear, response, and survival; standardized using each context column.',
                noise_nested=True, n_context=N_CONTEXT, n_queries=len(QUERIES), frozen_checkpoint=True,
                training_feature_range=[2, 5], tracked_columns=['Brown', 'Lie down', 'Target'],
                layouts=dict(embeddings='row, tracked-column, coordinate',
                             feature_target_weights='query, head, source-column (Brown, Lie down, noise columns, Target)',
                             row_target_weights='query, head, context-source-row'),
                scope='Three noise columns gives five features, within the training range. Sixteen and sixty-four noise columns exceed the 2–5-feature training range; this is a stress test of this educational checkpoint.',
                versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__))
    result = dict(meta=meta, context=dict(x=x.astype(int).tolist(), y=labels.astype(int).tolist()),
                  queries=dict(x=QUERIES.astype(int).tolist()), conditions=conditions)
    OUT.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps(dict(traces_ready=str(OUT), predictions=[dict(n_noise=c['n_noise'],
                      p=[p[1] for p in c['probabilities']]) for c in conditions])), flush=True)
    result['replicates'] = noise_replicates(model, signal, labels)
    result['evaluation'] = evaluate(model)
    prior_auc = original['evaluation']['summary']['original']['mean_auc']
    assert abs(result['evaluation']['summary'][0]['mean_auc'] - prior_auc) < 1e-12
    result['meta']['runtime_seconds'] = time.perf_counter() - started
    OUT.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    verification = dict(noise_trace_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
                        script_sha256=meta['script_sha256'], checkpoint_sha256=meta['checkpoint_sha256'],
                        baseline_matches_original=True, original_cell_initial_embeddings_unchanged=True,
                        nested_noise_prefixes_match=True, evaluation_baseline_matches_original=True,
                        checks=[dict(n_noise=c['n_noise'], **c['checks']) for c in conditions],
                        runtime_seconds=result['meta']['runtime_seconds'])
    (HERE / 'noise-verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(dict(bytes=OUT.stat().st_size, evaluation=result['evaluation']['summary'],
                          runtime_seconds=result['meta']['runtime_seconds'])), flush=True)


if __name__ == '__main__':
    main()
