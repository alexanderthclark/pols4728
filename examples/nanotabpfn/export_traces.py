"""Export exact forward-pass traces and held-out evaluations of the frozen model."""
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score
from model import NanoTabPFNModel

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'docs' / 'nanotabpfn' / 'data'
CONTEXT_SEED = 20261129
SHUFFLE_SEED = 20261130
EVALUATION_SEEDS = list(range(71000, 71064))
N_CONTEXT = 16
QUERIES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
P_MATCH = 1 / (1 + math.exp(-1))
torch.set_num_threads(2)


def pack(tensor):
    return np.round(tensor.detach().cpu().numpy().astype(np.float64), 6).tolist()


def context(seed):
    rng = np.random.default_rng(seed)
    x = np.tile(QUERIES, (4, 1))
    x = x[rng.permutation(N_CONTEXT)]
    probability = np.where(x[:, 0] == x[:, 1], P_MATCH, 1 - P_MATCH)
    y = rng.binomial(1, probability).astype(np.float32)
    return x, y


def values(module, sources):
    d, h = module.embed_dim, module.num_heads
    projected = F.linear(sources, module.in_proj_weight[2*d:], module.in_proj_bias[2*d:])
    batch, length, _ = projected.shape
    return projected.reshape(batch, length, h, d // h).transpose(1, 2)


@torch.no_grad()
def trace(model, x, labels):
    x_src = torch.from_numpy(np.concatenate([x, QUERIES])).unsqueeze(0)
    y_src = torch.from_numpy(labels).reshape(1, N_CONTEXT, 1)
    uninstrumented = model((x_src, y_src), N_CONTEXT)
    z = torch.cat([model.feature_encoder(x_src, N_CONTEXT), model.target_encoder(y_src, 20)], 2)
    stages = [dict(id='embed', embeddings=pack(z[0]))]
    checks = []
    mixing_checks = []
    for index, block in enumerate(model.transformer_blocks, 1):
        _, rows, columns, width = z.shape
        sources = z.reshape(rows, columns, width)
        output, weights = block.self_attention_between_features(
            sources, sources, sources, need_weights=True, average_attn_weights=False)
        v = values(block.self_attention_between_features, sources)
        mixed = (weights @ v).transpose(1, 2).reshape(rows, columns, width)
        reconstructed = block.self_attention_between_features.out_proj(mixed)
        mixing_checks.append(float((output - reconstructed).abs().max()))
        z = block.norm1((output + sources).reshape(1, rows, columns, width))
        assert weights.shape == (20, 4, 3, 3)
        checks.append(float((weights.sum(-1) - 1).abs().max()))
        stages.append(dict(id=f'block{index}-feature', embeddings=pack(z[0]),
                           attention=dict(kind='feature', weights=pack(weights), values=pack(v))))

        sources = z.transpose(1, 2).reshape(columns, rows, width)
        context_sources = sources[:, :N_CONTEXT]
        out_context, w_context = block.self_attention_between_datapoints(
            context_sources, context_sources, context_sources,
            need_weights=True, average_attn_weights=False)
        out_query, w_query = block.self_attention_between_datapoints(
            sources[:, N_CONTEXT:], context_sources, context_sources,
            need_weights=True, average_attn_weights=False)
        weights = torch.cat([w_context, w_query], dim=2)
        v = values(block.self_attention_between_datapoints, context_sources)
        mixed = (weights @ v).transpose(1, 2).reshape(columns, rows, width)
        reconstructed = block.self_attention_between_datapoints.out_proj(mixed)
        mixing_checks.append(float((torch.cat([out_context, out_query], dim=1) - reconstructed).abs().max()))
        output = torch.cat([out_context, out_query], dim=1) + sources
        z = block.norm2(output.reshape(1, columns, rows, width).transpose(1, 2))
        assert weights.shape == (3, 4, 20, 16)
        assert v.shape == (3, 4, 16, 24)
        checks.append(float((weights.sum(-1) - 1).abs().max()))
        stages.append(dict(id=f'block{index}-row', embeddings=pack(z[0]),
                           attention=dict(kind='row', weights=pack(weights), values=pack(v))))

        z = block.norm3(block.linear2(F.gelu(block.linear1(z))) + z)
        stages.append(dict(id=f'block{index}-mlp', embeddings=pack(z[0])))
    logits = model.decoder(z[:, N_CONTEXT:, -1, :])
    delta = float((logits - uninstrumented).abs().max())
    assert torch.allclose(logits, uninstrumented, atol=2e-5, rtol=2e-5), delta
    assert max(checks) < 1e-6
    assert max(mixing_checks) < 2e-5
    return dict(labels=labels.astype(int).tolist(), placeholder=float(labels.mean()),
                logits=pack(logits[0]), probabilities=pack(logits.softmax(-1)[0]), stages=stages,
                checks=dict(max_logit_difference=delta, max_attention_rowsum_error=max(checks),
                            max_value_mixing_difference=max(mixing_checks)))


@torch.no_grad()
def predictions(model, x, labels):
    features = torch.from_numpy(np.concatenate([x, QUERIES])).unsqueeze(0)
    targets = torch.from_numpy(labels).reshape(1, N_CONTEXT, 1)
    return model((features, targets), N_CONTEXT).softmax(-1)[0, :, 1].numpy()


def evaluate(model):
    records = []
    for seed in EVALUATION_SEEDS:
        x, y = context(seed)
        rng = np.random.default_rng(seed + 100000)
        pair_ids = rng.integers(0, 4, 2000)
        oracle = np.where(np.isin(pair_ids, [0, 3]), P_MATCH, 1 - P_MATCH)
        test_y = rng.binomial(1, oracle)
        conditions = dict(original=y, shuffled=rng.permutation(y), flipped=1-y, allzero=np.zeros_like(y))
        for name, labels in conditions.items():
            prob4 = predictions(model, x, labels)
            pred = prob4[pair_ids]
            records.append(dict(seed=seed, condition=name, n_context=16, n_test=2000,
                                auc=float(roc_auc_score(test_y, pred)),
                                log_loss=float(log_loss(test_y, pred, labels=[0, 1])),
                                mean_predicted_survival=float(pred.mean())))
        records.append(dict(seed=seed, condition='oracle', n_context=16, n_test=2000,
                            auc=float(roc_auc_score(test_y, oracle)),
                            log_loss=float(log_loss(test_y, oracle, labels=[0, 1])),
                            mean_predicted_survival=float(oracle.mean())))
    summary = {}
    for name in ['original', 'shuffled', 'flipped', 'allzero', 'oracle']:
        rows = [r for r in records if r['condition'] == name]
        summary[name] = dict(n_seeds=len(rows), mean_auc=float(np.mean([r['auc'] for r in rows])),
                             sd_auc=float(np.std([r['auc'] for r in rows], ddof=1)),
                             mean_log_loss=float(np.mean([r['log_loss'] for r in rows])),
                             mean_predicted_survival=float(np.mean([r['mean_predicted_survival'] for r in rows])))
    return dict(seeds=EVALUATION_SEEDS, n_context=16, n_test=2000, n_features=2, n_distractors=0,
                sampling='Four context examples of each B/A pair; independent stochastic labels. IID test encounters.',
                unchanged_test_outcomes=True, summary=summary, records=records)


if __name__ == '__main__':
    checkpoint = torch.load(HERE / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model = NanoTabPFNModel(**checkpoint['config'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    assert checkpoint['steps'] == 3000, 'Export only the prespecified final training step'
    x, y = context(CONTEXT_SEED)
    labels = dict(original=y, shuffled=np.random.default_rng(SHUFFLE_SEED).permutation(y),
                  flipped=1-y, allzero=np.zeros_like(y))
    conditions = {name: trace(model, x, ys) for name, ys in labels.items()}
    original = conditions['original']['stages']
    shuffled = conditions['shuffled']['stages']
    assert np.array_equal(np.array(original[0]['embeddings'])[16:], np.array(shuffled[0]['embeddings'])[16:])
    assert np.array_equal(np.array(original[1]['attention']['weights'])[16:], np.array(shuffled[1]['attention']['weights'])[16:])
    evaluation = evaluate(model)
    checkpoint_hash = hashlib.sha256((HERE / 'checkpoint.pt').read_bytes()).hexdigest()
    metadata = dict(
        name='Locally pretrained nanoTabPFN', config=checkpoint['config'],
        parameter_count=sum(p.numel() for p in model.parameters()),
        source_commit='6071eec58a1a3225854480125001d5a62e279f6d',
        source_url='https://github.com/automl/nanoTabPFN/blob/6071eec58a1a3225854480125001d5a62e279f6d/model.py',
        source_sha256=hashlib.sha256((HERE / 'model.py').read_bytes()).hexdigest(),
        checkpoint_sha256=checkpoint_hash, training_seed=checkpoint['seed'],
        training_steps=checkpoint['steps'], training_tasks=checkpoint['steps'] * 16,
        prior='Equal mixture of sparse logistic-linear, pair-interaction, random neural, and four-leaf threshold-tree mechanisms; 2–5 binary/continuous features; random scaling/location; noisy binary targets; 8/12/16/24 context rows.',
        checkpoint_scope='Educational local pretraining. This is the pinned nanoTabPFN architecture with new weights; not the paper checkpoint, TabPFN, or TabICLv2.',
        official_prior_download='Unavailable: Figshare network DNS lookup failed; synthetic prior is implemented in pretrain.py.',
        context_seed=CONTEXT_SEED, shuffle_seed=SHUFFLE_SEED,
        context_sampling='Four of each predictor pair, shuffled once; stochastic labels drawn once from the fixed seed, without inspecting results.',
        p_match=P_MATCH, p_mismatch=1-P_MATCH,
        condition_names=['original', 'shuffled', 'flipped', 'allzero'],
        feature_names=['Bear', 'Response'], feature_encoding=[{'0':'Black','1':'Brown'},{'0':'Fight','1':'Lie down'}],
        outcome_names=['Did not survive','Survived'],
        stage_order=[s['id'] for s in original],
        attention_layout=dict(feature_weights='row,head,reader-column,source-column',
                              row_weights='column,head,reader-row,context-source-row',
                              feature_values='row,head,source-column,head-coordinate',
                              row_values='column,head,context-source-row,head-coordinate'),
        notes=['All conditions share one checkpoint and all feature values.',
               'All-zero context retains both output classes; the default one-class wrapper is bypassed.',
               'Query-target placeholder is the context-label mean and changes in allzero/flipped conditions.',
               'No query row supplies a key or value in row attention.',
               'The visual shows head zero by default without selection based on its pattern.',
               'Recorded tensors are rounded to six decimals; traces are checked before rounding.',
               'Attention weights are mixing coefficients, not feature importance.'],
        versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__))
    data = dict(meta=metadata, context=dict(x=x.astype(int).tolist(), y=y.astype(int).tolist()),
                queries=dict(x=QUERIES.astype(int).tolist()), conditions=conditions, evaluation=evaluation)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'nano-traces.json').write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
    (HERE / 'evaluation.json').write_text(json.dumps(evaluation, indent=2) + '\n')
    (HERE / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(dict(bytes=(OUT/'nano-traces.json').stat().st_size,
                          probabilities={k:v['probabilities'] for k,v in conditions.items()},
                          evaluation=evaluation['summary'], checks={k:v['checks'] for k,v in conditions.items()}), indent=2))
