"""Extend the measured noise sweep with nested 256- and 1,024-row contexts.

The original sixteen context rows, test rows, labels, and noise remain fixed.
Extra context is independently generated in balanced sixteen-row blocks. No
outcomes select contexts, models, hyperparameters, or reported cells.

Run one complete worker::

    python examples/nanotabpfn/context_sweep.py --seed 71000 --n-context 1024 --output context-1024-71000.json

Largest-cell pilot::

    python examples/nanotabpfn/context_sweep.py --seed 71000 --n-context 1024 --counts 0,10,64 --output pilot-context.json

Aggregate all 24 complete workers plus the published sixteen-row baseline::

    python examples/nanotabpfn/context_sweep.py --aggregate context-*.json --output context-sweep.json

Dependencies and pinned model weights are the same as noise_sweep.py. Each
completed measurement is saved atomically and emitted as CTX_RECORD; CTX_META
contains final per-worker provenance and inference checks.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import time

import noise_sweep as base

HERE = Path(__file__).resolve().parent
LARGER_CONTEXTS = [256, 1024]
CONTEXTS = [16, *LARGER_CONTEXTS]
CHECK_COUNTS = [0, 10, 64]
NANO_QUERY_CHUNK = base.N_TEST
BASELINE = HERE.parents[1] / "docs/nanotabpfn/data/noise-sweep-results.mjs"


def nested_task(seed, n_context):
    """Preserve the published task and append an independent, nested pool."""
    import numpy as np
    from export_traces import QUERIES

    original = base.task_data(seed)
    signal, labels, test_y, oracle, noise, ids = original
    rng = np.random.default_rng(seed + 300000)
    blocks, outcomes = [], []
    for _ in range((max(CONTEXTS) - base.N_CONTEXT) // 16):
        block = np.tile(QUERIES, (4, 1)).copy()
        rng.shuffle(block)
        probability = np.where(block[:, 0] == block[:, 1], base.ORACLE_AUC, 1 - base.ORACLE_AUC)
        blocks.append(block)
        outcomes.append(rng.binomial(1, probability).astype(np.float32))
    extra_x, extra_y = np.concatenate(blocks), np.concatenate(outcomes)
    extra_noise = np.random.default_rng(seed + 400000).normal(size=(len(extra_x), 64)).astype(np.float32)
    additional = n_context - base.N_CONTEXT
    full_signal = np.concatenate([signal[:16], extra_x[:additional], signal[16:]])
    full_y = np.concatenate([labels, extra_y[:additional]])
    full_noise = np.concatenate([noise[:16], extra_noise[:additional], noise[16:]])
    assert np.array_equal(full_signal[n_context:], signal[16:])
    assert np.array_equal(full_noise[n_context:], noise[16:])
    assert np.array_equal(full_y[:16], labels)
    assert all((full_signal[:n_context] == pair).all(1).sum() == n_context // 4 for pair in QUERIES)
    pool_hashes = {"signal": base.sha_array(extra_x), "labels": base.sha_array(extra_y),
                   "noise_64": base.sha_array(extra_noise)}
    return (full_signal, full_y, test_y, oracle, full_noise, ids), original, pool_hashes


def metadata(args, data, original, pool_hashes):
    signal, labels, test_y, oracle, noise, _ = data
    original_meta = base.protocol_metadata(args.seed, args.models, args.counts, original)
    meta = dict(original_meta)
    meta.update({
        "protocol": "nested-bear-context-and-noise-sweep-v1",
        "n_context": args.n_context,
        "prespecified_context_sizes": CONTEXTS,
        "base_protocol": original_meta["protocol"],
        "base_input_sha256": original_meta["input_sha256"],
        "input_sha256": {"signal": base.sha_array(signal), "context_y": base.sha_array(labels),
                         "test_y": base.sha_array(test_y), "noise_64": base.sha_array(noise)},
        "expanded_context_pool_sha256": pool_hashes,
        "extra_context_seed": args.seed + 300000,
        "extra_context_noise_seed": args.seed + 400000,
        "context_sampling": "Original sixteen rows, followed by independent balanced sixteen-row blocks; each block has four of every binary feature pair and independent Bernoulli labels.",
        "nesting": "The 256-row context is a prefix of the 1,024-row context; all original sixteen context rows and all 2,000 held-out rows, outcomes, and noise values are unchanged.",
        "nano_scope": "Frozen educational weights pretrained on 8, 12, 16, or 24 context rows and 2–5 predictors. Both larger context sizes, and four or more noise columns, are outside that training range.",
        "nano_query_chunk_size": NANO_QUERY_CHUNK,
        "tabicl_execution": "Unmodified native CPU fit and KV-cache inference, four ensemble members, ensemble batch size one; independent held-out query chunks of 256.",
    })
    meta["source_sha256"] = {**original_meta["source_sha256"], "context_sweep.py": base.sha_file(__file__)}
    return meta


def nano_predict(model, train_x, labels, test_x, chunk=NANO_QUERY_CHUNK):
    import numpy as np
    import torch

    output = []
    with torch.inference_mode():
        y = torch.from_numpy(labels).reshape(1, len(labels), 1)
        for start in range(0, len(test_x), chunk):
            x = torch.from_numpy(np.concatenate([train_x, test_x[start:start + chunk]])).unsqueeze(0)
            output.append(model((x, y), len(labels)).softmax(-1)[0, :, 1].numpy())
    return np.concatenate(output)


def validate_nano(model, train_x, labels, test_x, count):
    import numpy as np

    sample = test_x[:128]
    full = nano_predict(model, train_x, labels, sample, chunk=128)
    split = nano_predict(model, train_x, labels, sample, chunk=64)
    difference = float(np.max(np.abs(full - split)))
    if not np.allclose(full, split, atol=2e-5, rtol=2e-5):
        raise AssertionError(f"Nano query-batch parity failed: {difference}")
    return {"model": "nanotabpfn", "n_noise": count, "n_queries": 128, "split": [64, 64],
            "max_absolute_probability_difference": difference, "atol": 2e-5, "rtol": 2e-5,
            "context_retained": len(labels), "passed": True}


def validate_tabicl(clf, test_x, count, n_context):
    check = base.validate_query_chunks(clf, test_x, count)
    check["context_retained"] = n_context
    return check


def run(args):
    import numpy as np
    import torch
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    torch.set_num_threads(base.THREADS)
    data, original, pool_hashes = nested_task(args.seed, args.n_context)
    signal, labels, test_y, oracle, noise, ids = data
    meta = metadata(args, data, original, pool_hashes)
    result = {"metadata": meta, "records": [], "chunk_validation": [], "complete": False}
    if args.output.exists():
        result = json.loads(args.output.read_text())
        if result["metadata"] != meta:
            raise ValueError("Existing output has different data, settings, versions, or source hashes.")
    done = {(r["model"], r["n_noise"]) for r in result["records"]}
    if len(done) != len(result["records"]):
        raise ValueError("Duplicate existing measurements.")
    for record in result["records"]:
        base.emit("CTX_RECORD", record)
    nano = base.load_nano() if "nanotabpfn" in args.models else None
    checkpoint = base.tabicl_checkpoint() if "tabicl_v2" in args.models else None
    started = time.perf_counter()
    for count in args.counts:
        features = np.column_stack([signal, noise[:, :count]]).astype(np.float32)
        train_x, test_x = features[:args.n_context], features[args.n_context:]
        feature_hash = base.sha_array(features)
        test_hash = base.sha_array(test_x)
        for name in args.models:
            if (name, count) in done:
                continue
            base.emit("CTX_START", {"seed": args.seed, "n_context": args.n_context, "n_noise": count, "model": name})
            begin = time.perf_counter()
            validation_seconds, fit_seconds = 0.0, 0.0
            if name == "nanotabpfn":
                if count in CHECK_COUNTS:
                    check_start = time.perf_counter()
                    result["chunk_validation"].append(validate_nano(nano, train_x, labels, test_x, count))
                    validation_seconds = time.perf_counter() - check_start
                if count == 0:
                    from export_traces import QUERIES
                    probabilities = nano_predict(nano, train_x, labels, QUERIES)[ids]
                else:
                    probabilities = nano_predict(nano, train_x, labels, test_x)
            elif name == "random_forest":
                clf = RandomForestClassifier(n_estimators=500, criterion="gini", bootstrap=True,
                    max_features="sqrt", max_depth=None, min_samples_leaf=1,
                    n_jobs=base.THREADS, random_state=args.seed)
                clf.fit(train_x, labels.astype(int))
                fit_seconds = time.perf_counter() - begin
                probabilities = clf.predict_proba(test_x)[:, list(clf.classes_).index(1)]
                del clf
            else:
                clf = base.tabicl_classifier(args.seed, checkpoint)
                clf.fit(train_x, labels.astype(int))
                fit_seconds = time.perf_counter() - begin
                if count in CHECK_COUNTS:
                    check_start = time.perf_counter()
                    result["chunk_validation"].append(validate_tabicl(clf, test_x, count, args.n_context))
                    validation_seconds = time.perf_counter() - check_start
                probabilities = np.concatenate([
                    clf.predict_proba(test_x[lo:lo + base.QUERY_CHUNK])[:, list(clf.classes_).index(1)]
                    for lo in range(0, base.N_TEST, base.QUERY_CHUNK)])
                del clf
                gc.collect()
            probabilities = np.asarray(probabilities)
            if probabilities.shape != (base.N_TEST,) or not np.isfinite(probabilities).all():
                raise AssertionError("Incomplete or nonfinite held-out predictions.")
            if np.any((probabilities < 0) | (probabilities > 1)):
                raise AssertionError("Probabilities outside [0,1].")
            record = {"seed": args.seed, "model": name, "n_context": args.n_context,
                      "n_noise": count, "n_features": count + 2, "n_test": base.N_TEST,
                      "auc": float(roc_auc_score(test_y, probabilities)),
                      "brier": float(brier_score_loss(test_y, probabilities)),
                      "log_loss": float(log_loss(test_y, probabilities, labels=[0, 1])),
                      "oracle_test_auc": meta["oracle_test_auc"], "features_sha256": feature_hash,
                      "test_features_sha256": test_hash, "predictions_sha256": base.sha_array(probabilities),
                      "fit_seconds": fit_seconds, "validation_seconds": validation_seconds,
                      "total_seconds": time.perf_counter() - begin}
            result["records"].append(record)
            done.add((name, count))
            base.save_json(args.output, result)
            base.emit("CTX_RECORD", record)
    result["complete"] = len(done) == len(args.models) * len(args.counts)
    result["invocation_seconds"] = time.perf_counter() - started
    base.save_json(args.output, result)
    base.emit("CTX_META", {**meta, "complete": result["complete"], "record_count": len(result["records"]),
                          "chunk_validation": result["chunk_validation"], "invocation_seconds": result["invocation_seconds"]})


def baseline_json(path):
    text = Path(path).read_text()
    if Path(path).suffix == ".mjs":
        text = text.split("export const noiseSweepResults = ", 1)[1].strip().removesuffix(";")
    return json.loads(text)


def aggregate(paths, baseline_path, output):
    baseline = baseline_json(baseline_path)
    if baseline["metadata"]["seeds"] != base.SEEDS or baseline["metadata"]["noise_counts"] != base.COUNTS:
        raise ValueError("Incompatible baseline seed/count grid.")
    if baseline["metadata"]["n_context"] != 16:
        raise ValueError("Expected the published sixteen-row baseline.")
    baseline_meta = {m["seed"]: m for m in baseline["seed_metadata"]}
    records = [dict(r) for r in baseline["records"]]
    seed_meta, checks = [], []
    invariant = None
    documents = [json.loads(Path(p).read_text()) for p in paths]
    if len(documents) != len(base.SEEDS) * len(LARGER_CONTEXTS):
        raise ValueError("Expected exactly 24 complete context/seed outputs.")
    for document in documents:
        m = document["metadata"]
        if not document.get("complete") or m["requested_counts"] != base.COUNTS or m["requested_models"] != base.MODELS:
            raise ValueError("Cannot aggregate incomplete workers or pilots.")
        signature = {k: m[k] for k in ["protocol", "n_test", "query_chunk_size", "nano_query_chunk_size", "cpu_threads",
                     "source_sha256", "nano_checkpoint_sha256", "tabicl_checkpoint", "settings", "versions", "tabicl_execution"]}
        if invariant is None:
            invariant = signature
        if signature != invariant:
            raise ValueError("Larger-context workers differ in source, software, checkpoints, or settings.")
        bm = baseline_meta[m["seed"]]
        for key in ["n_test", "query_chunk_size", "cpu_threads", "nano_checkpoint_sha256", "tabicl_checkpoint", "settings", "versions"]:
            if m[key] != bm[key]:
                raise ValueError(f"Larger-context result differs from baseline in {key}.")
        if m["base_input_sha256"] != bm["input_sha256"]:
            raise ValueError("The original context/test data were changed.")
        if any(m["source_sha256"].get(k) != v for k, v in bm["source_sha256"].items()):
            raise ValueError("A baseline source dependency changed.")
        validations = document.get("chunk_validation", [])
        expected_checks = {(model, count) for model in ["nanotabpfn", "tabicl_v2"] for count in CHECK_COUNTS}
        if {(v["model"], v["n_noise"]) for v in validations if v["passed"]} != expected_checks:
            raise ValueError("Missing native query-batch validation.")
        for r in document["records"]:
            if (r["seed"], r["n_context"]) != (m["seed"], m["n_context"]):
                raise ValueError("Record worker identity mismatch.")
        records.extend(document["records"])
        seed_meta.append(m)
        checks.extend({"seed": m["seed"], "n_context": m["n_context"], **v} for v in validations)
    keys = [(r["model"], r["seed"], r["n_context"], r["n_noise"]) for r in records]
    expected = {(model, seed, n, count) for model in base.MODELS for seed in base.SEEDS for n in CONTEXTS for count in base.COUNTS}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing, duplicate, or unexpected model/seed/context/noise cells.")
    for seed in base.SEEDS:
        metas = [m for m in seed_meta if m["seed"] == seed]
        if len({json.dumps(m["expanded_context_pool_sha256"], sort_keys=True) for m in metas}) != 1:
            raise ValueError("Contexts do not share the same nested additional pool.")
        for count in base.COUNTS:
            for n in CONTEXTS:
                cells = [r for r in records if (r["seed"], r["n_context"], r["n_noise"]) == (seed, n, count)]
                if len({r["features_sha256"] for r in cells}) != 1:
                    raise ValueError("Models received different features.")
            cells = [r for r in records if r["seed"] == seed and r["n_noise"] == count and r["n_context"] != 16]
            if len({r["test_features_sha256"] for r in cells}) != 1:
                raise ValueError("Held-out inputs changed across context sizes.")
    summary = []
    for n in CONTEXTS:
        for model in base.MODELS:
            for count in base.COUNTS:
                cells = sorted((r for r in records if (r["n_context"], r["model"], r["n_noise"]) == (n, model, count)), key=lambda r: r["seed"])
                values = [r["auc"] for r in cells]
                sd = statistics.stdev(values)
                summary.append({"n_context": n, "model": model, "n_noise": count, "n_seeds": len(values),
                                "mean_auc": statistics.mean(values), "sd_auc": sd, "se_auc": sd / math.sqrt(len(values)),
                                "seed_aucs": values})
    result = {"metadata": {**invariant, "seeds": base.SEEDS, "context_sizes": CONTEXTS, "noise_counts": base.COUNTS,
                            "models": base.MODELS, "model_labels": base.MODEL_LABELS,
                            "population_oracle_auc": base.ORACLE_AUC, "matched_across_models": True,
                            "nested_contexts": True, "test_labels_used_for_selection": False,
                            "noise_distribution": "Independent standard-normal columns, nested across all counts and fixed across context sizes.",
                            "nano_scope": seed_meta[0]["nano_scope"],
                            "baseline_source_sha256": base.sha_file(baseline_path),
                            "worker_source_sha256": {Path(p).name: base.sha_file(p) for p in paths},
                            "below_axis_floor": [s for s in summary if s["mean_auc"] < .5]},
              "summary": summary, "records": sorted(records, key=lambda r: (r["n_context"], r["seed"], r["n_noise"], r["model"])),
              "seed_metadata": baseline["seed_metadata"] + sorted(seed_meta, key=lambda m: (m["n_context"], m["seed"])),
              "chunk_validation": baseline["chunk_validation"] + checks,
              "baseline_metadata": baseline["metadata"]}
    base.save_json(output, result)
    base.emit("CTX_AGGREGATE", {"records": len(records), "series_points": len(summary), "context_sizes": CONTEXTS,
                               "seeds": len(base.SEEDS), "noise_counts": len(base.COUNTS), "output": str(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, choices=base.SEEDS)
    parser.add_argument("--n-context", type=int, choices=LARGER_CONTEXTS)
    parser.add_argument("--counts", type=base.parse_counts, default=base.COUNTS)
    parser.add_argument("--models", type=base.parse_models, default=base.MODELS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aggregate", nargs="+")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.aggregate, args.baseline, args.output)
    elif args.seed is None or args.n_context is None:
        parser.error("--seed and --n-context are required for measurement")
    else:
        run(args)


if __name__ == "__main__":
    main()
