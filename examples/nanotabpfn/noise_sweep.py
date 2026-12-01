"""Matched, measured bear-noise sweep; no fitting choices use held-out labels.

One GitHub Actions worker runs one prespecified seed::

    python examples/nanotabpfn/noise_sweep.py --seed 71000 --output seed-71000.json

Quick pilot (the complete protocol is otherwise unchanged)::

    python examples/nanotabpfn/noise_sweep.py --seed 71000 --counts 0,64 --output pilot.json

Aggregate the 12 complete seed outputs::

    python examples/nanotabpfn/noise_sweep.py --aggregate seed-*.json --output noise-sweep.json

Dependencies: numpy, torch, scikit-learn, tabicl==2.2.0, huggingface-hub.
The TabICLv2 checkpoint is downloaded at a pinned revision and SHA-256 checked.
Each completed cell is saved immediately and printed as a SWEEP_RECORD log line.
SWEEP_META contains the final metadata. Existing outputs resume only if their
protocol, input hashes, software versions, and source/checkpoint hashes agree.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time


HERE = Path(__file__).resolve().parent
SEEDS = list(range(71000, 71012))
COUNTS = list(range(65))
MODELS = ["nanotabpfn", "tabicl_v2", "random_forest"]
N_CONTEXT, N_TEST, QUERY_CHUNK, THREADS = 16, 2000, 256, 2
ORACLE_AUC = 1 / (1 + math.exp(-1))
HF_REPO = "jingang/TabICL"
HF_REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
HF_FILENAME = "tabicl-classifier-v2-20260212.ckpt"
HF_SHA256 = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
MODEL_LABELS = {"nanotabpfn": "nanoTabPFN", "tabicl_v2": "TabICLv2", "random_forest": "Random forest"}


def emit(kind, data):
    print(kind + " " + json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(array):
    """Include shape and dtype, so identical byte strings have no shape ambiguity."""
    import numpy as np
    a = np.ascontiguousarray(array)
    header = json.dumps({"shape": list(a.shape), "dtype": a.dtype.str}, sort_keys=True).encode()
    return hashlib.sha256(header + b"\0" + a.tobytes()).hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def parse_counts(value):
    result = set()
    for item in value.split(","):
        if ":" in item:
            lo, hi = map(int, item.split(":"))
            result.update(range(lo, hi + 1))
        else:
            result.add(int(item))
    if not result or not result.issubset(COUNTS):
        raise argparse.ArgumentTypeError("Counts must be integers from 0 through 64; ranges are inclusive.")
    return sorted(result)


def parse_models(value):
    aliases = {"nano": "nanotabpfn", "nanotabpfn": "nanotabpfn", "tabicl": "tabicl_v2", "tabiclv2": "tabicl_v2", "rf": "random_forest"}
    requested = {aliases.get(s.lower(), s.lower()) for s in value.split(",")}
    if not requested or not requested.issubset(MODELS):
        raise argparse.ArgumentTypeError("Models: nanotabpfn, tabicl_v2, random_forest")
    return [m for m in MODELS if m in requested]


def task_data(seed):
    """Exactly the generator and draw order in noise_experiment.evaluate()."""
    import numpy as np
    from export_traces import context, QUERIES
    context_x, context_y = context(seed)
    rng = np.random.default_rng(seed + 100000)
    ids = rng.integers(0, 4, N_TEST)
    oracle = np.where(np.isin(ids, [0, 3]), ORACLE_AUC, 1 - ORACLE_AUC)
    test_y = rng.binomial(1, oracle)
    signal = np.concatenate([context_x, QUERIES[ids]])
    # Always draw 64 columns, even in a pilot, to preserve every prefix bitwise.
    noise = np.random.default_rng(seed + 200000).normal(size=(N_CONTEXT + N_TEST, 64)).astype(np.float32)
    if len(np.unique(context_y)) != 2:
        raise ValueError("Prespecified context unexpectedly lacks a class; never silently resample it.")
    return signal, context_y, test_y, oracle, noise, ids


def protocol_metadata(seed, models, counts, data):
    from sklearn.metrics import roc_auc_score
    signal, context_y, test_y, oracle, noise, _ = data
    versions = {"python": platform.python_version()}
    for package in ["numpy", "torch", "scikit-learn", "tabicl", "huggingface-hub"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "protocol": "matched-bear-noise-sweep-v1", "seed": seed,
        "prespecified_seeds": SEEDS, "prespecified_noise_counts": COUNTS,
        "requested_models": models, "requested_counts": counts,
        "n_context": N_CONTEXT, "n_test": N_TEST,
        "context_sampling": "Four rows of each (Brown, Lie down) pair; shuffled; independent Bernoulli targets.",
        "test_sampling": "Independent uniform draws of the four signal pairs; independent Bernoulli targets.",
        "noise_distribution": "Independent N(0,1); the first k of the same 64 columns in every condition.",
        "noise_seed": seed + 200000, "test_seed": seed + 100000,
        "matched_across_models": True, "test_labels_used_for_selection": False,
        "population_oracle_auc": ORACLE_AUC,
        "oracle_test_auc": float(roc_auc_score(test_y, oracle)),
        "query_chunk_size": QUERY_CHUNK, "cpu_threads": THREADS,
        "input_sha256": {"signal": sha_array(signal), "context_y": sha_array(context_y),
                         "test_y": sha_array(test_y), "noise_64": sha_array(noise)},
        "source_sha256": {p: sha_file(HERE / p) for p in ["noise_sweep.py", "model.py", "export_traces.py"]},
        "nano_checkpoint_sha256": sha_file(HERE / "checkpoint.pt"),
        "nano_scope": "Locally pretrained educational checkpoint; trained with 2–5 predictors. Four or more noise columns exceed that training range.",
        "tabicl_checkpoint": {"repository": HF_REPO, "revision": HF_REVISION, "filename": HF_FILENAME, "sha256": HF_SHA256},
        "settings": {
            "nanotabpfn": {"frozen_checkpoint": True, "native_forward": True, "device": "cpu"},
            "tabicl_v2": {"n_estimators": 4, "batch_size": 1, "kv_cache": True, "device": "cpu", "use_amp": False,
                          "use_fa3": False, "offload_mode": False, "random_state": "data seed", "n_jobs": THREADS,
                          "preprocessing": "Native package preprocessing fitted only on context rows"},
            "random_forest": {"n_estimators": 500, "criterion": "gini", "bootstrap": True, "max_features": "sqrt",
                              "max_depth": None, "min_samples_leaf": 1, "random_state": "data seed", "n_jobs": THREADS},
        },
        "versions": versions,
    }


def load_nano():
    import torch
    from model import NanoTabPFNModel
    checkpoint = torch.load(HERE / "checkpoint.pt", map_location="cpu", weights_only=False)
    model = NanoTabPFNModel(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def nano_probabilities(model, train_x, train_y, test_x):
    import numpy as np
    import torch
    pieces = []
    with torch.inference_mode():
        for lo in range(0, len(test_x), QUERY_CHUNK):
            x = torch.from_numpy(np.concatenate([train_x, test_x[lo:lo + QUERY_CHUNK]])).unsqueeze(0)
            y = torch.from_numpy(train_y).reshape(1, N_CONTEXT, 1)
            pieces.append(model((x, y), N_CONTEXT).softmax(-1)[0, :, 1].numpy())
    return np.concatenate(pieces)


def tabicl_checkpoint():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME, revision=HF_REVISION)
    actual = sha_file(path)
    if actual != HF_SHA256:
        raise ValueError(f"TabICLv2 checkpoint SHA-256 mismatch: {actual}")
    return path


def tabicl_classifier(seed, checkpoint):
    from tabicl import TabICLClassifier
    return TabICLClassifier(n_estimators=4, batch_size=1, kv_cache=True,
                           model_path=checkpoint, checkpoint_version=HF_FILENAME,
                           device="cpu", use_amp=False, use_fa3=False, offload_mode=False,
                           allow_auto_download=False, random_state=seed, n_jobs=THREADS)


def validate_query_chunks(clf, test_x, count):
    """Split only independent held-out queries; retain the entire context cache."""
    import numpy as np
    sample = test_x[:128]
    full = clf.predict_proba(sample)
    chunks = np.concatenate([clf.predict_proba(sample[:64]), clf.predict_proba(sample[64:])])
    difference = float(np.max(np.abs(full - chunks)))
    if not np.allclose(full, chunks, atol=2e-5, rtol=2e-5):
        raise AssertionError(f"TabICLv2 query chunk parity failed at {count} noise columns: {difference}")
    return {"model": "tabicl_v2", "n_noise": count, "n_queries": 128, "split": [64, 64],
            "max_absolute_probability_difference": difference, "atol": 2e-5, "rtol": 2e-5,
            "context_retained": N_CONTEXT, "passed": True}


def run_seed(args):
    import numpy as np
    import torch
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    torch.set_num_threads(THREADS)
    data = task_data(args.seed)
    signal, labels, test_y, oracle, noise, ids = data
    meta = protocol_metadata(args.seed, args.models, args.counts, data)
    result = {"metadata": meta, "records": [], "chunk_validation": [], "complete": False}
    if Path(args.output).exists():
        existing = json.loads(Path(args.output).read_text())
        if existing.get("metadata") != meta:
            raise ValueError("Output exists with a different protocol/software/input signature; choose a new --output.")
        result = existing
    records = result["records"]
    done = {(r["model"], r["n_noise"]) for r in records}
    if len(done) != len(records):
        raise ValueError("Duplicate completed cells in output.")
    # Replay prior results so one successful log remains sufficient to reconstruct a resumed run.
    for record in records:
        emit("SWEEP_RECORD", record)
    started = time.perf_counter()
    nano = load_nano() if "nanotabpfn" in args.models else None
    checkpoint = tabicl_checkpoint() if "tabicl_v2" in args.models else None
    for count in args.counts:
        features = np.column_stack([signal, noise[:, :count]]).astype(np.float32)
        train_x, test_x = features[:N_CONTEXT], features[N_CONTEXT:]
        feature_hash = sha_array(features)
        for name in args.models:
            if (name, count) in done:
                continue
            begin = time.perf_counter()
            validation_seconds = 0.0
            if name == "nanotabpfn":
                fit_seconds = 0.0
                # Preserve the original baseline's four-unique-query computation.
                if count == 0:
                    from export_traces import QUERIES
                    probabilities = nano_probabilities(nano, train_x, labels, QUERIES)[ids]
                else:
                    probabilities = nano_probabilities(nano, train_x, labels, test_x)
            elif name == "random_forest":
                clf = RandomForestClassifier(n_estimators=500, criterion="gini", bootstrap=True,
                    max_features="sqrt", max_depth=None, min_samples_leaf=1,
                    n_jobs=THREADS, random_state=args.seed)
                clf.fit(train_x, labels.astype(int))
                fit_seconds = time.perf_counter() - begin
                probabilities = clf.predict_proba(test_x)[:, list(clf.classes_).index(1)]
                del clf
            else:
                clf = tabicl_classifier(args.seed, checkpoint)
                clf.fit(train_x, labels.astype(int))
                fit_seconds = time.perf_counter() - begin
                if count in [0, 3, 64]:
                    check_start = time.perf_counter()
                    result["chunk_validation"].append(validate_query_chunks(clf, test_x, count))
                    validation_seconds = time.perf_counter() - check_start
                probabilities = np.concatenate([
                    clf.predict_proba(test_x[lo:lo + QUERY_CHUNK])[:, list(clf.classes_).index(1)]
                    for lo in range(0, N_TEST, QUERY_CHUNK)
                ])
                del clf
                gc.collect()
            probabilities = np.asarray(probabilities)
            if probabilities.shape != (N_TEST,) or not np.all(np.isfinite(probabilities)):
                raise AssertionError("Incomplete or non-finite predictions.")
            if np.any((probabilities < 0) | (probabilities > 1)):
                raise AssertionError("Predictions fall outside [0,1].")
            record = {"seed": args.seed, "model": name, "n_noise": count, "n_features": count + 2,
                      "n_context": N_CONTEXT, "n_test": N_TEST,
                      "auc": float(roc_auc_score(test_y, probabilities)),
                      "brier": float(brier_score_loss(test_y, probabilities)),
                      "log_loss": float(log_loss(test_y, probabilities, labels=[0, 1])),
                      "oracle_test_auc": meta["oracle_test_auc"],
                      "features_sha256": feature_hash, "predictions_sha256": sha_array(probabilities),
                      "fit_seconds": fit_seconds, "validation_seconds": validation_seconds,
                      "total_seconds": time.perf_counter() - begin}
            records.append(record)
            done.add((name, count))
            save_json(args.output, result)
            emit("SWEEP_RECORD", record)
    result["complete"] = len(done) == len(args.models) * len(args.counts)
    result["invocation_seconds"] = time.perf_counter() - started
    save_json(args.output, result)
    emit("SWEEP_META", {**meta, "complete": result["complete"], "record_count": len(records),
                        "chunk_validation": result["chunk_validation"], "invocation_seconds": result["invocation_seconds"]})


def aggregate(paths, output):
    """Require all 2,340 model/seed/count cells; never interpolate missing counts."""
    documents = [json.loads(Path(p).read_text()) for p in paths]
    if len(documents) != len(SEEDS):
        raise ValueError(f"Aggregation requires exactly {len(SEEDS)} complete seed files.")
    records, metadata, checks = [], [], []
    invariant = None
    for document in documents:
        meta = document["metadata"]
        if not document.get("complete") or meta["requested_counts"] != COUNTS or meta["requested_models"] != MODELS:
            raise ValueError("Aggregation requires complete all-model 0–64 sweeps, not pilots.")
        signature = {k: meta[k] for k in ["protocol", "n_context", "n_test", "query_chunk_size", "cpu_threads",
                     "source_sha256", "nano_checkpoint_sha256", "tabicl_checkpoint", "settings", "versions"]}
        if invariant is None:
            invariant = signature
        if invariant != signature:
            raise ValueError("Seed outputs differ in protocol, source, model, or dependency versions.")
        validations = document.get("chunk_validation", [])
        if {v["n_noise"] for v in validations if v["passed"]} != {0, 3, 64}:
            raise ValueError("Missing TabICLv2 query-chunk validation.")
        for record in document["records"]:
            if record["seed"] != meta["seed"]:
                raise ValueError("Record seed differs from its metadata.")
        records.extend(document["records"])
        metadata.append(meta)
        checks.extend({"seed": meta["seed"], **v} for v in validations)
    keys = [(r["model"], r["seed"], r["n_noise"]) for r in records]
    expected = {(m, s, c) for m in MODELS for s in SEEDS for c in COUNTS}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing, duplicated, or unexpected model/seed/count measurements.")
    for seed in SEEDS:
        for count in COUNTS:
            hashes = {r["features_sha256"] for r in records if r["seed"] == seed and r["n_noise"] == count}
            if len(hashes) != 1:
                raise ValueError("Models did not receive identical features.")
    summary = []
    for model in MODELS:
        for count in COUNTS:
            cells = sorted((r for r in records if r["model"] == model and r["n_noise"] == count), key=lambda r: r["seed"])
            values = [r["auc"] for r in cells]
            sd = statistics.stdev(values)
            summary.append({"model": model, "n_noise": count, "n_seeds": len(values),
                            "mean_auc": statistics.mean(values), "sd_auc": sd, "se_auc": sd / math.sqrt(len(values)),
                            "seed_aucs": values})
    final = {"metadata": {**invariant, "seeds": SEEDS, "noise_counts": COUNTS, "models": MODELS,
                          "model_labels": MODEL_LABELS, "population_oracle_auc": ORACLE_AUC,
                          "noise_distribution": documents[0]["metadata"]["noise_distribution"],
                          "context_sampling": documents[0]["metadata"]["context_sampling"],
                          "test_sampling": documents[0]["metadata"]["test_sampling"],
                          "matched_across_models": True, "test_labels_used_for_selection": False,
                          "aggregation": "Arithmetic mean of held-out ROC AUC across 12 prespecified independently sampled contexts/tests.",
                          "below_axis_floor": [s for s in summary if s["mean_auc"] < 0.5],
                          "source_files_sha256": {Path(p).name: sha_file(p) for p in paths}},
             "summary": summary, "records": sorted(records, key=lambda r: (r["seed"], r["n_noise"], r["model"])),
             "seed_metadata": sorted(metadata, key=lambda m: m["seed"]), "chunk_validation": checks}
    save_json(output, final)
    emit("SWEEP_AGGREGATE", {"output": str(output), "records": len(records), "series_points": len(summary),
                             "counts": len(COUNTS), "seeds": len(SEEDS),
                             "below_axis_floor": len(final["metadata"]["below_axis_floor"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--models", type=parse_models, default=MODELS)
    parser.add_argument("--counts", type=parse_counts, default=COUNTS, help="Comma-separated counts or inclusive ranges, e.g. 0:64")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aggregate", nargs="+", metavar="SEED_JSON")
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.aggregate, args.output)
    elif args.seed is None:
        parser.error("--seed is required unless --aggregate is used")
    else:
        run_seed(args)


if __name__ == "__main__":
    main()
