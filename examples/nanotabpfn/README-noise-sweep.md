# Matched bear-noise sweep

`noise_sweep.py` measures nanoTabPFN, TabICLv2, and a random forest at **every integer from 0 through 64 noise columns**. All three receive the same **16 context rows and 2,000 held-out rows** in each of 12 prespecified seeds, `71000` through `71011`. Each context contains four encounters of each binary feature combination, with independently sampled survival labels. The conditional survival probability is logistic(1) when Brown and Lie down agree and logistic(−1) otherwise.

This is a new, matched comparison. The earlier full-model benchmark used 8,000 training rows and Uniform(0,1) distractors. Its scores must not be combined with this experiment's lines. This sweep preserves the nanoTabPFN lesson's generator and uses the first *k* columns of the same 64-column Gaussian noise draw for every count. Context rows, held-out rows, labels, and noise values are paired across all models.

The procedures are fixed before evaluation: the frozen educational nanoTabPFN checkpoint; the public TabICLv2 checkpoint with four preprocessing ensemble members and native context-fitted preprocessing; and 500 bootstrap random-forest trees with unrestricted depth, `max_features="sqrt"`, and minimum leaf size one. The seed controls each learner's randomness. No test labels select seeds, hyperparameters, checkpoints, or features. NanoTabPFN was pretrained on 2–5 predictors, so adding four or more noise columns exceeds its pretraining feature range.

## Run

The GitHub Actions workflow `.github/workflows/nanotabpfn-noise-sweep.yml` runs one worker per seed with Python 3.11 and two CPU threads. Its installation commands are:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scikit-learn==1.6.1 tabicl==2.2.0
```

From the repository root, run one complete seed:

```bash
python examples/nanotabpfn/noise_sweep.py --seed 71000 --output noise-sweep-71000.json
```

Repeat for seeds 71001–71011, then aggregate their files:

```bash
python examples/nanotabpfn/noise_sweep.py --aggregate noise-sweep-*.json --output docs/nanotabpfn/data/noise-sweep.json
```

The published full record is `docs/nanotabpfn/data/noise-sweep-results.mjs`, exported as `noiseSweepResults` for the browser. It includes every measurement, not just the displayed means. The provenance links to the successful workflow run and identifies its exact source commit.

Keep only the twelve seed files matching that glob in the working directory. Aggregation rejects missing, duplicate, partial, or incompatible runs; it requires all 2,340 model/seed/count cells. The result includes the arithmetic mean, sample SD, and SE of held-out ROC AUC at each count, along with all seed measurements and provenance. No scores are interpolated.

For a quick two-count pilot, use a separate output file:

```bash
python examples/nanotabpfn/noise_sweep.py --seed 71000 --counts 0,64 --output pilot-71000.json
```

`--models nano,rf` restricts a diagnostic run to the locally available models. Such pilots cannot be aggregated into the complete published sweep.

## Verification and recovery

The runner downloads `tabicl-classifier-v2-20260212.ckpt` from `jingang/TabICL` at revision `4dcd344ece2c00be9e831fdd35bed57b5ad83e19` and verifies SHA-256 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`. It records package versions and hashes of input arrays, source files, the nano checkpoint, and predictions.

TabICLv2 uses its native context KV cache. Held-out queries are evaluated in groups of 256; all 16 context rows are retained for every prediction. At 0, 3, and 64 noise columns, each worker compares an unsplit prediction for 128 queries with two 64-query predictions and requires agreement within `atol=rtol=2e-5`. This partitions independent query batches, not a context attention sequence.

Every completed measurement is written atomically to the seed JSON and printed as `SWEEP_RECORD`. The final `SWEEP_META` log line supplies metadata and query-chunk checks. Rerunning with the same output resumes completed cells only when inputs, source, software, settings, and checkpoint hashes agree. Incomplete results remain incomplete and cannot pass aggregation.

The dashed oracle reference is the **population** AUC, logistic(1) ≈ 0.7311. Individual finite-test AUCs can exceed that value. Any mean below the plot's requested 0.5 lower bound remains in the results and is listed explicitly under `metadata.below_axis_floor`; it must not be recoded as 0.5.
