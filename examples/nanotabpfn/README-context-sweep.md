# More context, the same bear task

`context_sweep.py` extends the measured noise sweep to **256 and 1,024 labeled context rows**, alongside the already measured 16-row baseline. Every context size is evaluated at all **65 integer noise counts, 0–64**, using all three frozen procedures and the same twelve seeds, `71000`–`71011`.

This is a systematic extension of the extreme few-shot experiment, not a search for a favorable seed or setting. Every cell in the prespecified grid is retained. The full result has 7,020 measured model/seed/context/noise cells and 585 plotted means.

## What stays fixed

Each larger context starts with exactly the original sixteen labeled encounters. Extra observations come from independently seeded, balanced sixteen-row blocks, each containing four of every Brown/Lie-down combination. Their labels are independent Bernoulli draws with survival probability logistic(1) for matching feature values and logistic(−1) otherwise. The 256-row context is a prefix of the 1,024-row context.

All 2,000 held-out rows, their outcomes, and their noise values remain exactly the same across context sizes. Additional context noise is independently drawn. The condition with *k* noise columns always uses the first *k* of the same 64-column standard-normal noise table. Input hashes verify pairing across models and nesting across context sizes. Preprocessing uses context rows only.

Model settings stay fixed: the same nanoTabPFN teaching checkpoint; the pinned public TabICLv2 checkpoint with four preprocessing ensemble members and native KV caching; and 500 bootstrap random-forest trees with square-root feature subsampling. No held-out outcomes select hyperparameters, seeds, or curves. This differs from the older 8,000-row experiment, whose noise was Uniform(0,1).

**Scope of nanoTabPFN:** this educational checkpoint was pretrained with only 8, 12, 16, or 24 context rows and 2–5 predictors. Both larger context sizes, and four or more added noise columns, are outside its pretraining range. Its larger-context curve measures extrapolation of this frozen teaching model; it is not a benchmark for full TabPFN models.

## Run

Use Python 3.11.18 and the same pinned inference packages as the recorded baseline:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scikit-learn==1.6.1 tabicl==2.2.0 huggingface-hub==2.5.0
```

Test the largest allocation first:

```bash
python examples/nanotabpfn/context_sweep.py --seed 71000 --n-context 1024 --counts 0,10,64 --output pilot-context.json
```

One full worker:

```bash
python examples/nanotabpfn/context_sweep.py --seed 71000 --n-context 1024 --output context-1024-71000.json
```

Run both context sizes for all twelve seeds, using a separate output for each worker. Then aggregate only the 24 complete worker files:

```bash
python examples/nanotabpfn/context_sweep.py --aggregate context-*.json --output context-sweep.json
```

Aggregation reads `docs/nanotabpfn/data/noise-sweep-results.mjs` as the immutable sixteen-row baseline. It checks every original data hash, source dependency, checkpoint, package version, and model setting before combining results; distinct context-runner hashes are expected and recorded. Missing, duplicated, or incomplete cells fail aggregation. It preserves every per-seed metric, uncertainty summary, and provenance record.

## Numerical checks and recovery

Nano uses the unmodified native model forward. All 2,000 test queries can be evaluated together because query rows attend only to context rows; this avoids recomputing the larger context eight times. TabICLv2 uses native cached inference with independent 256-query batches. At 0, 10, and 64 noise columns, both models compare one 128-query prediction against two 64-query predictions, with the entire context retained. The required tolerance is `atol=rtol=2e-5`.

Each completed cell is atomically saved and logged as `CTX_RECORD`; final metadata and checks are logged as `CTX_META`. A same-signature output resumes completed cells. The population oracle reference remains logistic(1), approximately 0.7311. Curves should use measured means without smoothing, and preserve any values below a displayed axis floor.

The larger-context measurements come from [GitHub Actions run 46716768534](https://github.com/alexanderthclark/pols4728/actions/runs/46716768534), using [inference source commit a87fa1f](https://github.com/alexanderthclark/pols4728/commit/a87fa1fcfc6504fda6048d39e313339a25d478a1). The published `docs/nanotabpfn/data/context-sweep-results.mjs` retains every measured record, the per-seed metadata and validation checks, and all summaries. The sixteen-row baseline is preserved unchanged and identified by its source-file hash.
