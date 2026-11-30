# The recorded nanoTabPFN experiment

This site shows actual forward passes from a locally pretrained nanoTabPFN.
The architecture is the unmodified `model.py` from the upstream repository at
commit `6071eec58a1a3225854480125001d5a62e279f6d`. It has three blocks, four heads
in each of its two attention modules, 96 embedding coordinates, a 192-unit
MLP hidden layer, and two output logits: 356,066 parameters.

These are newly trained educational weights. They are not the weights used
in the nanoTabPFN paper and they are not TabPFN or TabICLv2. The official
Figshare prior dump was unavailable because the download's DNS lookup failed
in the execution environment. The original training script is retained as
`upstream_train.py` for reference; `pretrain.py` is the script actually used.

## Pretraining

The fixed run uses seed 4728, 3,000 AdamW steps, and 16 freshly generated tasks
per step (48,000 tasks). It samples an equal mixture of four mechanism families:
sparse logistic-linear rules, pairwise products, random shallow neural rules,
and four-leaf threshold trees. Each task has 2–5 predictors, a mixture of binary
and continuous inputs, random scales and locations, and independent binary
outcome noise. Context size varies over 8, 12, 16, and 24; eight query outcomes supply
the training loss. Mechanism coefficients and labels are sampled separately
for every table. Binary pairwise products include equality/XOR relationships,
so the bear interaction is represented in the teaching prior. No particular
displayed or evaluated bear table is included in training.

The learning rate warms up to 0.001 over 100 steps, then follows a cosine schedule
to 0.00015. Weight decay is 0.001 and gradients are clipped to norm 1. The training
budget is fixed before the bear evaluation. `checkpoint.pt` and
`training-history.json` contain the resulting weights and recorded losses.

## Displayed context and interventions

The context seed 20261129 is fixed before looking at predictions. Its sixteen
rows contain four examples of each binary bear/response pair, randomly ordered.
Labels are drawn once, independently, using survival probability logistic(1)
for matching pairs and logistic(-1) otherwise. The four queries are `(0,0)`,
`(0,1)`, `(1,0)`, `(1,1)`. The core visual has no distractor columns; the final
section adds independent noise columns using the separate experiment below.

Original, shuffled, flipped, and all-zero context labels share the exact same
feature values, query rows, normalization, and frozen checkpoint. Shuffling
uses seed 20261130 and preserves class counts. The query-target placeholder is
the mean context label, as in the pinned implementation. Consequently the
placeholder changes under flipping/all-zero labels but is fixed by shuffling.

The raw model's two logits are always retained. The upstream scikit-learn
wrapper sets its output class count from the observed labels and would
mechanically return a single probability of 1 for an all-zero context. That
wrapper behavior is deliberately bypassed for this experiment; the architecture
and trained decoder are unchanged.

## Traces and checks

`export_traces.py` saves the encoded cells and the representation after every
feature-attention, row-attention, and cell-wise MLP stage. It records attention
maps separately for every head and the projected value vectors actually mixed.
Only the sixteen context rows supply keys and values in row attention.

The exporter verifies:

- Instrumented logits agree with an ordinary model forward pass within
  `atol=rtol=2e-5` before serialization.
- Every attention row sums to one within 1e-6.
- Multiplying the recorded attention matrices by the projected value vectors,
  concatenating heads, and applying the output projection reproduces the
  module output within 2e-5.
- Shuffling leaves the initial query embeddings and first query feature-attention
  maps unchanged.

Tensors in `docs/nanotabpfn/data/nano-traces.json` (from the repository root) are rounded to six decimal places.
This JSON also contains the checkpoint/source hashes, configuration,
intervention outputs, and the full evaluation records. Head 0 is the default
display head, chosen in advance rather than selected for an attractive pattern.

## Held-out evaluation

Seeds 71000–71063 generate 64 independent contexts, with sixteen rows and the
same balanced predictor-pair design as the display. Each has 2,000 new IID test
encounters. The original, shuffled, flipped, and all-zero contexts are evaluated
against the same untouched test outcomes. A true-probability oracle is included
for reference. Metrics are computed separately for each context and then
averaged; sample SD describes variation across these runs, not a confidence
interval. Full scores are in `evaluation.json`.

This is a small-context, two-feature educational experiment. It is distinct
from the course lesson's 8,000-context-row, ten-distractor TabICLv2 comparison.
It does not establish a general predictive ranking or identify attention as
feature importance.

## Reproduction

From this directory, using Python with NumPy, PyTorch, and scikit-learn:

```sh
python pretrain.py
python export_traces.py
python verify_export.py
```

Actual versions and file hashes are recorded in `provenance.json`. The upstream
Apache 2.0 license is retained in `LICENSE`.

## Independent noise columns

`noise_experiment.py` holds the checkpoint, sixteen context rows, labels, and
four query predictor pairs fixed. It adds 0, 3, 16, or 64 independent standard
normal features. Seed 472806 generates one 20-by-64 noise matrix; smaller
conditions use its column prefixes. The three added columns keep the total of
five features within the pretraining range. Eighteen and sixty-six total
features exceed that range, so these are tests of both irrelevant inputs and
extrapolation to wider tables. They do not establish robustness of larger
TabPFN models.

Normalization uses each column's sixteen context values. Adding independent
columns leaves the original feature encodings and target placeholders exactly
unchanged; feature attention can then change all representations. The compact
`noise-traces.json` stores the initial and final embeddings of the two true
predictors and target, all query-target attention weights for every head and
block, and the four predictions. No attention weights are fabricated or
selected after looking at results. The JSON identifies column order and tensor
layouts. Instrumented logits and reconstructed attention outputs are checked
against the ordinary model forward pass, as in the main trace exporter.

The displayed noise draw is accompanied by 32 independently seeded draws on
the same context (seeds 472900–472931). Their probability ranges describe
sensitivity to noise realization, not confidence intervals. Held-out evaluation
uses the same 64 contexts and 2,000 test outcomes per context as the original
experiment. Every context and test row receives independent noise; predictions
are evaluated for each test row, not reused across rows sharing the two true
predictors. Within each seed, column counts share the same noise prefixes.
Query batches of 256 share the unchanged context. Sample standard deviations
and standard errors of paired AUC changes are provided with the full records.
The no-noise evaluation is checked to reproduce the original mean AUC exactly.

To reproduce this section after obtaining the model files above:

```sh
python noise_experiment.py
```

The supplementary script writes
`docs/nanotabpfn/data/noise-traces.json` and `noise-verification.json`. The latter
records the data, script, and checkpoint hashes and the numerical checks. The
original checkpoint, main trace JSON, and original evaluation remain unchanged.
