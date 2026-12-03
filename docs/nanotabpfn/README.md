# Inside nanoTabPFN

Live lesson: <https://alexanderthclark.github.io/pols4728/nanotabpfn/>

A standalone scrollytelling presentation following a prediction through
nanoTabPFN, with sixteen simulated bear encounters as context. It shows
recorded cell embeddings, per-head attention, projected values, and output
probabilities from one frozen checkpoint. The optional explorer compares
original, shuffled, flipped, and all-zero context labels.

The model uses the pinned nanoTabPFN architecture and was pretrained locally
on 48,000 synthetic tasks from a documented teaching prior. These are new
educational weights, not the paper checkpoint or TabICLv2. The visual uses
two predictors through the main walkthrough. A noise experiment adds 3, 16, and
64 independent noise columns to the same frozen model. The recorded evaluation uses 64 fresh
datasets with sixteen context rows and 2,000 test encounters apiece.

There is no build step, browser inference, or backend. Serve this directory
with a local HTTP server to preview it:

```sh
python3 -m http.server 8349 --bind 127.0.0.1
```

From the repository root, run the numerical and renderer checks with:

```sh
node --test tests/nanotabpfn-*.test.mjs
```

`data/nano-traces.json` contains the exact recorded run, rounded to six
decimal places, plus evaluation and provenance. The
[model source and reproduction guide](../../examples/nanotabpfn/README.md)
documents the prior, seeds, checkpoint, masking, and all-zero class handling.
`downloads/nano-model.zip` provides a standalone model bundle.

The Latin Modern fonts are distributed under the
[GUST Font License](fonts/GUST-FONT-LICENSE.txt).

Use `?motion=reduce` to show completed states without animated navigation; the
system reduced-motion preference has the same effect.

After encoding, a comprehension check asks whether repeated brown-zero cells
share a vector. The scroll reveal compares four actual initial embeddings with
their first feature-attention outputs. The shared feature encoder and matching
column statistics also make brown-zero and lie-down-zero identical initially
in this particular table; target cells use a different encoder.

Before the noise experiment, two comprehension checks ask about permuting
context rows or predictor columns and adding a predictor. The question scenes
have a pale red background; scrolling reveals the answers, and a keyboard-accessible
button offers a direct reveal. Row labels must move with their observations,
and predictor reordering must match between context and queries. The model has
no positional encodings; shared encoders and attention permit variable width.

The noise section compares final query-target embeddings, survival
predictions, and held-out ROC AUC as irrelevant columns are added. The plotted single draw uses
seed 472806, nested across column counts. Repeated noise draws and a paired
64-seed, sixteen-context-row, 2,000-test-row evaluation are recorded in `data/noise-traces.json`.
Three added columns stay within the checkpoint’s 2–5-feature pretraining range;
sixteen and sixty-four exceed it. Run `examples/nanotabpfn/noise_experiment.py`
from the repository to reproduce this extension. The existing model download
contains the unchanged checkpoint; the noise script is linked separately.

The row-attention scene shows all 20 rows and three columns. Selecting a cell
highlights its 16 eligible context sources in the same column; context readers
include themselves. Each column is a 20-by-96 token matrix with a 20-by-16
attention matrix per head. Prior feature attention has already mixed information
within each row. Query cells never supply keys or values for row attention.
The scene leads directly into the information-flow explanation; old
`#row-matrices` links redirect to the row-attention table.

A separate information-flow scene follows context 2’s Brown cell into its
updated Target embedding, then into query 4’s Target embedding. These steps
occur sequentially within one block. The strips show recorded states; the
arrows identify an available information path, not a decomposition of the
prediction into source contributions. The introductory attention scenes give
the per-head matrix dimensions and identify the displayed target-reader row.

The closing extension introduces the paper’s TabPFN-TS pipeline: temporal
features, a pretrained TabPFN regressor, and predictive distributions for future
rows. Its table and probability plots are schematic, not model inference.
A separate custom one-step lag example illustrates the conditional mean
`10 + 0.6 * previous_y + 2 * previous_x`; it is explicitly distinguished from
the paper’s non-autoregressive multi-horizon method. Old `#ts-horizon` links now lead to this lagged-value example. Equations use the existing
vendored KaTeX. Sources and version distinctions are in About this model.

The time-feature table allows selecting any of its 56 cells and either attention
direction. Across columns, seven cells at the same timestamp are eligible; across
rows, six historical cells in the same column are eligible. These are source
masks, not measured attention weights. The diagram explicitly assumes one
feature per token; actual TabPFN-v2 checkpoints can group features. Period 4
is chosen in advance for this illustration. The slide footnote identifies both feature families
constructed by TabPFN-TS: preset calendar cycles and extra cycles detected from
historical targets by FFT. All selected periods are fixed when the regressor
is called. The displayed period 4 is chosen for illustration, not an estimated
period from these six rows. About this model describes the FFT preprocessing.

The time table fills the slide and includes two additional predictor columns,
with values supplied for future rows. The period explanation is a footnote.
Across-column attention is now 7-by-7; across-row attention remains 8-by-6.
The following forecast scene carries the same complete query row forward.

The values scene illustrates the sources used to update one brown–lie-down
query's target cell. Two following slides give `H_h = A_h V_h`, its product
dimensions, and the exact post-norm residual block:
feature attention, row attention using context sources, then the cellwise MLP.
Four 24-coordinate heads concatenate and project to a 96-coordinate update.
The table retains shape 20 × 3 × 96 throughout. `residual.mjs` renders these
algebra diagrams; they describe the existing checkpoint without new inference.

Immediately after the time table, a pale-red comprehension check asks whether
reordering context rows changes forecasts once temporal features are built.
Its reveal keeps labels attached to their feature rows and distinguishes
context invariance from reordered query outputs. The context/query split stays
fixed, and Fourier features must be constructed from time-ordered history first.

A full mathematical and recorded-result review checked the core nano architecture,
label interventions, noise evaluation, and time-series extension. The feature
attention graphic retains pre-update source vectors; its bottom vector is the
full four-head, residual, post-LayerNorm output. Noise comparisons describe the
original cells' initial embeddings, not the larger input tensor. The forecast
equation conditions on the complete future feature row, and the time-series
row-order check holds all preprocessed model inputs fixed.

The preliminary bear-rule slide follows the title page. Its depth-two tree uses
the recorded generator probabilities, with stochastic labels sampled at the
leaves. The CART reminder concerns zero marginal signal in the balanced
population, not an inability to represent the rule or a claim of zero empirical
split gain in the sixteen displayed rows. Details are in About this model.

After the nanoTabPFN noise curve, `noise-benchmark` compares nanoTabPFN, TabICLv2,
and random forest at every integer noise count from zero through sixty-four.
The context buttons select 16, 256, or 1,024 labeled rows and animate all three
curves for 450 ms on fixed axes. New selections can interrupt a transition;
reduced-motion preferences show the measured endpoint immediately. Tooltips
are suppressed during interpolation, which does not represent a model run at
an intermediate sample size.

`data/context-sweep-results.mjs` retains all 7,020 measurements and 585 means
from twelve seeds, three models, three context sizes, and sixty-five noise
counts. Larger contexts retain the original sixteen observations and append
independent balanced blocks. The 256-row context is a prefix of the 1,024-row
context; test observations, labels, and noise remain fixed. The original
sixteen-row sweep remains available in `data/noise-sweep-results.mjs`.

The plot starts at AUC 0.50, preserves the dashed population-oracle reference,
and flags any means below the axis floor. Nano uses a lighter, thinner blue
line; TabICLv2 uses dark blue and random forest uses rust, both thicker.
The teaching nano checkpoint was pretrained on only 8–24 context rows and
2–5 predictors; its larger-context results measure extrapolation beyond that
training range. The separate earlier 8,000-row benchmark used uniform noise
and is not mixed into these Gaussian-noise curves. About this model and
[`README-context-sweep.md`](../../examples/nanotabpfn/README-context-sweep.md)
document the protocol, model settings, checks, and reproduction commands.


The main captions identify in-context learning: the labeled context changes,
while the pretrained parameters stay fixed. A quiet header selector jumps to
the model walkthrough, held-out performance, noise experiment, time-series
extension, and explorer; scrolling and arrow keys remain the default route.

The main sequence moves directly from the four predictions to held-out
performance. A brief sentence in the prediction caption explains that changing
the labeled context can change predictions without updating the parameters.
Label interventions are available only in the optional explorer, with the
recorded embeddings, differences, attention weights, values, and probabilities.
Old links to `#shuffle`, `#embeddings`, `#flip`, `#zero`, `#zero-vector`, and
`#attention-changes` open the corresponding condition and view in that explorer.

Benchmark tooltips report the Monte Carlo standard error of each mean test
AUC across the twelve contexts. This is uncertainty in the mean for one model
and condition, not the paired standard error of a difference between models.

The older tabular-foundation-models HTML entry points redirect here. Its
complete source is retained outside the published docs tree, under
`archive/tabular-foundation-models/`; its shared image and benchmark data stay
at their existing paths so prior links continue to resolve.
