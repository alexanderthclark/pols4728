# Big ideas and interpretability

A final POLS 4728 lecture built around the nine claims in the instructor’s
`chapter-big-ideas.tex`, followed by the Jain–Wallace / Wiegreffe–Pinter attention
debate, superposition, sparse autoencoders, and the evidence needed to interpret
a learned representation. The original URL remains `what-models-learn/`.

Source: `pols4728-2026f`, branch `notes/big-ideas-starter`,
`notes/articles/chapter-big-ideas.tex` at
`debd39a45f095bdad27b387b2e573f836fee1986`, including the explicitly referenced
ReLU, SHAP, and bear-comparison companions. Commented teaching intentions in the
starter chapter are developed in the lecture rather than omitted.

The lesson is available by direct URL and is intentionally absent from the course
homepage. Both entry points carry a static `noindex` directive. The Pages staging
step also applies `noindex` to every HTML page not directly linked by the homepage;
linking a lesson does not automatically allow its companion pages to be indexed.

## Entry points

- `index.html`: the complete scroll-driven lesson. Each chapter keeps a diagram
  pinned while scrolling transforms its geometry and advances the accompanying
  explanation. Reversing the scroll restores the same intermediate states.
- `reading.html`: every explanation, equation, source link, and completed diagram
  in ordinary document order. It works without JavaScript and supports printing.

The title reuses the registered vector-cave illustration from the word2vec
lesson. Palette roles follow `design/tokens.json`. All equations are rendered
with the existing locally vendored KaTeX from `docs/attention/vendor/katex/`.
There are no model downloads, external scripts, fonts, API calls, or runtime
package installations. Serve the repository's `docs` directory rather than
copying this directory in isolation; the artwork and math assets are shared.

## Teaching sequence

1. The instructor’s nine big ideas, in their original order and wording:
   optimization; value judgments; negative and positive side effects;
   purpose-dependent interpretability; embeddings; hints and automated learning;
   the separate roles of orthogonality and cross-fitting; and the final DML
   residual regression. The interpretability examples include conditional and
   interventional SHAP, the exact two-ReLU outreach bottleneck, and information
   lost when different mechanisms receive equal global importance shares.
2. The attention debate: Jain and Wallace’s gradient/leave-one-out comparison,
   permutations and adversarial attention; Wiegreffe and Pinter’s two conceptual
   objections; then all four proposed tests—trained uniform attention, random-seed
   variation, a diagnostic noncontextual MLP, and a trained adversary across the
   dataset. Published comparisons are separated from constructed examples.
3. Distributed features, three directions in two dimensions, exact sparse
   recovery, interference when features coactivate, and an exact comparison of the
   expected recovery error under sparse versus dense activity.
4. Frozen network activations as data for an auxiliary SAE, sparse codes,
   reconstruction, the sparsity objective, and the limits of a learned dictionary.
5. Probing versus model use, activation interventions, a published large-model
   example, and topic versus stance in political text.

Scenes progressively introduce notation. The three-direction example assumes
nonnegative feature strengths with at most one active feature for exact recovery.
Its signed activation coordinates can describe a residual stream; they are not
asserted to be nonnegative ReLU neuron outputs. The directions and concept labels
are chosen by construction. The lesson does not claim a trained SAE recovered
those directions. Later coactivation scenes deliberately violate the one-active
assumption to show interference and a collision with the zero code.

Attention examples are constructed computations at a specified internal point.
They do not equate a weighted value or a projected value with a total token
attribution. The Golden Gate Bridge discussion reports published observations;
the page does not simulate or run Claude. Changes to a model's internal state
address that model under the specified intervention, not political causation.

## Bear comparison provenance

The fixed classroom comparison is copied from the instructor's existing
paired simulation results. The page displays the reported three-decimal means;
it does not refit these models in the browser.

| Model | Original features | Product appended |
| --- | ---: | ---: |
| Oracle (true probabilities) | 0.730 | 0.730 |
| Random forest | 0.525 | 0.644 |
| TabICLv2 | 0.695 | 0.728 |
| AutoGluon | 0.693 | 0.723 |

- Twelve seeds, 71000–71011, with 256 training and 2,000 test observations each.
- `B=1` means brown, `B=0` black; `A=1` means lie down, `A=0` fight back.
- `P(Y=1 | B,A) = logistic(-1 + 2 * 1[B=A])`.
- Both representations retain B, A, and ten independent standard-normal noise
  predictors; the second appends B*A. Adding the product supplies no new information.
- Identical rows and outcomes are used for every learner within a seed. Test
  labels were not used to choose features, hyperparameters, or a winning model.
- The population oracle AUC is logistic(1), approximately 0.731. The reported
  0.730 is the mean of empirical test AUCs; an oracle is not an upper bound on
  every realized empirical AUC.
- Random forest: 500 trees, bootstrap, square-root feature subsampling,
  unrestricted depth, and minimum leaf size one.
- TabICLv2: four preprocessing ensemble members and fixed pretrained weights.
- AutoGluon 1.6.1: medium-quality preset, 30-second CPU fitting budget per fit,
  default portfolio excluding FASTAI and containing no TFM in this configuration;
  internal validation uses only the training rows. This is a fixed-budget
  illustration, not a general ranking or the best attainable AutoGluon result.

The data-generating implementation is `context_sweep.nested_task(seed, 256)`
from the public course repository at commit
[`1c67a99b3696a026c57b1db03cb022b4c239e262`](https://github.com/alexanderthclark/pols4728/blob/1c67a99b3696a026c57b1db03cb022b4c239e262/examples/nanotabpfn/context_sweep.py),
using the first ten noise columns. The bear example is a simulated interaction
problem for teaching prediction.

## Editing and rebuilding

Chapter text and SVG construction live in `recap.mjs`, `attention.mjs`,
`representations.mjs`, and `evidence.mjs`. `big-ideas-visuals.mjs` contains the
first chapter’s additional diagrams and mathematical helpers. `shared.mjs` holds drawing and math
helpers; `story.mjs` maps scroll position to a chapter, scene, and phase.

```sh
node docs/what-models-learn/build.mjs
node --test tests/what-models-learn.test.mjs
python -m http.server 8765 --directory docs
```

`build.mjs` regenerates both HTML files, including pre-rendered math and diagrams
in the reading view. Commit both generated files with source changes.

## Review

Use native scrolling or keyboard Page Down / Page Up through each chapter.
Chapter links support jumping without replacing the scroll route. In reduced
motion, completed scene states replace continuous interpolation at the same
logical scroll thresholds. No teaching point requires a control, hover, or click.

Review forward and reverse scrolling, scene holds, numeric endpoints, text and
label fit, and chapter deep links at desktop and narrow mobile sizes. A reading
view is an additional route rather than a replacement for mobile scrollytelling.
The browser check in `tests/what-models-learn.browser.py` exercises those routes
against a local server and writes screenshots to a caller-supplied directory.
It checks visible label bounds during transitions and holds, preserves SVG DOM
across reduced-motion holds, and can include landscape with `--viewports landscape`.
Every pinned scene links directly to its corresponding reading-view section.
The opening contents expose all nine big ideas and the full attention sequence.
With JavaScript they link to individual completed scroll scenes; without it they
link to the corresponding reading sections. Expanded reading paragraphs preserve
the assumptions, reasoning, and limits behind the brief animated narration.
With Python Playwright and Chromium available, it can start its own local server:

```sh
python tests/what-models-learn.browser.py --serve-directory docs --output-dir /tmp/what-models-learn-review
```

Set `BROWSER_EXECUTABLE` to use an existing Chromium executable. The check does
not install dependencies. Optional `--viewports` and `--chapters` arguments allow
focused rechecks after a layout change.

Primary sources are linked at the relevant scenes and collected at the end of
both views. The three Transformer Circuits articles are original online research
reports; the bibliography identifies conference versions where applicable.
