# Rebuilding the simulated tree and forest

The first example is a fictional canvassing experiment. Both predictors are
independent Uniform(0, 1): voter ideology (`x1`) and the ideology of a canvasser
assigned before treatment (`x2`). Treatment is an independent Bernoulli(0.5).
The continuous intention-to-vote score is

`Y = 4 + x1 + W * tau(x1) + epsilon`,

where `epsilon` is Uniform(-0.5, 0.5) and `tau` falls from 2 to 1 to 0 at the
cutoffs 1/3 and 2/3. Ideology runs from left-wing (0) to right-wing (1), so
more left-wing voters have larger treatment effects. These effects are invented
for teaching, not empirical findings.

The displayed tree is the first tree of a genuine GRF 2.5.0 causal forest.
The downloadable export retains the first three trees for inspection. There
is no selection by accuracy or hand editing of the branches.
The forest samples without replacement, rather than using bootstrap samples.
With `ci.group.size = 2`, pairs of trees share a 1,200-row half-sample;
each tree randomizes its honesty split and candidate covariates. With two
covariates and `mtry = 2`, the native core draws a Poisson(2) count at each
node and clips it to one or two before sampling candidate covariates.
Large leaves keep this teaching forest shallow. An actual tree may split on
the irrelevant covariate because each node samples candidate variables and
the observed responses contain noise. Forest aggregation need not improve
accuracy monotonically at a particular target.

## R reproduction

Run `docs/causal-forests/toy-forest.R` with grf 2.5.0 in the same directory as
`toy-data.csv`. It fits 400 honest trees, inspects tree 1, obtains forest weights,
and verifies the native prediction against both a forest-weighted treated-minus-control
mean outcome difference and a weighted regression of raw outcome on binary
treatment with an intercept. The primary fit deliberately sets `Y.hat = 0`
and uses the known treatment probability `W.hat = 0.5`. There is no outcome
nuisance forest in the published fit. Constant treatment centering does not
change a slope when an intercept is included.

The R script also contains an optional adjusted fit (`run_adjusted_example`).
That extension trains a 100-tree outcome forest, obtains out-of-bag outcome
predictions, and refits the causal forest on residualized outcomes and treatment.
It is presented after aggregation for teaching, but the residuals are computed
before growing the adjusted forest. The browser numbers all refer to the first,
unadjusted fit; the optional R extension was not used to generate them.

## Browser export

The browser export was generated with the unmodified open-source GRF 2.5.0
C++ core, which underlies the R package. Build it with a C++17 compiler. The
following commands run from the repository root:

```sh
python lesson-sources/causal-forests/generate_toy.py docs/causal-forests/toy-data.csv
work=$(mktemp -d)
git clone --quiet --depth 1 --branch v2.5.0 https://github.com/grf-labs/grf.git "$work/grf"
core="$work/grf/core"
# Eigen headers are provided by RcppEigen (install that R package first).
eigen=$(Rscript -e 'cat(system.file("include", package = "RcppEigen"))')
find "$core/src" -name '*.cpp' -print0 | xargs -0 g++ -std=c++17 -O2 -pthread \
  -I"$core/src" -I"$core/third_party" -I"$eigen" lesson-sources/causal-forests/toy-fit.cpp -o "$work/toy-fit"
"$work/toy-fit" docs/causal-forests/toy-data.csv "$work/raw-forest.json"
python lesson-sources/causal-forests/export_toy.py "$work/raw-forest.json" docs/causal-forests/toy-fit.json
```

The exporter checks 42 full-forest predictions against weighted regressions
and weighted treated-minus-control mean outcome differences. It also checks
all 1,192 nonempty native leaves and the 1-, 3-, 20-, and 400-tree stages against
the unmodified native prediction strategy applied to stored leaf moments.
The maximum discrepancy in the published export is below 2e-14. Every tree gives one unit
of total weight to the estimation observations in the target leaf; stages
1, 3, 20, and 400 average the first B trees in native order.

`points` contains 160 displayed observations, retaining their original
zero-based IDs. The selected tree's full sample has 600 splitting rows,
600 estimation rows, and 1,200 unused rows; the display samples 40, 40, and
80 of these respectively. Every weight vector has 2,400 entries and is indexed
by original observation ID: use `weights[point.id]`. The 20-by-20 grids sum
weights for all observations, with cell `ix + 20 * iy` and `x2` increasing up.

Each exported node includes `treatedMean`, `controlMean`, `treatedCount`,
`controlCount`, `difference`, and `estimate` for its estimation observations.
Each weight stage includes `treatedMean`, `controlMean`, `treatedWeight`, and
`controlWeight`. The two weighted means normalize separately by the total
weight of their treatment group, and their difference equals `prediction`.

Node rectangles are `[xmin, xmax, ymin, ymax]`. Features 0 and 1 are `x1`
and `x2`; leaves have `feature: null`. The export retains full splitting and
estimation membership for each displayed node. Root candidate gains reproduce
the GRF parent-node gradient criterion, normalized by parent sample size, for
admissible thresholds on the selected feature. The random candidate-feature
subset is not exported; the page must not imply that a displayed comparison
was considered by a particular tree when its availability is unknown.

The checkerboard sequence is a separate analytic population example. Its
forced first split is explicitly illustrative; it is not a claim about the
fitted forest's decisions. The one-variable conditional means are both 0.5
under independent uniform covariates. A finite-sample forest may still begin
splitting because of sampling variation.
