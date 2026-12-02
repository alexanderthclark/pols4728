# Rebuilding the GSS lesson data

The interactive page and its runnable R analysis live in `docs/causal-forests/`. The separate `simulation/` page retains the preceding synthetic turnout experiment and its known effect curve.

## Sample and coding

The source is NORC's GSS 1972–2014 cumulative file, Release 3, archived as [the 1986–2010 Stata extract](https://github.com/gsbDBI/ExperimentData/blob/97a11199ba559f01c7b3803a1493ffa08631732e/Welfare/RawData/GSS_stata/GSS7214_R3_86-10.zip). Use the survey waves in Table 1 of [Green and Kern (2012)](https://doi.org/10.1093/poq/nfs036). Require a valid POLVIEWS category and exactly one substantive response (1–3) in NATFARE or NATFAREY. NATFARE is the welfare arm; NATFAREY is assistance to the poor. Code 3 means too much. This teaching sample uses two predictors, extends beyond the original paper's analysis sample, and has 27,895 observations. The counts file carries no individual identifiers.

From the repository root, after extracting the public Stata file, rebuild the counts:

```sh
python lesson-sources/causal-forests/prepare_data.py GSS7214_R3_86-10.dta docs/causal-forests/gss-counts.csv
```

To refit the forest and verify all seven local regressions, run the page's R script with grf 2.5.0 in the same directory as its counts CSV.

## Browser summaries

The browser loads only the summary JSON. To regenerate it, use the open-source [grf C++ core, release 2.5.0](https://github.com/grf-labs/grf/tree/v2.5.0/core), a C++17 compiler, and Python with pandas and NumPy. The commands below run from the course repository root and use a temporary build directory.

```sh
work=$(mktemp -d)
git clone --quiet --depth 1 --branch v2.5.0 https://github.com/grf-labs/grf.git "$work/grf"
core="$work/grf/core"
python - "$work/input.csv" <<'PY'
import pandas as pd
import sys
c = pd.read_csv("docs/causal-forests/gss-counts.csv")
c.loc[c.index.repeat(c.n), ["year", "ideology", "W", "Y"]].to_csv(sys.argv[1], index=False)
PY
find "$core/src" -name '*.cpp' -print0 | xargs -0 g++ -std=c++17 -O2 -pthread \
  -I"$core/src" -I"$core/third_party" lesson-sources/causal-forests/fit.cpp -o "$work/fit"
"$work/fit" "$work/input.csv" "$work/forest.json"
python lesson-sources/causal-forests/summarize.py "$work/forest.json" docs/causal-forests/gss-fit.json
```

The native output holds out-of-bag outcome predictions, the identities of honest estimation rows, split rules, seven predictions, and their standard errors. The summarizer verifies each native prediction against a weighted-intercept regression before exporting. In the neighborhood animation the single tree is tree 2, the 20-tree view uses trees 1–20, and the complete forest uses all 400. Cell shading represents the sum of individual respondent weights.
