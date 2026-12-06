# NYPD Stop, Question and Frisk, 2012

Download [nyc_stop_frisk_2012.csv.gz](nyc_stop_frisk_2012.csv.gz), a compressed
CSV containing **370,367 recorded stops and 44 variables** across **76 precincts**.
Each row is a stop record; different rows can concern the same person. The file
contains 320,001 records coded Black or Black Hispanic and 50,366 coded White.

The variables follow the NYC nonlethal-force analysis in Roland G. Fryer Jr.
(2019), [“An Empirical Analysis of Racial Differences in Police Use of Force,”
*Journal of Political Economy* 127(3):1210–1261](https://doi.org/10.1086/701423).
This extract is constructed directly from the official NYPD 2012 public file.
The paper's pooled data cover 2003–2013 and include additional race categories.

## Sample

The official file contains 532,911 records. This extract retains records with
race code B (Black), P (Black Hispanic), or W (White), a known force outcome,
and a known precinct. All 370,367 records passing the race restriction also
pass the latter two checks. Rows remain in their original source order.
[sample_flow.csv](sample_flow.csv) records the successive counts.

The file includes recorded stops, rather than all civilian encounters with
police. Locations are represented only by precinct. Dates, addresses, and
record identifiers are not included.

## Variables and coding

[codebook.csv](codebook.csv) describes every column, its source fields, and its
coding. Two central variables are:

- `force`: 1 when an officer reported any of eight named types of force—hands,
  against a wall, on the ground, weapon drawn, weapon pointed, baton, handcuffs,
  or pepper spray—and 0 when all eight source fields are N. The separate
  `pf_other` field does not enter this definition. A record with unresolved
  force fields and no Y would be excluded.
- `black`: 1 for source race B or P, and 0 for W. Combining Black and Black
  Hispanic follows the author's appendix.

The other columns describe age, recorded sex, indoor status, time of day,
uniform, identification type, other people stopped, reported reasons for the
stop, high-crime-area/time indicators and their interaction, and precinct.
The `id_type` and `precinct` columns are nominal categories, even though their
codes are integers. Every record is from 2012.

Numeric fields with missing information are filled with **zero** and have a
corresponding `_missing` indicator. Consequently, `age = 0` with
`age_missing = 1` is a missing value, not a recorded age of zero. There are
2,016 missing sex values and 1,223 missing ages. The remaining numeric fields
are complete in this extract; their missingness indicators are all zero.
`age_missing` and `age_squared_missing` are identical. Missing or unrecognized
identification type is category 4. The exported CSV has no blank cells.

Two reconstruction choices require attention:

- Nonnumeric ages and numeric ages outside 10–90 are replaced, where possible,
  by completed years between birth and stop dates. Repaired ages outside that
  range remain missing. Of 1,743 initially invalid ages, 520 are repaired.
  The author describes repairing incorrectly recorded ages and applying these
  bounds after repair; applying them to numeric raw ages is an explicit
  choice in this preparation.
- `daytime` is 1 from 06:00 through 17:00 inclusive. This follows the independent
  Microsoft Research DS3 implementation linked below. The cutoff could not be
  verified against the original author's code.

The original author replication archive could not be retrieved. These are
reconstructed variables from public NYPD records, not the author's original
data file. The missing-value coding above is documented explicitly for that
reason.

## Reading and rebuilding

R can read the compressed CSV directly:

```r
data <- read.csv(gzfile("nyc_stop_frisk_2012.csv.gz"))
```

Python with pandas can also read it directly:

```python
import pandas as pd

data = pd.read_csv("nyc_stop_frisk_2012.csv.gz")
```

To rebuild the CSV, sample counts, and metadata from the official source:

```sh
python -m pip install -r requirements.txt
python prepare.py
```

The script downloads the source ZIP into `.cache/`, checks its SHA-256 digest,
and verifies the exported file's digest. To use an existing source download:

```sh
python prepare.py --source-zip sqf-2012-csv.zip
```

The exported file's SHA-256 is
`8c1b4b12a1fd38751f4b270bd7847c4207ed23135f78f38a50fddccc564e3fcc`.
[metadata.json](metadata.json) records source provenance, variable names,
missingness counts, software versions, and both source and export checksums.

## Sources

1. New York City Police Department, [Stop, Question and Frisk data and codebooks](https://www.nyc.gov/site/nypd/stats/reports-analysis/stopfrisk.page).
   Inputs: [2012 CSV ZIP](https://www.nyc.gov/assets/nypd/downloads/zip/analysis_and_planning/stop-question-frisk/sqf-2012-csv.zip)
   and the 2012 file specifications and value labels in the
   [documentation archive](https://www.nyc.gov/assets/nypd/downloads/zip/analysis_and_planning/stop-question-frisk/SQF-File-Documentation.zip).
2. Fryer (2019), [article](https://doi.org/10.1086/701423) and
   [author's appendix, Appendix A](https://fryer.scholars.harvard.edu/sites/g/files/omnuum5986/files/fryer/files/empirical_analysis_appendix.pdf).
3. Microsoft Research Data Science Summer School (2019), independent
   [Stop, Question, Frisk reconstruction](https://github.com/msr-ds3/stop-question-frisk/blob/86b367093c3bb5c6c0ba927184b7fbb1bc5b35fa/10_a_sqf_logistic_regressions.R),
   used to document the daytime cutoff. Its remaining preparation choices are
   not adopted wholesale.

Please cite the original data and article when using this extract. No new
license is assigned to the source data here.
