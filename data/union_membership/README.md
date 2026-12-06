# Union membership and racial attitudes

A teaching dataset based on Paul Frymer and Jacob M. Grumbach (2021),
[“Labor Unions and White Racial Politics,” *American Journal of Political
Science* 65(1):225–240](https://doi.org/10.1111/ajps.12537).

Download [union_membership.csv](union_membership.csv). It contains **3,547
respondents and eight variables**, with one row per person and no missing
values. Of these respondents, **104 joined a union** and **3,443 remained
personal nonmembers** between the baseline and follow-up surveys.

## Sample and timing

The source is the Voter Study Group panel used in the paper's Table 3. The
baseline questions were collected in **December 2011** as part of the panel
used for the 2012 election study; the follow-up was in **late 2016**. The paper
describes this as its 2012–2016 panel.

This file starts with the authors' 6,935-row replication extract and retains
respondents coded White in that extract who were personally not union members
at baseline, have an observed follow-up membership response, and have complete
data on the exported variables. Another household member's union membership
does not count as the respondent's membership. Missing responses are excluded.
The successive sample counts are in [sample_flow.csv](sample_flow.csv).

The comparison is joining a union versus remaining a personal nonmember.
This restriction differs from the published Table 3 sample, which includes
people who remained members and people who left unions. The teaching data are
an unweighted complete-case subset. The authors' replication script does not
document the earlier reduction from 8,000 survey respondents to their 6,935-row
extract; this file preserves that starting sample.

## Variables

| Variable | Meaning |
|---|---|
| `union_joined` | 1 if the respondent became a personal union member by 2016; 0 if still a personal nonmember. Everyone was a personal nonmember at baseline. |
| `racial_resentment_2016` | Authors' follow-up index, from 0 to 1; higher values indicate greater racial resentment. |
| `racial_resentment_baseline` | Authors' baseline index on the same 0–1 scale. |
| `democratic_id_baseline` | Baseline seven-point party identification rescaled to 0–1; 0 is strong Republican, 0.5 is independent, and 1 is strong Democrat. |
| `income_bracket_baseline` | Baseline family income category, coded 1–12 as listed below. These are ordered categories, not dollar amounts or equal-width intervals. |
| `education_baseline` | 1 = no high school diploma; 2 = high school graduate; 3 = some college; 4 = two-year degree; 5 = four-year degree; 6 = postgraduate education. |
| `female` | 1 = female; 0 = male, using the baseline survey's recorded categories. |
| `birth_year` | Respondent's reported year of birth, collected at baseline. |

The authors' index values are retained without modification. In the supplied
replication data, each index averages four racial-resentment items and a reversed
Black feeling thermometer after placing the components on a 0–1 scale.

| Income code | Annual family income at baseline |
|---|---|
| 1 | Less than $10,000 |
| 2 | $10,000–$19,999 |
| 3 | $20,000–$29,999 |
| 4 | $30,000–$39,999 |
| 5 | $40,000–$49,999 |
| 6 | $50,000–$59,999 |
| 7 | $60,000–$69,999 |
| 8 | $70,000–$79,999 |
| 9 | $80,000–$99,999 |
| 10 | $100,000–$119,999 |
| 11 | $120,000–$149,999 |
| 12 | $150,000 or more |

[codebook.csv](codebook.csv) provides a machine-readable dictionary.

## Preparation

The replication extract includes membership-change indicators but omits the
membership levels needed to identify baseline nonmembers. We recover those
levels from the original survey's Release 1 CSV. Its row ordering is checked
against the replication extract using thirteen unchanged survey variables;
the recovered membership transitions also exactly match the authors' variables.

Three coding details matter:

- The original survey uses gender codes 1 for male and 2 for female; the
  replication codebook's 0/1 description does not match the stored data.
- The original top income category is $150,000 or more. It is stored as 31 in
  Release 1 and 16 in the replication extract. We code it as 12, after the
  eleven lower brackets, with its correct label.
- The extract's `age_baseline` equals 2019 minus birth year. We provide the
  observed birth year to avoid labeling that quantity as baseline age.

[prepare.R](prepare.R) rebuilds the two data CSVs using base R and verifies
source checksums, record alignment, membership coding, sample counts, ranges,
and the exported file. Place the two source files below in this directory and run:

```sh
Rscript prepare.R vsg_replication.RDS VOTER_Survey_December16_Release1.csv .
```

These are observational data. Comparisons adjusted for the baseline variables
still require assumptions about selection into union membership for a causal
interpretation.

## Sources and attribution

1. Frymer, Paul, and Jacob M. Grumbach. 2020. [Replication Data for: Labor
   Unions and White Racial Politics](https://doi.org/10.7910/DVN/VJUOOV).
   Harvard Dataverse, version 2.2. Input: `vsg_replication.RDS`
   ([download](https://dataverse.harvard.edu/api/access/datafile/3759511)).
2. Democracy Fund Voter Study Group. *Views of the Electorate Research Survey*,
   December 2016, Release 1, August 28, 2017. Washington, DC.
   [Official data page](https://www.voterstudygroup.org/data/voter-survey/).
   The original Release 1 CSV used here is preserved in
   [this public archive](https://github.com/davidwych/VoterDataProject/blob/0e6b847afe8749ade8358041ac580f4f52797aa2/VOTER_Survey_December16_Release1.csv)
   ([download](https://raw.githubusercontent.com/davidwych/VoterDataProject/0e6b847afe8749ade8358041ac580f4f52797aa2/VOTER_Survey_December16_Release1.csv)).
   The current official download has different columns and ordering and is
   not interchangeable with Release 1 in the preparation script.

Please cite the article and original data when using this teaching extract.
The source data remain subject to their original terms; no new license is
assigned to them here. Source checksums and preparation details are recorded in
[metadata.json](metadata.json).
