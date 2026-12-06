# Prepare the teaching data; this script does not estimate treatment effects.
# Run from this directory after downloading the two inputs described in README.md:
# Rscript prepare.R vsg_replication.RDS VOTER_Survey_December16_Release1.csv .
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Usage: Rscript prepare.R vsg_replication.RDS VOTER_Survey_December16_Release1.csv output_directory")
}
rds_path <- args[1L]
raw_path <- args[2L]
out_dir <- args[3L]
stopifnot(
  unname(tools::md5sum(rds_path)) == "e6d525b30631cd509bfeef3692c41743",
  unname(tools::md5sum(raw_path)) == "fe9e92684015580f04c553ec1340bb43"
)
v <- readRDS(rds_path)
raw <- read.csv(raw_path, check.names = FALSE, stringsAsFactors = FALSE)
stopifnot(nrow(v) == 6935L, nrow(raw) == 8000L,
          !anyNA(raw$case_identifier), !anyDuplicated(raw$case_identifier))

# The replication file retains the original Release 1 row numbers. Verify the
# correspondence against unchanged survey answers before using it as a join.
source_row <- as.integer(rownames(v))
stopifnot(!anyNA(source_row), !anyDuplicated(source_row),
          all(source_row >= 1L & source_row <= nrow(raw)))
r <- raw[source_row, , drop = FALSE]
same <- function(x, y) {
  identical(is.na(x), is.na(y)) &&
    isTRUE(all.equal(as.numeric(x[!is.na(x)]),
                     as.numeric(y[!is.na(y)]), tolerance = 1e-12))
}
unchanged <- c("race_2016", "gender_baseline", "educ_baseline",
               "abortview3_2016", "abortview3_baseline",
               "deathpenalty_baseline", "immi_naturalize_baseline",
               "gaymar2_baseline", "envwarm_baseline", "deathpen_2016",
               "immi_naturalize_2016", "gaymar_2016", "envwarm_2016")
for (name in unchanged) {
  if (!same(v[[name]], r[[name]])) stop("Source alignment failed: ", name)
}

# Codes 2 and 3 are both personal nonmembership. Code 2 means that another
# household member belongs to a union. Missing answers are not nonmembership.
known_membership <- r$labunmemb_baseline %in% 1:3 & r$labunmemb_2016 %in% 1:3
gained <- lost <- rep(NA_integer_, nrow(v))
gained[known_membership] <- as.integer(
  r$labunmemb_baseline[known_membership] != 1 &
    r$labunmemb_2016[known_membership] == 1)
lost[known_membership] <- as.integer(
  r$labunmemb_baseline[known_membership] == 1 &
    r$labunmemb_2016[known_membership] != 1)
stopifnot(same(gained, v$union_gained), same(lost, v$union_lost),
          same(gained - lost, v$union_change))

# Check the authors' other transformations. Their age variable uses 2019,
# despite its baseline name; expose birth year instead. Their income code 16
# actually represents the raw top category ($150,000 or more), not $500,000+.
pid <- ifelse(r$pid7_baseline %in% 1:7, (7 - r$pid7_baseline) / 6, NA_real_)
source_income <- ifelse(r$faminc_baseline %in% c(1:11, 31),
                        ifelse(r$faminc_baseline == 31, 16, r$faminc_baseline),
                        NA_real_)
stopifnot(same(pid, v$dem_id_baseline),
          same(source_income, v$faminc_baseline),
          same(2019 - r$birthyr_baseline, v$age_baseline))
income <- ifelse(r$faminc_baseline %in% c(1:11, 31),
                 ifelse(r$faminc_baseline == 31, 12, r$faminc_baseline), NA_real_)

teaching <- data.frame(
  union_joined = gained,
  racial_resentment_2016 = v$racial_resentment_2016,
  racial_resentment_baseline = v$racial_resentment_baseline,
  democratic_id_baseline = v$dem_id_baseline,
  income_bracket_baseline = as.integer(income),
  education_baseline = as.integer(v$educ_baseline),
  female = ifelse(r$gender_baseline %in% 1:2,
                  as.integer(r$gender_baseline == 2), NA_integer_),
  birth_year = as.integer(r$birthyr_baseline)
)
white <- v$race_2016 == 1
eligible <- white & known_membership & r$labunmemb_baseline %in% c(2, 3)
keep <- eligible & complete.cases(teaching)
flow <- data.frame(
  stage = c("Authors' replication file", "White respondents",
            "Baseline nonmembers with known follow-up membership",
            "Observed follow-up outcome", "Also observed baseline outcome",
            "Complete on all exported variables"),
  n = c(nrow(v), sum(white), sum(eligible),
        sum(eligible & !is.na(teaching$racial_resentment_2016)),
        sum(eligible & complete.cases(teaching[c("racial_resentment_2016",
                                                "racial_resentment_baseline")])),
        sum(keep))
)
teaching <- teaching[keep, , drop = FALSE]
rownames(teaching) <- NULL
stopifnot(nrow(teaching) == 3547L, ncol(teaching) == 8L, !anyNA(teaching),
          sum(teaching$union_joined) == 104L,
          all(teaching$union_joined %in% 0:1), all(teaching$female %in% 0:1),
          all(teaching$income_bracket_baseline %in% 1:12),
          all(teaching$education_baseline %in% 1:6))
for (name in c("racial_resentment_2016", "racial_resentment_baseline",
               "democratic_id_baseline")) {
  stopifnot(all(teaching[[name]] >= 0 & teaching[[name]] <= 1))
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
path <- file.path(out_dir, "union_membership.csv")
write.csv(teaching, path, row.names = FALSE, na = "")
roundtrip <- read.csv(path)
stopifnot(isTRUE(all.equal(teaching, roundtrip, tolerance = 1e-12,
                          check.attributes = FALSE)))
write.csv(flow, file.path(out_dir, "sample_flow.csv"), row.names = FALSE)
cat("Wrote", nrow(teaching), "complete rows;", sum(teaching$union_joined),
    "joined a union and", sum(teaching$union_joined == 0), "remained nonmembers.\n")
