"""Prepare the complete 2012 Black/White sample from the official NYPD file.

Usage: python prepare.py [--source-zip sqf-2012-csv.zip]
Without --source-zip, downloads and verifies the official source in .cache/.
Exports nyc_stop_frisk_2012.csv.gz, sample_flow.csv, and metadata.json.
The file contains stop records with nonmissing force and precinct information.
Dates, addresses, and record identifiers are not exported.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://www.nyc.gov/assets/nypd/downloads/zip/analysis_and_planning/stop-question-frisk/sqf-2012-csv.zip"
DATA_FILE = "nyc_stop_frisk_2012.csv.gz"
DATA_SHA256 = "8c1b4b12a1fd38751f4b270bd7847c4207ed23135f78f38a50fddccc564e3fcc"
SHA256 = "8df0e89d6e895ed7d27cc4b45a22cf8828d454028ac8fe542b906d71a4dfd460"
FORCE = ["pf_hands", "pf_wall", "pf_grnd", "pf_drwep", "pf_ptwep",
         "pf_baton", "pf_hcuff", "pf_pepsp"]
BEHAVIOR = ["cs_objcs", "cs_descr", "cs_casng", "cs_lkout", "cs_cloth",
            "cs_drgtr", "cs_furtv", "cs_vcrim", "cs_bulge", "cs_other"]
YES_NO = ["offunif", "othpers", "ac_incid", "ac_time"] + BEHAVIOR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path)
    args = parser.parse_args()
    source = args.source_zip or HERE / ".cache" / "sqf-2012-csv.zip"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            source.write_bytes(response.read())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Source checksum changed: {digest}; review before using.")

    columns = ["year", "pct", "race", "sex", "age", "dob", "datestop",
               "timestop", "typeofid", "inout"] + FORCE + YES_NO
    with zipfile.ZipFile(source) as archive:
        raw = pd.read_csv(archive.open("2012.csv"), usecols=columns,
                          dtype=str, keep_default_na=False)
    raw = raw.apply(lambda series: series.str.strip())
    counts = [{"step": "Official 2012 NYPD records", "n": len(raw)}]
    assert raw.year.eq("2012").all()
    raw = raw.loc[raw.race.isin(["B", "P", "W"])].copy()
    counts.append({"step": "Black or Black Hispanic (B/P), or White (W)", "n": len(raw)})
    # Any Y identifies force; an all-N record identifies no force. A record
    # with unresolved force flags and no Y would be excluded, not set to zero.
    any_force = raw[FORCE].eq("Y").any(axis=1)
    known_force = any_force | raw[FORCE].eq("N").all(axis=1)
    raw = raw.loc[known_force].copy()
    counts.append({"step": "Nonmissing any-force outcome", "n": len(raw)})
    precinct = pd.to_numeric(raw.pct, errors="coerce")
    raw = raw.loc[precinct.notna()].copy()
    counts.append({"step": "Known precinct (final cleaned sample)", "n": len(raw)})
    out = pd.DataFrame(index=raw.index)
    out["force"] = raw[FORCE].eq("Y").any(axis=1).astype("int8")
    out["black"] = raw.race.isin(["B", "P"]).astype("int8")
    controls = pd.DataFrame(index=raw.index)
    controls["male"] = raw.sex.map({"M": 1, "F": 0})
    age = pd.to_numeric(raw.age, errors="coerce")
    invalid_age = age.isna() | ~age.between(10, 90)
    birth = pd.to_datetime(raw.dob.str.zfill(8), format="%m%d%Y", errors="coerce")
    stop = pd.to_datetime(raw.datestop.str.zfill(8), format="%m%d%Y", errors="coerce")
    before_birthday = ((stop.dt.month < birth.dt.month) |
                       ((stop.dt.month == birth.dt.month) & (stop.dt.day < birth.dt.day)))
    repaired = stop.dt.year - birth.dt.year - before_birthday.astype(int)
    repaired = repaired.where(repaired.between(10, 90))
    age = age.where(~invalid_age, repaired)
    controls["age"] = age
    controls["age_squared"] = age ** 2
    controls["inside"] = raw.inout.map({"I": 1, "O": 0})
    time = pd.to_numeric(raw.timestop, errors="coerce")
    valid_time = time.between(0, 2359) & (time % 100 < 60)
    controls["daytime"] = time.between(600, 1700).astype(float).where(valid_time)
    for column in YES_NO:
        controls[column] = raw[column].map({"Y": 1, "N": 0})
    controls["high_crime_area_time"] = controls.ac_incid * controls.ac_time
    # Fixed-zero filling retains rows with missing numeric fields. Separate
    # indicators distinguish each such value from an observed zero.
    missing = controls.isna().astype("int8").add_suffix("_missing")
    out = pd.concat([out, controls.fillna(0), missing], axis=1)
    out["id_type"] = raw.typeofid.map({"O": 0, "P": 1, "R": 2, "V": 3}).fillna(4).astype(int)
    out["precinct"] = pd.to_numeric(raw.pct).astype(int)
    assert out.notna().all().all()
    assert out.black.nunique() == out.force.nunique() == 2
    # Fixed formatting and gzip mtime make the export reproducible byte for byte.
    # The gzip member name is fixed independently of the external filename.
    with (HERE / DATA_FILE).open("wb") as compressed:
        with gzip.GzipFile(filename="sample.csv", mode="wb", fileobj=compressed,
                           mtime=0) as member:
            out.to_csv(member, index=False, float_format="%.0f")
    sample_digest = hashlib.sha256((HERE / DATA_FILE).read_bytes()).hexdigest()
    if sample_digest != DATA_SHA256:
        raise ValueError(f"Export checksum differs from the documented file: {sample_digest}")
    pd.DataFrame(counts).to_csv(HERE / "sample_flow.csv", index=False)
    metadata = {
        "title": "NYPD Stop, Question and Frisk: 2012 Black/White extract",
        "data_file": DATA_FILE,
        "related_paper": "Roland G. Fryer Jr. (2019), An Empirical Analysis of Racial Differences in Police Use of Force, Journal of Political Economy 127(3):1210-1261",
        "paper_doi": "10.1086/701423",
        "source_url": URL,
        "source_documentation_url": "https://www.nyc.gov/site/nypd/stats/reports-analysis/stopfrisk.page",
        "source_sha256": digest,
        "year": 2012,
        "unit": "Police stop record; rows need not represent distinct people",
        "sample_selection": "All 2012 records with race B/P or W, a known any-force outcome, and a known precinct",
        "sample_flow": counts,
        "n": len(out),
        "n_columns": len(out.columns),
        "precincts": int(out.precinct.nunique()),
        "race_counts_source_codes": raw.race.value_counts().to_dict(),
        "force_fields": FORCE,
        "columns": out.columns.tolist(),
        "categorical_columns": ["id_type", "precinct"],
        "missing_counts_before_filling": controls.isna().sum().to_dict(),
        "age_invalid_initially": int(invalid_age.sum()),
        "age_successfully_repaired": int((invalid_age & age.notna()).sum()),
        "coding_notes": [
            "Black combines B and P, as the author appendix specifies; White is W.",
            "Any force is any Y among eight named fields; pf_other is excluded. An all-N record is zero; unresolved records without any Y are excluded.",
            "All records are from 2012; a year column is not exported.",
            "Nonnumeric ages and numeric ages outside 10-90 are repaired from birth/stop dates when possible; otherwise missing. Applying the bounds to numeric raw ages is an explicit reconstruction choice.",
            "Daytime is 06:00 through 17:00 inclusive, following the independent Microsoft Research DS3 implementation. This cutoff is not verified against original author code.",
            "Missing numeric fields are filled with fixed zero and accompanied by missing indicators. Missing/unrecognized ID has its own category. The age and age-squared missing indicators are identical.",
            "All force and other binary fields apart from sex were complete in the selected 2012 records.",
            "The original author replication archive could not be retrieved. This file reconstructs documented variables from public NYPD records; it is not the author's pooled 2003-2013 data file."
        ],
        "software": {"pandas": pd.__version__, "numpy": np.__version__},
        "sample_sha256": sample_digest,
    }
    (HERE / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({key: metadata[key] for key in ["n", "precincts", "race_counts_source_codes", "age_invalid_initially", "age_successfully_repaired", "missing_counts_before_filling", "sample_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
