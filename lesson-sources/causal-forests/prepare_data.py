"""Rebuild the four-column GSS count table from the archived public Stata file."""
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("stata_file", type=Path)
parser.add_argument("counts_csv", type=Path)
args = parser.parse_args()
columns = ["year", "polviews", "natfare", "natfarey"]
data = pd.read_stata(args.stata_file, columns=columns, convert_categoricals=False)
welfare = data.natfare.isin([1, 2, 3])
assistance = data.natfarey.isin([1, 2, 3])
waves = [1986, 1988, 1989, 1990, 1991, 1993, 1994, 1996, 1998, 2000, 2002, 2004, 2006, 2008, 2010]
valid = data.year.isin(waves) & data.polviews.between(1, 7) & (welfare ^ assistance)
sample = data.loc[valid, ["year", "polviews"]].rename(columns={"polviews": "ideology"})
sample["W"] = welfare[valid]
sample["Y"] = (data.natfare.eq(3) | data.natfarey.eq(3))[valid]
counts = sample.astype(int).value_counts(sort=False).rename("n").reset_index()
counts.sort_values(["year", "ideology", "W", "Y"]).to_csv(args.counts_csv, index=False)
