# -*- coding: utf-8 -*-
"""Reproduce NC2026 composition-sensory findings with deterministic tools.
Uses the same methods/seed as flavor_agent/methods.py. No wet-lab claims.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, kendalltau
from sklearn.feature_selection import mutual_info_regression
import sys
sys.path.insert(0, HERE)
from flavor_agent.methods import RANDOM_STATE

P = BEER_DATA
df = pd.read_csv(P)


def clean_pair(a, b):
    s = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
    return s[a].values.astype(float), s[b].values.astype(float)


def mi(x, y):
    return float(mutual_info_regression(x.reshape(-1, 1), y,
                                       random_state=RANDOM_STATE)[0])


print("=" * 64)
print("A) ABV vs Alcoholic impression (Alcohol)")
x, y = clean_pair("ABV", "Alcohol")
pr = pearsonr(x, y)
kt = kendalltau(x, y)
print(f"n={len(x)}  Pearson r={pr.statistic:.4f} (p={pr.pvalue:.2e})  "
      f"Kendall tau={kt.statistic:.4f} (p={kt.pvalue:.2e})  MI={mi(x,y):.4f}")

print("=" * 64)
print("B) Real extract vs Alcoholic impression — Simpson check")
x, y = clean_pair("Real extract", "Alcohol")
pr = pearsonr(x, y)
kt = kendalltau(x, y)
print(f"n={len(x)}  Pearson r={pr.statistic:.4f}  Kendall tau={kt.statistic:.4f}  "
      f"MI={mi(x,y):.4f}")
# split by NAB vs alcoholic (ABV threshold 0.5, as in NC2026)
abv = df["ABV"].apply(pd.to_numeric, errors="coerce")
for label, m in [("NAB (ABV<0.5)", abv < 0.5), ("Alcoholic (ABV>=0.5)", abv >= 0.5)]:
    xx, yy = clean_pair("Real extract", "Alcohol")
    keep = m.loc[df[[ "Real extract","Alcohol"]].apply(pd.to_numeric, errors="coerce").dropna().index].values
    xs, ys = xx[keep], yy[keep]
    if len(xs) > 5:
        prs = pearsonr(xs, ys)
        print(f"  {label}: n={len(xs)}  Pearson r={prs.statistic:.4f}  MI={mi(xs,ys):.4f}")

print("=" * 64)
print("C) Mutual-information drivers of Body fullness (top 12)")
target = "Body fullness"
# NC2026 focuses on abundant / known body-relevant chemical parameters;
# compute each candidate pairwise (complete cases) to avoid all-column dropna.
cand = ["ABV", "Density", "Real extract", "Glycerol", "Polyphenol", "Protein",
        "Ethyl butyrate", "Propanol", "Ethyl acetate", "Isobutanol",
        "Ethyl octanoate", "Ethyl hexanoate", "Glucose", "Fructose",
        "Betaglucan", "Color", "Bitterness (IBU)", "pH"]
res = []
for c in cand:
    if c not in df.columns:
        continue
    xx, yy = clean_pair(c, target)
    if len(xx) > 10:
        res.append((c, mi(xx, yy), len(xx)))
for name, sc, n in sorted(res, key=lambda t: -t[1])[:12]:
    print(f"  {name:28s} MI={sc:.4f}  n={n}")

print("=" * 64)
print("D) ABV vs Body fullness — graded response (Pearson/Kendall/MI)")
x, y = clean_pair("ABV", target)
print(f"n={len(x)}  Pearson r={pearsonr(x,y).statistic:.4f}  "
      f"Kendall tau={kendalltau(x,y).statistic:.4f}  MI={mi(x,y):.4f}")

print("=" * 64)
print("E) NAB vs alcoholic: sensory score comparison (common finding)")
grp = abv < 0.5
for col in ["Alcohol", "Body fullness", "Overall appreciation"]:
    v = df[col].apply(pd.to_numeric, errors="coerce")
    a = v[grp].dropna(); b = v[~grp].dropna()
    print(f"  {col:22s} NAB mean={a.mean():.3f} (n={len(a)})  "
          f"alcoholic mean={b.mean():.3f} (n={len(b)})")
