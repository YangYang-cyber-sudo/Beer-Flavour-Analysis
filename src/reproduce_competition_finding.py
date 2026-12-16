# -*- coding: utf-8 -*-
"""Reproduce the competition-paper finding on the CURRENT 174-sample dataset:
sensory dimensions differ in predictability from chemistry (basic taste/mouthfeel
predictable, aroma hard). Same deterministic core + seed as flavor_agent.
No numbers are copied from the competition paper; all are recomputed here.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))
import sys
sys.path.insert(0, HERE)
import pandas as pd
from flavor_agent import methods as M
from flavor_agent.pipeline import discover_roles

P = BEER_DATA
df = pd.read_csv(P)
roles = discover_roles(df, target="Body fullness")
chem = roles["chemical"]
X = df[chem].apply(pd.to_numeric, errors="coerce")

targets = [
    # basic taste / mouthfeel / alcoholic impression
    "Alcohol", "Bitterness", "Sweetness", "Astringency", "Body fullness",
    "Carbonation", "Phenolic taste",
    # overall evaluations
    "Overall appreciation", "Taste appreciation", "Aroma appreciation",
    # aroma families (overall)
    "Esters aroma - overall", "Hops aroma - overall", "Malt aroma - overall", "Aging aroma - overall",
    # flavour families (overall)
    "Esters taste - overall", "Hops taste - overall", "Malt taste - overall", "Aging taste - overall",
]

rows = []
for t in targets:
    if t not in df.columns:
        continue
    y = pd.to_numeric(df[t], errors="coerce")
    # exact agent pipeline: MI screen top-15 -> multi-model CV (as in run.py)
    feats = M.mutual_info_screen(X, y, 15)
    Xs = X[feats]
    cv = M.multi_model_cv(Xs, y, folds=5)
    cv = cv.dropna(subset=["r2"])
    if len(cv) == 0:
        rows.append((t, "NA", float("nan"), float("nan"), int((y.notna() & X.notna().all(axis=1)).sum())))
        continue
    best = cv.iloc[0]
    rows.append((t, best["model"], float(best["r2"]), float(best["rmse"]), int(best["n"])))

res = pd.DataFrame(rows, columns=["target", "best_model", "best_r2", "rmse", "n"])
pd.set_option("display.width", 200)
res.to_csv("../examples/sensory_predictability.csv", index=False)
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
