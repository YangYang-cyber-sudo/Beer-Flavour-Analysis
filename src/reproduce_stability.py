# -*- coding: utf-8 -*-
"""Reproduce the competition-paper reproducibility finding on the CURRENT data:
top-3 screened variables become more reproducible as training size grows.
Uses the new agent tool methods.subsample_stability. All numbers recomputed.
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
chem = df[roles["chemical"]].apply(pd.to_numeric, errors="coerce")

# n capped at 100 = 57% of 174 samples, matching the competition paper's
# comparable range (20/250..150/250 = 8%..60%). n=150 here would be 86%
# of the data, where subsets necessarily coincide and Jaccard saturates at 1.
sizes = [20, 40, 60, 100]
for target in ["Body fullness", "Alcohol", "Bitterness"]:
    y = pd.to_numeric(df[target], errors="coerce")
    out = M.subsample_stability(chem, y, sizes=sizes, repeats=12, top_k=3)
    print("=" * 60)
    print(f"Target: {target}   (n chem candidates = {chem.shape[1]})")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out.to_csv(f"../examples/stability_{target.split()[0].lower()}.csv", index=False)
