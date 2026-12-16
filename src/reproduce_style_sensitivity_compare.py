# -*- coding: utf-8 -*-
"""Compare style-sensitivity Jaccard under min_group=1 (all 12 styles) vs
min_group=5 (8 styles, excluding tiny groups) on the current 174-sample data.
Shows how the exclusion of tiny style groups affects the result.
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
style = df["style"]

targets = [
    "Alcohol", "Bitterness", "Body fullness", "Sweetness", "Phenolic taste",
    "Hops aroma - overall", "Hops taste - overall", "Malt aroma - overall",
    "Esters aroma - overall", "Overall appreciation",
]
TOPK = 3

for mg in (1, 5):
    rows = []
    for t in targets:
        y = pd.to_numeric(df[t], errors="coerce")
        r = M.style_adjustment_sensitivity(X, y, style, top_k=TOPK, min_group=mg)
        rows.append({"target": t, "n": r["n"], "n_styles": r["n_styles"],
                     "jaccard": r["jaccard"], "overlap": r["n_overlap"]})
    res = pd.DataFrame(rows)
    js = res["jaccard"].dropna()
    print("=" * 68)
    print(f"min_group={mg}: n={res['n'].iloc[0]} styles={res['n_styles'].iloc[0]} | "
          f"mean J={js.mean():.4f} median={js.median():.4f} | "
          f"zero-overlap={(res['overlap']==0).sum()}/{len(res)} "
          f"identical={(res['overlap']==TOPK).sum()}/{len(res)}")
    print(res[["target", "jaccard", "overlap"]].to_string(index=False))
    res.to_csv(f"../examples/style_sensitivity_mg{mg}.csv", index=False)
