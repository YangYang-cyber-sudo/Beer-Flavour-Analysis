# -*- coding: utf-8 -*-
"""Style-sensitivity control on the CURRENT 174-sample dataset.

Reproduces the competition paper's Table 13 analysis: screen a top-k compound
list by absolute Spearman correlation, then repeat after subtracting the
style-group mean from the sensory target, and compare the two lists by Jaccard.
All numbers are recomputed here on the current data; none are copied.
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
MIN_GROUP = 5

print("=" * 70)
print(f"Style-sensitivity control | top-{TOPK} | min_group={MIN_GROUP} | {len(df)} samples")
print("=" * 70)
rows = []
for t in targets:
    if t not in df.columns:
        print(f"  [skip] {t}: column absent")
        continue
    y = pd.to_numeric(df[t], errors="coerce")
    r = M.style_adjustment_sensitivity(X, y, style, top_k=TOPK, min_group=MIN_GROUP)
    rows.append({"target": t, **r})
    print(f"\n[{t}]  n={r['n']}  styles={r['n_styles']}  Jaccard={r['jaccard']:.4f}  overlap={r['n_overlap']}/{TOPK}")
    print(f"   raw           : {r['raw']}")
    print(f"   style-adjusted: {r['style_adjusted']}")

res = pd.DataFrame(rows)
js = res["jaccard"].dropna()
print("\n" + "=" * 70)
print(f"SUMMARY over {len(js)} targets: mean Jaccard={js.mean():.4f}  median={js.median():.4f}")
print(f"  targets with zero overlap : {(res['n_overlap'] == 0).sum()}/{len(res)}")
print(f"  targets fully identical   : {(res['n_overlap'] == TOPK).sum()}/{len(res)}")
res.to_csv("../examples/style_sensitivity.csv", index=False)
print("saved -> output/style_sensitivity.csv")
