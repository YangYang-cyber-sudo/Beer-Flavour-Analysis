# -*- coding: utf-8 -*-
"""Formulation tools distilled from the 2026 Nat Commun open project.

Two tools:
  - formulation_candidates: from model interpretability, pick a short list of
    food-grade, brewable candidate compounds that drive the target attribute.
  - formulation_designer: given a target sensory effect and a beverage matrix,
    return a starting formulation with literature-backed concentrations, plus
    the validation protocol the paper used (pairwise comparison, binomial test).

IMPORTANT scope note (matches the source paper's own caveats):
  The returned concentrations are STARTING POINTS from one published study,
  not universal optima. Effects are matrix-dependent and must be re-optimized
  and blind-validated for each product. The model does NOT directly predict
  optimal formulation or dose. These tools support design; they do not replace
  sensory validation or safety/regulatory assessment.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

from typing import Any

import pandas as pd

from . import methods as M

# Published, food-grade formulation knowledge base (Table 1 of the 2026 paper).
# Values are concentrations in mg/L added to the non-alcoholic beverage.
FORMULA_KB: dict[str, dict[str, Any]] = {
    "body_and_mouthfeel": {
        "description": "Mimic the body / stickiness contributed by 5% ethanol.",
        "matrix": "non-alcoholic lager",
        "compounds": [
            {"name": "Dextrin", "mg_L": 40000, "role": "body-enhancing, less sweet",
             "note": "~4% w/v; major constituent of real extract"},
            {"name": "Glycerol", "mg_L": 10000, "role": "sweetness, body-enhancing",
             "note": "~1% v/v; sweeter than ethanol; balance with lactic acid"},
        ],
        "reference_equivalence": "≈ 5% ABV ethanol (39.5 g/L)",
        "validation": "Panel could not distinguish body/sweetness from 5% ethanol control.",
    },
    "alcoholic_aroma": {
        "description": "Mimic the alcoholic aroma impression of ethanol.",
        "matrix": "non-alcoholic lager",
        "compounds": [
            {"name": "1-propanol", "mg_L": 150, "role": "alcoholic aroma"},
            {"name": "1-butanol", "mg_L": 15, "role": "warm alcoholic flavor"},
            {"name": "Isoamyl alcohol", "mg_L": 10, "role": "complex alcoholic flavor"},
            {"name": "Ethyl acetate", "mg_L": 10, "role": "harsh alcoholic taste",
             "note": "unpleasant at higher concentrations"},
            {"name": "DMS", "mg_L": 0.02, "role": "'beer-like' / vegetal aroma",
             "note": "modest levels help; too high is off-flavour"},
        ],
        "synergy_partners": [
            {"name": "Piperine", "mg_L": 8, "role": "spice-like warming, lingering",
             "note": "from black pepper; combine to avoid carry-over"},
            {"name": "Nicotinic acid (vitamin B3)", "mg_L": 40,
             "role": "ethanol-like warming, salty taste",
             "note": "synergy with piperine mitigates lingering side effects"},
        ],
        "reference_equivalence": "significantly improved alcoholic impression (P=0.006) and warming (P=0.033) vs untreated NAB",
        "validation": "No significant difference from 5% ethanol control for the two attributes.",
    },
    "matrix_adaptation": {
        "description": "How the published mixtures were adapted across beverage matrices.",
        "examples": [
            {"matrix": "Stella 0.0 (lager)",
             "formulation": "dextrin 40000, glycerol 10000 + aroma mix + piperine 8 + nicotinic acid 40 mg/L"},
            {"matrix": "Corona 0.0 (lager)",
             "formulation": "dextrin 35000, glycerol 15000, 1-propanol 1500, 1-butanol 10, ethyl acetate 15, DMS 0.01, piperine 8, nicotinic acid 100 mg/L"},
            {"matrix": "Karmeliet 0.4 (ale)",
             "formulation": "dextrin 0, glycerol 0, 1-propanol 1500, 1-butanol 15, 2-methyl-1-butanol 5, ethyl acetate 25, DMS 0.05, piperine 40, nicotinic acid 40 mg/L"},
            {"matrix": "Gin & tonic (Tanqueray 0.0)",
             "formulation": "omit glycerol, dextrin, DMS, isoamyl alcohol; 1-propanol 700, 1-butanol 200, ethyl acetate 30, piperine 8, nicotinic acid 80 mg/L"},
        ],
        "note": "Matrix-dependent: re-optimize before validation; beer matrices still differed from full-strength beer.",
    },
}

# Compounds that are food-grade and brewable in the source paper (for filtering).
# 全局属性（不是可添加的化合物），从配方候选中排除
NON_ADDITIVE = {"abv", "alcohol", "alcohol by volume", "density", "real extract",
                "ph", "color", "ibu", "bitterness", "pressure", "dissolved co2",
                "protein", "polyphenol", "sulfite", "iron"}

BREWABLE = {
    "glycerol", "dextrin", "1-propanol", "propanol", "1-butanol", "butanol",
    "2-methyl-1-butanol", "isoamyl alcohol", "ethyl acetate", "dimethyl sulfide",
    "dms", "piperine", "nicotinic acid", "lactic acid", "isoamyl acetate",
    "ethyl hexanoate", "ethyl octanoate", "beta-glucan", "betaglucan",
}


def _norm(name: str) -> str:
    return str(name).strip().lower()


@M.tool("formulation_candidates",
        "From model interpretability results, pick a shortlist of food-grade, "
        "brewable candidate compounds that drive the target attribute. "
        "Source: 2026 paper (compounds selected by model + literature + availability).",
        ["importance_ranking", "top_n"])
def formulation_candidates(importance_ranking: list[dict], top_n: int = 10) -> dict[str, Any]:
    if not isinstance(importance_ranking, list):
        return {"error": "importance_ranking must be a list of {feature, ...} dicts"}
    key = next(iter(importance_ranking[0]), "feature") if importance_ranking else "feature"
    ranked = []
    for i, r in enumerate(importance_ranking):
        name = str(r.get("feature") or r.get(key))
        if _norm(name) in NON_ADDITIVE:
            continue  # 跳过 ABV/pH 等全局属性，它们不是可添加化合物
        brewable = _norm(name) in BREWABLE
        ranked.append({"rank": i + 1, "compound": name,
                       "food_grade_brewable": brewable,
                       "role_note": "in published formulation KB" if brewable else
                                    "candidate - check food-grade form and brewing feasibility"})
    shortlist = [r for r in ranked if r["food_grade_brewable"]][:top_n]
    if not shortlist:
        shortlist = ranked[:top_n]
    return {"all_ranked": ranked[:top_n * 2], "shortlist": shortlist,
            "caveat": "Selection from statistical importance; verify food-grade availability, "
                      "sensory role and brewing feasibility before testing."}


@M.tool("formulation_designer",
        "Return a literature-backed STARTING formulation for a target sensory "
        "effect and beverage matrix, plus the validation protocol. Effects are "
        "matrix-dependent and must be re-optimized and blind-validated; the "
        "model does not directly predict the optimal dose.",
        ["goal", "matrix", "include_warming"])
def formulation_designer(goal: str = "alcoholic_aroma",
                         matrix: str = "non-alcoholic lager",
                         include_warming: bool = True) -> dict[str, Any]:
    g = goal.lower().replace(" ", "_")
    if g not in FORMULA_KB:
        return {"error": f"unknown goal {goal}",
                "available": list(FORMULA_KB.keys())}
    kb = FORMULA_KB[g]
    out = dict(kb)
    if g == "alcoholic_aroma" and not include_warming:
        out.pop("synergy_partners", None)
    out["matrix_requested"] = matrix
    out["validation_protocol"] = {
        "design": "pairwise comparison against a 5% ethanol reference, blinded three-digit codes",
        "test": "two-sided binomial test on correct choices",
        "tool": "call binomial_test(n_correct, n_total) for the resulting counts",
        "caveats": [
            "Re-optimize concentrations for the specific matrix before validation.",
            "The model does not predict the optimal formulation or dose directly.",
            "Assess food-safety and consumer acceptability; respect the paper's toxicity threshold.",
        ],
    }
    return out


def render_formulation_section(result: dict[str, Any], candidates: dict,
                               design: dict) -> str:
    """Append a Chinese formulation section to the analysis report."""
    lines = ["## 5. 配方建议（文献起始方案）\n"]
    lines.append("> 说明：以下浓度是已发表研究中的**起始配方**，不是通用最优值。"
                 "感官效果依赖基质，必须对具体产品重新优化并做盲测验证；"
                 "模型本身不直接给出最优配方与剂量。\n")
    if "error" not in candidates:
        lines.append("### 5.1 从模型结果筛出的候选化合物\n")
        lines.append("| 排名 | 化合物 | 食品级/可酿造 | 备注 |")
        lines.append("|---:|---|---|---|")
        for r in candidates.get("shortlist", [])[:10]:
            lines.append(f"| {r['rank']} | {r['compound']} | "
                         f"{'是' if r['food_grade_brewable'] else '待核实'} | {r['role_note']} |")
        lines.append("")
    if "error" not in design:
        lines.append(f"### 5.2 起始配方：{design.get('description', goal_name(design))}\n")
        lines.append(f"- 目标基质：{design.get('matrix_requested', design.get('matrix', ''))}")
        for c in design.get("compounds", []):
            lines.append(f"- {c['name']}：{c['mg_L']:,} mg/L（{c['role']}）"
                         + (f" — {c['note']}" if c.get("note") else ""))
        for c in design.get("synergy_partners", []):
            lines.append(f"- {c['name']}：{c['mg_L']:,} mg/L（{c['role']}，协同）"
                         + (f" — {c['note']}" if c.get("note") else ""))
        if design.get("reference_equivalence"):
            lines.append(f"- 参照：{design['reference_equivalence']}")
        vp = design.get("validation_protocol", {})
        lines.append(f"\n**验证方案**：{vp.get('design', '')}；用 `binomial_test` 检验正确选择数。")
        for c in vp.get("caveats", []):
            lines.append(f"- 注意：{c}")
        lines.append("")
    if "examples" in design:
        lines.append("### 5.3 跨基质适配示例\n")
        lines.append("| 基质 | 配方（mg/L） |")
        lines.append("|---|---|")
        for ex in design["examples"]:
            lines.append(f"| {ex['matrix']} | {ex['formulation']} |")
        lines.append("")
    return "\n".join(lines)


def goal_name(design: dict) -> str:
    return design.get("goal", "formulation")


# ---------------------------------------------------------------------------
# Reviewer role, inspired by FoodPuzzle (KDD 2025): a "Scientist" proposes a
# formulation, a "Reviewer" audits it against safety/matrix/feasibility rules.
# Implemented deterministically so it works offline with a 7B local model.
# ---------------------------------------------------------------------------
REVIEW_RULES = [
    ("food_safety", "Any compound added must be food-grade; check local regulatory "
     "limits and the source study's toxicity threshold before use."),
    ("matrix_fit", "Effects are matrix-dependent; a mixture validated in lager may "
     "not transfer to ale, wine or gin&tonic without re-optimisation."),
    ("dose_realism", "Concentrations are literature starting points, not optima; "
     "higher is not necessarily better (e.g. ethyl acetate and DMS become "
     "unpleasant/off-flavour above modest levels)."),
    ("sensory_balance", "Compounds interact: glycerol/dextrin sweetness should be "
     "balanced (e.g. lactic acid); piperine's lingering warmth is mitigated by "
     "nicotinic acid."),
    ("validation_needed", "A formulation claim requires blinded pairwise sensory "
     "validation with a binomial test; model predictions alone are insufficient."),
]


@M.tool("formulation_review",
        "Reviewer role: audit a proposed formulation against safety, matrix fit, "
        "dose realism, sensory balance and validation requirements. Returns a "
        "list of flags and an overall verdict. Inspired by the Scientist-Reviewer "
        "role-play of FoodPuzzle (KDD 2025), implemented deterministically.",
        ["design", "matrix"])
def formulation_review(design: dict, matrix: str | None = None) -> dict[str, Any]:
    flags = []
    comps = design.get("compounds", []) + design.get("synergy_partners", [])
    names = {c.get("name", "").lower() for c in comps}
    target_matrix = (matrix or design.get("matrix_requested") or design.get("matrix", "")).lower().replace(" ", "").replace("-", "").replace("_", "")

    if any("piperine" in n for n in names) and not any("nicotin" in n for n in names):
        flags.append({"rule": "sensory_balance", "level": "warn",
                      "message": "Piperine without nicotinic acid may linger and carry over across sips."})
    if any("ethyl acetate" in n for n in names) or any("dms" in n for n in names):
        flags.append({"rule": "dose_realism", "level": "warn",
                      "message": "Ethyl acetate / DMS are unpleasant or off-flavour above modest levels; keep doses low."})
    if "gin" in target_matrix:
        flags.append({"rule": "matrix_fit", "level": "warn",
                      "message": "For gin&tonic the source study omitted body agents (glycerol/dextrin) "
                                 "and beer-flavour compounds (DMS, isoamyl alcohol); re-optimise for this matrix."})
    if "wine" in target_matrix:
        flags.append({"rule": "matrix_fit", "level": "info",
                      "message": "The published mixtures were beer/gin matrices; wine needs its own optimisation."})
    flags.append({"rule": "food_safety", "level": "info",
                  "message": "Confirm all compounds are food-grade and within local regulatory limits before use."})
    flags.append({"rule": "validation_needed", "level": "info",
                  "message": "Run blinded pairwise validation and a binomial test; do not rely on model prediction alone."})
    blocking = [f for f in flags if f["level"] == "warn"]
    return {"flags": flags, "n_warnings": len(blocking),
            "verdict": "revise before testing" if blocking else "acceptable as a starting point",
            "rules_checked": [r[0] for r in REVIEW_RULES]}
