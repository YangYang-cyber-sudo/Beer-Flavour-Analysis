# -*- coding: utf-8 -*-
"""命令行入口：python run.py --data <表> --question <问题> [--target <感官列>]

输出一份中文 Markdown 分析报告；数值全部来自确定性工具包，语言层可选润色。
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import argparse
import json
import os
import sys

sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402
from flavor_agent import methods as M  # noqa: E402
from flavor_agent.pipeline import load_table, discover_roles, resolve_target  # noqa: E402
from flavor_agent.llm import LanguageLayer  # noqa: E402


def build_result(df, target, question, analysis_cfg):
    roles = discover_roles(df, target=target)
    X = df[roles["chemical"]].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[target], errors="coerce")

    feats = M.mutual_info_screen(X, y, int(analysis_cfg.get("top_k_features", 15)))
    Xs = X[feats]
    cv = M.multi_model_cv(Xs, y, int(analysis_cfg.get("cv_folds", 5)))
    best = cv.iloc[0]["model"] if len(cv) and pd.notna(cv.iloc[0]["r2"]) else "GBR"

    shap_rank = M.shap_ranking(Xs, y, best, 10)
    if isinstance(shap_rank, list) and shap_rank:
        importance = shap_rank
        importance_kind = "SHAP"
    else:
        impurity = M.impurity_ranking(Xs, y, best, 10)
        if isinstance(impurity, list) and impurity:
            importance = impurity
            importance_kind = "impurity"
        else:
            # 通用兜底：置换重要性对线性/PLS 等所有模型都可用
            from sklearn.inspection import permutation_importance as _pi
            mask = y.notna() & Xs.notna().all(axis=1)
            model, Xc, yc = M._fit_best(Xs, y, best)
            pi = _pi(model, Xc, yc, n_repeats=10, random_state=42, scoring="r2")
            order = pi.importances_mean.argsort()[::-1][:10]
            importance = [{"feature": Xc.columns[i],
                           "importance": float(pi.importances_mean[i])} for i in order]
            importance_kind = "permutation"

    id_col = next((c for c in roles["meta"] if str(c).lower() in ("sample", "id", "code")), None)
    diag = M.reference_ceiling_diagnostic(
        df, target, float(cv.iloc[0]["r2"]), id_col)

    return {
        "data": {"path": "", "n_rows": len(df), "n_columns": len(df.columns),
                 "n_chemical_candidates": len(roles["chemical"]),
                 "n_sensory_candidates": len(roles["sensory"])},
        "question": question, "target": target, "features_used": feats,
        "cv_table": cv.to_dict("records"), "best_model": best,
        "permutation_importance": importance,
        "importance_kind": importance_kind,
        "shap_importance": shap_rank if isinstance(shap_rank, list) else None,
        "diagnostic": diag, "has_shap": M.HAS_SHAP, "has_xgb": M.HAS_XGB,
    }


def main():
    ap = argparse.ArgumentParser(description="风味—感官数据分析工具包")
    ap.add_argument("--data", help="CSV/XLSX 数据路径")
    ap.add_argument("--question", default="", help="自然语言问题，用于推断目标列")
    ap.add_argument("--target", default=None, help="直接指定感官目标列名")
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config.json"))
    ap.add_argument("--out", default=None, help="报告输出路径 .md")
    ap.add_argument("--json-out", default=None, help="结构化结果输出 .json")
    ap.add_argument("--list-tools", action="store_true", help="列出可供 LLM 调用的工具")
    ap.add_argument("--formulation", default=None,
                    help="配方设计目标：body_and_mouthfeel / alcoholic_aroma / matrix_adaptation")
    ap.add_argument("--matrix", default="non-alcoholic lager", help="目标饮料基质")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)

    if args.list_tools:
        print(json.dumps(M.list_tools(), ensure_ascii=False, indent=2))
        return

    if not args.data:
        raise SystemExit("需要 --data 指定数据文件（或用 --list-tools 查看工具）。")

    df = load_table(args.data)
    roles = discover_roles(df, target=args.target)
    lang = LanguageLayer(config.get("llm", {}))

    target = args.target
    if not target and args.question:
        target = lang.interpret_question(args.question, roles["sensory"])
    if not target and args.question and roles["sensory"]:
        target = resolve_target(df, roles, args.question)
    target = target or roles["target"]
    if not target:
        raise SystemExit("无法确定分析目标，请用 --target 指定感官指标列名。")

    result = build_result(df, target, args.question, config.get("analysis", {}))
    result["data"]["path"] = args.data

    from flavor_agent.report import render_markdown
    md = render_markdown(result, lang)

    # 配方功能：从模型重要性挑候选 + 生成文献起始配方
    if args.formulation:
        from flavor_agent import formulation as F
        rank = result.get("shap_importance") or result.get("permutation_importance") or []
        cand = F.formulation_candidates(rank, top_n=10)
        design = F.formulation_designer(args.formulation, args.matrix)
        review = F.formulation_review(design, args.matrix)
        md += "\n" + F.render_formulation_section(result, cand, design)
        md += "\n### 5.4 评审意见（配方核查）\n\n"
        md += f"- 结论：**{review['verdict']}**\n"
        for fl in review["flags"]:
            md += f"- [{fl['level']}] {fl['rule']}：{fl['message']}\n"

    out = args.out or os.path.join(HERE, "output", "report.md")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    top = result["cv_table"][0] if result["cv_table"] else {}
    print(f"[OK] 报告：{out}")
    print(f"[OK] 目标：{target} | 最佳模型：{result['best_model']} | 最佳 R2：{top.get('r2')}")
    print(f"[OK] SHAP 可用：{result['has_shap']} | XGBoost 可用：{result['has_xgb']}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"[OK] 结构化结果：{args.json_out}")


if __name__ == "__main__":
    main()
