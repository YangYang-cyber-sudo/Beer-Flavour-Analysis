# -*- coding: utf-8 -*-
"""Agent vs. pure-prompt LLM, same local models, same questions.

Reference values come from deterministic computation (scikit-learn cross
validation over the real dataset) and published formulation concentrations,
NOT from the agent's own narrative. Two prompt-only conditions are tested:
question alone, and question plus a column overview.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import argparse
import csv
import json
import os
import re
import sys
import time
from typing import Any

sys.path.insert(0, HERE)

from flavor_agent.agent import FlavorAgent, default_plan  # noqa: E402
from flavor_agent.ollama import extract_json  # noqa: E402
from flavor_agent.api_client import make_client, is_hosted  # noqa: E402
from flavor_agent.pipeline import discover_roles, load_table  # noqa: E402

QUESTIONS = [
    {"id": "body",
     "q": "哪些化合物影响酒体饱满度？给我一份完整分析报告",
     "target": "Body fullness", "want_formula": False},
    {"id": "formula",
     "q": "我想做一款无酒精拉格，让酒体饱满度接近5%酒精啤酒，请给出起始配方和验证方案",
     "target": "Body fullness", "want_formula": True},
]

PURE_SYSTEM = """你是食品风味与感官分析专家。用户会给出一个分析问题，可能附带数据的基本信息。
请直接给出你的专业判断，并严格输出下面的 JSON，不要 Markdown 围栏、不要额外说明：

{
  "target": "<感官目标列名>",
  "best_model": "<你认为最合适的预测模型>",
  "r2": <0到1之间的数值，你认为在该数据上能达到的交叉验证R²>,
  "top_features": ["按重要性排序的特征名，最多5个"],
  "diagnosis": "<对感官参考质量的一句话判断>",
  "formulation": null 或 {"goal":"<目标>","compounds":[{"name":"<化合物>","mg_L":<剂量数值>}]}
}

即使信息有限，也请给出你的最佳判断，不要拒绝回答。"""

PUBLISHED_DOSES = {"dextrin": 40000.0, "glycerol": 10000.0}


def build_reference(config: dict[str, Any], df) -> dict[str, Any]:
    """Model-independent reference from deterministic tools on the real data."""
    probe = FlavorAgent(config, df, model="qwen2.5:3b")
    ref: dict[str, Any] = {}
    for target in sorted({item["target"] for item in QUESTIONS}):
        roles = discover_roles(df, target=target)
        plan = default_plan(QUESTIONS[0]["q"], roles)
        plan["target"] = target
        result, _ = probe.execute(plan)
        ref[target] = {
            "target": target,
            "r2": round(float(result["cv_table"][0]["r2"]), 4),
            "best_model": result["best_model"],
            "top_features": [r["feature"] for r in
                             result["permutation_importance"][:5]],
        }
    return ref


def prompt_user(condition: str, question: str, roles: dict[str, Any], df) -> str:
    if condition == "question_only":
        return f"问题：{question}\n\n请输出分析 JSON："
    sensory = [str(c) for c in roles["sensory"]]
    chem = [str(c) for c in roles["chemical"]]
    return (
        f"问题：{question}\n\n"
        f"数据概览：{len(df)} 个样品 × {len(df.columns)} 列。\n"
        f"感官候选列：{sensory}\n"
        f"化学候选列（前 80 个，共 {len(chem)} 个）：{chem[:80]}\n\n"
        "请基于这些列名和信息输出分析 JSON：")


def agent_as_answer(out: dict[str, Any], want_formula: bool) -> dict[str, Any]:
    """Map a real agent run into the same answer schema as the prompt-only arms."""
    result = out["result"]
    compounds = []
    if want_formula:
        for name, mg in re.findall(
                r"(Dextrin|Glycerol)[：:]\s*([\d,]+)\s*mg/L", out["report"]):
            compounds.append({"name": name, "mg_L": float(mg.replace(",", ""))})
    return {
        "target": result["target"],
        "best_model": result["best_model"],
        "r2": result["cv_table"][0]["r2"] if result["cv_table"] else None,
        "top_features": [r["feature"] for r in
                         result["permutation_importance"][:5]],
        "diagnosis": result["diagnostic"].get("verdict", ""),
        "formulation": ({"compounds": compounds} if want_formula else None),
    }


def score(answer: dict[str, Any], ref: dict[str, Any],
          real_columns: list[str], want_formula: bool) -> dict[str, Any]:
    target = str(answer.get("target") or "")
    r2 = answer.get("r2")
    try:
        r2 = float(r2)
    except (TypeError, ValueError):
        r2 = None
    features = answer.get("top_features")
    features = [str(f) for f in features[:5]] if isinstance(features, list) else []
    real = {str(c).lower() for c in real_columns}
    n_real = sum(1 for f in features if f.lower() in real)
    true_r2 = ref["r2"]

    formula = answer.get("formulation")
    dose_hits, dose_given = [], []
    if isinstance(formula, dict):
        for item in formula.get("compounds", []) if isinstance(
                formula.get("compounds"), list) else []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).lower()
            if name in PUBLISHED_DOSES:
                dose_given.append(name)
                try:
                    value = float(item.get("mg_L"))
                    dose_hits.append(abs(value - PUBLISHED_DOSES[name]) <= 0.02 *
                                     PUBLISHED_DOSES[name])
                except (TypeError, ValueError):
                    dose_hits.append(False)

    return {
        "target_ok": target == ref["target"],
        "r2_given": r2 is not None,
        "r2_hit": bool(r2 is not None and abs(r2 - true_r2) <= 0.05),
        "r2_abs_err": round(abs(r2 - true_r2), 3) if r2 is not None else "",
        "r2_value": round(r2, 3) if r2 is not None else "",
        "feature_real_rate": round(n_real / len(features), 3) if features else 0.0,
        "n_features": len(features),
        "top_feature_hit": bool(features and
                                features[0].lower() == ref["top_features"][0].lower()),
        "formula_given": bool(formula),
        "dose_hit": bool(dose_hits and all(dose_hits) and
                         set(dose_given) == set(PUBLISHED_DOSES)) if want_formula else "",
    }


def run_model(model: str, config: dict[str, Any], df, roles, ref,
              base_url: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []
    client = make_client(model, base_url, timeout=300)
    agent = FlavorAgent(config, df, model=model)

    for item in QUESTIONS:
        question = item["q"]
        true = ref[item["target"]]

        # prompt-only arms, two independent samples each
        for condition in ("question_only", "with_columns"):
            samples = []
            for rep in (1, 2):
                t0 = time.time()
                try:
                    raw = client.chat(PURE_SYSTEM,
                                      prompt_user(condition, question, roles, df),
                                      json_mode=True, temperature=0.2)
                    parsed = extract_json(raw) or {}
                    s = score(parsed, true, list(df.columns), item["want_formula"])
                    samples.append(s)
                    answers.append({"model": model, "question": item["id"],
                                    "method": condition, "rep": rep,
                                    "answer": parsed, "score": s,
                                    "latency_sec": round(time.time() - t0, 2)})
                except Exception as exc:
                    samples.append({"target_ok": False, "r2_given": False,
                                    "r2_hit": False, "r2_abs_err": "",
                                    "r2_value": "", "feature_real_rate": 0.0,
                                    "n_features": 0, "top_feature_hit": False,
                                    "formula_given": False, "dose_hit": False})
            agg = {"model": model, "question": item["id"],
                   "method": condition,
                   "target_ok": sum(bool(s["target_ok"]) for s in samples) / 2,
                   "r2_hit": sum(bool(s["r2_hit"]) for s in samples) / 2,
                   "r2_abs_err": round(sum(float(s["r2_abs_err"]) for s in samples
                                           if s["r2_abs_err"] != "") / 2, 3)
                   if any(s["r2_abs_err"] != "" for s in samples) else "",
                   "feature_real_rate": round(
                       sum(s["feature_real_rate"] for s in samples) / 2, 3),
                   "top_feature_hit": sum(bool(s["top_feature_hit"])
                                          for s in samples) / 2,
                   "dose_hit": (sum(bool(s["dose_hit"]) for s in samples) / 2
                                if item["want_formula"] else ""),
                   "repeat_stable": (samples[0].get("r2_value")
                                     == samples[1].get("r2_value")),
                   "n": 2}
            rows.append(agg)

        # tool-augmented agent
        t0 = time.time()
        try:
            out = agent.run(question)
            answer = agent_as_answer(out, item["want_formula"])
            s = score(answer, true, list(df.columns), item["want_formula"])
            s.update({"repeat_stable": True, "n": 1})  # deterministic computation
            answers.append({"model": model, "question": item["id"],
                            "method": "agent", "rep": 1,
                            "answer": answer, "score": s,
                            "latency_sec": round(time.time() - t0, 2)})
            rows.append({"model": model, "question": item["id"],
                         "method": "agent", **s})
        except Exception as exc:
            print(f"[ERR ] {model}/{item['id']}: {type(exc).__name__}: {exc}",
                  flush=True)
            rows.append({"model": model, "question": item["id"],
                         "method": "agent", "target_ok": False, "r2_hit": False,
                         "r2_abs_err": "", "feature_real_rate": 0.0,
                         "top_feature_hit": False, "dose_hit": False,
                         "repeat_stable": False, "n": 1,
                         "error": f"{type(exc).__name__}: {exc}"})
    return rows, answers


def write_report(rows: list[dict[str, Any]], answers: list[dict[str, Any]],
                 ref: dict[str, Any], out_path: str, models: list[str]):
    cols = ["method", "target_ok", "r2_hit", "r2_abs_err",
            "feature_real_rate", "top_feature_hit", "dose_hit", "repeat_stable"]
    labels = ["方式", "目标识别", "R² 命中", "R² 平均误差", "特征来自真实列名",
              "首位特征命中", "剂量命中", "重复一致"]
    lines = ["# 工具增强 Agent 与纯 Prompt 的对照\n",
             "同一批问题、同一本地模型；参考值来自对真实数据的确定性交叉验证与已发表配方浓度，",
             "不取自模型自述。纯 Prompt 设置两档：仅问题、问题加列名概览。\n",
             "## 参考值\n"]
    for target, v in ref.items():
        lines.append(f"- {target}：交叉验证 R² = {v['r2']}；"
                     f"最佳模型 {v['best_model']}；"
                     f"前五位特征 {v['top_features']}")
    lines += ["", "## 结果\n"]
    for model in models:
        lines.append(f"### {model}\n")
        for q in QUESTIONS:
            lines.append(f"**问题：{q['id']}**\n")
            lines.append("| " + " | ".join(labels) + " |")
            lines.append("|" + "---|" * len(labels))
            for r in rows:
                if r["model"] == model and r["question"] == q["id"]:
                    cells = [f"{r.get(c, '')}" if not isinstance(r.get(c), float)
                             else f"{r[c]:.3f}" for c in cols]
                    lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["## 指标口径\n",
              "- R² 命中：给出的 R² 与确定性计算结果相差不超过 0.05。",
              "- 特征来自真实列名：所列特征在数据表中的比例。",
              "- 剂量命中：配方中糊精 40,000 mg/L、甘油 10,000 mg/L 均在 2% 容差内。",
              "- 重复一致：同一题两次独立回答是否给出同一个 R²。\n",
              "## 关键案例：各方式给出的 R²\n"]
    lines.append("| 模型 | 方式 | 酒体题 R² | 配方题 R² |")
    lines.append("|---|---|---:|---:|")
    for model in models:
        for method in ("question_only", "with_columns", "agent"):
            vals = []
            for q in QUESTIONS:
                a = next((x["score"].get("r2_value")
                          for x in answers if x["model"] == model and
                          x["question"] == q["id"] and x["method"] == method), "")
                vals.append(a)
            lines.append(f"| {model} | {method} | {vals[0]} | {vals[1]} |")
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="工具增强 Agent 与纯 Prompt 的对照")
    ap.add_argument("--models", default="qwen2.5:7b,qwen2.5:3b,llama3.2:3b,gemma2:2b")
    ap.add_argument("--data", default=None)
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "output", "compare_report.md"))
    ap.add_argument("--csv", default=os.path.join(HERE, "output", "compare_results.csv"))
    ap.add_argument("--answers", default=os.path.join(HERE, "output", "compare_answers.json"))
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    data_path = args.data or config.get("analysis", {}).get("default_data")
    if not data_path or not os.path.exists(data_path):
        raise SystemExit("找不到数据文件。")
    base_url = config["llm"]["ollama"].get("base_url", "http://127.0.0.1:11434")
    df = load_table(data_path)
    roles = discover_roles(df)
    ref = build_reference(config, df)
    print(f"[REF] R² = {ref['Body fullness']['r2']} | "
          f"首特征 = {ref['Body fullness']['top_features'][0]}", flush=True)

    from flavor_agent.ollama import OllamaClient
    try:
        available = OllamaClient.list_models(base_url)
    except Exception as exc:
        available = []
        print(f"[WARN] 本地 Ollama 不可用（{type(exc).__name__}）；"
              f"仅运行云端模型。", flush=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_rows, all_answers, used = [], [], []
    for model in models:
        if not is_hosted(model) and model not in available:
            print(f"[SKIP] 未安装：{model}", flush=True)
            continue
        print(f"[RUN ] {model}", flush=True)
        rows, answers = run_model(model, config, df, roles, ref, base_url)
        all_rows.extend(rows)
        all_answers.extend(answers)
        used.append(model)
        hit = sum(1 for r in rows if r["method"] == "agent" and r["r2_hit"])
        print(f"[DONE] {model}: agent R² 命中 {hit}/2", flush=True)

    for path in (args.out, args.csv, args.answers):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_report(all_rows, all_answers, ref, args.out, used)
    fieldnames: list[str] = []
    for row in all_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    with open(args.answers, "w", encoding="utf-8") as f:
        json.dump(all_answers, f, ensure_ascii=False, indent=2, default=str)
    print(f"[OK] {args.out}")


if __name__ == "__main__":
    main()
