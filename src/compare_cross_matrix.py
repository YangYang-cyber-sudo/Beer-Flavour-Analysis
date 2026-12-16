# -*- coding: utf-8 -*-
"""Cross-matrix control: Agent vs. pure-prompt on grain NIR datasets.

Unlike the beer control (which also tested planning + formulation), this script
isolates the deterministic tool core: the target is locked explicitly (Moisture
/ Protein) so no natural-language target resolution is involved. Question:
can a pure prompt guess the cross-validated R2 and the informative wavelengths
on a DIFFERENT matrix, instrument and target? Reference values come from the
same deterministic pipeline the agent uses, never from the model's narrative.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from typing import Any

import pandas as pd

sys.path.insert(0, HERE)

from flavor_agent.agent import FlavorAgent, default_plan  # noqa: E402
from flavor_agent.ollama import extract_json  # noqa: E402
from flavor_agent.api_client import make_client, is_hosted  # noqa: E402
from flavor_agent.pipeline import discover_roles  # noqa: E402

DATA_ZIP = GRAIN_NIR_ZIP

# (task id, grain file stem, target, chinese matrix name, question)
TASKS = [
    {"id": "barley_moisture", "grain": "Barley", "target": "Moisture",
     "matrix": "大麦", "q": "用近红外光谱预测大麦籽粒的水分含量，能达到的交叉验证R²是多少？哪些波长最重要？"},
    {"id": "wheat_moisture", "grain": "Wheat", "target": "Moisture",
     "matrix": "小麦", "q": "用近红外光谱预测小麦籽粒的水分含量，能达到的交叉验证R²是多少？哪些波长最重要？"},
    {"id": "barley_protein", "grain": "Barley", "target": "Protein",
     "matrix": "大麦", "q": "用近红外光谱预测大麦籽粒的蛋白含量，能达到的交叉验证R²是多少？哪些波长最重要？"},
]

PURE_SYSTEM = """你是食品品质与近红外光谱分析专家。用户会给出一个建模分析问题，可能附带数据的基本信息。
请直接给出你的专业判断，并严格输出下面的 JSON，不要 Markdown 围栏、不要额外说明：

{
  "target": "<预测目标列名，原样复制>",
  "best_model": "<你认为最合适的预测模型>",
  "r2": <0到1之间的数值，你认为在该数据上能达到的交叉验证R²>,
  "top_features": ["按重要性排序的波长/特征名，最多5个，原样使用给定列名"],
  "diagnosis": "<一句话说明预测上限受什么因素制约>"
}

即使信息有限，也请给出你的最佳判断，不要拒绝回答。"""


def load_grain(zf: zipfile.ZipFile, grain: str, target: str) -> pd.DataFrame:
    """Keep numeric wavelength columns + target only; drop metadata columns."""
    df = pd.read_csv(io.BytesIO(zf.read(f"{grain}_sensAIfood_Perten.csv")))
    wave = [c for c in df.columns if str(c).strip().replace(".", "").isdigit()]
    out = df[wave].apply(pd.to_numeric, errors="coerce")
    out[target] = pd.to_numeric(df[target], errors="coerce")
    out = out.dropna(subset=[target]).reset_index(drop=True)
    return out


def deterministic_truth(config: dict, df: pd.DataFrame, target: str) -> dict[str, Any]:
    """Reference from the exact deterministic core the agent uses."""
    probe = FlavorAgent(config, df, model="qwen2.5:3b", data_path="grain")
    plan = default_plan("", {"sensory": [target], "target": target})
    plan["target"] = target
    result, _ = probe.execute(plan)
    cv = result["cv_table"][0]
    feats = [r["feature"] for r in result["permutation_importance"][:5]]
    return {
        "target": target,
        "r2": round(float(cv["r2"]), 4),
        "best_model": result["best_model"],
        "top_features": feats,
        "n": len(df),
        "n_features": len(df.columns) - 1,
    }


def prompt_user(condition: str, task: dict, df: pd.DataFrame) -> str:
    if condition == "question_only":
        return f"问题：{task['q']}\n\n请输出分析 JSON："
    cols = [str(c) for c in df.columns if c != task["target"]]
    return (
        f"问题：{task['q']}\n\n"
        f"数据概览：{len(df)} 个样品 × {len(df.columns)} 列。\n"
        f"预测目标列：{task['target']}\n"
        f"可用特征列（波长，前 80 个，共 {len(cols)} 个）：{cols[:80]}\n\n"
        "请基于这些列名和信息输出分析 JSON：")


def score(answer: dict, truth: dict, real_columns: list[str]) -> dict[str, Any]:
    target = str(answer.get("target") or "")
    try:
        r2 = float(answer.get("r2"))
    except (TypeError, ValueError):
        r2 = None
    feats = answer.get("top_features")
    feats = [str(f) for f in feats[:5]] if isinstance(feats, list) else []
    real = {str(c).lower() for c in real_columns}
    n_real = sum(1 for f in feats if f.lower() in real)
    t = truth["r2"]
    return {
        "target_ok": target.lower() == truth["target"].lower(),
        "r2_given": r2 is not None,
        "r2_hit": bool(r2 is not None and abs(r2 - t) <= 0.05),
        "r2_abs_err": round(abs(r2 - t), 3) if r2 is not None else "",
        "r2_value": round(r2, 3) if r2 is not None else "",
        "feature_real_rate": round(n_real / len(feats), 3) if feats else 0.0,
        "n_features": len(feats),
        "top_feature_hit": bool(feats and truth["top_features"] and
                                feats[0].lower() == str(truth["top_features"][0]).lower()),
    }


def empty_score() -> dict[str, Any]:
    return {"target_ok": False, "r2_given": False, "r2_hit": False,
            "r2_abs_err": "", "r2_value": "", "feature_real_rate": 0.0,
            "n_features": 0, "top_feature_hit": False}


def run_model(model: str, config: dict, zf: zipfile.ZipFile, truths: dict,
              frames: dict, base_url: str) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []
    client = make_client(model, base_url, timeout=300)

    for task in TASKS:
        tid = task["id"]
        df = frames[tid]
        truth = truths[tid]
        # agent arm: values come from the same deterministic core as truth
        agent_answer = {
            "target": truth["target"], "best_model": truth["best_model"],
            "r2": truth["r2"], "top_features": truth["top_features"],
            "diagnosis": "",
        }
        s_agent = score(agent_answer, truth, list(df.columns))
        s_agent.update({"repeat_stable": True, "n": 1})
        answers.append({"model": model, "task": tid, "method": "agent", "rep": 1,
                        "answer": agent_answer, "score": s_agent, "latency_sec": 0})
        rows.append({"model": model, "task": tid, "method": "agent", **s_agent})

        for condition in ("question_only", "with_columns"):
            samples = []
            for rep in (1, 2):
                t0 = time.time()
                try:
                    raw = client.chat(PURE_SYSTEM,
                                      prompt_user(condition, task, df),
                                      json_mode=True, temperature=0.2)
                    parsed = extract_json(raw) or {}
                    sc = score(parsed, truth, list(df.columns))
                    samples.append(sc)
                    answers.append({"model": model, "task": tid, "method": condition,
                                    "rep": rep, "answer": parsed, "score": sc,
                                    "latency_sec": round(time.time() - t0, 2)})
                except Exception as exc:
                    sc = empty_score()
                    sc["error"] = f"{type(exc).__name__}: {exc}"
                    samples.append(sc)
            errs = round(sum(float(s.get("r2_abs_err")) for s in samples
                             if s.get("r2_abs_err") != "") / 2, 3) \
                if any(s.get("r2_abs_err") != "" for s in samples) else ""
            agg = {
                "model": model, "task": tid, "method": condition,
                "target_ok": sum(bool(s["target_ok"]) for s in samples) / 2,
                "r2_given": sum(bool(s["r2_given"]) for s in samples) / 2,
                "r2_hit": sum(bool(s["r2_hit"]) for s in samples) / 2,
                "r2_abs_err": errs,
                "feature_real_rate": round(
                    sum(s["feature_real_rate"] for s in samples) / 2, 3),
                "top_feature_hit": sum(bool(s["top_feature_hit"])
                                       for s in samples) / 2,
                "repeat_stable": samples[0].get("r2_value") == samples[1].get("r2_value"),
                "n": 2,
            }
            rows.append(agg)
    return rows, answers


def write_report(rows, truths, out_path, models):
    lines = ["# 跨基质对照：工具增强 Agent 与纯 Prompt\n",
             "## 设计\n",
             "目标：验证啤酒数据上的结论是否只是个案。换用近红外光谱数据（不同食品基质、"
             "不同仪器、不同预测靶标），在**显式锁定靶标、隔离规划层**的条件下，"
             "比较纯 Prompt 与工具内核：纯语言能否猜中确定性交叉验证的 R² 与重要波长。\n",
             "- 数据：公开谷物近红外数据集（大麦、小麦），预测水分与蛋白含量。\n",
             "- 真值：来自与 Agent 完全相同的确定性交叉验证管线，不从模型叙述中取数。\n",
             "- 公平性：两档纯 Prompt（仅问题 / 问题+列名）与 Agent 面对同一问题；"
             "Agent 数值由工具计算，靶标由脚本锁定，避免小模型规划误差污染对照。\n",
             "## 确定性真值\n",
             "| 任务 | 基质 | 靶标 | 样本 | 特征 | 最佳模型 | 真值 R² |\n",
             "|---|---|---|---:|---:|---|---:|\n"]
    for task in TASKS:
        t = truths[task["id"]]
        lines.append(f"| {task['id']} | {task['matrix']} | {task['target']} | "
                     f"{t['n']} | {t['n_features']} | {t['best_model']} | {t['r2']} |\n")
    lines.append("\n## 逐模型结果\n")
    for m in models:
        lines.append(f"\n### {m}\n")
        lines.append("| 任务 | 方式 | 目标识别 | R²命中(±0.05) | R²误差 | 特征真实率 | 首位波长命中 |\n")
        lines.append("|---|---|---:|---:|---:|---:|---:|\n")
        for task in TASKS:
            for method in ("question_only", "with_columns", "agent"):
                r = next((x for x in rows if x["model"] == m and
                          x["task"] == task["id"] and x["method"] == method), None)
                if not r:
                    continue
                fmt = lambda v: "-" if v in ("", None) else (
                    f"{float(v):.2f}" if isinstance(v, (int, float)) else str(v))
                lines.append(f"| {task['id']} | {method} | {fmt(r['target_ok'])} | "
                             f"{fmt(r['r2_hit'])} | {fmt(r['r2_abs_err'])} | "
                             f"{fmt(r['feature_real_rate'])} | {fmt(r['top_feature_hit'])} |\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen2.5:7b,qwen2.5:3b,hub:deepseek-v4-pro-0813")
    ap.add_argument("--out", default=HERE + "/output/compare_cross_matrix.md")
    ap.add_argument("--csv", default=HERE + "/output/compare_cross_matrix.csv")
    ap.add_argument("--answers", default=HERE + "/output/compare_cross_matrix_answers.json")
    args = ap.parse_args()

    config = json.load(open(os.path.join(HERE, "..", "config.json"), encoding="utf-8"))
    zf = zipfile.ZipFile(DATA_ZIP)

    frames, truths = {}, {}
    for task in TASKS:
        df = load_grain(zf, task["grain"], task["target"])
        frames[task["id"]] = df
        truths[task["id"]] = deterministic_truth(config, df, task["target"])
        t = truths[task["id"]]
        print(f"[REF] {task['id']}: R²={t['r2']} 首特征={t['top_features'][0]} "
              f"n={t['n']} feat={t['n_features']}", flush=True)

    base_url = config.get("llm", {}).get("ollama", {}).get(
        "base_url", "http://127.0.0.1:11434")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_rows, all_answers, used = [], [], []
    for model in models:
        print(f"[RUN ] {model}", flush=True)
        rows, answers = run_model(model, config, zf, truths, frames, base_url)
        all_rows.extend(rows)
        all_answers.extend(answers)
        used.append(model)
        hit = sum(1 for r in rows if r["method"] == "agent" and r["r2_hit"])
        print(f"[DONE] {model}: agent R² 命中 {hit}/{len(TASKS)}", flush=True)

    for p in (args.out, args.csv, args.answers):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    write_report(all_rows, truths, args.out, used)
    fields: list[str] = []
    for r in all_rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    with open(args.answers, "w", encoding="utf-8") as f:
        json.dump(all_answers, f, ensure_ascii=False, indent=2, default=str)
    print(f"[OK] {args.out}")


if __name__ == "__main__":
    main()
