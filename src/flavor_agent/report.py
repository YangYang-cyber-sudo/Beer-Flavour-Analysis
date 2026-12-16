# -*- coding: utf-8 -*-
"""Render analysis results into a readable Chinese Markdown report.

The deterministic facts come straight from the pipeline; the language layer
may optionally polish a few passages but never changes numbers.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

from typing import Any

from .llm import LanguageLayer


def _fmt(x, digits=3):
    if x is None:
        return "N/A"
    try:
        if isinstance(x, str):
            return x
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def render_markdown(result: dict[str, Any], lang: LanguageLayer | None = None) -> str:
    d = result["data"]
    diag = result["diagnostic"]
    cv = result["cv_table"]
    perm = result["permutation_importance"]
    shap = result["shap_importance"]

    lines: list[str] = []
    lines.append("# 风味—感官数据分析报告\n")
    lines.append(f"- 数据文件：`{d['path']}`")
    lines.append(f"- 数据规模：{d['n_rows']} 个样品 × {d['n_columns']} 列")
    lines.append(f"- 化学候选特征：{d['n_chemical_candidates']} 个；感官候选指标：{d['n_sensory_candidates']} 个")
    lines.append(f"- 分析目标（感官指标）：**{result['target']}**")
    lines.append(f"- 用户问题：{result['question']}")

    lines.append("## 1. 模型预测表现（交叉验证）\n")
    lines.append("| 模型 | 交叉验证 R² | RMSE | 样本数 |")
    lines.append("|---|---:|---:|---:|")
    for r in cv:
        note = f"（{r['error']}）" if r.get("error") else ""
        lines.append(f"| {r['model']} | {_fmt(r.get('r2'))} | {_fmt(r.get('rmse'))} | {r.get('n', '')} {note} |")
    lines.append("")
    lines.append(f"表现最好的模型：**{result['best_model']}**。")
    if lang and lang.enabled:
        facts = "; ".join(f"{r['model']} R2={_fmt(r.get('r2'))}" for r in cv[:4])
        p = lang.polish("模型表现", facts)
        if p:
            lines.append("\n" + p)
    lines.append("")

    kind = result.get("importance_kind", "置换重要性")
    lines.append(f"## 2. 关键化学特征（{kind}）\n")
    if kind == "SHAP":
        lines.append("| 排名 | 特征 | SHAP 均值 |")
        lines.append("|---:|---|---:|")
        for i, r in enumerate(perm[:10], 1):
            lines.append(f"| {i} | {r['feature']} | {_fmt(r.get('shap_mean_abs'), 4)} |")
    else:
        lines.append("| 排名 | 特征 | 平均重要性 |")
        lines.append("|---:|---|---:|")
        for i, r in enumerate(perm[:10], 1):
            val = r.get("importance_mean", r.get("importance"))
            lines.append(f"| {i} | {r['feature']} | {_fmt(val, 4)} |")
    lines.append("")
    if not result.get("shap_importance") and kind != "SHAP":
        lines.append("> 说明：当前最佳模型不是树模型，SHAP 树解释器不适用，"
                     "已用通用重要性排序替代。\n")

    span = diag.get("rating_span")
    lines.append("## 3. 参考质量诊断（对应上限）\n")
    lines.append(f"- 感官评分的不同取值个数：{diag['distinct_rating_values']}")
    if span is not None:
        lines.append(f"- 评分跨度：{_fmt(span, 2)}")
    lines.append(f"- 评分分辨率判断：{diag['rating_resolution']}")
    rr = diag.get("replicate_reproducibility")
    lines.append(f"- 重复评分可重复性估计：{_fmt(rr) if rr is not None else '无法估计（数据中无重复评分）'}")
    lines.append(f"- 当前可达到的最佳 R²：{_fmt(diag.get('best_attainable_r2'))}\n")
    lines.append("**诊断结论：** " + diag["verdict"] + "\n")
    if lang and lang.enabled:
        p = lang.polish("参考质量诊断", diag["verdict"])
        if p:
            lines.append(p + "\n")

    lines.append("## 4. 解释与建议\n")
    lines.append("- 模型只给出统计上的预测关系，不等同于因果作用；关键特征应在受控实验中验证。")
    lines.append("- 若 R² 偏低，先检查感官参考本身的可重复性，再判断化学测量是否缺乏信息。")
    lines.append("- 全部数值取自同一份数据，分析步骤可通过随附的结构化结果复查。\n")

    return "\n".join(lines)
