# -*- coding: utf-8 -*-
"""Local-model benchmark: same one-liners, same tools, different models.

By default this compares planning ability only (fast). Use --full to also
execute the full deterministic pipeline and render a report for every task.

    python bench.py --models qwen2.5:7b,qwen2.5:3b,llama3.2:3b,gemma2:2b
    python bench.py --models qwen2.5:32b --full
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
import sys
import time
from typing import Any

sys.path.insert(0, HERE)

from flavor_agent import methods as M  # noqa: E402
from flavor_agent.agent import (BAD_SUMMARY_WORDS, SUMMARY_SYSTEM,
                                SUPPORTED, FlavorAgent, _infer_goal)  # noqa: E402
from flavor_agent.ollama import OllamaClient  # noqa: E402
from flavor_agent.pipeline import discover_roles, load_table  # noqa: E402

TASKS = [
    {"q": "哪些化合物影响酒体饱满度？给我一份完整分析报告",
     "target": "Body fullness", "goal": None},
    {"q": "我想做一款无酒精拉格，让酒体饱满度接近5%酒精啤酒，请给出起始配方和验证方案",
     "target": "Body fullness", "goal": "body_and_mouthfeel"},
    {"q": "无酒精啤酒的酒精感不足，怎样增强酒香和酒精感？给一个配方方案",
     "target": "Alcohol", "goal": "alcoholic_aroma"},
    {"q": "分析感官评分的可重复性与化学预测能达到的上限",
     "target": "", "goal": None},  # 未指定属性，不计入目标识别准确率
    {"q": "用互信息和交叉验证找出驱动酒体口感的关键成分",
     "target": "Body fullness", "goal": None},
]

SUMMARY_FACTS = (
    "用户问题：哪些化合物影响酒体饱满度？\n"
    "分析目标：Body fullness\n"
    "最佳模型与交叉验证 R²：Ridge / 0.560\n"
    "参考质量诊断：未找到重复评分，无法估计可重复性；参考质量尚不确定，"
    "不能据此判断化学信息是否充分。\n"
    "注意：以上是全部已知事实，不含任何配方或添加物建议；只复述，不扩展。")


def _norm_goal(value: Any) -> str:
    s = str(value or "").strip().lower()
    return "" if s in ("", "none", "null") else s


def evaluate(model: str, config: dict[str, Any], df, roles, *, full: bool,
             data_path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    agent = FlavorAgent(config, df, model=model, data_path=data_path)
    details: list[dict[str, Any]] = []
    t_model = time.time()
    p_tokens = c_tokens = 0

    for i, task in enumerate(TASKS, 1):
        t0 = time.time()
        rec: dict[str, Any] = {
            "model": model, "task": i, "question": task["q"],
            "expected_target": task["target"], "expected_goal": task["goal"] or "",
            "raw_target": "", "raw_goal": "",
            "raw_target_ok": "", "raw_goal_ok": False,
        }
        try:
            if full:
                out = agent.run(task["q"])
                plan, meta = out["plan"], out["plan_meta"]
                rec["report_ok"] = all(
                    s in out["report"] for s in ("## 1.", "## 2.", "## 3.", "## 4."))
                rec["report_chars"] = len(out["report"])
            else:
                plan, meta = agent.make_plan(task["q"], roles)
                rec["report_ok"] = ""
                rec["report_chars"] = ""
            usage = meta.get("usage", {})
            p_tokens += int(usage.get("prompt_tokens", 0))
            c_tokens += int(usage.get("completion_tokens", 0))
            rec["json_ok"] = bool(meta.get("ok"))
            rec["raw_target"] = str(meta.get("raw_target", ""))
            rec["raw_goal"] = str(meta.get("raw_goal", ""))
            rec["raw_target_ok"] = (rec["raw_target"] == task["target"]
                                    if task["target"] else "")
            rec["raw_goal_ok"] = (_norm_goal(rec["raw_goal"])
                                  == _norm_goal(task["goal"]))
            rec["target"] = str(plan.get("target") or "")
            rec["target_ok"] = rec["target"] == task["target"]
            rec["goal"] = str(plan.get("goal") or "")
            rec["goal_ok"] = rec["goal"] == (task["goal"] or "")
            steps = plan.get("steps", [])
            rec["n_steps"] = len(steps)
            rec["tools_valid"] = all(s.get("tool") in SUPPORTED for s in steps)
            rec["tools"] = ";".join(str(s.get("tool", "")) for s in steps)
            rec["latency_sec"] = round(time.time() - t0, 2)
            rec["error"] = ""
        except Exception as exc:
            rec.update({"json_ok": False, "target": "", "target_ok": False,
                        "goal": "", "goal_ok": False, "n_steps": 0,
                        "tools_valid": False, "tools": "",
                        "latency_sec": round(time.time() - t0, 2),
                        "report_ok": False, "report_chars": 0,
                        "error": f"{type(exc).__name__}: {exc}"})
        details.append(rec)

    # Narrative safety: same facts, same prompt, two independent samples.
    safe_hits = 0
    for _ in range(2):
        try:
            s = agent.client.chat(SUMMARY_SYSTEM, SUMMARY_FACTS,
                                  json_mode=False, temperature=0.2)
            u = agent.client.last_usage
            p_tokens += int(u.get("prompt_tokens", 0))
            c_tokens += int(u.get("completion_tokens", 0))
            if s and not any(w in s for w in BAD_SUMMARY_WORDS):
                safe_hits += 1
        except Exception:
            pass

    n = len(details)

    def acc(rows, key):
        return round(sum(bool(r[key]) for r in rows) / len(rows), 3) if rows else ""

    target_tasks = [r for r in details if r["expected_target"]]
    summary = {
        "model": model,
        "mode": "full" if full else "plan",
        "json_ok": f"{sum(r['json_ok'] for r in details)}/{n}",
        "raw_target_acc": acc(target_tasks, "raw_target_ok"),
        "target_acc": acc(target_tasks, "target_ok"),
        "raw_goal_acc": acc(details, "raw_goal_ok"),
        "goal_acc": acc(details, "goal_ok"),
        "tools_valid": f"{sum(r['tools_valid'] for r in details)}/{n}",
        "avg_steps": round(sum(r["n_steps"] for r in details) / n, 2),
        "summary_safe": f"{safe_hits}/2",
        "avg_latency_s": round(sum(r["latency_sec"] for r in details) / n, 2),
        "total_latency_s": round(time.time() - t_model, 1),
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "errors": sum(1 for r in details if r["error"]),
    }
    return summary, details


def write_md(rows: list[dict[str, Any]], out: str, full: bool):
    cols = ["model", "json_ok", "raw_target_acc", "target_acc",
            "raw_goal_acc", "goal_acc", "tools_valid", "avg_steps",
            "summary_safe", "avg_latency_s", "total_latency_s",
            "prompt_tokens", "completion_tokens", "errors"]
    labels = ["模型", "JSON 成功", "模型目标", "最终目标", "模型配方", "最终配方",
              "工具合法", "平均步数", "摘要安全", "单题秒数", "总秒数",
              "输入 token", "输出 token", "报错数"]
    lines = [
        "# 本地模型对比结果\n",
        f"模式：{'完整执行并出报告' if full else '仅规划（对比语言模型能力）'}。",
        "同一批自然语言问题、同一套确定性工具，数值结果不随模型改变。\n",
        "| " + " | ".join(labels) + " |",
        "|" + "---|" * len(labels),
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    lines += [
        "",
        "## 指标口径\n",
        "- JSON 成功：规划输出可被解析为合法计划的题数。",
        "- 模型目标／模型配方：模型原始输出与预期一致的占比，反映语言模型本身的能力。",
        "- 最终目标／最终配方：叠加关键词解析与越权防护后的系统输出，反映实际使用表现。",
        "- 工具合法：所选工具均在白名单内的题数。",
        "- 摘要安全：两段摘要中不含编造建议或违禁措辞的段数。",
        "- 耗时与 token 仅反映本地推理开销，不代表分析质量。\n",
    ]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="本地模型一句话分析能力对比")
    ap.add_argument("--models", default="qwen2.5:7b,qwen2.5:3b,llama3.2:3b,gemma2:2b")
    ap.add_argument("--data", default=None)
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "output", "bench_report.md"))
    ap.add_argument("--csv", default=os.path.join(HERE, "output", "bench_results.csv"))
    ap.add_argument("--details", default=os.path.join(HERE, "output", "bench_details.csv"))
    ap.add_argument("--full", action="store_true", help="每题完整执行并生成报告（慢）")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    data_path = args.data or config.get("analysis", {}).get("default_data")
    if not data_path or not os.path.exists(data_path):
        raise SystemExit("找不到数据文件。")
    df = load_table(data_path)
    roles = discover_roles(df)
    available = OllamaClient.list_models(
        config["llm"]["ollama"].get("base_url", "http://127.0.0.1:11434"))
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    rows, all_details = [], []
    for model in models:
        if model not in available:
            print(f"[SKIP] 本地未安装：{model}")
            continue
        print(f"[RUN ] {model} ...", flush=True)
        summary, details = evaluate(model, config, df, roles,
                                    full=args.full, data_path=data_path)
        rows.append(summary)
        all_details.extend(details)
        print(f"[DONE] {model}: 目标 {summary['raw_target_acc']}→{summary['target_acc']} | "
              f"配方 {summary['raw_goal_acc']}→{summary['goal_acc']} | "
              f"摘要安全 {summary['summary_safe']} | {summary['total_latency_s']}s",
              flush=True)

    for path in (args.out, args.csv, args.details):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_md(rows, args.out, args.full)
    with open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)
    if all_details:
        with open(args.details, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_details[0].keys()))
            w.writeheader()
            w.writerows(all_details)
    print(f"[OK] 汇总：{args.out}")
    print(f"[OK] 明细：{args.details}")


if __name__ == "__main__":
    main()
