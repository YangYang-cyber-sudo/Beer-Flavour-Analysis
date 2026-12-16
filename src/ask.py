# -*- coding: utf-8 -*-
"""一句话自动出报告：python ask.py --ask "哪些化合物影响酒体饱满度"

The local model plans which tools to run; all numbers come from the
deterministic toolkit. Falls back to the standard pipeline if planning fails.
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

from flavor_agent.agent import FlavorAgent  # noqa: E402
from flavor_agent.ollama import OllamaClient  # noqa: E402
from flavor_agent.pipeline import load_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="一句话 → 自动分析 → Markdown 报告")
    ap.add_argument("--ask", required=True, help="自然语言问题，一句话即可")
    ap.add_argument("--data", default=None, help="CSV/XLSX 路径；省略则用默认数据")
    ap.add_argument("--model", default=None, help="本地模型名，如 qwen2.5:7b")
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config.json"))
    ap.add_argument("--out", default=None, help="报告输出路径 .md")
    ap.add_argument("--json-out", default=None, help="含计划/轨迹的结构化输出 .json")
    ap.add_argument("--list-models", action="store_true", help="列出本地可用模型")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    ocfg = config.get("llm", {}).get("ollama", {})

    if args.list_models:
        try:
            for m in OllamaClient.list_models(ocfg.get("base_url", "http://127.0.0.1:11434")):
                print(m)
        except Exception as exc:
            raise SystemExit(f"无法连接本地模型服务：{exc}")
        return

    data_path = args.data or config.get("analysis", {}).get("default_data")
    if not data_path or not os.path.exists(data_path):
        raise SystemExit("需要 --data 指定数据文件，或在 config.json 中设置 analysis.default_data。")
    df = load_table(data_path)

    agent = FlavorAgent(config, df, model=args.model, data_path=data_path)
    out = agent.run(args.ask)

    report_path = args.out or os.path.join(HERE, "output", "ask_report.md")
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(out["report"])

    plan, result = out["plan"], out["result"]
    print(f"[OK] 模型：{out['model']} | 耗时：{out['elapsed_sec']}s")
    print(f"[OK] 目标：{plan['target']} | 配方：{plan.get('goal') or '无'}")
    print(f"[OK] 工具：{[s['tool'] for s in plan['steps']]}")
    print(f"[OK] 报告：{report_path}")
    print(f"[OK] 规划成功：{out['plan_meta']['ok']} | "
          f"工具成功 {len([t for t in out['trace'] if t['status'] == 'ok'])} 项")

    if args.json_out:
        payload = {
            "model": out["model"],
            "question": out["question"],
            "plan": plan,
            "plan_meta": out["plan_meta"],
            "trace": out["trace"],
            "result": result,
            "elapsed_sec": out["elapsed_sec"],
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
        print(f"[OK] 结构化输出：{args.json_out}")


if __name__ == "__main__":
    main()
