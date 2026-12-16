# -*- coding: utf-8 -*-
"""Turn one natural-language sentence into a complete analysis report.

Flow:  user sentence -> LLM plan (JSON) -> deterministic tool execution
       -> LLM executive summary -> Markdown report.

The LLM never computes numbers. Tool selection is validated against a
whitelist, and any planning failure falls back to the standard pipeline so a
small 7B model cannot break the run.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import json
import time
from typing import Any

import pandas as pd

from . import methods as M
from . import formulation as F
from .ollama import extract_json
from .api_client import make_client
from .pipeline import discover_roles
from .report import render_markdown

# Tools the planner is allowed to select. Data-dependent arguments (df, X, y,
# target) are injected by the executor, never by the model.
SUPPORTED = {
    "mutual_info_screen", "l1_screen", "multi_model_cv", "nested_cv",
    "shap_ranking", "impurity_ranking", "reference_ceiling_diagnostic",
    "formulation_candidates", "formulation_designer", "formulation_review",
    "binomial_test", "group_comparison", "linear_association",
    "mutual_information_matrix",
}

DEFAULT_STEPS = [
    {"tool": "mutual_info_screen", "params": {"top_k": 15}},
    {"tool": "multi_model_cv", "params": {"cv_folds": 5}},
    {"tool": "shap_ranking", "params": {"top_n": 10}},
    {"tool": "reference_ceiling_diagnostic", "params": {}},
]

PLAN_SYSTEM = """你是食品风味—感官分析规划器。根据用户一句话和数据列信息，输出严格 JSON 计划。

只能使用以下工具名（必须完全一致）：
- mutual_info_screen：互信息筛选化学特征，params {"top_k": 整数}
- l1_screen：L1 正则筛选特征，params {"top_k": 整数}
- multi_model_cv：多模型交叉验证，params {"cv_folds": 整数}
- nested_cv：嵌套交叉验证，params {"outer_folds": 整数, "inner_folds": 整数}
- shap_ranking：SHAP 特征重要性，params {"top_n": 整数}
- impurity_ranking：不纯度特征重要性，params {"top_n": 整数}
- reference_ceiling_diagnostic：感官参考质量与可达上限诊断，params {}
- binomial_test：二项检验，params {"n_correct": 整数, "n_total": 整数, "p0": 0.5}
- formulation_candidates：从重要性结果挑可入配方候选物，params {"top_n": 整数}
- formulation_designer：给出文献起始配方，params {"goal": "...", "matrix": "..."}
- formulation_review：配方安全性与基质适配评审，params {}

goal 只能是 null / body_and_mouthfeel / alcoholic_aroma / matrix_adaptation。
matrix 默认 "non-alcoholic lager"。

严格输出这个结构，不要 Markdown 围栏，不要任何额外说明：
{"target":"<从感官候选列中原样复制一个列名>","goal":null,"matrix":"non-alcoholic lager","steps":[{"tool":"mutual_info_screen","params":{"top_k":15}},{"tool":"multi_model_cv","params":{"cv_folds":5}},{"tool":"shap_ranking","params":{"top_n":10}},{"tool":"reference_ceiling_diagnostic","params":{}}],"brief":"<一句话中文说明你要做什么>"}

标准步骤就是上面四步。

判断 goal 的规则：只要用户提出“配方 / 起始配方 / 配方设计 / 设计方案 / 验证方案 /
怎么配 / 加什么 / 做一款 / recipe / formulation”等意图，就必须设置 goal 并追加配方三步，绝不能输出 null。
- 提到酒体、饱满、口感、body、mouthfeel → body_and_mouthfeel
- 提到酒精感、酒香、香气、aroma、alcohol → alcoholic_aroma
- 只提到基质适配、matrix → matrix_adaptation

配方计划示例：
{"target":"Body fullness","goal":"body_and_mouthfeel","matrix":"non-alcoholic lager","steps":[{"tool":"mutual_info_screen","params":{"top_k":15}},{"tool":"multi_model_cv","params":{"cv_folds":5}},{"tool":"shap_ranking","params":{"top_n":10}},{"tool":"reference_ceiling_diagnostic","params":{}},{"tool":"formulation_candidates","params":{"top_n":10}},{"tool":"formulation_designer","params":{"goal":"body_and_mouthfeel","matrix":"non-alcoholic lager"}},{"tool":"formulation_review","params":{}}],"brief":"分析关键特征并给出起始配方与验证方案"}"""

SUMMARY_SYSTEM = (
    "你是食品感官数据分析助手。根据给出的事实写一段 2-4 句的中文执行摘要。"
    "硬性规则：\n"
    "1. 只复述事实中给出的数值与结论，不提出任何建议、方案、配方、浓度、剂量。\n"
    "2. 不翻译、不改写任何英文名称，原样照抄；不把统计相关变量说成应当添加的成分。\n"
    "3. 不编造事实中不存在的数值、浓度或因果关系，不写评价性套话。\n"
    "4. 直接返回摘要正文，不要标题、不要 Markdown。")

BAD_SUMMARY_WORDS = (
    "建议", "应该", "添加", "加入", "设置为", "推荐", "可采用", "适量",
)


FORMULATION_HINTS = (
    "配方", "起始浓度", "设计方案", "验证方案", "怎么配", "加什么",
    "做一款", "做一个", "配一款", "formulation", "recipe", "formulate",
)


def _has_formulation_intent(question: str) -> bool:
    return any(h in str(question).lower() for h in FORMULATION_HINTS)


TARGET_HINTS = [
    (("酒体", "饱满", "口感", "body", "mouthfeel"), ("body", "fullness")),
    (("酒精感", "酒香", "酒精", "乙醇", "alcohol", "aroma"), ("alcohol",)),
    (("甜度", "甜味", "sweet"), ("sweet",)),
    (("苦味", "苦", "bitter"), ("bitter",)),
    (("酸度", "酸味", "sour"), ("sour", "acid")),
]


def _infer_target(question: str, sensory: list[str]) -> str | None:
    """Resolve an explicitly named sensory attribute without relying on the model."""
    q = str(question).lower()
    for hints, keys in TARGET_HINTS:
        if any(h in q for h in hints):
            # exact column name first, e.g. "Alcohol" before "Isoamyl alcohol"
            for key in keys:
                for col in sensory:
                    if str(col).lower() == key:
                        return col
            for col in sensory:
                if any(k in str(col).lower() for k in keys):
                    return col
    return None


def _infer_goal(question: str) -> str | None:
    """Deterministic fallback when a small model misses formulation intent."""
    q = str(question).lower()
    if not _has_formulation_intent(question):
        return None
    if any(h in q for h in ("酒精感", "酒香", "香气", "闻香", "aroma", "alcohol")):
        return "alcoholic_aroma"
    if any(h in q for h in ("基质", "适配", "matrix")) and not any(
            h in q for h in ("酒体", "饱满", "口感", "body", "mouthfeel")):
        return "matrix_adaptation"
    return "body_and_mouthfeel"


def default_plan(question: str, roles: dict[str, Any],
                 goal: str | None = None,
                 matrix: str = "non-alcoholic lager") -> dict[str, Any]:
    sensory = roles.get("sensory") or []
    target = roles.get("target") or (sensory[0] if sensory else None)
    steps = list(DEFAULT_STEPS)
    if goal:
        steps += [
            {"tool": "formulation_candidates", "params": {"top_n": 10}},
            {"tool": "formulation_designer", "params": {"goal": goal, "matrix": matrix}},
            {"tool": "formulation_review", "params": {}},
        ]
    return {"target": target, "goal": goal, "matrix": matrix,
            "steps": steps, "brief": "按标准管线完成分析并生成报告"}


class FlavorAgent:
    """One-sentence analysis agent backed by a local Ollama model."""

    def __init__(self, config: dict[str, Any], df: pd.DataFrame,
                 model: str | None = None, data_path: str = ""):
        llm_cfg = config.get("llm", {})
        ocfg = llm_cfg.get("ollama", {})
        self.model = model or ocfg.get("model", "qwen2.5:7b")
        self.base_url = ocfg.get("base_url", "http://127.0.0.1:11434")
        self.client = make_client(self.model, self.base_url)
        self.config = config
        self.df = df
        self.data_path = data_path
        self.analysis_cfg = config.get("analysis", {})

    # -- planning ----------------------------------------------------------
    def make_plan(self, question: str, roles: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        sensory = [str(c) for c in roles.get("sensory", [])]
        chem = [str(c) for c in roles.get("chemical", [])]
        user = (
            f"用户问题：{question}\n"
            f"数据：{len(self.df)} 行；感官候选列：{sensory}；"
            f"化学候选列共 {len(chem)} 个。\n"
            "请输出计划 JSON：")
        raw = self.client.chat(PLAN_SYSTEM, user, json_mode=True, temperature=0.05)
        usage = dict(self.client.last_usage)
        obj = extract_json(raw)
        plan = default_plan(question, roles)
        raw_target = obj.get("target") if obj else None
        raw_goal = obj.get("goal") if obj else None
        meta = {"ok": bool(obj), "raw": raw[:600], "usage": usage,
                "raw_target": str(raw_target or ""),
                "raw_goal": str(raw_goal or "")}
        if not obj:
            meta["reason"] = "JSON parse failed"
            obj = {}

        # target: explicit wording in the question wins, then the model's pick
        inferred = _infer_target(question, sensory)
        target = obj.get("target")
        if inferred:
            plan["target"] = inferred
        elif target in sensory or target in self.df.columns:
            plan["target"] = target

        # goal: no formulation wording means no formulation, full stop.
        # This prevents a small model from copying the formulation example.
        goal = obj.get("goal")
        if not _has_formulation_intent(question):
            goal = None
        elif goal not in {"body_and_mouthfeel", "alcoholic_aroma", "matrix_adaptation"}:
            goal = _infer_goal(question)
        if goal:
            plan["goal"] = goal
        matrix = obj.get("matrix")
        if isinstance(matrix, str) and matrix.strip():
            plan["matrix"] = matrix.strip()
        plan["brief"] = str(obj.get("brief", ""))[:300]

        # validate steps: keep only whitelisted tools with sane numeric params
        steps, seen = [], set()
        for item in obj.get("steps", []) if isinstance(obj.get("steps"), list) else []:
            if not isinstance(item, dict):
                continue
            name = item.get("tool")
            if name not in SUPPORTED or name in seen:
                continue
            params = item.get("params") or {}
            if not isinstance(params, dict):
                params = {}
            clean = {}
            for k, v in params.items():
                if isinstance(v, bool):
                    continue
                # allow a homogeneous list of column names (e.g. x_cols)
                if isinstance(v, list) and v and all(isinstance(z, str) for z in v):
                    clean[k] = v
                    continue
                if not isinstance(v, (int, float, str)):
                    continue
                if k in {"goal", "matrix"} and not isinstance(v, str):
                    continue
                clean[k] = v
            steps.append({"tool": name, "params": clean})
            seen.add(name)
        if steps:
            plan["steps"] = steps
        if not any(s["tool"] in {"multi_model_cv", "nested_cv"} for s in plan["steps"]):
            plan["steps"].insert(0, {"tool": "multi_model_cv", "params": {"cv_folds": 5}})
        formulation_tools = {"formulation_candidates", "formulation_designer",
                             "formulation_review"}
        if plan.get("goal"):
            have = {s["tool"] for s in plan["steps"]}
            for tool, params in (
                    ("formulation_candidates", {"top_n": 10}),
                    ("formulation_designer",
                     {"goal": plan["goal"], "matrix": plan["matrix"]}),
                    ("formulation_review", {})):
                if tool not in have:
                    plan["steps"].append({"tool": tool, "params": params})
        else:
            plan["steps"] = [s for s in plan["steps"]
                             if s["tool"] not in formulation_tools]
        return plan, meta

    # -- execution ---------------------------------------------------------
    def execute(self, plan: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        df = self.df
        target = plan["target"]
        roles = discover_roles(df, target=target)
        X = df[roles["chemical"]].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(df[target], errors="coerce")
        trace: list[dict[str, Any]] = []
        selected = {s["tool"]: s.get("params", {}) for s in plan.get("steps", [])}

        def run_step(name: str, fn):
            try:
                out = fn()
                trace.append({"tool": name, "status": "ok",
                              "summary": _short(out)})
                return out
            except Exception as exc:  # never abort the whole report
                trace.append({"tool": name, "status": "error",
                              "summary": f"{type(exc).__name__}: {exc}"})
                return None

        top_k = int(_num(selected.get("mutual_info_screen", {}).get("top_k"), 15))
        feats = None
        if "mutual_info_screen" in selected:
            feats = run_step("mutual_info_screen",
                             lambda: M.mutual_info_screen(X, y, top_k))
        if feats is None and "l1_screen" in selected:
            feats = run_step("l1_screen", lambda: M.l1_screen(X, y))
        if not feats:
            feats = M.mutual_info_screen(X, y, top_k)
        Xs = X[feats]

        folds = int(_num(selected.get("multi_model_cv", {}).get("cv_folds"), 5))
        cv = None
        if "multi_model_cv" in selected:
            cv = run_step("multi_model_cv", lambda: M.multi_model_cv(Xs, y, folds))
        if cv is None or not hasattr(cv, "iloc") or len(cv) == 0:
            cv = M.multi_model_cv(Xs, y, folds)
        best = cv.iloc[0]["model"] if pd.notna(cv.iloc[0].get("r2")) else "GBR"
        best_r2 = float(cv.iloc[0].get("r2") or 0.0)

        importance, kind = None, "置换重要性"
        top_n = int(_num(selected.get("shap_ranking", {}).get("top_n"), 10))
        if "shap_ranking" in selected:
            r = run_step("shap_ranking", lambda: M.shap_ranking(Xs, y, best, top_n))
            if isinstance(r, list) and r:
                importance, kind = r, "SHAP"
        if importance is None and "impurity_ranking" in selected:
            r = run_step("impurity_ranking",
                         lambda: M.impurity_ranking(Xs, y, best, top_n))
            if isinstance(r, list) and r:
                importance, kind = r, "不纯度重要性"
        if importance is None:
            r = M.shap_ranking(Xs, y, best, top_n)
            if isinstance(r, list) and r:
                importance, kind = r, "SHAP"
            else:
                importance = M.impurity_ranking(Xs, y, best, top_n)
                if isinstance(importance, list) and importance:
                    kind = "不纯度重要性"
                else:
                    from sklearn.inspection import permutation_importance as _pi
                    mask = y.notna() & Xs.notna().all(axis=1)
                    model, Xc, yc = M._fit_best(Xs, y, best)
                    pi = _pi(model, Xc, yc, n_repeats=10, random_state=42, scoring="r2")
                    order = pi.importances_mean.argsort()[::-1][:top_n]
                    importance = [{"feature": Xc.columns[i],
                                   "importance_mean": float(pi.importances_mean[i])}
                                  for i in order]
                    kind = "置换重要性"

        diag = None
        id_col = next((c for c in roles.get("meta", [])
                       if str(c).lower() in ("sample", "id", "code")), None)
        if "reference_ceiling_diagnostic" in selected:
            diag = run_step("reference_ceiling_diagnostic",
                            lambda: M.reference_ceiling_diagnostic(
                                df, target, best_r2, id_col))
        if not isinstance(diag, dict):
            diag = M.reference_ceiling_diagnostic(df, target, best_r2, id_col)

        extra: dict[str, Any] = {}
        if "nested_cv" in selected:
            p = selected["nested_cv"]
            extra["nested_cv"] = run_step(
                "nested_cv",
                lambda: M.nested_cv(Xs, y, best,
                                    int(_num(p.get("outer_folds"), 5)),
                                    int(_num(p.get("inner_folds"), 3))))
        if "binomial_test" in selected:
            p = selected["binomial_test"]
            extra["binomial_test"] = run_step(
                "binomial_test",
                lambda: M.binomial_test(int(_num(p.get("n_correct"), 0)),
                                        int(_num(p.get("n_total"), 0)),
                                        float(_num(p.get("p0"), 0.5))))

        # Reference-study benchmark tools. Group column and value columns are
        # supplied by the plan; all numbers come from the deterministic library.
        if "group_comparison" in selected:
            p = selected["group_comparison"]
            vcol = str(p.get("value_col") or target)
            gcol = str(p.get("group_col") or "low_non_alcohol")
            extra["group_comparison"] = run_step(
                "group_comparison",
                lambda: M.group_comparison(
                    df, vcol, gcol,
                    str(p.get("group_a") or "BEER"),
                    str(p.get("group_b") or "NABLAB"),
                    int(_num(p.get("boot"), 2000))))
        if "linear_association" in selected:
            p = selected["linear_association"]
            ycol = str(p.get("y_col") or target)
            xcols = p.get("x_cols") or [target]
            if isinstance(xcols, str):
                xcols = [xcols]
            extra["linear_association"] = run_step(
                "linear_association",
                lambda: M.linear_association(df, ycol, [str(c) for c in xcols]))
        if "mutual_information_matrix" in selected:
            p = selected["mutual_information_matrix"]
            chem = p.get("chem_cols") or feats or []
            sens = p.get("sensory_cols") or roles.get("sensory", [])[:8]
            if isinstance(chem, str):
                chem = [chem]
            if isinstance(sens, str):
                sens = [sens]
            extra["mutual_information_matrix"] = run_step(
                "mutual_information_matrix",
                lambda: M.mutual_information_matrix(
                    df, [str(c) for c in chem], [str(s) for s in sens],
                    int(_num(p.get("perm"), 0))))

        result: dict[str, Any] = {
            "data": {"path": self.data_path, "n_rows": len(df),
                     "n_columns": len(df.columns),
                     "n_chemical_candidates": len(roles["chemical"]),
                     "n_sensory_candidates": len(roles["sensory"])},
            "question": plan.get("question", ""),
            "target": target,
            "features_used": feats,
            "cv_table": cv.to_dict("records") if hasattr(cv, "to_dict") else [],
            "best_model": best,
            "permutation_importance": importance,
            "importance_kind": kind,
            "shap_importance": importance if kind == "SHAP" else None,
            "diagnostic": diag,
            "has_shap": M.HAS_SHAP,
            "has_xgb": M.HAS_XGB,
            "extra": extra,
        }
        return result, trace

    # -- reporting ---------------------------------------------------------
    def write(self, question: str, plan: dict[str, Any],
              result: dict[str, Any], trace: list[dict[str, Any]]) -> str:
        md = render_markdown(result, None)
        selected = {s["tool"] for s in plan.get("steps", [])}

        top_r2 = result["cv_table"][0].get("r2") if result["cv_table"] else None
        try:
            r2_text = f"{float(top_r2):.3f}"
        except (TypeError, ValueError):
            r2_text = "N/A"
        facts = (
            f"用户问题：{question}\n"
            f"分析目标：{result['target']}\n"
            f"最佳模型与交叉验证 R²：{result['best_model']} / {r2_text}\n"
            f"参考质量诊断：{result['diagnostic'].get('verdict', '')}\n"
            "注意：以上是全部已知事实，不含任何配方或添加物建议；只复述，不扩展。")
        summary = None
        try:
            summary = self.client.chat(SUMMARY_SYSTEM, facts, json_mode=False,
                                       temperature=0.2)
        except Exception:
            summary = None
        if summary and any(w in summary for w in BAD_SUMMARY_WORDS):
            summary = None  # deterministic guard: no fabricated advice
        if summary:
            md = md.replace("\n\n", "\n\n> **执行摘要：** " + summary.strip() + "\n\n", 1)

        if {"formulation_candidates", "formulation_designer"} <= selected:
            try:
                rank = result.get("shap_importance") or result.get("permutation_importance") or []
                cand = F.formulation_candidates(rank, top_n=10)
                trace.append({"tool": "formulation_candidates", "status": "ok",
                              "summary": _short(cand)})
                design = F.formulation_designer(plan.get("goal") or "alcoholic_aroma",
                                                plan.get("matrix") or "non-alcoholic lager")
                trace.append({"tool": "formulation_designer", "status": "ok",
                              "summary": _short(design)})
                md += "\n" + F.render_formulation_section(result, cand, design)
                if "formulation_review" in selected:
                    review = F.formulation_review(
                        design, plan.get("matrix") or "non-alcoholic lager")
                    trace.append({"tool": "formulation_review", "status": "ok",
                                  "summary": _short(review)})
                    md += f"\n### 评审意见（配方核查）\n\n- 结论：**{review['verdict']}**\n"
                    for fl in review.get("flags", []):
                        md += f"- [{fl['level']}] {fl['rule']}：{fl['message']}\n"
            except Exception as exc:
                md += f"\n> 配方章节生成失败：{type(exc).__name__}: {exc}\n"

        if result.get("extra", {}).get("binomial_test"):
            bt = result["extra"]["binomial_test"]
            if isinstance(bt, dict):
                md += ("\n### 补充统计检验\n\n"
                       f"- 二项检验 p 值：{bt.get('p_value')} "
                       f"（{bt.get('n_correct')}/{bt.get('n_total')}）\n")
        md += (f"\n---\n\n_本次运行：模型 `{self.model}`；"
               f"工具执行 {len([t for t in trace if t['status'] == 'ok'])} 项成功、"
               f"{len([t for t in trace if t['status'] == 'error'])} 项失败。_ \n")
        return md

    # -- entry point -------------------------------------------------------
    def run(self, question: str) -> dict[str, Any]:
        t0 = time.time()
        roles = discover_roles(self.df)
        plan, plan_meta = self.make_plan(question, roles)
        plan["question"] = question
        result, trace = self.execute(plan)
        md = self.write(question, plan, result, trace)
        return {
            "model": self.model,
            "question": question,
            "plan": plan,
            "plan_meta": plan_meta,
            "result": result,
            "trace": trace,
            "report": md,
            "elapsed_sec": round(time.time() - t0, 2),
        }


def _num(v, default: float) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _short(obj: Any, limit: int = 180) -> str:
    try:
        if hasattr(obj, "to_dict"):
            s = json.dumps(obj.to_dict("records")[:2], ensure_ascii=False, default=str)
        elif isinstance(obj, (list, dict)):
            s = json.dumps(obj, ensure_ascii=False, default=str)
        else:
            s = str(obj)
    except Exception:
        s = str(obj)
    return s[:limit]
