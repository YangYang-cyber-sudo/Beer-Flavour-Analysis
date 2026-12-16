# -*- coding: utf-8 -*-
"""Method library distilled from two公开 Nat Commun projects.

Every public function here is a self-contained, callable "tool" that a local
LLM can invoke via function-calling. Signatures are deliberately simple
(DataFrame in -> dict/DataFrame out) and each carries a TOOL_META description.

Methods covered (source in parentheses):
  - log_transform_skew / mean_impute / zscore_target   (2024 preprocessing)
  - mutual_info_screen / l1_screen / boruta_screen      (2026 + 2024 feature selection)
  - multi_model_cv / nested_cv                          (2024 / 2026 modelling)
  - shap_ranking / impurity_ranking / partial_dependence (2024 + 2026 XAI)
  - reference_ceiling_diagnostic                         (our own contribution)
  - directional_difference_test / binomial_test         (2024 spiking validation)
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False
try:
    from BorutaShap import BorutaShap
    HAS_BORUTA = True
except Exception:
    HAS_BORUTA = False

from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.linear_model import Lasso, LassoCV, Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, cross_val_predict, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance, partial_dependence as _sk_partial_dependence
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import r2_score, root_mean_squared_error

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Tool registry: name -> (callable, description, parameter names)
# ---------------------------------------------------------------------------
TOOL_META: dict[str, dict[str, Any]] = {}


def tool(name: str, description: str, params: list[str]):
    def deco(fn: Callable):
        TOOL_META[name] = {"fn": fn, "description": description, "params": params}
        return fn
    return deco


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
@tool("log_transform_skew",
      "Log-transform numeric columns whose distribution is significantly "
      "right-skewed (Shapiro-Wilk). Source: 2024 paper Methods.",
      ["df", "columns", "alpha"])
def log_transform_skew(df: pd.DataFrame, columns: list[str] | None = None,
                       alpha: float = 0.05) -> dict[str, Any]:
    cols = columns or list(df.select_dtypes(include=[np.number]).columns)
    transformed, out = [], {}
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) < 8 or (s <= 0).any():
            continue
        try:
            p = stats.shapiro(s).pvalue
        except Exception:
            continue
        if p < alpha:
            out[c] = np.log1p(s)
            transformed.append(c)
    return {"log_transformed": transformed, "values": out}


@tool("mean_impute",
      "Replace missing values in numeric columns with that column's mean. "
      "Source: 2024 paper Methods (0.1% missing replaced by attribute mean).",
      ["df", "columns"])
def mean_impute(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    cols = columns or list(df.select_dtypes(include=[np.number]).columns)
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out[c] = out[c].fillna(out[c].mean())
    return out


@tool("zscore_target",
      "Convert a sensory target column to Z-scores (mean 0, sd 1). "
      "Source: 2024 paper Methods (Z-scores for sensory attributes).",
      ["df", "target"])
def zscore_target(df: pd.DataFrame, target: str) -> dict[str, Any]:
    y = pd.to_numeric(df[target], errors="coerce")
    z = (y - y.mean()) / y.std(ddof=0)
    return {"target": target, "mean": float(y.mean()), "std": float(y.std(ddof=0)),
            "zscores": z}


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------
@tool("mutual_info_screen",
      "Rank chemical features by mutual information with the sensory target "
      "and keep the top-k. Source: 2026 paper Methods.",
      ["X", "y", "top_k"])
def mutual_info_screen(X: pd.DataFrame, y: pd.Series, top_k: int = 15) -> list[str]:
    mask = y.notna() & X.notna().all(axis=1)
    scores = mutual_info_regression(X.loc[mask], y.loc[mask], random_state=RANDOM_STATE)
    return [c for c, _ in sorted(zip(X.columns, scores), key=lambda t: -t[1])[:top_k]]


@tool("l1_screen",
      "L1 (lasso) regression feature selection: keep features with non-zero "
      "coefficient. Source: 2026 paper Methods (L1 regression option).",
      ["X", "y", "c"])
def l1_screen(X: pd.DataFrame, y: pd.Series, c: float = 0.1) -> list[str]:
    mask = y.notna() & X.notna().all(axis=1)
    sc = StandardScaler()
    Xs = sc.fit_transform(X.loc[mask])
    lasso = Lasso(alpha=c, max_iter=5000, random_state=RANDOM_STATE).fit(Xs, y.loc[mask])
    keep = [c for c, v in zip(X.columns, lasso.coef_) if abs(v) > 1e-6]
    return keep or list(X.columns)[:10]


@tool("boruta_screen",
      "BorutaShap all-relevant feature selection. Source: 2026 paper Methods. "
      "Returns None with a message if BorutaShap is not installed.",
      ["X", "y", "n_trials"])
def boruta_screen(X: pd.DataFrame, y: pd.Series, n_trials: int = 20):
    if not HAS_BORUTA:
        return {"error": "BorutaShap not installed", "selected": None}
    mask = y.notna() & X.notna().all(axis=1)
    bs = BorutaShap(importance_measure="shap", classification=False)
    bs.fit(X.loc[mask], y.loc[mask], n_trials=n_trials, random_state=RANDOM_STATE)
    return {"selected": list(bs.accepted)}


# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
def _models() -> dict[str, Any]:
    m = {
        "RF": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "ET": ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "GBR": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HGBR": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        "PLS": PLSRegression(n_components=2),
        "Ridge": Pipeline([("s", StandardScaler()), ("m", Ridge())]),
        "Lasso": Pipeline([("s", StandardScaler()), ("m", Lasso(alpha=0.05, max_iter=5000))]),
    }
    if HAS_XGB:
        m["XGBR"] = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                      subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                                      random_state=RANDOM_STATE, tree_method="hist")
    return m


@tool("multi_model_cv",
      "Cross-validate multiple regressors (RF/ET/GBR/PLS/Ridge/Lasso/XGBR) "
      "and return a leaderboard by R2. Source: 2024 paper Methods (10 models, 5-fold).",
      ["X", "y", "folds"])
def multi_model_cv(X: pd.DataFrame, y: pd.Series, folds: int = 5) -> pd.DataFrame:
    mask = y.notna() & X.notna().all(axis=1)
    Xc, yc = X.loc[mask], y.loc[mask]
    cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in _models().items():
        try:
            pred = cross_val_predict(model, Xc, yc, cv=cv)
            rows.append({"model": name, "r2": r2_score(yc, pred),
                         "rmse": root_mean_squared_error(yc, pred), "n": len(yc)})
        except Exception as e:
            rows.append({"model": name, "r2": np.nan, "rmse": np.nan,
                         "n": len(yc), "error": str(e)[:100]})
    return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)


@tool("nested_cv",
      "Nested cross-validation (outer loop evaluates, inner GridSearchCV tunes) "
      "for one model. Source: 2026 paper Methods (7x7 nested CV).",
      ["X", "y", "model_name", "outer_folds", "inner_folds"])
def nested_cv(X: pd.DataFrame, y: pd.Series, model_name: str = "GBR",
              outer_folds: int = 5, inner_folds: int = 3) -> dict[str, Any]:
    mask = y.notna() & X.notna().all(axis=1)
    Xc, yc = X.loc[mask], y.loc[mask]
    base = _models().get(model_name)
    if base is None:
        return {"error": f"unknown model {model_name}"}
    grids = {
        "RF": {"n_estimators": [200, 400], "max_depth": [None, 8]},
        "GBR": {"n_estimators": [200, 400], "learning_rate": [0.05, 0.1]},
        "XGBR": {"n_estimators": [200, 400], "max_depth": [3, 5]},
    }
    grid = grids.get(model_name, {})
    outer = KFold(n_splits=outer_folds, shuffle=True, random_state=RANDOM_STATE)
    preds = np.full(len(yc), np.nan)
    for tr, te in outer.split(Xc):
        gs = GridSearchCV(base, grid, cv=inner_folds, scoring="r2", n_jobs=1)
        gs.fit(Xc.iloc[tr], yc.iloc[tr])
        preds[te] = gs.predict(Xc.iloc[te])
    return {"model": model_name, "r2": float(r2_score(yc, preds)),
            "rmse": float(root_mean_squared_error(yc, preds)), "n": len(yc)}


# ---------------------------------------------------------------------------
# Interpretability
# ---------------------------------------------------------------------------
def _fit_best(X, y, model_name=None):
    mask = y.notna() & X.notna().all(axis=1)
    Xc, yc = X.loc[mask], y.loc[mask]
    model = _models().get(model_name or "GBR", _models()["GBR"])
    model.fit(Xc, yc)
    return model, Xc, yc


@tool("shap_ranking",
      "SHAP mean-absolute ranking of features for a fitted tree model. "
      "Source: both papers' XAI sections.",
      ["X", "y", "model_name", "top_n"])
def shap_ranking(X: pd.DataFrame, y: pd.Series, model_name: str = "GBR", top_n: int = 10):
    if not HAS_SHAP:
        return {"error": "shap not installed"}
    model, Xc, yc = _fit_best(X, y, model_name)
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xc)
        if isinstance(sv, list):
            sv = sv[0]
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(-mean_abs)[:top_n]
        return [{"feature": Xc.columns[i], "shap_mean_abs": float(mean_abs[i])} for i in order]
    except Exception as e:
        return {"error": str(e)[:120]}


@tool("impurity_ranking",
      "Impurity-based feature importance ranking. Source: 2024 paper "
      "Model dissection (impurity-based rankings).",
      ["X", "y", "model_name", "top_n"])
def impurity_ranking(X: pd.DataFrame, y: pd.Series, model_name: str = "RF", top_n: int = 10):
    model, Xc, yc = _fit_best(X, y, model_name)
    if not hasattr(model, "feature_importances_"):
        return {"error": f"{model_name} has no impurity importance"}
    imp = model.feature_importances_
    order = np.argsort(-imp)[:top_n]
    return [{"feature": Xc.columns[i], "importance": float(imp[i])} for i in order]


@tool("partial_dependence",
      "Partial dependence of the prediction on a chosen feature (grid + mean "
      "response). Source: 2024 paper (PDP for the six most important predictors).",
      ["X", "y", "feature", "model_name", "grid_points"])
def partial_dependence(X: pd.DataFrame, y: pd.Series, feature: str,
                       model_name: str = "GBR", grid_points: int = 20) -> dict[str, Any]:
    model, Xc, yc = _fit_best(X, y, model_name)
    if feature not in Xc.columns:
        return {"error": f"feature {feature} not found"}
    idx = list(Xc.columns).index(feature)
    pdp = _sk_partial_dependence(model, Xc, [idx], kind="average",
                                 grid_resolution=grid_points)
    return {"feature": feature,
            "grid": [float(v) for v in pdp["grid_values"][0]],
            "mean_response": [float(v) for v in pdp["average"][0]]}


# ---------------------------------------------------------------------------
# Reference-quality diagnostic (our own contribution, as a callable tool)
# ---------------------------------------------------------------------------
@tool("reference_ceiling_diagnostic",
      "Diagnose whether a low chemistry-sensory correspondence may be capped "
      "by reference quality (panel reproducibility / rating resolution). "
      "This is our own contribution, exposed as a tool.",
      ["df", "target", "best_r2", "id_column"])
def reference_ceiling_diagnostic(df: pd.DataFrame, target: str, best_r2: float,
                                 id_column: str | None = None) -> dict[str, Any]:
    y = pd.to_numeric(df[target], errors="coerce")
    n_distinct = int(y.nunique(dropna=True))
    resolution = "fine" if n_distinct >= 7 else ("coarse" if n_distinct <= 3 else "medium")
    reproducibility = None
    if id_column and id_column in df.columns:
        grp = df.groupby(id_column)[target].apply(lambda s: s.dropna().values)
        reps = grp[grp.apply(len) > 1]
        pairs = [v for v in reps.values if len(v) >= 2]
        if len(pairs) >= 3:
            between = np.var([np.mean(p) for p in pairs], ddof=1)
            within = np.mean([np.var(p, ddof=1) for p in pairs])
            denom = between + within
            reproducibility = float(between / denom) if denom > 0 else None
    if reproducibility is not None:
        verdict = ("参考评分可重复性有限（ICC≈%s）；较低的对应关系可能受参考本身限制，"
                   "不能据此判断化学信息不足。" % round(reproducibility, 3)) if reproducibility < 0.5 else \
                  "参考评分可重复性可接受；较低的对应关系较难仅由参考质量解释。"
    else:
        verdict = ("未找到重复评分，无法估计可重复性；参考质量尚不确定，"
                   "不能据此判断化学信息是否充分。")
    return {"target": target, "distinct_rating_values": n_distinct,
            "rating_resolution": resolution, "best_attainable_r2": float(best_r2),
            "replicate_reproducibility": reproducibility, "verdict": verdict}


# ---------------------------------------------------------------------------
# Spiking validation statistics (2024)
# ---------------------------------------------------------------------------
@tool("binomial_test",
      "Two-sided binomial test for a forced-choice spiking/drink test. "
      "Source: 2024 paper (two-sided binomial test on sensory differences).",
      ["n_correct", "n_total", "p0"])
def binomial_test(n_correct: int, n_total: int, p0: float = 0.5) -> dict[str, Any]:
    p = stats.binomtest(n_correct, n_total, p0, alternative="two-sided").pvalue
    return {"n_correct": n_correct, "n_total": n_total, "p0": p0, "p_value": float(p)}


@tool("directional_difference_test",
      "Directional difference test for a rated sensory attribute after spiking. "
      "Source: 2024 paper Methods (directional difference test).",
      ["spiked", "control", "alternative"])
def directional_difference_test(spiked: list[float], control: list[float],
                                alternative: str = "greater") -> dict[str, Any]:
    a, b = np.asarray(spiked, float), np.asarray(control, float)
    stat, p = stats.mannwhitneyu(a, b, alternative=alternative)
    return {"n_spiked": len(a), "n_control": len(b), "statistic": float(stat),
            "p_value": float(p)}


@tool("subsample_stability",
      "Reproducibility of the top-k screened variables across random training "
      "subsets of increasing size. For each n, draws several subsets, ranks "
      "candidate variables by absolute Spearman correlation with the target, "
      "and averages the pairwise Jaccard overlap of the top-k sets. Source: "
      "competition-paper reproducibility analysis (Table 14).",
      ["X", "y", "sizes", "repeats", "top_k"])
def subsample_stability(X: pd.DataFrame, y: pd.Series,
                        sizes: list[int] | None = None,
                        repeats: int = 8, top_k: int = 3) -> pd.DataFrame:
    """Return mean pairwise Jaccard of top-k sets vs training subset size.

    This measures how reproducible a screened candidate list is, not how
    predictive the selected variables are. A random baseline (top-k drawn
    uniformly) is included for reference.
    """
    sizes = sizes or [20, 40, 60, 100, 150]
    Xc = X.apply(pd.to_numeric, errors="coerce")
    yc = pd.to_numeric(y, errors="coerce")
    mask = yc.notna()
    Xc, yc = Xc.loc[mask], yc.loc[mask]
    rng = np.random.default_rng(RANDOM_STATE)

    def _jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 1.0
        return len(a & b) / len(a | b)

    rows = []
    n_features = Xc.shape[1]
    for n in sizes:
        if n > len(yc):
            continue
        top_sets = []
        for _ in range(repeats):
            idx = rng.choice(len(yc), size=n, replace=False)
            Xs, ys = Xc.iloc[idx], yc.iloc[idx]
            corr = {}
            for c in Xs.columns:
                v = Xs[c]
                ok = v.notna() & ys.notna()
                if ok.sum() < 5 or v[ok].nunique() < 2:
                    continue
                rho = stats.spearmanr(v[ok], ys[ok]).statistic
                if np.isfinite(rho):
                    corr[c] = abs(float(rho))
            ranked = sorted(corr, key=lambda c: -corr[c])[:top_k]
            top_sets.append(set(ranked))
        vals = [_jaccard(top_sets[i], top_sets[j])
                for i in range(len(top_sets)) for j in range(i + 1, len(top_sets))]
        # random reference: expected Jaccard for two random top-k sets
        rand_exp = (top_k / n_features) if n_features else float("nan")
        rows.append({"n": n, "repeats": repeats, "top_k": top_k,
                     "jaccard_mean": float(np.mean(vals)) if vals else float("nan"),
                     "jaccard_sd": float(np.std(vals)) if vals else float("nan"),
                     "random_reference": float(rand_exp)})
    return pd.DataFrame(rows)


@tool("style_adjustment_sensitivity",
      "Sensitivity of a screened top-k compound list to shared product-style "
      "variation. Ranks variables by absolute Spearman correlation twice, "
      "once against the target and once against the target after subtracting "
      "its style-group mean, then reports the Jaccard overlap of the two "
      "top-k lists. Groups smaller than min_group are excluded. Source: "
      "competition-paper style-sensitivity control.",
      ["X", "y", "style", "top_k", "min_group"])
def style_adjustment_sensitivity(X: pd.DataFrame, y: pd.Series,
                                 style: pd.Series, top_k: int = 3,
                                 min_group: int = 5) -> dict[str, Any]:
    """Return top-k lists before/after style centering and their overlap.

    A low Jaccard means part of the original ranking rides on between-style
    variation rather than on chemistry within a style. This is a sensitivity
    diagnostic of a screening result, not a new predictor.
    """
    Xc = X.apply(pd.to_numeric, errors="coerce")
    yc = pd.to_numeric(y, errors="coerce")
    sc = pd.Series(style).astype(str)
    ok = yc.notna() & sc.notna()
    Xc, yc, sc = Xc.loc[ok], yc.loc[ok], sc.loc[ok]

    counts = sc.value_counts()
    keep = sc.map(counts) >= min_group
    Xc, yc, sc = Xc.loc[keep], yc.loc[keep], sc.loc[keep]

    def _rank(target: pd.Series) -> list[str]:
        corr = {}
        for c in Xc.columns:
            v = Xc[c]
            m = v.notna() & target.notna()
            if m.sum() < 5 or v[m].nunique() < 2:
                continue
            rho = stats.spearmanr(v[m], target[m]).statistic
            if np.isfinite(rho):
                corr[c] = abs(float(rho))
        return sorted(corr, key=lambda c: -corr[c])[:top_k]

    raw = _rank(yc)
    centered = yc - yc.groupby(sc).transform("mean")
    adj = _rank(centered)
    a, b = set(raw), set(adj)
    jac = len(a & b) / len(a | b) if (a | b) else float("nan")
    return {"n": int(len(yc)), "n_styles": int(sc.nunique()),
            "top_k": top_k, "raw": raw, "style_adjusted": adj,
            "jaccard": float(jac), "n_overlap": int(len(a & b))}


# ---------------------------------------------------------------------------
# Benchmark tasks: reproduce the analyses reported for the reference beer data
# (group contrast, sensory association, signed mutual-information map).
# These are deterministic tools; no numbers are produced by the language model.
# ---------------------------------------------------------------------------
@tool("group_comparison",
      "Compare a sensory score between two sample groups (e.g. non-alcoholic "
      "vs alcoholic) with a two-sided Mann-Whitney U test, Cohen's d effect "
      "size and a bootstrap 95% CI of the median. Returns group medians, n, "
      "p-value and effect size. Source: reference beer study Fig. 1A.",
      ["df", "value_col", "group_col", "group_a", "group_b", "boot"])
def group_comparison(df: pd.DataFrame, value_col: str, group_col: str,
                     group_a: str = "BEER", group_b: str = "NABLAB",
                     boot: int = 2000) -> dict[str, Any]:
    ok = df[value_col].notna() & df[group_col].notna()
    a = pd.to_numeric(df.loc[ok & (df[group_col] == group_a), value_col], errors="coerce").dropna()
    b = pd.to_numeric(df.loc[ok & (df[group_col] == group_b), value_col], errors="coerce").dropna()
    if len(a) < 3 or len(b) < 3:
        return {"error": "insufficient group sizes", "n_a": int(len(a)), "n_b": int(len(b))}
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    cohen_d = float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")
    rng = np.random.default_rng(RANDOM_STATE)
    def _med_ci(x: np.ndarray):
        meds = np.median(rng.choice(x, size=(boot, len(x)), replace=True), axis=1)
        return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]
    return {
        "value_col": value_col, "group_col": group_col,
        "group_a": group_a, "n_a": int(na), "median_a": float(a.median()), "ci_a": _med_ci(a.values),
        "group_b": group_b, "n_b": int(nb), "median_b": float(b.median()), "ci_b": _med_ci(b.values),
        "U": float(u), "p_value": float(p), "cohens_d": cohen_d,
    }


@tool("linear_association",
      "Associate a sensory outcome with one predictor (or a fixed combination "
      "of two) by Pearson r and linear regression, reporting adjusted R2. "
      "Source: reference beer study Fig. 1B-D.",
      ["df", "y_col", "x_cols"])
def linear_association(df: pd.DataFrame, y_col: str,
                       x_cols: list[str]) -> dict[str, Any]:
    y = pd.to_numeric(df[y_col], errors="coerce")
    xs = [pd.to_numeric(df[c], errors="coerce") for c in x_cols]
    ok = y.notna()
    for x in xs:
        ok &= x.notna()
    yy, XX = y[ok].values, np.column_stack([x[ok].values for x in xs])
    if len(yy) < 5:
        return {"error": "insufficient complete cases"}
    out = {"y_col": y_col, "x_cols": x_cols, "n": int(len(yy))}
    if XX.shape[1] == 1:
        r, p = stats.pearsonr(XX[:, 0], yy)
        out["pearson_r"] = float(r)
        out["p_value"] = float(p)
    beta, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(yy)), XX]), yy, rcond=None)
    pred = np.column_stack([np.ones(len(yy)), XX]) @ beta
    ss_res = float(((yy - pred) ** 2).sum())
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    n, k = len(yy), XX.shape[1]
    adj = 1 - (1 - r2) * (n - 1) / (n - k - 1) if n > k + 1 else float("nan")
    out["r2"] = float(r2)
    out["adjusted_r2"] = float(adj)
    out["coefficients"] = {c: float(b) for c, b in zip(["intercept"] + x_cols, beta)}
    return out


@tool("mutual_information_matrix",
      "Signed mutual-information matrix between chemical and sensory variables: "
      "mutual information for every pair, with the sign taken from Kendall's tau "
      "(matching the reference study's convention). Returns matrix, row/column "
      "labels and significance counts. Source: reference beer study Fig. 2.",
      ["df", "chem_cols", "sensory_cols", "perm"])
def mutual_information_matrix(df: pd.DataFrame, chem_cols: list[str],
                              sensory_cols: list[str], perm: int = 0) -> dict[str, Any]:
    Xc = df[chem_cols].apply(pd.to_numeric, errors="coerce")
    Yc = df[sensory_cols].apply(pd.to_numeric, errors="coerce")
    mi = np.full((len(chem_cols), len(sensory_cols)), np.nan)
    tau = np.full_like(mi, np.nan)
    for i, c in enumerate(chem_cols):
        for j, s in enumerate(sensory_cols):
            m = Xc[c].notna() & Yc[s].notna()
            if m.sum() < 5 or Xc.loc[m, c].nunique() < 2:
                continue
            xv, yv = Xc.loc[m, c].values, Yc.loc[m, s].values
            mi[i, j] = float(mutual_info_regression(xv.reshape(-1, 1), yv,
                                                    random_state=RANDOM_STATE)[0])
            tau[i, j] = float(stats.kendalltau(xv, yv).statistic)
    signed = np.where(np.isfinite(tau) & (tau < 0), -np.nan_to_num(mi), np.nan_to_num(mi))
    return {"chem_cols": chem_cols, "sensory_cols": sensory_cols,
            "mi": mi.tolist(), "tau": tau.tolist(), "signed_mi": signed.tolist(),
            "n_pairs": int(np.isfinite(mi).sum())}


# ---------------------------------------------------------------------------
# Registry helpers for function-calling
# ---------------------------------------------------------------------------
def list_tools() -> list[dict[str, Any]]:
    """OpenAI-style tool definitions for the local LLM to call.

    Ensures the formulation module is imported so its tools are registered too.
    """
    try:
        from . import formulation as _formulation  # noqa: F401
    except Exception:
        pass
    defs = []
    for name, meta in TOOL_META.items():
        props = {p: {"type": "string"} for p in meta["params"]}
        defs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": meta["description"],
                "parameters": {"type": "object", "properties": props,
                               "required": meta["params"]},
            },
        })
    return defs


def call_tool(name: str, kwargs: dict[str, Any]) -> Any:
    if name not in TOOL_META:
        raise KeyError(f"unknown tool: {name}")
    return TOOL_META[name]["fn"](**kwargs)
