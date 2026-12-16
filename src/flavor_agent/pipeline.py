# -*- coding: utf-8 -*-
"""Deterministic analysis pipeline for flavour-sensory datasets.

No LLM involved. Given a table of chemical measurements plus sensory scores,
it discovers column roles, screens features, cross-validates several models,
computes interpretability (permutation importance, optional SHAP), and runs a
reference-quality diagnostic (the "correspondence ceiling" contribution).

All functions are pure-ish: they take DataFrames and a config dict and return
plain dicts/DataFrames so results are reproducible and JSON-serialisable.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --- optional deps degrade gracefully -------------------------------------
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

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_regression, f_regression
from sklearn.metrics import r2_score, root_mean_squared_error

RANDOM_STATE = 42

SENSORY_HINTS = (
    "aroma", "taste", "flavour", "flavor", "appreciation", "sweet", "bitter",
    "sour", "acid", "fullness", "body", "astring", "carbonat", "foaming",
    "sting", "metallic", "sulfur", "sulphur", "diacetyl", "phenolic",
    "overall", "liking", "preference", "alcohol", "bitterness", "aftertaste",
    "mouthfeel", "texture", "intensity", "descriptor", "score", "rating",
)
META_HINTS = ("sample", "id", "code", "style", "group", "batch", "category",
              "type", "label", "low_non_alcohol", "index", "name")


# ---------------------------------------------------------------------------
# 1. Load & column-role discovery
# ---------------------------------------------------------------------------
def load_table(path: str) -> pd.DataFrame:
    """Read CSV/Excel with automatic encoding detection for CSV."""
    low = path.lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    last = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    for sep in (";", "\t"):
        try:
            return pd.read_csv(path, encoding="latin-1", sep=sep)
        except Exception:
            pass
    raise last or ValueError("Could not read table")


def discover_roles(df: pd.DataFrame,
                   target: str | None = None,
                   feature_hint: list[str] | None = None) -> dict[str, Any]:
    """Split columns into meta / candidate-sensory / candidate-chemical.

    Rule: numeric columns whose name matches sensory vocabulary are sensory
    candidates; other numeric columns are chemical candidates; non-numeric or
    id-like columns are metadata. The user can force a target by name.
    """
    cols = list(df.columns)
    numeric = set(df.select_dtypes(include=[np.number]).columns)
    meta, sensory, chemical = [], [], []
    for c in cols:
        lc = str(c).lower()
        if c not in numeric:
            meta.append(c)
            continue
        if any(h in lc for h in META_HINTS) and df[c].nunique() <= max(30, len(df) * 0.5):
            meta.append(c)
            continue
        if any(h in lc for h in SENSORY_HINTS):
            sensory.append(c)
        else:
            chemical.append(c)
    if target is not None:
        if target not in cols:
            raise ValueError(f"Target column not found: {target}")
        if target in chemical:
            chemical.remove(target)
        if target not in sensory:
            sensory.insert(0, target)
    if feature_hint:
        chemical = [c for c in chemical if c in set(feature_hint)] or chemical
    return {"meta": meta, "sensory": sensory, "chemical": chemical,
            "target": target or (sensory[0] if sensory else None)}


def resolve_target(df: pd.DataFrame, roles: dict, question: str) -> str:
    """Pick the sensory target from a natural-language question (offline)."""
    if roles.get("target") and roles["target"] in df.columns:
        return roles["target"]
    q = question.lower()
    best, best_score = None, 0.0
    for c in roles["sensory"]:
        lc = str(c).lower()
        toks = [t for t in lc.replace("-", " ").replace("_", " ").split() if len(t) > 2]
        score = sum(1 for t in toks if t in q)
        if score > best_score:
            best, best_score = c, score
    if best is None:
        raise ValueError("Could not infer target from question; pass --target explicitly. "
                         f"Candidates: {roles['sensory'][:20]}")
    return best


# ---------------------------------------------------------------------------
# 2. Feature screening
# ---------------------------------------------------------------------------
def screen_features(X: pd.DataFrame, y: pd.Series, top_k: int = 15,
                    method: str = "mutual_info") -> list[str]:
    """Rank features by mutual information (or F-test) and keep top_k."""
    Xc = X.dropna(axis=1, how="all").fillna(X.median(numeric_only=True))
    yc = pd.to_numeric(y, errors="coerce")
    mask = yc.notna()
    Xc, yc = Xc.loc[mask], yc.loc[mask]
    if Xc.shape[1] == 0 or len(yc) < 5:
        return list(X.columns)[:top_k]
    if method == "f_test":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores, _ = f_regression(Xc, yc)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
        scores = mutual_info_regression(Xc, yc, random_state=RANDOM_STATE)
    ranked = sorted(zip(Xc.columns, scores), key=lambda t: -t[1])
    return [c for c, _ in ranked[:top_k]]


# ---------------------------------------------------------------------------
# 3. Models & cross-validation
# ---------------------------------------------------------------------------
def build_models(config: dict) -> dict[str, Any]:
    models: dict[str, Any] = {
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "ElasticNet": Pipeline([("s", StandardScaler()),
                                ("m", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000,
                                                 random_state=RANDOM_STATE))]),
        "Ridge": Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=1.0))]),
    }
    if HAS_XGB:
        models["XGBoost"] = xgb.XGBRegressor(n_estimators=300, max_depth=4,
                                              learning_rate=0.05, subsample=0.8,
                                              colsample_bytree=0.8, n_jobs=-1,
                                              random_state=RANDOM_STATE,
                                              tree_method="hist")
    wanted = config.get("models")
    if wanted:
        models = {k: v for k, v in models.items() if k in set(wanted)}
    return models


def cross_validate(X: pd.DataFrame, y: pd.Series, config: dict) -> pd.DataFrame:
    """K-fold CV for each model; return R2/RMSE per fold and mean."""
    folds = int(config.get("cv_folds", 5))
    cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    mask = y.notna() & X.notna().all(axis=1)
    Xc, yc = X.loc[mask], y.loc[mask]
    rows = []
    for name, model in build_models(config).items():
        try:
            pred = cross_val_predict(model, Xc, yc, cv=cv, n_jobs=1)
            # PLS needs explicit n_components; handle below if added
            r2 = r2_score(yc, pred)
            rmse = root_mean_squared_error(yc, pred)
            rows.append({"model": name, "r2": r2, "rmse": rmse, "n": len(yc)})
        except Exception as e:
            rows.append({"model": name, "r2": np.nan, "rmse": np.nan,
                         "n": len(yc), "error": str(e)[:120]})
    return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)


def fit_best(X: pd.DataFrame, y: pd.Series, cv_table: pd.DataFrame,
             config: dict):
    """Refit the best model on all rows and return (name, estimator)."""
    mask = y.notna() & X.notna().all(axis=1)
    Xc, yc = X.loc[mask], y.loc[mask]
    ok = cv_table.dropna(subset=["r2"])
    name = ok.iloc[0]["model"] if len(ok) else "RandomForest"
    model = build_models(config)[name]
    model.fit(Xc, yc)
    return name, model, Xc, yc


# ---------------------------------------------------------------------------
# 4. Interpretability
# ---------------------------------------------------------------------------
def permutation_top(X: pd.DataFrame, y: pd.Series, model, top_n: int = 10) -> pd.DataFrame:
    r = permutation_importance(model, X, y, n_repeats=10,
                               random_state=RANDOM_STATE, n_jobs=1,
                               scoring="r2")
    out = pd.DataFrame({"feature": X.columns,
                        "importance_mean": r.importances_mean,
                        "importance_std": r.importances_std})
    return out.sort_values("importance_mean", ascending=False).head(top_n).reset_index(drop=True)


def shap_top(X: pd.DataFrame, y: pd.Series, model, top_n: int = 10):
    """SHAP mean |value| ranking; returns None if unavailable/incompatible."""
    if not HAS_SHAP:
        return None
    try:
        name = type(model).__name__
        if "Pipeline" in name or "PLS" in name:
            base = model.named_steps.get("m", model)
        else:
            base = model
        if not hasattr(base, "feature_importances_"):
            return None
        explainer = shap.TreeExplainer(base)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[0]
        mean_abs = np.abs(sv).mean(axis=0)
        out = pd.DataFrame({"feature": X.columns, "shap_mean_abs": mean_abs})
        return out.sort_values("shap_mean_abs", ascending=False).head(top_n).reset_index(drop=True)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 5. Reference-quality diagnostic (the contribution as a tool)
# ---------------------------------------------------------------------------
def reference_diagnostic(df: pd.DataFrame, roles: dict, target: str,
                         best_r2: float, config: dict) -> dict[str, Any]:
    """Diagnose whether low correspondence may be capped by reference quality.

    Two signals, reported honestly:
      (a) replicate-based reproducibility, if the data contain replicate
          rows (same meta/sample id measured more than once for this target);
      (b) rating resolution, inferred from the number of distinct target
          values (coarse semi-quantitative vs fine).
    When neither is informative, say so instead of guessing.
    """
    y = pd.to_numeric(df[target], errors="coerce")
    n_distinct = int(y.nunique(dropna=True))
    span = float(y.max() - y.min()) if n_distinct > 1 else 0.0
    resolution = "fine" if n_distinct >= 7 else ("coarse" if n_distinct <= 3 else "medium")

    reproducibility = None
    id_cols = [c for c in roles["meta"] if str(c).lower() in ("sample", "id", "code")]
    if id_cols:
        key = id_cols[0]
        grp = df.groupby(key)[target].apply(lambda s: s.dropna().values)
        reps = grp[grp.apply(len) > 1]
        if len(reps) >= 3:
            # intraclass correlation from replicate pairs (ICC(1,1) approximation)
            pairs = [v for v in reps.values if len(v) >= 2]
            between = np.var([np.mean(p) for p in pairs], ddof=1)
            within = np.mean([np.var(p, ddof=1) for p in pairs])
            denom = between + within
            reproducibility = float(between / denom) if denom > 0 else None

    if reproducibility is not None:
        verdict = ("Reference reproducibility is limited; the low correspondence may be "
                   "bounded by the sensory reference rather than by lack of chemical information."
                   if reproducibility < 0.5 else
                   "Reference reproducibility is acceptable; low correspondence is less likely "
                   "to be explained by reference unreliability alone.")
    else:
        verdict = ("No replicate sensory ratings were found, so rating reproducibility cannot be "
                   "estimated from these data. Report this as an unresolved reference-quality "
                   "question rather than concluding that chemistry is uninformative.")

    return {
        "target": target,
        "distinct_rating_values": n_distinct,
        "rating_span": span,
        "rating_resolution": resolution,
        "replicate_reproducibility": reproducibility,
        "best_attainable_r2": float(best_r2) if not math.isnan(best_r2) else None,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 6. Orchestration
# ---------------------------------------------------------------------------
def run_analysis(path: str, question: str, config: dict,
                 target: str | None = None) -> dict[str, Any]:
    df = load_table(path)
    roles = discover_roles(df, target=target)
    tgt = target or resolve_target(df, roles, question)
    X_all = df[roles["chemical"]].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[tgt], errors="coerce")

    top_k = int(config.get("top_k_features", 15))
    features = screen_features(X_all, y, top_k=top_k)
    X = X_all[features]

    cv = cross_validate(X, y, config)
    best_name, best_model, Xc, yc = fit_best(X, y, cv, config)
    perm = permutation_top(Xc, yc, best_model,
                           top_n=int(config.get("top_n_explain", 10)))
    shap_df = shap_top(Xc, yc, best_model,
                       top_n=int(config.get("top_n_explain", 10)))
    diag = reference_diagnostic(df, roles, tgt,
                                float(cv.iloc[0]["r2"]) if len(cv) else float("nan"),
                                config)

    return {
        "data": {"path": path, "n_rows": len(df), "n_columns": len(df.columns),
                 "n_chemical_candidates": len(roles["chemical"]),
                 "n_sensory_candidates": len(roles["sensory"]),
                 "meta_columns": roles["meta"]},
        "question": question,
        "target": tgt,
        "features_used": features,
        "cv_table": cv.to_dict("records"),
        "best_model": best_name,
        "permutation_importance": perm.to_dict("records"),
        "shap_importance": shap_df.to_dict("records") if shap_df is not None else None,
        "diagnostic": diag,
        "has_shap": HAS_SHAP,
        "has_xgb": HAS_XGB,
    }
