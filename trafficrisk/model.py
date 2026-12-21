"""Calibrated serious-or-fatal risk, risk-factor tables, evaluation and reasons."""
from __future__ import annotations

import hashlib
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC


def build() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=15), CATEGORICAL),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.3, max_iter=2000))])   # NOT class-balanced: keeps probabilities calibrated


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0, c - h)), float(min(1, c + h))


def evaluate(X: pd.DataFrame, y: pd.Series, folds: int = 5) -> dict:
    p = cross_val_predict(build(), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    base = float(y.mean())
    order = np.argsort(-p)
    top = order[: max(1, len(p) // 10)]
    return {"n": int(len(y)), "base_rate": round(base, 4), "auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4),
            "brier_constant_baseline": round(float(brier_score_loss(y, np.full(len(y), base))), 4),
            "top_decile_rate": round(float(y.to_numpy()[top].mean()), 4),
            "top_decile_lift": round(float(y.to_numpy()[top].mean() / base), 2)}


def factor_table(X: pd.DataFrame, y: pd.Series, min_n: int = 100) -> pd.DataFrame:
    """Serious/fatal rate per category level with Wilson 95% CI and ratio to the overall rate. Small groups are dropped."""
    base = float(y.mean())
    rows = []
    for c in CATEGORICAL:
        for lvl, idx in X.groupby(c).groups.items():
            n = len(idx)
            if n < min_n or lvl == "Unknown":
                continue
            k = int(y.loc[idx].sum())
            lo, hi = wilson(k, n)
            rows.append({"factor": c, "level": lvl, "n": n, "rate": k / n, "ci_low": lo, "ci_high": hi, "ratio_to_overall": (k / n) / base,
                         "significant": bool(lo > base or hi < base)})
    return pd.DataFrame(rows).sort_values("ratio_to_overall", ascending=False).reset_index(drop=True)


class RiskModel:
    def __init__(self, pipeline: Pipeline, base_rate: float, ref: pd.DataFrame):
        self.pipeline, self.base_rate, self.ref = pipeline, base_rate, ref

    @classmethod
    def fit(cls, X: pd.DataFrame, y: pd.Series) -> "RiskModel":
        ref = {c: X[c].mode().iloc[0] for c in CATEGORICAL} | {c: float(X[c].median()) for c in NUMERIC}
        return cls(build().fit(X, y), float(y.mean()), pd.DataFrame([ref]))

    def prob(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def assess(self, X: pd.DataFrame, top: int = 4) -> list[dict]:
        p = self.prob(X)
        out = []
        for i in range(len(X)):
            row = X.iloc[[i]]
            d = []
            for c in FEATURES:
                alt = row.copy()
                alt[c] = self.ref[c].iloc[0]
                d.append((c, float(p[i] - self.prob(alt)[0])))
            d.sort(key=lambda t: -abs(t[1]))
            ratio = float(p[i] / self.base_rate)
            out.append({"p_serious_or_fatal": round(float(p[i]), 4), "vs_average": round(ratio, 2),
                        "band": "above average" if ratio >= 1.25 else "below average" if ratio <= 0.8 else "about average",
                        "factors": [{"feature": c, "value": None if pd.isna(row[c].iloc[0]) else (row[c].iloc[0].item() if hasattr(row[c].iloc[0], "item") else row[c].iloc[0]),
                                     "effect": "raises risk" if v > 0 else "lowers risk", "delta": round(v, 4)} for c, v in d[:top] if abs(v) >= 0.003]})
        return out

    def save(self, path: str) -> None:
        joblib.dump({"p": self.pipeline, "b": self.base_rate, "r": self.ref}, path)
        open(path + ".sha256", "w").write(_sha(path))

    @classmethod
    def load(cls, path: str) -> "RiskModel":
        side = path + ".sha256"
        if not os.path.exists(side) or open(side).read().strip() != _sha(path):
            raise ValueError("model file missing its .sha256 or does not match; refusing to load")
        d = joblib.load(path)
        return cls(d["p"], d["b"], d["r"])


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()
