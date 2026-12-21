"""python -m trafficrisk.train [--xlsx path]  -> evaluation, factor table, and a fitted model."""
from __future__ import annotations

import argparse
import json
import os

from . import data, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=os.environ.get("TRAFFIC_XLSX", "Data Set-Traffic Accidents in India.xlsx"))
    ap.add_argument("--out", default=os.environ.get("TRAFFIC_MODEL", "traffic_model.joblib"))
    ap.add_argument("--factors", default=os.environ.get("TRAFFIC_FACTORS", "traffic_factors.csv"))
    a = ap.parse_args()
    X, y = data.load_excel(a.xlsx)
    print(f"{len(X):,} accidents, serious/fatal share {y.mean():.1%}")
    print(json.dumps(model.evaluate(X, y), indent=2))
    model.factor_table(X, y).to_csv(a.factors, index=False)
    model.RiskModel.fit(X, y).save(a.out)
    print("saved ->", a.out, a.factors)


if __name__ == "__main__":
    main()
