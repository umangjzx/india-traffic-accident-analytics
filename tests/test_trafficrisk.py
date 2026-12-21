import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from trafficrisk import data, model
from trafficrisk.brief import Briefer, rule_text
from trafficrisk.llm import LLMConfig


def synth(n=4000, seed=0):
    """Raw-looking rows where darkness and young drivers truly raise serious/fatal risk."""
    r = np.random.default_rng(seed)
    light = r.choice(["Daylight", "Darkness - lights lit", "Darkness - no lighting"], n, p=[.7, .22, .08])
    age = r.choice(["18-30", "31-50", "Under 18", "Over 51"], n)
    logit = -2.2 + 1.8 * (light == "Darkness - no lighting") + 0.9 * (age == "Under 18") + r.normal(0, .2, n)
    serious = r.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "Time": [f"{h:02d}:15:00" for h in r.integers(0, 24, n)], "Day_of_week": r.choice(["Monday", "Friday", "Sunday"], n),
        "Age_band_of_driver": age, "Sex_of_driver": r.choice(["Male", "Female"], n), "Type_of_vehicle": r.choice(["Automobile", "Lorry"], n),
        "Light_conditions": light, "Weather_conditions": r.choice(["Normal", "Raining"], n), "Number_of_vehicles_involved": r.integers(1, 4, n),
        "Casualty_severity": np.where(serious, 3, 1), "Number_of_casualties": r.integers(1, 5, n),
        "Accident_severity": np.where(serious, "Serious Injury", "Slight Injury")})


@pytest.fixture(scope="module")
def fitted():
    df = synth()
    X, y = data.featurize(df), df["Accident_severity"].isin(["Serious Injury", "Fatal injury"]).astype(int)
    return model.RiskModel.fit(X, y), X, y


def test_post_crash_columns_never_become_features():
    X = data.featurize(synth(50))
    assert not set(data.POST_CRASH) & set(X.columns) and list(X.columns) == data.FEATURES


def test_hour_parsing_and_missing_categories():
    X = data.featurize(pd.DataFrame({"Time": ["17:02:00", "bad"], "Light_conditions": ["Daylight", None]}))
    assert X["hour"].iloc[0] == 17 and np.isnan(X["hour"].iloc[1]) and X["Light_conditions"].iloc[1] == "Unknown"
    assert X["Weather_conditions"].iloc[0] == "Unknown"


def test_wilson_interval():
    lo, hi = model.wilson(15, 100)
    assert lo < 0.15 < hi and 0.09 < lo and hi < 0.24
    assert model.wilson(0, 0) == (0.0, 1.0)


def test_evaluate_beats_chance_on_real_signal(fitted):
    _, X, y = fitted
    e = model.evaluate(X, y)
    assert e["auc"] > 0.6 and e["top_decile_lift"] > 1.2 and e["brier"] <= e["brier_constant_baseline"]


def test_pure_noise_is_not_oversold():
    r = np.random.default_rng(1)
    df = synth(3000)
    y = pd.Series(r.random(len(df)) < 0.15).astype(int)          # outcome unrelated to anything
    assert model.evaluate(data.featurize(df), y)["auc"] < 0.56


def test_factor_table_finds_the_planted_effect_and_drops_small_groups(fitted):
    _, X, y = fitted
    t = model.factor_table(X, y)
    row = t[(t.factor == "Light_conditions") & (t.level == "Darkness - no lighting")].iloc[0]
    assert row.significant and row.ratio_to_overall > 1.5
    assert (t["n"] >= 100).all() and "Unknown" not in set(t["level"])


def test_assess_direction_and_reasons(fitted):
    m, X, _ = fitted
    base = X.iloc[[0]].copy()
    dark, day = base.copy(), base.copy()
    dark["Light_conditions"], dark["Age_band_of_driver"] = "Darkness - no lighting", "Under 18"
    day["Light_conditions"], day["Age_band_of_driver"] = "Daylight", "31-50"
    a, b = m.assess(dark)[0], m.assess(day)[0]
    assert a["p_serious_or_fatal"] > b["p_serious_or_fatal"] and a["band"] == "above average"
    assert a["factors"][0]["effect"] == "raises risk"


def test_save_load_integrity(fitted, tmp_path):
    m, X, _ = fitted
    p = str(tmp_path / "m.joblib")
    m.save(p)
    assert model.RiskModel.load(p).assess(X.iloc[[0]])
    with open(p, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError):
        model.RiskModel.load(p)


def test_briefer_keeps_numbers_and_caveat(fitted):
    m, X, _ = fitted
    a = m.assess(X.iloc[[0]])[0]
    bad = Briefer(LLMConfig("http://x", "m"), chat_fn=lambda *s: {"content": '{"text": "Risk is 99x higher."}'}).write(a)
    assert bad["mode"] == "rules" and "AUC about 0.6" in bad["caveat"]
    ok = Briefer(LLMConfig("http://x", "m"), chat_fn=lambda *s: {"content": '{"text": "%s"}' % rule_text(a)}).write(a)
    assert ok["mode"] == "llm:m"


def test_api(fitted, tmp_path, monkeypatch):
    m, X, y = fitted
    p = str(tmp_path / "m.joblib")
    m.save(p)
    f = str(tmp_path / "f.csv")
    model.factor_table(X, y).to_csv(f, index=False)
    from trafficrisk import api
    monkeypatch.setattr(api, "MODEL_PATH", p)
    monkeypatch.setattr(api, "FACTORS_PATH", f)
    monkeypatch.setattr(api, "_model", None)
    c = TestClient(api.app)
    r = c.post("/risk", json={"hour": 23, "Light_conditions": "Darkness - no lighting", "Age_band_of_driver": "Under 18"})
    assert r.status_code == 200 and r.json()["band"] == "above average" and r.json()["brief"]["caveat"]
    assert c.post("/risk", json={"hour": 30}).status_code == 422
    assert c.get("/factors").json()["rows"]


def test_api_503_without_model(tmp_path, monkeypatch):
    from trafficrisk import api
    monkeypatch.setattr(api, "MODEL_PATH", str(tmp_path / "none.joblib"))
    monkeypatch.setattr(api, "FACTORS_PATH", str(tmp_path / "none.csv"))
    monkeypatch.setattr(api, "_model", None)
    c = TestClient(api.app)
    assert c.post("/risk", json={}).status_code == 503 and c.get("/factors").status_code == 503
