# India Traffic Accident Analytics


---

## v2: pre-crash risk and risk-factor API (`trafficrisk/`)

```bash
pip install -r requirements-api.txt
python -m trafficrisk.train          # evaluation, factor table, fitted model
python -m trafficrisk.api            # http://127.0.0.1:8000/docs
curl -X POST localhost:8000/risk -H "Content-Type: application/json" -d '{"hour": 23, "Light_conditions": "Darkness - no lighting"}'
curl "localhost:8000/factors"
```

`POST /risk` estimates the chance that an accident in a given pre-crash context ends **serious or fatal**, with the factors that raise or lower it. `GET /factors` returns the serious/fatal rate per category level with a Wilson 95% interval and the ratio to the overall rate. An optional LLM (`LLM_PROVIDER`: Ollama, Groq, Gemini, OpenRouter) may reword the note but must keep every number, otherwise the computed text is returned. Model files are sha256-checked before loading.

### What the original script's models actually do (measured on the 12,316-row dataset)

85% of accidents are "Slight Injury", 14% "Serious", 1.3% "Fatal".

| Result | Original recipe (label-encode, scale, random 70/30, Random Forest) | v2 |
|---|---|---|
| Accuracy | 83.8% | n/a (not the right metric) |
| Majority-class accuracy ("always Slight") | **84.6%** | |
| Macro-F1 | 0.32 | |
| Fatal-accident recall | **0%** | |

The headline accuracy is *below* just predicting "Slight" for everything, and the model never identifies a fatal accident. Other issues in `traffic_accident.py`: the features include **post-crash** columns (casualty class/age/sex, number of casualties, cause of accident, collision type, vehicle movement) that are not known when assessing risk; nominal columns are integer-label-encoded; scaling is fitted before the split; and the Time column is label-encoded as text. Outlier removal on all numeric columns can also delete rare severe cases.

v2 uses only pre-crash context (time, day, driver, vehicle, road, light, weather, junction) and predicts Serious-or-Fatal vs Slight. With 5-fold stratified cross-validation: **ROC-AUC 0.594**, PR-AUC 0.231 (base rate 0.154), top-decile serious/fatal rate 27.5% = **1.78x lift**, Brier 0.128 vs 0.131 for a constant forecast. That is a weak signal and the README and every API response say so: use it to prioritise attention, not to predict individual accidents.

Factor table: 13 of 87 levels have an interval that excludes the overall rate (e.g. unlit darkness 28% vs 15% overall, drivers under 18 22%). With 87 comparisons, a few of those would appear by chance, so treat single rows as leads, not findings.

The original script is unchanged.

```bash
pip install -r requirements-dev.txt && python -m pytest     # 11 tests on synthetic data
```
