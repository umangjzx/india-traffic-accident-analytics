# India Traffic Accident Analytics


---

## Architecture

```mermaid
flowchart LR
    subgraph v1["v1 Streamlit script"]
        XL1["Uploaded Excel dataset"]
        APP["traffic_accident.py<br/>cleaning, 4 classifiers, charts"]
        DB["SQLite traffic_accidents.db"]
        XL1 --> APP
        APP <--> DB
    end
    subgraph v2["v2 trafficrisk API"]
        XLSX["Data Set-Traffic Accidents in India.xlsx"]
        TRAIN["train.py"]
        DATA["data.py<br/>pre-crash features only"]
        MODEL["model.py<br/>RiskModel and factor_table"]
        JOB["traffic_model.joblib<br/>and .sha256"]
        FAC["traffic_factors.csv"]
        API["FastAPI api.py"]
        BRIEF["brief.py Briefer"]
        LLM["llm.py<br/>optional LLM"]
        CLIENT["Client"]
        XLSX --> TRAIN
        TRAIN --> DATA --> MODEL
        MODEL --> JOB
        MODEL --> FAC
        CLIENT --> API
        API -->|"POST /risk"| MODEL
        JOB -->|"sha256 checked load"| API
        API -->|"GET /factors"| FAC
        API --> BRIEF
        BRIEF -.->|"optional reword"| LLM
    end
    subgraph v3["v3 official statistics"]
        GOV["data.gov.in API"]
        OFF["official.py refresh"]
        SNAP["data/tamilnadu_official.json"]
        GOV --> OFF --> SNAP
        SNAP -->|"GET /official/tamilnadu"| API
    end
```

- **v1 script**: `traffic_accident.py` (Streamlit: Excel upload, cleaning, classifiers, optional SQLite save/load).
- **API**: `trafficrisk/api.py` (FastAPI: `/health`, `POST /risk`, `GET /factors`, `GET /official/tamilnadu`), served by the `Dockerfile`.
- **Training and model**: `trafficrisk/train.py`, `trafficrisk/data.py`, `trafficrisk/model.py` (logistic regression pipeline, Wilson-interval factor table, sha256-checked joblib).
- **Note writer**: `trafficrisk/brief.py` and `trafficrisk/llm.py` (rule text, optionally reworded by an OpenAI-compatible LLM when configured).
- **Official data**: `trafficrisk/official.py` (refresh from data.gov.in into `data/tamilnadu_official.json`, committed so tests run offline).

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

### v3: official Tamil Nadu statistics, and a warning about the dataset

`trafficrisk/official.py` pulls yearly road-accident totals for **Tamil Nadu and all-India, 2021 to 2024**, from Ministry of Road Transport and Highways tables on data.gov.in (the 2024 tables were published in mid-2026; **2025 is not published yet**). The numbers are committed in `data/tamilnadu_official.json`, so the API and the tests work offline. To refresh, put `DATA_GOV_IN_API_KEY` in `.env` (gitignored) and run `python -m trafficrisk.official refresh`. `GET /official/tamilnadu` serves them.

| Tamil Nadu (police-recorded) | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|
| Road accidents | 55,682 | 64,105 | 67,213 | 67,526 |
| Fatal accidents, % of all accidents | 26.5 | 26.6 | 26.1 | 26.1 |
| Deaths per 100 accidents (all-India) | 27.6 (37.3) | 27.9 (36.5) | 27.3 (36.0) | 27.3 (36.3) |
| Injured per 100 accidents (all-India) | 100.6 (93.2) | 105.6 (96.1) | 107.6 (96.3) | 105.9 (96.7) |

Tamil Nadu ranked first among states for recorded accidents in 2022 (I did not check the other years) and has a lower share of fatal ones than India overall.

**These are totals, not accident records**, so they cannot train or retrain the model above. They do show something uncomfortable: in the official figures about a quarter of recorded accidents are fatal, while in the 12,316-row spreadsheet only **1.3%** are. The definitions are not identical, but a gap that size, together with columns such as "Church areas" and vehicle sizes in quintals ("Lorry (41-100Q)"), suggests the spreadsheet does not describe Indian roads (I have not traced its origin). Treat the model's risk numbers as a demonstration of method on that dataset, not as estimates for Tamil Nadu. A Tamil Nadu risk model needs record-level data (for example from the state police or iRAD), which I do not have.

The original script is unchanged.

```bash
pip install -r requirements-dev.txt && python -m pytest     # 11 tests on synthetic data
```
