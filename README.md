# 🛠️ Predictive Maintenance: Remaining Useful Life of Aircraft Engines

[![tests](https://github.com/Nouha1223/predictive-maintenance-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/Nouha1223/predictive-maintenance-rul/actions)
![Python](https://img.shields.io/badge/python-3.11-blue)

How many cycles can an engine still run before it fails? This project predicts it from sensor data, turns the prediction into a maintenance decision, and serves it through a Streamlit app and a REST API.

![App screenshot](images/app_screenshot.png)

## 💼 Business value
I compared three maintenance strategies on 100 simulated engines run to failure:

| Strategy | Unplanned failures | Wasted cycles per engine | Cost per engine* |
|---|---|---|---|
| Reactive: wait for the failure | 100 / 100 | 0 | 100.0k |
| Fixed age: replace at 125–145 cycles | 4 / 100 | 73 | 37.3k |
| **Predictive: alarm when predicted life < 25 cycles** | **0 / 100** | **13** | **22.5k** |

**The predictive strategy costs 40% less than fixed-age replacement.** Each engine is predicted by a model that never saw it, and thresholds are tuned on other engines than those they are evaluated on.

*Illustrative costs: failure 100k, planned maintenance 20k, wasted cycle 200, with 10 cycles of notice to plan the work. With other failure costs and notice periods, the saving stays between 17% and 40% ([notebook 02](notebooks/02_model_comparison.ipynb)).

## 📊 Model results
| Model | CV RMSE (mean ± std) | Test RMSE | Test NASA score |
|---|---|---|---|
| **Extra Trees (selected)** | **16.4 ± 0.8** | 18.1 | 663 |
| Hist. Gradient Boosting | 16.7 ± 0.8 | 18.0 | 935 |
| Random Forest | 16.9 ± 0.5 | 17.7 | 609 |
| Ridge | 19.9 ± 1.3 | 21.4 | 1445 |
| Baseline (mean) | 41.7 ± 0.0 | 41.9 | 33354 |

RMSE in cycles, with the remaining life capped at 125. Against the uncapped test values, the selected model scores 19.4.

The three tree models are practically equivalent. I kept the one chosen by cross-validation, even though Random Forest does slightly better on the test set: switching would mean selecting on the test set.

## 🔍 What I learned about the model
- **It is most accurate near failure** (RMSE of 8.4 in the last 25 cycles), but too optimistic by about 10 cycles when 26 to 75 cycles remain.
- **It does not just read the engine's age.** Age is the top SHAP feature, yet a model trained without it still avoids every failure at almost the same cost (23.4k). With age alone, the result is no better than fixed-age replacement (36.9k).

![Average error by true remaining life](images/error_by_rul.png)

## 🛠️ Approach
```mermaid
flowchart LR
    A[Sensor history] --> B[Features per engine<br/>rolling mean, std, slope<br/>past values only]
    B --> C[Model comparison<br/>GroupKFold by engine<br/>MLflow tracking]
    C --> D[Selected model]
    D --> E[Streamlit app]
    D --> F[FastAPI + Dockerfile]
    D --> G[SHAP explanations]
```
- **Target:** remaining life capped at 125 cycles, because sensors barely change before that ([notebook 01](notebooks/01_eda.ipynb)).
- **Validation:** `GroupKFold` by engine. Consecutive cycles of one engine are almost identical, so a random split would leak information.
- **Metrics:** RMSE, MAE and the NASA score, which penalises late predictions more than early ones.
- **Tests:** features never use the future, engines never mix, the API rejects incomplete data, the app runs with the saved model.

## 🚀 Run it
```bash
git clone https://github.com/Nouha1223/predictive-maintenance-rul.git
cd predictive-maintenance-rul
pip install -r requirements-dev.txt
pip install -e .

streamlit run app/app.py                  # web app
uvicorn api.main:app --reload             # API, docs at http://127.0.0.1:8000/docs
python -m rul.train                       # retrain and compare all models
mlflow ui --backend-store-uri sqlite:///mlflow.db   # see the experiments
pytest
```
With Docker:
```bash
docker build -t rul-api .
docker run -p 8000:8000 rul-api
```

## 🗂️ Project structure
```
├── src/rul/            # package: data, features, models, training, prediction, maintenance costs
├── api/                # FastAPI service
├── app/                # Streamlit app
├── notebooks/          # 01 exploration · 02 models and business value · 03 SHAP
├── tests/              # pytest, run on every push
└── models/ reports/    # saved model, model card, result tables
```

## ⚠️ Limitations
- The engines are **simulated** (C-MAPSS FD001: one operating condition, one type of fault). Real sensor data would be messier.
- Zero failures on 100 engines does not mean zero risk.
- Costs and notice period are assumptions, to replace with real maintenance figures.
- Next steps: subsets FD002 to FD004, prediction intervals, sequence models (1D-CNN, LSTM).

## 📦 Data
[NASA C-MAPSS](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) turbofan engine degradation simulation, subset FD001: 100 engines run to failure for training, 100 stopped earlier for testing. A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008.

## 👤 Author
**Nouha Daagi**, Data Science student (M2, ENSI, Tunisia), background in embedded systems & IoT · [LinkedIn](https://www.linkedin.com/in/nouha-daagi)
