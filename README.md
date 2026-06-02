# B2B SaaS ML Learning App

This project rebuilds a messy ML prototype into a clean, deployment-ready learning resource.

It is designed for two audiences:

- me, so I can learn the workflow end to end
- other developers, so they can reuse the structure and understand the tradeoffs

The project centers on one lesson:

**not all missing data is missing in the same way.**

We compare `SimpleImputer`, `KNNImputer`, and `IterativeImputer`, then show how the results change under `15% MCAR` and `15% MNAR` missingness.

## UI

The UI is intentionally simple, black-and-white, and minimal.

It lives in:

- [static/index.html](D:/Projects/B2B_SaaS/static/index.html)
- [static/styles.css](D:/Projects/B2B_SaaS/static/styles.css)
- [static/app.js](D:/Projects/B2B_SaaS/static/app.js)
- [notebooks/01_imputation_learning.ipynb](D:/Projects/B2B_SaaS/notebooks/01_imputation_learning.ipynb)
- [notebooks/02_training_and_deployment.ipynb](D:/Projects/B2B_SaaS/notebooks/02_training_and_deployment.ipynb)

What the UI does:

- collects a compact set of account-health signals
- sends them to the FastAPI backend
- shows the churn probability
- shows the risk band
- shows the recommended action

Why this matters:

- the interface stays easy to understand
- the model output is not buried under visual noise
- the app feels more like a teaching tool than a sales page

## ML Workflow

The workflow is split into a few clear steps:

1. load the raw CSV
2. standardize messy text fields
3. engineer simple explainable features
4. add missingness indicators
5. compare imputation strategies in a separate experiment
6. train the churn model
7. save the model artifact for deployment

The core code lives in:

- `src/b2b_saas_ml/data.py`
- `src/b2b_saas_ml/modeling.py`
- `scripts/train_model.py`
- `scripts/run_imputation_study.py`
- `scripts/create_figures.py`

### Where the topics are applied

- `SimpleImputer`: used as a stable baseline and in the deployment pipeline when selected
- `KNNImputer`: used in the comparison study to show the effect of similar-row imputation
- `IterativeImputer`: used in the comparison study to show the MICE-style approach
- `MCAR`: injected in the study as random missingness
- `MNAR`: injected in the study as value-dependent missingness
- missingness indicators: added before imputation so the model can learn from the fact that something was blank

The deployment model now chooses the best strategy on the validation split, and the current artifact selected `KNNImputer`.

## Dataset

The dataset is a synthetic B2B SaaS account snapshot table with monthly rows.

Main ideas in the data:

- one account can appear many times over time
- the same account can change from month to month
- missing values may reflect real business behavior, not just random noise

Raw file:

- `data/raw/b2b_saas_health.csv`

## Figures

The project creates monochrome figures in `reports/figures/`:

- target balance
- missingness heatmap
- imputation AUC comparison

Current files:

- [reports/figures/target_balance.png](D:/Projects/B2B_SaaS/reports/figures/target_balance.png)
- [reports/figures/missingness_heatmap.png](D:/Projects/B2B_SaaS/reports/figures/missingness_heatmap.png)
- [reports/figures/imputation_auc_comparison.png](D:/Projects/B2B_SaaS/reports/figures/imputation_auc_comparison.png)

These figures are there to make the story visible, not just described in code.

## Backend

The backend is a FastAPI app.

It provides:

- `GET /health`
- `GET /`
- `POST /api/predict`

The trained model is loaded from `artifacts/churn_model.joblib`.

The current production artifact was trained with automatic strategy selection and chose `KNNImputer` on the validation split.

If the artifact is missing, the API falls back to a simple heuristic so the app still works during development.

## Deployment

The app is Docker-ready and configured to run on port `7000`.

Use:

- `Dockerfile`
- `render.yaml`

Local run:

```bash
venv\Scripts\activate
python -m pip install -e .[dev]
python scripts\train_model.py
uvicorn app:app --host 0.0.0.0 --port 7000
```

Docker run:

```bash
docker build -t b2b-saas-ml .
docker run -p 7000:7000 b2b-saas-ml
```

## What I learned

- missingness is a modeling decision, not just a cleaning step
- grouped or time-ordered tabular data needs more care than random shuffling
- indicators can carry signal by themselves
- simple solutions are often the best starting point
- a good ML project teaches the process, not just the final metric

## How to reuse this structure

You can copy this repo layout for another ML project by keeping the same pattern:

- `src/` for reusable code
- `scripts/` for runnable steps
- `tests/` for guardrails
- `notebooks/` for learning and exploration
- `data/` for raw and processed inputs
- `reports/figures/` for visuals
- `artifacts/` for model output

That structure makes it easy to understand where each piece belongs and what should be changed first.

## Project Layout

```text
.
|-- app.py
|-- artifacts/
|-- data/
|-- notebooks/
|-- reports/
|-- scripts/
|-- src/
|-- static/
|-- tests/
|-- Dockerfile
|-- pyproject.toml
|-- README.md
`-- scratch.md
```
