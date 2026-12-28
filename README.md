# GCE A/L Z-score Estimator (Sri Lanka)

Predicts a candidate's A/L Z-score from stream, three subjects with grades, General English grade and CGT mark.
Model: LightGBM (gradient boosting), compared with a Linear Regression baseline.
Data: GCE A/L 2020 results, Kaggle dataset by Sasika Amarasinghe (file in `data/`).

## Run locally
    pip install -r requirements.txt
    python train.py                  # optional: retrains and rewrites model.pkl, metrics.json, assets/
    python -m streamlit run app.py   # opens http://localhost:8501

## Deploy (Streamlit Community Cloud)
1. Create a public GitHub repository and upload: `app.py`, `train.py`, `requirements.txt`, `model.pkl`, `metrics.json`, `assets/`, `README.md` (the CSV in `data/` is optional for the app).
2. Go to share.streamlit.io, sign in with GitHub, choose "New app", select the repository, branch `main`, main file `app.py`, then Deploy.
3. Copy the public URL into the report.

## Files
- `train.py`  cleaning, baseline, LightGBM tuning, evaluation, plots
- `app.py`    Streamlit application
- `model.pkl`, `metrics.json`, `assets/`  training outputs
