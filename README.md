# Facebook Ads — Click Prediction (v2)

Streamlit dashboard: data quality → EDA → statistical tests → modelling → prediction.

```
pip install -r requirements.txt
streamlit run app.py
```

Files: `app.py` (UI), `core.py` (features, tests, models), `facebook_ads.csv`, `.streamlit/config.toml`.
Models are trained inside the app on first load (cached, ~10 s) — no .pkl files, so no scikit-learn version mismatch on deploy.
