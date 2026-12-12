# Predictive Modeling and Risk Scoring for Bank Customer Churn (Streamlit)
1. `pip install -r requirements.txt`
2. `streamlit run app.py`   (if not recognised: `py -m pip install -r requirements.txt` then `py -m streamlit run app.py`)
The app trains a Gradient Boosting model from bank.csv on first start (about 10-20 seconds) and caches it.
Files: app.py (dashboard), feats.py (feature engineering shared with the analysis), bank.csv (data), results.json (evaluation results).
