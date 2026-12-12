import json, numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from feats import build
st.set_page_config(page_title="Bank Churn Risk Scoring", layout="wide")
RES = json.load(open("results.json"))
THRESH = float(RES["best_threshold"])

@st.cache_resource(show_spinner="Training the model (first run only)...")
def get_model():
    raw = pd.read_csv("bank.csv"); D = build(raw); y = D.pop("Exited"); X = D
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    m = GradientBoostingClassifier(n_estimators=250, learning_rate=.05, max_depth=3, subsample=.8, random_state=42).fit(Xtr, ytr)
    pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=42)
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    return m, X.columns, Xte, yte, imp, float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1])), raw

model, cols, Xte, yte, imp, auc, raw = get_model()
def score(d):
    row = build(pd.DataFrame([{**d, "Exited": 0}])).drop(columns=["Exited"]).reindex(columns=cols, fill_value=0)
    return float(model.predict_proba(row)[:, 1][0])
def band(p): return "High" if p >= .5 else ("Medium" if p >= .2 else "Low")

st.title("Bank Customer Churn: Risk Scoring and Scenario Analysis")
st.caption(f"Gradient Boosting model | test ROC-AUC {auc:.3f} | flag threshold {THRESH:.2f} | risk bands: Low <20%, Medium 20-50%, High 50%+")
t1, t2, t3, t4 = st.tabs(["Churn Risk Calculator", "Probability Distribution", "Feature Importance", "What-if Simulator"])

def inputs(prefix, defaults=None):
    d = defaults or dict(CreditScore=650, Geography="France", Gender="Female", Age=40, Tenure=5, Balance=75000.0, NumOfProducts=2, HasCrCard=1, IsActiveMember=1, EstimatedSalary=100000.0)
    c1, c2, c3 = st.columns(3)
    out = {}
    out["Geography"] = c1.selectbox("Country", ["France", "Germany", "Spain"], ["France", "Germany", "Spain"].index(d["Geography"]), key=prefix + "g")
    out["Gender"] = c1.selectbox("Gender", ["Female", "Male"], ["Female", "Male"].index(d["Gender"]), key=prefix + "s")
    out["Age"] = c1.slider("Age", 18, 92, int(d["Age"]), key=prefix + "a")
    out["CreditScore"] = c2.slider("Credit score", 350, 850, int(d["CreditScore"]), key=prefix + "c")
    out["Tenure"] = c2.slider("Tenure (years)", 0, 10, int(d["Tenure"]), key=prefix + "t")
    out["Balance"] = c2.number_input("Balance", 0.0, 300000.0, float(d["Balance"]), 1000.0, key=prefix + "b")
    out["EstimatedSalary"] = c3.number_input("Estimated salary", 0.0, 250000.0, float(d["EstimatedSalary"]), 1000.0, key=prefix + "e")
    out["NumOfProducts"] = c3.slider("Number of products", 1, 4, int(d["NumOfProducts"]), key=prefix + "n")
    out["HasCrCard"] = int(c3.checkbox("Has credit card", bool(d["HasCrCard"]), key=prefix + "h"))
    out["IsActiveMember"] = int(c3.checkbox("Active member", bool(d["IsActiveMember"]), key=prefix + "i"))
    return out

with t1:
    st.subheader("Score one customer")
    cust = inputs("calc")
    p = score(cust)
    a, b, c = st.columns(3)
    a.metric("Churn probability", f"{p:.1%}")
    b.metric("Risk band", band(p))
    c.metric("Binary flag", "Likely to churn" if p >= THRESH else "Likely to stay", f"threshold {THRESH:.2f}", delta_color="off")
    fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#14213d"}, "steps": [{"range": [0, 20], "color": "#cde9e5"}, {"range": [20, 50], "color": "#f6e3a8"}, {"range": [50, 100], "color": "#f2b3a3"}]}))
    fig.update_layout(height=260, margin=dict(t=20, b=10)); st.plotly_chart(fig, width="stretch")
    st.caption("The score is a statistical estimate from past data. It shows association, not a cause, and should guide who gets a retention conversation, not replace judgement.")

with t2:
    st.subheader("How predicted probabilities spread across customers (held-out test set)")
    pt = model.predict_proba(Xte)[:, 1]
    df = pd.DataFrame({"Churn probability": pt, "Actual outcome": np.where(yte.values == 1, "Churned", "Retained")})
    st.plotly_chart(px.histogram(df, x="Churn probability", color="Actual outcome", nbins=40, barmode="overlay", opacity=.65, color_discrete_map={"Retained": "#2a9d8f", "Churned": "#e76f51"}).add_vline(x=THRESH, line_dash="dash"), width="stretch")
    bands = pd.cut(pt, [0, .2, .5, 1.01], labels=["Low (<20%)", "Medium (20-50%)", "High (50%+)"], right=False)
    bt = pd.DataFrame({"band": bands, "y": yte.values}).groupby("band", observed=True).y.agg(customers="size", actual_churn_rate="mean").reset_index()
    st.dataframe(bt.style.format({"actual_churn_rate": "{:.1%}"}), width="stretch", hide_index=True)
    st.caption("In each band the share who really churned rises with the band, which is what a useful risk score should do.")

with t3:
    st.subheader("What drives the model")
    top = imp.head(12)[::-1]
    st.plotly_chart(px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "Drop in test AUC when the feature is shuffled", "y": ""}, color_discrete_sequence=["#14213d"]), width="stretch")
    st.image("charts/shap.png", caption="SHAP summary from the analysis (each dot is a customer; right = pushes churn risk up)") if __import__("os").path.exists("charts/shap.png") else None
    comp = pd.DataFrame(RES["models"])
    comp["Test accuracy"] = comp["@tuned"].map(lambda d: d["accuracy"]); comp["Precision"] = comp["@tuned"].map(lambda d: d["precision"]); comp["Recall"] = comp["@tuned"].map(lambda d: d["recall"]); comp["F1"] = comp["@tuned"].map(lambda d: d["f1"])
    st.markdown("**Model comparison (test set, tuned threshold)**")
    st.dataframe(comp[["model", "Test accuracy", "Precision", "Recall", "F1", "test_auc"]].rename(columns={"model": "Model", "test_auc": "ROC-AUC"}).style.format({c: "{:.3f}" for c in ["Test accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}), width="stretch", hide_index=True)

with t4:
    st.subheader("Change a customer's profile and watch the risk move")
    base = inputs("base", dict(CreditScore=650, Geography="Germany", Gender="Female", Age=50, Tenure=5, Balance=120000.0, NumOfProducts=1, HasCrCard=1, IsActiveMember=0, EstimatedSalary=100000.0))
    st.markdown("**Scenario adjustments**")
    c1, c2, c3 = st.columns(3)
    new_prod = c1.slider("Scenario: number of products", 1, 4, int(base["NumOfProducts"]))
    new_act = c2.selectbox("Scenario: activity", ["Same as above", "Active", "Inactive"])
    new_bal = c3.slider("Scenario: balance change (%)", -100, 100, 0, 10)
    sc = dict(base); sc["NumOfProducts"] = new_prod
    if new_act != "Same as above": sc["IsActiveMember"] = int(new_act == "Active")
    sc["Balance"] = max(0.0, base["Balance"] * (1 + new_bal / 100))
    p0, p1 = score(base), score(sc)
    a, b = st.columns(2)
    a.metric("Current churn probability", f"{p0:.1%}", band(p0), delta_color="off")
    b.metric("Scenario churn probability", f"{p1:.1%}", f"{(p1 - p0) * 100:+.1f} pp")
    st.plotly_chart(px.bar(pd.DataFrame({"Case": ["Current", "Scenario"], "Churn probability": [p0, p1]}), x="Case", y="Churn probability", text=[f"{p0:.1%}", f"{p1:.1%}"], color_discrete_sequence=["#14213d"]).update_yaxes(tickformat=".0%", range=[0, 1]), width="stretch")
    st.markdown("**Quick comparison of common actions on the current profile**")
    acts = {"Current": base, "Becomes active": {**base, "IsActiveMember": 1}, "Holds 2 products": {**base, "NumOfProducts": 2}, "Active + 2 products": {**base, "IsActiveMember": 1, "NumOfProducts": 2}, "Holds 3 products": {**base, "NumOfProducts": 3}}
    ad = pd.DataFrame({"Action": list(acts), "Churn probability": [score(v) for v in acts.values()]})
    st.dataframe(ad.style.format({"Churn probability": "{:.1%}"}), width="stretch", hide_index=True)
    st.caption("These show how the model's score changes, not proof that the action would cause customers to stay. Customers with 3-4 products almost all churned in this data, so the model rates them very high.")
