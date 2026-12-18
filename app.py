import pandas as pd, streamlit as st
import core
HERE = core.HERE
st.set_page_config(page_title="FraudShield AI", page_icon="🛡️", layout="wide")

@st.cache_resource
def get_artifacts(): return core.load_artifacts()
try: model, metrics, cfg = get_artifacts()
except core.ArtifactError as e:
    st.error(str(e)); st.stop()

def show_image(name, caption):
    if (HERE / name).exists(): st.image(str(HERE / name), caption=caption)

st.title("🛡️ FraudShield AI – Transaction Risk Screener")
st.caption("Academic prototype. Not a production banking fraud-prevention system.")
home, one, many, perf, about = st.tabs(["Home", "Screen one transaction", "Batch screening", "Model performance", "About"])
test, val = metrics["test"], metrics["validation"]

with home:
    st.write("This tool scores card transactions so fraud analysts can review the riskiest ones first.")
    c = st.columns(4)
    c[0].metric("Transactions", f"{metrics['total']:,}"); c[1].metric("Fraudulent", f"{metrics['fraud']:,}")
    c[2].metric("Legitimate", f"{metrics['legit']:,}"); c[3].metric("Fraud share", f"{metrics['fraud'] / metrics['total']:.3%}")
    st.subheader(f"Selected model: {metrics['model']}")
    c = st.columns(5)
    for col, k in zip(c, ["Precision", "Recall", "F1", "PR_AUC", "ROC_AUC"]): col.metric(k.replace("_", "-") + " (final test)", f"{test[k]:.3f}")
    st.caption("Final test metrics come from data not used for training or for choosing the model or thresholds.")

with one:
    st.info("V1–V28 are anonymised numerical features (PCA output) from the public dataset. They are not customer or card details and have no human-readable meaning.")
    samples = pd.read_csv(HERE / "sample_transactions.csv")
    names = ["Typical transaction (training medians)"] + [f"Known fraud example {i + 1} (dataset example)" for i in range(int((samples.Class == 1).sum()))] \
        + [f"Known legitimate example {i + 1} (dataset example)" for i in range(int((samples.Class == 0).sum()))]
    fields = ["Time"] + core.MODEL_COLS
    def load_example():
        i = names.index(st.session_state["example"])
        row = metrics["medians"] if i == 0 else samples.iloc[i - 1].to_dict()
        for f in fields: st.session_state["f_" + f] = float(row[f])
    for f in fields: st.session_state.setdefault("f_" + f, float(metrics["medians"][f]))
    st.selectbox("Start from an example", names, key="example", on_change=load_example)
    st.number_input("Transaction amount", min_value=0.0, key="f_Amount", step=1.0)
    st.number_input("Transaction time (seconds from first record; not used by the model)", min_value=0.0, key="f_Time", step=1.0)
    with st.expander("Anonymised features V1–V28"):
        cols = st.columns(4)
        for i in range(28): cols[i % 4].number_input(f"V{i + 1}", key=f"f_V{i + 1}", format="%.4f", step=0.1)
    if st.button("Analyze Transaction", type="primary"):
        row = pd.DataFrame([{f: st.session_state["f_" + f] for f in fields}])
        x, problems, _ = core.validate(row, metrics["medians"])
        for p in problems: st.error(p)
        if x is not None:
            r = core.screen(model, cfg, x).iloc[0]
            st.metric("Model fraud score", f"{r.FraudScore:.1%}")
            st.progress(float(r.FraudScore))
            {"High": st.error, "Medium": st.warning, "Low": st.success}[r.Risk](f"{r.Risk} risk: {r.Prediction}")
            st.write("**Recommended action:** " + core.ACTIONS[r.Risk])
            st.caption("The score ranks transactions by risk. It is not a calibrated probability that this transaction is fraud.")

with many:
    st.write("Upload a CSV with columns " + ", ".join(core.MODEL_COLS) + ". Extra columns are ignored; Time is optional.")
    f = st.file_uploader("Transactions (CSV)", type="csv")
    if f:
        try:
            raw = core.parse_csv(f)
            x, problems, notes = core.validate(raw, metrics["medians"])
            for p in problems: st.error(p)
            for n in notes: st.warning(n)
            if x is not None:
                out = pd.concat([raw, core.screen(model, cfg, x)], axis=1)
                st.dataframe(out, column_config={"FraudScore": st.column_config.NumberColumn(format="percent")})
                st.bar_chart(out["Risk"].value_counts())
                st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")
        except Exception as e: st.error(f"Could not read this file: {e}")

with perf:
    st.subheader("Final test results (used once, after all choices were made)")
    st.table(pd.DataFrame({k: [f"{test[k]:.4f}"] for k in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]}))
    st.table(pd.DataFrame([[test["TN"], test["FP"]], [test["FN"], test["TP"]]], index=["Actually legitimate", "Actually fraud"], columns=["Predicted legitimate", "Predicted fraud"]))
    show_image("final_test.png", "Test set: confusion matrix, precision-recall curve, ROC curve")
    st.subheader("Cross-validation results on the training part (used to choose the model and thresholds)")
    st.table(pd.DataFrame({k: [f"{val[k]:.4f}"] for k in ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]}))
    show_image("pr_curve.png", "Cross-validation: precision-recall curves of the four algorithms")
    show_image("comparison.png", "Cross-validation: model comparison, each at its own best-F1 threshold")

with about:
    st.write(f"""**Data:** ULB Credit Card Fraud Detection, 284,807 transactions over two days, 492 fraud (0.17%).
**Algorithms compared:** Gaussian Naive Bayes, Logistic Regression, Random Forest, Isolation Forest (anomaly detection, no labels in training).
**Method:** duplicates removed, 80/20 stratified split (seed 649); model, SMOTE (inside each cross-validation fold) and thresholds chosen with 3-fold cross-validation on the 80% training part; the 20% test part used once.
**Risk bands (configurable in threshold_config.json):** Low below {cfg['medium_from']:.0%}; Medium {cfg['medium_from']:.0%} to below {cfg['high_from']:.1%}; High {cfg['high_from']:.1%} or above. High matches the model's fraud cut-off ({cfg['threshold']:.3f}); Medium is a verification band.
**Limitations:** two days of data from European cardholders; anonymised features; random split; scores are not calibrated; no customer history. Academic prototype only.""")
