"""Loading, validation and scoring logic used by the app and the tests."""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd

HERE = Path(__file__).parent
MODEL_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]  # columns the saved pipeline uses
ACTIONS = {
    "Low": "Continue normal processing under existing fraud controls.",

    "Medium": "Flag for extra verification, for example an OTP or other authentication.",

    "High": "Send for urgent manual review; consider holding it, following the platform's fraud policy."
}

class ArtifactError(Exception):
    pass

def load_artifacts(folder=HERE):
    folder = Path(folder)
    out = {}
    for key, name in [("model", "fraud_model.pkl"), ("metrics", "metrics.json"), ("config", "threshold_config.json")]:
        path = folder / name
        if not path.exists(): raise ArtifactError(f"Required file is missing: {name}")
        out[key] = joblib.load(path) if name.endswith(".pkl") else json.loads(path.read_text())
    return out["model"], out["metrics"], out["config"]

def parse_csv(file):
    try: return pd.read_csv(file, index_col=False)
    except pd.errors.EmptyDataError: return pd.DataFrame()

def validate(df, medians):
    """Returns (clean table or None, problems, notes). Extra columns are ignored."""
    if df.empty: return None, ["The CSV is empty. Add a header row and at least one transaction."], []
    missing = [c for c in MODEL_COLS if c not in df.columns]
    if missing: return None, ["Missing columns: " + ", ".join(missing)], []
    x, problems, notes = df[MODEL_COLS].copy(), [], []
    blank = x.isna() | (x.astype(str).apply(lambda s: s.str.strip()) == "")
    x = x.apply(pd.to_numeric, errors="coerce")
    bad = (x.isna() & ~blank) | np.isinf(x)
    bad["Amount"] |= x["Amount"] < 0
    for c in MODEL_COLS:
        if bad[c].any():
            lines = ", ".join(str(i + 2) for i in x.index[bad[c]][:10])
            why = "negative" if (x[c] < 0).any() and c == "Amount" else "not a valid number"
            problems.append(f"{c}: {why} on line(s) {lines}.")
    if "Time" in df.columns:
        t = pd.to_numeric(df["Time"], errors="coerce")
        if (df["Time"].notna() & (t.isna() | (t < 0) | np.isinf(t))).any(): problems.append("Time must be a number, 0 or more.")
    if problems: return None, problems, notes
    if blank.to_numpy().any():
        notes.append(f"{int(blank.to_numpy().sum())} blank value(s) were filled with training medians.")
        x = x.fillna(pd.Series(medians))
    return x, [], notes

def risk_level(p, cfg):
    return "High" if p >= cfg["high_from"] else "Medium" if p >= cfg["medium_from"] else "Low"

def label(p, cfg):
    return "Likely Fraud" if p >= cfg["threshold"] else "Likely Legitimate"

def screen(model, cfg, x):
    s = model.predict_proba(x)[:, 1]
    return pd.DataFrame({"FraudScore": s, "Risk": [risk_level(p, cfg) for p in s], "Prediction": [label(p, cfg) for p in s]}, index=x.index)
