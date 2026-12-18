"""Run with: python Deployment/test_app.py"""
import hashlib, io, json, shutil, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
from streamlit.testing.v1 import AppTest
import core

HERE = core.HERE
MODEL, METRICS, CFG = core.load_artifacts()
MED = METRICS["medians"]
SAMPLES = pd.read_csv(HERE / "sample_transactions.csv")
FRAUD, LEGIT = SAMPLES[SAMPLES.Class == 1], SAMPLES[SAMPLES.Class == 0]
DATA = HERE.parent / "Dataset" / "cleaned_dataset.csv"   # not committed to GitHub; dataset tests are skipped without it
def test_part():
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(DATA); return train_test_split(df, test_size=0.2, stratify=df.Class, random_state=649)[1]

def table(n=1, **change):
    d = pd.DataFrame([MED] * n)
    for k, v in change.items(): d[k] = v
    return d

class Tests(unittest.TestCase):
    def check(self, df): return core.validate(df, MED)
    def test_valid_input(self):
        x, p, _ = self.check(table()); self.assertEqual(p, []); self.assertEqual(len(core.screen(MODEL, CFG, x)), 1)
    def test_high_risk(self):
        x, _, _ = self.check(FRAUD); r = core.screen(MODEL, CFG, x); self.assertTrue((r.Risk == "High").all()); self.assertTrue((r.Prediction == "Likely Fraud").all())
    def test_low_risk(self):
        x, _, _ = self.check(LEGIT); r = core.screen(MODEL, CFG, x); self.assertTrue((r.Risk == "Low").all()); self.assertTrue((r.Prediction == "Likely Legitimate").all())
    def test_missing_values_filled(self):
        x, p, n = self.check(table(V3=np.nan)); self.assertEqual(p, []); self.assertTrue(n); self.assertEqual(x.V3[0], MED["V3"])
    def test_invalid_numbers(self):
        for bad in ["abc", np.inf]:
            _, p, _ = self.check(table(V5=bad)); self.assertTrue(any("V5" in m for m in p), bad)
    def test_negative_amount(self):
        _, p, _ = self.check(table(Amount=-1.0)); self.assertTrue(any("Amount" in m and "negative" in m for m in p))
    def test_missing_columns(self):
        _, p, _ = self.check(table().drop(columns="V7")); self.assertIn("Missing columns: V7", p[0])
    def test_extra_columns(self):
        x, p, _ = self.check(table().assign(Notes="x", Class=0)); self.assertEqual(p, []); self.assertEqual(list(x.columns), core.MODEL_COLS)
    def test_empty_csv(self):
        for text in ["", "V1,V2,Amount\n"]:
            x, p, _ = self.check(core.parse_csv(io.StringIO(text))); self.assertIsNone(x); self.assertIn("empty", p[0])
    def test_multiple_rows(self):
        x, _, _ = self.check(pd.concat([FRAUD, LEGIT])); r = core.screen(MODEL, CFG, x); self.assertEqual(len(r), len(SAMPLES))
        self.assertTrue((r.Risk.iloc[:len(FRAUD)] == "High").all() and (r.Risk.iloc[len(FRAUD):] == "Low").all())
    def test_labels_follow_threshold(self):
        s = np.array([0.0, CFG["threshold"] - 1e-9, CFG["threshold"], 1.0])
        self.assertEqual([core.label(p, CFG) for p in s], ["Likely Legitimate", "Likely Legitimate", "Likely Fraud", "Likely Fraud"])
    def test_risk_boundaries(self):
        lo, hi = CFG["medium_from"], CFG["high_from"]
        self.assertEqual([core.risk_level(p, CFG) for p in [np.nextafter(lo, 0), lo, np.nextafter(hi, 0), hi]], ["Low", "Medium", "Medium", "High"])
    def test_feature_order_and_config(self):
        self.assertEqual(list(MODEL.feature_names_in_), core.MODEL_COLS)
        self.assertLessEqual(CFG["medium_from"], CFG["threshold"]); self.assertLessEqual(CFG["threshold"], CFG["high_from"])
    def test_metrics_json_consistent(self):
        T = METRICS["test"]; self.assertEqual(METRICS["split"], {"train": 226980, "test": 56746, "seed": 649})
        self.assertEqual(T["TP"] + T["FP"] + T["FN"] + T["TN"], 56746)
        self.assertAlmostEqual(T["Precision"], T["TP"] / (T["TP"] + T["FP"])); self.assertAlmostEqual(T["Recall"], T["TP"] / (T["TP"] + T["FN"]))
        self.assertAlmostEqual(T["F1"], 2 * T["Precision"] * T["Recall"] / (T["Precision"] + T["Recall"]))
        self.assertEqual(METRICS["model"], "Random Forest (SMOTE)"); self.assertNotIn(round(CFG["threshold"], 4), (0.6733, 0.7151))  # old experiments
    def test_no_smote_in_saved_pipeline(self):
        self.assertEqual([s[0] for s in MODEL.steps], ["prep", "model"])   # SMOTE is training-only and not stored
    def test_inference_does_not_change_files(self):
        h = lambda: [hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ["fraud_model.pkl", "metrics.json", "threshold_config.json"]]
        before = h(); x, _, _ = self.check(pd.concat([FRAUD, LEGIT])); core.screen(MODEL, CFG, x); self.assertEqual(before, h())
    def test_negative_time_rejected(self):
        _, p, _ = self.check(table(Time=-5.0)); self.assertTrue(any("Time" in m for m in p))
    @unittest.skipUnless(DATA.exists(), "dataset not present")
    def test_saved_model_reproduces_reported_test_metrics(self):
        from sklearn import metrics as m
        te = test_part(); s = MODEL.predict_proba(te[core.MODEL_COLS])[:, 1]; pred = s >= CFG["threshold"]; T = METRICS["test"]
        tn, fp, fn, tp = m.confusion_matrix(te.Class, pred).ravel(); self.assertEqual((tp, fp, fn, tn), (T["TP"], T["FP"], T["FN"], T["TN"]))
        self.assertAlmostEqual(m.average_precision_score(te.Class, s), T["PR_AUC"], places=10); self.assertAlmostEqual(m.roc_auc_score(te.Class, s), T["ROC_AUC"], places=10)
    @unittest.skipUnless(DATA.exists(), "dataset not present")
    def test_memo_scenarios_match_dataset_and_model(self):
        te = test_part(); kinds = {s["kind"]: s for s in METRICS["scenarios"]}; self.assertEqual(set(kinds), {"True Positive", "False Positive", "False Negative"})
        for s in kinds.values():
            row = te.loc[[s["row"]]]; p = float(MODEL.predict_proba(row[core.MODEL_COLS])[0, 1])
            self.assertAlmostEqual(p, s["score"], places=10); self.assertEqual(int(row.Class.iloc[0]), s["actual"])
            self.assertEqual(core.risk_level(p, CFG), s["risk"]); self.assertEqual(int(core.label(p, CFG) == "Likely Fraud"), s["pred"])
        self.assertEqual((kinds["True Positive"]["actual"], kinds["True Positive"]["pred"], kinds["False Positive"]["actual"], kinds["False Positive"]["pred"], kinds["False Negative"]["actual"], kinds["False Negative"]["pred"]), (1, 1, 0, 1, 1, 0))
        fn = kinds["False Negative"]; self.assertLess(fn["score"], CFG["threshold"]); self.assertGreaterEqual(fn["score"], CFG["medium_from"])  # below the fraud cut-off, yet Medium band
    def test_model_file_missing(self):
        with tempfile.TemporaryDirectory() as d:
            for f in HERE.glob("*.json"): shutil.copy(f, d)
            with self.assertRaisesRegex(core.ArtifactError, "fraud_model.pkl"): core.load_artifacts(d)
    def test_threshold_file_missing(self):  # preprocessing is stored inside fraud_model.pkl, so there is no separate scaler file
        with tempfile.TemporaryDirectory() as d:
            for f in ["fraud_model.pkl", "metrics.json"]: shutil.copy(HERE / f, d)
            with self.assertRaisesRegex(core.ArtifactError, "threshold_config.json"): core.load_artifacts(d)

class AppRuns(unittest.TestCase):
    def analyze(self, example):
        a = AppTest.from_file(str(HERE / "app.py"), default_timeout=60).run()
        a.selectbox[0].select(example).run(); a.button[0].click().run(); self.assertFalse(a.exception); return a
    def test_app_high_and_low(self):
        a = self.analyze("Known fraud example 1 (dataset example)"); self.assertTrue(any("High risk" in e.value for e in a.error))
        a = self.analyze("Known legitimate example 1 (dataset example)"); self.assertTrue(any("Low risk" in s.value for s in a.success))
    def test_app_invalid_csv_shows_error_not_crash(self):
        csv = pd.concat([FRAUD, LEGIT]).drop(columns="V9").to_csv(index=False)
        code = f"import io, runpy, streamlit as st\nst.file_uploader = lambda *a, **k: io.StringIO({csv!r})\nrunpy.run_path({str(HERE / 'app.py')!r}, run_name='__main__')"
        a = AppTest.from_string(code, default_timeout=60).run(); self.assertFalse(a.exception); self.assertTrue(any("Missing columns: V9" in e.value for e in a.error)); self.assertEqual(len(a.dataframe), 0)
    def test_app_batch_upload(self):
        csv = pd.concat([FRAUD, LEGIT]).assign(Extra=1).to_csv(index=False)
        code = f"import io, runpy, streamlit as st\nst.file_uploader = lambda *a, **k: io.StringIO({csv!r})\nrunpy.run_path({str(HERE / 'app.py')!r}, run_name='__main__')"
        a = AppTest.from_string(code, default_timeout=60).run(); self.assertFalse(a.exception); self.assertFalse(a.error)
        self.assertEqual(len(a.dataframe[0].value), len(SAMPLES))
        self.assertTrue({"FraudScore", "Risk", "Prediction"} <= set(a.dataframe[0].value.columns))

if __name__ == "__main__": unittest.main(verbosity=1)
