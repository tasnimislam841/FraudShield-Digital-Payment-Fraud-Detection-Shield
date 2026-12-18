# FraudShield  – Digital Payment Fraud Detection Shield

Track D (imbalanced classification): a transaction risk screener built on the ULB Credit Card Fraud dataset.

## Business problem

Fraud is about 0.17% of transactions. Accuracy is misleading, so models were judged on precision, recall, F1 and PR-AUC.

## Dataset

ULB Machine Learning Group, Credit Card Fraud Detection (Kaggle `mlg-ulb/creditcardfraud`; Dal Pozzolo et al., 2015).

The original dataset contains 284,807 transactions and 492 fraud cases, with columns `Time`, `V1–V28` (anonymised PCA features), `Amount`, and `Class`.

The CSV files are hosted on Google Drive because their sizes exceed GitHub's individual file upload limit.

### Download the datasets

| Dataset file | Description | Download |
|---|---|---|
| `original_dataset.csv` | Original ULB credit card fraud dataset | [Download original dataset](https://drive.google.com/file/d/1qugBA1KwdKPVgyAjmrRDvYGJHlj1OfYd/view?usp=sharing) |
| `cleaned_dataset.csv` | Preprocessed dataset after duplicate removal | [Download cleaned dataset](https://drive.google.com/file/d/1dZSZvnBFFO3mlXPigQZs5UqX3NXNEbhg/view?usp=sharing) |

**Alternative source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

### Dataset setup

1. Download `original_dataset.csv` from Google Drive or Kaggle.
2. Place it inside the `Dataset/` folder.
3. Rename it to `original_dataset.csv` if necessary.
4. Run notebook 01 to perform preprocessing and generate the cleaned dataset.

Notebook 01 can also load a local or Kaggle copy or download a public mirror and validate it.

The CSV files are not committed to this GitHub repository because of their large file sizes.

## Workflow

Notebooks in `Notebooks/` run in order 01 to 06. Notebook 07 is an optional supplementary check (Time ablation and a no-SMOTE alternative) that uses the training part only.

Duplicates removed, official stratified 80/20 split (seed 649), 3-fold cross-validation inside the training part with scaling and SMOTE refitted per fold, test set used once. The earlier 60/20/20 experiment is in `Archive_Original_60-20-20/` (not used).

## Model comparison (3-fold out-of-fold scores on the 80% training part, each at its best-F1 cut-off)

| **Model** | **Precision** | **Recall** | **F1** | **PR_AUC** |
|---|---:|---:|---:|---:|
| Naive Bayes | 0.097 | 0.759 | 0.173 | 0.083 |
| Logistic Regression | 0.763 | 0.767 | 0.765 | 0.733 |
| Random Forest (class weight) | 0.856 | 0.802 | 0.828 | 0.794 |
| Isolation Forest | 0.304 | 0.270 | 0.286 | 0.173 |

## Final model

The comparison table above uses a class-weighted Random Forest; the final model (Random Forest (SMOTE)) is chosen in notebook 06 by out-of-fold PR-AUC.

Random Forest (SMOTE), threshold 0.757. Final test results: precision 0.888, recall 0.832, F1 0.859, PR-AUC 0.812, ROC-AUC 0.982, using 95 fraud cases (TP 79, FP 10, FN 16, TN 56641). Scores are not calibrated probabilities.

## Install and run

Use Python 3.12.

```bash
pip install -r Deployment/requirements.txt
streamlit run Deployment/app.py
python Deployment/test_app.py
```

Notebooks also need:

```bash
pip install matplotlib seaborn scikit-learn imbalanced-learn jupyter
```

On Kaggle, attach `mlg-ulb/creditcardfraud` and run each notebook in order.

## Deploy

Push the folder to GitHub with `Deployment` at the top level, then create the app on share.streamlit.io with main file `Deployment/app.py` and Python 3.12.

**Deployment status: NOT deployed.** The app was only tested locally (24 automated tests). Add the public link here after the live app has been tested.

## Screenshots to capture

Notebook 01 validation output; EDA charts; comparison table; final test figure; app home, single-transaction result (high and low), batch result and performance tab.

## Limitations

Two days of data; anonymised features; random split; mirror copy of the data; test set has 95 fraud cases; Time exclusion supported only by a supplementary check with a mixed result (notebook 07); academic prototype.

## Future improvements

Time-based validation, calibration, cost-based thresholds, monitoring.

## Reports

- `Reports/Final_Project_Report.pdf`
- `Reports/Business_Analysis.pdf`
- `Reports/Model_Comparison.csv`

## Reproducibility (final experiment)

- Official stratified 80/20 split (226,980 train / 56,746 test), 3-fold stratified cross-validation inside the training part. SMOTE and scaling are fitted inside the training folds only. The test set is used once, in notebook 06.
- Environment used: Python 3.12.3, scikit-learn 1.9.1, imbalanced-learn 0.14.2, pandas 3.0.6, numpy 2.5.4 (notebooks need `pip install imbalanced-learn matplotlib seaborn jupyter` as well as `Deployment/requirements.txt`).
- Steps: download `original_dataset.csv` from the Google Drive link above and place it at `Dataset/original_dataset.csv` (or let notebook 01 download the mirror), then run notebooks 01 to 06 in order from a fresh kernel. Notebook 01 generates `Dataset/cleaned_dataset.csv`. A clean rerun of notebook 06 reproduced `fraud_model.pkl`, `metrics.json` and `threshold_config.json` byte for byte on the machine used.
- Tests: `python Deployment/test_app.py` (24 tests). Two of them need `Dataset/cleaned_dataset.csv` and are skipped when it is absent, as in the GitHub copy.

## App link: https://fraudshield-digital-payment-fraud-detection-shield-adcbrsbqyca.streamlit.app/
