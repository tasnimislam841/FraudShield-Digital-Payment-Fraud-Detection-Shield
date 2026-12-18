# FraudShield  – Digital Payment Fraud Detection Shield

**Track D – Imbalanced Classification**

FraudShield AI is an academic transaction risk-screening application built using the ULB Credit Card Fraud Detection dataset. It compares machine learning approaches for highly imbalanced fraud detection and provides individual and batch transaction screening.

## Live Application

**Streamlit App:** [Open FraudShield AI](https://fraudshield-digital-payment-fraud-detection-shield-adcbrsbqyca.streamlit.app/)

The application is hosted on Streamlit Community Cloud. It is an academic prototype, not a production banking fraud-prevention system.

## Business Problem

Fraud represents approximately 0.17% of transactions in the original dataset. Because legitimate transactions heavily outnumber fraudulent ones, accuracy alone is misleading.

Models were evaluated using precision, recall, F1-score, PR-AUC and ROC-AUC to assess fraud detection performance.

## Dataset

**Source:** ULB Machine Learning Group – Credit Card Fraud Detection (Kaggle: `mlg-ulb/creditcardfraud`; Dal Pozzolo et al., 2015).

The original dataset contains 284,807 transactions and 492 fraud cases. Its columns are:

- `Time`
- `V1`–`V28` (anonymised PCA-transformed features)
- `Amount`
- `Class` (fraud or legitimate)

The dataset CSV files are hosted on Google Drive because of their large file sizes and are not committed to this GitHub repository.

### Dataset Downloads

| File | Description | Download |
|---|---|---|
| `original_dataset.csv` | Original transaction dataset | [Download original dataset](https://drive.google.com/file/d/1qugBA1KwdKPVgyAjmrRDvYGJHlj1OfYd/view?usp=sharing) |
| `cleaned_dataset.csv` | Preprocessed dataset after duplicate removal | [Download cleaned dataset](https://drive.google.com/file/d/1dZSZvnBFFO3mlXPigQZs5UqX3NXNEbhg/view?usp=sharing) |

Alternative source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

### Dataset Setup

1. Download `original_dataset.csv` from Google Drive or Kaggle.
2. Create a local folder named `Dataset` in the repository root.
3. Place the original CSV at `Dataset/original_dataset.csv`.
4. Run notebook 01 to perform preprocessing and generate the cleaned dataset.

Notebook 01 can also load a Kaggle copy or download and validate a public mirror, depending on the configured input source.

The local `Dataset/` folder is not part of the public GitHub repository.

## Project Workflow

The repository contains seven Jupyter notebooks:

1. `01_Data_Ingestion_Hygiene.ipynb`
2. `02_Exploratory_Data_Analysis.ipynb`
3. `03_Feature_Engineering_Splitting.ipynb`
4. `04_Baseline_Model.ipynb`
5. `05_Algorithm_Comparison.ipynb`
6. `06_Model_Tuning_Evaluation.ipynb`
7. `07_Supplementary_Checks.ipynb`

Run notebooks 01–06 in numerical order. Notebook 07 contains supplementary checks, including Time ablation and a no-SMOTE alternative.

The final experiment uses duplicate removal, a stratified 80/20 train-test split (random seed 649), and 3-fold cross-validation within the training portion. Scaling and SMOTE are fitted inside the training folds only. The held-out test set is used once for final evaluation.

## Model Comparison

The following are 3-fold out-of-fold training scores, with each model evaluated at its best-F1 threshold.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Naive Bayes | 0.097 | 0.759 | 0.173 | 0.083 |
| Logistic Regression | 0.763 | 0.767 | 0.765 | 0.733 |
| Random Forest (class weight) | 0.856 | 0.802 | 0.828 | 0.794 |
| Isolation Forest | 0.304 | 0.270 | 0.286 | 0.173 |

## Final Model and Test Results

The final selected model is **Random Forest with SMOTE**, selected in notebook 06 using out-of-fold PR-AUC.

| Metric | Final test result |
|---|---:|
| Precision | 0.888 |
| Recall | 0.832 |
| F1-score | 0.859 |
| PR-AUC | 0.812 |
| ROC-AUC | 0.982 |
| Decision threshold | 0.757 |

The held-out test set contains 56,746 transactions, including 95 fraud cases.

**Confusion matrix:**

| | Predicted fraud | Predicted legitimate |
|---|---:|---:|
| Actual fraud | 79 | 16 |
| Actual legitimate | 10 | 56,641 |

The model scores are ranking/risk scores and are not calibrated probabilities.

## Application Features

- Individual transaction screening.
- Batch transaction screening using CSV upload.
- Fraud risk classification and model score.
- Downloadable batch prediction results.
- Model performance metrics.
- Input validation and error handling.

**Important:** `V1`–`V28` are anonymised PCA features. They do not represent directly interpretable customer or card information. The individual screening interface is intended for demonstration using dataset examples; practical deployment would require an upstream process to generate these features.

## Installation and Local Execution

Use Python 3.12.

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

Run automated tests:

```bash
python test_app.py
```

For notebook execution, install the additional dependencies:

```bash
pip install matplotlib seaborn scikit-learn imbalanced-learn jupyter
```

## Reports

- `Final_Project_Report.pdf` – Final project report.
- `Business_Analysis.pdf` – Business analysis and recommendations.

## Reproducibility

- Student ID: 0649.
- Random seed: `649`.
- Stratified train-test split: 80/20.
- Training set: 226,980 transactions.
- Test set: 56,746 transactions.
- Cross-validation: 3-fold stratified cross-validation within the training set.
- SMOTE and scaling are fitted inside training folds only.
- The held-out test set is used once for final evaluation.

**Environment used:** Python 3.12.3, scikit-learn 1.9.1, imbalanced-learn 0.14.2, pandas 3.0.6 and NumPy 2.5.4.

To reproduce the final experiment:

1. Download the original dataset.
2. Place it at `Dataset/original_dataset.csv` or configure notebook 01 to use the Kaggle dataset or supported mirror.
3. Run notebooks 01–06 in order from a fresh kernel.
4. Check the generated model and evaluation artifacts.

A clean rerun of notebook 06 reproduced `fraud_model.pkl`, `metrics.json` and `threshold_config.json` byte for byte on the original development machine.

**Automated tests:** Run `python test_app.py`. The project contains 24 tests. Two tests require `Dataset/cleaned_dataset.csv` and are skipped when that local file is absent.

## Limitations

- The dataset covers only two days of transactions.
- Most input features are anonymised PCA transformations.
- A random split may not represent future transaction patterns.
- The test set contains 95 fraud cases.
- The model has not been calibrated to produce real-world fraud probabilities.
- This is an academic prototype, not a production fraud-prevention system.

## Future Improvements

- Time-based validation.
- Probability calibration.
- Cost-sensitive threshold selection.
- Model monitoring and drift detection.
- Integration with a real transaction feature-generation pipeline.
