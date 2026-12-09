# ChurnIQ

ChurnIQ is a local customer churn scoring workspace built with Streamlit, scikit-learn, and SQLite. It supports individual scoring, CSV batch scoring, model validation and retraining, feature attributions, and a persisted scoring history.

## Start the application

Python 3.12 is recommended for local development and Streamlit Community Cloud.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The first start trains and saves a reproducible logistic-regression pipeline using generated **synthetic demo data**. The interface labels this model as synthetic and warns that its scores are illustrative, not operational estimates. Train on representative, labeled customer data in **Model & data** before interpreting real-world scores.

`models/` and `data/` are created automatically when the app first starts. They are ignored by Git because the model and customer scoring history are generated or supplied locally.

## Run it in VS Code

1. Open the `ChurnIQ` folder in VS Code.
2. Open **Terminal → New Terminal** and run:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

3. Open the `http://localhost:8501` link printed in the terminal. The left navigation opens the Overview, Customers, Batch scoring, Model & data, and History pages.

## Use ChurnIQ

- On first launch, the app creates a synthetic demo pipeline. Treat its scores and holdout metrics as examples only.
- For real evaluation, open **Model & data**, upload labeled customer history using the documented columns, then train and save a model. Training uses an 80/20 stratified holdout.
- To score a person, open **Customers**, enter the profile, and calculate risk. The result and its feature attributions are saved in local history.
- For multiple customers, open **Batch scoring**, download the header-only CSV template, fill it with complete valid rows, upload it, and choose **Score and save batch**. Download the resulting CSV or inspect the run in **History**.
- In **History**, select a run and customer to see the saved input profile and explanation.

## Push to GitHub and deploy

This repository keeps the Streamlit app in the `ChurnIQ/` subfolder. On Streamlit Community Cloud, select the GitHub repository, branch `main`, and entrypoint `ChurnIQ/app.py`; select Python 3.12 and add this in the app's Secrets field:

```toml
CHURNIQ_PUBLIC_DEMO = "true"
```

Public-demo mode permits individual example scoring but does not save those scores; it disables batch uploads, model training, and shared history. Use synthetic/example profiles only. The repository-level Streamlit configuration is in `../.streamlit/config.toml` and requirements are beside this app in `requirements.txt`.

**Hosting limitation:** this app has no authentication or tenant isolation and is not for real customer data or operational decisions. Streamlit's local filesystem is not durable hosted storage. For real deployments, add authentication, isolated and persistent storage, and suitable data controls.

## Workflows

- **Overview:** see persisted score counts, risk bands, recent high-risk records, and held-out model metrics. Customer metrics remain empty until scoring records exist.
- **Customers:** enter one customer profile, calculate a churn probability, view the risk band, and inspect feature-level attributions.
- **Batch scoring:** download an input template, upload a CSV (up to 50,000 rows), validate required fields and values, score, persist the run, and download scored results. Missing values, invalid numbers, unsupported categories, and non-binary `SeniorCitizen` values are rejected before scoring.
- **Model & data:** review holdout ROC AUC, accuracy, precision, recall, and F1; upload labeled CSV data to train and save a replacement pipeline using an 80/20 stratified holdout.
- **History:** inspect saved runs, the model version used, customer inputs, risk scores, and explanation values.

## CSV schema

Scoring data needs these columns:

| Column | Type | Accepted values |
|---|---|---|
| `tenure` | number | Months |
| `MonthlyCharges` | number | Monthly amount |
| `TotalCharges` | number | Total amount |
| `SeniorCitizen` | number | 0 or 1 |
| `Contract` | category | Month-to-month, One year, Two year |
| `InternetService` | category | Fiber optic, DSL, No |
| `PaymentMethod` | category | Electronic check, Credit card, Bank transfer, Mailed check |
| `PaperlessBilling` | category | Yes, No |
| `Dependents` | category | Yes, No |
| `TechSupport` | category | Yes, No, No internet service |
| `OnlineSecurity` | category | Yes, No, No internet service |

`customerID` is optional. For training, include `Churn` with binary values (`0`/`1`, `No`/`Yes`, or `false`/`true`); training requires at least 30 complete records and both labels.

## Model and explanations

The saved artifact is a fitted scikit-learn pipeline containing preprocessing and balanced logistic regression. Validation measures are computed from a stratified holdout and saved with the pipeline. The app shows the training source, sample counts, model version, and validation time.

Feature explanations are exact linear attributions for the logistic model, calculated as coefficient times the difference between a transformed input and the transformed training-background mean. They are shown in log-odds space, grouped by original input field, under an independent-feature assumption. These values explain the model output; they do not establish causality.

The UI groups probabilities into **High** (65% or higher), **Medium** (35% to under 65%), and **Low** (under 35%). These are display bands, not calibrated business decision thresholds.

## Persistence and privacy

The trained model is saved at `models/churn_pipeline.joblib`; scoring runs and row-level predictions, inputs, and attributions are stored in `data/churniq.sqlite3`. Both are local files beside `app.py`. No hosted API or external database is used. Avoid putting sensitive customer data in an unmanaged local workspace. Back up or remove these files using your normal data-handling process.

## Known scope

This is a single-user local application. It does not provide authentication, access control, hosted deployment, drift monitoring, or production model governance. It does not claim that demo-model scores generalize to real customers.
