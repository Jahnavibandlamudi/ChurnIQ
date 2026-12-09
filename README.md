# ChurnIQ

ChurnIQ is a Streamlit customer-churn scoring demo powered by a scikit-learn logistic-regression pipeline. The implemented app lives in [`ChurnIQ/`](ChurnIQ/); this repository does not contain the React/FastAPI stack described in older versions of this README.

## What is implemented

- Individual churn scoring with low, medium, and high display bands.
- CSV batch scoring, input validation, and downloadable scored output (local mode).
- Labeled CSV model training with a stratified 80/20 holdout and saved pipeline (local mode).
- Exact linear-model feature attributions in log-odds space, grouped by input field. These explain the fitted model and do not establish causality.
- Local SQLite scoring history (local mode).
- Reproducible synthetic demo data when no trained model exists. Synthetic metrics and predictions are illustrative only.
- Public-demo mode that disables batch uploads, training, and shared history writes.

## Run locally (VS Code or PowerShell)

Use Python 3.12 for a predictable install:

```powershell
cd ChurnIQ
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. On first start the app creates its synthetic demo pipeline. Use **Model & data** to evaluate and save a pipeline trained on your own labeled data. See [`ChurnIQ/README.md`](ChurnIQ/README.md) for the CSV columns and detailed local workflow.

## Deploy to Streamlit Community Cloud

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and choose **Create app**.
2. Select repository `Jahnavibandlamudi/ChurnIQ`, branch `main`, and entrypoint `ChurnIQ/app.py`.
3. In **Advanced settings**, choose Python 3.12.
4. Add this value in the app's **Secrets** field:

   ```toml
   CHURNIQ_PUBLIC_DEMO = "true"
   ```

5. Deploy. Confirm the app opens and shows the public-demo notice before sharing its URL.

Public-demo mode lets visitors try individual example profiles. It does not persist visitor scores, and it disables CSV uploads, model training, and saved history. Use synthetic/example inputs only. The app has no sign-in or tenant isolation and is not intended for real customer data or production decisions. Streamlit-hosted local files are not a durable database; local SQLite history is for a local, single-user run.

The app requirements are in [`ChurnIQ/requirements.txt`](ChurnIQ/requirements.txt). Streamlit Community Cloud supports entrypoints in a repository subdirectory; keep its `.streamlit/config.toml` at the repository root.

## Repository layout

```text
.
├── .streamlit/config.toml   # repository-level Streamlit configuration
├── README.md
└── ChurnIQ/
    ├── app.py
    ├── requirements.txt
    └── README.md
```

Generated models, local databases, virtual environments, and Streamlit secrets are excluded by `.gitignore`.
