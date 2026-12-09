# CHURNIQ – Customer Churn Prediction

CHURNIQ is a machine learning-based customer churn prediction platform that helps businesses identify customers who are likely to stop using their services.

The project uses customer information such as tenure, contract type, monthly charges, payment methods, and service subscriptions to predict churn probability.

Along with predicting churn, the platform provides customer analytics, model explanations using SHAP, and customer segmentation to help understand customer behaviour and identify customers who may need attention.

The project combines machine learning, data analytics, and full-stack development into one application.

## Features

- Predict whether a customer is likely to churn.
- Calculate individual customer churn probabilities.
- Classify customers into low, medium, and high-risk categories.
- Interactive dashboard with customer and churn analytics.
- Customer search, filtering, and detailed profiles.
- Batch predictions using CSV uploads.
- Download prediction results.
- Customer segmentation using K-Means clustering.
- Model explainability using SHAP.
- Feature importance analysis.
- Model comparison and performance evaluation.
- Prediction history.
- Rule-based customer retention recommendations.

## Tech Stack

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS
- shadcn/ui
- Framer Motion
- Recharts
- Axios

### Backend
- Python
- FastAPI
- Pandas
- NumPy
- SQLAlchemy
- SQLite

### Machine Learning
- Scikit-learn
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- SHAP
- K-Means Clustering
- Joblib

## Machine Learning Approach

The project follows an end-to-end machine learning workflow.

1. Collect and load the customer churn dataset.
2. Perform exploratory data analysis.
3. Handle missing values and duplicate records.
4. Encode categorical features and preprocess numerical features.
5. Split the dataset into training and testing sets.
6. Train multiple classification algorithms.
7. Evaluate and compare model performance.
8. Select the most suitable model.
9. Save the trained model for future predictions.
10. Integrate the model with FastAPI.
11. Display predictions and analytics through the React frontend.

### Algorithms Used

The following algorithms are implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

### Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

Model selection considers multiple evaluation metrics rather than accuracy alone.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to understand how different customer attributes influence the model's predictions.

It helps identify:

- Features that contribute most to customer churn.
- Factors increasing an individual customer's churn probability.
- Factors that decrease churn probability.
- Overall feature importance across the dataset.

This makes the predictions easier to interpret instead of treating the machine learning model as a black box.

SHAP explanations describe model behaviour and do not establish causation.

## Dataset

The project uses the IBM Telco Customer Churn dataset.

The dataset contains customer information, subscription details, billing information, and churn labels.

Some of the important features include:

- Customer ID
- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Internet Service
- Contract Type
- Payment Method
- Monthly Charges
- Total Charges
- Churn

The target variable is `Churn`, which indicates whether a customer has discontinued the service.

Dataset source and licensing information should be documented when the dataset is added to the project.

## Customer Segmentation

K-Means clustering is used to group customers based on their characteristics.

The segmentation helps identify different customer groups, such as:

- Customers with long-term subscriptions.
- High-value customers.
- Price-sensitive customers.
- Customers who may require additional attention.

These groups are interpreted using their cluster characteristics and are not predefined labels.

## Project Structure

```text
CHURNIQ/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── charts/
│   │   ├── hooks/
│   │   ├── services/
│   │   ├── types/
│   │   └── utils/
│   └── package.json
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── database/
│   │   ├── models/
│   │   ├── schemas/
│   │   └── services/
│   │
│   ├── ml/
│   │   ├── preprocessing.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   ├── explainability.py
│   │   └── segmentation.py
│   │
│   ├── tests/
│   └── requirements.txt
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb
│
├── data/
│   ├── raw/
│   └── processed/
│
├── artifacts/
│   ├── models/
│   ├── metrics/
│   └── plots/
│
├── docs/
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.11 or later
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/JahnaviBandlamudi/ChurnIQ.git

cd ChurnIQ
```

### 2. Backend setup

Navigate to the backend directory:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Download the IBM Telco Customer Churn dataset and place the CSV file in the project's configured raw data directory.

```text
data/raw/
```

### 4. Train the machine learning models

From the project root, run the training script using the command configured in the project.

```bash
python -m backend.ml.train
```

The training process performs preprocessing, trains the classification models, compares their performance, and saves the selected model.

### 5. Start the backend

From the backend directory:

```bash
uvicorn app.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 6. Frontend setup

Open another terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Frontend:

`http://localhost:5173`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check backend status |
| GET | `/api/dashboard/summary` | Dashboard statistics |
| GET | `/api/customers` | Retrieve customers |
| GET | `/api/customers/{id}` | Get customer details |
| POST | `/api/predict` | Predict customer churn |
| POST | `/api/predict/batch` | Perform batch predictions |
| POST | `/api/upload` | Upload customer dataset |
| GET | `/api/predictions` | View prediction history |
| GET | `/api/models` | View available models |
| GET | `/api/models/performance` | Model evaluation results |
| GET | `/api/models/feature-importance` | Feature importance |
| GET | `/api/models/shap-summary` | SHAP analysis |
| GET | `/api/segments` | Customer segmentation |
| GET | `/api/analytics/churn` | Churn analytics |
| GET | `/api/analytics/revenue` | Revenue analytics |

## Testing

Run backend tests:

```bash
pytest
```

Run frontend linting:

```bash
npm run lint
```

Create a production build:

```bash
npm run build
```

## Future Improvements

Some features that can be added in future versions include:

- Real-time customer behaviour analysis.
- Automated model retraining.
- Customer lifetime value prediction.
- Advanced customer recommendation systems.
- Model drift detection.
- Integration with CRM platforms.
- LLM-based customer insights.

## Learning Outcomes

Through this project, I aim to gain practical experience in:

- Data preprocessing and exploratory data analysis.
- Classification algorithms and model evaluation.
- Explainable Artificial Intelligence.
- Customer segmentation.
- REST API development using FastAPI.
- Frontend development using React and TypeScript.
- Database integration.
- Full-stack machine learning application development.
- Git and GitHub.

## Author

**Jahnavi Bandlamudi**

B.Tech – Computer Science and Engineering

GitHub: https://github.com/JahnaviBandlamudi

## License

This project is developed for educational and portfolio purposes.
