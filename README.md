# Water Quality Prediction and Analysis

**VOIS AICTE Internship Final Major Project (Batch 2: 2026–2027)**

An end-to-end Machine Learning web application built with **Python**, **Scikit-learn**, **Flask**, and **React** to analyze water quality measurements and predict whether water is **Potable (`1`)** or **Non-Potable (`0`)** using the official `water_potability.csv` dataset.

> **Educational Disclaimer:** This project is an educational Machine Learning screening tool only. It does **not** measure biological pathogens or heavy metals and is **not** a substitute for certified government or laboratory water testing.

---

## Key Features

- **5-Page Responsive React Dashboard (Light White & Blue Theme, Sidebar Navigation):**
  1. **Home / Dashboard:** Project overview, total/potable/non-potable sample counts, pH WHO zone breakdown, pH histogram, and class-wise parameter statistics.
  2. **Water Quality Prediction:** Interactive 9-parameter form (`pH`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic Carbon`, `Trihalomethanes`, `Turbidity`) with input validation, real dataset sample presets, live `.pkl` model prediction, probabilities, and a parameter-by-parameter explanation.
  3. **Data Analysis:** Live EDA computed from `water_potability.csv`, including missing values analysis, duplicate check (`0` duplicates), potability distribution, interactive 10×10 Pearson correlation heatmap, feature distribution charts, and descriptive statistics.
  4. **Model Performance:** Real stratified test-set metrics (**Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**), side-by-side **Confusion Matrices**, feature importance chart, and classification reports for **Logistic Regression**, **Decision Tree**, and **Random Forest**.
  5. **About Project:** Problem statement, objectives, technology stack, future scope, and honest limitations.

- **Leak-Free Machine Learning Pipeline:**
  - Stratified 80/20 Train-Test split (`2,620` train / `656` test, `random_state=42`).
  - **Median Imputation** (`SimpleImputer(strategy="median")`) and **StandardScaler** encapsulated inside Scikit-learn `Pipeline` objects fitted strictly on `X_train` to prevent data leakage.
  - Best performing model (**Random Forest**) saved to `backend/models/best_water_quality_model.pkl`.

---

## Project Structure

```text
water Quality prediction-m/
├── backend/
│   ├── __init__.py
│   ├── app.py                              # Flask REST API + static React serving
│   ├── ml_utils.py                         # Pipeline builder, live EDA, model evaluation & explanations
│   ├── train_model.py                      # Trains 3 models, evaluates on test split, saves .pkl
│   └── models/
│       ├── best_water_quality_model.pkl    # Saved best Scikit-learn pipeline (Random Forest)
│       └── model_evaluation.json           # Actual test-set metrics & confusion matrices
├── dataset/
│   └── water_potability.csv                # Official VOIS dataset (3,276 rows x 10 columns)
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── index.css
│       ├── main.jsx
│       ├── api/client.js
│       ├── components/
│       │   ├── DisclaimerBanner.jsx
│       │   ├── Sidebar.jsx
│       │   └── StatCard.jsx
│       └── pages/
│           ├── HomeDashboard.jsx
│           ├── PredictionPage.jsx
│           ├── DataAnalysisPage.jsx
│           ├── ModelPerformancePage.jsx
│           └── AboutProjectPage.jsx
├── notebooks/
│   └── Water_Quality_Prediction.ipynb      # Executed Jupyter Notebook with charts & evaluation
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Actual Model Performance (Stratified 20% Test Set = 656 Samples)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Saved Best `.pkl`)* | **0.6631** | **0.5837** | **0.4766** | **0.5247** | **0.6721** |
| Decision Tree | 0.6082 | 0.4974 | 0.3789 | 0.4302 | 0.6062 |
| Logistic Regression | 0.5244 | 0.4146 | 0.5312 | 0.4658 | 0.5474 |

---

## Setup & Running Instructions

### 1. Install Python Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Train Models & Generate `.pkl` Artifact
```bash
python backend/train_model.py
```

### 3. Run the Backend (Flask API)
```bash
python backend/app.py
```
The Flask server runs at `http://127.0.0.1:5000`.

### 4. Run the Frontend (React + Vite)
In a new terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests directly to Flask (`http://127.0.0.1:5000`).

*(Optional Production Mode)*: Run `npm run build` inside `frontend/`, then start only `python backend/app.py` and visit `http://127.0.0.1:5000`.

### 5. Open the Jupyter Notebook
```bash
jupyter notebook notebooks/Water_Quality_Prediction.ipynb
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health and loaded `.pkl` model status |
| `GET` | `/api/dashboard` | Dataset totals, pH zones, class comparisons, best model stats |
| `GET` | `/api/analysis` | Missing values, duplicates, correlation matrix, distributions, summary stats |
| `GET` | `/api/models` | Real test-set metrics, confusion matrices, feature importances, reports |
| `GET` | `/api/samples` | Real complete potable/non-potable rows from `water_potability.csv` |
| `POST` | `/api/predict` | Validates all 9 features and returns trained model prediction + explanation |
