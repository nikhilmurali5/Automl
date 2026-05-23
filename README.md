# AutoML Guardian: Explainable Model Validation System

A dataset-agnostic AutoML system that trains, evaluates, and validates ML models
with SHAP explainability and a Critic validation module. Built with Streamlit.

---

## Project Structure

```
automl_guardian/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md
└── backend/
    ├── __init__.py
    ├── data_loader.py      # CSV ingestion, size detection, memory optimization
    ├── preprocessing.py    # Problem detection, encoding, scaling pipelines
    ├── trainer.py          # Multi-model training, selection, SHAP computation
    ├── critic.py           # Model validation: thresholds, leakage, importance
    └── controller.py       # Pipeline orchestration and retrain logic
```

---

## Setup

### 1. Clone or download the project

```bash
cd automl_guardian
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` by default.

---

## Usage

1. Open the app in your browser.
2. In the **sidebar**, upload any CSV file.
3. Optionally enter the **target column** name (defaults to the last column).
4. Click **Run Pipeline**.
5. The dashboard populates with:
   - Dataset overview and data preview
   - Live pipeline stage indicators
   - Model metrics (F1 / Accuracy / ROC-AUC for classification; RMSE for regression)
   - Feature importance bar chart, SHAP beeswarm plot, confusion matrix
   - Explainability panel with per-feature contribution bars
   - Critic validation report (pass/fail per check)
   - Final Controller decision (APPROVED / RETRAIN)

---

## Large Dataset Handling

- Files **> 100 MB** are automatically sampled at 20% (min 500 rows).
- SHAP computation is limited to 100 rows regardless of dataset size.
- No external distributed frameworks required.

---

## Supported Problem Types

| Type           | Detection Logic                                     | Primary Metric |
|----------------|-----------------------------------------------------|----------------|
| Classification | Object target or <= 20 unique numeric values        | Weighted F1    |
| Regression     | Numeric target with > 20 unique values              | RMSE           |

---

## Models Trained

| Classification       | Regression          |
|----------------------|---------------------|
| Logistic Regression  | Ridge Regression    |
| Random Forest        | Random Forest       |
| XGBoost              | XGBoost             |

---

## Critic Validation Checks

| Check                        | Criteria                                                    |
|------------------------------|-------------------------------------------------------------|
| Performance Threshold        | F1 >= 0.50 (classification) or RMSE/std <= 2.0 (regression) |
| Feature Importance Validity  | At least 1 feature with non-zero SHAP importance            |
| Leakage Detection            | Flags feature names containing target-like keywords         |

If the model fails the critic, the Controller triggers one retrain with a
stronger XGBoost configuration. The final decision is APPROVED or RETRAIN.

---

## Deployment on Streamlit Cloud

1. Push the project to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your repository, set **main file** to `app.py`.
4. Streamlit Cloud will install `requirements.txt` automatically.
5. Click **Deploy**.

---

## Notes

- No hardcoded paths — all file I/O uses temporary files.
- All chart backgrounds match the dark theme automatically.
- The pipeline is fully stateless between runs; re-upload to reset.
