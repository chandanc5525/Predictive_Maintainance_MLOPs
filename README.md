# Coal Mine Predictive Maintenance — MLOps

An end-to-end machine learning system that predicts whether coal mine conveyor equipment (idlers/bearings) is likely to fail within the next **7 days**, based on vibration, acoustic, thermal, and operational sensor readings. The project covers the full lifecycle — data ingestion, preprocessing, AutoML model training and evaluation — and ships the trained model behind a **FastAPI** backend with a **Streamlit** frontend for interactive and batch predictions.

## Features

- **Automated ML pipeline** — ingestion → preprocessing → AutoML training → evaluation, orchestrated end-to-end by `main.py`.
- **AutoML model selection** using [FLAML](https://microsoft.github.io/FLAML/), searching across LightGBM, XGBoost, Random Forest, Extra Trees, and L1-regularized Logistic Regression.
- **Robust preprocessing** — median/most-frequent imputation, standard scaling, one-hot encoding, and **SMOTE** oversampling to handle class imbalance on the (rare) failure class.
- **FastAPI backend** exposing health, feature metadata, model info, single-record, and batch (CSV) prediction endpoints, with interactive Swagger docs.
- **Streamlit frontend** with a dashboard, a single-prediction form, a batch CSV upload/predict/download flow, and a model information page.
- **Experiment artifacts** — trained model, fitted transformer, and evaluation metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) are all persisted to disk.

## Project Structure

```
Predictive_Maintainance_MLOPs/
├── app/
│   ├── backend/
│   │   ├── main.py            # FastAPI app and routes
│   │   ├── schemas.py         # Pydantic request/response models
│   │   └── services.py        # Model/transformer loading & inference logic
│   ├── frontend/
│   │   ├── streamlit_app.py   # Streamlit UI (dashboard, predict, batch, model info)
│   │   └── api_client.py      # Thin HTTP client used by the Streamlit app
│   ├── config.py              # App-level paths & API settings
│   └── requirements.txt       # Dependencies for running the app
├── data/
│   ├── raw/                   # Raw input dataset
│   └── processed/             # Ingested/validated dataset
├── models/
│   ├── best_model.pkl         # Best model selected by FLAML AutoML
│   ├── transformer.pkl        # Fitted preprocessing pipeline (+ feature metadata)
│   └── evaluation_metrics.json
├── src/
│   ├── data_ingestion.py      # Load & validate the raw dataset
│   ├── data_preprocesing.py   # Feature/target split, imputation, scaling, SMOTE
│   ├── model_builder.py       # FLAML AutoML training
│   ├── model_evaluator.py     # Metrics, confusion matrix, classification report
│   ├── model_predictor.py     # Inference on new raw records
│   └── utils.py                # Logging, directory, and (de)serialization helpers
├── config.py                  # Root-level pipeline configuration
├── main.py                    # Pipeline entry point
└── logs/                      # Rotating pipeline logs
```

## Tech Stack

| Layer            | Technology                                   |
|-------------------|-----------------------------------------------|
| Language          | Python 3.12                                   |
| AutoML            | FLAML (LightGBM, XGBoost, RF, Extra Trees, LR)|
| Preprocessing     | scikit-learn, imbalanced-learn (SMOTE)        |
| Backend API       | FastAPI, Pydantic, Uvicorn                    |
| Frontend          | Streamlit                                     |
| Data handling     | pandas, NumPy                                 |
| Experiment/versioning | DVC                                        |
| Logging           | Python `logging` (file + console)             |

## Dataset

The pipeline trains on `data/raw/preventative_maintainance_dataset.csv`, containing per-idler sensor and operational readings such as vibration (RMS, peak, kurtosis, crest factor, bearing-fault frequency amplitudes), bearing temperature, acoustic level, rotational speed, ambient conditions, conveyor load/belt speed/motor current, maintenance history, and seal/bearing condition. The target column is `failure_within_7_days` (binary).

Identifier/timestamp columns (`record_id`, `timestamp`, `mine_id`, `conveyor_id`, `idler_id`, `id`) are dropped automatically before training.

## Model Performance

The current `best_model.pkl` (evaluated on a held-out test split) achieves:

| Metric     | Score   |
|------------|---------|
| Accuracy   | 98.77%  |
| Precision  | 94.44%  |
| Recall     | 84.62%  |
| F1 Score   | 89.26%  |
| ROC-AUC    | 99.62%  |

Full metrics, including the confusion matrix and per-class classification report, are saved in `models/evaluation_metrics.json`.

## Getting Started

### Prerequisites

- Python 3.12+
- `pip` (or [`uv`](https://docs.astral.sh/uv/), since this repo ships a `uv.lock`)

### 1. Clone the repository

```bash
git clone https://github.com/chandanc5525/Predictive_Maintainance_MLOPs.git
cd Predictive_Maintainance_MLOPs
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# macOS/Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 3. Install dependencies (for the training pipeline)

```bash
pip install -r pyproject.toml   # or: pip install -e . / uv sync
```

> For running just the web application (backend + frontend), see **Step 10** below — it uses its own `app/requirements.txt`.

### 4. Run the training pipeline (optional)

Pretrained artifacts (`models/best_model.pkl`, `models/transformer.pkl`) are already included, but you can retrain from scratch:

```bash
python main.py
```

This will:
1. Ingest and validate the raw dataset.
2. Preprocess features (impute, scale, encode, SMOTE).
3. Train and select the best model via FLAML AutoML.
4. Evaluate the model and save metrics to `models/evaluation_metrics.json`.

Logs are written to `logs/project.log`.

### 10. Run the application

Open your VS Code terminal in the **project root**, not inside `app/`.

Install dependencies:

```bash
pip install -r app/requirements.txt
```

**Terminal 1 — Start FastAPI**

```bash
python -m uvicorn app.backend.main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

**Terminal 2 — Start Streamlit**

```bash
python -m streamlit run app/frontend/streamlit_app.py
```

Frontend: `http://localhost:8501`

> Both commands must be run from the project root so that the `app` package resolves correctly.

## API Endpoints

| Method | Endpoint          | Description                                              |
|--------|-------------------|------------------------------------------------------------|
| GET    | `/`               | API welcome message                                       |
| GET    | `/health`         | Health check — confirms model & transformer are loaded    |
| GET    | `/features`       | List of expected input features and their types           |
| GET    | `/model-info`     | Model type, transformer type, and feature list             |
| POST   | `/predict`        | Single-record prediction (JSON body: `{"features": {...}}`)|
| POST   | `/predict-batch`  | Batch prediction from an uploaded CSV file                 |

Interactive request/response schemas are available at `/docs` (Swagger UI) once the backend is running.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Chandan Chaudhari**
GitHub: [@chandanc5525](https://github.com/chandanc5525)


![alt text](<Coal Mine Predictive Maintenance Lifecycle-1.png>)


![alt text](<Coal Mine Machine Learning Lifecycle-2.png>)