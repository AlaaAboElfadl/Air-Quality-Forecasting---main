# Air Quality Forecasting

Pattern analysis and pollution prediction using US EPA air quality data. The project explores historical pollution patterns across US states and cities, analyzes air quality trends, and builds machine learning models to forecast the ozone Air Quality Index (**O3 AQI**).

## Dataset

- **Source:** [US Pollution Data (EPA), Kaggle](https://www.kaggle.com/datasets/sogun3/uspollution/data)
- **Pollutants:** NO2, O3, SO2, CO (daily mean, max value, max hour, AQI)
- **Original Sample:** 70,922 daily records, 37 stations, 29 states, 2010–2015
- **Target:** `O3 AQI`

## Project Structure

```text
Air-Quality-Forecasting/
│
├── app/
│   └── app.py                       # Interactive Streamlit dashboard
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── final/
│
├── docs
│   └── air_quality_forecasting_qr.png
│  
│  
├── models/
│   └── streamlit_artifacts/
│       └── supervised_models.joblib
│
├── notebooks/
│   ├── data_understanding.ipynb
│   ├── data_cleaning.ipynb
│   ├── EDA.ipynb
│   ├── ml_preprocessing.ipynb
│   ├── supervised_learning.ipynb
│   └── unsupervised_learning.ipynb
│
├── results/
│   ├── supervised/
│   └── ...
│
├── reports/
│   └── unsupervised/
│
├── requirements.txt       # List of required Python libraries and dependencies
├── RUNNING.md             # Instructions for installing dependencies and running the dashboard
├── .gitignore             # Specifies files and folders excluded from Git tracking
└── README.md              # Project overview, workflow, results, and documentation
```

## Getting Started

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/AlaaAboElfadl/Air-Quality-Forecasting---main.git
cd Air-Quality-Forecasting---main
git lfs pull
pip install -r requirements.txt
```

For detailed instructions on running the dashboard, see [RUNNING.md](RUNNING.md).

> **Note:** `requirements.txt` pins the Streamlit dashboard dependencies. Re-running the Jupyter notebooks also requires `matplotlib`, `seaborn`, `statsmodels`, and `geopy`.

The full Kaggle dataset is not stored in the repository. The sampled and processed datasets are included.

## Project Workflow

| # | Notebook | Purpose |
|---|---|---|
| 1 | `data_understanding` | Explore the original dataset |
| 2 | `data_cleaning` | Clean missing and invalid values |
| 3 | `EDA` | Analyze pollution trends and patterns |
| 4 | `ml_preprocessing` | Feature engineering and data splitting |
| 5 | `supervised_learning` | Train and evaluate forecasting models |
| 6 | `unsupervised_learning` | Discover pollution patterns using clustering |

## Model-Ready Data (`data/final/`)

| File | Description |
|---|---|
| `X_train`, `X_val`, `X_test` | Standardized model input features (25 cols; `Region_le` is dropped in `supervised_learning.ipynb`, leaving 24) |
| `y_train`, `y_val`, `y_test` | Target variable (`O3 AQI`) |

**Chronological Split:**
- Training: 2010–2013
- Validation: 2014
- Testing: 2015

**Features:** Lag values (1, 7, 30 days) and 7-day rolling mean/std for O3, NO2, SO2, and CO (20 historical features), plus `Month`, `Year`, `area_type_le`, and `Season_le` (24 features used for supervised modeling after dropping `Region_le`).

**Preprocessing Notes:**
- Same-day pollutant columns must not be used as input features to avoid data leakage.
- Scalers, encoders, and imputers are fitted on the training set only.

## Project Components

### 1. Data Analysis & Preprocessing 

- Data cleaning and missing-value handling.
- EDA and pollution pattern analysis.
- Feature engineering for machine learning.

### 2. Supervised Learning 

- Regression models for O3 AQI forecasting.
- Model comparison and evaluation using chronological data splits.

### 3. Unsupervised Learning 

- KMeans for discovering historical pollution patterns.
- Elbow Method and Silhouette Score for cluster selection.
- DBSCAN for identifying dense groups and potential anomalies.

## Results

Project outputs are stored in `results/` and `reports/`, including model comparisons, test predictions, cluster profiles, and DBSCAN results.

## Streamlit Dashboard

An interactive Streamlit dashboard that brings together the project's data analysis, machine learning models, and air quality forecasting results.

### Dashboard Pages

- **Air Quality Overview:** Provides a general overview of the dataset and project insights.
- **Exploratory Data Analysis:** Visualizes pollution distributions, trends, and relationships between pollutants.
- **Supervised Learning:** Presents supervised learning results and model-related analysis.
- **Unsupervised Learning:** Explores historical pollution patterns using KMeans clustering and DBSCAN anomaly detection.
- **Model Performance:** Evaluates and compares Random Forest, XGBoost, and Gradient Boosting models using the 2015 test dataset.
- **AQI Forecasting:** Allows users to generate O3 AQI predictions using two modes:
  - **Test Sample:** Select a sample from the 2015 test dataset and compare predicted values with actual O3 AQI.
  - **Manual Input:** Modify the 24 model features manually (standardized z-scores for lag/rolling/`Year`, raw `Month`, and encoded `area_type_le`/`Season_le`) and generate predictions.

### Live Dashboard

Explore the interactive Air Quality Forecasting Dashboard online.

[Open Dashboard](https://air-quality-forecasting-u3zastbqjun4ctf8pd4yqt.streamlit.app/)

Scan the QR code to access the dashboard:

<p align="center">
  <img src="docs/air_quality_forecasting_qr.png" width="250" alt="Air Quality Dashboard QR Code">
</p>


### Forecasting Features

- Predicted vs. actual O3 AQI comparison.
- Absolute prediction error.
- Comparison between the three trained models.
- AQI category interpretation for predicted values.

## Limitations

- Only 1–3 monitoring stations per state.
- Urban/Rural classification relies on `Not in a city`, with only 3 non-city stations.
- No weather variables are available.
- Clustering identifies pollution behavior patterns, not geographic regions.
- DBSCAN is applied to a sample of the dataset.
- Manual forecasting uses historical feature inputs and does not automatically generate future time-series features.