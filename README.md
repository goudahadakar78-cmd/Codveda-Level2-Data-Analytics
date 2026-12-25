# Codveda Technologies - Level 2: All 3 Data Analytics Tasks

This project contains starter implementations for all three Level 2 tasks:
1. Regression Analysis
2. Time Series Analysis
3. Clustering Analysis (K-Means)

## Folder contents
- `task1_regression.py`
- `task2_time_series.py`
- `task3_kmeans.py`
- `datasets/` - three sample CSV datasets
- `requirements.txt`

## Setup
Open this folder in VS Code, then run in the terminal:

```bash
pip install -r requirements.txt
```

## Run each task
```bash
python task1_regression.py
python task2_time_series.py
python task3_kmeans.py
```

Each script creates an `outputs/` folder with graphs and, for Task 3, a CSV containing cluster labels.

## Important before internship submission
The CSV files included here are **sample demonstration datasets**, created so each program can run immediately. They are not claimed to be Codveda's official datasets. Replace them with the files in Codveda's `Data Set For Task` folder and update the `DATA_FILE`, column names, date frequency, and selected numeric features in the scripts as needed.

For Task 3, `optimal_k = 4` is set for the included sample data only. Inspect the Elbow Method plot and choose K for the official dataset. For Task 2, the example expects monthly observations and uses a 12-month seasonal period; adjust this if your official data has a different frequency.
