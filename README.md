# Daily Mood Classification System

## Overview

Daily Mood Classification System is a machine learning project that predicts daily mood into three classes: **Happy**, **Neutral**, and **Sad**. The project uses morning routine behavior, journaling notes, and weather-related features to build a practical end-to-end classification workflow.

This repository is prepared as a portfolio project for Junior AI Engineer / ML Ops roles, with emphasis on clean data handling, leakage-aware modeling, model evaluation, and reproducible project structure.

## Problem Statement

Daily mood can be influenced by behavioral and environmental factors such as sleep duration, exercise, meditation, breakfast type, journaling habits, work start time, and weather conditions. The goal of this project is to train a supervised machine learning model that classifies daily mood while avoiding data leakage from target-related variables.

## Dataset

The project supports the following datasets:

- `data/raw/Morning_Routine_Productivity_Dataset.csv`
- `data/raw/Morning_Routine_Productivity_Dataset_Augmented.csv`
- `data/processed/Morning_Routine_With_Weather.csv`

Main feature groups:

- Morning routine features: sleep duration, wake-up time, meditation, exercise, breakfast type, journaling, and work start time
- Journaling notes: basic NLP-derived features from daily text notes
- Weather features: temperature and precipitation signals
- Target variable: `Mood` with three classes: `Happy`, `Neutral`, and `Sad`

Note: `Productivity Score` is treated as a leakage-prone feature and is excluded from the final leakage-aware modeling experiment.

If the augmented dataset is not available locally, the notebook falls back to the original raw dataset.

## Key Features

- Data preprocessing and cleaning
- Data leakage detection and feature removal
- Feature engineering from morning routine behavior
- Basic NLP feature extraction from journaling notes
- Weather data integration
- Training and comparison of multiple ML models
- Cross-validation and hyperparameter tuning
- Evaluation using accuracy, macro F1-score, and confusion matrix
- Saving the best model with Joblib

## Methodology

1. Load and inspect the morning routine dataset.
2. Check data quality, missing values, feature types, and class distribution.
3. Detect leakage-prone variables, especially `Productivity Score`.
4. Engineer additional features from routine behavior and journaling notes.
5. Integrate weather data into the processed dataset.
6. Train multiple classification models.
7. Tune hyperparameters and compare models using validation metrics.
8. Evaluate the final model using test accuracy, macro F1-score, and confusion matrix.
9. Save the best model artifact for reuse.

## Model Training

Models explored in this project include:

- Logistic Regression
- Decision Tree
- Random Forest

The workflow also uses Scikit-learn pipelines to combine preprocessing, feature transformation, and model training in a reproducible way.

## Evaluation Metrics

The project focuses on metrics suitable for multi-class classification:

- Accuracy
- Macro F1-score
- Classification report
- Confusion matrix

Macro F1-score is especially important because it evaluates performance across all mood classes without being dominated by the majority class.

## Results

Best reported leakage-aware performance:

- Accuracy: **78.3%**
- Macro F1-score: **78.1%**

These results reflect a more realistic evaluation after identifying and removing leakage-prone features.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn
- Jupyter Notebook

## Project Structure

```text
daily-mood-classification/
  README.md
  requirements.txt
  .gitignore
  notebooks/
    daily_mood_classification.ipynb
  data/
    raw/
      Morning_Routine_Productivity_Dataset.csv
      Morning_Routine_Productivity_Dataset_Augmented.csv  # optional, add if available
    processed/
      Morning_Routine_With_Weather.csv
  models/
    best_mood_classifier.pkl
  reports/
    figures/
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/Wake0801/daily-mood-classification.git
cd daily-mood-classification
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook notebooks/daily_mood_classification.ipynb
```

The trained model is saved to:

```text
models/best_mood_classifier.pkl
```

## Author

**Wake0801**

GitHub: https://github.com/Wake0801/daily-mood-classification
