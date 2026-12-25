# 📊 NLP Twitter Sentiment Analytics Streamlit Portal

An end-to-end Natural Language Processing (NLP) repository for Twitter sentiment classification, featuring automated text preprocessing, multi-model evaluation, and an interactive Streamlit analytics dashboard.
Live link: [Twitter Sentiment Analysis WebApp](https://twitter-sentiment-analysis-nlp-app-dczxyfpffrd36bprjrc95a.streamlit.app/)  👈

---

## 📌 Repository Description

> **Short Description (for GitHub Repository Details):**  
> *An end-to-end NLP sentiment classification hub built with Python, Scikit-Learn, CatBoost, LightGBM, and Streamlit, featuring real-time & batch inference, hyperparameter inspection, and interactive dataset visualization.*

---

## ✨ Features

- **🎯 Single Input Prediction:** Real-time sentiment classification with probability breakdown and latency metrics.
- **📁 Batch Prediction Engine:** Bulk processing for uploaded CSV/text files with dynamic summary distribution and export options.
- **⚙️ Models & Parameters Inspector:** Detailed hyperparameter and performance metric comparisons across multiple trained classifiers.
- **📊 Training Dataset Explorer:** Secure, view-only exploration and statistical profiling of training datasets.
- **🔄 Robust Fallback Handling:** Built-in simulation mode ensures zero app crashes even if model checkpoints are unavailable.

---

## 🤖 Supported Model Architecture

| Classifier Model | Architecture | Checkpoint | Target Performance |
| :--- | :--- | :--- | :--- |
| **CatBoost Classifier** | Gradient Boosting on Decision Trees | `catboost_optimized_checkpoint.joblib` | High accuracy & fast GPU/CPU execution |
| **LightGBM Classifier** | Histogram-based Gradient Boosting | `lightgbm_optimized_checkpoint.joblib` | Lightweight & memory-efficient |
| **Random Forest** | Ensemble Bagging Decision Trees | `random_forest_optimized_checkpoint.joblib` | Robust performance on high-dim TF-IDF |
| **SGD Classifier** | Linear SVM / Logistic Loss via SGD | `sgd_optimized_checkpoint.joblib` | Ultra-fast baseline model |

---

## 🛠️ Tech Stack & Pipeline

- **Language:** Python 3.10+
- **Frontend Framework:** Streamlit
- **ML / NLP Libraries:** Scikit-Learn, CatBoost, LightGBM, Joblib, NumPy, Pandas
- **Vectorization:** TF-IDF Vectorizer (20,000 max features, sublinear scaling)
- **Target Classes:** `Positive`, `Negative`, `Neutral`, `Irrelevant`

---

## 📁 Repository Structure

```text
.
├── deployment.py               # Main Streamlit Web Application entry point
├── text_preprocessing.ipynb    # Data cleaning, normalization & TF-IDF pipeline
├── modelling.ipynb             # Model training, hyperparameter tuning & export
├── evaluation.ipynb            # Model comparison, confusion matrices & metrics
├── requirements.txt            # Dependency configuration for deployment
├── .gitignore                  # Git exclusion rules
├── Models/                     # Checkpoints directory (*.joblib)
└── Data/                       # Datasets directory (*.csv)
```

---

## 🚀 Quick Start & Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Yuvaraj-Dey-2006/twitter-sentiment-analysis-nlp-streamlit.git
cd twitter-sentiment-analysis-nlp-streamlit
```

### 2. Set Up Virtual Environment

```bash
python -m venv .venv

# On Windows:
.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit Web Application

```bash
streamlit run deployment.py
```

## 📚 Dataset Credits

The training and evaluation datasets used in this project are sourced from Kaggle:

- **Dataset Title:** [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
- **Author:** [passionate-nlp (`jp797498e`) on Kaggle](https://www.kaggle.com/jp797498e)

---

## 🛡️ License & Copyright Notice

All source code is released under the **MIT License**.  
*Note: Datasets and pre-trained checkpoints may be subject to third-party data licenses and copyright terms.*
