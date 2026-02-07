# AI Credit Scoring System

This project implements an AI-powered credit scoring system that evaluates loan applications using machine learning algorithms. The system follows best practices for fairness, transparency, and regulatory compliance.

## 📁 Project Structure

```
AI_Credit_Scoring/
├── data/                    # Dataset directory
├── credit_scoring.ipynb     # Main analysis notebook
├── app.py                   # Streamlit dashboard
├── model.pkl                # Trained model
├── scaler.pkl               # Feature scaler
└── README.md                # Project documentation
```

## 🛠️ Installation

1. Install Python from [python.org](https://python.org) (check "Add to PATH")
2. Install required libraries:

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn imbalanced-learn streamlit
```

## 📊 Dataset

The system uses credit data from either:
- "Give Me Some Credit" dataset (Kaggle)
- German Credit Dataset (for smaller, faster prototyping)

## 🚀 Usage

### 1. Analysis Notebook
Run the main analysis to train models:

```bash
jupyter notebook credit_scoring.ipynb
```

### 2. Interactive Dashboard
Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

## 🤖 Models Implemented

1. **Logistic Regression** - Baseline model
2. **Random Forest** - Ensemble method
3. **XGBoost** - Primary model (best performance)

## 📈 Key Features

- **Fairness Analysis**: Monitors for bias across sensitive attributes
- **Explainable AI**: SHAP values for model interpretability
- **Real-time Scoring**: Fast credit risk assessment
- **Regulatory Compliance**: Adheres to RBI Fair Practices Code and EU AI Act

## 🎯 Evaluation Metrics

- AUC Score (Area Under Curve)
- Precision, Recall, F1-Score
- Confusion Matrix
- Feature Importance Analysis

## 📊 Dashboard Features

- Real-time credit risk assessment
- Feature impact visualization
- Key insights and recommendations
- Fairness monitoring