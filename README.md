# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using classification models, with a Streamlit web app for real-time predictions.

## 📌 Overview

Credit card fraud is a major issue for banks and payment platforms, and the biggest challenge is **class imbalance** — fraudulent transactions make up a tiny fraction of all transactions. This project builds and compares multiple classification models to detect fraud effectively, handling the imbalance using **SMOTE (Synthetic Minority Oversampling Technique)**.

## 🗂️ Project Structure

```
credit-card-fraud-detection/
├── dataset/                 # Raw transaction data (download separately, see below)
├── model/
│   ├── fraud_model.pkl      # Final trained model
│   └── scaler.pkl           # Feature scaler
├── notebook/
│   └── model_training.ipynb # Model training & evaluation
├── static/                  # CSS/JS assets for the web app
├── templates/                # HTML templates for the web app
├── app.py                   # Streamlit application
├── requirements.txt
└── README.md
```

## 📥 Dataset

This project uses the [Credit Card Fraud Detection dataset from Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud). Download `creditcard.csv` and place it inside the `dataset/` folder before running the notebook or app.

## ⚙️ How It Works

1. **Data preprocessing** — features scaled using `StandardScaler`
2. **Class imbalance handling** — SMOTE applied to the training set only, balancing classes from `{0: 227451, 1: 394}` to `{0: 227451, 1: 227451}`
3. **Model training** — three models trained and compared:
   - Logistic Regression
   - Random Forest
   - XGBoost
4. **Evaluation** — models compared using Precision, Recall, F1-score, ROC-AUC, and PR-AUC (accuracy is not a reliable metric here due to imbalance)
5. **Deployment** — best model saved as `fraud_model.pkl` and served through a Streamlit web app

## 📊 Model Comparison

Metrics below are for the **fraud class (class 1)**, since that's what matters for this problem — the "genuine" class (0) always scores near-perfect due to imbalance and isn't informative on its own.

| Model               | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| ------------------- | --------- | ------ | -------- | ------- | ------ |
| Logistic Regression | 0.06      | 0.92   | 0.11     | 0.970   | 0.725  |
| Random Forest       | 0.85      | 0.84   | 0.84     | 0.973   | 0.875  |
| **XGBoost**         | 0.73      | 0.89   | **0.80** | 0.979   | 0.877  |

### ✅ Final Model Used: XGBoost

XGBoost was chosen as the final model because it gives the best balance between **catching fraud (recall)** and **keeping false alarms low (precision)**. In fraud detection, missing a fraud case (false negative) is far more costly than a false alarm, so a model with high recall without destroying precision is ideal.

- Logistic Regression has high recall (0.92) but extremely poor precision (0.06) — it flags almost everything as fraud, making it impractical.
- Random Forest has strong precision (0.85) but slightly lower recall (0.84), meaning it misses more actual fraud cases.
- XGBoost strikes the best trade-off, with the highest ROC-AUC and PR-AUC among all three.

## ⚖️ Handling Class Imbalance

The dataset is heavily imbalanced (fraud cases are less than 0.2% of all transactions). **SMOTE** was applied on the training data to synthetically generate minority-class (fraud) samples, balancing the classes before training. This was applied **only on the training set** (not on the test set) to avoid data leakage and keep evaluation realistic.

## 🚀 Running the App

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

## 🛠️ Tech Stack

- **Python** — data processing & model training
- **scikit-learn** — Logistic Regression, Random Forest, preprocessing
- **XGBoost** — final classification model
- **imbalanced-learn (SMOTE)** — class imbalance handling
- **Streamlit** — web app for predictions
- **Jupyter Notebook** — experimentation & evaluation

## 📈 Future Improvements

- Hyperparameter tuning (GridSearch/Optuna) for further performance gains
- Threshold tuning instead of default 0.5 cutoff, to optimize precision/recall trade-off
- Add model explainability (SHAP values) to interpret fraud predictions
- Deploy the app on Streamlit Community Cloud

## 📄 License

This project is open source and available under the MIT License.