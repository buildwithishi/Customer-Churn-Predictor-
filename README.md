# Customer Churn Predictor

Predicts whether a customer is likely to churn (stop using a service) based on usage patterns and account data.

## What it does
- Cleans and encodes customer account/usage data
- Handles class imbalance (e.g., SMOTE or class weights)
- Trains a classifier (Random Forest / XGBoost / Logistic Regression)
- Evaluates with precision, recall, F1-score, and ROC-AUC
- Shows feature importance to explain key churn drivers

## Tech Stack
- Python
- pandas, NumPy
- scikit-learn
- matplotlib / seaborn

## Project Structure
```
customer-churn-predictor/
├── data/
│   └── telco_churn.csv
├── notebook.ipynb
├── train.py
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python train.py
```

## Sample Output
```
ROC-AUC: 0.86
Top churn drivers: Contract type, Monthly charges, Tenure
```

## Possible Extensions
- Build a dashboard to flag at-risk customers
- Try cost-sensitive learning to prioritize high-value customers
- Add SHAP values for per-customer explanations

## License
MIT
