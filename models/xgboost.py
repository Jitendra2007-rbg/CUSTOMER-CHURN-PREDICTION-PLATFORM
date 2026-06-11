import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

data = pd.read_excel('data/cleaned_customer_churn_dataset.xlsx')

data.drop('Customer_ID', axis=1, inplace=True)

data['Churn'] = data['Churn'].map({'No': 0, 'Yes': 1})

data = pd.get_dummies(data, columns = ['Gender',
        'City',
        'Membership_Type',
        'Uses_Mobile_App',
        'Discount_Used'],
         drop_first=True)

X = data.drop('Churn', axis=1)
y = data['Churn']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(x_train, y_train)
pred = xgb.predict(x_test)
xgb_acc = accuracy_score(y_test, pred)
xgb_precision = precision_score(y_test, pred)
xgb_recall = recall_score(y_test, pred)
xgb_f1 = f1_score(y_test, pred)

xgb_results = {
    "Model": "XGBoost",
    "Accuracy": xgb_acc,
    "Precision": xgb_precision,
    "Recall": xgb_recall,
    "F1 Score": xgb_f1
}

print("\nXGBOOST RESULTS\n")
print(xgb_results)