import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

data = pd.read_excel('data/cleaned_customer_churn_dataset.xlsx')

data.drop('Customer_ID' , axis=1, inplace=True)

data['Churn'] = data['Churn'].map({
    'No': 0,
    'Yes': 1
})

data = pd.get_dummies(data,
       columns=['Gender',
        'City',
        'Membership_Type',
        'Uses_Mobile_App',
        'Discount_Used'],
         drop_first=True)

X = data.drop('Churn', axis=1)
y = data['Churn']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(x_train, y_train)
pred = rf.predict(x_test)
rf_acc = accuracy_score(y_test, pred)
rf_precision = precision_score(y_test, pred)
rf_recall = recall_score(y_test, pred)
rf_f1 = f1_score(y_test, pred)

rf_results = {
    "Model": "Random Forest",
    "Accuracy": rf_acc,
    "Precision": rf_precision,
    "Recall": rf_recall,
    "F1 Score": rf_f1
}

print("\nRANDOM FOREST RESULTS\n")
print(rf_results)