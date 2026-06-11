import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

data = pd.read_excel('data/cleaned_customer_churn_dataset.xlsx')

# Remove ID
data.drop(
    'Customer_ID',
    axis=1,
    inplace=True
)

# Encode target
data['Churn'] = data['Churn'].map({
    'No': 0,
    'Yes': 1
})

# Encode categorical columns
data = pd.get_dummies(
    data,
    columns=[
        'Gender',
        'City',
        'Membership_Type',
        'Uses_Mobile_App',
        'Discount_Used'
    ],
    drop_first=True
)

X = data.drop('Churn', axis=1)
y = data['Churn']

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

lr = LogisticRegression(max_iter=1000)

lr.fit(x_train, y_train)

pred = lr.predict(x_test)

lr_acc = accuracy_score(y_test, pred)
lr_precision = precision_score(y_test, pred)
lr_recall = recall_score(y_test, pred)
lr_f1 = f1_score(y_test, pred)

lr_results = {
    "Model": "Logistic Regression",
    "Accuracy": lr_acc,
    "Precision": lr_precision,
    "Recall": lr_recall,
    "F1 Score": lr_f1
}

print("\nLogistic Regression Results\n")
print(lr_results)