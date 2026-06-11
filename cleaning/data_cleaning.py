import pandas as pd

data = pd.read_excel('data/customer_churn_dataset.xlsx')

df = pd.DataFrame(data)

# Numerical Columns
df['Age'].fillna(df['Age'].mean(), inplace=True)

df['Months_As_Customer'].fillna(df['Months_As_Customer'].median(),inplace=True)

df['Monthly_Bill'].fillna(df['Monthly_Bill'].mean(),inplace=True)

df['Total_Spent'].fillna(df['Total_Spent'].median(),inplace=True)

df['Orders_Last_Year'].fillna(df['Orders_Last_Year'].median(),inplace=True)

df['Support_Calls'].fillna(df['Support_Calls'].median(),inplace=True)

df['Days_Since_Last_Purchase'].fillna(df['Days_Since_Last_Purchase'].median(),inplace=True)

df['Customer_Rating'].fillna(df['Customer_Rating'].mean(),inplace=True)

# Categorical Columns
df['Gender'].fillna('Unknown',inplace=True)

df['City'].fillna(df['City'].mode()[0],inplace=True)

df['Membership_Type'].fillna(df['Membership_Type'].mode()[0],inplace=True)

df['Uses_Mobile_App'].fillna(df['Uses_Mobile_App'].mode()[0],inplace=True)

df['Discount_Used'].fillna(df['Discount_Used'].mode()[0],inplace=True)

# Target Column
df.dropna(subset=['Churn'],inplace=True)

df.to_excel('data/cleaned_customer_churn_dataset.xlsx', index=False)

print(df.info())

print("\nMissing Values:\n")
print(df.isnull().sum())