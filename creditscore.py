# credit_score_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# Load dataset
df = pd.read_csv('german_credit_data.csv')

# Data Cleaning
df.dropna(inplace=True)

# Encode categorical variables
categorical_cols = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Scale numeric features
num_cols = ['Age', 'Credit amount', 'Duration']
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# Define features and target variable
X = df.drop(['Risk'], axis=1)
y = df['Risk'].apply(lambda x: 1 if x=='good' else 0)  # Binary encode target

# Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train logistic regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Model evaluation
print('Accuracy:', accuracy_score(y_test, y_pred))
print('ROC-AUC:', roc_auc_score(y_test, y_pred))
print('Classification Report:\n', classification_report(y_test, y_pred))

# Calculate credit scores scaled between 300-850
probs = model.predict_proba(X_test)[:,1]
credit_scores = np.round(300 + probs * 550)

# Save results
results = X_test.copy()
results['Predicted Probability'] = probs
results['Credit Score'] = credit_scores
results['Actual Risk'] = y_test.values

results.to_csv('credit_score_results.csv', index=False)

print('Credit score results saved to credit_score_results.csv')