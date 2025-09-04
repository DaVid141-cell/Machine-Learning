## Task 6: Model Training and Evaluation
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

# load the dataset
titanic = pd.read_csv('titanic.csv')
df = pd.DataFrame(titanic)

# 6.1 Train a Logistic Regression model on the preprocessed data.
# Drop irrelevant columns
df = df.drop(['PassengerId', 'Name', 'Cabin', 'Ticket'], axis=1)

# fill all Nan value with existing value
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna('S')

# Feature engineering: create 'Family' column
df['Family'] = df['Parch'] + df['SibSp']

# One-Hot Encoding for categorical variables
categorical_cols = ['Sex', 'Embarked'] 
encoder = OneHotEncoder(sparse_output=False, drop='first')

one_hot = encoder.fit_transform(df[categorical_cols])
one_hot_df = pd.DataFrame(one_hot, columns=encoder.get_feature_names_out(categorical_cols))

# Combine encoded features with dataset
df_encoded = pd.concat([df.drop(categorical_cols, axis=1), one_hot_df], axis=1)

# Separate features and target
X = df_encoded.drop('Survived', axis=1)
y = df_encoded['Survived']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # probability of class 1 (Survived)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

# 6.2 Evaluate the model's accuracy.
print(f"Model Accuracy: {accuracy:.4f}")
# 6.3 Calculate the AUC score of the model.
print(f"Model AUC: {auc:.4f}")