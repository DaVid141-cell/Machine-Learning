## Titanic Dataset Exploration and Feature Engineering
# Task 1: Data Loading and Initial Assessment

import pandas as pd
# 1.1 Import the Titanic dataset from the CSV file. 
titanic = pd.read_csv('titanic.csv')
df = pd.DataFrame(titanic)

# 1.2 Perform initial data checks to identify the number of rows and columns in the dataset.
print("Rows and Columns")
print(df.shape)

# 1.3 Identify and display the count of null values in the 'Age' and 'Cabin' columns.
print('\nNumber of null values in AGE and CABIN')
print(df[['Age', 'Cabin']].isna().sum())

## Task 2: Null Value Imputation

import pandas as pd

#load the Dataset
titanic = pd.read_csv('titanic.csv')
df = pd.DataFrame(titanic)

# 2.1 Fill the missing values in the 'Age' column using the mean value.
df['Age'] = df['Age'].fillna(df['Age'].mean())
print('Mean value for Age')
print(df[['Age']])

# 2.2 Fill the missing values in the 'Fare' column using the median value.
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
print('\nMean Value for Fare')
print(df[['Fare']])

# 2.3 Fill the missing values in the 'Embarked' column with the most common value ('S').
df['Embarked'] = df['Embarked'].fillna('S')
print('\nEmbarked Missing Value (S)')
print(df[['Embarked']])

## Task 3: Feature Engineering

import pandas as pd

#Load the dataset
titanic = pd.read_csv('titanic.csv')
df = pd.DataFrame(titanic)

# 3.1 Convert the 'Age' column to an integer type.
df['Age'] = df['Age'].fillna(df['Age'].mean()) # Fill the missing Value in Age so we can convert the float64 into a int
df['Age'] = df['Age'].astype(int)
print(df[['Age']].dtypes)

# 3.2 Create a new binary feature 'Cabin_Exist' indicating the presence or absence of cabin information.
# Using .notna will check the column data if it has value (Ture: if yes, False: if NaN)
# With .map() this will map the data and replace the value of the data into (1/0) True: 'Pesence', False: 'Absence'
df['Cabin_Exist'] = df['Cabin'].notna().map({True: 'Pesence', False: 'Absence'}) 
print(df[['Cabin', 'Cabin_Exist']])

# 3.3 Group the 'Age' and 'Fare' columns into quartiles, creating new features 'Age_Group' and 'Fare_range'.
df['Age_Group'] = pd.qcut(df['Age'], 4,)
df['Fare_range'] = pd.qcut(df['Fare'], 4)
print('\nAge group Quartiles')
print(df['Age_Group'])
print('\nFare group Quartiles')
print(df['Fare_range'])

# 3.4 Create a 'Family' feature by combining 'Parch' and 'SibSp'.
df['Family'] = df['Parch'] + df['SibSp']
print(df[['Family']])

# 3.5 Perform feature selection by dropping irrelevant columns.
df = df.drop(['PassengerId', 'Name', 'Sex', 'Ticket'], axis=1)
print(df.head())

## Task 4: Data Encoding

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

#Load the dataset
titanic = pd.read_csv('titanic.csv')
df = pd.DataFrame(titanic)

# 4.1 Encode categorical data into binary form using one-hot encoding.
print(f"Before One-Hot Encoding:{df[['Sex']]}")

categorical_cols = df[['Sex', 'Pclass', 'Embarked']].select_dtypes(include=['object']).columns.tolist()
encoder = OneHotEncoder(sparse_output=False)

one_hot = encoder.fit_transform(df[categorical_cols])

one_hot_df = pd.DataFrame(one_hot, columns=encoder.get_feature_names_out(categorical_cols))

df_encoder = pd.concat([df, one_hot_df], axis=1)

df_encoder = df_encoder.drop(categorical_cols, axis=1)
print(f"One-Hot encoding result: \n{df_encoder}")
print(df_encoder.columns)

## Task 5: Data Scaling

import pandas as pd 
from sklearn.preprocessing import MinMaxScaler

#Load the dataset
titanic = pd.read_csv('titanic.csv')
df = pd.DataFrame(titanic)

# 5.1 Apply MinMaxScaler to scale the dataset and normalize features for model training.
# Selected columns to MinMaxScaler
features_scale = ['Age', 'Fare']
# fit and transform them together
scalar = MinMaxScaler()
scaled_values = scalar.fit_transform(df[features_scale])
# put the result in their own unquie names in dataframe
scaled_df = pd.DataFrame(
    scaled_values, 
    columns=[col + '_scaled' for col in features_scale]
)
# Concat with the original dataframe
df = pd.concat([df, scaled_df], axis=1)

print("MinMaxScaler of Age and Fare:")
print(df[['Age_scaled', 'Fare_scaled']].head())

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

## Task 7: Conclusion

# 7.1 Summarize the key findings from the exploration, feature engineering, and model training process.
# I explored feature engineering by creating a new Family column from the Parch and SibSp columns.
# I also handled missing values by filling them with appropriate replacement values.
# I learned how to create a binary feature, such as Cabin_Exist, which shows the presence or absence of cabin information using 1 and 0.
# Finally, I trained a Logistic Regression model using scikit-learn and evaluated its predictions with accuracy and AUC scores.

# 7.2 Discuss any insights gained and potential improvements for future analysis.
# From the analysis, I found that features like passenger class, age, and family size are useful for predicting survival.
# The Logistic Regression model performed well, but there is still room for improvement.
# For future work, I could try more advanced models, improve feature engineering (for example, extracting titles from passenger names), and use better techniques for handling missing values to achieve higher accuracy.
