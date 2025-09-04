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