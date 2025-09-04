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