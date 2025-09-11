## Assignment: Predicting Used Car Prices

# Task 1: Data Loading and Initial Exploration
# 1.1 Import necessary libraries including datetime, numpy, pandas, matplotlib, seaborn, and sklearn.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# 1.2 Read the used car dataset from the provided CSV file.
car = pd.read_csv('car.csv')
df = pd.DataFrame(car)
# 1.3 Display the first 5 rows of the dataset to get an initial overview.
print(df.head())
print(df.isna().sum())

## Task 2: Data Splitting
# 2.1 Split the dataset into training and testing sets using the train_test_split function from sklearn.
# Sperating the Features and the target 
X = df.drop(['Price'], axis=1)
y = df['Price'] 

# Then Traning and test the split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# 2.2 Display basic information about the training set using the info method.
print("\nBasic Information about Training and Testing Sets:")
print("\nX_train info:")
X_train.info()
print("\nX_test info:")
X_test.info()
print("\ny_train info:")
y_train.info()
print("\ny_test info:")
y_test.info()

## Task 3: Exploratory Data Analysis (EDA)
# 3.1 Remove the index column as it seems redundant.
df = df.drop(['Unnamed: 0'], axis=1)
# 3.2 Explore the distribution of car manufacturers in the dataset. Extract the manufacturer from the 'Name' column and create a new column named 'Manufacturer'.
# Transfer the data in the 'Name' column into the 'Manufacturer' column
df['Manufacturer'] = df['Name'].str.split().str[0] # This will split the whole string into just the first String of that data
print(df[['Manufacturer']].head())

# 3.3 Visualize the count of cars based on manufacturers using a countplot. 
# this will count how many times each manufacturer appears (like a frequency table) will be then sorted by the index
inorder = df['Manufacturer'].value_counts().index
plt.figure(figsize=(14, 6))
sns.countplot(data=df, x='Manufacturer', order=inorder)
plt.xticks(rotation=90)
plt.title('Total Number of Cars listed')
plt.ylabel('Number of Cars')
plt.xlabel('Name of Manufacturer')
plt.show()

# 3.4 Drop the 'Name' column as it is no longer needed.
df = df.drop(['Name'], axis=1)

# 3.5 Remove the 'Location' column as it is not expected to significantly influence car prices.
df = df.drop(['Location'], axis=1)

## Task 4: Feature Engineering
# 4.1 Convert categorical columns ('Fuel_Type', 'Transmission', 'Owner_Type') into dummy variables.
# Used the pandas get dummies for easier funtions
get_dummy = pd.get_dummies(df, columns=['Fuel_Type', 'Transmission', 'Owner_Type', 'Manufacturer'], drop_first=True, dtype=int)
print(f"\nOne-Hot Encoded Data using Pandas:")
print(get_dummy)

# 4.2 Scale the 'Kilometers_Driven' column using MinMaxScaler.
scalar = MinMaxScaler()
scaled_kilometers = scalar.fit_transform(get_dummy[['Kilometers_Driven']])
get_dummy['Kilometers_Driven'] = scaled_kilometers # Save the MinxMaxScaler value back to 'Kilometers_Driven'

# 4.3 Extract the numerical values from the 'Mileage' column and handle missing values.
get_dummy['Mileage'] = get_dummy['Mileage'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
get_dummy['Mileage'] = get_dummy['Mileage'].astype(float) # convert the 'Mileage' into float
get_dummy['Mileage'] = get_dummy['Mileage'].fillna(get_dummy['Mileage'].median()) # will then fill the non-values into a meadian value.

# 4.4 Process the 'Engine', 'Power', and 'Seats' columns by removing units, converting to numeric, and handling missing values.
missing_value = ['Engine', 'Power', 'Seats']
get_dummy['Engine'] = get_dummy['Engine'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
get_dummy['Power'] = get_dummy['Power'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
get_dummy[missing_value] = get_dummy[missing_value].apply(pd.to_numeric, errors='coerce') # Using .apply to convert multiple columns
get_dummy[missing_value] = get_dummy[missing_value].fillna(get_dummy[missing_value].median())

# 4.5 Drop the 'New_Price' column due to a high number of missing values.
get_dummy = get_dummy.drop(['New_Price'], axis=1)
print(get_dummy)

# check Datatype of the dataset and null values
print(get_dummy.info())

## Task 5: Data Processing
num_cols = ['Year', 'Mileage', 'Engine', 'Power', 'Seats']
# 5.1 Normalize Numerical Features.
MmScalar = MinMaxScaler()
df_MinMax = get_dummy.copy()
df_MinMax[num_cols] = MmScalar.fit_transform(df_MinMax[num_cols])
print(df_MinMax.head(5))

# 5.2 Scale the datasets using StandardScaler.
Sscalar = StandardScaler()
df_standard = get_dummy.copy()
df_standard[num_cols] = Sscalar.fit_transform(df_standard[num_cols])
print(df_standard.head(5))

## Task 6: Model Training and Evaluation
# 6.1 Train a Linear Regression model on the preprocessed training data.
X = df_standard.drop(['Price'], axis=1)
y = df_standard['Price'] 

# Split into train/test again (on standardized data)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6.2 Evaluate the performance of the Linear Regression model using the R-squared score on the test set.
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"R-squared Score: {r2:.4f}")