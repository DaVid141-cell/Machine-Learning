## Assignment: Predicting Used Car Prices

# Task 1: Data Loading and Initial Exploration
# 1.1 Import necessary libraries including datetime, numpy, pandas, matplotlib, seaborn, and sklearn.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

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
# plt.show()

# 3.4 Drop the 'Name' column as it is no longer needed.
df = df.drop(['Name'], axis=1)

# 3.5 Remove the 'Location' column as it is not expected to significantly influence car prices.
df = df.drop(['Location'], axis=1)

## Task 4: Feature Engineering
# 4.1 Convert categorical columns ('Fuel_Type', 'Transmission', 'Owner_Type') into dummy variables.
# Used the pandas get dummies for easier funtions
get_dummy = pd.get_dummies(df, columns=['Fuel_Type', 'Transmission', 'Owner_Type'], drop_first=True, dtype=int)
print(f"\nOne-Hot Encoded Data using Pandas:")
print(get_dummy)

# 4.2 Scale the 'Kilometers_Driven' column using MinMaxScaler.
MMscalar = MinMaxScaler()
scaled_kilometers = MMscalar.fit_transform(df[['Kilometers_Driven']])
df['Kilometers_Driven'] = scaled_kilometers # Save the MinxMaxScaler value back to 'Kilometers_Driven'

# 4.3 Extract the numerical values from the 'Mileage' column and handle missing values.
df['Mileage'] = df['Mileage'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
df['Mileage'] = df['Mileage'].astype(float) # convert the 'Mileage' into float
df['Mileage'] = df['Mileage'].fillna(df['Mileage'].median())

# 4.4 Process the 'Engine', 'Power', and 'Seats' columns by removing units, converting to numeric, and handling missing values.
missing_value = ['Engine', 'Power', 'Seats']
df['Engine'] = df['Engine'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
df['Power'] = df['Power'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
df[missing_value] = df[missing_value].apply(pd.to_numeric, errors='coerce') # Using .apply to convert multiple columns
df[missing_value] = df[missing_value].fillna(df[missing_value].mean())

# 4.5 Drop the 'New_Price' column due to a high number of missing values.
df = df.drop(['New_Price'], axis=1)
print(df)

# check Datatype of the dataset and null values
print(df.info())

## Task 5: Data Processing
# 5.1 Normalize Numerical Features.
scaled_year = MMscalar.fit_transform(df[['Year']])
scaled_mileage = MMscalar.fit_transform(df[['Mileage']])
scaled_engine = MMscalar.fit_transform(df[['Engine']])
scaled_power = MMscalar.fit_transform(df[['Power']])
scaled_seats = MMscalar.fit_transform(df[['Seats']])
scaled_price = MMscalar.fit_transform(df[['Price']])
df['Year'] = scaled_year
df['Mileage'] = scaled_mileage 
df['Engine'] = scaled_engine
df['Power'] = scaled_power
df['Seats'] = scaled_seats
df['Price'] = scaled_price
print(df.head(10))

# 5.2 Scale the datasets using StandardScaler.
Sscalar = StandardScaler()
scaled_year = Sscalar.fit_transform(df[['Year']])
scaled_mileage = Sscalar.fit_transform(df[['Mileage']])
scaled_engine = Sscalar.fit_transform(df[['Engine']])
scaled_power = Sscalar.fit_transform(df[['Power']])
scaled_seats = Sscalar.fit_transform(df[['Seats']])
scaled_price = Sscalar.fit_transform(df[['Price']])
df['Year'] = scaled_year
df['Mileage'] = scaled_mileage 
df['Engine'] = scaled_engine
df['Power'] = scaled_power
df['Seats'] = scaled_seats
df['Price'] = scaled_price

print(df.head(10))

## Task 6: Model Training and Evaluation
# 6.1 Train a Linear Regression model on the preprocessed training data.

# 6.2 Evaluate the performance of the Linear Regression model using the R-squared score on the test set.