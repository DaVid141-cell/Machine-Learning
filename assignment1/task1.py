## Titanic Dataset Exploration and Feature Engineering
## Task 1: Data Loading and Initial Assessment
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