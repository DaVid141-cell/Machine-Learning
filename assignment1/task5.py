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