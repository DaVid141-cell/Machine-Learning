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
