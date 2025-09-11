## Task 1.

# 1. Apply HPO and Cross validation on housing dataset using logistic regression.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV


# Load the housing Dataset
df = pd.read_csv('housing.csv')

# separate the features and target
X = df.drop(['CAT. MEDV', 'MEDV'], axis=1)
y = df['CAT. MEDV']

# Train/test split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training the logistic regression model
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# Cross validation score of the dataset
cvs = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print("Cross-validation scores:", cvs)
print("Mean CV Accuracy:", cvs.mean())

# Applying the gridSearchCV HPO
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'solver': ['liblinear', 'lbfgs'],
    }

grid = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)
print("\nGridSearchCV HPO")
print("\nBest params", grid.best_params_)
print("Best Scoring", grid.best_score_)

# Applying the RandomSearchCV
param_dist = {
    'C': loguniform(0.01, 100),
    'solver': ['liblinear', 'lbfgs'],
    }

num_iteration = 10
random = RandomizedSearchCV(model, param_distributions=param_dist, n_iter=num_iteration, cv=3, scoring='accuracy')
random.fit(X, y)
print("\nRandomSearchCv HPO")
print("Random Best Param: ", random.best_params_)
print("Random Best Score: ", random.best_score_)


## Task 2. 

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from scipy.stats import randint as sp_radint
from scipy.stats import uniform as sp_uniform
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

## 1. Dataset Loading:
# Load the "cars.csv" dataset into the notebook.
df = pd.read_csv("car.csv")
# Perform necessary preprocessing steps such as handling missing values and encoding categorical variables. (You can use the notebook from assignment 2)

# Remove the index column as it seems redundant.
df = df.drop(['Unnamed: 0'], axis=1)
# Transfer the data in the 'Name' column into the 'Manufacturer' column
df['Manufacturer'] = df['Name'].str.split().str[0] # This will split the whole string into just the first String of that data
# `print(df[['Manufacturer']].head())

# Drop the 'Name' column as it is no longer needed.
df = df.drop(['Name'], axis=1)

# Remove the 'Location' column as it is not expected to significantly influence car prices.
df = df.drop(['Location'], axis=1)

# Convert categorical columns ('Fuel_Type', 'Transmission', 'Owner_Type') into dummy variables.
# Used the pandas get dummies for easier funtions
get_dummy = pd.get_dummies(df, columns=['Fuel_Type', 'Transmission', 'Owner_Type', 'Manufacturer'], drop_first=True, dtype=int)
# print(f"\nOne-Hot Encoded Data using Pandas:")
# print(get_dummy)

# Scale the 'Kilometers_Driven' column using MinMaxScaler.
scalar = MinMaxScaler()
scaled_kilometers = scalar.fit_transform(get_dummy[['Kilometers_Driven']])
get_dummy['Kilometers_Driven'] = scaled_kilometers # Save the MinxMaxScaler value back to 'Kilometers_Driven'

# Extract the numerical values from the 'Mileage' column and handle missing values.
get_dummy['Mileage'] = get_dummy['Mileage'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
get_dummy['Mileage'] = get_dummy['Mileage'].astype(float) # convert the 'Mileage' into float
get_dummy['Mileage'] = get_dummy['Mileage'].fillna(get_dummy['Mileage'].median()) # will then fill the non-values into a meadian value.

# Process the 'Engine', 'Power', and 'Seats' columns by removing units, converting to numeric, and handling missing values.
missing_value = ['Engine', 'Power', 'Seats']
get_dummy['Engine'] = get_dummy['Engine'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
get_dummy['Power'] = get_dummy['Power'].str.extract(r'(\d+\.?\d*)') # Using the regex to only extract the int or float in the data 
get_dummy[missing_value] = get_dummy[missing_value].apply(pd.to_numeric, errors='coerce') # Using .apply to convert multiple columns
get_dummy[missing_value] = get_dummy[missing_value].fillna(get_dummy[missing_value].median()) # will then fill all the non-value into mean value

# Drop the 'New_Price' column due to a high number of missing values.
get_dummy = get_dummy.drop(['New_Price'], axis=1)
# print(get_dummy)

# check Datatype of the dataset and null values
# print(get_dummy.info())

# Clean dataset
df_clean = get_dummy.copy()


# Normalize the Numerical Features into MinMaxScaler.
num_cols = ['Year', 'Mileage', 'Engine', 'Power', 'Seats']

MmScalar = MinMaxScaler()
df_MinMax = get_dummy.copy()
df_MinMax[num_cols] = MmScalar.fit_transform(df_MinMax[num_cols])
# print(df_MinMax.head(5))

# Scale the datasets using StandardScaler.
Sscalar = StandardScaler()
df_standard = get_dummy.copy()
df_standard[num_cols] = Sscalar.fit_transform(df_standard[num_cols])
# print(df_standard.head(5))


## 2. Baseline Machine Learning Models:
# Utilize the loaded dataset to train three baseline machine learning models: RandomForestRegressor, SVR (Support Vector Regressor)

# randomForestRegressor loading the dataset using the unscaled data
X_rfr = df_clean.drop('Price', axis=1)
y_rfr = df_clean['Price']
rfr = RandomForestRegressor(random_state=42)
rfr_score = cross_val_score(rfr, X_rfr, y_rfr, cv=3, scoring='neg_mean_squared_error')

# SVR loading dataset using the scaled data
X_svr = df_standard.drop('Price', axis=1)
y_svr = df_standard['Price']
svr = SVR()
svr_score = cross_val_score(svr, X_svr, y_svr, cv=3, scoring='neg_mean_squared_error')

# KNN loading Dataset 
X_knn = df_MinMax.drop('Price', axis=1)
y_knn = df_MinMax['Price']
knn = KNeighborsRegressor()
knn_score = cross_val_score(knn, X_knn, y_knn, cv=3, scoring='neg_mean_squared_error')

# Print the Mean Squared Error (MSE) for each model using 3-fold cross-validation.
print("RandomForest MSE: " + str(-rfr_score.mean())) 
print("SVR MSE: " + str(-svr_score.mean()))
print("KNN MSE: " + str(-knn_score.mean()))

# 3.Hyperparameter Optimization (HPO) - Grid Search:

# For each of the three models (RandomForestRegressor, SVR ):
# Implement Grid Search to find the optimal hyperparameters.

# HPO for RandonForest by doing the grid search
rfr_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20 ],
    'min_samples_split': [2, 5, 10]
}
clf_rfr = RandomForestRegressor(random_state=0)
grid_rfr = GridSearchCV(clf_rfr, rfr_params, cv=3, scoring='neg_mean_squared_error')
grid_rfr.fit(X_rfr, y_rfr)


# HPO for SVR by doing the grid search
svr_params = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}
clf_svr = SVR()
grid_svr = GridSearchCV(clf_svr, svr_params, cv=3, scoring='neg_mean_squared_error')
grid_svr.fit(X_svr, y_svr)

# HPO for KNN by doing grid search
knn_params = {
    'n_neighbors': [2, 3, 5, 7, 10]
}
clf_knn = KNeighborsRegressor()
grid_knn = GridSearchCV(clf_knn, knn_params, cv=3, scoring='neg_mean_squared_error')
grid_knn.fit(X_knn, y_knn)

# Print the best hyperparameters and the corresponding MSE.
print("\nHPO GRID SEARCH:")
print("RandomForest Best Params: ", grid_rfr.best_params_)
print("RandomForest HPO MSE: ", -grid_rfr.best_score_)
print("\nSVR Best Params: ", grid_svr.best_params_)
print("SVR HPO MSE: ", -grid_svr.best_score_)
print("\nKNN Best Param: ", grid_knn.best_params_)
print("KNN Best Score: ", -grid_knn.best_score_)

# 4. Hyperparameter Optimization (HPO) - Random Search:

# For each of the three models (RandomForestRegressor, SVR):

# Implement Random Search to explore hyperparameter space and find the optimal hyperparameters.
n_iters = 20 #number of iterations search is set to 20
# Random Forest HPO with Random Search
rfr_params_rs = {
    'n_estimators': sp_radint(50, 200),
    'max_depth': sp_radint(5, 30),
    'max_features': sp_uniform(0.1, 0.9),
    'min_samples_split': sp_radint(2, 11),
    'min_samples_leaf': sp_radint(1,11),
    'criterion': ['squared_error']
}

clf_rfr_rs = RandomForestRegressor(random_state=0)
random_rfr_rs = RandomizedSearchCV(clf_rfr_rs, param_distributions=rfr_params_rs, n_iter=n_iters, cv=3, scoring='neg_mean_squared_error', random_state=0)
random_rfr_rs.fit(X_rfr, y_rfr)


# SVR HPO with Random Search
svr_params_rs = {
    'C': sp_uniform(0.1, 10),
    'kernel': ['linear', 'rbf', 'poly', 'sigmoid'],
    'epsilon':sp_uniform(0, 1),
    'gamma': ['scale', 'auto'] 
}
clf_svr_rs = SVR()
random_svr_rs = RandomizedSearchCV(clf_svr_rs, param_distributions=svr_params_rs, n_iter=n_iters, cv=3, scoring='neg_mean_squared_error', random_state=0)
random_svr_rs.fit(X_svr, y_svr)


# KNN HPO with Random Search
knn_params_rs = {
    'n_neighbors': sp_radint(1, 20)
}
clf_knn_rs = KNeighborsRegressor()
random_knn_rs = RandomizedSearchCV(clf_knn_rs, param_distributions=knn_params_rs, n_iter=n_iters, cv=3, scoring='neg_mean_squared_error', random_state=0)
random_knn_rs.fit(X_knn, y_knn)


# Print the best hyperparameters and the corresponding MSE.
print("\nRandom Search HPO: ")
print("Random Forest Best Param: ", random_rfr_rs.best_params_)
print("Random Forest Best Score: " + str(-random_rfr_rs.best_score_))
print("\nSVR Best Param: ", random_svr_rs.best_params_)
print("SVR Best Score: " + str(-random_svr_rs.best_score_))
print("\nKNN Best Param: ", random_knn_rs.best_params_)
print("KNN Best Score: " + str(-random_knn_rs.best_score_))