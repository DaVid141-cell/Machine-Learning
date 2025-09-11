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