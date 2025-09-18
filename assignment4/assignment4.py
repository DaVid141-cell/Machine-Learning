## Tasks:
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

## 1. Data Preprocessing:
# Load the dataset using the provided URL.
df = pd.read_csv('gender_classification.csv')
print(df.head())
# Convert categorical data ('gender') to numerical values.
# Using the sklearn LabelEncoder this will turn the cateforical gender into 1 for male and 0 is for female
df['gender'] = LabelEncoder().fit_transform(df['gender'])

# Split the dataset into features (X) and the target variable (y).
X = df.drop('gender', axis=1)
y = df['gender']

## Train-Test Split:

# Split the data into training and testing sets (e.g., 80% training, 20% testing).
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43)

# Print the lengths of the training and testing sets.
print("\nBasic Information about Training and Testing Sets:")
print("Length of X_train:", len(X_train))
print("Length of X_test:", len(X_test))
print("Length of y_train:", len(y_train))
print("Length of y_test:", len(y_test))

## Scaling Data:

# Standardize the features using StandardScaler from scikit-learn.
ss = StandardScaler()
X_train_scaled = ss.fit_transform(X_train)
X_test_scaled = ss.transform(X_test)
X_train_df = pd.DataFrame(X_train_scaled, columns=X_train.columns) # Transform the Scaled data into a dataframe to save the data
# Print the first five rows of the scaled features.
print("\n Standardize Data features.")
print(X_train_df.head(5))

## Decision Tree Model:

# Implement a Decision Tree classifier using DecisionTreeClassifier from scikit-learn.
dtc_dt = DecisionTreeClassifier(random_state=42)

# Perform Hyperparameter Optimization (HPO) using GridSearchCV to find the best hyperparameters.

# HPO using gridSearchCV
param_dtc = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10]
}

grid_dtc = GridSearchCV(dtc_dt, param_dtc, cv=5, scoring='accuracy')
grid_dtc.fit(X_train, y_train)
# Print the best parameters and the corresponding cross-validation accuracy.
print("\nGridSearchCV HPO of DecisionTreeClassifier")
print("Best Parameters:", grid_dtc.best_params_)
print("Cross-validation Accuracy:", grid_dtc.best_score_)

# Train the Decision Tree model on the training set.
best_dt = grid_dtc.best_estimator_
# Make predictions on the testing set.
y_pred = best_dt.predict(X_test)

# Evaluate the performance using accuracy, precision, recall, and confusion matrix.
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

## Random Forest Model:

# Implement a Random Forest classifier using RandomForestClassifier from scikit-learn.
rfc_dt = RandomForestClassifier(random_state=42)

# Perform Hyperparameter Optimization (HPO) using GridSearchCV to find the best hyperparameters.
param_rfc = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20 ],
    'min_samples_split': [2, 5, 10]
}

grid_rfc = GridSearchCV(rfc_dt, param_rfc, cv=5, scoring='accuracy')
grid_rfc.fit(X_train, y_train)

# Print the best parameters and the corresponding cross-validation accuracy.
print("\nGridSearchCV HPO of RandomForestClassifier")
print("Best Parameters:", grid_rfc.best_params_)
print("Cross-validation Accuracy:", grid_rfc.best_score_)

# Train the Random Forest model on the training set.
best_rfc_dt = grid_rfc.best_estimator_
# Make predictions on the testing set.
y_pred_rfc = best_rfc_dt.predict(X_test)

# Evaluate the performance using accuracy, precision, recall, and confusion matrix.
print("Accuracy:", accuracy_score(y_test, y_pred_rfc))
print("Precision:", precision_score(y_test, y_pred_rfc))
print("Recall:", recall_score(y_test, y_pred_rfc))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rfc))

## Comparison and Analysis:

# Compare the performance of the Decision Tree and Random Forest models.

# Metrics and scores using barplot for comparison
metrics = ["Accuracy", "Precision", "Recall"]

decision_tree_scores = [0.972, 0.986, 0.959]
random_forest_scores = [0.971, 0.971, 0.973]

x = np.arange(len(metrics))  # positions for metrics
width = 0.35  # width of each bar

fig, ax = plt.subplots()

# Plot bars for each model
bars1 = ax.bar(x - width/2, decision_tree_scores, width, label="Decision Tree")
bars2 = ax.bar(x + width/2, random_forest_scores, width, label="Random Forest")

# Labels and title
ax.set_ylabel("Scores")
ax.set_title("Decision Tree vs Random Forest Performance")
ax.set_xticks(x)
ax.set_xticklabels(metrics)  # accuracy, precision, recall
ax.set_ylim(0.90, 1.00)
ax.legend()

# Add value labels on top of bars
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 0.002, f"{yval:.3f}", ha='center')

plt.show()

## Provide insights into the advantages and disadvantages of each model.
# Decision Tree

# Advantages:
# Easy to interpret and visualize (you can draw the tree and see the exact rules).
# Fast to train and requires less computation compared to ensembles like Random Forest.
# Works well on smaller datasets.
# Can capture non-linear relationships in the data.

# Disadvantages:
# Prone to overfitting (especially if not pruned or regularized).
# Sensitive to small changes in the data (a slight change can restructure the tree).
# Lower generalization performance compared to ensembles.

# Random Forest

# Advantages:
# Combines multiple trees → reduces overfitting by averaging predictions.
# More robust and stable than a single Decision Tree.
# Handles noisy data and outliers better.
# Usually provides higher accuracy and generalization performance.

# Disadvantages:
# Less interpretable (harder to explain compared to a single Decision Tree).
# Slower to train and predict since it uses multiple trees.
# Requires more computational resources (memory and processing).


## Visualize and discuss the decision boundaries of the models if possible.
# Discussion of Results
# Decision Tree:
# Accuracy: 0.972
# Precision: 0.986
# Recall: 0.959

# Random Forest:
# Accuracy: 0.971
# Precision: 0.971
# Recall: 0.973

# The Decision Tree had slightly better precision, meaning it was better at correctly identifying positive cases (fewer false positives).
# The Random Forest had slightly better recall, meaning it was better at catching all the positive cases (fewer false negatives).
# Both models achieved almost identical accuracy (~97%).

# So, if interpretability matters > Decision Tree is preferred,
# but if stability and generalization matter > Random Forest is safer.
