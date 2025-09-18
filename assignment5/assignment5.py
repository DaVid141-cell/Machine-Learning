## Tasks:
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

#  Data Preprocessing:

# Load the dataset and inspect its structure.
df = pd.read_csv('gender_classification.csv')

# Convert categorical data (gender) to numerical using Label Encoding.
df['gender'] = LabelEncoder().fit_transform(df['gender'])

# Split the dataset into features (X) and target (y).
X = df.drop('gender', axis=1)
y = df['gender']

# Split the data into training and testing sets (e.g., 80% training, 20% testing).
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features using StandardScaler.
scaled = StandardScaler()
Xtrain_scaled = scaled.fit_transform(X_train)
Xtest_scaled = scaled.transform(X_test)
Xtrain_df = pd.DataFrame(Xtrain_scaled, columns=X_train.columns) # Transform the Scaled data into a dataframe to save the data


# Artificial Neural Network (ANN):

# Implement an ANN using MLPClassifier from scikit-learn.
ann = MLPClassifier(random_state=42, max_iter=1000) # ensures the model trains long enough to converge.
ann.fit(Xtrain_scaled, y_train) # trains the ANN on the scaled training data.

# Define a parameter grid for Hyperparameter Optimizöation (HPO) including the number of hidden layers, neurons, and regularization.
param_grid = {
    'hidden_layer_sizes':[(50,), (100,)], # number of neurons in the hidden layer
    'alpha': [0.0001, 0.01, 1, 5],
}

# Use GridSearchCV to perform HPO on the ANN model.
ann_grid_search = GridSearchCV(estimator=ann, param_grid=param_grid, cv=5, return_train_score=True)
ann_grid_search.fit(Xtrain_scaled, y_train)

# Stores all results (mean train score, mean test score, parameters, etc.) into a DataFrame. Makes plotting and analysis easier.
ann_df = pd.DataFrame(ann_grid_search.cv_results_) 

# Print the best parameters and the corresponding accuracy score.
best_params = ann_grid_search.best_params_
best_score = ann_grid_search.best_score_
print('Artificial Neural Network:')
print(f"Best Parameters: {best_params}")
print(f"Best MCC Score: {best_score:.4f}")

# Train the ANN model on the training set and evaluate its performance on the testing set.
best_ann = ann_grid_search.best_estimator_
test_pred = best_ann.predict(Xtest_scaled)
test_accuracy = accuracy_score(y_test, test_pred)
print(f"Test Set Accuracy: {test_accuracy:.4f}")

# Plot the learning curves (accuracy and loss) during training.
# Extracted the hyperparameter settings used during GridSearchCV
# and format them into readable labels (e.g., "alpha=0.01, hl=(100,)") 
# for use on the x-axis of the accuracy plot.
params = ann_grid_search.cv_results_['params']
labels = [f"alpha={p['alpha']}, hl={p['hidden_layer_sizes']}" for p in params]

# Ploting the learning curves for the accuracy
plt.plot(ann_df['mean_train_score'], label='Train Accuracy')
plt.plot(ann_df['mean_test_score'], label='Test Accuracy')
plt.xticks(range(len(labels)), labels, rotation=15, ha="right")
plt.xlabel('Hyperparameter setting')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Ploting the laerning curves for the loss
plt.plot(ann.loss_curve_)
plt.title('Traning Loss Curve')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.show()

# Support Vector Classifier (SVC):

# Implement an SVC using SVC from scikit-learn with a radial basis function (RBF) kernel.
svc = SVC(kernel='rbf')

# Define a parameter grid for HPO including regularization parameters and kernel parameters.
param_grid_svc = {
    'C': [0.01, 0.1, 1, 5, 10],
    'gamma': ['scale', 'auto'],
}

# Use GridSearchCV to perform HPO on the SVC model.
svc_grid = GridSearchCV(estimator=svc, param_grid=param_grid_svc, cv=5, return_train_score=True)
svc_grid.fit(Xtrain_scaled, y_train)

best_params_svc = svc_grid.best_params_
best_score_svc = svc_grid.best_score_
# Print the best parameters and the corresponding accuracy score.
print('\nSupport Vector Classifier: ')
print(f'Best SVC Params: {best_params_svc}')
print(f'Best SVC Score: {best_score_svc: .4f}')

# Train the SVC model on the training set and evaluate its performance on the testing set.
best_svc = svc_grid.best_estimator_
test_pred_svc = best_svc.predict(Xtest_scaled)
test_accuracy_svc = accuracy_score(y_test, test_pred_svc)
print(f'Test set Accuracy: {test_accuracy_svc: .4f}')

# Comparison and Analysis:

## Compare the performance of the ANN and SVC models.

# Both the Artificial Neural Network (ANN) and the Support Vector Classifier (SVC) achieved high classification accuracy on the dataset. 
# The ANN achieved a test set accuracy of 96.60%, while the SVC slightly outperformed it with a test set accuracy of 96.70%. 
# This shows that both models are effective for this task, with SVC having a marginal advantage.
results = {
    'ANN': test_accuracy,
    'SVC': test_accuracy_svc
}

print('\nComparison of the two Model: ')
print(results)

# Plotting the comparison for better visualization
plt.bar(results.keys(), results.values(), color=['skyblue', 'lightgreen'])
plt.title("Comparison of ANN vs SVC Test Accuracy")
plt.ylabel("Accuracy")
plt.ylim(0.9, 1.0)  # zooms in on 90–100% range so differences are visible
for i, (model, acc) in enumerate(results.items()):
    plt.text(i, acc + 0.002, f"{acc:.4f}", ha='center')  # add accuracy labels above bars
plt.show()

## Analyze the impact of hyperparameter tuning on model accuracy.

# Hyperparameter tuning played an important role in improving performance for both models. 
# For the ANN, tuning the hidden layer size and regularization parameter (alpha) led to significant performance gains, with the best configuration using 100 neurons and a small regularization factor. 
# Similarly, for the SVC, optimizing the regularization parameter (C) and kernel parameter (gamma) improved accuracy, with the best setting found at C=1 and gamma=scale. 
# These results highlight the importance of tuning hyperparameters to achieve optimal model performance.

## Discuss any observations regarding the learning curves of the ANN model.

# The ANN’s learning curves showed steady convergence of the training loss over iterations, indicating that the model trained effectively without instability. 
# Additionally, the training and validation (test) accuracy curves were closely aligned, suggesting the model achieved a good balance between bias and variance, with no severe overfitting or underfitting.