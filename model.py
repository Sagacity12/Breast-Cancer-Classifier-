from matplotlib import pyplot as plt

from DataVisualization import df_cancer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV

import seaborn as sns

X = df_cancer.drop(['target'], axis=1)
y = df_cancer['target']

# train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 5)

svc_model = SVC()
svc_model.fit(X_train, y_train)

# Model Evaluation
y_pred = svc_model.predict(X_test)
print(y_pred)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True)
plt.show()

# imporving model
min_train = X_train.min()
range_train = (X_train - min_train).max()
X_train_scaled = (X_train - min_train)/range_train

sns.scatterplot(x = X_train['mean area'], y = X_train['mean smoothness'], hue = y_train)
plt.show()

# normalization of the model
min_test = X_test.min()
range_test = (X_test - min_test).max()
X_test_scaled = (X_test - min_test)/range_test

svc_model.fit(X_train_scaled, y_train)
y_pred = svc_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(20,20))
sns.heatmap(cm, annot=True)
plt.show()

print(classification_report(y_test, y_pred))

# Optimizing the model
param_grid = {'C': [0.1, 0.01, 0.001], 'gamma': [1, 0.1, 0.01, 0.001], 'kernel': ['rbf']}
grid = GridSearchCV(SVC(), param_grid,   refit=True, verbose= 4 ).fit(X_train_scaled, y_train)
print(grid.best_params_)
grid_predictions = grid.predict(X_test_scaled)
print(grid_predictions)

cm  = confusion_matrix(y_test, grid_predictions)
sns.heatmap(cm, annot=True)
plt.show()
print(classification_report(y_test, grid_predictions))