import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# Paths
MODEL_DIR = "models"
IMG_DIR = os.path.join("static", "images")
REPORT_DIR = "reports"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Load dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
species = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df['species'] = [species[i] for i in y]

# EDA: pairplot and heatmap
sns.set(style="whitegrid")
plt.figure(figsize=(10, 8))
pp = sns.pairplot(df, hue='species', corner=True)
pp.fig.suptitle('Pairplot of Iris features', y=1.02)
pp.savefig(os.path.join(IMG_DIR, 'pairplot.png'))
plt.close('all')

plt.figure(figsize=(8, 6))
cm = df.iloc[:, :4].corr()
sns.heatmap(cm, annot=True, cmap='Blues', fmt='.2f')
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'heatmap.png'))
plt.close('all')

# Prepare data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Try KNN with GridSearch
param_grid = {'n_neighbors': list(range(1, 11)), 'weights': ['uniform', 'distance']}
knn = KNeighborsClassifier()
gs = GridSearchCV(knn, param_grid, cv=5)
gs.fit(X_train_s, y_train)
best_knn = gs.best_estimator_

# Logistic Regression baseline
lr = LogisticRegression(max_iter=200)
lr.fit(X_train_s, y_train)

# Evaluate best model on test set
y_pred = best_knn.predict(X_test_s)
report = classification_report(y_test, y_pred, target_names=species)
cmat = confusion_matrix(y_test, y_pred)

# Save model and scaler
joblib.dump({'model': best_knn, 'scaler': scaler}, os.path.join(MODEL_DIR, 'iris_model.pkl'))

# Save text report
with open(os.path.join(REPORT_DIR, 'classification_report.txt'), 'w') as f:
    f.write('Best KNN params: ' + str(gs.best_params_) + '\n\n')
    f.write(report)

# Save confusion matrix figure
plt.figure(figsize=(6, 5))
sns.heatmap(cmat, annot=True, fmt='d', cmap='Oranges', xticklabels=species, yticklabels=species)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (Test set)')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'confusion_matrix.png'))
plt.close('all')

print('Training complete. Model saved to models/iris_model.pkl')
print('EDA images saved to static/images/')
print('Report saved to reports/classification_report.txt')
