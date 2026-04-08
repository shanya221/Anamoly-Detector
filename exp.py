import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from scipy.stats import multivariate_normal
data = pd.read_csv("creditcard.csv")
print("Dataset Shape:", data.shape)
scaler = StandardScaler()
data[['Time', 'Amount']] = scaler.fit_transform(data[['Time', 'Amount']])
X = data.drop('Class', axis=1)
y = data['Class']
X_train_full, X_val, y_train_full, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train = X_train_full[y_train_full == 0]
X_train_np = X_train.values
mu = X_train_np.mean(axis=0)
cov_matrix = np.cov(X_train_np, rowvar=False)
cov_matrix += 1e-6 * np.eye(cov_matrix.shape[0])
model = multivariate_normal(mean=mu, cov=cov_matrix)
log_p_train = model.logpdf(X_train_full.values)
log_p_val = model.logpdf(X_val.values)
best_epsilon = 0
best_f1 = 0
epsilons = np.linspace(min(log_p_val), max(log_p_val), 1000)
for epsilon in epsilons:
    predictions = (log_p_val < epsilon).astype(int)
    f1 = f1_score(y_val, predictions)
    if f1 > best_f1:
        best_f1 = f1
        best_epsilon = epsilon
print("\nOptimal Threshold (epsilon):", best_epsilon)
print("Best F1 Score:", best_f1)
y_pred = (log_p_val < best_epsilon).astype(int)
print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))
print("\nClassification Report:")
print(classification_report(y_val, y_pred))
def predict_transaction(new_data):
    new_data = np.array(new_data).reshape(1, -1)
    log_prob = model.logpdf(new_data)
    if log_prob < best_epsilon:
        return "Fraudulent Transaction"
    else:
        return "Normal Transaction"
sample = X.iloc[0].values
print("\nPrediction for sample transaction:")
print(predict_transaction(sample))