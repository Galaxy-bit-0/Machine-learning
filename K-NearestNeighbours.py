import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv(r"P:\mean_var_std_project\knn.csv")

X = df[['Weight(x2)']].values
y = df['Height(y2)'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def predict_one(X_train, y_train, x_new, k):
    distances = []
    for row in X_train:
        distances.append(euclidean_distance(row, x_new))
    distances = np.array(distances)
    sorted_index = np.argsort(distances)
    nearest = sorted_index[:k]
    return np.mean(y_train[nearest])

def predict(X_train, y_train, X_test, k):
    predictions = []
    for row in X_test:
        predictions.append(predict_one(X_train, y_train, row, k))
    return np.array(predictions)

preds = predict(X_train, y_train, X_test, 3)
print(preds[:23])
print(y_test[:5])
