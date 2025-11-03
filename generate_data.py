import pandas as pd

from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X, y = make_classification(
    n_samples=10000,
    n_features=768,
    n_informative=8,
    n_redundant=0,
    n_classes=3,
    random_state=42
)
k = 3

df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
print(df.head())

df.to_csv('data.csv', index=False, header=False)

knn = KNeighborsClassifier(n_neighbors=k+1, n_jobs=-1)
knn.fit(X, y)
distances, indicies = knn.kneighbors(X)
distances, indicies = distances[:, 1:], indicies[:, 1:]

pd.DataFrame(distances).to_csv('distances.csv', index=False, header=False)
pd.DataFrame(indicies).to_csv('indicies.csv', index=False, header=False)
