import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestCentroid
import joblib

df = pd.read_csv("iris dataset.csv")
X = df.drop("species", axis=1)


model = AgglomerativeClustering(n_clusters=3)
model.fit(X)


centroid_model = NearestCentroid()
centroid_model.fit(X, model.labels_)

joblib.dump(centroid_model, "centroid_model.pkl")
print("Model saved as centroid_model.pkl")
