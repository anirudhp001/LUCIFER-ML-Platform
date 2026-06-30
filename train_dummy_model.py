import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import json

# Simulate the Gesture (6D) dataset
np.random.seed(42)
mu = [[2.1,.3,-1.2,.5,1.8,-.3],[.2,2.8,.1,-.4,.2,1.6],[-.3,-.5,.8,2.2,-1.1,2.4],[.1,.2,.3,.1,.2,.1]]
sc = [.6,.5,.8,.4,.7,.5]
X = []
for c in range(4):
    for i in range(30):
        # same logic as js gen()
        X.append([mu[c][d] + np.random.randn()*sc[d]*(0.3 if c==3 else 1) for d in range(6)])

X = np.array(X, dtype=np.float32)

scaler = StandardScaler()
X_s = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
pca.fit(X_s)

# Save standard scaler params & PCA components
np.save("lucifer_pca_mean.npy", scaler.mean_)
np.save("lucifer_pca_scale.npy", scaler.scale_)
np.save("lucifer_pca_components.npy", pca.components_)

print("Model artifacts saved.")
