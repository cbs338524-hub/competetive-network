import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

cluster1 = np.random.randn(100,2) + np.array([2,2])
cluster2 = np.random.randn(100,2) + np.array([-2,-2])
cluster3 = np.random.randn(100,2) + np.array([2,-2])

data = np.vstack((cluster1, cluster2, cluster3))

n_neurons = 3
learning_rate = 0.1
epochs = 100

weights = np.random.randn(n_neurons,2)

for epoch in range(epochs):

    for x in data:

        distances = np.linalg.norm(weights - x, axis=1)

        winner = np.argmin(distances)

        weights[winner] = weights[winner] + learning_rate*(x - weights[winner])

plt.scatter(data[:,0], data[:,1], c='gray', alpha=0.5)
plt.scatter(weights[:,0], weights[:,1], c='red', s=200)
plt.title("Competitive Learning Network")
plt.show()