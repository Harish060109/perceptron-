import random
import matplotlib.pyplot as plt
 
class Perceptron:
    def __init__(self, lr=0.1, epochs=10):
        self.lr = lr
        self.epochs = epochs
        self.w = []
        self.b = 0
 
    def dot(self, x, w):
        """Compute dot product of two vectors"""
        return sum(x[i] * w[i] for i in range(len(x)))
 
    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0])
        self.w = [0.0] * n_features
        self.b = 0.0
 
        for epoch in range(self.epochs):
            errors = 0
            print(f"\nEpoch {epoch+1}/{self.epochs}")
            for i in range(n_samples):
                linear_output = self.dot(X[i], self.w) + self.b
                y_pred = 1 if linear_output >= 0 else -1
                if y[i] * linear_output <= 0:
                    for j in range(n_features):
                        self.w[j] += self.lr * y[i] * X[i][j]
                    self.b += self.lr * y[i]
                    errors += 1
                    print(f" Misclassified {X[i]}, label={y[i]}, "
                          f"updated weights={self.w}, bias={self.b}")
            print(f" End of epoch {epoch+1}: weights={self.w}, bias={self.b}, errors={errors}")
            if errors == 0:
                print("Dataset perfectly classified. Stopping training.")
                break
 
    def predict(self, X):
        preds = []
        for x in X:
            linear_output = self.dot(x, self.w) + self.b
            preds.append(1 if linear_output >= 0 else -1)
        return preds

def plot_decision_boundary(X, y, model, title="Decision Boundary"):
    x_min = min([pt[0] for pt in X]) - 0.5
    x_max = max([pt[0] for pt in X]) + 0.5
    y_min = min([pt[1] for pt in X]) - 0.5
    y_max = max([pt[1] for pt in X]) + 0.5
 
    xs, ys, cs = [], [], []
    step = 0.05
    xx = x_min
    while xx <= x_max:
        yy = y_min
        while yy <= y_max:
            pred = model.predict([[xx, yy]])[0]
            xs.append(xx)
            ys.append(yy)
            cs.append("lightblue" if pred == -1 else "lightcoral")
            yy += step
        xx += step
 
    plt.scatter(xs, ys, c=cs, alpha=0.3, marker='s')
    for i in range(len(X)):
        plt.scatter(X[i][0], X[i][1],
                    c='blue' if y[i] == -1 else 'red',
                    edgecolors='k', s=100)
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True)
    plt.show()

new_datasets = {
    "Custom Linear": (
        [[1, 2], [2, 1], [1, 1], [2, 2], 
         [4, 4], [5, 5], [4, 5], [5, 4]],

        [-1, -1, -1, -1, 1, 1, 1, 1]
    )
}
 
for name, (X, y) in new_datasets.items():
    print(f"\n=== Training on {name} ===")
    model = Perceptron(lr=0.5, epochs=20) 
    model.fit(X, y)
    plot_decision_boundary(X, y, model, title=name)