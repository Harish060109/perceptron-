import numpy as np
import matplotlib.pyplot as plt
class SingleLayerPerceptron:
    def __init__(self, learning_rate=0.1, max_iter=10000):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_features = X.shape[1]
        self.weights = np.random.uniform(-0.5, 0.5, n_features)
        self.bias = np.random.uniform(-0.5, 0.5)

        for epoch in range(self.max_iter):
            errors = 0 
            for i, (xi, target) in enumerate(zip(X, y)):
                net_input = np.dot(xi, self.weights) + self.bias
                prediction = 1 if net_input >= 0 else 0
                error = target - prediction
                
                if error != 0:
                    self.weights += self.learning_rate * error * xi 
                    self.bias += self.learning_rate * error
                    errors += 1 
            
            if errors == 0:
                break

    def predict(self, X):
        net_input = np.dot(X, self.weights) + self.bias
        return (net_input >= 0).astype(int) 
class MLP:
    def __init__(self, hidden_size=2, learning_rate=0.5, max_iter=1000):
        self.hidden_size = hidden_size 
        self.learning_rate = learning_rate 
        self.max_iter = max_iter
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self.intermediate_steps = []

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    def fit(self, X, y):
        n_features = X.shape[1]
        self.W1 = np.random.uniform(-0.5, 0.5, (n_features, self.hidden_size))
        self.b1 = np.random.uniform(-0.5, 0.5, (1, self.hidden_size))
        self.W2 = np.random.uniform(-0.5, 0.5, (self.hidden_size, 1))
        self.b2 = np.random.uniform(-0.5, 0.5, (1, 1))
        self.intermediate_steps = []

        for epoch in range(self.max_iter):
            I_hidden = np.dot(X, self.W1) + self.b1 
            O_hidden = self.sigmoid(I_hidden)
            I_output = np.dot(O_hidden, self.W2) + self.b2
            O_output = self.sigmoid(I_output)
            loss = np.mean((y.reshape(-1, 1) - O_output) ** 2)
            current_predictions = (O_output.flatten() > 0.5).astype(int)
            current_accuracy = np.mean(current_predictions == y)
            if epoch < 2:
                self.intermediate_steps.append({
                    'epoch': epoch + 1,
                    'forward': {
                        'I_hidden': I_hidden.copy(),
                        'O_hidden': O_hidden.copy(),
                        'I_output': I_output.copy(),
                        'O_output': O_output.copy(),
                        'predictions': current_predictions.copy(),
                        'accuracy': current_accuracy,
                        'loss': loss
                    }
                })
            output_error = y.reshape(-1, 1) - O_output

            output_delta = output_error * self.sigmoid_derivative(O_output)

            hidden_error = output_delta.dot(self.W2.T)

            hidden_delta = hidden_error * self.sigmoid_derivative(O_hidden)
            if epoch < 2:
                self.intermediate_steps[-1]['backward'] = {
                    'output_error': output_error.copy(),
                    'output_delta': output_delta.copy(),
                    'hidden_error': hidden_error.copy(),
                    'hidden_delta': hidden_delta.copy(),
                    'W1_old': self.W1.copy(),
                    'W2_old': self.W2.copy(),
                    'b1_old': self.b1.copy(),
                    'b2_old': self.b2.copy()
                }
            self.W2 += self.learning_rate * O_hidden.T.dot(output_delta)
            self.b2 += self.learning_rate * np.sum(output_delta, axis=0, keepdims=True)
            self.W1 += self.learning_rate * X.T.dot(hidden_delta)

            self.b1 += self.learning_rate * np.sum(hidden_delta, axis=0, keepdims=True)

            if epoch < 2:
                self.intermediate_steps[-1]['backward'].update({
                    'W1_new': self.W1.copy(),
                    'W2_new': self.W2.copy(),
                    'b1_new': self.b1.copy(),
                    'b2_new': self.b2.copy()
                })

            if loss < 1e-6:
                break

    def predict(self, X):

        I_hidden = np.dot(X, self.W1) + self.b1
        O_hidden = self.sigmoid(I_hidden)
        I_output = np.dot(O_hidden, self.W2) + self.b2
        O_output = self.sigmoid(I_output)

        return (O_output.flatten() > 0.5).astype(int)

def print_intermediate_steps(model, dataset_name):
    print("=" * 80)
    print(f"INTERMEDIATE STEPS - {dataset_name}")
    print("=" * 80)
    for step in model.intermediate_steps:
        print(f"\nEPOCH {step['epoch']}:")
        print("-" * 40)
        print("FORWARD PROPAGATION:")
        print(f"Hidden Layer Input (I_hidden):\n{np.round(step['forward']['I_hidden'], 4)}")
        print(f"Hidden Layer Output (O_hidden):\n{np.round(step['forward']['O_hidden'], 4)}")
        print(f"Output Layer Input (I_output):\n{np.round(step['forward']['I_output'], 4)}")
        print(f"Output Layer Output (O_output):\n{np.round(step['forward']['O_output'], 4)}")
        print(f"Predictions: {step['forward']['predictions']}")
        print(f"Accuracy: {step['forward']['accuracy']:.4f}")
        print(f"Loss: {step['forward']['loss']:.4f}")
        print("\nBACKWARD PROPAGATION:")
        print(f"Output Error:\n{np.round(step['backward']['output_error'], 4)}")
        print(f"Output Delta:\n{np.round(step['backward']['output_delta'], 4)}")
        print(f"Hidden Error:\n{np.round(step['backward']['hidden_error'], 4)}")
        print(f"Hidden Delta:\n{np.round(step['backward']['hidden_delta'], 4)}")
        print("\nWEIGHT UPDATES:")
        print(f"W1 (before):\n{np.round(step['backward']['W1_old'], 4)}")
        print(f"W1 (after):\n{np.round(step['backward']['W1_new'], 4)}")
        print(f"W2 (before):\n{np.round(step['backward']['W2_old'], 4)}")
        print(f"W2 (after):\n{np.round(step['backward']['W2_new'], 4)}")
        print(f"b1 (before): {np.round(step['backward']['b1_old'], 4)}")
        print(f"b1 (after): {np.round(step['backward']['b1_new'], 4)}")
        print(f"b2 (before): {np.round(step['backward']['b2_old'], 4)}")
        print(f"b2 (after): {np.round(step['backward']['b2_new'], 4)}")

def plot_decision_boundary(X, y, model, title):
    plt.figure(figsize=(8, 6))
    color_schemes = {
        "Single Layer Perceptron AND Gate": ["lightgreen", "green"],
        "Single Layer Perceptron OR Gate": ["lightblue", "dodgerblue"],
        "Single Layer Perceptron XOR Gate": ["lavender", "purple"],
        "MLP AND Gate": ["lightgreen", "green"],
        "MLP XOR Gate": ["lavender", "purple"]
    }
    
    region_color, point_color = color_schemes.get(title, ["lightgray", "black"])
    for label in np.unique(y):
        X_label = X[np.array(y) == label]
        color = point_color if label == 1 else region_color
        plt.scatter(X_label[:, 0], X_label[:, 1],
                    c=[color], edgecolors='black', s=100, label=f"Class {label}")

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                          np.linspace(y_min, y_max, 200))
    
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid).reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.2, colors=[region_color, point_color])

    if len(X) == 4 and np.array_equal(X, np.array([[0,0], [0,1], [1,0], [1,1]])):
        for i, (x_val, y_val) in enumerate(X):
            plt.annotate(f'({int(x_val)}, {int(y_val)})', (x_val, y_val),
                          xytext=(5, 5), textcoords='offset points',
                          fontsize=10)
    plt.xlabel('I1' if 'Gate' in title else 'Feature 1', fontsize=12)
    plt.ylabel('I2' if 'Gate' in title else 'Feature 2', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def run_comparison():

    X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_and = np.array([0, 0, 0, 1])
    
    X_or = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_or = np.array([0, 1, 1, 1])

    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([0, 1, 1, 0])

    perceptron_and = SingleLayerPerceptron(learning_rate=0.1, max_iter=100)
    perceptron_and.fit(X_and, y_and)
    plot_decision_boundary(X_and, y_and, perceptron_and, "Single Layer Perceptron AND Gate")
    
    perceptron_or = SingleLayerPerceptron(learning_rate=0.1, max_iter=100)
    perceptron_or.fit(X_or, y_or)
    plot_decision_boundary(X_or, y_or, perceptron_or, "Single Layer Perceptron OR Gate")
    
    perceptron_xor = SingleLayerPerceptron(learning_rate=0.1, max_iter=1000)
    perceptron_xor.fit(X_xor, y_xor)
    plot_decision_boundary(X_xor, y_xor, perceptron_xor, "Single Layer Perceptron XOR Gate")
    mlp_and = MLP(hidden_size=2, learning_rate=1.0, max_iter=1000)
    mlp_and.fit(X_and, y_and)
    plot_decision_boundary(X_and, y_and, mlp_and, "MLP AND Gate")
    print_intermediate_steps(mlp_and, "AND GATE MLP")
    
    mlp_xor = MLP(hidden_size=4, learning_rate=0.8, max_iter=2000)
    mlp_xor.fit(X_xor, y_xor)
    plot_decision_boundary(X_xor, y_xor, mlp_xor, "MLP XOR Gate")
    print_intermediate_steps(mlp_xor, "XOR GATE MLP")

if __name__ == "__main__":
    run_comparison()