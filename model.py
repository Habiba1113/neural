import numpy as np


class SimpleNeuralNetwork:
    def __init__(self):
        # Random weights in range [-0.5, 0.5]
        self.w1 = np.random.uniform(-0.5, 0.5)
        self.w2 = np.random.uniform(-0.5, 0.5)
        self.w3 = np.random.uniform(-0.5, 0.5)

        # Bias values
        self.b1 = 0.5
        self.b2 = 0.7

    def tanh(self, x):
        return np.tanh(x)

    def forward(self, x1, x2):
        # Hidden layer
        hidden_input = self.w1 * x1 + self.w2 * x2 + self.b1
        hidden_output = self.tanh(hidden_input)

        # Output layer
        final_input = self.w3 * hidden_output + self.b2
        final_output = self.tanh(final_input)

        return final_output


# =============================
# Running the Network
# =============================

# Inputs
x1 = 0.6
x2 = -0.3

# Create network object
network = SimpleNeuralNetwork()

# Forward pass
output = network.forward(x1, x2)

# Print result
print("Network Output:", output)