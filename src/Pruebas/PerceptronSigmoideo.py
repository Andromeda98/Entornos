import numpy as np

class SigmoidPerceptron:
    def __init__(self, input_size):
        self.weights = np.random.randn(input_size)
        self.bias = np.random.randn(1)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict(self, inputs):
        weighted_sum = np.dot(inputs, self.weights) + self.bias
        return self.sigmoid(weighted_sum)

    def fit(self, inputs, targets, learning_rate, num_epochs):
        num_examples = inputs.shape[0]

        for epoch in range(num_epochs):
            for i in range(num_examples):
                input_vector = inputs[i]
                target = targets[i]

                prediction = self.predict(input_vector)
                error = target - prediction

                # Gradientes
                gradient_weights = error * prediction * (1 - prediction) * input_vector
                gradient_bias = error * prediction * (1 - prediction)

                # Actualización de parámetros
                self.weights += learning_rate * gradient_weights
                self.bias += learning_rate * gradient_bias

    def evaluate(self, inputs, targets):
        correct = 0

        for input_vector, target in zip(inputs, targets):
            prediction = self.predict(input_vector)

            predicted_class = 1 if prediction >= 0.5 else 0

            if predicted_class == target:
                correct += 1

        accuracy = correct / len(inputs)
        return accuracy
