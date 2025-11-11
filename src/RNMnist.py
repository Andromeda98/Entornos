import tensorflow as tf
from tensorflow.keras import Sequential # type: ignore
from tensorflow.keras.layers import Flatten, Dense # type: ignore
from tensorflow.keras.datasets import mnist # type: ignore
import matplotlib.pyplot as plt


(x_train, y_train),(x_test, y_test) = mnist.load_data()

x_train = x_train/255.0
x_test = x_test/255.0


model = Sequential({
    Flatten(input_shape=(28,28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
})

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("modelo compilado correctamente")

history = model.fit(x_train, y_train, epochs = 5)


test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"Precision en el conjunto de prueba: {test_accuracy:.2f}")



predicciones = model.predict(x_test[:5])
clases_predichas = predicciones.argmax(axis=1)


print("visualizando predicciones...")
for i in range(5):
    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Prediccion: {clases_predichas[i]}, Real : {y_test[i]}")
    plt.axis("off")

