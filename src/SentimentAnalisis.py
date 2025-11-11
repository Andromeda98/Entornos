import os
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential #type: ignore
from tensorflow.keras.layers import Dense, Embedding, LSTM #type: ignore
from tensorflow.keras.preprocessing.text import Tokenizer #type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences #type: ignore

# ---------------------------
# Cargar datos
# ---------------------------
data_path = os.path.join("data", "IMDB_Dataset.csv")
data = pd.read_csv(data_path)

print(f"Shape: {data.shape}")
print(data.head())
print("Distribución de sentimientos:\n", data["sentiment"].value_counts())

# Convertir labels a 0 y 1
data.replace({"sentiment": {"positive": 1, "negative": 0}}, inplace=True)
print("Distribución después de mapear:\n", data["sentiment"].value_counts())

# ---------------------------
# Separar entrenamiento y prueba
# ---------------------------
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
print(f"Train shape: {train_data.shape}, Test shape: {test_data.shape}")

# ---------------------------
# Tokenización
# ---------------------------
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(train_data["review"])

X_train = pad_sequences(tokenizer.texts_to_sequences(train_data["review"]), maxlen=200)
X_test = pad_sequences(tokenizer.texts_to_sequences(test_data["review"]), maxlen=200)
print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

Y_train = train_data["sentiment"].values
Y_test = test_data["sentiment"].values

# ---------------------------
# Crear modelo
# ---------------------------
model = Sequential()
model.add(Embedding(input_dim=5000, output_dim=128, input_length=200))
model.add(LSTM(128, dropout=0.2))
model.add(Dense(1, activation="sigmoid"))

model.summary()

# ---------------------------
# Compilar y entrenar
# ---------------------------
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, Y_train, epochs=5, batch_size=64, validation_split=0.2, verbose=1)

# ---------------------------
# Evaluar modelo
# ---------------------------
loss, accuracy = model.evaluate(X_test, Y_test)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")

# ---------------------------
# Función para predecir sentimiento
# ---------------------------
def predict_sentiment(review):
    sequence = tokenizer.texts_to_sequences([review])
    padded_sequence = pad_sequences(sequence, maxlen=200)
    prediction = model.predict(padded_sequence, verbose=0)
    sentiment = "positive" if prediction[0][0] > 0.5 else "negative"
    return sentiment

# ---------------------------
# Ejemplos
# ---------------------------
examples = [
    "This movie was fantastic. I loved it.",
    "This movie was not that good",
    "This movie was ok but not that good."
]

for review in examples:
    print(f"Review: {review} -> {predict_sentiment(review)}")
