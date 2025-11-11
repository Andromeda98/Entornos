# ==========================
#  Clasificación de SPAM con TensorFlow Hub (sin tensorflow_text)
# ==========================

import tensorflow as tf
import tensorflow_hub as hub #type:ignore
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ============
# 1. Cargar datos
# ============
df = pd.read_csv("./data/spam.csv")  # Asegúrate de que el CSV exista en ./data/spam.csv

print("Primeras filas del dataset:")
print(df.head())

print("\nDistribución de categorías:")
print(df['Category'].value_counts())

# ============
# 2. Balancear las clases
# ============
df_spam = df[df['Category'] == 'spam']
df_ham = df[df['Category'] == 'ham']

df_ham_downsampled = df_ham.sample(df_spam.shape[0])
df_balanced = pd.concat([df_ham_downsampled, df_spam])

print("\nDataset balanceado:")
print(df_balanced['Category'].value_counts())

df_balanced['spam'] = df_balanced['Category'].apply(lambda x: 1 if x == 'spam' else 0)

# ============
# 3. División de datos
# ============
X_train, X_test, y_train, y_test = train_test_split(
    df_balanced['Message'],
    df_balanced['spam'],
    stratify=df_balanced['spam'],
    test_size=0.2,
    random_state=42
)

print(f"\nTamaño del entrenamiento: {len(X_train)}, prueba: {len(X_test)}")

# ============
# 4. Cargar el modelo de embeddings
# ============
print("\nCargando modelo de embeddings desde TensorFlow Hub...")
embed = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
print("✅ Modelo de embeddings cargado correctamente.\n")

# ============
# 5. Crear y entrenar el modelo
# ============
# Definimos un modelo simple con embeddings + capas densas
def build_model():
    text_input = tf.keras.layers.Input(shape=[], dtype=tf.string)
    embedding = hub.KerasLayer(embed, trainable=False)(text_input)
    dense = tf.keras.layers.Dense(256, activation='relu')(embedding)
    dropout = tf.keras.layers.Dropout(0.3)(dense)
    output = tf.keras.layers.Dense(1, activation='sigmoid')(dropout)
    model = tf.keras.Model(inputs=[text_input], outputs=[output])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

model = build_model()

print(model.summary())

# ============
# 6. Entrenamiento
# ============
print("\nEntrenando el modelo...\n")
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ============
# 7. Evaluación
# ============
print("\nEvaluando el modelo...\n")
y_pred = (model.predict(X_test) > 0.5).astype("int32")

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))
