# import os
# import pandas as pd
# import numpy as np
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers  # type: ignore
# from sklearn.metrics.pairwise import cosine_similarity

# # ============================================================
# # CONFIGURACIÓN
# # ============================================================
# DATA_FOLDER = "data"
# CSV_FILENAME = "IdentificacionInventariosNormalizado.csv"
# OUTPUT_EMBEDDINGS = "text_embeddings.csv"

# MAX_TOKENS = 10000      # Tamaño máximo del vocabulario
# MAX_LEN = 100           # Longitud máxima de secuencia
# EMBED_DIM = 128         # Dimensión de los embeddings
# LSTM_UNITS = 64         # Unidades en la capa LSTM
# DENSE_UNITS = 128       # Tamaño de la capa densa final
# BATCH_SIZE = 32

# # Semillas para reproducibilidad
# np.random.seed(42)
# tf.random.set_seed(42)


# # ============================================================
# # 1️⃣ CARGAR DATOS
# # ============================================================
# def load_data():
#     path = os.path.join(DATA_FOLDER, CSV_FILENAME)
#     df = pd.read_csv(path, encoding='latin-1', sep=',', dtype=str)

#     df.columns = df.columns.str.strip()                # eliminar espacios
#     df.columns = df.columns.str.replace('\ufeff', '')  # eliminar BOM si existe

#     print("✅ Columnas detectadas:", df.columns.tolist())
#     print("🔹 Primeras filas del dataframe:")
#     print(df.head(3))
#     print(f"✅ CSV cargado desde {path} ({len(df)} filas)")
#     return df


# # ============================================================
# # 2️⃣ PREPROCESAMIENTO BÁSICO
# # ============================================================
# def preprocess_text(text):
#     if pd.isna(text):
#         return " "
#     text = str(text).lower()
#     text = tf.strings.regex_replace(text, r"[^\w\s]", " ")
#     text = tf.strings.regex_replace(text, r"\s+", " ")
#     return tf.strings.strip(text)


# # ============================================================
# # 3️⃣ CONSTRUIR VECTORIZADOR
# # ============================================================
# def build_vectorizer(texts):
#     vectorizer = layers.TextVectorization(
#         max_tokens=MAX_TOKENS,
#         output_mode="int",
#         output_sequence_length=MAX_LEN,
#         standardize=None
#     )
#     vectorizer.adapt(texts)
#     print("✅ Vectorizador adaptado al vocabulario del dataset.")
#     return vectorizer


# # ============================================================
# # 4️⃣ CONSTRUIR ENCODER (BiLSTM + Dense)
# # ============================================================
# def build_encoder(vectorizer):
#     inputs = keras.Input(shape=(1,), dtype=tf.string, name="text_input")
#     x = vectorizer(inputs)
#     x = layers.Embedding(input_dim=MAX_TOKENS, output_dim=EMBED_DIM, mask_zero=True)(x)
#     x = layers.Bidirectional(layers.LSTM(LSTM_UNITS, return_sequences=True))(x)
#     x = layers.GlobalAveragePooling1D()(x)
#     x = layers.Dense(DENSE_UNITS, activation="relu")(x)
#     outputs = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(x)

#     model = keras.Model(inputs, outputs, name="text_encoder")
#     print("✅ Encoder construido correctamente.")
#     model.summary()
#     return model


# # ============================================================
# # 5️⃣ GENERAR EMBEDDINGS
# # ============================================================
# def generate_embeddings(encoder, texts):
#     print("🔄 Generando embeddings, por favor espera...")
#     texts_tensor = tf.constant(texts)
#     embeddings = encoder.predict(texts_tensor, batch_size=BATCH_SIZE, verbose=1)
#     print(f"✅ Embeddings generados. Shape: {embeddings.shape}")
#     return embeddings


# # ============================================================
# # 6️⃣ GUARDAR RESULTADOS (DNI + embeddings)
# # ============================================================
# def save_embeddings(df, embeddings):
#     # Crear dataframe de embeddings
#     emb_df = pd.DataFrame(embeddings, columns=[f"emb_{i}" for i in range(embeddings.shape[1])])

#     # Añadir columna DNI
#     if "DNI" not in df.columns:
#         raise ValueError("❌ No se encontró la columna 'DNI' en el CSV original.")
#     result = pd.concat([df["DNI"].reset_index(drop=True), emb_df], axis=1)

#     # Guardar CSV
#     output_path = os.path.join(DATA_FOLDER, OUTPUT_EMBEDDINGS)
#     result.to_csv(output_path, index=False)
#     print(f"💾 Embeddings guardados en {output_path} (con columna DNI)")


# # ============================================================
# # 🚀 MAIN PIPELINE
# # ============================================================
# if __name__ == "__main__":
#     df = load_data()

#     # Validar y preparar las columnas necesarias
#     for col in ['DESCRIP', 'MATRIC', 'MODELO', 'FABRICANTEMARCA']:
#         if col not in df.columns:
#             raise ValueError(f"❌ No se encontró la columna '{col}' en el CSV.")
#         df[col] = df[col].fillna(" ").astype(str)

#     # Concatenar las 4 columnas en un texto único por fila
#     texts = (df['DESCRIP'] + ' ' + df['MATRIC'] + ' ' +
#              df['MODELO'] + ' ' + df['FABRICANTEMARCA']).tolist()

#     # Generar embeddings
#     vectorizer = build_vectorizer(texts)
#     encoder = build_encoder(vectorizer)
#     embeddings = generate_embeddings(encoder, texts)
#     save_embeddings(df, embeddings)

#     # Mostrar primeros embeddings
#     print("\nPrimeros 3 embeddings:")
#     for i, emb in enumerate(embeddings[:3]):
#         print(f"Embedding fila {i}: {emb[:5]}...")

#     # Ejemplo de similitud
#     sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
#     print(f"\nSimilitud entre fila 0 y 1: {sim:.4f}")

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

# ===========================
# ⚙️ PARÁMETROS GLOBALES
# ===========================
SIMILARITY_THRESHOLD = 0.6

# ===========================
# 🔧 FUNCIONES AUXILIARES
# ===========================

def load_embeddings(path: str) -> np.ndarray:
    #Carga un CSV de embeddings y lo devuelve como np.ndarray con numpy
    df = pd.read_csv(path)
    return df.values

def build_nn_index(embeddings: np.ndarray, metric='cosine', n_jobs=-1) -> NearestNeighbors:
    #Crea un índice de vecinos más cercanos sobre los embeddings de referencia
    nn = NearestNeighbors(n_neighbors=1, metric=metric, n_jobs=n_jobs)
    nn.fit(embeddings)
    return nn

def find_best_matches(nn: NearestNeighbors, query_embeddings: np.ndarray):
    #Encuentra el vecino más cercano de cada embedding de consulta
    dists, idxs = nn.kneighbors(query_embeddings, n_neighbors=1)
    return dists.ravel(), idxs.ravel()

def summarize_results(name, dists):
    #Muestra estadísticas sobre las distancias encontradas
    similarities = 1 - dists
    above = (similarities >= SIMILARITY_THRESHOLD).sum()
    below = (similarities < SIMILARITY_THRESHOLD).sum()

    print(f"\nResultados para {name}:")
    print(f"   Total registros: {len(similarities)}")
    print(f"   Coincidencias sobre umbral ({SIMILARITY_THRESHOLD}): {above}")
    print(f"   Por debajo del umbral: {below}")
    print(f"   Similitud media: {similarities.mean():.3f}")

    # Top 5 más similares y menos similares
    top_idx = np.argsort(similarities)[-5:][::-1]
    low_idx = np.argsort(similarities)[:5]

    print("\nTop 5 coincidencias más similares:")
    for i in top_idx:
        print(f"   [{i}] similitud={similarities[i]:.3f}")

    print("\n5 coincidencias menos similares:")
    for i in low_idx:
        print(f"   [{i}] similitud={similarities[i]:.3f}")


# ===========================
# PROCESO PRINCIPAL
# ===========================
if __name__ == "__main__":
    print("Iniciando comparación de embeddings...")

    # Cargar embeddings
    emb_inventarios = load_embeddings("data/embeddings_inventarios.csv")
    emb_cordoba = load_embeddings("data/embeddings_cordoba.csv")
    emb_macarena = load_embeddings("data/embeddings_macarena.csv")

    # Crear índice sobre inventarios
    print("\nConstruyendo índice de inventarios...")
    nn_index = build_nn_index(emb_inventarios)

    # Córdoba
    print("\nComparando Córdoba vs Inventarios...")
    dists_cordoba, idxs_cordoba = find_best_matches(nn_index, emb_cordoba)
    summarize_results("Córdoba", dists_cordoba)

    # Macarena
    print("\nComparando Macarena vs Inventarios...")
    dists_macarena, idxs_macarena = find_best_matches(nn_index, emb_macarena)
    summarize_results("Macarena", dists_macarena)

    print("\nComparación completada.")
