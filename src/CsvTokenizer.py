import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers  # type: ignore
import re
import unicodedata

# ============================================================
# CONFIGURACIÓN GLOBAL
# ============================================================
DATA_FOLDER = "data"

FILES_CONFIG = {
    "IdentificacionInventariosNormalizado.csv": {
        "cols": ["DESCRIP", "MODELO", "FABRICANTEMARCA"],
        "output": "embeddings_inventarios.csv",
    },
    "PruebaCordobaNormalizado.csv": {
        "cols": ["DESCRIP", "FABRICANTEMARCA", "MODELO"],
        "output": "embeddings_cordoba.csv",
    },
    "InventarioMacarenaNormalizado.csv": {
        "cols": ["DESCRIP", "FABRICANTEMARCA", "MODELO"],
        "output": "embeddings_macarena.csv",
    },
}

FILES_SIN_MATCH = {
    "InventarioMacarenaNormalizadosinMatch.csv": {
        "cols": ["DESCRIPCION_proy", "MARCA_proy", "MODELO_proy"],
        "output": "embeddings_macarena_sinmatch.csv",
    },
    "InventarioSonEspasesNormalizadosinMatch.csv": {
        "cols": ["DESCRIPCION_proy", "MARCA_proy", "MODELO_proy"],
        "output": "embeddings_sonespases_sinmatch.csv",
    },
    "InventarioVirgendelRocioNormalizadosinMatch.csv": {
        "cols": ["DESCRIPCION_proy", "MARCA_proy", "MODELO_proy"],
        "output": "embeddings_virgendelrocio_sinmatch.csv",
    },
}

MAX_TOKENS = 20000
MAX_LEN = 100
EMBED_DIM = 256
LSTM_UNITS = 128
DENSE_UNITS = 256
BATCH_SIZE = 32

np.random.seed(42)
tf.random.set_seed(42)

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
def clean_text(text):
    text = str(text).lower()
    text = ''.join(c for c in unicodedata.normalize('NFD', text)
                   if unicodedata.category(c) != 'Mn')
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_csv(filename):
    path = os.path.join(DATA_FOLDER, filename)
    df = pd.read_csv(path, encoding='latin-1', sep=',', dtype=str)
    df.columns = df.columns.str.strip().str.replace('\ufeff', '')
    print(f"\nCargando archivo: {filename} ({len(df)} filas)")
    print(f"Columnas detectadas: {df.columns.tolist()}")
    return df

def build_vectorizer(all_texts):
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=MAX_LEN,
        standardize=None
    )
    vectorizer.adapt(all_texts)
    return vectorizer

def build_encoder(vectorizer):
    inputs = keras.Input(shape=(1,), dtype=tf.string)
    x = vectorizer(inputs)
    x = layers.Embedding(input_dim=MAX_TOKENS, output_dim=EMBED_DIM, mask_zero=True)(x)
    x = layers.Bidirectional(layers.LSTM(LSTM_UNITS, return_sequences=True))(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(DENSE_UNITS, activation="relu")(x)
    outputs = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(x)
    return keras.Model(inputs, outputs)

def generate_embeddings(encoder, texts):
    texts_tensor = tf.constant(texts)
    embeddings = encoder.predict(texts_tensor, batch_size=BATCH_SIZE, verbose=1)
    print(f"Embeddings generados. Shape: {embeddings.shape}")
    return embeddings

def save_embeddings(embeddings, output_file):
    emb_df = pd.DataFrame(embeddings, columns=[f"emb_{i}" for i in range(embeddings.shape[1])])
    output_path = os.path.join(DATA_FOLDER, output_file)
    emb_df.to_csv(output_path, index=False)
    print(f"Embeddings guardados en {output_path}")

def process_file(filename, config, vectorizer, encoder):
    # Cargar CSV
    df = load_csv(filename)

    # Columnas originales que vienen en la configuración
    cols_to_use = config["cols"].copy()

    # Forzar todas las columnas originales a string antes de combinarlas
    for c in config["cols"]:
        df[c] = df[c].fillna(" ").astype(str)

    # Crear columna text_combined (combinación de las columnas principales)
    df["text_combined"] = df[config["cols"]].agg(lambda x: " ".join(x.astype(str)), axis=1)

    # Crear combinaciones adicionales opcionales
    if "FABRICANTEMARCA" in df.columns and "MODELO" in df.columns:
        df["marca_modelo"] = df["FABRICANTEMARCA"].fillna("").astype(str) + " " + df["MODELO"].fillna("").astype(str)
    if "FABRICANTEMARCA" in df.columns and "DESCRIP" in df.columns:
        df["marca_descripcion"] = df["FABRICANTEMARCA"].fillna("").astype(str) + " " + df["DESCRIP"].fillna("").astype(str)

    # Añadir estas columnas a las que se van a usar para generar embeddings
    extra_cols = ["text_combined", "marca_modelo", "marca_descripcion"]
    for c in extra_cols:
        if c in df.columns and c not in cols_to_use:
            cols_to_use.append(c)

    # Verificar que todas las columnas existen
    missing = [c for c in cols_to_use if c not in df.columns]
    if missing:
        print(f"El archivo {filename} no contiene las columnas requeridas: {missing}")
        return

    # Limpiar el texto de todas las columnas a usar
    for c in cols_to_use:
        df[c] = df[c].fillna(" ").astype(str).map(clean_text)

    # Combinar todas las columnas en un solo string por fila
    texts = df[cols_to_use].agg(" ".join, axis=1).tolist()
    print(f"Generando embeddings para {filename} con {len(texts)} textos...")

    # Generar embeddings
    embeddings = generate_embeddings(encoder, texts)

    # Guardar embeddings
    save_embeddings(embeddings, config["output"])
    return embeddings

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("Iniciando generación de embeddings...\n")

    # Crear vectorizador y encoder a partir de todos los textos
    all_texts = []
    for filename, cfg in FILES_CONFIG.items():
        df = load_csv(filename)
        for c in cfg["cols"]:
            df[c] = df[c].fillna(" ").astype(str).map(clean_text)
        texts = df[cfg["cols"]].agg(" ".join, axis=1).tolist()
        all_texts.extend(texts)

    vectorizer = build_vectorizer(all_texts)
    encoder = build_encoder(vectorizer)
    encoder.summary()

    # Procesar CSV normales
    for filename, cfg in FILES_CONFIG.items():
        try:
            process_file(filename, cfg, vectorizer, encoder)
        except Exception as e:
            print(f"Error procesando {filename}: {e}")

    # Procesar CSV sin match
    for filename, cfg in FILES_SIN_MATCH.items():
        try:
            process_file(filename, cfg, vectorizer, encoder)
        except Exception as e:
            print(f"Error procesando {filename}: {e}")

    print("\nProceso completado para todos los archivos.")
