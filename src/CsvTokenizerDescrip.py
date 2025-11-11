import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import re
import unicodedata
import wordninja # asegúrate de instalarlo con: pip install wordninja

# ============================================================
# CONFIGURACIÓN GLOBAL
# ============================================================
DATA_FOLDER = "data"

FILES_CONFIG = {
    "IdentificacionInventariosNormalizado.csv": {
        "cols": ["DESCRIP"],
        "output": "embeddings_inventarios.csv",
    },
    "PruebaCordobaNormalizado.csv": {
        "cols": ["DESCRIP"],
        "output": "embeddings_cordoba.csv",
    },
    "InventarioMacarenaNormalizado.csv": {
        "cols": ["DESCRIP"],
        "output": "embeddings_macarena.csv",
    },
}

FILES_SIN_MATCH = {
    "InventarioMacarenaNormalizadosinMatch.csv": {
        "cols": ["DESCRIPCION_proy"],
        "output": "embeddings_macarena_sinmatch.csv",
    },
    "InventarioSonEspasesNormalizadosinMatch.csv": {
        "cols": ["DESCRIPCION_proy"],
        "output": "embeddings_sonespases_sinmatch.csv",
    },
    "InventarioVirgendelRocioNormalizadosinMatch.csv": {
        "cols": ["DESCRIPCION_proy"],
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
# FUNCIÓN DE LIMPIEZA MEJORADA
# ============================================================
def normalize_description(text):
    """Limpia y normaliza descripciones, separando palabras pegadas."""
    text = str(text).lower()
    text = ''.join(c for c in unicodedata.normalize('NFD', text)
                   if unicodedata.category(c) != 'Mn')  # eliminar acentos
    text = re.sub(r'[^a-z0-9]', ' ', text)  # mantener letras y números
    text = ' '.join(wordninja.split(text))  # separar palabras pegadas
    text = re.sub(r'\s+', ' ', text).strip()  # eliminar espacios extra
    return text

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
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
    df = load_csv(filename)
    col = config["cols"][0]
    if col not in df.columns:
        print(f" El archivo {filename} no contiene la columna requerida: {col}")
        return

    df[col] = df[col].fillna(" ").astype(str).map(normalize_description)
    texts = df[col].tolist()
    print(f"Generando embeddings para {filename} con {len(texts)} descripciones...")

    embeddings = generate_embeddings(encoder, texts)
    save_embeddings(embeddings, config["output"])
    return embeddings

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("Iniciando generación de embeddings solo con DESCRIP (limpieza avanzada)...\n")

    # Crear vectorizador y encoder a partir de todos los textos
    all_texts = []
    for filename, cfg in {**FILES_CONFIG, **FILES_SIN_MATCH}.items():
        df = load_csv(filename)
        col = cfg["cols"][0]
        if col not in df.columns:
            continue
        df[col] = df[col].fillna(" ").astype(str).map(normalize_description)
        all_texts.extend(df[col].tolist())

    vectorizer = build_vectorizer(all_texts)
    encoder = build_encoder(vectorizer)
    encoder.summary()

    # Procesar CSV normales y sin match
    for files_dict in [FILES_CONFIG, FILES_SIN_MATCH]:
        for filename, cfg in files_dict.items():
            try:
                process_file(filename, cfg, vectorizer, encoder)
            except Exception as e:
                print(f"Error procesando {filename}: {e}")

    print("\nProceso completado para todos los archivos.")
