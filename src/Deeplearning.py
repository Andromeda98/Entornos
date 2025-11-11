import os
import re
import numpy as np
import pandas as pd
from typing import List
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers # type: ignore
from sklearn.neighbors import NearestNeighbors

# ---------------------------
# Config
# ---------------------------
MAX_TOKENS = 20000
MAX_LEN = 100
EMBED_DIM = 128
LSTM_UNITS = 64
SIMILARITY_THRESHOLD = 0.6
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ---------------------------
# Utilities: preprocessing
# ---------------------------
def preprocess_text(text: str) -> str:
    if pd.isna(text):
        return " "
    s = str(text).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else " "

def join_fields_for_embedding(row: pd.Series, fields: List[str]) -> str:
    return " ".join([str(row.get(f, "")) if pd.notna(row.get(f, "")) else " " for f in fields])

# ---------------------------
# Load CSV
# ---------------------------
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding='latin-1', sep=';', dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df

# ---------------------------
# Vectorization & Encoder
# ---------------------------
def build_text_vectorization(max_tokens=MAX_TOKENS, max_len=MAX_LEN) -> keras.layers.Layer:
    return layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode='int',
        output_sequence_length=max_len,
        standardize=None
    )

def build_encoder(max_tokens=MAX_TOKENS, embed_dim=EMBED_DIM, lstm_units=LSTM_UNITS, max_len=MAX_LEN):
    inputs = keras.Input(shape=(max_len,), dtype='int32')
    x = layers.Embedding(input_dim=max_tokens, output_dim=embed_dim, mask_zero=True)(inputs)
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True))(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(embed_dim, activation='relu')(x)
    outputs = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(x)
    return keras.Model(inputs, outputs, name='text_encoder')

# ---------------------------
# Prepare texts
# ---------------------------
def prepare_texts(df: pd.DataFrame, text_fields: List[str], text_col_name='text_combined') -> pd.DataFrame:
    df = df.copy()
    df[text_col_name] = df.apply(lambda r: join_fields_for_embedding(r, text_fields), axis=1)
    df[text_col_name] = df[text_col_name].apply(preprocess_text)
    return df

# ---------------------------
# Encode texts
# ---------------------------
def encode_texts(vectorizer, encoder, texts: List[str], batch_size=1024) -> np.ndarray:
    # Vectorizamos fuera de tf.data para evitar errores de tabla no inicializada
    vectorized = vectorizer(np.array(texts))
    embeddings = encoder.predict(vectorized, batch_size=batch_size, verbose=0)
    return embeddings

# ---------------------------
# Nearest neighbor search
# ---------------------------
def build_nn_index(embeddings: np.ndarray, metric='cosine', n_jobs=1) -> NearestNeighbors:
    nn = NearestNeighbors(n_neighbors=1, metric=metric, n_jobs=n_jobs)
    nn.fit(embeddings)
    return nn

def find_best_matches(nn: NearestNeighbors, query_embeddings: np.ndarray):
    dists, idxs = nn.kneighbors(query_embeddings, n_neighbors=1)
    return dists.ravel(), idxs.ravel()

# ---------------------------
# Pipeline
# ---------------------------
def run_pipeline(gmao_path: str, concursos_paths: List[str],
                 text_fields_gmao: List[str], text_fields_concursos: List[str],
                 gmao_id_col: str = 'DNI') -> pd.DataFrame:

    gmao = load_csv(gmao_path)
    concursos = pd.concat([load_csv(p) for p in concursos_paths], ignore_index=True)

    gmao = prepare_texts(gmao, text_fields_gmao, text_col_name='text_combined')
    concursos = prepare_texts(concursos, text_fields_concursos, text_col_name='text_combined')

    vectorizer = build_text_vectorization(max_tokens=MAX_TOKENS, max_len=MAX_LEN)
    combined_texts = pd.concat([gmao['text_combined'], concursos['text_combined']]).tolist()
    vectorizer.adapt(np.array(combined_texts))

    encoder = build_encoder(max_tokens=MAX_TOKENS, embed_dim=EMBED_DIM, lstm_units=LSTM_UNITS, max_len=MAX_LEN)

    gmao_embeddings = encode_texts(vectorizer, encoder, gmao['text_combined'].tolist())
    concursos_embeddings = encode_texts(vectorizer, encoder, concursos['text_combined'].tolist())

    nn = build_nn_index(gmao_embeddings, metric='cosine', n_jobs=4)
    dists, idxs = find_best_matches(nn, concursos_embeddings)
    similarities = 1.0 - dists

    results = []
    for i, row in concursos.iterrows():
        best_idx = int(idxs[i])
        sim = float(similarities[i])
        gmao_row = gmao.iloc[best_idx]
        results.append({
            'conc_idx': i,
            'conc_descrip': row.get('DESCRIP', ''),
            'conc_marca': row.get('MARCA', ''),
            'conc_modelo': row.get('MODELO', ''),
            'conc_serie': row.get('NDESERIE', row.get('MATRIC', '')),
            'gmao_idx': best_idx,
            'gmao_id': gmao_row.get(gmao_id_col, ''),
            'gmao_descrip': gmao_row.get('DESCRIP', ''),
            'gmao_marca': gmao_row.get('MARCA', ''),
            'gmao_modelo': gmao_row.get('MODELO', ''),
            'gmao_serie': gmao_row.get('MATRIC', ''),
            'similarity': sim
        })

    return pd.DataFrame(results)

# ---------------------------
# Summary
# ---------------------------
def resumen_coincidencias(nombre: str, df_results: pd.DataFrame, threshold: float = SIMILARITY_THRESHOLD):
    total = len(df_results)
    emparejados = df_results[df_results['similarity'] >= threshold]
    sin_emp = df_results[df_results['similarity'] < threshold]

    print(f"\n===== Resumen {nombre} =====")
    print(f"Total equipos: {total}")
    print(f"% de coincidencias (>= {threshold}): {len(emparejados)/total*100:.2f}%")
    print(f"Equipos emparejados: {len(emparejados)}")
    print(f"Equipos sin correspondencia: {len(sin_emp)}")

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    data_folder = "data"
    gmao_path = os.path.join(data_folder, "IdentificacionInventariosNormalizado.csv")
    macarena_path = os.path.join(data_folder, "InventarioMacarenaNormalizado.csv")
    cordoba_path = os.path.join(data_folder, "PruebaCordobaNormalizado.csv")

    results_mac = run_pipeline(
        gmao_path=gmao_path,
        concursos_paths=[macarena_path],
        text_fields_gmao=['DESCRIP', 'MARCA', 'MODELO', 'MATRIC'],
        text_fields_concursos=['DESCRIP', 'MARCA', 'MODELO', 'NDESERIE']
    )

    results_cord = run_pipeline(
        gmao_path=gmao_path,
        concursos_paths=[cordoba_path],
        text_fields_gmao=['DESCRIP', 'MARCA', 'MODELO', 'MATRIC'],
        text_fields_concursos=['DESCRIP', 'MARCA', 'MODELO', 'NDESERIE']
    )

    resumen_coincidencias("Macarena", results_mac)
    resumen_coincidencias("Córdoba", results_cord)

    results_mac.to_csv("match_results_macarena.csv", index=False)
    results_cord.to_csv("match_results_cordoba.csv", index=False)
    print("\nResultados guardados en 'match_results_macarena.csv' y 'match_results_cordoba.csv'")



