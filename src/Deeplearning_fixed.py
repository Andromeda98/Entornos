# match_text_deeplearning_simple.py
import os
import re
import numpy as np
import pandas as pd
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

# ---------------------------
# Config
# ---------------------------
SIMILARITY_THRESHOLD = 0.6
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# ---------------------------
# Utilities: preprocessing
# ---------------------------
def preprocess_text(text: str) -> str:
    if pd.isna(text):
        return ""
    s = str(text).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def join_fields_for_embedding(row: pd.Series, fields: List[str]) -> str:
    parts = []
    for f in fields:
        v = row.get(f, "")
        if pd.isna(v):
            v = ""
        parts.append(str(v))
    return " ".join(parts)

# ---------------------------
# Loading data
# ---------------------------
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding='latin-1', sep=';', dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df

# ---------------------------
# Prepare inputs
# ---------------------------
def prepare_texts(df: pd.DataFrame, text_fields: List[str], text_col_name='text_combined') -> pd.DataFrame:
    df = df.copy()
    df[text_col_name] = df.apply(lambda r: join_fields_for_embedding(r, text_fields), axis=1)
    df[text_col_name] = df[text_col_name].apply(preprocess_text)
    return df

# ---------------------------
# TF-IDF Embeddings
# ---------------------------
def create_tfidf_embeddings(texts: List[str]) -> np.ndarray:
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9
    )
    embeddings = vectorizer.fit_transform(texts).toarray()
    return embeddings

# ---------------------------
# Nearest neighbor search
# ---------------------------
def build_nn_index(embeddings: np.ndarray, metric='cosine', n_jobs=1) -> NearestNeighbors:
    nn = NearestNeighbors(n_neighbors=1, metric=metric, n_jobs=n_jobs)
    nn.fit(embeddings)
    return nn

def find_best_matches(nn: NearestNeighbors, query_embeddings: np.ndarray) -> np.ndarray:
    dists, idxs = nn.kneighbors(query_embeddings, n_neighbors=1)
    return dists.ravel(), idxs.ravel()

# ---------------------------
# Pipeline principal
# ---------------------------
def run_pipeline(gmao_path: str, concursos_paths: List[str],
                 text_fields_gmao: List[str], text_fields_concursos: List[str],
                 gmao_id_col: str = 'DNI') -> pd.DataFrame:

    print("Cargando datos...")
    gmao = load_csv(gmao_path)
    concursos = pd.concat([load_csv(p) for p in concursos_paths], ignore_index=True)

    print("Preprocesando textos...")
    gmao = prepare_texts(gmao, text_fields_gmao, text_col_name='text_combined')
    concursos = prepare_texts(concursos, text_fields_concursos, text_col_name='text_combined')

    print("Creando embeddings TF-IDF...")
    # Combinar todos los textos para el vocabulario
    all_texts = pd.concat([gmao['text_combined'], concursos['text_combined']]).tolist()
    
    # Crear embeddings
    gmao_embeddings = create_tfidf_embeddings(all_texts[:len(gmao)])
    concursos_embeddings = create_tfidf_embeddings(all_texts[len(gmao):])
    
    print(f"Embeddings GMAO: {gmao_embeddings.shape}")
    print(f"Embeddings concursos: {concursos_embeddings.shape}")

    print("Buscando coincidencias...")
    nn = build_nn_index(gmao_embeddings, metric='cosine', n_jobs=4)
    dists, idxs = find_best_matches(nn, concursos_embeddings)
    similarities = 1.0 - dists

    print("Generando resultados...")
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
# Resumen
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
    gmao_path = "IdentificacionInventariosNormalizado.csv"
    macarena_path = "InventarioMacarenaNormalizado.csv"
    cordoba_path = "PruebaCordobaNormalizado.csv"

    print("=== INICIANDO PIPELINE MACARENA ===")
    results_mac = run_pipeline(
        gmao_path=gmao_path,
        concursos_paths=[macarena_path],
        text_fields_gmao=['DESCRIP', 'MARCA', 'MODELO', 'MATRIC'],
        text_fields_concursos=['DESCRIP', 'MARCA', 'MODELO', 'NDESERIE', 'MATRIC']
    )

    print("\n=== INICIANDO PIPELINE CÓRDOBA ===")
    results_cord = run_pipeline(
        gmao_path=gmao_path,
        concursos_paths=[cordoba_path],
        text_fields_gmao=['DESCRIP', 'MARCA', 'MODELO', 'MATRIC'],
        text_fields_concursos=['DESCRIP', 'MARCA', 'MODELO', 'NDESERIE', 'MATRIC']
    )

    resumen_coincidencias("Macarena", results_mac, threshold=SIMILARITY_THRESHOLD)
    resumen_coincidencias("Córdoba", results_cord, threshold=SIMILARITY_THRESHOLD)

    # Guardar resultados completos
    results_mac.to_csv("match_results_macarena_simple.csv", index=False)
    results_cord.to_csv("match_results_cordoba_simple.csv", index=False)
    print("\n✅ Resultados guardados:")
    print("   - match_results_macarena_simple.csv")
    print("   - match_results_cordoba_simple.csv")